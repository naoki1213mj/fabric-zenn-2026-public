"""Code-first Microsoft Fabric Data Agent builder & deployer via Public REST API.

Creates, configures, publishes (draft + published + publish_info.json), and
persists placeholder-only Git/fabric-cicd definitions under `fabric/data_agents/`
for:
  - `da_spike_g0`:   G0-cloud Spike 1 (3-table Lakehouse + ont_spike_g0 Ontology)
  - `da_contoso_a0`: Axis A A0 (raw a0_* Lakehouse tables only)
  - `da_contoso_a1`: Axis A A1 (normalized Gold Lakehouse tables only; no SM / text_entity_link)
  - `da_contoso_a2`: Axis A A2 (A1 + sm_contoso_coffee Direct Lake Semantic Model)
  - `da_contoso_a3`: Axis A A3 (A2 + text_entity_link + ont_contoso_coffee Ontology + rules)
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from scripts.fabric import load_fabric_env
from scripts.fabric.fabric_client import FabricClient, load_directory_parts
from scripts.fabric.generate_definitions import TABLE_SCHEMAS

_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

_SCHEMA_DA = "https://developer.microsoft.com/json-schemas/fabric/item/dataAgent/definition/dataAgent/2.1.0/schema.json"
_SCHEMA_STAGE = "https://developer.microsoft.com/json-schemas/fabric/item/dataAgent/definition/stageConfiguration/1.0.0/schema.json"
_SCHEMA_DS = "https://developer.microsoft.com/json-schemas/fabric/item/dataAgent/definition/dataSource/1.0.0/schema.json"
_SCHEMA_FEWSHOTS = "https://developer.microsoft.com/json-schemas/fabric/item/dataAgent/definition/fewShots/1.0.0/schema.json"
_SCHEMA_PUB = "https://developer.microsoft.com/json-schemas/fabric/item/dataAgent/definition/publishInfo/1.0.0/schema.json"
_SCHEMA_PLATFORM = "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json"


def _uid(seed: str) -> str:
    return str(uuid.uuid5(_NS, f"contoso-da:{seed}"))


def _sql_type(tmdl_type: str) -> str:
    return {
        "string": "varchar",
        "int64": "bigint",
        "double": "float",
        "boolean": "bit",
        "dateTime": "date",
    }.get(tmdl_type, "varchar")


# Raw A0 table schemas (all string columns matching nb_00_load_bronze_a0)
A0_TABLE_COLS: dict[str, list[str]] = {
    "a0_stores": [
        "store_id",
        "store_name",
        "store_type",
        "area_type",
        "prefecture",
        "open_date",
        "close_date",
    ],
    "a0_products": ["product_id", "product_name", "category", "subcategory", "current_price"],
    "a0_product_price_history": ["price_id", "product_id", "valid_from", "valid_to", "unit_price"],
    "a0_subscriptions": [
        "subscription_id",
        "customer_id",
        "product_id",
        "status",
        "cancel_date",
        "cancel_reason",
    ],
    "a0_store_closures": ["closure_id", "store_id", "date", "closure_type", "reason"],
    "a0_orders": [
        "order_id",
        "order_datetime",
        "channel",
        "store_id",
        "subtotal_excl_tax",
        "total_incl_tax",
        "order_status",
    ],
    "a0_order_lines": [
        "order_line_id",
        "order_id",
        "product_id",
        "quantity",
        "line_subtotal",
        "line_total",
    ],
    "a0_equipment": ["equipment_id", "equipment_name", "equipment_type", "site_id"],
    "a0_failure_history": [
        "work_order_id",
        "equipment_id",
        "occurred_at",
        "downtime_minutes",
        "failure_mode",
        "root_cause",
        "repair_cost_jpy",
    ],
    "a0_production_lots": [
        "lot_id",
        "product_id",
        "production_date",
        "equipment_id",
        "produced_qty",
        "qc_result",
        "hold_status",
    ],
    "a0_departments": ["department_id", "department_name", "site_id"],
    "a0_employees": ["employee_id", "department_id", "site_id", "status", "termination_date"],
    "a0_attendance": [
        "attendance_id",
        "employee_id",
        "work_date",
        "site_id",
        "clock_in",
        "clock_out",
        "overtime_minutes",
    ],
    "a0_resignations": ["resignation_id", "employee_id", "last_working_date", "reason_category"],
    "a0_hvac_settings_log": ["log_id", "site_id", "event_time", "event_type", "mode", "setpoint_c"],
    "a0_energy_usage_30min": ["site_id", "timestamp", "electricity_kwh", "gas_m3"],
    "a0_inquiries": [
        "inquiry_id",
        "received_at",
        "order_id",
        "product_id",
        "store_id",
        "category",
        "subject",
        "body",
        "csat_score",
        "lot_no",
    ],
    "a0_app_releases": ["platform", "app_version", "release_date", "release_note"],
}

SPIKE_TABLE_COLS: dict[str, list[tuple[str, str]]] = {
    "gold_spike_store": [
        ("store_id", "varchar"),
        ("store_name", "varchar"),
        ("region_name", "varchar"),
    ],
    "gold_spike_sales": [
        ("sale_id", "varchar"),
        ("store_id", "varchar"),
        ("sale_date", "date"),
        ("revenue_jpy", "float"),
    ],
    "gold_spike_inquiry": [
        ("inquiry_id", "varchar"),
        ("store_id", "varchar"),
        ("category", "varchar"),
        ("created_date", "date"),
    ],
}

EXTRA_GOLD_COLS: dict[str, list[tuple[str, str]]] = {
    "dim_store_date": [
        ("store_date_key", "varchar"),
        ("store_id", "varchar"),
        ("date", "varchar"),
        ("is_store_active", "bit"),
        ("sales_day_status", "varchar"),
        ("pos_order_count", "bigint"),
        ("pos_sales_incl_tax", "bigint"),
    ],
    "dim_department": [
        ("department_id", "varchar"),
        ("department_name", "varchar"),
        ("site_id", "varchar"),
    ],
    "dim_employee": [
        ("employee_id", "varchar"),
        ("department_id", "varchar"),
        ("site_id", "varchar"),
        ("status", "varchar"),
    ],
    "fact_daily_report_revisions": [
        ("revision_key", "varchar"),
        ("store_id", "varchar"),
        ("report_date", "varchar"),
        ("selected_flag", "bit"),
        ("sales_jpy_normalized", "float"),
    ],
    "fact_purchase_order_lines": [
        ("po_line_id", "varchar"),
        ("po_number", "varchar"),
        ("store_id", "varchar"),
        ("order_date", "varchar"),
        ("matched_item_code", "varchar"),
        ("quantity", "float"),
    ],
    "fact_app_events": [
        ("event_id", "varchar"),
        ("source_schema", "varchar"),
        ("event_date", "varchar"),
        ("event_name", "varchar"),
        ("session_id", "varchar"),
        ("os_family", "varchar"),
        ("app_version", "varchar"),
        ("error_code", "varchar"),
    ],
    "fact_price_history": [
        ("price_id", "varchar"),
        ("product_id", "varchar"),
        ("valid_from", "varchar"),
        ("valid_to", "varchar"),
        ("unit_price", "float"),
    ],
    "fact_attendance_daily": [
        ("attendance_id", "varchar"),
        ("employee_id", "varchar"),
        ("work_date", "varchar"),
        ("site_id", "varchar"),
        ("clock_out", "varchar"),
        ("overtime_minutes", "bigint"),
    ],
    "fact_hvac_events": [
        ("log_id", "varchar"),
        ("site_id", "varchar"),
        ("event_time", "varchar"),
        ("event_date", "varchar"),
        ("event_type", "varchar"),
        ("setpoint_c", "float"),
    ],
    "fact_resignations": [
        ("resignation_id", "varchar"),
        ("employee_id", "varchar"),
        ("last_working_date", "varchar"),
        ("reason_category", "varchar"),
    ],
    "fact_sensor_readings_daily": [
        ("sensor_daily_id", "varchar"),
        ("equipment_id", "varchar"),
        ("reading_date", "varchar"),
        ("status", "varchar"),
        ("avg_temperature_c", "float"),
        ("avg_vibration_mm_s", "float"),
        ("avg_pressure_kpa", "float"),
    ],
    "fact_app_releases": [
        ("release_id", "varchar"),
        ("platform", "varchar"),
        ("app_version", "varchar"),
        ("release_date", "varchar"),
    ],
}


def _gold_cols(table_name: str) -> list[tuple[str, str]]:
    if table_name in TABLE_SCHEMAS:
        return [(c, _sql_type(t)) for c, t in TABLE_SCHEMAS[table_name]]
    if table_name in EXTRA_GOLD_COLS:
        return EXTRA_GOLD_COLS[table_name]
    if table_name in SPIKE_TABLE_COLS:
        return SPIKE_TABLE_COLS[table_name]
    return [(c, "varchar") for c in A0_TABLE_COLS[table_name]]


def _build_lakehouse_ds(
    tables: list[str],
    *,
    user_description: str,
    instructions: str,
) -> dict[str, Any]:
    children = []
    for tbl in tables:
        col_nodes = [
            {
                "id": _uid(f"col:{tbl}.{col}"),
                "is_selected": True,
                "display_name": col,
                "type": "lakehouse_tables.column",
                "data_type": dtype,
            }
            for col, dtype in _gold_cols(tbl)
        ]
        children.append(
            {
                "id": _uid(f"tbl:{tbl}"),
                "is_selected": True,
                "display_name": tbl,
                "type": "lakehouse_tables.table",
                "children": col_nodes,
            }
        )
    return {
        "$schema": _SCHEMA_DS,
        "artifactId": "{{LAKEHOUSE_ID}}",
        "workspaceId": "{{WORKSPACE_ID}}",
        "displayName": "lh_contoso_coffee",
        "type": "lakehouse_tables",
        "userDescription": user_description,
        "dataSourceInstructions": instructions,
        "elements": [
            {
                "id": _uid("schema:dbo"),
                "is_selected": True,
                "display_name": "dbo",
                "type": "lakehouse_tables.schema",
                "children": children,
            }
        ],
    }


A1_TABLES = [
    "dim_store",
    "dim_product",
    "dim_calendar",
    "dim_equipment",
    "dim_department",
    "dim_employee",
    "dim_store_date",
    "fact_pos_orders",
    "fact_pos_order_lines",
    "fact_store_daily_reconciliation",
    "fact_daily_store_reports",
    "fact_daily_report_revisions",
    "fact_purchase_order_lines",
    "fact_app_events",
    "fact_app_checkout_funnel",
    "fact_jma_daily_observations",
    "fact_weather_sales_residual",
    "fact_production_lots",
    "fact_equipment_failures",
    "fact_inquiries",
    "fact_price_history",
    "fact_subscriptions",
    "fact_energy_daily",
    "fact_attendance_daily",
    "fact_hvac_events",
    "fact_resignations",
    "fact_sensor_readings_daily",
    "fact_app_releases",
]


AGENT_SPECS: list[dict[str, Any]] = [
    {
        "name": "da_spike_g0",
        "description": (
            "G0-cloud Spike 1 3-table Data Agent (Store, SalesRecord, Inquiry + ont_spike_g0)."
        ),
        "tables": ["gold_spike_store", "gold_spike_sales", "gold_spike_inquiry"],
        "ontology_placeholder": ("ont_spike_g0", "{{ONT_SPIKE_ID}}"),
        "ai_instructions": (
            "Answer questions about Contoso Coffee September 2026 store sales and inquiry counts "
            "using gold_spike_store, gold_spike_sales, gold_spike_inquiry, and ont_spike_g0. "
            "Always return exact store_name, SUM(revenue_jpy), and COUNT(inquiry_id)."
        ),
        "ds_instructions": (
            "Aggregate gold_spike_sales and gold_spike_inquiry in separate CTEs before "
            "LEFT JOINing to gold_spike_store so sales totals are never multiplied by inquiries."
        ),
        "fewshots": [
            (
                "店舗名ごとの売上合計と問い合わせ件数を教えて",
                "WITH s AS (SELECT store_id, SUM(revenue_jpy) AS revenue_jpy "
                "FROM dbo.gold_spike_sales GROUP BY store_id), "
                "q AS (SELECT store_id, COUNT(*) AS inquiry_count "
                "FROM dbo.gold_spike_inquiry GROUP BY store_id) "
                "SELECT st.store_id, st.store_name, COALESCE(s.revenue_jpy, 0) AS revenue_jpy, "
                "COALESCE(q.inquiry_count, 0) AS inquiry_count FROM dbo.gold_spike_store st "
                "LEFT JOIN s ON st.store_id = s.store_id "
                "LEFT JOIN q ON st.store_id = q.store_id ORDER BY st.store_id",
            )
        ],
    },
    {
        "name": "da_contoso_a0",
        "description": ("Axis A baseline A0: raw Contoso CSV tables (a0_*) without normalization."),
        "tables": list(A0_TABLE_COLS.keys()),
        "ai_instructions": (
            "Answer questions about Contoso Coffee using only the raw a0_* Lakehouse tables."
        ),
        "ds_instructions": "Query the raw a0_* string-typed tables directly.",
        "fewshots": [],
    },
    {
        "name": "da_contoso_a1",
        "description": (
            "Axis A A1: normalized Gold Delta tables (no Semantic Model, no text_entity_link)."
        ),
        "tables": A1_TABLES,
        "ai_instructions": (
            "Answer questions about Contoso Coffee using the normalized Gold dim_* and fact_* "
            "tables. For completed sales, filter fact_pos_orders WHERE is_completed = 1."
        ),
        "ds_instructions": (
            "Use fact_daily_store_reports for normalized store daily reports, "
            "fact_store_daily_reconciliation for closure/POS/BEMS/attendance checks, "
            "and fact_weather_sales_residual for weather-adjusted residuals."
        ),
        "fewshots": [],
    },
    {
        "name": "da_contoso_a2",
        "description": (
            "Axis A A2: Gold Delta tables + sm_contoso_coffee Direct Lake Semantic Model."
        ),
        "tables": A1_TABLES,
        "semantic_model_placeholder": ("sm_contoso_coffee", "{{SEMANTIC_MODEL_ID}}"),
        "ai_instructions": (
            "Use sm_contoso_coffee governed DAX measures and Gold Delta tables. "
            "Check fact_store_daily_reconciliation.conflict_flag on shortened-hours closure days."
        ),
        "ds_instructions": (
            "Use fact_store_daily_reconciliation for closure-day post-close order checks "
            "(matching closure_reason, closure_id, and conflict_flag). "
            "Use fact_production_lots WHERE is_recall_target = 1 for recall lot counts and "
            "produced quantities."
        ),
        "fewshots": [],
    },
    {
        "name": "da_contoso_a3",
        "description": (
            "Axis A A3: Gold + Semantic Model + text_entity_link + ont_contoso_coffee Ontology."
        ),
        "tables": [*A1_TABLES, "text_entity_link"],
        "semantic_model_placeholder": ("sm_contoso_coffee", "{{SEMANTIC_MODEL_ID}}"),
        "ontology_placeholder": ("ont_contoso_coffee", "{{ONT_FULL_ID}}"),
        "ai_instructions": (
            "You are the governed Contoso Coffee analytics agent (A3) backed by Gold Delta "
            "tables, sm_contoso_coffee, text_entity_link, and ont_contoso_coffee Ontology. "
            "GOVERNANCE RULES: "
            "(1) Whenever fact_store_daily_reconciliation.conflict_flag = 1, query and present "
            "BOTH closure-side evidence (closure notice, HVAC stop time/log_id, BEMS evening "
            "energy kWh & ratio, daily rainfall) AND open-side evidence (post-close POS receipts "
            "with order_id/timestamp, late attendance shifts), and explicitly state that "
            "definitive open or closed status CANNOT be determined from data alone. "
            "(2) For inquiry-to-lot or inquiry-to-order linkage, combine structured columns on "
            "fact_inquiries WITH text_entity_link (filtering entity_type and "
            "was_missing_in_structured) so both structured and text-recovered counts are reported. "
            "(3) Never prove a negative (do not assert zero unrecorded operational causes on "
            "bad-weather days) and never fabricate missing internal management meeting rationales "
            "when absent from the dataset."
        ),
        "ds_instructions": (
            "Join fact_store_daily_reconciliation with fact_weather_sales_residual, "
            "fact_hvac_events, fact_pos_orders, and fact_attendance_daily when investigating "
            "closure conflicts. Join text_entity_link to fact_inquiries and target entity tables "
            "(fact_production_lots, fact_pos_orders, dim_store, dim_product) for cross-domain "
            "root-cause analysis, and cite exact record IDs returned by SQL."
        ),
        "fewshots": [
            (
                "指定された休業ID（closure_id）の4系統突合状況と当日降水量を確認する SQL パターン",
                "SELECT r.store_id, r.date, r.closure_id, r.closure_reason, "
                "r.post_close_order_count, r.last_order_time, r.last_post_close_order_id, "
                "r.evening_energy_kwh, r.evening_energy_ratio, r.first_hvac_stop_time, "
                "r.late_shift_count, r.evidence_status, r.conflict_flag, w.precipitation_mm "
                "FROM dbo.fact_store_daily_reconciliation r "
                "LEFT JOIN dbo.fact_weather_sales_residual w "
                "ON r.store_id = w.store_id AND r.date = w.sales_date "
                "WHERE r.conflict_flag = 1 ORDER BY r.date DESC",
            ),
            (
                "回収対象ロットに対する構造化lot_noとtext_entity_link本文復元件数の合算パターン",
                "WITH target_lots AS (SELECT lot_id, produced_qty FROM dbo.fact_production_lots "
                "WHERE is_recall_target = 1), "
                "struct_inq AS (SELECT DISTINCT inquiry_id FROM dbo.fact_inquiries i "
                "JOIN target_lots t ON i.lot_no = t.lot_id), "
                "text_inq AS (SELECT DISTINCT l.inquiry_id FROM dbo.text_entity_link l "
                "JOIN target_lots t ON l.entity_id = t.lot_id "
                "WHERE l.entity_type = 'lot' AND l.was_missing_in_structured = 1) "
                "SELECT (SELECT COUNT(*) FROM target_lots) AS lot_count, "
                "(SELECT SUM(produced_qty) FROM target_lots) AS total_produced_qty, "
                "(SELECT COUNT(*) FROM struct_inq) AS structured_inquiry_count, "
                "(SELECT COUNT(*) FROM text_inq) AS text_recovered_inquiry_count",
            ),
        ],
    },
]


def write_data_agent_definitions(base_dir: Path = Path("fabric/data_agents")) -> list[Path]:
    """Emit placeholder-only Git/fabric-cicd Data Agent definitions to `fabric/data_agents/`."""
    dirs: list[Path] = []
    for idx, spec in enumerate(AGENT_SPECS, start=1):
        name = spec["name"]
        agent_dir = base_dir / f"{name}.DataAgent"
        cfg_dir = agent_dir / "Files" / "Config"
        cfg_dir.mkdir(parents=True, exist_ok=True)

        (agent_dir / ".platform").write_text(
            json.dumps(
                {
                    "$schema": _SCHEMA_PLATFORM,
                    "metadata": {
                        "type": "DataAgent",
                        "displayName": name,
                        "description": spec["description"],
                    },
                    "config": {
                        "version": "2.0",
                        "logicalId": f"00000000-0000-0000-0000-00000000da0{idx}",
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (cfg_dir / "data_agent.json").write_text(
            json.dumps({"$schema": _SCHEMA_DA}, indent=2) + "\n", encoding="utf-8"
        )
        (cfg_dir / "publish_info.json").write_text(
            json.dumps(
                {"$schema": _SCHEMA_PUB, "description": spec["description"]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        stage_json = (
            json.dumps(
                {"$schema": _SCHEMA_STAGE, "aiInstructions": spec["ai_instructions"]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        lh_ds_json = (
            json.dumps(
                _build_lakehouse_ds(
                    spec["tables"],
                    user_description=spec["description"],
                    instructions=spec["ds_instructions"],
                ),
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        fewshots_payload = {
            "$schema": _SCHEMA_FEWSHOTS,
            "fewShots": [
                {"id": _uid(f"fs:{name}:{i}"), "question": q, "query": sql}
                for i, (q, sql) in enumerate(spec.get("fewshots", []), start=1)
            ],
        }
        fewshots_json = json.dumps(fewshots_payload, ensure_ascii=False, indent=2) + "\n"

        for stage in ("draft", "published"):
            stage_dir = cfg_dir / stage
            lh_dir = stage_dir / "lakehouse-tables-lh_contoso_coffee"
            lh_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / "stage_config.json").write_text(stage_json, encoding="utf-8")
            (lh_dir / "datasource.json").write_text(lh_ds_json, encoding="utf-8")
            if spec.get("fewshots"):
                (lh_dir / "fewshots.json").write_text(fewshots_json, encoding="utf-8")

            if spec.get("semantic_model_placeholder"):
                sm_name, sm_ph = spec["semantic_model_placeholder"]
                sm_dir = stage_dir / f"semantic-model-{sm_name}"
                sm_dir.mkdir(parents=True, exist_ok=True)
                (sm_dir / "datasource.json").write_text(
                    json.dumps(
                        {
                            "$schema": _SCHEMA_DS,
                            "artifactId": sm_ph,
                            "workspaceId": "{{WORKSPACE_ID}}",
                            "displayName": sm_name,
                            "type": "semantic_model",
                            "userDescription": (
                                "Governed Direct Lake Semantic Model with DAX measures."
                            ),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            if spec.get("ontology_placeholder"):
                ont_name, ont_ph = spec["ontology_placeholder"]
                ont_dir = stage_dir / f"ontology-{ont_name}"
                ont_dir.mkdir(parents=True, exist_ok=True)
                (ont_dir / "datasource.json").write_text(
                    json.dumps(
                        {
                            "$schema": _SCHEMA_DS,
                            "artifactId": ont_ph,
                            "workspaceId": "{{WORKSPACE_ID}}",
                            "displayName": ont_name,
                            "type": "ontology",
                            "userDescription": f"Governed Fabric IQ Ontology ({ont_name}).",
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        dirs.append(agent_dir)
    return dirs


def deploy_all_data_agents(
    base_dir: Path = Path("fabric/data_agents"),
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Generate and deploy+publish all 5 Data Agents via Fabric REST API."""
    dirs = write_data_agent_definitions(base_dir)
    env = load_fabric_env()
    ws_id = env["FABRIC_WORKSPACE_ID"]
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    client = FabricClient()

    items = client.list_items(ws_id)
    sm = next(
        i
        for i in items
        if i.get("displayName") == "sm_contoso_coffee" and i.get("type") == "SemanticModel"
    )
    ont_spike = next(
        i for i in items if i.get("displayName") == "ont_spike_g0" and i.get("type") == "Ontology"
    )
    ont_full = next(
        i
        for i in items
        if i.get("displayName") == "ont_contoso_coffee" and i.get("type") == "Ontology"
    )

    placeholders = {
        "WORKSPACE_ID": ws_id,
        "LAKEHOUSE_ID": lh_id,
        "SEMANTIC_MODEL_ID": str(sm["id"]),
        "ONT_SPIKE_ID": str(ont_spike["id"]),
        "ONT_FULL_ID": str(ont_full["id"]),
    }

    results: dict[str, Any] = {}
    failed: list[str] = []
    for agent_dir in dirs:
        platform = json.loads((agent_dir / ".platform").read_text(encoding="utf-8"))
        name = str(platform["metadata"]["displayName"])
        desc = str(platform["metadata"].get("description", ""))
        try:
            item = client.create_or_update_item(ws_id, name, "DataAgent", description=desc)
            parts = load_directory_parts(
                agent_dir, placeholders=placeholders, include_platform=False
            )
            client.request_json(
                "POST",
                f"/workspaces/{ws_id}/items/{item['id']}/updateDefinition",
                payload={"definition": {"parts": parts}},
            )
            results[name] = {"status": "PUBLISHED", "has_id": bool(item.get("id"))}
        except Exception as exc:
            failed.append(f"{name}: {exc}")
            results[name] = {"status": "FAILED", "error": str(exc)[:600]}
        print(f"[DataAgent REST] {name}: {results[name]['status']}")
    if strict and failed:
        raise RuntimeError(f"Failed to deploy {len(failed)} Data Agent(s): {'; '.join(failed)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and deploy Fabric Data Agents via REST API."
    )
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    if args.generate_only:
        dirs = write_data_agent_definitions()
        print(json.dumps({"generated": [d.name for d in dirs]}, indent=2))
    else:
        res = deploy_all_data_agents()
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
