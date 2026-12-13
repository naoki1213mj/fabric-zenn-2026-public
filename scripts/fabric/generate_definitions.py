"""Deterministic generator for A2 Direct Lake Semantic Model & A3 Ontology TMDL files.

Emits clean, placeholder-based TMDL definitions (zero real workspace/lakehouse/SQL
endpoint IDs) aligned 1:1 with the Spark schemas produced by `nb_01_build_gold_a1`.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

_UUID_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _tag(seed: str) -> str:
    return str(uuid.uuid5(_UUID_NS, f"contoso-coffee:{seed}"))


# (table_name, [(col_name, tmdl_data_type), ...])
TABLE_SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "dim_store": [
        ("store_id", "string"),
        ("store_name", "string"),
        ("store_type", "string"),
        ("area_type", "string"),
        ("prefecture", "string"),
        ("city", "string"),
        ("latitude", "double"),
        ("longitude", "double"),
        ("open_date", "string"),
        ("close_date", "string"),
        ("open_time", "string"),
        ("close_time", "string"),
        ("seat_count", "int64"),
        ("floor_area_m2", "double"),
        ("jma_station_name", "string"),
        ("jma_prec_no", "int64"),
        ("jma_block_no", "int64"),
    ],
    "dim_product": [
        ("product_id", "string"),
        ("product_name", "string"),
        ("category", "string"),
        ("subcategory", "string"),
        ("size", "string"),
        ("sales_channel", "string"),
        ("serving_temp", "string"),
        ("launch_price", "double"),
        ("current_price", "double"),
        ("unit_cost", "double"),
        ("tax_category", "string"),
        ("launch_date", "string"),
        ("end_date", "string"),
        ("sales_season", "string"),
        ("lot_managed", "boolean"),
    ],
    "dim_calendar": [
        ("date", "string"),
        ("year", "int64"),
        ("month", "int64"),
        ("day", "int64"),
        ("year_month", "string"),
        ("weekday_num", "int64"),
        ("weekday_ja", "string"),
        ("is_weekend", "boolean"),
        ("is_holiday", "boolean"),
        ("holiday_name", "string"),
        ("is_business_day", "boolean"),
        ("fiscal_year", "int64"),
        ("fiscal_quarter", "string"),
        ("week_start_date", "string"),
        ("season", "string"),
    ],
    "dim_equipment": [
        ("equipment_id", "string"),
        ("equipment_name", "string"),
        ("equipment_type", "string"),
        ("line", "string"),
        ("site_id", "string"),
        ("manufacturer", "string"),
        ("model", "string"),
        ("install_date", "string"),
        ("rated_power_kw", "double"),
        ("fuel", "string"),
        ("criticality", "string"),
        ("pm_interval_days", "int64"),
    ],
    "fact_pos_orders": [
        ("order_id", "string"),
        ("order_datetime", "string"),
        ("order_date", "string"),
        ("year_month", "string"),
        ("channel", "string"),
        ("store_id", "string"),
        ("customer_id", "string"),
        ("device", "string"),
        ("eat_in", "boolean"),
        ("payment_method", "string"),
        ("item_count", "int64"),
        ("subtotal_excl_tax", "double"),
        ("discount_total", "double"),
        ("tax_total", "double"),
        ("shipping_fee", "double"),
        ("total_incl_tax", "double"),
        ("coupon_code", "string"),
        ("promotion_code", "string"),
        ("order_status", "string"),
        ("is_completed", "boolean"),
        ("shipping_prefecture", "string"),
        ("shipped_date", "string"),
        ("promised_delivery_date", "string"),
        ("delivered_date", "string"),
        ("returned_date", "string"),
        ("is_delivery_delayed", "boolean"),
    ],
    "fact_pos_order_lines": [
        ("order_line_id", "string"),
        ("order_id", "string"),
        ("line_no", "int64"),
        ("product_id", "string"),
        ("quantity", "int64"),
        ("unit_price", "double"),
        ("discount_amount", "double"),
        ("line_subtotal", "double"),
        ("tax_rate", "double"),
        ("tax_amount", "double"),
        ("line_total", "double"),
    ],
    "fact_store_daily_reconciliation": [
        ("store_date_key", "string"),
        ("store_id", "string"),
        ("date", "string"),
        ("sales_day_status", "string"),
        ("closure_id", "string"),
        ("closure_type", "string"),
        ("closure_reason", "string"),
        ("expected_close_time", "string"),
        ("total_completed_orders", "int64"),
        ("post_close_order_count", "int64"),
        ("last_order_time", "string"),
        ("last_post_close_order_id", "string"),
        ("evening_energy_kwh", "double"),
        ("evening_energy_ratio", "double"),
        ("first_hvac_stop_time", "string"),
        ("attendance_staff_count", "int64"),
        ("late_shift_count", "int64"),
        ("closure_signal", "string"),
        ("facility_signal", "string"),
        ("pos_signal", "string"),
        ("attendance_signal", "string"),
        ("evidence_status", "string"),
        ("conflict_flag", "boolean"),
    ],
    "fact_weather_sales_residual": [
        ("store_sales_date_id", "string"),
        ("store_id", "string"),
        ("store_name", "string"),
        ("sales_date", "string"),
        ("area_type", "string"),
        ("jma_prec_no", "int64"),
        ("jma_block_no", "int64"),
        ("station_name", "string"),
        ("operating_status", "string"),
        ("closure_type", "string"),
        ("closure_id", "string"),
        ("is_full_day_closure", "boolean"),
        ("is_holiday", "boolean"),
        ("is_weekend", "boolean"),
        ("weekday_num", "int64"),
        ("month", "int64"),
        ("order_count", "int64"),
        ("actual_sales_jpy", "int64"),
        ("baseline_no_weather_jpy", "double"),
        ("baseline_residual_jpy", "double"),
        ("baseline_residual_z", "double"),
        ("predicted_sales_jpy", "double"),
        ("residual_jpy", "double"),
        ("residual_z", "double"),
        ("weather_effect_jpy", "double"),
        ("holiday_location_effect_jpy", "double"),
        ("precipitation_mm", "double"),
        ("temp_max_c", "double"),
        ("temp_mean_c", "double"),
        ("temp_min_c", "double"),
        ("sunshine_hours", "double"),
        ("weather_day", "string"),
        ("weather_night", "string"),
        ("is_heavy_rain", "boolean"),
        ("weather_missing_flag", "boolean"),
    ],
    "fact_production_lots": [
        ("lot_id", "string"),
        ("product_id", "string"),
        ("production_date", "string"),
        ("equipment_id", "string"),
        ("shift", "string"),
        ("produced_qty", "int64"),
        ("defect_qty", "int64"),
        ("qc_result", "string"),
        ("roast_color_agtron", "double"),
        ("roast_spec_min", "double"),
        ("roast_spec_max", "double"),
        ("moisture_pct", "double"),
        ("best_before_date", "string"),
        ("hold_status", "string"),
        ("is_recall_target", "boolean"),
        ("qc_inspector_employee_id", "string"),
    ],
    "fact_equipment_failures": [
        ("work_order_id", "string"),
        ("equipment_id", "string"),
        ("event_type", "string"),
        ("occurred_at", "string"),
        ("occurred_date", "string"),
        ("recovered_at", "string"),
        ("downtime_minutes", "int64"),
        ("detected_by", "string"),
        ("failure_mode", "string"),
        ("symptom", "string"),
        ("root_cause", "string"),
        ("action_taken", "string"),
        ("parts_replaced", "string"),
        ("repair_cost_jpy", "double"),
        ("production_impact", "string"),
        ("technician_employee_id", "string"),
    ],
    "fact_inquiries": [
        ("inquiry_id", "string"),
        ("received_at", "string"),
        ("received_date", "string"),
        ("received_ym", "string"),
        ("channel", "string"),
        ("customer_id", "string"),
        ("order_id", "string"),
        ("product_id", "string"),
        ("store_id", "string"),
        ("category", "string"),
        ("subcategory", "string"),
        ("subject", "string"),
        ("body", "string"),
        ("status", "string"),
        ("priority", "string"),
        ("assigned_team", "string"),
        ("assignee_employee_id", "string"),
        ("first_response_at", "string"),
        ("closed_at", "string"),
        ("csat_score", "double"),
        ("lot_no", "string"),
    ],
    "fact_app_checkout_funnel": [
        ("funnel_key", "string"),
        ("event_date", "string"),
        ("os_family", "string"),
        ("app_version", "string"),
        ("payment_info_sessions", "int64"),
        ("error_sessions", "int64"),
        ("purchase_sessions", "int64"),
        ("completed_payment_sessions", "int64"),
        ("payment_completion_rate", "double"),
        ("add_payment_events", "int64"),
        ("error_events", "int64"),
        ("timeout_error_events", "int64"),
        ("purchase_events", "int64"),
    ],
    "fact_subscriptions": [
        ("subscription_id", "string"),
        ("customer_id", "string"),
        ("product_id", "string"),
        ("start_date", "string"),
        ("billing_day", "int64"),
        ("status", "string"),
        ("cancel_date", "string"),
        ("cancel_reason", "string"),
        ("skip_count", "int64"),
    ],
    "fact_daily_store_reports": [
        ("daily_report_key", "string"),
        ("store_id", "string"),
        ("report_date", "string"),
        ("report_status", "string"),
        ("audit_status", "string"),
        ("breakdown_audit_status", "string"),
        ("format_id", "string"),
        ("sales_unit", "string"),
        ("tax_basis", "string"),
        ("sales_jpy_normalized", "double"),
        ("pos_order_count", "int64"),
        ("pos_sales_incl_tax", "double"),
        ("pos_sales_excl_tax", "double"),
        ("pos_diff_jpy", "double"),
        ("sales_recommended_jpy", "double"),
        ("customer_count", "int64"),
        ("is_revision", "boolean"),
        ("is_duplicate_detected", "boolean"),
    ],
    "fact_energy_daily": [
        ("energy_daily_id", "string"),
        ("site_id", "string"),
        ("energy_date", "string"),
        ("year_month", "string"),
        ("total_electricity_kwh", "double"),
        ("total_gas_m3", "double"),
        ("night_00_05_kwh", "double"),
        ("evening_17_21_kwh", "double"),
        ("avg_outdoor_temp_c", "double"),
        ("interval_count", "int64"),
    ],
    "fact_jma_daily_observations": [
        ("weather_obs_id", "string"),
        ("jma_prec_no", "int64"),
        ("jma_block_no", "int64"),
        ("station_name", "string"),
        ("obs_date", "string"),
        ("precipitation_mm", "double"),
        ("max_hourly_precip_mm", "double"),
        ("temp_mean_c", "double"),
        ("temp_max_c", "double"),
        ("temp_min_c", "double"),
        ("wind_mean_ms", "double"),
        ("wind_max_ms", "double"),
        ("sunshine_hours", "double"),
        ("weather_day", "string"),
        ("weather_night", "string"),
        ("source_attribution", "string"),
    ],
    "text_entity_link": [
        ("link_id", "string"),
        ("inquiry_id", "string"),
        ("entity_type", "string"),
        ("entity_id", "string"),
        ("extraction_method", "string"),
        ("match_type", "string"),
        ("match_confidence", "double"),
        ("was_missing_in_structured", "boolean"),
    ],
}

# Governed DAX measures per table for A2 Semantic Model
SEMANTIC_MEASURES: dict[str, list[tuple[str, str, str]]] = {
    "fact_pos_orders": [
        (
            "Total Completed Sales Incl Tax",
            "CALCULATE(SUM(fact_pos_orders[total_incl_tax]), "
            "fact_pos_orders[is_completed] = TRUE())",
            "#,##0",
        ),
        (
            "Total Completed Sales Excl Tax",
            "CALCULATE(SUM(fact_pos_orders[subtotal_excl_tax]), "
            "fact_pos_orders[is_completed] = TRUE())",
            "#,##0",
        ),
        (
            "Completed Order Count",
            "CALCULATE(COUNTROWS(fact_pos_orders), fact_pos_orders[is_completed] = TRUE())",
            "#,##0",
        ),
        (
            "Total Order Count",
            "COUNTROWS(fact_pos_orders)",
            "#,##0",
        ),
    ],
    "fact_pos_order_lines": [
        (
            "Total Line Quantity",
            "SUM(fact_pos_order_lines[quantity])",
            "#,##0",
        ),
        (
            "Total Line Subtotal Excl Tax",
            "SUM(fact_pos_order_lines[line_subtotal])",
            "#,##0",
        ),
    ],
    "fact_store_daily_reconciliation": [
        (
            "Conflict Store Days",
            "CALCULATE(COUNTROWS(fact_store_daily_reconciliation), "
            "fact_store_daily_reconciliation[conflict_flag] = TRUE())",
            "#,##0",
        ),
        (
            "Rain16 Store Days",
            "CALCULATE(COUNTROWS(fact_store_daily_reconciliation), "
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "大雨"), '
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "16"))',
            "#,##0",
        ),
        (
            "Rain16 Days With Post Close Orders",
            "CALCULATE(COUNTROWS(fact_store_daily_reconciliation), "
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "大雨"), '
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "16"), '
            "fact_store_daily_reconciliation[post_close_order_count] > 0)",
            "#,##0",
        ),
        (
            "Rain16 Post Close Orders",
            "CALCULATE(SUM(fact_store_daily_reconciliation[post_close_order_count]), "
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "大雨"), '
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "16"))',
            "#,##0",
        ),
        (
            "NYE17 Store Days",
            "CALCULATE(COUNTROWS(fact_store_daily_reconciliation), "
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "大晦日"))',
            "#,##0",
        ),
        (
            "NYE17 Post Close Orders",
            "CALCULATE(SUM(fact_store_daily_reconciliation[post_close_order_count]), "
            'CONTAINSSTRING(fact_store_daily_reconciliation[closure_reason], "大晦日"))',
            "#,##0",
        ),
        (
            "CL0040 Post Close Orders",
            "CALCULATE(SUM(fact_store_daily_reconciliation[post_close_order_count]), "
            'fact_store_daily_reconciliation[closure_id] = "CL0040")',
            "#,##0",
        ),
    ],
    "fact_weather_sales_residual": [
        (
            "Total Actual Store Sales",
            "SUM(fact_weather_sales_residual[actual_sales_jpy])",
            "#,##0",
        ),
        (
            "Total Weather Adjusted Residual JPY",
            "SUM(fact_weather_sales_residual[residual_jpy])",
            "#,##0.0",
        ),
        (
            "Avg Weather Residual Z",
            "AVERAGE(fact_weather_sales_residual[residual_z])",
            "0.0000",
        ),
    ],
    "fact_production_lots": [
        (
            "Recall Lot Count",
            "CALCULATE(COUNTROWS(fact_production_lots), "
            "fact_production_lots[is_recall_target] = TRUE())",
            "#,##0",
        ),
        (
            "Recall Produced Qty",
            "CALCULATE(SUM(fact_production_lots[produced_qty]), "
            "fact_production_lots[is_recall_target] = TRUE())",
            "#,##0",
        ),
    ],
    "fact_equipment_failures": [
        (
            "Total Downtime Minutes",
            "SUM(fact_equipment_failures[downtime_minutes])",
            "#,##0",
        ),
        (
            "Total Repair Cost JPY",
            "SUM(fact_equipment_failures[repair_cost_jpy])",
            "#,##0",
        ),
    ],
    "fact_inquiries": [
        (
            "Total Inquiries",
            "COUNTROWS(fact_inquiries)",
            "#,##0",
        ),
        (
            "Uncategorized Inquiries",
            "CALCULATE(COUNTROWS(fact_inquiries), ISBLANK(fact_inquiries[category]))",
            "#,##0",
        ),
        (
            "Avg CSAT Score",
            "AVERAGE(fact_inquiries[csat_score])",
            "0.00",
        ),
    ],
    "fact_app_checkout_funnel": [
        (
            "App Payment Info Sessions",
            "SUM(fact_app_checkout_funnel[payment_info_sessions])",
            "#,##0",
        ),
        (
            "App Completed Payment Sessions",
            "SUM(fact_app_checkout_funnel[completed_payment_sessions])",
            "#,##0",
        ),
        (
            "App Payment Completion Rate",
            "DIVIDE([App Completed Payment Sessions], [App Payment Info Sessions])",
            "0.0%",
        ),
    ],
    "fact_subscriptions": [
        (
            "Price Hike Cancel Count",
            "CALCULATE(COUNTROWS(fact_subscriptions), "
            'fact_subscriptions[cancel_reason] = "値上げのため")',
            "#,##0",
        ),
    ],
}

# Star-schema relationships without active cycles
SM_RELATIONSHIPS: list[tuple[str, str, str, bool]] = [
    ("rel_orders_store", "fact_pos_orders.store_id", "dim_store.store_id", True),
    ("rel_orders_calendar", "fact_pos_orders.order_date", "dim_calendar.date", True),
    ("rel_lines_orders", "fact_pos_order_lines.order_id", "fact_pos_orders.order_id", True),
    ("rel_lines_product", "fact_pos_order_lines.product_id", "dim_product.product_id", True),
    ("rel_recon_store", "fact_store_daily_reconciliation.store_id", "dim_store.store_id", True),
    ("rel_recon_calendar", "fact_store_daily_reconciliation.date", "dim_calendar.date", True),
    ("rel_residual_store", "fact_weather_sales_residual.store_id", "dim_store.store_id", True),
    ("rel_residual_calendar", "fact_weather_sales_residual.sales_date", "dim_calendar.date", True),
    ("rel_lots_product", "fact_production_lots.product_id", "dim_product.product_id", True),
    ("rel_lots_equipment", "fact_production_lots.equipment_id", "dim_equipment.equipment_id", True),
    (
        "rel_failures_equipment",
        "fact_equipment_failures.equipment_id",
        "dim_equipment.equipment_id",
        True,
    ),
    ("rel_inquiries_store", "fact_inquiries.store_id", "dim_store.store_id", True),
    ("rel_inquiries_product", "fact_inquiries.product_id", "dim_product.product_id", True),
    ("rel_inquiries_calendar", "fact_inquiries.received_date", "dim_calendar.date", False),
    ("rel_subs_product", "fact_subscriptions.product_id", "dim_product.product_id", True),
    ("rel_reports_store", "fact_daily_store_reports.store_id", "dim_store.store_id", True),
    ("rel_funnel_calendar", "fact_app_checkout_funnel.event_date", "dim_calendar.date", True),
    ("rel_jma_calendar", "fact_jma_daily_observations.obs_date", "dim_calendar.date", True),
]


def _render_table_tmdl(
    table_name: str,
    columns: list[tuple[str, str]],
    *,
    measures: list[tuple[str, str, str]] | None = None,
    include_summarize_by: bool = True,
) -> str:
    lines = [
        f"table {table_name}",
        f"\tlineageTag: {_tag(f'table:{table_name}')}",
        "",
    ]
    for m_name, m_expr, m_fmt in measures or []:
        lines.extend(
            [
                f"\tmeasure '{m_name}' = {m_expr}",
                f"\t\tformatString: {m_fmt}",
                f"\t\tlineageTag: {_tag(f'measure:{table_name}.{m_name}')}",
                "",
            ]
        )
    for col_name, dtype in columns:
        lines.append(f"\tcolumn {col_name}")
        lines.append(f"\t\tdataType: {dtype}")
        if dtype == "int64":
            lines.append("\t\tformatString: 0")
        lines.append(f"\t\tlineageTag: {_tag(f'col:{table_name}.{col_name}')}")
        if include_summarize_by:
            lines.append("\t\tsummarizeBy: none")
        lines.append(f"\t\tsourceColumn: {col_name}")
        lines.append("")
    lines.extend(
        [
            f"\tpartition {table_name} = entity",
            "\t\tmode: directLake",
            "\t\tsource",
            f"\t\t\tentityName: {table_name}",
            "\t\t\tschemaName: dbo",
            "\t\t\texpressionSource: DatabaseQuery",
            "",
        ]
    )
    return "\n".join(lines)


def _render_relationships_tmdl(rels: list[tuple[str, str, str, bool]]) -> str:
    blocks: list[str] = []
    for name, from_col, to_col, is_active in rels:
        lines = [f"relationship {name}"]
        if not is_active:
            lines.append("\tisActive: false")
        lines.append(f"\tfromColumn: {from_col}")
        lines.append(f"\ttoColumn: {to_col}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def generate_semantic_model(sm_root: Path) -> None:
    """Emit all tables/*.tmdl and relationships.tmdl for sm_contoso_coffee."""
    tables_dir = sm_root / "definition" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    sm_tables = [t for t in TABLE_SCHEMAS if t != "text_entity_link"]
    for tbl in sm_tables:
        tmdl = _render_table_tmdl(
            tbl,
            TABLE_SCHEMAS[tbl],
            measures=SEMANTIC_MEASURES.get(tbl),
            include_summarize_by=True,
        )
        (tables_dir / f"{tbl}.tmdl").write_text(tmdl, encoding="utf-8")
    (sm_root / "definition" / "relationships.tmdl").write_text(
        _render_relationships_tmdl(SM_RELATIONSHIPS),
        encoding="utf-8",
    )


# A3 Full Fabric IQ Ontology entity specifications:
# (entity_name, backing_table, key_col, description, synonyms, selected_cols)
ONTOLOGY_ENTITIES: list[tuple[str, str, str, str, list[str], list[str]]] = [
    (
        "Store",
        "dim_store",
        "store_id",
        "Contoso Coffee retail or EC store with area type, lifecycle, and JMA station mapping.",
        ["店舗", "直営店"],
        [
            "store_id",
            "store_name",
            "store_type",
            "area_type",
            "prefecture",
            "open_date",
            "close_date",
            "jma_station_name",
        ],
    ),
    (
        "Product",
        "dim_product",
        "product_id",
        "Contoso Coffee SKU catalog including beans, drip bags, drinks, and lot management flag.",
        ["商品", "SKU"],
        ["product_id", "product_name", "category", "subcategory", "current_price", "lot_managed"],
    ),
    (
        "Equipment",
        "dim_equipment",
        "equipment_id",
        "Kumagaya factory roaster, grinder, chiller, compressor, and packaging equipment.",
        ["設備", "焙煎機", "グラインダー"],
        ["equipment_id", "equipment_name", "equipment_type", "line", "site_id", "criticality"],
    ),
    (
        "Order",
        "fact_pos_orders",
        "order_id",
        "POS and EC customer order header including completion status and delivery delay flag.",
        ["注文", "POS売上", "レシート"],
        [
            "order_id",
            "order_date",
            "channel",
            "store_id",
            "total_incl_tax",
            "subtotal_excl_tax",
            "order_status",
            "is_completed",
            "is_delivery_delayed",
        ],
    ),
    (
        "ProductionLot",
        "fact_production_lots",
        "lot_id",
        "Factory production lot with roast Agtron, QC result, hold status, and recall flag.",
        ["製造ロット", "焙煎ロット", "回収対象ロット"],
        [
            "lot_id",
            "product_id",
            "production_date",
            "equipment_id",
            "produced_qty",
            "qc_result",
            "roast_color_agtron",
            "hold_status",
            "is_recall_target",
        ],
    ),
    (
        "EquipmentFailure",
        "fact_equipment_failures",
        "work_order_id",
        "CMMS failure and maintenance work order with downtime, root cause, and repair cost.",
        ["設備故障", "保全記録", "ワークオーダー"],
        [
            "work_order_id",
            "equipment_id",
            "event_type",
            "occurred_date",
            "downtime_minutes",
            "failure_mode",
            "root_cause",
            "repair_cost_jpy",
        ],
    ),
    (
        "Inquiry",
        "fact_inquiries",
        "inquiry_id",
        "Customer support inquiry with CSAT score, category, and structured/recovered links.",
        ["問い合わせ", "苦情", "CS"],
        [
            "inquiry_id",
            "received_date",
            "channel",
            "order_id",
            "product_id",
            "store_id",
            "category",
            "csat_score",
            "lot_no",
        ],
    ),
    (
        "TextEntityLink",
        "text_entity_link",
        "link_id",
        "Extracted link connecting free-text inquiries to order, lot, store, or product IDs.",
        ["テキストエンティティ紐付け", "本文抽出ID"],
        [
            "link_id",
            "inquiry_id",
            "entity_type",
            "entity_id",
            "extraction_method",
            "match_type",
            "match_confidence",
            "was_missing_in_structured",
        ],
    ),
    (
        "StoreDailyReconciliation",
        "fact_store_daily_reconciliation",
        "store_date_key",
        "Four-source reconciliation across closures, POS post-close orders, BEMS, and attendance.",
        ["店舗日次突合", "営業時間矛盾"],
        [
            "store_date_key",
            "store_id",
            "date",
            "closure_id",
            "closure_type",
            "closure_reason",
            "post_close_order_count",
            "evening_energy_ratio",
            "late_shift_count",
            "evidence_status",
            "conflict_flag",
        ],
    ),
    (
        "WeatherSalesResidual",
        "fact_weather_sales_residual",
        "store_sales_date_id",
        "Weather-, weekday-, and holiday-by-location-adjusted store daily sales residual.",
        ["天気補正売上残差", "売上残差"],
        [
            "store_sales_date_id",
            "store_id",
            "sales_date",
            "operating_status",
            "actual_sales_jpy",
            "predicted_sales_jpy",
            "residual_jpy",
            "residual_z",
            "precipitation_mm",
            "temp_max_c",
        ],
    ),
    (
        "DailyStoreReport",
        "fact_daily_store_reports",
        "daily_report_key",
        "Normalized multi-format store daily report audited against POS totals.",
        ["店舗日報", "正規化日報"],
        [
            "daily_report_key",
            "store_id",
            "report_date",
            "report_status",
            "audit_status",
            "sales_jpy_normalized",
            "pos_sales_incl_tax",
            "pos_diff_jpy",
            "customer_count",
        ],
    ),
    (
        "AppCheckoutFunnel",
        "fact_app_checkout_funnel",
        "funnel_key",
        "Daily app checkout funnel by OS family and app version tracking payment SDK timeouts.",
        ["アプリ決済ファネル", "決済完了率"],
        [
            "funnel_key",
            "event_date",
            "os_family",
            "app_version",
            "payment_info_sessions",
            "completed_payment_sessions",
            "payment_completion_rate",
            "timeout_error_events",
        ],
    ),
]

# (entity_rel_name, from_entity, to_entity, tom_rel_name, from_col, to_col)
ONTOLOGY_RELATIONSHIPS: list[tuple[str, str, str, str, str, str]] = [
    (
        "Order At Store",
        "Order",
        "Store",
        "rel_ont_order_store",
        "fact_pos_orders.store_id",
        "dim_store.store_id",
    ),
    (
        "Lot Produces Product",
        "ProductionLot",
        "Product",
        "rel_ont_lot_product",
        "fact_production_lots.product_id",
        "dim_product.product_id",
    ),
    (
        "Lot Uses Equipment",
        "ProductionLot",
        "Equipment",
        "rel_ont_lot_equipment",
        "fact_production_lots.equipment_id",
        "dim_equipment.equipment_id",
    ),
    (
        "Failure On Equipment",
        "EquipmentFailure",
        "Equipment",
        "rel_ont_failure_equipment",
        "fact_equipment_failures.equipment_id",
        "dim_equipment.equipment_id",
    ),
    (
        "Inquiry For Store",
        "Inquiry",
        "Store",
        "rel_ont_inquiry_store",
        "fact_inquiries.store_id",
        "dim_store.store_id",
    ),
    (
        "Inquiry For Product",
        "Inquiry",
        "Product",
        "rel_ont_inquiry_product",
        "fact_inquiries.product_id",
        "dim_product.product_id",
    ),
    (
        "Link From Inquiry",
        "TextEntityLink",
        "Inquiry",
        "rel_ont_link_inquiry",
        "text_entity_link.inquiry_id",
        "fact_inquiries.inquiry_id",
    ),
    (
        "Reconciliation For Store",
        "StoreDailyReconciliation",
        "Store",
        "rel_ont_recon_store",
        "fact_store_daily_reconciliation.store_id",
        "dim_store.store_id",
    ),
    (
        "Residual For Store",
        "WeatherSalesResidual",
        "Store",
        "rel_ont_residual_store",
        "fact_weather_sales_residual.store_id",
        "dim_store.store_id",
    ),
    (
        "Report For Store",
        "DailyStoreReport",
        "Store",
        "rel_ont_report_store",
        "fact_daily_store_reports.store_id",
        "dim_store.store_id",
    ),
]


def generate_full_ontology(ont_root: Path) -> None:
    """Emit all TMDL definition parts for the A3 full Ontology (`ont_contoso_coffee`)."""
    (ont_root / "tables").mkdir(parents=True, exist_ok=True)
    (ont_root / "entities").mkdir(parents=True, exist_ok=True)
    (ont_root / "namespaces").mkdir(parents=True, exist_ok=True)
    (ont_root / "rules").mkdir(parents=True, exist_ok=True)

    (ont_root / ".platform").write_text(
        json.dumps(
            {
                "$schema": (
                    "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/"
                    "platformProperties/2.0.0/schema.json"
                ),
                "metadata": {
                    "type": "Ontology",
                    "displayName": "ont_contoso_coffee",
                    "description": (
                        "Axis A (A3) production Fabric IQ Ontology unifying retail, "
                        "manufacturing IoT, support text links, weather residuals, and rules."
                    ),
                },
                "config": {
                    "version": "2.0",
                    "logicalId": "00000000-0000-0000-0000-00000000a300",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (ont_root / "database.tmdl").write_text(
        "database\n\tcompatibilityLevel: 1000000\n",
        encoding="utf-8",
    )
    (ont_root / "namespaces" / "default.tmdl").write_text(
        "namespace default\n\tlineageTag: default\n",
        encoding="utf-8",
    )
    (ont_root / "expressions.tmdl").write_text(
        (
            "expression DatabaseQuery =\n"
            "\t\tlet\n"
            '\t\t    database = Sql.Database("{{SQL_ENDPOINT_SERVER}}", "{{SQL_ENDPOINT_ID}}")\n'
            "\t\tin\n"
            "\t\t    database\n"
            f"\tlineageTag: {_tag('ont:DatabaseQuery')}\n"
        ),
        encoding="utf-8",
    )

    used_tables = [ent[1] for ent in ONTOLOGY_ENTITIES]
    for tbl in used_tables:
        (ont_root / "tables" / f"{tbl}.tmdl").write_text(
            _render_table_tmdl(
                tbl,
                TABLE_SCHEMAS[tbl],
                measures=None,
                include_summarize_by=False,
            ),
            encoding="utf-8",
        )

    for ent_name, tbl_name, key_col, desc, synonyms, cols in ONTOLOGY_ENTITIES:
        col_types = dict(TABLE_SCHEMAS[tbl_name])
        lines = [
            f"/// {desc}",
            f"entity {ent_name}",
            f"\tlineageTag: {_tag(f'ent:{ent_name}')}",
            f"\tbackingTable: {tbl_name}",
            f"\tkeyProperty: {key_col}",
            "",
        ]
        for col in cols:
            dtype = col_types[col]
            lines.extend(
                [
                    f"\tproperty {col}",
                    f"\t\tdataType: {dtype}",
                    f"\t\tlineageTag: {_tag(f'prop:{ent_name}.{col}')}",
                    "",
                    "\t\tbackingConfiguration",
                    f"\t\t\tvalueColumn: {tbl_name}.{col}",
                    "",
                ]
            )
        for syn in synonyms:
            lines.append(f"\tsynonym {syn}")
        lines.append("")
        (ont_root / "entities" / f"{ent_name}.tmdl").write_text("\n".join(lines), encoding="utf-8")

    tom_rels = [(r[3], r[4], r[5], True) for r in ONTOLOGY_RELATIONSHIPS]
    (ont_root / "relationships.tmdl").write_text(
        _render_relationships_tmdl(tom_rels),
        encoding="utf-8",
    )

    ent_rel_blocks: list[str] = []
    for rel_name, from_ent, to_ent, tom_rel, _, _ in ONTOLOGY_RELATIONSHIPS:
        ent_rel_blocks.append(
            "\n".join(
                [
                    f"entityRelationship '{rel_name}'",
                    f"\tlineageTag: {_tag(f'entrel:{rel_name}')}",
                    f"\tfromEntity: {from_ent}",
                    f"\ttoEntity: {to_ent}",
                    "",
                    "\tbackingConfiguration",
                    f"\t\trelationship: {tom_rel}",
                ]
            )
        )
    (ont_root / "entityRelationships.tmdl").write_text(
        "\n\n".join(ent_rel_blocks) + "\n", encoding="utf-8"
    )

    # Governed business rules (evidence contradiction abstention + text entity recovery)
    (ont_root / "rules" / "OperatingHoursContradiction.tmdl").write_text(
        (
            "rule OperatingHoursContradiction\n"
            f"\tlineageTag: {_tag('rule:OperatingHoursContradiction')}\n"
            "\tstatement: When StoreDailyReconciliation has conflict_flag = true, "
            "POS post-close receipts and attendance conflict with store closure notices "
            "and BEMS energy drop; present both sides and never assert definitive "
            "open or closed status.\n"
            "\truleReferencedEntity StoreDailyReconciliation\n"
            "\t\tpropertyScope: specific\n"
            "\t\truleReferencedProperty conflict_flag\n"
            "\t\truleReferencedProperty post_close_order_count\n"
            "\t\truleReferencedProperty evening_energy_ratio\n"
            "\truleReferencedEntity Store\n"
            "\t\tpropertyScope: none\n"
            "\truleReferencedRelationship 'Reconciliation For Store'\n"
        ),
        encoding="utf-8",
    )

    (ont_root / "rules" / "InquiryLotRecovery.tmdl").write_text(
        (
            "rule InquiryLotRecovery\n"
            f"\tlineageTag: {_tag('rule:InquiryLotRecovery')}\n"
            "\tstatement: Combine structured Inquiry.lot_no with TextEntityLink rows "
            "(entity_type = lot) to obtain full recall-affected inquiry counts for ProductionLot.\n"
            "\truleReferencedEntity Inquiry\n"
            "\t\tpropertyScope: specific\n"
            "\t\truleReferencedProperty lot_no\n"
            "\truleReferencedEntity TextEntityLink\n"
            "\t\tpropertyScope: specific\n"
            "\t\truleReferencedProperty entity_type\n"
            "\t\truleReferencedProperty entity_id\n"
            "\truleReferencedEntity ProductionLot\n"
            "\t\tpropertyScope: specific\n"
            "\t\truleReferencedProperty is_recall_target\n"
            "\truleReferencedRelationship 'Link From Inquiry'\n"
        ),
        encoding="utf-8",
    )

    model_lines = ["model Model", ""]
    for tbl in used_tables:
        model_lines.append(f"ref table {tbl}")
    model_lines.append("")
    for ent in ONTOLOGY_ENTITIES:
        model_lines.append(f"ref entity {ent[0]}")
    model_lines.extend(
        [
            "",
            "ref namespace default",
            "",
            "ref rule OperatingHoursContradiction",
            "ref rule InquiryLotRecovery",
            "",
        ]
    )
    (ont_root / "model.tmdl").write_text("\n".join(model_lines), encoding="utf-8")


def main() -> None:
    generate_semantic_model(Path("fabric/semantic_models/sm_contoso_coffee.SemanticModel"))
    generate_full_ontology(Path("fabric/ontologies/ont_contoso_coffee.Ontology"))
    print("Generated sm_contoso_coffee.SemanticModel and ont_contoso_coffee.Ontology TMDL files.")


if __name__ == "__main__":
    main()
