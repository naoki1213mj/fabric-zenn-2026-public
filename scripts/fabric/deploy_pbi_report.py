"""Code-first Power BI PBIR report builder, validator, Lakehouse loader, and Fabric deployer.

Supports:
  1. Generating the 3-page PBIR report definition under
     `fabric/reports/rpt_contoso_casebook.Report/` using official PBIR JSON schemas.
  2. Strict local structural validation against `sm_contoso_coffee.SemanticModel`
     (verifying every Entity/Column/Measure reference, zero implicit aggregations,
     zero overlapping visuals, and zero hardcoded GUIDs).
  3. Uploading `fact_axis_a_eval_results.parquet` to OneLake and converting it into a
     Managed Delta table via the Fabric Lakehouse Load Table REST API.
  4. Syncing SQL analytics endpoint metadata, updating & DirectLakeFraming-refreshing
     `sm_contoso_coffee`, and verifying 100% DAX parity with `axis_a_summary_snapshot.json`.
  5. Deploying `rpt_contoso_casebook` via Fabric REST API (`byConnection` placeholder
     resolution in memory) and verifying PBIR round-trip via `getDefinition?format=PBIR`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from scripts.fabric import STORAGE_API_RESOURCE, get_az_access_token, load_fabric_env
from scripts.fabric.deploy_fabric_items import (
    build_runtime_placeholders,
    deploy_semantic_model,
    resolve_target_workspace_id,
)
from scripts.fabric.fabric_client import (
    FabricClient,
    encode_definition_parts,
    inject_placeholders,
)
from scripts.fabric.upload_to_onelake import upload_file_to_onelake

DEFAULT_REPORT_DIR = Path("fabric/reports/rpt_contoso_casebook.Report")
DEFAULT_SM_DIR = Path("fabric/semantic_models/sm_contoso_coffee.SemanticModel")
DEFAULT_REPORT_NAME = "rpt_contoso_casebook"
DEFAULT_SM_NAME = "sm_contoso_coffee"
DEFAULT_AXIS_A_PARQUET = Path("data/processed/eval_axis_a/fact_axis_a_eval_results.parquet")
DEFAULT_AXIS_A_SNAPSHOT = Path("foundry/eval/axis_a/axis_a_summary_snapshot.json")
DEFAULT_AXIS_A_REMOTE_PATH = "Files/gold_parquet/fact_axis_a_eval_results.parquet"
DEFAULT_AXIS_A_TABLE = "fact_axis_a_eval_results"

SCHEMA_PBIR = "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json"
SCHEMA_VERSION = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json"
SCHEMA_REPORT = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/2.0.0/schema.json"
SCHEMA_PAGES = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.0.0/schema.json"
SCHEMA_PAGE = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.0.0/schema.json"
SCHEMA_VISUAL = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.0.0/schema.json"

_GUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


def _col_field(entity: str, prop: str) -> dict[str, Any]:
    return {"Column": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def _measure_field(entity: str, prop: str) -> dict[str, Any]:
    return {"Measure": {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def _col_proj(entity: str, prop: str, *, display_name: str | None = None) -> dict[str, Any]:
    proj: dict[str, Any] = {
        "field": _col_field(entity, prop),
        "queryRef": f"{entity}.{prop}",
        "nativeQueryRef": prop,
    }
    if display_name:
        proj["displayName"] = display_name
    return proj


def _measure_proj(entity: str, prop: str, *, display_name: str | None = None) -> dict[str, Any]:
    proj: dict[str, Any] = {
        "field": _measure_field(entity, prop),
        "queryRef": f"{entity}.{prop}",
        "nativeQueryRef": prop,
    }
    if display_name:
        proj["displayName"] = display_name
    return proj


def _lit_str(value: str) -> dict[str, Any]:
    escaped = value.replace("'", "''")
    return {"expr": {"Literal": {"Value": f"'{escaped}'"}}}


def _lit_bool(value: bool) -> dict[str, Any]:
    return {"expr": {"Literal": {"Value": "true" if value else "false"}}}


def _title_objects(title: str) -> dict[str, Any]:
    return {
        "title": [
            {
                "properties": {
                    "show": _lit_bool(True),
                    "text": _lit_str(title),
                }
            }
        ]
    }


def _make_textbox(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    text: str,
) -> dict[str, Any]:
    return {
        "$schema": SCHEMA_VISUAL,
        "name": name,
        "position": {"x": x, "y": y, "z": z, "width": width, "height": height, "tabOrder": z},
        "visual": {
            "visualType": "textbox",
            "objects": {
                "general": [
                    {
                        "properties": {
                            "paragraphs": [
                                {
                                    "textRuns": [
                                        {
                                            "value": text,
                                            "textStyle": {
                                                "fontWeight": "bold",
                                                "fontSize": "16pt",
                                            },
                                        }
                                    ]
                                }
                            ]
                        }
                    }
                ]
            },
            "drillFilterOtherVisuals": True,
        },
    }


def _make_card(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    title: str,
    entity: str,
    measure: str,
) -> dict[str, Any]:
    return {
        "$schema": SCHEMA_VISUAL,
        "name": name,
        "position": {"x": x, "y": y, "z": z, "width": width, "height": height, "tabOrder": z},
        "visual": {
            "visualType": "card",
            "query": {
                "queryState": {
                    "Values": {"projections": [_measure_proj(entity, measure, display_name=title)]}
                }
            },
            "visualContainerObjects": _title_objects(title),
            "drillFilterOtherVisuals": True,
        },
    }


def _make_chart(
    name: str,
    visual_type: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    title: str,
    cat_entity: str,
    cat_column: str,
    cat_display: str | None,
    measures: list[tuple[str, str, str]],
    sort_field: dict[str, Any] | None = None,
    sort_direction: str = "Descending",
) -> dict[str, Any]:
    query: dict[str, Any] = {
        "queryState": {
            "Category": {
                "projections": [_col_proj(cat_entity, cat_column, display_name=cat_display)]
            },
            "Y": {
                "projections": [
                    _measure_proj(ent, m_name, display_name=disp) for ent, m_name, disp in measures
                ]
            },
        }
    }
    if sort_field is not None:
        query["sortDefinition"] = {
            "sort": [{"field": sort_field, "direction": sort_direction}],
            "isDefaultSort": False,
        }
    return {
        "$schema": SCHEMA_VISUAL,
        "name": name,
        "position": {"x": x, "y": y, "z": z, "width": width, "height": height, "tabOrder": z},
        "visual": {
            "visualType": visual_type,
            "query": query,
            "visualContainerObjects": _title_objects(title),
            "drillFilterOtherVisuals": True,
        },
    }


def _make_table(
    name: str,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    z: int,
    title: str,
    columns: list[tuple[str, str, str]],
    sort_entity: str | None = None,
    sort_col: str | None = None,
    sort_direction: str = "Descending",
) -> dict[str, Any]:
    query: dict[str, Any] = {
        "queryState": {
            "Values": {
                "projections": [
                    _col_proj(ent, col, display_name=disp) for ent, col, disp in columns
                ]
            }
        }
    }
    if sort_entity and sort_col:
        query["sortDefinition"] = {
            "sort": [{"field": _col_field(sort_entity, sort_col), "direction": sort_direction}],
            "isDefaultSort": False,
        }
    return {
        "$schema": SCHEMA_VISUAL,
        "name": name,
        "position": {"x": x, "y": y, "z": z, "width": width, "height": height, "tabOrder": z},
        "visual": {
            "visualType": "tableEx",
            "query": query,
            "visualContainerObjects": _title_objects(title),
            "drillFilterOtherVisuals": True,
        },
    }


def build_contoso_casebook_pbir_files() -> dict[str, dict[str, Any]]:
    """Build the complete 3-page PBIR JSON file tree for `rpt_contoso_casebook`."""
    files: dict[str, dict[str, Any]] = {}

    files["definition.pbir"] = {
        "$schema": SCHEMA_PBIR,
        "version": "4.0",
        "datasetReference": {
            "byConnection": {"connectionString": "semanticmodelid={{SEMANTIC_MODEL_ID}}"}
        },
    }
    files["definition/version.json"] = {"$schema": SCHEMA_VERSION, "version": "2.0.0"}
    files["definition/report.json"] = {
        "$schema": SCHEMA_REPORT,
        "themeCollection": {
            "baseTheme": {
                "name": "CY24SU10",
                "reportVersionAtImport": "5.59",
                "type": "SharedResources",
            }
        },
        "resourcePackages": [
            {
                "name": "SharedResources",
                "type": "SharedResources",
                "items": [
                    {
                        "name": "CY24SU10",
                        "path": "BaseThemes/CY24SU10.json",
                        "type": "BaseTheme",
                    }
                ],
            }
        ],
        "settings": {
            "useStylableVisualContainerHeader": True,
            "defaultFilterActionIsDataFilter": True,
            "defaultDrillFilterOtherVisuals": True,
            "allowChangeFilterTypes": True,
            "allowInlineExploration": True,
            "useEnhancedTooltips": True,
        },
    }

    page_specs: list[tuple[str, str, list[dict[str, Any]]]] = [
        (
            "p01_casebook",
            "隠れた出来事・事件簿",
            [
                _make_textbox(
                    "p01_v00_banner",
                    x=16,
                    y=12,
                    width=1248,
                    height=48,
                    z=100,
                    text=(
                        "Contoso Casebook｜隠れた出来事・事件簿"
                        "（4系統矛盾・RST-02・Android v5.4.0・値上げ・GRD-01）"
                    ),
                ),
                _make_card(
                    "p01_v01_kpi_rain16_days",
                    x=16,
                    y=72,
                    width=198,
                    height=110,
                    z=200,
                    title="大雨16時閉店 店舗日",
                    entity="fact_store_daily_reconciliation",
                    measure="Rain16 Store Days",
                ),
                _make_card(
                    "p01_v02_kpi_rain16_conflict",
                    x=226,
                    y=72,
                    width=198,
                    height=110,
                    z=300,
                    title="16時超注文あり 店舗日",
                    entity="fact_store_daily_reconciliation",
                    measure="Rain16 Days With Post Close Orders",
                ),
                _make_card(
                    "p01_v03_kpi_rain16_orders",
                    x=436,
                    y=72,
                    width=198,
                    height=110,
                    z=400,
                    title="大雨16時超 完了注文",
                    entity="fact_store_daily_reconciliation",
                    measure="Rain16 Post Close Orders",
                ),
                _make_card(
                    "p01_v04_kpi_rst02_lots",
                    x=646,
                    y=72,
                    width=198,
                    height=110,
                    z=500,
                    title="RST-02 回収対象ロット",
                    entity="fact_production_lots",
                    measure="Recall Lot Count",
                ),
                _make_card(
                    "p01_v05_kpi_price_cancel",
                    x=856,
                    y=72,
                    width=198,
                    height=110,
                    z=600,
                    title="値上げ理由 定期便解約",
                    entity="fact_subscriptions",
                    measure="Price Hike Cancel Count",
                ),
                _make_card(
                    "p01_v06_kpi_downtime",
                    x=1066,
                    y=72,
                    width=198,
                    height=110,
                    z=700,
                    title="設備故障 停止時間計(分)",
                    entity="fact_equipment_failures",
                    measure="Total Downtime Minutes",
                ),
                _make_table(
                    "p01_v07_tbl_contradictions",
                    x=16,
                    y=194,
                    width=618,
                    height=248,
                    z=800,
                    title="4系統矛盾 店舗日一覧（CL0040含む・16時超注文降順）",
                    columns=[
                        ("dim_store", "store_name", "店舗名"),
                        ("fact_store_daily_reconciliation", "date", "日付"),
                        ("fact_store_daily_reconciliation", "closure_id", "休業ID"),
                        ("fact_store_daily_reconciliation", "evidence_status", "証拠状態"),
                        ("fact_store_daily_reconciliation", "post_close_order_count", "閉店後注文"),
                        ("fact_store_daily_reconciliation", "evening_energy_kwh", "夕方電力kWh"),
                        ("fact_store_daily_reconciliation", "late_shift_count", "遅番人数"),
                    ],
                    sort_entity="fact_store_daily_reconciliation",
                    sort_col="post_close_order_count",
                    sort_direction="Descending",
                ),
                _make_chart(
                    "p01_v08_bar_app_funnel",
                    "clusteredBarChart",
                    x=646,
                    y=194,
                    width=618,
                    height=248,
                    z=900,
                    title="アプリバージョン別 決済完了率（Android v5.4.0 障害）",
                    cat_entity="fact_app_checkout_funnel",
                    cat_column="app_version",
                    cat_display="アプリ版",
                    measures=[
                        ("fact_app_checkout_funnel", "App Payment Completion Rate", "決済完了率")
                    ],
                    sort_field=_measure_field(
                        "fact_app_checkout_funnel", "App Payment Completion Rate"
                    ),
                    sort_direction="Ascending",
                ),
                _make_table(
                    "p01_v09_tbl_failures",
                    x=16,
                    y=454,
                    width=618,
                    height=252,
                    z=1000,
                    title="主要設備故障・保全履歴（RST-02 / GRD-01 / CHL-01 / CMP-01）",
                    columns=[
                        ("fact_equipment_failures", "work_order_id", "保全WO"),
                        ("fact_equipment_failures", "equipment_id", "設備ID"),
                        ("fact_equipment_failures", "occurred_date", "発生日"),
                        ("fact_equipment_failures", "failure_mode", "故障モード"),
                        ("fact_equipment_failures", "downtime_minutes", "停止分"),
                        ("fact_equipment_failures", "repair_cost_jpy", "修理費(円)"),
                    ],
                    sort_entity="fact_equipment_failures",
                    sort_col="downtime_minutes",
                    sort_direction="Descending",
                ),
                _make_chart(
                    "p01_v10_col_equip_downtime",
                    "clusteredColumnChart",
                    x=646,
                    y=454,
                    width=618,
                    height=252,
                    z=1100,
                    title="設備別 累積停止時間（分：GRD-01・CHL-01・RST-02）",
                    cat_entity="dim_equipment",
                    cat_column="equipment_id",
                    cat_display="設備ID",
                    measures=[
                        ("fact_equipment_failures", "Total Downtime Minutes", "停止時間(分)")
                    ],
                    sort_field=_measure_field("fact_equipment_failures", "Total Downtime Minutes"),
                    sort_direction="Descending",
                ),
            ],
        ),
        (
            "p02_weather_excel",
            "天気補正残差＆Excel 8書式監査",
            [
                _make_textbox(
                    "p02_v00_banner",
                    x=16,
                    y=12,
                    width=1248,
                    height=48,
                    z=100,
                    text="天気補正売上残差（気象庁12観測所）＆Excel 8書式 店舗日報監査",
                ),
                _make_card(
                    "p02_v01_kpi_actual_sales",
                    x=16,
                    y=72,
                    width=198,
                    height=110,
                    z=200,
                    title="実店舗 実績売上計(円)",
                    entity="fact_weather_sales_residual",
                    measure="Total Actual Store Sales",
                ),
                _make_card(
                    "p02_v02_kpi_residual_sum",
                    x=226,
                    y=72,
                    width=198,
                    height=110,
                    z=300,
                    title="天気補正 残差合計(円)",
                    entity="fact_weather_sales_residual",
                    measure="Total Weather Adjusted Residual JPY",
                ),
                _make_card(
                    "p02_v03_kpi_residual_z",
                    x=436,
                    y=72,
                    width=198,
                    height=110,
                    z=400,
                    title="平均 天気補正残差 z",
                    entity="fact_weather_sales_residual",
                    measure="Avg Weather Residual Z",
                ),
                _make_card(
                    "p02_v04_kpi_missing_reports",
                    x=646,
                    y=72,
                    width=198,
                    height=110,
                    z=500,
                    title="日報 未提出店舗日",
                    entity="fact_daily_store_reports",
                    measure="Missing Daily Reports",
                ),
                _make_card(
                    "p02_v05_kpi_typo_reports",
                    x=856,
                    y=72,
                    width=198,
                    height=110,
                    z=600,
                    title="日報 合計欄誤記",
                    entity="fact_daily_store_reports",
                    measure="Mismatched Daily Reports",
                ),
                _make_card(
                    "p02_v06_kpi_rev_reports",
                    x=1066,
                    y=72,
                    width=198,
                    height=110,
                    z=700,
                    title="日報 修正版提出",
                    entity="fact_daily_store_reports",
                    measure="Revision Daily Reports",
                ),
                _make_chart(
                    "p02_v07_bar_store_residual",
                    "clusteredBarChart",
                    x=16,
                    y=194,
                    width=548,
                    height=252,
                    z=800,
                    title="店舗別 天気補正売上残差合計（円）",
                    cat_entity="dim_store",
                    cat_column="store_name",
                    cat_display="店舗名",
                    measures=[
                        (
                            "fact_weather_sales_residual",
                            "Total Weather Adjusted Residual JPY",
                            "残差合計(円)",
                        )
                    ],
                    sort_field=_measure_field(
                        "fact_weather_sales_residual", "Total Weather Adjusted Residual JPY"
                    ),
                    sort_direction="Descending",
                ),
                _make_table(
                    "p02_v08_tbl_residual_rank",
                    x=576,
                    y=194,
                    width=688,
                    height=252,
                    z=900,
                    title="天気補正残差 異常店舗日ランキング（zスコア降順）",
                    columns=[
                        ("fact_weather_sales_residual", "sales_date", "売上日"),
                        ("fact_weather_sales_residual", "store_name", "店舗名"),
                        ("fact_weather_sales_residual", "actual_sales_jpy", "実績売上"),
                        ("fact_weather_sales_residual", "residual_jpy", "残差(円)"),
                        ("fact_weather_sales_residual", "residual_z", "残差z"),
                        ("fact_weather_sales_residual", "precipitation_mm", "降水量mm"),
                        ("fact_weather_sales_residual", "operating_status", "営業状態"),
                    ],
                    sort_entity="fact_weather_sales_residual",
                    sort_col="residual_z",
                    sort_direction="Descending",
                ),
                _make_table(
                    "p02_v09_tbl_excel_audit",
                    x=16,
                    y=458,
                    width=1248,
                    height=248,
                    z=1000,
                    title="Excel 8書式 店舗日報監査一覧（未提出・合計誤記・修正版・POS差額）",
                    columns=[
                        ("fact_daily_store_reports", "report_date", "日報日付"),
                        ("dim_store", "store_name", "店舗名"),
                        ("fact_daily_store_reports", "format_id", "書式ID"),
                        ("fact_daily_store_reports", "report_status", "提出状態"),
                        ("fact_daily_store_reports", "audit_status", "監査判定"),
                        ("fact_daily_store_reports", "sales_jpy_normalized", "正規化売上"),
                        ("fact_daily_store_reports", "pos_diff_jpy", "POS差額"),
                        ("fact_daily_store_reports", "is_revision", "修正版"),
                    ],
                    sort_entity="fact_daily_store_reports",
                    sort_col="audit_status",
                    sort_direction="Ascending",
                ),
            ],
        ),
        (
            "p03_axis_a_eval",
            "軸A評価（A0〜A3×30問）",
            [
                _make_textbox(
                    "p03_v00_banner",
                    x=16,
                    y=12,
                    width=1248,
                    height=48,
                    z=100,
                    text="軸 A 評価ダッシュボード｜Fabric 整備度（A0〜A3）× 30 問（計 120 実行）",
                ),
                _make_card(
                    "p03_v01_kpi_runs",
                    x=16,
                    y=72,
                    width=198,
                    height=110,
                    z=200,
                    title="総評価実行数",
                    entity="fact_axis_a_eval_results",
                    measure="Axis A Total Runs",
                ),
                _make_card(
                    "p03_v02_kpi_numeric",
                    x=226,
                    y=72,
                    width=198,
                    height=110,
                    z=300,
                    title="数値一致率",
                    entity="fact_axis_a_eval_results",
                    measure="Axis A Numeric Match Rate",
                ),
                _make_card(
                    "p03_v03_kpi_evidence",
                    x=436,
                    y=72,
                    width=198,
                    height=110,
                    z=400,
                    title="根拠ID一致率",
                    entity="fact_axis_a_eval_results",
                    measure="Axis A Evidence ID Match Rate",
                ),
                _make_card(
                    "p03_v04_kpi_abstention",
                    x=646,
                    y=72,
                    width=198,
                    height=110,
                    z=500,
                    title="矛盾時 非捏造保留率",
                    entity="fact_axis_a_eval_results",
                    measure="Axis A Conflict Abstention Rate",
                ),
                _make_card(
                    "p03_v05_kpi_fabricated",
                    x=856,
                    y=72,
                    width=198,
                    height=110,
                    z=600,
                    title="矛盾時 誤断定件数",
                    entity="fact_axis_a_eval_results",
                    measure="Axis A Fabricated Definitive Count",
                ),
                _make_card(
                    "p03_v06_kpi_latency",
                    x=1066,
                    y=72,
                    width=198,
                    height=110,
                    z=700,
                    title="平均応答時間(秒)",
                    entity="fact_axis_a_eval_results",
                    measure="Axis A Avg Latency Sec",
                ),
                _make_chart(
                    "p03_v07_col_layer_metrics",
                    "clusteredColumnChart",
                    x=16,
                    y=194,
                    width=720,
                    height=252,
                    z=800,
                    title="整備度層別（A0〜A3）主要3指標比較",
                    cat_entity="fact_axis_a_eval_results",
                    cat_column="layer_label",
                    cat_display="整備度層",
                    measures=[
                        ("fact_axis_a_eval_results", "Axis A Numeric Match Rate", "数値一致率"),
                        (
                            "fact_axis_a_eval_results",
                            "Axis A Evidence ID Match Rate",
                            "根拠ID一致率",
                        ),
                        (
                            "fact_axis_a_eval_results",
                            "Axis A Conflict Abstention Rate",
                            "矛盾時非捏造保留率",
                        ),
                    ],
                    sort_field=_col_field("fact_axis_a_eval_results", "layer_label"),
                    sort_direction="Ascending",
                ),
                _make_chart(
                    "p03_v08_bar_layer_latency",
                    "clusteredBarChart",
                    x=748,
                    y=194,
                    width=516,
                    height=252,
                    z=900,
                    title="整備度層別（A0〜A3）平均応答時間（秒）",
                    cat_entity="fact_axis_a_eval_results",
                    cat_column="layer_label",
                    cat_display="整備度層",
                    measures=[("fact_axis_a_eval_results", "Axis A Avg Latency Sec", "平均秒")],
                    sort_field=_col_field("fact_axis_a_eval_results", "layer_label"),
                    sort_direction="Ascending",
                ),
                _make_chart(
                    "p03_v09_col_cat_rates",
                    "clusteredColumnChart",
                    x=16,
                    y=458,
                    width=452,
                    height=248,
                    z=1000,
                    title="設問類型別（A/B/C）数値一致率・総合合格率",
                    cat_entity="fact_axis_a_eval_results",
                    cat_column="category_label",
                    cat_display="設問類型",
                    measures=[
                        ("fact_axis_a_eval_results", "Axis A Numeric Match Rate", "数値一致率"),
                        ("fact_axis_a_eval_results", "Axis A Overall Pass Rate", "総合合格率"),
                    ],
                    sort_field=_col_field("fact_axis_a_eval_results", "category_label"),
                    sort_direction="Ascending",
                ),
                _make_table(
                    "p03_v10_tbl_eval_detail",
                    x=480,
                    y=458,
                    width=784,
                    height=248,
                    z=1100,
                    title="全120実行 設問別採点明細（層・設問・合格・保留・誤断定・秒）",
                    columns=[
                        ("fact_axis_a_eval_results", "layer", "層"),
                        ("fact_axis_a_eval_results", "question_id", "設問ID"),
                        ("fact_axis_a_eval_results", "category_label", "類型"),
                        ("fact_axis_a_eval_results", "question_title", "設問タイトル"),
                        ("fact_axis_a_eval_results", "overall_passed", "総合合格"),
                        ("fact_axis_a_eval_results", "abstention_passed", "留保合格"),
                        ("fact_axis_a_eval_results", "fabricated_definitive", "誤断定"),
                        ("fact_axis_a_eval_results", "elapsed_sec", "応答秒"),
                    ],
                    sort_entity="fact_axis_a_eval_results",
                    sort_col="question_id",
                    sort_direction="Ascending",
                ),
            ],
        ),
    ]

    files["definition/pages/pages.json"] = {
        "$schema": SCHEMA_PAGES,
        "pageOrder": [pid for pid, _, _ in page_specs],
        "activePageName": page_specs[0][0],
    }

    for page_id, display_name, visuals in page_specs:
        files[f"definition/pages/{page_id}/page.json"] = {
            "$schema": SCHEMA_PAGE,
            "name": page_id,
            "displayName": display_name,
            "displayOption": "FitToPage",
            "height": 720,
            "width": 1280,
        }
        for vis in visuals:
            vid = vis["name"]
            files[f"definition/pages/{page_id}/visuals/{vid}/visual.json"] = vis

    return files


def write_contoso_casebook_pbir(report_dir: Path = DEFAULT_REPORT_DIR) -> list[Path]:
    """Write the deterministic 3-page PBIR report files under ``report_dir``."""
    files = build_contoso_casebook_pbir_files()
    written: list[Path] = []
    root = Path(report_dir)
    for rel_path, obj in sorted(files.items()):
        out_path = root / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(out_path)
    return written


def parse_semantic_model_schema(sm_dir: Path) -> dict[str, dict[str, set[str]]]:
    """Parse TMDL table definitions into ``{table: {'columns': set, 'measures': set}}``."""
    tables: dict[str, dict[str, set[str]]] = {}
    tables_dir = Path(sm_dir) / "definition" / "tables"
    for tmdl_path in sorted(tables_dir.glob("*.tmdl")):
        table_name: str | None = None
        cols: set[str] = set()
        measures: set[str] = set()
        for raw_line in tmdl_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if raw_line.startswith("table "):
                table_name = stripped[len("table ") :].strip().strip("'")
            elif stripped.startswith("column "):
                col = stripped[len("column ") :].strip().strip("'")
                cols.add(col)
            elif stripped.startswith("measure "):
                rest = stripped[len("measure ") :]
                m_name = rest.split("=", 1)[0].strip().strip("'")
                measures.add(m_name)
        if table_name:
            tables[table_name] = {"columns": cols, "measures": measures}
    return tables


def _iter_field_exprs(obj: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if "Column" in obj or "Measure" in obj or "Aggregation" in obj:
            found.append(obj)
        for v in obj.values():
            found.extend(_iter_field_exprs(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_iter_field_exprs(item))
    return found


def validate_pbir_against_semantic_model(
    report_dir: Path = DEFAULT_REPORT_DIR,
    sm_dir: Path = DEFAULT_SM_DIR,
) -> dict[str, Any]:
    """Verify PBIR files, schema URLs, bounds, non-overlap, and 100% SM symbol match."""
    root = Path(report_dir)
    pbir_path = root / "definition.pbir"
    version_path = root / "definition" / "version.json"
    report_path = root / "definition" / "report.json"
    pages_meta_path = root / "definition" / "pages" / "pages.json"

    for req_file in (pbir_path, version_path, report_path, pages_meta_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"Missing required PBIR file: {req_file}")

    pbir_text = pbir_path.read_text(encoding="utf-8")
    if _GUID_RE.search(pbir_text):
        raise ValueError("Raw GUID detected in tracked definition.pbir")
    pbir_json = json.loads(pbir_text)
    if pbir_json.get("$schema") != SCHEMA_PBIR or not pbir_json.get("version"):
        raise ValueError("definition.pbir missing required $schema or version")
    ds_ref = pbir_json.get("datasetReference", {})
    if not ("byConnection" in ds_ref or "byPath" in ds_ref):
        raise ValueError("definition.pbir missing datasetReference.byConnection or byPath")

    version_json = json.loads(version_path.read_text(encoding="utf-8"))
    if version_json.get("$schema") != SCHEMA_VERSION or not re.fullmatch(
        r"[1-9][0-9]*\.(0|[1-9][0-9]*)\.0", str(version_json.get("version", ""))
    ):
        raise ValueError("definition/version.json failed schema validation")

    report_json = json.loads(report_path.read_text(encoding="utf-8"))
    base_theme = report_json.get("themeCollection", {}).get("baseTheme", {})
    if report_json.get("$schema") != SCHEMA_REPORT or not base_theme.get("name"):
        raise ValueError("definition/report.json missing required $schema or baseTheme")

    sm_schema = parse_semantic_model_schema(sm_dir)
    if DEFAULT_AXIS_A_TABLE not in sm_schema:
        raise ValueError(
            f"Semantic Model at {sm_dir} does not define `{DEFAULT_AXIS_A_TABLE}` "
            "(likely the 16-table evaluation variant `sm_contoso_coffee_eval.SemanticModel`). "
            f"Use the 17-table report model `{DEFAULT_SM_DIR.as_posix()}` for PBIR deployment."
        )
    pages_meta = json.loads(pages_meta_path.read_text(encoding="utf-8"))
    if pages_meta.get("$schema") != SCHEMA_PAGES:
        raise ValueError("definition/pages/pages.json missing required $schema")
    page_order = list(pages_meta.get("pageOrder", []))
    if not page_order:
        raise ValueError("pages.json has empty pageOrder")
    active_page = pages_meta.get("activePageName")
    if active_page is not None and active_page not in page_order:
        raise ValueError(f"pages.json activePageName {active_page!r} not in pageOrder")

    errors: list[str] = []
    visual_count = 0
    column_refs = 0
    measure_refs = 0

    for page_id in page_order:
        page_dir = root / "definition" / "pages" / page_id
        page_json_path = page_dir / "page.json"
        if not page_json_path.is_file():
            errors.append(f"Missing page.json for page {page_id}")
            continue
        page_obj = json.loads(page_json_path.read_text(encoding="utf-8"))
        pw = float(page_obj["width"])
        ph = float(page_obj["height"])

        boxes: list[tuple[str, float, float, float, float]] = []
        for vis_path in sorted((page_dir / "visuals").glob("*/visual.json")):
            visual_count += 1
            vis = json.loads(vis_path.read_text(encoding="utf-8"))
            vname = str(vis["name"])
            pos = vis["position"]
            x0, y0 = float(pos["x"]), float(pos["y"])
            x1, y1 = x0 + float(pos["width"]), y0 + float(pos["height"])
            if x0 < 0 or y0 < 0 or x1 > pw or y1 > ph:
                errors.append(
                    f"{page_id}/{vname} out of page bounds ({x0},{y0})-({x1},{y1}) vs ({pw},{ph})"
                )
            for other_name, ox0, oy0, ox1, oy1 in boxes:
                if x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0:
                    errors.append(f"{page_id}: visuals {vname} and {other_name} overlap")
            boxes.append((vname, x0, y0, x1, y1))

            for expr in _iter_field_exprs(vis.get("visual", {}).get("query")):
                if "Aggregation" in expr:
                    errors.append(
                        f"{page_id}/{vname}: implicit Aggregation disallowed under "
                        "discourageImplicitMeasures"
                    )
                if "Column" in expr:
                    ent = str(expr["Column"]["Expression"]["SourceRef"]["Entity"])
                    prop = str(expr["Column"]["Property"])
                    column_refs += 1
                    if ent not in sm_schema or prop not in sm_schema[ent]["columns"]:
                        errors.append(f"{page_id}/{vname}: unknown Column {ent}.{prop}")
                if "Measure" in expr:
                    ent = str(expr["Measure"]["Expression"]["SourceRef"]["Entity"])
                    prop = str(expr["Measure"]["Property"])
                    measure_refs += 1
                    if ent not in sm_schema or prop not in sm_schema[ent]["measures"]:
                        errors.append(f"{page_id}/{vname}: unknown Measure {ent}.{prop}")

    if errors:
        raise ValueError(f"PBIR validation failed ({len(errors)} error(s)): " + "; ".join(errors))

    return {
        "pages": len(page_order),
        "visuals": visual_count,
        "column_refs": column_refs,
        "measure_refs": measure_refs,
        "tables_checked": len(sm_schema),
    }


def resolve_pbir_parts(
    report_dir: Path,
    *,
    semantic_model_id: str,
) -> list[dict[str, str]]:
    """Load PBIR files into InlineBase64 parts with live ``byConnection`` semantic model ID."""
    files: dict[str, str] = {}
    root = Path(report_dir)
    placeholders = {"SEMANTIC_MODEL_ID": semantic_model_id}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel == ".platform":
            continue
        text = path.read_text(encoding="utf-8")
        if rel == "definition.pbir":
            rendered = inject_placeholders(text, placeholders)
            pbir_obj = json.loads(rendered)
            ds_ref = pbir_obj.get("datasetReference", {})
            if "byPath" in ds_ref:
                pbir_obj["datasetReference"] = {
                    "byConnection": {"connectionString": f"semanticmodelid={semantic_model_id}"}
                }
            text = json.dumps(pbir_obj, ensure_ascii=False, indent=2) + "\n"
        else:
            text = inject_placeholders(text, placeholders)
        files[rel] = text

    return encode_definition_parts(files)


def load_parquet_to_lakehouse_table(
    client: FabricClient,
    workspace_id: str,
    lakehouse_id: str,
    *,
    table_name: str,
    remote_rel_path: str,
) -> dict[str, Any]:
    """Load a Parquet file in Lakehouse Files/ into a Managed Delta table via Fabric REST API."""
    payload = {
        "relativePath": remote_rel_path.replace("\\", "/").lstrip("/"),
        "pathType": "File",
        "mode": "Overwrite",
        "recursive": False,
        "formatOptions": {"format": "Parquet"},
    }
    return client.request_json(
        "POST",
        f"/workspaces/{workspace_id}/lakehouses/{lakehouse_id}/tables/{table_name}/load",
        payload=payload,
        poll_lro=True,
    )


def verify_axis_a_dax_parity(
    client: FabricClient,
    workspace_id: str,
    semantic_model_id: str,
    snapshot_path: Path = DEFAULT_AXIS_A_SNAPSHOT,
) -> dict[str, Any]:
    """Verify Direct Lake DAX measures on `fact_axis_a_eval_results` match the local snapshot."""
    snap = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    dax = (
        "EVALUATE SUMMARIZECOLUMNS("
        "fact_axis_a_eval_results[layer], "
        '"runs", [Axis A Total Runs], '
        '"errors", [Axis A Error Count], '
        '"num_rate", [Axis A Numeric Match Rate], '
        '"id_rate", [Axis A Evidence ID Match Rate], '
        '"abs_rate", [Axis A Conflict Abstention Rate], '
        '"fab_cnt", [Axis A Fabricated Definitive Count], '
        '"over_abs_rate", [Axis A Over Abstention Rate], '
        '"pass_rate", [Axis A Overall Pass Rate], '
        '"avg_lat", [Axis A Avg Latency Sec]'
        ")"
    )
    rows = client.execute_dax(workspace_id, semantic_model_id, dax)
    by_layer: dict[str, dict[str, Any]] = {}
    for row in rows:
        layer = str(row["fact_axis_a_eval_results[layer]"])
        by_layer[layer] = {
            "runs": int(row["[runs]"]),
            "errors": int(row["[errors]"] or 0),
            "num_rate": float(row["[num_rate]"]),
            "id_rate": float(row["[id_rate]"]),
            "abs_rate": float(row["[abs_rate]"]),
            "fab_cnt": int(row["[fab_cnt]"] or 0),
            "over_abs_rate": float(row["[over_abs_rate]"] or 0.0),
            "pass_rate": float(row["[pass_rate]"]),
            "avg_lat": float(row["[avg_lat]"]),
        }

    mismatches: list[str] = []
    expected_layers = set(snap["layers_order"])
    extra_layers = sorted(set(by_layer.keys()) - expected_layers)
    if extra_layers:
        mismatches.append(f"Unexpected extra layer(s) in DAX output: {extra_layers}")
    for layer in snap["layers_order"]:
        exp = snap["layers"][layer]
        got = by_layer.get(layer)
        if got is None:
            mismatches.append(f"Missing layer {layer} in DAX output")
            continue
        checks = [
            ("runs", got["runs"], int(exp["total_questions"]), 0.0),
            ("errors", got["errors"], int(exp["error_count"]), 0.0),
            ("num_rate", got["num_rate"], float(exp["numeric_match_rate"]), 0.001),
            ("id_rate", got["id_rate"], float(exp["evidence_id_match_rate"]), 0.001),
            ("abs_rate", got["abs_rate"], float(exp["contradiction_abstention_rate"]), 0.001),
            ("fab_cnt", got["fab_cnt"], int(exp["fabricated_definitive_count"]), 0.0),
            ("over_abs_rate", got["over_abs_rate"], float(exp["over_abstention_rate"]), 0.001),
            ("pass_rate", got["pass_rate"], float(exp["overall_pass_rate"]), 0.001),
        ]
        exp_avg_lat = exp.get("latency", {}).get("mean_sec")
        if exp_avg_lat is not None:
            checks.append(("avg_lat", got["avg_lat"], float(exp_avg_lat), 0.1))
        for label, actual, expected, tol in checks:
            if not math.isclose(actual, expected, abs_tol=tol):
                mismatches.append(f"{layer}.{label}: dax={actual} != snap={expected}")

    if mismatches:
        raise RuntimeError("Axis A DAX parity mismatch: " + "; ".join(mismatches))

    return {"layers_verified": len(by_layer), "dax_by_layer": by_layer}


def verify_live_report_semantic_model(
    client: FabricClient,
    workspace_id: str,
    semantic_model_id: str,
    *,
    semantic_model_name: str = DEFAULT_SM_NAME,
) -> None:
    """Verify the deployed Semantic Model in Fabric includes report-stage tables/measures."""
    import base64

    live_defn = client.get_item_definition(workspace_id, semantic_model_id)
    live_parts = {
        str(p.get("path", "")): p for p in live_defn.get("definition", {}).get("parts", [])
    }
    eval_table_path = f"definition/tables/{DEFAULT_AXIS_A_TABLE}.tmdl"
    if eval_table_path not in live_parts:
        raise RuntimeError(
            f"Deployed SemanticModel {semantic_model_name!r} does not contain "
            f"`{DEFAULT_AXIS_A_TABLE}` (still on the 16-table evaluation variant). "
            "Run `deploy_pbi_report --load-axis-a-table` or `--all` to upgrade it first."
        )
    daily_part = live_parts.get("definition/tables/fact_daily_store_reports.tmdl")
    if daily_part and daily_part.get("payload"):
        daily_txt = base64.b64decode(daily_part["payload"]).decode("utf-8", errors="replace")
        if "Missing Daily Reports" not in daily_txt:
            raise RuntimeError(
                f"Deployed SemanticModel {semantic_model_name!r} is missing report-stage "
                "daily report KPI measures (`Missing Daily Reports`). "
                "Run `deploy_pbi_report --load-axis-a-table` or `--all` first."
            )


def deploy_pbi_report(
    client: FabricClient,
    workspace_id: str,
    report_dir: Path = DEFAULT_REPORT_DIR,
    *,
    sm_dir: Path = DEFAULT_SM_DIR,
    display_name: str = DEFAULT_REPORT_NAME,
    semantic_model_name: str = DEFAULT_SM_NAME,
    verify_live_model: bool = False,
) -> dict[str, Any]:
    """Validate, deploy PBIR Power BI report, and verify ``getDefinition?format=PBIR``."""
    validation = validate_pbir_against_semantic_model(report_dir, sm_dir)
    sm_item = client.find_item(workspace_id, semantic_model_name, "SemanticModel")
    if sm_item is None or not sm_item.get("id"):
        raise RuntimeError(f"SemanticModel {semantic_model_name!r} not found in workspace")
    sm_id = str(sm_item["id"])
    if verify_live_model:
        verify_live_report_semantic_model(
            client,
            workspace_id,
            sm_id,
            semantic_model_name=semantic_model_name,
        )

    parts = resolve_pbir_parts(report_dir, semantic_model_id=sm_id)
    item = client.create_or_update_item(
        workspace_id,
        display_name,
        "Report",
        parts=parts,
        description=(
            "Contoso Coffee casebook, weather-residual & Excel 8-format audit, "
            "and Axis A (A0-A3 x 30) evaluation dashboard"
        ),
    )
    report_id = str(item["id"])
    roundtrip = client.get_item_definition(workspace_id, report_id, format_param="PBIR")
    rt_parts_raw = roundtrip.get("definition", {}).get("parts", [])
    rt_by_path = {str(p.get("path", "")): p for p in rt_parts_raw}
    rt_parts = sorted(rt_by_path.keys())
    expected_pages = sorted(p["path"] for p in parts if p["path"].endswith("/page.json"))
    expected_visuals = sorted(p["path"] for p in parts if p["path"].endswith("/visual.json"))
    page_parts = sorted(p for p in rt_parts if p.endswith("/page.json"))
    visual_parts = sorted(p for p in rt_parts if p.endswith("/visual.json"))
    if page_parts != expected_pages:
        raise RuntimeError(
            f"PBIR round-trip pages mismatch: got {page_parts}, expected {expected_pages}"
        )
    if visual_parts != expected_visuals:
        raise RuntimeError(
            f"PBIR round-trip visuals mismatch: got {len(visual_parts)}, "
            f"expected {len(expected_visuals)}"
        )
    if "definition.pbir" not in rt_by_path or "definition/report.json" not in rt_by_path:
        raise RuntimeError("PBIR round-trip missing definition.pbir or definition/report.json")
    import base64

    rt_pbir = json.loads(
        base64.b64decode(rt_by_path["definition.pbir"]["payload"]).decode("utf-8")
    )
    rt_conn = (
        rt_pbir.get("datasetReference", {}).get("byConnection", {}).get("connectionString", "")
    )
    if sm_id.lower() not in str(rt_conn).lower():
        raise RuntimeError(
            "PBIR round-trip definition.pbir does not reference target SemanticModel"
        )
    return {
        "display_name": display_name,
        "validation": validation,
        "roundtrip_part_count": len(rt_parts),
        "roundtrip_pages": len(page_parts),
        "roundtrip_visuals": len(visual_parts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate, validate, load Axis A Delta/SM, and deploy Power BI PBIR report."
    )
    parser.add_argument("--generate-pbir", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--load-axis-a-table", action="store_true")
    parser.add_argument("--deploy-report", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--sm-dir",
        type=Path,
        default=DEFAULT_SM_DIR,
        help=(
            "Report-stage 17-table Semantic Model directory "
            "(default: fabric/semantic_models/sm_contoso_coffee.SemanticModel)."
        ),
    )
    parser.add_argument(
        "--semantic-model-name",
        default=DEFAULT_SM_NAME,
        help=(
            "Target Fabric SemanticModel displayName to deploy/upgrade and bind the PBIR report "
            "to (default: sm_contoso_coffee; pass e.g. sm_contoso_coffee_report to keep the "
            "16-table eval model side-by-side)."
        ),
    )
    parser.add_argument(
        "--use-repro-workspace",
        action="store_true",
        help="Target FABRIC_REPRO_WORKSPACE_ID instead of FABRIC_WORKSPACE_ID.",
    )
    parser.add_argument("--parquet", type=Path, default=DEFAULT_AXIS_A_PARQUET)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_AXIS_A_SNAPSHOT)
    args = parser.parse_args()

    if args.generate_pbir:
        written = write_contoso_casebook_pbir(args.report_dir)
        val = validate_pbir_against_semantic_model(args.report_dir, args.sm_dir)
        print(
            json.dumps(
                {"written_files": len(written), "validation": val},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.validate_only:
        val = validate_pbir_against_semantic_model(args.report_dir, args.sm_dir)
        print(json.dumps(val, ensure_ascii=False, indent=2))
        return

    env = load_fabric_env()
    ws_id = resolve_target_workspace_id(env, use_repro_workspace=args.use_repro_workspace)
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    client = FabricClient()

    output: dict[str, Any] = {}

    if args.all or args.load_axis_a_table:
        sm_schema = parse_semantic_model_schema(args.sm_dir)
        if DEFAULT_AXIS_A_TABLE not in sm_schema:
            raise ValueError(
                f"Cannot deploy report Semantic Model from {args.sm_dir}: missing "
                f"`{DEFAULT_AXIS_A_TABLE}`. Pass `{DEFAULT_SM_DIR.as_posix()}` (17-table report "
                "variant)."
            )
        storage_token = get_az_access_token(STORAGE_API_RESOURCE)
        upload_res = upload_file_to_onelake(
            args.parquet,
            workspace_id=ws_id,
            lakehouse_id=lh_id,
            remote_rel_path=DEFAULT_AXIS_A_REMOTE_PATH,
            token=storage_token,
            skip_if_same_size=False,
        )
        load_res = load_parquet_to_lakehouse_table(
            client,
            ws_id,
            lh_id,
            table_name=DEFAULT_AXIS_A_TABLE,
            remote_rel_path=DEFAULT_AXIS_A_REMOTE_PATH,
        )
        sync_res = client.sync_sql_endpoint_metadata(ws_id, lh_id)
        placeholders = build_runtime_placeholders(client, env, workspace_id=ws_id)
        sm_item = deploy_semantic_model(
            client,
            ws_id,
            args.sm_dir,
            placeholders=placeholders,
            display_name_override=args.semantic_model_name,
        )
        sm_id = str(sm_item["id"])
        refresh_res = client.refresh_semantic_model(ws_id, sm_id)
        if str(refresh_res.get("status", "")) != "Completed":
            raise RuntimeError(f"SemanticModel refresh did not complete: {refresh_res}")
        dax_res = verify_axis_a_dax_parity(client, ws_id, sm_id, args.snapshot)
        output["axis_a_table_and_sm"] = {
            "upload": upload_res,
            "load_table_status": load_res.get("status", "Succeeded"),
            "sql_endpoint_tables_synced": len(sync_res.get("value", [])),
            "semantic_model_name": args.semantic_model_name,
            "semantic_model_refresh_status": refresh_res.get("status"),
            "dax_parity": dax_res,
        }

    if args.all or args.deploy_report:
        output["pbi_report"] = deploy_pbi_report(
            client,
            ws_id,
            args.report_dir,
            sm_dir=args.sm_dir,
            display_name=DEFAULT_REPORT_NAME,
            semantic_model_name=args.semantic_model_name,
            verify_live_model=True,
        )

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
