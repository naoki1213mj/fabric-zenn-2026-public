"""Spark-independent local Gold data pipeline for Contoso Coffee (Phase 1A / W4).

Provides lazy public re-exports (avoiding `runpy` RuntimeWarning when invoking
submodules via `python -m scripts.pipeline.<module>`), registers Gold table
schema contracts, and exposes a unified runner via:
  - `uv run python scripts/pipeline/__init__.py`
  - `uv run python -m scripts.pipeline.excel_normalizer`
  - `uv run python -m scripts.pipeline.calendar_pos`
  - `uv run python -m scripts.pipeline.app_logs`
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

if __name__ == "__main__":
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from scripts.contoso.download import ensure_dataset
from scripts.contoso.inventory import DEFAULT_DATA_ROOT

DEFAULT_GOLD_DIR = Path("data/processed/gold")


@dataclass(frozen=True)
class GoldTableContract:
    """Registered local Parquet schema contract for a Gold output table."""

    filename: str
    table_name: str
    primary_key: str
    required_columns: tuple[str, ...]
    allow_empty: bool = False


GOLD_TABLE_CONTRACTS: tuple[GoldTableContract, ...] = (
    GoldTableContract(
        filename="gold_daily_store_reports.parquet",
        table_name="gold_daily_store_reports",
        primary_key="daily_report_key",
        required_columns=(
            "daily_report_key",
            "store_id",
            "report_date",
            "report_status",
            "audit_status",
            "breakdown_audit_status",
            "sales_unit",
            "tax_basis",
            "sales_jpy_normalized",
            "sales_recommended_jpy",
            "is_duplicate_detected",
        ),
    ),
    GoldTableContract(
        filename="gold_daily_report_revisions.parquet",
        table_name="gold_daily_report_revisions",
        primary_key="revision_key",
        required_columns=(
            "revision_key",
            "store_id",
            "report_date",
            "source_file",
            "selected_flag",
            "report_status",
            "audit_status",
            "breakdown_audit_status",
        ),
        allow_empty=True,
    ),
    GoldTableContract(
        filename="gold_purchase_order_lines.parquet",
        table_name="gold_purchase_order_lines",
        primary_key="po_line_id",
        required_columns=(
            "po_line_id",
            "po_number",
            "store_id",
            "order_date",
            "requested_delivery_date",
            "raw_item_name",
            "matched_item_code",
            "match_status",
            "match_method",
            "unit_normalized",
            "unit_conversion_status",
            "quantity",
        ),
    ),
    GoldTableContract(
        filename="dim_store_date.parquet",
        table_name="dim_store_date",
        primary_key="store_date_key",
        required_columns=(
            "store_date_key",
            "store_id",
            "date",
            "is_store_active",
            "is_source_loaded",
            "sales_day_status",
            "pos_order_count",
            "pos_sales_incl_tax",
        ),
    ),
    GoldTableContract(
        filename="fact_store_daily_reconciliation.parquet",
        table_name="fact_store_daily_reconciliation",
        primary_key="store_date_key",
        required_columns=(
            "store_date_key",
            "store_id",
            "date",
            "closure_id",
            "post_close_order_count",
            "last_order_time",
            "evening_energy_ratio",
            "late_shift_count",
            "evidence_status",
            "conflict_flag",
        ),
    ),
    GoldTableContract(
        filename="gold_app_events.parquet",
        table_name="gold_app_events",
        primary_key="event_id",
        required_columns=(
            "event_id",
            "source_schema",
            "event_date",
            "event_timestamp_jst",
            "event_name",
            "session_id",
            "os_family",
            "os_version",
            "app_version",
            "error_code",
        ),
    ),
    GoldTableContract(
        filename="gold_app_payment_funnel.parquet",
        table_name="gold_app_payment_funnel",
        primary_key="funnel_key",
        required_columns=(
            "funnel_key",
            "event_date",
            "os_family",
            "app_version",
            "payment_info_sessions",
            "error_sessions",
            "purchase_sessions",
            "completed_payment_sessions",
            "payment_completion_rate",
        ),
    ),
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SNAKE_CASE_RE": ("scripts.pipeline.gold_schema", "SNAKE_CASE_RE"),
    "GoldSchemaError": ("scripts.pipeline.gold_schema", "GoldSchemaError"),
    "SchemaViolation": ("scripts.pipeline.gold_schema", "SchemaViolation"),
    "validate_gold_dataframe": ("scripts.pipeline.gold_schema", "validate_gold_dataframe"),
    "validate_gold_parquet": ("scripts.pipeline.gold_schema", "validate_gold_parquet"),
    "write_gold_parquet": ("scripts.pipeline.gold_schema", "write_gold_parquet"),
    "ExcelFormatError": ("scripts.pipeline.excel_normalizer", "ExcelFormatError"),
    "audit_and_normalize_daily_reports": (
        "scripts.pipeline.excel_normalizer",
        "audit_and_normalize_daily_reports",
    ),
    "canonicalize_supply_item_name": (
        "scripts.pipeline.excel_normalizer",
        "canonicalize_supply_item_name",
    ),
    "normalize_po_unit": ("scripts.pipeline.excel_normalizer", "normalize_po_unit"),
    "parse_and_normalize_purchase_orders": (
        "scripts.pipeline.excel_normalizer",
        "parse_and_normalize_purchase_orders",
    ),
    "parse_daily_reports_detailed": (
        "scripts.pipeline.excel_normalizer",
        "parse_daily_reports_detailed",
    ),
    "parse_wareki_date_strict": ("scripts.pipeline.excel_normalizer", "parse_wareki_date_strict"),
    "run_excel_pipeline": ("scripts.pipeline.excel_normalizer", "run_excel_pipeline"),
    "summarize_purchase_orders": (
        "scripts.pipeline.excel_normalizer",
        "summarize_purchase_orders",
    ),
    "FULL_DAY_CLOSURE_TYPES": ("scripts.pipeline.calendar_pos", "FULL_DAY_CLOSURE_TYPES"),
    "build_dim_store_date": ("scripts.pipeline.calendar_pos", "build_dim_store_date"),
    "build_store_daily_reconciliation": (
        "scripts.pipeline.calendar_pos",
        "build_store_daily_reconciliation",
    ),
    "run_calendar_pos_pipeline": ("scripts.pipeline.calendar_pos", "run_calendar_pos_pipeline"),
    "compute_payment_funnel": ("scripts.pipeline.app_logs", "compute_payment_funnel"),
    "load_and_normalize_app_events": (
        "scripts.pipeline.app_logs",
        "load_and_normalize_app_events",
    ),
    "normalize_app_event_records": ("scripts.pipeline.app_logs", "normalize_app_event_records"),
    "normalize_os_fields": ("scripts.pipeline.app_logs", "normalize_os_fields"),
    "run_app_logs_pipeline": ("scripts.pipeline.app_logs", "run_app_logs_pipeline"),
    "summarize_payment_funnel_window": (
        "scripts.pipeline.app_logs",
        "summarize_payment_funnel_window",
    ),
}

__all__ = [
    "DEFAULT_GOLD_DIR",
    "GOLD_TABLE_CONTRACTS",
    "GoldTableContract",
    "main",
    "run_all_pipelines",
    "validate_all_gold_parquets",
    *sorted(_LAZY_EXPORTS.keys()),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)


def validate_all_gold_parquets(output_dir: Path = DEFAULT_GOLD_DIR) -> dict[str, dict[str, Any]]:
    """Validate every Gold Parquet in `output_dir` against its registered local schema contract.

    Note: Lakehouse managed-Delta and single-backend Graph binding checks run in Phase 1B
    when porting these Parquet schemas to OneLake Delta tables.
    """
    from scripts.pipeline.gold_schema import validate_gold_parquet

    out = Path(output_dir)
    results: dict[str, dict[str, Any]] = {}
    for contract in GOLD_TABLE_CONTRACTS:
        path = out / contract.filename
        schema = validate_gold_parquet(
            path,
            table_name=contract.table_name,
            primary_key=contract.primary_key,
            required_columns=contract.required_columns,
            allow_empty=contract.allow_empty,
        )
        meta = pq.read_metadata(path)
        results[contract.table_name] = {
            "file": contract.filename,
            "primary_key": contract.primary_key,
            "required_columns_verified": len(contract.required_columns),
            "rows": int(meta.num_rows),
            "columns": len(schema.names),
            "validation_scope": "local_parquet_contract",
            "cloud_deferred_checks": [
                "managed_delta_table",
                "single_backend_graph_binding",
            ],
            "status": "PASS",
        }
    return results


def run_all_pipelines(
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_GOLD_DIR,
    *,
    ensure_raw: bool = True,
) -> dict[str, Any]:
    """Run Excel, calendar/POS 4-source reconciliation, and app logs pipelines end-to-end."""
    from scripts.pipeline.app_logs import run_app_logs_pipeline
    from scripts.pipeline.calendar_pos import run_calendar_pos_pipeline
    from scripts.pipeline.excel_normalizer import run_excel_pipeline

    if ensure_raw:
        ensure_dataset()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    excel_summary = run_excel_pipeline(data_root=data_root, output_dir=out)
    calendar_summary = run_calendar_pos_pipeline(data_root=data_root, output_dir=out)
    app_logs_summary = run_app_logs_pipeline(data_root=data_root, output_dir=out)
    gold_validation = validate_all_gold_parquets(output_dir=out)

    summary = {
        "excel": excel_summary,
        "calendar_pos": calendar_summary,
        "app_logs": app_logs_summary,
        "gold_schema_validation": gold_validation,
    }
    (out / "pipeline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run all Phase 1A W4 local data pipelines and validate Gold Parquet outputs."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GOLD_DIR)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    summary = run_all_pipelines(
        data_root=args.data_root,
        output_dir=args.output_dir,
        ensure_raw=not args.no_download,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
