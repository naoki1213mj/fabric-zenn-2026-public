"""Idempotent chunked OneLake DFS uploader and downloader for Microsoft Fabric Lakehouse.

Uses the ADLS Gen2 / OneLake DFS REST API:
  https://onelake.dfs.fabric.microsoft.com/{workspace_id}/{lakehouse_id}/Files/...
authenticated with an Entra ID bearer token for ``https://storage.azure.com``.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from scripts.fabric import STORAGE_API_RESOURCE, get_az_access_token, load_fabric_env

ONELAKE_DFS_BASE = "https://onelake.dfs.fabric.microsoft.com"
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

DEFAULT_RAW_DATA_ROOT = Path(
    "data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data"
)
BASELINE_FILENAME = "local_parity_baseline.json"

_CMD_EXPLORE = "uv run python -m scripts.contoso.explore"
_CMD_PIPELINE = "uv run python scripts/pipeline/__init__.py"
_CMD_JMA = (
    "uv run python -m scripts.external.jma_fetcher "
    "--output-parquet data/processed/gold/jma_daily_observations.parquet"
)
_CMD_WEATHER_RESIDUAL = (
    "uv run python -m scripts.pipeline.weather_residual "
    "--jma-parquet data/processed/gold/jma_daily_observations.parquet "
    "--output-parquet data/processed/gold/fact_weather_sales_residual.parquet"
)
_CMD_TEXT_LINK = "uv run python -m scripts.nlp.text_entity_link"

REQUIRED_GOLD_PARQUETS: dict[str, str] = {
    "dim_store_date.parquet": _CMD_PIPELINE,
    "fact_store_daily_reconciliation.parquet": _CMD_PIPELINE,
    "gold_daily_store_reports.parquet": _CMD_PIPELINE,
    "gold_daily_report_revisions.parquet": _CMD_PIPELINE,
    "gold_purchase_order_lines.parquet": _CMD_PIPELINE,
    "gold_app_events.parquet": _CMD_PIPELINE,
    "gold_app_payment_funnel.parquet": _CMD_PIPELINE,
    "jma_daily_observations.parquet": _CMD_JMA,
    "fact_weather_sales_residual.parquet": _CMD_WEATHER_RESIDUAL,
    "text_entity_link.parquet": _CMD_TEXT_LINK,
}

REQUIRED_GOLD_COLUMNS: dict[str, tuple[str, ...]] = {
    "dim_store_date.parquet": (
        "store_date_key",
        "store_id",
        "store_name",
        "date",
        "year_month",
        "sales_day_status",
    ),
    "fact_store_daily_reconciliation.parquet": (
        "store_date_key",
        "store_id",
        "date",
        "sales_day_status",
        "closure_id",
        "closure_type",
        "closure_reason",
        "expected_close_time",
        "total_completed_orders",
        "post_close_order_count",
        "evening_energy_kwh",
        "evening_energy_ratio",
        "attendance_staff_count",
        "late_shift_count",
        "evidence_status",
        "conflict_flag",
    ),
    "gold_daily_store_reports.parquet": (
        "daily_report_key",
        "store_id",
        "report_date",
        "report_status",
        "audit_status",
        "breakdown_audit_status",
        "format_id",
        "sales_unit",
        "tax_basis",
        "sales_jpy_normalized",
        "pos_order_count",
        "pos_sales_incl_tax",
        "pos_sales_excl_tax",
        "pos_diff_jpy",
        "sales_recommended_jpy",
        "customer_count",
        "is_revision",
        "is_duplicate_detected",
    ),
    "gold_daily_report_revisions.parquet": (
        "revision_key",
        "store_id",
        "report_date",
        "source_file",
        "selected_flag",
        "report_status",
        "audit_status",
    ),
    "gold_purchase_order_lines.parquet": (
        "po_line_id",
        "po_number",
        "store_id",
        "order_date",
        "po_format_id",
        "quantity",
        "unit_normalized",
    ),
    "gold_app_events.parquet": (
        "event_id",
        "event_date",
        "event_name",
        "session_id",
        "os_family",
        "app_version",
    ),
    "gold_app_payment_funnel.parquet": (
        "funnel_key",
        "event_date",
        "os_family",
        "app_version",
        "payment_info_sessions",
        "error_sessions",
        "purchase_sessions",
        "completed_payment_sessions",
        "payment_completion_rate",
        "add_payment_events",
        "error_events",
        "timeout_error_events",
        "purchase_events",
    ),
    "jma_daily_observations.parquet": (
        "weather_obs_id",
        "jma_prec_no",
        "jma_block_no",
        "station_name",
        "obs_date",
        "precipitation_mm",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "sunshine_hours",
        "source_attribution",
    ),
    "fact_weather_sales_residual.parquet": (
        "store_sales_date_id",
        "store_id",
        "store_name",
        "sales_date",
        "area_type",
        "operating_status",
        "is_holiday",
        "is_weekend",
        "actual_sales_jpy",
        "baseline_no_weather_jpy",
        "baseline_residual_jpy",
        "baseline_residual_z",
        "predicted_sales_jpy",
        "residual_jpy",
        "residual_z",
        "weather_effect_jpy",
        "holiday_location_effect_jpy",
        "precipitation_mm",
        "is_heavy_rain",
        "weather_missing_flag",
    ),
    "text_entity_link.parquet": (
        "link_id",
        "inquiry_id",
        "entity_type",
        "entity_id",
        "extraction_method",
        "match_type",
        "match_confidence",
        "was_missing_in_structured",
    ),
}

REQUIRED_BASELINE_KEYS: tuple[str, ...] = (
    "orders_total_rows",
    "orders_completed_rows",
    "orders_completed_total_incl_tax_jpy",
    "orders_completed_total_excl_tax_jpy",
    "rain16_store_days",
    "rain16_days_with_post_close_orders",
    "rain16_post_close_order_sum",
    "nye17_store_days",
    "nye17_days_with_post_close_orders",
    "nye17_post_close_order_sum",
    "cl0040_post_close_orders",
    "rst02_recall_lots",
    "rst02_recall_qty",
    "text_entity_link_rows",
    "jma_daily_observations_rows",
    "weather_residual_rows",
    "weather_residual_top_pos",
    "weather_residual_top_neg",
)

_BASELINE_RAW_FILES: tuple[str, ...] = (
    "01_retail_ec/orders/orders_2024.csv",
    "01_retail_ec/orders/orders_2025.csv",
    "01_retail_ec/orders/orders_2026.csv",
    "02_manufacturing_iot/production_lots.csv",
)


def build_onelake_dfs_url(workspace_id: str, lakehouse_id: str, remote_rel_path: str) -> str:
    """Construct an encoded OneLake DFS file URL."""
    cleaned = remote_rel_path.replace("\\", "/").lstrip("/")
    encoded_path = "/".join(urllib.parse.quote(seg, safe="") for seg in cleaned.split("/"))
    return f"{ONELAKE_DFS_BASE}/{workspace_id}/{lakehouse_id}/{encoded_path}"


def _send_with_retry(
    req_factory: Callable[[], urllib.request.Request],
    *,
    opener: Callable[..., Any],
    timeout: int = 120,
    max_retries: int = 4,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, dict[str, str], bytes]:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = req_factory()
        try:
            with opener(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                raw_headers = getattr(resp, "headers", {}) or {}
                hdrs = {str(k).lower(): str(v) for k, v in raw_headers.items()}
                return status, hdrs, resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in _RETRYABLE_STATUS and attempt < max_retries - 1:
                retry_hdr = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_hdr) if retry_hdr else float(2**attempt)
                sleep_fn(min(max(delay, 0.0), 30.0))
                continue
            raise
        except urllib.error.URLError as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                sleep_fn(min(float(2**attempt), 20.0))
                continue
            raise
    raise RuntimeError(f"OneLake request failed: {last_exc}")


def get_remote_file_metadata(
    workspace_id: str,
    lakehouse_id: str,
    remote_rel_path: str,
    token: str,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> tuple[int | None, str | None] | None:
    """Return ``(size_bytes, content_md5_b64)`` via HEAD, or None if not found."""
    url = build_onelake_dfs_url(workspace_id, lakehouse_id, remote_rel_path)

    def _make_req() -> urllib.request.Request:
        return urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
            method="HEAD",
        )

    try:
        _, headers, _ = _send_with_retry(_make_req, opener=opener)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    length_raw = headers.get("content-length")
    size = int(length_raw) if length_raw is not None else None
    md5_b64 = headers.get("content-md5")
    return size, md5_b64


def _file_md5_b64(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return base64.b64encode(digest.digest()).decode("ascii")


def upload_file_to_onelake(
    local_path: Path,
    *,
    workspace_id: str,
    lakehouse_id: str,
    remote_rel_path: str,
    token: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    skip_if_same_size: bool = True,
    require_md5_for_skip: bool = False,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Upload a single local file to OneLake using ADLS Gen2 create/append/flush."""
    src = Path(local_path)
    total_size = src.stat().st_size

    if skip_if_same_size:
        meta = get_remote_file_metadata(
            workspace_id, lakehouse_id, remote_rel_path, token, opener=opener
        )
        if meta is not None:
            remote_size, remote_md5 = meta
            size_matches = remote_size == total_size
            if require_md5_for_skip:
                md5_ok = remote_md5 is not None and remote_md5 == _file_md5_b64(src)
            else:
                md5_ok = remote_md5 is None or remote_md5 == _file_md5_b64(src)
            if size_matches and md5_ok:
                return {
                    "remote_path": remote_rel_path.replace("\\", "/"),
                    "status": "skipped",
                    "bytes": total_size,
                    "chunks": 0,
                }

    base_url = build_onelake_dfs_url(workspace_id, lakehouse_id, remote_rel_path)

    # 1. Create / overwrite file placeholder
    _send_with_retry(
        lambda: urllib.request.Request(
            f"{base_url}?resource=file",
            data=b"",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Length": "0",
            },
            method="PUT",
        ),
        opener=opener,
        sleep_fn=sleep_fn,
    )

    # 2. Stream chunks with explicit position offset
    offset = 0
    chunks = 0
    if total_size > 0:
        with src.open("rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                cur_offset = offset
                cur_buf = buf
                _send_with_retry(
                    lambda off=cur_offset, payload=cur_buf: urllib.request.Request(
                        f"{base_url}?action=append&position={off}",
                        data=payload,
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Length": str(len(payload)),
                            "Content-Type": "application/octet-stream",
                        },
                        method="PATCH",
                    ),
                    opener=opener,
                    sleep_fn=sleep_fn,
                )
                offset += len(buf)
                chunks += 1

    # 3. Flush exact byte length
    _send_with_retry(
        lambda: urllib.request.Request(
            f"{base_url}?action=flush&position={total_size}",
            data=b"",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Length": "0",
            },
            method="PATCH",
        ),
        opener=opener,
        sleep_fn=sleep_fn,
    )

    return {
        "remote_path": remote_rel_path.replace("\\", "/"),
        "status": "uploaded",
        "bytes": total_size,
        "chunks": chunks,
    }


def download_file_from_onelake(
    *,
    workspace_id: str,
    lakehouse_id: str,
    remote_rel_path: str,
    local_path: Path,
    token: str,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Path:
    """Download a file from OneLake Files/ to a local path."""
    url = build_onelake_dfs_url(workspace_id, lakehouse_id, remote_rel_path)
    _, _, body = _send_with_retry(
        lambda: urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        ),
        opener=opener,
    )
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(body)
    return dst


def upload_file_list(
    file_pairs: list[tuple[Path, str]],
    *,
    workspace_id: str,
    lakehouse_id: str,
    token_provider: Callable[[str], str] = get_az_access_token,
    skip_if_same_size: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    max_workers: int = 4,
    always_upload_remote_paths: frozenset[str] = frozenset(
        {f"Files/gold_parquet/{BASELINE_FILENAME}"}
    ),
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Upload multiple (local_path, remote_rel_path) pairs and summarize results.

    Paths listed in ``always_upload_remote_paths`` (by default the freshly generated
    ``local_parity_baseline.json``) are always uploaded even when ``skip_if_same_size``
    is True, preventing stale same-size files when OneLake omits ``Content-MD5``.
    """
    # Pre-warm token cache before spawning workers; each worker calls token_provider so
    # long batches refresh seamlessly when the in-memory token TTL expires.
    token_provider(STORAGE_API_RESOURCE)

    def _upload_one(pair: tuple[Path, str]) -> dict[str, Any]:
        local_path, remote_rel_path = pair
        norm_remote = remote_rel_path.replace("\\", "/").lstrip("/")
        force_this = norm_remote in always_upload_remote_paths
        token = token_provider(STORAGE_API_RESOURCE)
        return upload_file_to_onelake(
            local_path,
            workspace_id=workspace_id,
            lakehouse_id=lakehouse_id,
            remote_rel_path=remote_rel_path,
            token=token,
            chunk_size=chunk_size,
            skip_if_same_size=False if force_this else skip_if_same_size,
            opener=opener,
        )

    if max_workers <= 1 or len(file_pairs) <= 1:
        details = [_upload_one(pair) for pair in file_pairs]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            details = list(pool.map(_upload_one, file_pairs))

    uploaded = sum(1 for d in details if d["status"] == "uploaded")
    skipped = sum(1 for d in details if d["status"] == "skipped")
    total_bytes = sum(int(d["bytes"]) for d in details)
    return {
        "total_files": len(file_pairs),
        "uploaded": uploaded,
        "skipped": skipped,
        "total_bytes": total_bytes,
        "details": details,
    }


def _resolve_workspace_id(env: Mapping[str, str], *, use_repro_workspace: bool = False) -> str:
    """Resolve target Fabric workspace GUID with fail-closed repro switch."""
    key = "FABRIC_REPRO_WORKSPACE_ID" if use_repro_workspace else "FABRIC_WORKSPACE_ID"
    ws_id = env.get(key, "").strip()
    if not ws_id:
        raise ValueError(
            f"{key} is not configured in .env or environment. "
            f"Set {key} before running upload_to_onelake."
        )
    return ws_id


def validate_stage1_gold_parquets(gold_dir: Path) -> dict[str, int]:
    """Preflight-check all 10 required Gold Parquet files and their key columns.

    Returns a sorted ``{stem: row_count}`` map on success, or raises
    ``FileNotFoundError`` / ``ValueError`` with exact regeneration commands.
    """
    missing_items: list[tuple[str, str]] = []
    for filename, cmd in REQUIRED_GOLD_PARQUETS.items():
        if not (gold_dir / filename).is_file():
            missing_items.append((filename, cmd))

    if missing_items:
        lines = [
            f"Missing {len(missing_items)} required Gold Parquet file(s) in {gold_dir}:"
        ]
        remediation_cmds: list[str] = []
        for filename, cmd in missing_items:
            lines.append(f"  - {filename} (generate with: {cmd})")
            if cmd not in remediation_cmds:
                remediation_cmds.append(cmd)
        lines.append("Run the following command(s) before uploading:")
        for cmd in remediation_cmds:
            lines.append(f"  {cmd}")
        raise FileNotFoundError("\n".join(lines))

    row_counts: dict[str, int] = {}
    schema_errors: list[str] = []
    for filename in sorted(REQUIRED_GOLD_PARQUETS):
        pq_path = gold_dir / filename
        try:
            pf = pq.ParquetFile(pq_path)
            col_names = set(pf.schema_arrow.names)
            expected_cols = REQUIRED_GOLD_COLUMNS.get(filename, ())
            missing_cols = [c for c in expected_cols if c not in col_names]
            if missing_cols:
                schema_errors.append(
                    f"{filename}: missing column(s) {missing_cols} "
                    f"(regenerate with: {REQUIRED_GOLD_PARQUETS[filename]})"
                )
            row_counts[pq_path.stem] = int(pf.metadata.num_rows)
        except Exception as exc:
            schema_errors.append(
                f"{filename}: unreadable Parquet ({exc}) "
                f"(regenerate with: {REQUIRED_GOLD_PARQUETS[filename]})"
            )

    if schema_errors:
        raise ValueError(
            "Gold Parquet preflight schema check failed:\n  - " + "\n  - ".join(schema_errors)
        )
    return row_counts


def build_local_parity_baseline(
    gold_dir: Path,
    raw_data_root: Path | None = None,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministically build ``local_parity_baseline.json`` matching ``nb_01_build_gold_a1``.

    Validates all 10 required Gold Parquets and the raw orders / production-lots CSVs,
    computes every metric checked by ``nb_01_build_gold_a1``, and optionally writes the
    JSON file to ``output_path``.
    """
    gold_path = Path(gold_dir)
    raw_root = Path(raw_data_root) if raw_data_root is not None else DEFAULT_RAW_DATA_ROOT

    gold_parquet_rows = validate_stage1_gold_parquets(gold_path)

    missing_raw = [rel for rel in _BASELINE_RAW_FILES if not (raw_root / rel).is_file()]
    if missing_raw:
        raise FileNotFoundError(
            f"Missing {len(missing_raw)} required raw Contoso CSV file(s) under {raw_root}: "
            f"{missing_raw}. Run `{_CMD_EXPLORE}` or pass `--raw-data-root`."
        )

    order_frames = [
        pd.read_csv(
            raw_root / rel,
            usecols=["order_status", "total_incl_tax", "subtotal_excl_tax"],
        )
        for rel in (
            "01_retail_ec/orders/orders_2024.csv",
            "01_retail_ec/orders/orders_2025.csv",
            "01_retail_ec/orders/orders_2026.csv",
        )
    ]
    orders_df = pd.concat(order_frames, ignore_index=True)
    completed_orders = orders_df[orders_df["order_status"] == "完了"]

    recon_df = pd.read_parquet(
        gold_path / "fact_store_daily_reconciliation.parquet",
        columns=["closure_id", "closure_reason", "post_close_order_count"],
    )
    reason_str = recon_df["closure_reason"].fillna("").astype(str)
    rain16_mask = reason_str.str.contains("大雨", regex=False) & reason_str.str.contains(
        "16", regex=False
    )
    rain16_df = recon_df[rain16_mask]
    nye17_df = recon_df[reason_str.str.contains("大晦日", regex=False)]
    cl0040_df = recon_df[recon_df["closure_id"] == "CL0040"]

    lots_df = pd.read_csv(
        raw_root / "02_manufacturing_iot/production_lots.csv",
        usecols=["hold_status", "produced_qty"],
    )
    recall_lots = lots_df[lots_df["hold_status"] == "回収・交換対象"]

    residual_df = pd.read_parquet(
        gold_path / "fact_weather_sales_residual.parquet",
        columns=["store_id", "sales_date", "operating_status", "residual_jpy", "residual_z"],
    )
    open_residual = residual_df[residual_df["operating_status"] == "open"].copy()
    open_residual["residual_z"] = pd.to_numeric(open_residual["residual_z"], errors="coerce")
    open_residual["residual_jpy"] = pd.to_numeric(open_residual["residual_jpy"], errors="coerce")
    open_residual_valid = open_residual.dropna(subset=["residual_z", "residual_jpy"])

    top_pos_df = open_residual_valid.sort_values(
        by=["residual_z", "store_id", "sales_date"],
        ascending=[False, True, True],
    ).head(3)
    top_neg_df = open_residual_valid.sort_values(
        by=["residual_z", "store_id", "sales_date"],
        ascending=[True, True, True],
    ).head(3)

    def _format_residual_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "store_id": str(row.store_id),
                "sales_date": str(row.sales_date),
                "residual_jpy": round(float(row.residual_jpy), 2),
                "residual_z": round(float(row.residual_z), 4),
            }
            for row in frame.itertuples(index=False)
        ]

    baseline: dict[str, Any] = {
        "orders_total_rows": int(len(orders_df)),
        "orders_completed_rows": int(len(completed_orders)),
        "orders_completed_total_incl_tax_jpy": round(
            float(completed_orders["total_incl_tax"].sum()), 2
        ),
        "orders_completed_total_excl_tax_jpy": round(
            float(completed_orders["subtotal_excl_tax"].sum()), 2
        ),
        "rain16_store_days": int(len(rain16_df)),
        "rain16_days_with_post_close_orders": int(
            (rain16_df["post_close_order_count"].fillna(0) > 0).sum()
        ),
        "rain16_post_close_order_sum": int(rain16_df["post_close_order_count"].fillna(0).sum()),
        "nye17_store_days": int(len(nye17_df)),
        "nye17_days_with_post_close_orders": int(
            (nye17_df["post_close_order_count"].fillna(0) > 0).sum()
        ),
        "nye17_post_close_order_sum": int(nye17_df["post_close_order_count"].fillna(0).sum()),
        "cl0040_post_close_orders": int(cl0040_df["post_close_order_count"].fillna(0).sum()),
        "rst02_recall_lots": int(len(recall_lots)),
        "rst02_recall_qty": int(recall_lots["produced_qty"].fillna(0).sum()),
        "text_entity_link_rows": int(gold_parquet_rows["text_entity_link"]),
        "jma_daily_observations_rows": int(gold_parquet_rows["jma_daily_observations"]),
        "weather_residual_rows": int(gold_parquet_rows["fact_weather_sales_residual"]),
        "weather_residual_open_rows": int(len(open_residual)),
        "weather_residual_top_pos": _format_residual_rows(top_pos_df),
        "weather_residual_top_neg": _format_residual_rows(top_neg_df),
        "gold_parquet_rows": gold_parquet_rows,
    }

    if output_path is not None:
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return baseline


def collect_stage1_upload_manifest(
    *,
    raw_data_root: Path,
    gold_dir: Path,
    gold_300_path: Path,
    require_baseline: bool = True,
    auto_generate_baseline: bool = False,
) -> list[tuple[Path, str]]:
    """Build and preflight-validate the Stage 1 raw Contoso + Gold Parquet upload manifest."""
    pairs: list[tuple[Path, str]] = []

    raw_rel_files = [
        "00_common/calendar.csv",
        "01_retail_ec/stores.csv",
        "01_retail_ec/products.csv",
        "01_retail_ec/product_price_history.csv",
        "01_retail_ec/customers.csv",
        "01_retail_ec/subscriptions.csv",
        "01_retail_ec/store_closures.csv",
        "01_retail_ec/promotions.csv",
        "01_retail_ec/orders/orders_2024.csv",
        "01_retail_ec/orders/orders_2025.csv",
        "01_retail_ec/orders/orders_2026.csv",
        "01_retail_ec/order_lines/order_lines_2024.csv",
        "01_retail_ec/order_lines/order_lines_2025.csv",
        "01_retail_ec/order_lines/order_lines_2026.csv",
        "02_manufacturing_iot/equipment.csv",
        "02_manufacturing_iot/failure_history.csv",
        "02_manufacturing_iot/production_lots.csv",
        "02_manufacturing_iot/sensor_definitions.csv",
        "04_hr_attendance/departments.csv",
        "04_hr_attendance/employees.csv",
        "04_hr_attendance/attendance.csv",
        "04_hr_attendance/overtime_requests.csv",
        "04_hr_attendance/resignations.csv",
        "05_facility_energy/sites.csv",
        "05_facility_energy/hvac_settings_log.csv",
        "05_facility_energy/energy_usage_30min/energy_usage_30min_2024.csv",
        "05_facility_energy/energy_usage_30min/energy_usage_30min_2025.csv",
        "05_facility_energy/energy_usage_30min/energy_usage_30min_2026.csv",
        "06_customer_support/inquiries.csv",
        "06_customer_support/inquiries.jsonl",
        "08_app_logs/app_releases.csv",
    ]
    missing_entries: list[tuple[str, str]] = []
    for rel in raw_rel_files:
        p = raw_data_root / rel
        if not p.is_file():
            missing_entries.append((f"raw/{rel}", _CMD_EXPLORE))
            continue
        pairs.append((p, f"Files/raw/contoso/{rel}"))

    # Equipment IoT sensor readings (2026-06..2026-09 cover GRD-01, RST-02, CMP-01, CHL-01)
    iot_dir = raw_data_root / "02_manufacturing_iot/sensor_readings"
    iot_files = sorted(iot_dir.glob("*.csv")) if iot_dir.is_dir() else []
    if not iot_files:
        missing_entries.append(("raw/02_manufacturing_iot/sensor_readings/*.csv", _CMD_EXPLORE))
    for csv_path in iot_files:
        pairs.append(
            (
                csv_path,
                f"Files/raw/contoso/02_manufacturing_iot/sensor_readings/{csv_path.name}",
            )
        )

    # Preflight all 10 required Gold Parquets
    missing_gold: list[tuple[str, str]] = []
    for filename, cmd in REQUIRED_GOLD_PARQUETS.items():
        if not (gold_dir / filename).is_file():
            missing_gold.append((f"{gold_dir}/{filename}", cmd))
    missing_entries.extend(missing_gold)

    # 300-item audited inquiry gold benchmark set (for nb_02_ai_functions_300)
    if not gold_300_path.is_file():
        missing_entries.append(
            (
                str(gold_300_path),
                "Ensure repository file foundry/eval/axis_a/inquiry_gold_300.jsonl exists",
            )
        )
    else:
        pairs.append((gold_300_path, "Files/gold_parquet/inquiry_gold_300.jsonl"))

    baseline_json = gold_dir / BASELINE_FILENAME
    baseline_cmd = (
        f"uv run python -m scripts.fabric.upload_to_onelake --generate-baseline "
        f"--raw-data-root {raw_data_root} --gold-dir {gold_dir}"
    )

    if missing_entries:
        if require_baseline and not auto_generate_baseline and not baseline_json.is_file():
            missing_entries.append((str(baseline_json), baseline_cmd))
        lines = [f"Missing {len(missing_entries)} required Stage 1 upload file(s):"]
        remediation_cmds: list[str] = []
        for path_label, cmd in missing_entries[:15]:
            lines.append(f"  - {path_label}")
            if cmd not in remediation_cmds:
                remediation_cmds.append(cmd)
        if len(missing_entries) > 15:
            lines.append(f"  ... and {len(missing_entries) - 15} more missing file(s).")
            for _, cmd in missing_entries[15:]:
                if cmd not in remediation_cmds:
                    remediation_cmds.append(cmd)
        lines.append("Run the following command(s) to generate missing inputs:")
        for cmd in remediation_cmds:
            lines.append(f"  {cmd}")
        raise FileNotFoundError("\n".join(lines))

    # Schema-validate all 10 required Gold Parquets before upload
    validate_stage1_gold_parquets(gold_dir)

    if auto_generate_baseline:
        build_local_parity_baseline(
            gold_dir,
            raw_data_root=raw_data_root,
            output_path=baseline_json,
        )
    elif baseline_json.is_file():
        baseline_obj = json.loads(baseline_json.read_text(encoding="utf-8"))
        missing_keys = [k for k in REQUIRED_BASELINE_KEYS if k not in baseline_obj]
        if missing_keys:
            raise ValueError(
                f"{baseline_json} is missing required parity key(s) {missing_keys}. "
                f"Regenerate with: {baseline_cmd}"
            )
    elif require_baseline:
        raise FileNotFoundError(
            f"Missing required Stage 1 upload file: {baseline_json}\n"
            f"Generate it with:\n  {baseline_cmd}"
        )

    for pq_path in sorted(gold_dir.glob("*.parquet")):
        pairs.append((pq_path, f"Files/gold_parquet/{pq_path.name}"))
    if baseline_json.is_file():
        pairs.append((baseline_json, f"Files/gold_parquet/{BASELINE_FILENAME}"))

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight-validate Stage 1 raw + Gold Parquet inputs, generate "
            "local_parity_baseline.json, and upload them to Microsoft Fabric OneLake."
        )
    )
    parser.add_argument("--raw-data-root", type=Path, default=DEFAULT_RAW_DATA_ROOT)
    parser.add_argument("--gold-dir", type=Path, default=Path("data/processed/gold"))
    parser.add_argument(
        "--gold-300", type=Path, default=Path("foundry/eval/axis_a/inquiry_gold_300.jsonl")
    )
    parser.add_argument(
        "--generate-baseline",
        action="store_true",
        help=(
            "Generate data/processed/gold/local_parity_baseline.json deterministically "
            "and exit without uploading to OneLake."
        ),
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate all Stage 1 files and schemas without uploading to OneLake.",
    )
    parser.add_argument(
        "--use-repro-workspace",
        action="store_true",
        help="Target FABRIC_REPRO_WORKSPACE_ID instead of FABRIC_WORKSPACE_ID.",
    )
    parser.add_argument("--force", action="store_true", help="Re-upload even when sizes match.")
    args = parser.parse_args()

    if args.generate_baseline:
        baseline_path = args.gold_dir / BASELINE_FILENAME
        baseline = build_local_parity_baseline(
            args.gold_dir,
            raw_data_root=args.raw_data_root,
            output_path=baseline_path,
        )
        print(
            json.dumps(
                {
                    "baseline_path": str(baseline_path),
                    "gold_parquet_count": len(baseline["gold_parquet_rows"]),
                    "orders_total_rows": baseline["orders_total_rows"],
                    "weather_residual_rows": baseline["weather_residual_rows"],
                    "text_entity_link_rows": baseline["text_entity_link_rows"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    pairs = collect_stage1_upload_manifest(
        raw_data_root=args.raw_data_root,
        gold_dir=args.gold_dir,
        gold_300_path=args.gold_300,
        require_baseline=True,
        auto_generate_baseline=True,
    )
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "preflight_passed": True,
                    "total_files": len(pairs),
                    "baseline_path": str(args.gold_dir / BASELINE_FILENAME),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    env = load_fabric_env()
    ws_id = _resolve_workspace_id(env, use_repro_workspace=args.use_repro_workspace)
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    summary = upload_file_list(
        pairs,
        workspace_id=ws_id,
        lakehouse_id=lh_id,
        skip_if_same_size=not args.force,
    )
    print(
        json.dumps(
            {
                "total_files": summary["total_files"],
                "uploaded": summary["uploaded"],
                "skipped": summary["skipped"],
                "total_bytes": summary["total_bytes"],
                "baseline_generated": str(args.gold_dir / BASELINE_FILENAME),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
