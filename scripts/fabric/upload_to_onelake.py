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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.fabric import STORAGE_API_RESOURCE, get_az_access_token, load_fabric_env

ONELAKE_DFS_BASE = "https://onelake.dfs.fabric.microsoft.com"
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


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
) -> dict[str, Any]:
    """Upload multiple (local_path, remote_rel_path) pairs and summarize results."""
    # Pre-warm token cache before spawning workers; each worker calls token_provider so
    # long batches refresh seamlessly when the in-memory token TTL expires.
    token_provider(STORAGE_API_RESOURCE)

    def _upload_one(pair: tuple[Path, str]) -> dict[str, Any]:
        local_path, remote_rel_path = pair
        token = token_provider(STORAGE_API_RESOURCE)
        return upload_file_to_onelake(
            local_path,
            workspace_id=workspace_id,
            lakehouse_id=lakehouse_id,
            remote_rel_path=remote_rel_path,
            token=token,
            chunk_size=chunk_size,
            skip_if_same_size=skip_if_same_size,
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


def collect_stage1_upload_manifest(
    *,
    raw_data_root: Path,
    gold_dir: Path,
    gold_300_path: Path,
) -> list[tuple[Path, str]]:
    """Build the curated list of Stage 1 raw Contoso + Gold Parquet files to upload."""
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
    missing: list[str] = []
    for rel in raw_rel_files:
        p = raw_data_root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        pairs.append((p, f"Files/raw/contoso/{rel}"))

    # Equipment IoT sensor readings (2026-06..2026-09 cover GRD-01, RST-02, CMP-01, CHL-01)
    iot_dir = raw_data_root / "02_manufacturing_iot/sensor_readings"
    iot_files = sorted(iot_dir.glob("*.csv")) if iot_dir.is_dir() else []
    if not iot_files:
        missing.append("02_manufacturing_iot/sensor_readings/*.csv")
    for csv_path in iot_files:
        pairs.append(
            (
                csv_path,
                f"Files/raw/contoso/02_manufacturing_iot/sensor_readings/{csv_path.name}",
            )
        )

    # All generated Gold Parquets + parity baseline JSON
    gold_parquets = sorted(gold_dir.glob("*.parquet")) if gold_dir.is_dir() else []
    if not gold_parquets:
        missing.append(f"{gold_dir}/*.parquet")
    for pq_path in gold_parquets:
        pairs.append((pq_path, f"Files/gold_parquet/{pq_path.name}"))
    baseline_json = gold_dir / "local_parity_baseline.json"
    if baseline_json.is_file():
        pairs.append((baseline_json, "Files/gold_parquet/local_parity_baseline.json"))

    # 300-item audited inquiry gold benchmark set (for nb_02_ai_functions_300)
    if not gold_300_path.is_file():
        missing.append(str(gold_300_path))
    else:
        pairs.append((gold_300_path, "Files/gold_parquet/inquiry_gold_300.jsonl"))

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} required Stage 1 upload file(s): {missing[:5]}"
        )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Contoso raw + Gold Parquet to OneLake.")
    parser.add_argument("--raw-data-root", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, default=Path("data/processed/gold"))
    parser.add_argument(
        "--gold-300", type=Path, default=Path("foundry/eval/axis_a/inquiry_gold_300.jsonl")
    )
    parser.add_argument("--force", action="store_true", help="Re-upload even when sizes match.")
    args = parser.parse_args()

    env = load_fabric_env()
    ws_id = env["FABRIC_WORKSPACE_ID"]
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    pairs = collect_stage1_upload_manifest(
        raw_data_root=args.raw_data_root,
        gold_dir=args.gold_dir,
        gold_300_path=args.gold_300,
    )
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
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
