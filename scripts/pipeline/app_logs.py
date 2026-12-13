"""App event log deduplication, v4/v5 schema unification, and payment funnel analytics.

Handles Contoso Coffee `08_app_logs/events/*.jsonl`:
  - Deduplicates duplicate `event_id` entries (preserving first occurrence).
  - Unifies v5 nested schema and v4.9.3 flat schema (UNIX epoch ms, combined `os`)
    plus v4/v5 `Android 15` platform string anomalies into primitive Gold columns.
  - Detects and corrects mislabeled trailing `Z` timestamps stamped in JST.
  - Computes session-level payment funnel metrics (`add_payment_info` -> `error` / `purchase`).
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.contoso.download import ensure_dataset
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.pipeline.gold_schema import write_gold_parquet

DEFAULT_GOLD_DIR = Path("data/processed/gold")
JST = timezone(timedelta(hours=9))
_OS_FAMILY_CANON = {"android": "Android", "ios": "iOS"}
_V4_ITEM_QTY_RE = re.compile(r"x(\d+)$", re.IGNORECASE)
_Z_MISLABEL_MIN_FUTURE_SECONDS = -18000.0  # UTC parse is >5h ahead of received_at
_Z_MISLABEL_FIXED_MIN_SECONDS = -60.0  # Allow <=60s clock skew after +09:00 fix
_Z_MISLABEL_FIXED_MAX_SECONDS = 18000.0  # Allow <=5h offline delivery lag after +09:00 fix


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def normalize_os_fields(
    platform: str | None,
    os_version: str | None = None,
) -> tuple[str | None, str | None]:
    """Split combined OS strings (e.g. 'Android 15', 'iOS 26.6') into (os_family, os_version)."""
    plat_clean = str(platform).strip() if platform is not None else ""
    ver_clean = str(os_version).strip() if os_version is not None else ""

    if not plat_clean:
        return (None, ver_clean or None)

    parts = plat_clean.split(None, 1)
    raw_family = parts[0]
    extracted_ver = parts[1].strip() if len(parts) > 1 else ""

    family = _OS_FAMILY_CANON.get(raw_family.lower(), raw_family)
    final_ver = ver_clean or extracted_ver or None
    return (family, final_ver)


def _count_purchase_items(items_val: Any) -> int | None:
    if items_val is None:
        return None
    if isinstance(items_val, list):
        if not items_val:
            return 0
        total = 0
        for item in items_val:
            if isinstance(item, dict):
                qty = item.get("quantity", 1)
                total += int(qty) if qty is not None else 1
            else:
                total += 1
        return total
    if isinstance(items_val, str):
        text = items_val.strip()
        if not text:
            return None
        total = 0
        for token in text.split(","):
            tok = token.strip()
            if not tok:
                continue
            m = _V4_ITEM_QTY_RE.search(tok)
            total += int(m.group(1)) if m else 1
        return total
    return None


def _parse_v5_timestamps(
    raw_event_ts: str | None,
    raw_received_at: str | None,
) -> tuple[str, str, str | None, bool]:
    if not raw_event_ts:
        raise ValueError("v5 app event is missing event_timestamp.")
    et = datetime.fromisoformat(raw_event_ts).astimezone(JST)
    rt = datetime.fromisoformat(raw_received_at).astimezone(JST) if raw_received_at else None

    tz_corrected = False
    if raw_event_ts.endswith("Z") and rt is not None:
        raw_delta = (rt - et).total_seconds()
        if raw_delta < _Z_MISLABEL_MIN_FUTURE_SECONDS:
            candidate_jst = datetime.fromisoformat(raw_event_ts[:-1] + "+09:00")
            fixed_delta = (rt - candidate_jst).total_seconds()
            if _Z_MISLABEL_FIXED_MIN_SECONDS <= fixed_delta <= _Z_MISLABEL_FIXED_MAX_SECONDS:
                et = candidate_jst
                tz_corrected = True

    return (
        et.date().isoformat(),
        et.isoformat(timespec="milliseconds"),
        rt.isoformat(timespec="milliseconds") if rt is not None else None,
        tz_corrected,
    )


def _parse_v4_timestamp(ts_ms: Any) -> tuple[str, str]:
    if ts_ms is None:
        raise ValueError("v4 app event is missing ts (UNIX epoch ms).")
    et = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=UTC).astimezone(JST)
    return (et.date().isoformat(), et.isoformat(timespec="milliseconds"))


def normalize_app_event_records(
    records: Iterable[tuple[str, dict[str, Any]]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate and unify v5/v4 app event records into a primitive Gold DataFrame.

    Each item in `records` is `(file_date, parsed_json_object)`.
    Returns `(events_df, metrics_dict)`.
    """
    seen_ids: set[str] = set()
    rows: list[dict[str, Any]] = []

    raw_events = 0
    duplicate_events_removed = 0
    v5_events_raw = 0
    v4_events_raw = 0
    tz_corrected_events = 0
    platform_os_split_events = 0

    for file_date, obj in records:
        raw_events += 1
        is_v5 = obj.get("schema_version") == "5"
        if is_v5:
            v5_events_raw += 1
            event_id = obj.get("event_id")
        else:
            v4_events_raw += 1
            event_id = obj.get("eventId")

        if not event_id:
            raise ValueError(f"Missing event_id in record from file_date={file_date!r}.")
        eid = str(event_id)
        if eid in seen_ids:
            duplicate_events_removed += 1
            continue
        seen_ids.add(eid)

        if is_v5:
            user = obj.get("user") or {}
            sess = obj.get("session") or {}
            screen = obj.get("screen") or {}
            dev = obj.get("device") or {}
            geo = obj.get("geo") or {}
            params = obj.get("params") or {}

            event_date, event_ts_jst, recv_ts_jst, tz_fixed = _parse_v5_timestamps(
                obj.get("event_timestamp"), obj.get("received_at")
            )
            if tz_fixed:
                tz_corrected_events += 1

            raw_plat = dev.get("platform")
            raw_os_ver = dev.get("os_version")
            if raw_plat is not None and " " in str(raw_plat).strip():
                platform_os_split_events += 1
            os_family, os_version = normalize_os_fields(raw_plat, raw_os_ver)

            order_val = params.get("value")
            if order_val is None:
                order_val = params.get("cart_value")

            rows.append(
                {
                    "event_id": eid,
                    "source_schema": "v5",
                    "file_date": str(file_date),
                    "event_date": event_date,
                    "event_timestamp_jst": event_ts_jst,
                    "received_at_jst": recv_ts_jst,
                    "tz_corrected": tz_fixed,
                    "event_name": obj.get("event_name"),
                    "anonymous_id": user.get("anonymous_id"),
                    "member_id_hash": user.get("member_id_hash"),
                    "is_logged_in": user.get("is_logged_in"),
                    "session_id": _clean_optional_str(sess.get("session_id")),
                    "session_seq": sess.get("session_seq"),
                    "traffic_source": sess.get("traffic_source"),
                    "screen_name": screen.get("name"),
                    "previous_screen": screen.get("previous"),
                    "os_family": os_family,
                    "os_version": os_version,
                    "device_model": dev.get("model"),
                    "app_version": dev.get("app_version"),
                    "locale": dev.get("locale"),
                    "prefecture": geo.get("prefecture"),
                    "product_id": params.get("product_id"),
                    "order_id": params.get("order_id"),
                    "store_id": params.get("store_id"),
                    "coupon_code": params.get("coupon_code"),
                    "payment_method": params.get("payment_method"),
                    "order_value_jpy": order_val,
                    "purchase_item_count": _count_purchase_items(params.get("items")),
                    "error_code": params.get("error_code"),
                    "error_message": params.get("error_message"),
                    "retry_count": params.get("retry_count"),
                }
            )
        else:
            event_date, event_ts_jst = _parse_v4_timestamp(obj.get("ts"))
            raw_os = obj.get("os")
            if raw_os is not None and " " in str(raw_os).strip():
                platform_os_split_events += 1
            os_family, os_version = normalize_os_fields(raw_os, None)
            rows.append(
                {
                    "event_id": eid,
                    "source_schema": "v4",
                    "file_date": str(file_date),
                    "event_date": event_date,
                    "event_timestamp_jst": event_ts_jst,
                    "received_at_jst": None,
                    "tz_corrected": False,
                    "event_name": obj.get("name"),
                    "anonymous_id": obj.get("uid"),
                    "member_id_hash": obj.get("memberHash"),
                    "is_logged_in": obj.get("memberHash") is not None,
                    "session_id": _clean_optional_str(obj.get("sid")),
                    "session_seq": None,
                    "traffic_source": None,
                    "screen_name": obj.get("screenName"),
                    "previous_screen": None,
                    "os_family": os_family,
                    "os_version": os_version,
                    "device_model": None,
                    "app_version": obj.get("appVer"),
                    "locale": None,
                    "prefecture": None,
                    "product_id": obj.get("itemId"),
                    "order_id": obj.get("orderNo"),
                    "store_id": obj.get("store"),
                    "coupon_code": obj.get("coupon"),
                    "payment_method": None,
                    "order_value_jpy": obj.get("amount"),
                    "purchase_item_count": _count_purchase_items(obj.get("items")),
                    "error_code": obj.get("err"),
                    "error_message": None,
                    "retry_count": None,
                }
            )

    cols = [
        "event_id",
        "source_schema",
        "file_date",
        "event_date",
        "event_timestamp_jst",
        "received_at_jst",
        "tz_corrected",
        "event_name",
        "anonymous_id",
        "member_id_hash",
        "is_logged_in",
        "session_id",
        "session_seq",
        "traffic_source",
        "screen_name",
        "previous_screen",
        "os_family",
        "os_version",
        "device_model",
        "app_version",
        "locale",
        "prefecture",
        "product_id",
        "order_id",
        "store_id",
        "coupon_code",
        "payment_method",
        "order_value_jpy",
        "purchase_item_count",
        "error_code",
        "error_message",
        "retry_count",
    ]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    str_cols = [
        "event_id",
        "source_schema",
        "file_date",
        "event_date",
        "event_timestamp_jst",
        "received_at_jst",
        "event_name",
        "anonymous_id",
        "member_id_hash",
        "session_id",
        "traffic_source",
        "screen_name",
        "previous_screen",
        "os_family",
        "os_version",
        "device_model",
        "app_version",
        "locale",
        "prefecture",
        "product_id",
        "order_id",
        "store_id",
        "coupon_code",
        "payment_method",
        "error_code",
        "error_message",
    ]
    for c in str_cols:
        df[c] = df[c].astype("string")
    for c in ("session_seq", "order_value_jpy", "purchase_item_count", "retry_count"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in ("tz_corrected", "is_logged_in"):
        df[c] = df[c].astype("boolean")

    metrics = {
        "raw_events": raw_events,
        "duplicate_events_removed": duplicate_events_removed,
        "dedup_events": len(df),
        "v5_events_raw": v5_events_raw,
        "v4_events_raw": v4_events_raw,
        "tz_corrected_events": tz_corrected_events,
        "platform_os_split_events": platform_os_split_events,
    }
    return df, metrics


def load_and_normalize_app_events(events_dir: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read all `*.jsonl` event log files in `events_dir` and normalize them."""
    root = Path(events_dir)
    paths = sorted(root.glob("*.jsonl"))

    def _iter_records() -> Iterable[tuple[str, dict[str, Any]]]:
        for path in paths:
            file_date = path.stem.replace("app_events_", "")
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if stripped:
                        yield (file_date, json.loads(stripped))

    return normalize_app_event_records(_iter_records())


def _empty_funnel_df(group_cols: list[str]) -> pd.DataFrame:
    out_cols = [
        "funnel_key",
        *group_cols,
        "payment_info_sessions",
        "error_sessions",
        "purchase_sessions",
        "completed_payment_sessions",
        "payment_completion_rate",
        "add_payment_events",
        "error_events",
        "timeout_error_events",
        "purchase_events",
    ]
    empty = pd.DataFrame(columns=out_cols)
    for c in ("funnel_key", *group_cols):
        empty[c] = empty[c].astype("string")
    for c in (
        "payment_info_sessions",
        "error_sessions",
        "purchase_sessions",
        "completed_payment_sessions",
        "add_payment_events",
        "error_events",
        "timeout_error_events",
        "purchase_events",
    ):
        empty[c] = empty[c].astype("Int64")
    empty["payment_completion_rate"] = empty["payment_completion_rate"].astype("Float64")
    return empty


def _build_session_and_event_frames(
    events_df: pd.DataFrame,
    *,
    date_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate cross-midnight sessions first so session completion is never split at midnight.

    Returns `(sessions_df, events_attributed_df)` where each valid session is assigned a
    canonical `session_date` (earliest `add_payment_info` date, or earliest funnel event date).
    """
    funnel_events = {"add_payment_info", "error", "purchase"}
    sub = events_df[events_df["event_name"].isin(funnel_events)].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    sub["os_family"] = sub["os_family"].astype("string").fillna("unknown")
    sub["app_version"] = sub["app_version"].astype("string").fillna("unknown")
    sub[date_col] = sub[date_col].astype("string").fillna("unknown")

    sid_series = sub["session_id"].astype("string").str.strip()
    sub["_clean_sid"] = sid_series.where(sid_series.notna() & (sid_series != ""), pd.NA)

    valid = sub[sub["_clean_sid"].notna()].copy()
    if valid.empty:
        sessions_df = pd.DataFrame(
            columns=[
                "_clean_sid",
                "os_family",
                "app_version",
                "session_date",
                "has_pay",
                "has_err",
                "has_pur",
                "is_completed",
            ]
        )
        sub["session_date"] = sub[date_col]
        return sessions_df, sub

    valid["_is_pay"] = valid["event_name"] == "add_payment_info"
    valid["_is_err"] = valid["event_name"] == "error"
    valid["_is_pur"] = valid["event_name"] == "purchase"
    valid["_pay_date"] = valid[date_col].where(valid["_is_pay"], pd.NA)

    sessions_df = valid.groupby(["_clean_sid", "os_family", "app_version"], as_index=False).agg(
        first_pay_date=("_pay_date", "min"),
        first_event_date=(date_col, "min"),
        has_pay=("_is_pay", "any"),
        has_err=("_is_err", "any"),
        has_pur=("_is_pur", "any"),
    )
    sessions_df["session_date"] = sessions_df["first_pay_date"].fillna(
        sessions_df["first_event_date"]
    )
    sessions_df["is_completed"] = sessions_df["has_pay"] & sessions_df["has_pur"]

    attributed = sub.merge(
        sessions_df[["_clean_sid", "os_family", "app_version", "session_date"]],
        on=["_clean_sid", "os_family", "app_version"],
        how="left",
    )
    attributed["session_date"] = attributed["session_date"].fillna(attributed[date_col])
    return sessions_df, attributed


def compute_payment_funnel(
    events_df: pd.DataFrame,
    *,
    date_col: str = "event_date",
    group_by_date: bool = True,
) -> pd.DataFrame:
    """Aggregate session-level payment funnel (`add_payment_info` -> `error` / `purchase`).

    Sessions spanning midnight are aggregated before assigning them to their payment-start
    `date_col` so completions crossing 00:00 are preserved. Events missing `session_id`
    are still counted in event metrics while excluded from session counts.
    """
    group_cols = (
        [date_col, "os_family", "app_version"] if group_by_date else ["os_family", "app_version"]
    )
    sessions_df, attributed = _build_session_and_event_frames(events_df, date_col=date_col)
    if attributed.empty:
        return _empty_funnel_df(group_cols)

    # Align grouping date column to session_date for both session and event aggregates
    ev_df = attributed.copy()
    ev_df[date_col] = ev_df["session_date"]
    ev_df["_is_pay"] = ev_df["event_name"] == "add_payment_info"
    ev_df["_is_err"] = ev_df["event_name"] == "error"
    ev_df["_is_timeout"] = ev_df["_is_err"] & (ev_df["error_code"] == "PAYMENT_SDK_TIMEOUT")
    ev_df["_is_pur"] = ev_df["event_name"] == "purchase"

    ev_agg = ev_df.groupby(group_cols, as_index=False).agg(
        add_payment_events=("_is_pay", "sum"),
        error_events=("_is_err", "sum"),
        timeout_error_events=("_is_timeout", "sum"),
        purchase_events=("_is_pur", "sum"),
    )

    if not sessions_df.empty:
        s_df = sessions_df.copy()
        s_df[date_col] = s_df["session_date"]
        s_agg = s_df.groupby(group_cols, as_index=False).agg(
            payment_info_sessions=("has_pay", "sum"),
            error_sessions=("has_err", "sum"),
            purchase_sessions=("has_pur", "sum"),
            completed_payment_sessions=("is_completed", "sum"),
        )
        merged = ev_agg.merge(s_agg, on=group_cols, how="left")
    else:
        merged = ev_agg.copy()
        for c in (
            "payment_info_sessions",
            "error_sessions",
            "purchase_sessions",
            "completed_payment_sessions",
        ):
            merged[c] = 0

    for c in (
        "payment_info_sessions",
        "error_sessions",
        "purchase_sessions",
        "completed_payment_sessions",
        "add_payment_events",
        "error_events",
        "timeout_error_events",
        "purchase_events",
    ):
        merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0).astype("Int64")

    rates: list[float | None] = []
    for pay_s, comp_s in zip(
        merged["payment_info_sessions"], merged["completed_payment_sessions"], strict=True
    ):
        rates.append(round(int(comp_s) / int(pay_s), 4) if int(pay_s) > 0 else None)
    merged["payment_completion_rate"] = pd.Series(rates, index=merged.index, dtype="Float64")
    merged["funnel_key"] = (
        merged[group_cols].astype(str).agg("_".join, axis=1).astype("string")
    )

    out_cols = [
        "funnel_key",
        *group_cols,
        "payment_info_sessions",
        "error_sessions",
        "purchase_sessions",
        "completed_payment_sessions",
        "payment_completion_rate",
        "add_payment_events",
        "error_events",
        "timeout_error_events",
        "purchase_events",
    ]
    out = merged[out_cols].sort_values(group_cols).reset_index(drop=True)
    for c in ("funnel_key", *group_cols):
        out[c] = out[c].astype("string")
    return out


def summarize_payment_funnel_window(
    events_df: pd.DataFrame,
    *,
    start_date: str,
    end_date: str,
    os_family: str | None = None,
    app_version: str | None = None,
    date_col: str = "event_date",
) -> dict[str, Any]:
    """Summarize session-level payment funnel metrics over a closed date window.

    Uses the same cross-midnight session attribution (`session_date`) as `compute_payment_funnel`.
    """
    sessions_df, attributed = _build_session_and_event_frames(events_df, date_col=date_col)
    if attributed.empty:
        return {
            "start_date": start_date,
            "end_date": end_date,
            "os_family": os_family,
            "app_version": app_version,
            "payment_info_sessions": 0,
            "error_sessions": 0,
            "purchase_sessions": 0,
            "completed_payment_sessions": 0,
            "payment_completion_rate": None,
            "add_payment_events": 0,
            "error_events": 0,
            "timeout_error_events": 0,
            "purchase_events": 0,
        }

    ev_mask = attributed["session_date"].between(start_date, end_date)
    if os_family is not None:
        ev_mask &= attributed["os_family"] == os_family
    if app_version is not None:
        ev_mask &= attributed["app_version"] == app_version
    ev_win = attributed[ev_mask]

    if not sessions_df.empty:
        s_mask = sessions_df["session_date"].between(start_date, end_date)
        if os_family is not None:
            s_mask &= sessions_df["os_family"] == os_family
        if app_version is not None:
            s_mask &= sessions_df["app_version"] == app_version
        s_win = sessions_df[s_mask]
        pay_s = int(s_win["has_pay"].sum())
        err_s = int(s_win["has_err"].sum())
        pur_s = int(s_win["has_pur"].sum())
        comp_s = int(s_win["is_completed"].sum())
    else:
        pay_s = err_s = pur_s = comp_s = 0

    err_ev = ev_win[ev_win["event_name"] == "error"]
    rate = round(comp_s / pay_s, 4) if pay_s > 0 else None
    return {
        "start_date": start_date,
        "end_date": end_date,
        "os_family": os_family,
        "app_version": app_version,
        "payment_info_sessions": pay_s,
        "error_sessions": err_s,
        "purchase_sessions": pur_s,
        "completed_payment_sessions": comp_s,
        "payment_completion_rate": rate,
        "add_payment_events": int((ev_win["event_name"] == "add_payment_info").sum()),
        "error_events": int(len(err_ev)),
        "timeout_error_events": int((err_ev["error_code"] == "PAYMENT_SDK_TIMEOUT").sum()),
        "purchase_events": int((ev_win["event_name"] == "purchase").sum()),
    }


def run_app_logs_pipeline(
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_GOLD_DIR,
) -> dict[str, Any]:
    """Execute app log normalization and payment funnel aggregation, writing Gold Parquets."""
    root = Path(data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    events_df, metrics = load_and_normalize_app_events(root / "08_app_logs/events")
    funnel_df = compute_payment_funnel(events_df, date_col="event_date", group_by_date=True)

    write_gold_parquet(
        events_df,
        out / "gold_app_events.parquet",
        table_name="gold_app_events",
        primary_key="event_id",
    )
    write_gold_parquet(
        funnel_df,
        out / "gold_app_payment_funnel.parquet",
        table_name="gold_app_payment_funnel",
        primary_key="funnel_key",
    )

    errs = events_df[events_df["event_name"] == "error"]
    and540_errs = errs[
        (errs["os_family"] == "Android")
        & (errs["app_version"] == "5.4.0")
        & (errs["error_code"] == "PAYMENT_SDK_TIMEOUT")
    ]
    outage_win = summarize_payment_funnel_window(
        events_df,
        start_date="2026-09-16",
        end_date="2026-09-22",
        os_family="Android",
        app_version="5.4.0",
    )
    and532_win = summarize_payment_funnel_window(
        events_df,
        start_date="2026-09-16",
        end_date="2026-09-22",
        os_family="Android",
        app_version="5.3.2",
    )
    return {
        "ingestion": metrics,
        "errors": {
            "total_error_events_dedup": int(len(errs)),
            "android_540_timeout_errors": int(len(and540_errs)),
            "v4_app_540_events": int(
                (
                    (events_df["source_schema"] == "v4") & (events_df["app_version"] == "5.4.0")
                ).sum()
            ),
        },
        "outage_window_2026_09_16_to_22": {
            "android_540": outage_win,
            "android_532_control": and532_win,
        },
        "gold_funnel_rows": int(len(funnel_df)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Normalize Contoso app logs and compute payment funnel Gold tables."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GOLD_DIR)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    if not args.no_download:
        ensure_dataset()
    summary = run_app_logs_pipeline(data_root=args.data_root, output_dir=args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
