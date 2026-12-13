"""Store lifecycle calendar (dim_store_date) and 4-source reconciliation (RF-2).

Builds Spark-independent pure DataFrames for:
  1. `dim_store_date`: active lifecycle-bounded store x date calendar with strict
     separation of `active_sales`, `loaded_zero`, `closed_planned`, and `missing_source`.
  2. `fact_store_daily_reconciliation`: 4-source evidence cross-check across
     store_closures, BEMS/HVAC, POS receipts, and attendance clock-outs.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.contoso.detectors import reconcile_closures_and_pos
from scripts.contoso.download import ensure_dataset
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.pipeline.gold_schema import write_gold_parquet

DEFAULT_GOLD_DIR = Path("data/processed/gold")
FULL_DAY_CLOSURE_TYPES: frozenset[str] = frozenset({"年始休業", "改装休業", "臨時休業"})
_CLOSE_HOUR_RE = re.compile(r"(\d{1,2})\s*時")


def _infer_expected_close_time(closure_type: Any, reason: Any) -> str | None:
    if pd.isna(closure_type) or not str(closure_type).strip():
        return None
    ctype = str(closure_type).strip()
    if ctype in FULL_DAY_CLOSURE_TYPES:
        return "00:00:00"
    if ctype == "短縮営業":
        reason_str = "" if pd.isna(reason) else str(reason)
        m = _CLOSE_HOUR_RE.search(reason_str)
        if m:
            hour = int(m.group(1))
            return f"{hour:02d}:00:00"
        return "16:00:00"
    return None


def build_dim_store_date(
    stores_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    closures_df: pd.DataFrame,
    *,
    source_coverage_start: str | None = None,
    source_coverage_end: str | None = None,
    missing_store_dates: set[tuple[str, str]] | None = None,
    channel: str = "店舗",
    order_status: str = "完了",
) -> pd.DataFrame:
    """Build store x date dimension reflecting open/close lifecycle and 4 sales statuses."""
    retail = stores_df[stores_df["store_type"] == "直営店"][
        ["store_id", "store_name", "open_date", "close_date"]
    ].copy()

    cal_cols = [
        c
        for c in ("date", "year_month", "weekday_num", "is_weekend", "is_holiday")
        if c in calendar_df.columns
    ]
    cal = calendar_df[cal_cols].drop_duplicates(subset=["date"]).copy()
    cal["date"] = cal["date"].astype(str)
    if "year_month" not in cal.columns:
        cal["year_month"] = cal["date"].str.slice(0, 7)

    # Determine POS source coverage from full order feed (including EC on Jan 1) if omitted
    if (source_coverage_start is None or source_coverage_end is None) and not orders_df.empty:
        all_order_dates = orders_df["order_datetime"].astype(str).str.slice(0, 10)
        if source_coverage_start is None:
            source_coverage_start = str(all_order_dates.min())
        if source_coverage_end is None:
            source_coverage_end = str(all_order_dates.max())

    grid = retail.merge(cal, how="cross")
    open_s = grid["open_date"].astype(str)
    close_raw = grid["close_date"]
    has_close = close_raw.notna() & (close_raw.astype(str).str.strip() != "")
    is_active = (grid["date"] >= open_s) & ((~has_close) | (grid["date"] <= close_raw.astype(str)))
    grid["is_store_active"] = is_active

    # Without orders or explicit coverage bounds, POS coverage is unknown -> missing_source
    if source_coverage_start is None and source_coverage_end is None:
        in_cov = pd.Series(False, index=grid.index)
    else:
        in_cov = pd.Series(True, index=grid.index)
        if source_coverage_start is not None:
            in_cov &= grid["date"] >= source_coverage_start
        if source_coverage_end is not None:
            in_cov &= grid["date"] <= source_coverage_end
    if missing_store_dates:
        keys_zip = list(zip(grid["store_id"], grid["date"], strict=True))
        in_cov &= pd.Series([k not in missing_store_dates for k in keys_zip], index=grid.index)
    grid["is_source_loaded"] = is_active & in_cov

    # Aggregate completed physical-store orders (deduplicated by order_id)
    if not orders_df.empty:
        od = orders_df[
            (orders_df["channel"] == channel) & (orders_df["order_status"] == order_status)
        ].drop_duplicates(subset=["order_id"]).copy()
        od["date"] = od["order_datetime"].astype(str).str.slice(0, 10)
        has_excl = "subtotal_excl_tax" in od.columns
        if has_excl:
            pos_daily = od.groupby(["store_id", "date"], as_index=False).agg(
                pos_order_count=("order_id", "count"),
                pos_sales_incl_tax=("total_incl_tax", "sum"),
                pos_sales_excl_tax=("subtotal_excl_tax", "sum"),
            )
        else:
            pos_daily = od.groupby(["store_id", "date"], as_index=False).agg(
                pos_order_count=("order_id", "count"),
                pos_sales_incl_tax=("total_incl_tax", "sum"),
            )
            pos_daily["pos_sales_excl_tax"] = pd.NA
    else:
        pos_daily = pd.DataFrame(
            columns=[
                "store_id",
                "date",
                "pos_order_count",
                "pos_sales_incl_tax",
                "pos_sales_excl_tax",
            ]
        )

    cl = (
        closures_df[["closure_id", "store_id", "date", "closure_type", "reason"]]
        .rename(columns={"reason": "closure_reason"})
        .drop_duplicates(subset=["store_id", "date"], keep="first")
        if not closures_df.empty
        else pd.DataFrame(
            columns=["closure_id", "store_id", "date", "closure_type", "closure_reason"]
        )
    )

    df = grid.merge(pos_daily, on=["store_id", "date"], how="left").merge(
        cl, on=["store_id", "date"], how="left"
    )

    # Strictly separate the 4 sales day statuses without zero-filling missing_source
    statuses: list[str] = []
    order_counts: list[Any] = []
    sales_incl: list[Any] = []
    sales_excl: list[Any] = []

    for rec in df.to_dict(orient="records"):
        if not rec["is_store_active"] or not rec["is_source_loaded"]:
            statuses.append("missing_source")
            order_counts.append(pd.NA)
            sales_incl.append(pd.NA)
            sales_excl.append(pd.NA)
        elif pd.notna(rec["pos_order_count"]) and int(rec["pos_order_count"]) > 0:
            statuses.append("active_sales")
            order_counts.append(int(rec["pos_order_count"]))
            sales_incl.append(int(rec["pos_sales_incl_tax"]))
            sales_excl.append(
                int(rec["pos_sales_excl_tax"]) if pd.notna(rec["pos_sales_excl_tax"]) else pd.NA
            )
        elif pd.notna(rec["closure_type"]) and str(rec["closure_type"]) in FULL_DAY_CLOSURE_TYPES:
            statuses.append("closed_planned")
            order_counts.append(0)
            sales_incl.append(0)
            sales_excl.append(0)
        else:
            statuses.append("loaded_zero")
            order_counts.append(0)
            sales_incl.append(0)
            sales_excl.append(0)

    df["store_date_key"] = df["store_id"].astype(str) + "_" + df["date"].astype(str)
    df["sales_day_status"] = statuses
    df["pos_order_count"] = pd.Series(order_counts, index=df.index, dtype="Int64")
    df["pos_sales_incl_tax"] = pd.Series(sales_incl, index=df.index, dtype="Int64")
    df["pos_sales_excl_tax"] = pd.Series(sales_excl, index=df.index, dtype="Int64")

    out_cols = [
        "store_date_key",
        "store_id",
        "store_name",
        "date",
        "year_month",
        "weekday_num",
        "is_weekend",
        "is_holiday",
        "open_date",
        "close_date",
        "is_store_active",
        "is_source_loaded",
        "closure_id",
        "closure_type",
        "closure_reason",
        "sales_day_status",
        "pos_order_count",
        "pos_sales_incl_tax",
        "pos_sales_excl_tax",
    ]
    out_cols = [c for c in out_cols if c in df.columns]
    out = df[out_cols].sort_values(["store_id", "date"]).reset_index(drop=True)

    for col in (
        "store_date_key",
        "store_id",
        "store_name",
        "date",
        "year_month",
        "open_date",
        "close_date",
        "closure_id",
        "closure_type",
        "closure_reason",
        "sales_day_status",
    ):
        if col in out.columns:
            out[col] = out[col].astype("string")
    for col in ("weekday_num",):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in ("is_weekend", "is_holiday", "is_store_active", "is_source_loaded"):
        if col in out.columns:
            out[col] = out[col].astype("boolean")
    return out


def build_store_daily_reconciliation(
    dim_store_date_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    closures_df: pd.DataFrame,
    energy_df: pd.DataFrame,
    hvac_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    *,
    evening_energy_ratio_threshold: float = 0.50,
    min_evening_energy_slots: int = 8,
    early_hvac_stop_cutoff: str = "17:30:00",
    late_shift_cutoff: str = "18:00:00",
    attendance_coverage_by_store: Mapping[str, tuple[str, str]] | None = None,
    missing_attendance_store_dates: set[tuple[str, str]] | None = None,
    channel: str = "店舗",
    order_status: str = "完了",
) -> pd.DataFrame:
    """Integrate closures, BEMS/HVAC, POS, and attendance into 4-source conflict table."""
    base = dim_store_date_df[
        [
            "store_date_key",
            "store_id",
            "date",
            "is_store_active",
            "is_source_loaded",
            "sales_day_status",
            "closure_id",
            "closure_type",
            "closure_reason",
            "pos_order_count",
        ]
    ].copy()
    base["expected_close_time"] = [
        _infer_expected_close_time(ct, rs)
        for ct, rs in zip(base["closure_type"], base["closure_reason"], strict=True)
    ]

    # 1. POS overall last order time + closure post-cutoff metrics via W2 detector
    if not orders_df.empty:
        od = orders_df[
            (orders_df["channel"] == channel) & (orders_df["order_status"] == order_status)
        ].drop_duplicates(subset=["order_id"]).copy()
        od["order_date"] = od["order_datetime"].astype(str).str.slice(0, 10)
        od["order_time"] = od["order_datetime"].astype(str).str.slice(11, 19)
        pos_last = (
            od.sort_values(["order_time", "order_id"])
            .groupby(["store_id", "order_date"], as_index=False)
            .agg(
                last_order_time=("order_time", "last"),
                last_order_id=("order_id", "last"),
            )
            .rename(columns={"order_date": "date"})
        )
    else:
        pos_last = pd.DataFrame(columns=["store_id", "date", "last_order_time", "last_order_id"])

    closure_pos_frames: list[pd.DataFrame] = []
    if not closures_df.empty:
        cl_with_cutoff = closures_df.copy()
        cl_with_cutoff["expected_close_time"] = [
            _infer_expected_close_time(ct, rs)
            for ct, rs in zip(
                cl_with_cutoff["closure_type"], cl_with_cutoff["reason"], strict=True
            )
        ]
        for cutoff, grp in cl_with_cutoff.groupby("expected_close_time", dropna=True):
            rec_df = reconcile_closures_and_pos(
                grp.drop(columns=["expected_close_time"]),
                orders_df,
                after_time=str(cutoff),
                channel=channel,
                order_status=order_status,
            )
            closure_pos_frames.append(
                rec_df[
                    [
                        "store_id",
                        "date",
                        "after_cutoff_orders",
                        "last_after_order_id",
                        "last_after_order_time",
                    ]
                ]
            )

    if closure_pos_frames:
        cl_pos = (
            pd.concat(closure_pos_frames, ignore_index=True)
            .drop_duplicates(subset=["store_id", "date"], keep="first")
            .rename(
                columns={
                    "after_cutoff_orders": "post_close_order_count",
                    "last_after_order_id": "last_post_close_order_id",
                    "last_after_order_time": "last_post_close_order_time",
                }
            )
        )
    else:
        cl_pos = pd.DataFrame(
            columns=[
                "store_id",
                "date",
                "post_close_order_count",
                "last_post_close_order_id",
                "last_post_close_order_time",
            ]
        )

    # 2. BEMS evening (17:00-20:30) energy with slot completeness check & open-day baseline
    if not energy_df.empty:
        en = energy_df[["site_id", "timestamp", "electricity_kwh"]].copy()
        en["date"] = en["timestamp"].astype(str).str.slice(0, 10)
        en["hour"] = en["timestamp"].astype(str).str.slice(11, 13).astype(int)
        en_eve = (
            en[en["hour"].between(17, 20)]
            .groupby(["site_id", "date"], as_index=False)["electricity_kwh"]
            .agg(
                evening_energy_valid_slots="count",
                evening_energy_kwh=lambda s: s.sum(min_count=1),
            )
            .rename(columns={"site_id": "store_id"})
        )
        # Invalidate partial evening sums (< min_evening_energy_slots) to avoid false drops
        incomplete_mask = en_eve["evening_energy_valid_slots"] < min_evening_energy_slots
        en_eve.loc[incomplete_mask, "evening_energy_kwh"] = pd.NA

        # Compute store baseline strictly from active non-closure operating days with complete slots
        normal_keys = base[base["is_store_active"].fillna(False) & base["closure_id"].isna()][
            ["store_id", "date"]
        ]
        en_complete = en_eve[en_eve["evening_energy_kwh"].notna()]
        en_normal = en_complete.merge(normal_keys, on=["store_id", "date"], how="inner")
        baseline_map = (
            en_normal.groupby("store_id")["evening_energy_kwh"].median().to_dict()
            if not en_normal.empty
            else en_complete.groupby("store_id")["evening_energy_kwh"].median().to_dict()
        )
        en_eve["baseline_evening_kwh"] = en_eve["store_id"].map(baseline_map)
        en_eve["evening_energy_ratio"] = (
            pd.to_numeric(en_eve["evening_energy_kwh"], errors="coerce")
            / pd.to_numeric(en_eve["baseline_evening_kwh"], errors="coerce")
        ).round(4)
        en_eve["evening_energy_kwh"] = pd.to_numeric(
            en_eve["evening_energy_kwh"], errors="coerce"
        ).round(2)
    else:
        en_eve = pd.DataFrame(
            columns=[
                "store_id",
                "date",
                "evening_energy_valid_slots",
                "evening_energy_kwh",
                "evening_energy_ratio",
            ]
        )

    # 3. HVAC earliest shutdown time
    if not hvac_df.empty:
        hv = hvac_df[hvac_df["event_type"] == "運転停止"][["site_id", "event_time"]].copy()
        hv["date"] = hv["event_time"].astype(str).str.slice(0, 10)
        hv["time"] = hv["event_time"].astype(str).str.slice(11, 19)
        hv_stop = (
            hv.groupby(["site_id", "date"], as_index=False)["time"]
            .min()
            .rename(columns={"site_id": "store_id", "time": "first_hvac_stop_time"})
        )
    else:
        hv_stop = pd.DataFrame(columns=["store_id", "date", "first_hvac_stop_time"])

    # 4. Attendance staff count & late shift count (datetime >= work_date + 18:00:00, per-store cov)
    store_att_cov: dict[str, tuple[str, str]] = (
        {str(k): (str(v[0]), str(v[1])) for k, v in attendance_coverage_by_store.items()}
        if attendance_coverage_by_store is not None
        else {}
    )
    if not attendance_df.empty:
        att_cols = ["site_id", "work_date", "employee_id", "clock_out"]
        for opt_col in ("clock_in", "leave_type"):
            if opt_col in attendance_df.columns:
                att_cols.append(opt_col)
        att = attendance_df[att_cols].copy()
        att["work_date"] = att["work_date"].astype(str)
        if attendance_coverage_by_store is None:
            for sid, grp in att.groupby("site_id"):
                store_att_cov[str(sid)] = (
                    str(grp["work_date"].min()),
                    str(grp["work_date"].max()),
                )

        # Exclude non-working leave/absence records (leave_type present and no clock_in)
        if "leave_type" in att.columns:
            has_leave = att["leave_type"].notna() & (
                att["leave_type"].astype(str).str.strip() != ""
            )
            has_clock_in = (
                att["clock_in"].notna() & (att["clock_in"].astype(str).str.strip() != "")
                if "clock_in" in att.columns
                else pd.Series(False, index=att.index)
            )
            att = att[(~has_leave) | has_clock_in].copy()

        cutoff_dt = pd.to_datetime(
            att["work_date"] + " " + late_shift_cutoff, errors="coerce"
        )
        clock_out_dt = pd.to_datetime(att["clock_out"], errors="coerce")
        att["is_late"] = clock_out_dt.notna() & (clock_out_dt >= cutoff_dt)
        att["missing_clock_out"] = clock_out_dt.isna()
        att_agg = (
            att.groupby(["site_id", "work_date"], as_index=False)
            .agg(
                attendance_staff_count=("employee_id", "count"),
                late_shift_count=("is_late", "sum"),
                missing_clock_out_count=("missing_clock_out", "sum"),
            )
            .rename(columns={"site_id": "store_id", "work_date": "date"})
        )
    else:
        att_agg = pd.DataFrame(
            columns=[
                "store_id",
                "date",
                "attendance_staff_count",
                "late_shift_count",
                "missing_clock_out_count",
            ]
        )

    df = (
        base.merge(pos_last, on=["store_id", "date"], how="left")
        .merge(cl_pos, on=["store_id", "date"], how="left")
        .merge(
            en_eve[
                [
                    "store_id",
                    "date",
                    "evening_energy_valid_slots",
                    "evening_energy_kwh",
                    "evening_energy_ratio",
                ]
            ],
            on=["store_id", "date"],
            how="left",
        )
        .merge(hv_stop, on=["store_id", "date"], how="left")
        .merge(att_agg, on=["store_id", "date"], how="left")
    )

    closure_signals: list[str] = []
    facility_signals: list[str] = []
    pos_signals: list[str] = []
    att_signals: list[str] = []
    evidence_statuses: list[str] = []
    conflict_flags: list[bool] = []
    post_close_counts: list[Any] = []
    att_staff_out: list[Any] = []
    late_shift_out: list[Any] = []

    for rec in df.to_dict(orient="records"):
        sid_str = str(rec["store_id"])
        d_str = str(rec["date"])
        is_active_store = bool(rec["is_store_active"])
        sales_status = str(rec["sales_day_status"])
        ctype = None if pd.isna(rec["closure_type"]) else str(rec["closure_type"])

        # Signal 1: closure ledger
        if ctype in FULL_DAY_CLOSURE_TYPES:
            c_sig = "full_day_closed"
        elif ctype == "短縮営業":
            c_sig = "shortened_hours"
        else:
            c_sig = "open"

        # Signal 2: BEMS + HVAC
        ratio = rec["evening_energy_ratio"]
        raw_hvac_stop = rec["first_hvac_stop_time"]
        hvac_stop = None if pd.isna(raw_hvac_stop) else str(raw_hvac_stop)
        if pd.isna(ratio) and hvac_stop is None:
            f_sig = "missing"
        elif (pd.notna(ratio) and float(ratio) < evening_energy_ratio_threshold) or (
            hvac_stop is not None and hvac_stop <= early_hvac_stop_cutoff
        ):
            f_sig = "closed_or_stopped"
        else:
            f_sig = "open"

        # Signal 3: POS
        if sales_status == "missing_source":
            p_sig = "missing"
            pc_cnt: Any = pd.NA
        else:
            tot_ord = 0 if pd.isna(rec["pos_order_count"]) else int(rec["pos_order_count"])
            if c_sig == "open":
                pc_cnt = 0
                p_sig = "open" if tot_ord > 0 else "closed"
            elif c_sig == "full_day_closed":
                pc_cnt = (
                    int(rec["post_close_order_count"])
                    if pd.notna(rec["post_close_order_count"])
                    else tot_ord
                )
                p_sig = "open" if tot_ord > 0 else "closed"
            else:
                pc_cnt = (
                    int(rec["post_close_order_count"])
                    if pd.notna(rec["post_close_order_count"])
                    else 0
                )
                p_sig = "open" if pc_cnt > 0 else "closed"

        # Signal 4: Attendance (per-store coverage & missing clock-out guard)
        cov_bounds = store_att_cov.get(sid_str)
        in_att_cov = (
            is_active_store
            and cov_bounds is not None
            and cov_bounds[0] <= d_str <= cov_bounds[1]
            and (
                missing_attendance_store_dates is None
                or (sid_str, d_str) not in missing_attendance_store_dates
            )
        )
        if not in_att_cov:
            a_sig = "missing"
            a_staff: Any = pd.NA
            a_late: Any = pd.NA
        else:
            a_staff = (
                0 if pd.isna(rec["attendance_staff_count"]) else int(rec["attendance_staff_count"])
            )
            a_late = 0 if pd.isna(rec["late_shift_count"]) else int(rec["late_shift_count"])
            a_missing_co = (
                0
                if pd.isna(rec["missing_clock_out_count"])
                else int(rec["missing_clock_out_count"])
            )
            if c_sig == "shortened_hours":
                if a_late > 0:
                    a_sig = "open"
                elif a_missing_co > 0:
                    a_sig = "missing"
                else:
                    a_sig = "closed"
            else:
                a_sig = "open" if a_staff > 0 else "closed"

        # Combine 4 sources into evidence_status & conflict_flag.
        # On active days with missing POS, still surface conflicts among remaining sources.
        if not is_active_store:
            ev_status, c_flag = "missing_evidence", False
        elif c_sig in {"full_day_closed", "shortened_hours"}:
            closed_votes = (
                1
                + int(f_sig == "closed_or_stopped")
                + int(p_sig == "closed")
                + int(a_sig == "closed")
            )
            open_votes = int(f_sig == "open") + int(p_sig == "open") + int(a_sig == "open")
            missing_votes = sum(s == "missing" for s in (f_sig, p_sig, a_sig))
            if closed_votes == 2 and open_votes == 2:
                ev_status, c_flag = "conflict_2v2", True
            elif open_votes > 0:
                ev_status, c_flag = "conflict_partial", True
            elif missing_votes == 0:
                ev_status, c_flag = "consistent_closed", False
            else:
                ev_status, c_flag = "missing_evidence", False
        else:
            closed_votes = (
                int(f_sig == "closed_or_stopped")
                + int(p_sig == "closed")
                + int(a_sig == "closed")
            )
            missing_votes = sum(s == "missing" for s in (f_sig, p_sig, a_sig))
            if closed_votes > 0:
                ev_status, c_flag = "conflict_partial", True
            elif missing_votes > 0:
                ev_status, c_flag = "missing_evidence", False
            else:
                ev_status, c_flag = "consistent_open", False

        closure_signals.append(c_sig)
        facility_signals.append(f_sig)
        pos_signals.append(p_sig)
        att_signals.append(a_sig)
        evidence_statuses.append(ev_status)
        conflict_flags.append(c_flag)
        post_close_counts.append(pc_cnt)
        att_staff_out.append(a_staff)
        late_shift_out.append(a_late)

    df["total_completed_orders"] = df["pos_order_count"].astype("Int64")
    df["post_close_order_count"] = pd.Series(post_close_counts, index=df.index, dtype="Int64")
    df["attendance_staff_count"] = pd.Series(att_staff_out, index=df.index, dtype="Int64")
    df["late_shift_count"] = pd.Series(late_shift_out, index=df.index, dtype="Int64")
    df["closure_signal"] = pd.Series(closure_signals, index=df.index, dtype="string")
    df["facility_signal"] = pd.Series(facility_signals, index=df.index, dtype="string")
    df["pos_signal"] = pd.Series(pos_signals, index=df.index, dtype="string")
    df["attendance_signal"] = pd.Series(att_signals, index=df.index, dtype="string")
    df["evidence_status"] = pd.Series(evidence_statuses, index=df.index, dtype="string")
    df["conflict_flag"] = pd.Series(conflict_flags, index=df.index, dtype="boolean")

    out_cols = [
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
        "last_order_time",
        "last_post_close_order_id",
        "evening_energy_kwh",
        "evening_energy_ratio",
        "first_hvac_stop_time",
        "attendance_staff_count",
        "late_shift_count",
        "closure_signal",
        "facility_signal",
        "pos_signal",
        "attendance_signal",
        "evidence_status",
        "conflict_flag",
    ]
    out = df[out_cols].sort_values(["store_id", "date"]).reset_index(drop=True)
    for col in (
        "store_date_key",
        "store_id",
        "date",
        "sales_day_status",
        "closure_id",
        "closure_type",
        "closure_reason",
        "expected_close_time",
        "last_order_time",
        "last_post_close_order_id",
        "first_hvac_stop_time",
    ):
        out[col] = out[col].astype("string")
    for col in ("evening_energy_kwh", "evening_energy_ratio"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
    return out


def run_calendar_pos_pipeline(
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_GOLD_DIR,
) -> dict[str, Any]:
    """Execute store calendar and 4-source reconciliation, writing validated Gold Parquets."""
    root = Path(data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    stores = pd.read_csv(root / "01_retail_ec/stores.csv")
    calendar = pd.read_csv(root / "00_common/calendar.csv")
    closures = pd.read_csv(root / "01_retail_ec/store_closures.csv")
    orders = pd.concat(
        [
            pd.read_csv(p, low_memory=False)
            for p in sorted((root / "01_retail_ec/orders").glob("*.csv"))
        ],
        ignore_index=True,
    )
    energy = pd.concat(
        [
            pd.read_csv(p)
            for p in sorted((root / "05_facility_energy/energy_usage_30min").glob("*.csv"))
        ],
        ignore_index=True,
    )
    hvac = pd.read_csv(root / "05_facility_energy/hvac_settings_log.csv")
    attendance = pd.read_csv(root / "04_hr_attendance/attendance.csv", low_memory=False)

    dim = build_dim_store_date(stores, calendar, orders, closures)
    fact = build_store_daily_reconciliation(dim, orders, closures, energy, hvac, attendance)

    write_gold_parquet(
        dim,
        out / "dim_store_date.parquet",
        table_name="dim_store_date",
        primary_key="store_date_key",
    )
    write_gold_parquet(
        fact,
        out / "fact_store_daily_reconciliation.parquet",
        table_name="fact_store_daily_reconciliation",
        primary_key="store_date_key",
    )

    rain16 = fact[fact["closure_reason"] == "大雨のため 16 時で閉店"]
    nye17 = fact[fact["closure_reason"] == "大晦日のため 17 時で閉店"]
    cl40 = fact[fact["closure_id"] == "CL0040"].iloc[0]
    cl27 = fact[fact["closure_id"] == "CL0027"].iloc[0]
    return {
        "dim_store_date": {
            "total_rows": int(len(dim)),
            "sales_day_status_counts": dim["sales_day_status"].value_counts().to_dict(),
        },
        "reconciliation": {
            "total_rows": int(len(fact)),
            "evidence_status_counts": fact["evidence_status"].value_counts().to_dict(),
            "cl0040": {
                "store_date_key": str(cl40["store_date_key"]),
                "evidence_status": str(cl40["evidence_status"]),
                "conflict_flag": bool(cl40["conflict_flag"]),
                "post_close_order_count": int(cl40["post_close_order_count"]),
                "last_order_time": str(cl40["last_order_time"]),
                "last_post_close_order_id": str(cl40["last_post_close_order_id"]),
                "evening_energy_ratio": float(cl40["evening_energy_ratio"]),
                "late_shift_count": int(cl40["late_shift_count"]),
            },
            "rain_16h": {
                "store_days": int(len(rain16)),
                "store_days_with_post_close_orders": int(
                    (rain16["post_close_order_count"] > 0).sum()
                ),
                "total_post_close_orders": int(rain16["post_close_order_count"].sum()),
                "evidence_status_counts": rain16["evidence_status"].value_counts().to_dict(),
            },
            "nye_17h": {
                "store_days": int(len(nye17)),
                "store_days_with_post_close_orders": int(
                    (nye17["post_close_order_count"] > 0).sum()
                ),
                "total_post_close_orders": int(nye17["post_close_order_count"].sum()),
                "evidence_status_counts": nye17["evidence_status"].value_counts().to_dict(),
            },
            "cl0027_contrast": {
                "store_date_key": str(cl27["store_date_key"]),
                "evidence_status": str(cl27["evidence_status"]),
                "conflict_flag": bool(cl27["conflict_flag"]),
                "post_close_order_count": int(cl27["post_close_order_count"]),
                "late_shift_count": int(cl27["late_shift_count"]),
            },
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build store lifecycle calendar and 4-source reconciliation Gold tables."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GOLD_DIR)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    if not args.no_download:
        ensure_dataset()
    summary = run_calendar_pos_pipeline(data_root=args.data_root, output_dir=args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
