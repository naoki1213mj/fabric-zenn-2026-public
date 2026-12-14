"""Reproducible primary exploration runner for Contoso Coffee v1.0.0.

Generates data/processed/exploration_summary.json with all verified metrics
cited in docs/reports/2026-11-30-g0-contoso-exploration.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.contoso.detectors import (
    compute_sales_residuals,
    detect_price_changes,
    extract_inquiry_ids,
    reconcile_closures_and_pos,
)
from scripts.contoso.download import CONTOSO_ZIP_URL, ensure_dataset
from scripts.contoso.excel_parser import parse_store_daily_reports
from scripts.contoso.inventory import DEFAULT_DATA_ROOT, inventory_dataset, summarize_by_domain
from scripts.contoso.weather import DEFAULT_JMA_CACHE_DIR, fetch_jma_month_cached

DEFAULT_OUTPUT_JSON = Path("data/processed/exploration_summary.json")


def _has_nonempty_clock(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def summarize_active_attendance_day(att_day: pd.DataFrame) -> dict[str, int]:
    """Separate active clocked-in unique staff from total attendance rows and paid leave."""
    work_mins = pd.to_numeric(att_day["work_minutes"], errors="coerce")
    has_clock = _has_nonempty_clock(att_day["clock_in"]) | _has_nonempty_clock(att_day["clock_out"])
    active_mask = work_mins.notna() & (work_mins > 0.0) & has_clock
    leave_series = (
        att_day["leave_type"].fillna("").astype(str)
        if "leave_type" in att_day.columns
        else pd.Series("", index=att_day.index)
    )
    paid_leave_mask = leave_series.str.contains("有給") & work_mins.notna() & (work_mins == 0.0)
    return {
        "active_staff": int(att_day.loc[active_mask, "employee_id"].nunique()),
        "attendance_rows": int(len(att_day)),
        "paid_leave_rows": int(paid_leave_mask.sum()),
    }

# Minimal, targeted JMA station-months for candidate & contrast date verification
JMA_TARGET_DATES: list[dict[str, Any]] = [
    {
        "label": "S03_CL0040_rain_16h",
        "station": "東京",
        "prec_no": 44,
        "block_no": 47662,
        "date": "2026-09-20",
    },
    {
        "label": "S03_CL0027_renovation_contrast",
        "station": "東京",
        "prec_no": 44,
        "block_no": 47662,
        "date": "2025-02-08",
    },
    {
        "label": "S03_negative_residual_non_closure",
        "station": "東京",
        "prec_no": 44,
        "block_no": 47662,
        "date": "2024-11-02",
    },
    {
        "label": "S10_negative_residual_non_closure",
        "station": "京都",
        "prec_no": 61,
        "block_no": 47759,
        "date": "2024-11-02",
    },
    {
        "label": "S16_negative_residual_non_closure",
        "station": "那覇",
        "prec_no": 91,
        "block_no": 47936,
        "date": "2026-09-05",
    },
    {
        "label": "F01_CMP01_heatwave_trip",
        "station": "熊谷",
        "prec_no": 43,
        "block_no": 47626,
        "date": "2026-08-07",
    },
    {
        "label": "S01_top_positive_residual_gw",
        "station": "札幌",
        "prec_no": 14,
        "block_no": 47412,
        "date": "2026-05-03",
    },
]


def _load_inquiries(root: Path) -> pd.DataFrame:
    with (root / "06_customer_support/inquiries.jsonl").open(encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(line) for line in fh])


def _load_app_events(root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "08_app_logs/events").glob("*.jsonl")):
        fdate = path.stem.replace("app_events_", "")
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                if obj.get("schema_version") == "5":
                    dev = obj.get("device") or {}
                    params = obj.get("params") or {}
                    sess = obj.get("session") or {}
                    rows.append(
                        {
                            "file_date": fdate,
                            "schema": "v5",
                            "event_id": obj.get("event_id"),
                            "session_id": sess.get("session_id"),
                            "event_name": obj.get("event_name"),
                            "platform": dev.get("platform"),
                            "app_version": dev.get("app_version"),
                            "order_id": params.get("order_id"),
                            "error_code": params.get("error_code"),
                        }
                    )
                else:
                    rows.append(
                        {
                            "file_date": fdate,
                            "schema": "v4",
                            "event_id": obj.get("eventId"),
                            "session_id": obj.get("sid"),
                            "event_name": obj.get("name"),
                            "platform": obj.get("os"),
                            "app_version": obj.get("appVer"),
                            "order_id": obj.get("orderNo"),
                            "error_code": obj.get("err"),
                        }
                    )
    return pd.DataFrame(rows)


def _fetch_target_weather(cache_dir: Path, skip_network: bool = False) -> dict[str, dict[str, Any]]:
    by_month: dict[tuple[int, int, int, int], dict[str, dict[str, Any]]] = {}
    out: dict[str, dict[str, Any]] = {}
    for item in JMA_TARGET_DATES:
        y, m, _ = map(int, item["date"].split("-"))
        key = (item["prec_no"], item["block_no"], y, m)
        if key not in by_month:
            recs = fetch_jma_month_cached(
                prec_no=key[0],
                block_no=key[1],
                year=y,
                month=m,
                cache_dir=cache_dir,
                offline=skip_network,
            )
            by_month[key] = {r.date: r.to_dict() for r in recs}
        obs = by_month[key].get(item["date"])
        out[item["label"]] = {
            "station": item["station"],
            "prec_no": item["prec_no"],
            "block_no": item["block_no"],
            "date": item["date"],
            "observation": obs,
        }
    return out


def run_exploration(
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_dir: Path = DEFAULT_JMA_CACHE_DIR,
    skip_jma_network: bool = False,
) -> dict[str, Any]:
    """Run all primary exploration checks and return a structured JSON-serializable summary."""
    dl, _extract_dir, _extracted = ensure_dataset()

    # 1. Dataset inventory
    inv_items = inventory_dataset(data_root)
    inv_summary = summarize_by_domain(inv_items)
    non_utf8 = [
        {"rel_path": it.rel_path, "encoding": it.encoding, "rows": it.rows}
        for it in inv_items
        if it.encoding and it.encoding != "utf-8"
    ]

    # Load core tables
    stores = pd.read_csv(data_root / "01_retail_ec/stores.csv")
    cal = pd.read_csv(data_root / "00_common/calendar.csv")
    products = pd.read_csv(data_root / "01_retail_ec/products.csv")
    price_hist = pd.read_csv(data_root / "01_retail_ec/product_price_history.csv")
    closures = pd.read_csv(data_root / "01_retail_ec/store_closures.csv")
    subs = pd.read_csv(data_root / "01_retail_ec/subscriptions.csv")
    orders = pd.concat(
        [
            pd.read_csv(p, low_memory=False)
            for p in sorted((data_root / "01_retail_ec/orders").glob("*.csv"))
        ],
        ignore_index=True,
    )
    order_lines = pd.concat(
        [
            pd.read_csv(p, low_memory=False)
            for p in sorted((data_root / "01_retail_ec/order_lines").glob("*.csv"))
        ],
        ignore_index=True,
    )
    lots = pd.read_csv(data_root / "02_manufacturing_iot/production_lots.csv")
    fails = pd.read_csv(data_root / "02_manufacturing_iot/failure_history.csv")
    leads = pd.read_csv(data_root / "03_sales_marketing/leads.csv")
    opps = pd.read_csv(data_root / "03_sales_marketing/opportunities.csv")
    b2b = pd.read_csv(data_root / "03_sales_marketing/b2b_orders.csv")
    report_stores = pd.read_csv(data_root / "07_excel_reports/master/report_stores.csv")
    emps = pd.read_csv(data_root / "04_hr_attendance/employees.csv")
    att = pd.read_csv(data_root / "04_hr_attendance/attendance.csv", low_memory=False)
    resign = pd.read_csv(data_root / "04_hr_attendance/resignations.csv")
    energy = pd.concat(
        [
            pd.read_csv(p)
            for p in sorted((data_root / "05_facility_energy/energy_usage_30min").glob("*.csv"))
        ],
        ignore_index=True,
    )
    hvac = pd.read_csv(data_root / "05_facility_energy/hvac_settings_log.csv")
    inq = _load_inquiries(data_root)
    app_ev = _load_app_events(data_root)

    energy["date"] = energy["timestamp"].str.slice(0, 10)
    energy["hour"] = energy["timestamp"].str.slice(11, 13).astype(int)
    energy["ym"] = energy["timestamp"].str.slice(0, 7)
    orders["date"] = orders["order_datetime"].str.slice(0, 10)
    orders["ym"] = orders["order_datetime"].str.slice(0, 7)
    inq["date"] = inq["received_at"].str.slice(0, 10)
    inq["ym"] = inq["received_at"].str.slice(0, 7)

    # 2. Known observations & closure cross-check
    rec_16 = reconcile_closures_and_pos(closures, orders, after_time="16:00:00")
    rec_17_nye = reconcile_closures_and_pos(
        closures, orders, after_time="17:00:00", reason_contains="17 時で閉店"
    )
    rain16 = rec_16[rec_16["reason"].str.contains("16 時で閉店", na=False)].copy()
    cl0040_orders = orders[
        (orders["store_id"] == "S03")
        & (orders["date"] == "2026-09-20")
        & (orders["channel"] == "店舗")
        & (orders["order_status"] == "完了")
    ].sort_values("order_datetime")
    cl0040_after = cl0040_orders[cl0040_orders["order_datetime"].str.slice(11, 19) > "16:00:00"]

    s03_e = energy[energy["site_id"] == "S03"]
    s03_0920_e17_21 = float(
        s03_e[(s03_e["date"] == "2026-09-20") & (s03_e["hour"].between(17, 20))][
            "electricity_kwh"
        ].sum()
    )
    s03_sep_sun_e17_21 = float(
        s03_e[
            (s03_e["date"].isin(["2026-09-06", "2026-09-13", "2026-09-27"]))
            & (s03_e["hour"].between(17, 20))
        ]
        .groupby("date")["electricity_kwh"]
        .sum()
        .mean()
    )
    s03_0208_e_day = float(s03_e[s03_e["date"] == "2025-02-08"]["electricity_kwh"].sum())

    e_17_21 = (
        energy[energy["hour"].between(17, 20)]
        .groupby(["site_id", "date"], as_index=False)["electricity_kwh"]
        .sum()
    )
    e_med = e_17_21.groupby("site_id")["electricity_kwh"].median().to_dict()
    att_late = (
        att[att["clock_out"].notna()]
        .groupby(["site_id", "work_date"], as_index=False)
        .agg(
            n_staff=("employee_id", "count"),
            n_after18=("clock_out", lambda s: int((s.str.slice(11, 19) > "18:00:00").sum())),
            max_clock_out=("clock_out", "max"),
        )
    )
    rain16_post2411 = (
        rain16[rain16["date"] >= "2024-11-01"]
        .merge(e_17_21, left_on=["store_id", "date"], right_on=["site_id", "date"], how="left")
        .merge(
            att_late, left_on=["store_id", "date"], right_on=["site_id", "work_date"], how="left"
        )
    )
    rain16_post2411["ratio_17_21"] = rain16_post2411["electricity_kwh"] / rain16_post2411[
        "store_id"
    ].map(e_med)

    s03_0208_pos = int(
        len(
            orders[
                (orders["store_id"] == "S03")
                & (orders["date"] == "2025-02-08")
                & (orders["channel"] == "店舗")
                & (orders["order_status"] == "完了")
            ]
        )
    )
    s04_0208_pos = orders[
        (orders["store_id"] == "S04")
        & (orders["date"] == "2025-02-08")
        & (orders["channel"] == "店舗")
        & (orders["order_status"] == "完了")
    ]
    full_day_closures = rec_16[rec_16["closure_type"].isin(["年始休業", "改装休業", "臨時休業"])]
    closure_keys = set(zip(closures["store_id"], closures["date"], strict=False))
    closure_day_inquiries = int(
        sum(
            1
            for _, r in inq[inq["store_id"].notna()].iterrows()
            if (r["store_id"], r["date"]) in closure_keys
        )
    )

    known_obs = {
        "cl0040_2026_09_20_s03": {
            "total_completed_orders": int(len(cl0040_orders)),
            "after_16h_orders": int(len(cl0040_after)),
            "after_16h_sales_incl_tax": int(cl0040_after["total_incl_tax"].sum()),
            "after_16h_receipts": cl0040_after[
                ["order_id", "order_datetime", "total_incl_tax"]
            ].to_dict(orient="records"),
            "energy_17_21_kwh": round(s03_0920_e17_21, 2),
            "sep_sun_avg_energy_17_21_kwh": round(s03_sep_sun_e17_21, 2),
            "energy_17_21_ratio_vs_sep_sun": round(s03_0920_e17_21 / s03_sep_sun_e17_21, 4),
            "hvac_events": hvac[
                (hvac["site_id"] == "S03") & (hvac["event_time"].str.startswith("2026-09-20"))
            ][["log_id", "event_time", "event_type", "changed_by"]].to_dict(orient="records"),
            "attendance_staff_count": int(
                len(att[(att["site_id"] == "S03") & (att["work_date"] == "2026-09-20")])
            ),
            "attendance_after_18h_count": int(
                (
                    att[(att["site_id"] == "S03") & (att["work_date"] == "2026-09-20")]["clock_out"]
                    .fillna("")
                    .str.slice(11, 19)
                    > "18:00:00"
                ).sum()
            ),
        },
        "rain_16h_all_period": {
            "store_days": int(len(rain16)),
            "store_days_with_after_16h_orders": int((rain16["after_cutoff_orders"] > 0).sum()),
            "total_after_16h_orders": int(rain16["after_cutoff_orders"].sum()),
            "post_2024_11_store_days": int(len(rain16_post2411)),
            "post_2024_11_energy_17_21_ratio_min": round(
                float(rain16_post2411["ratio_17_21"].min()), 4
            ),
            "post_2024_11_energy_17_21_ratio_max": round(
                float(rain16_post2411["ratio_17_21"].max()), 4
            ),
            "post_2024_11_days_with_staff_after_18h": int((rain16_post2411["n_after18"] > 0).sum()),
            "closure_day_store_inquiries": closure_day_inquiries,
        },
        "nye_17h_all_period": {
            "store_days": int(len(rec_17_nye)),
            "store_days_with_after_17h_orders": int((rec_17_nye["after_cutoff_orders"] > 0).sum()),
            "total_after_17h_orders": int(rec_17_nye["after_cutoff_orders"].sum()),
        },
        "full_day_closures_all_period": {
            "store_days": int(len(full_day_closures)),
            "store_days_with_any_orders": int(
                (full_day_closures["total_completed_orders"] > 0).sum()
            ),
            "by_type": full_day_closures["closure_type"].value_counts().to_dict(),
        },
        "cl0027_2025_02_08_contrast": {
            "s03_completed_orders": s03_0208_pos,
            "s03_full_day_energy_kwh": round(s03_0208_e_day, 2),
            "s03_attendance_count": int(
                len(att[(att["site_id"] == "S03") & (att["work_date"] == "2025-02-08")])
            ),
            "s04_completed_orders": int(len(s04_0208_pos)),
            "s04_sales_incl_tax": int(s04_0208_pos["total_incl_tax"].sum()),
        },
        "inquiries_total": int(len(inq)),
    }

    # 3. Inquiry ID extraction coverage & stratification counts
    store_map = dict(
        zip(
            stores[stores["store_type"] == "直営店"]["store_id"],
            stores[stores["store_type"] == "直営店"]["store_name"],
            strict=False,
        )
    )
    recall_lots = set(lots[lots["hold_status"] == "回収・交換対象"]["lot_id"])
    cov = {
        "total": int(len(inq)),
        "structured_order_id": int(inq["order_id"].notna().sum()),
        "regex_order_id_rows": 0,
        "regex_order_id_struct_match": 0,
        "regex_order_id_newly_recovered": 0,
        "structured_lot_no": int(inq["lot_no"].notna().sum()),
        "regex_lot_full_rows": 0,
        "regex_lot_partial_rows": 0,
        "regex_lot_partial_struct_present": 0,
        "regex_lot_partial_newly_recovered": 0,
        "regex_lot_struct_match": 0,
        "regex_lot_newly_recovered": 0,
        "structured_store_id": int(inq["store_id"].notna().sum()),
        "regex_store_id_rows": 0,
        "regex_store_id_struct_match": 0,
        "regex_store_id_newly_recovered": 0,
        "recall_lot_structured": 0,
        "recall_lot_newly_recovered_full": 0,
        "recall_lot_newly_recovered_partial": 0,
        "uncategorized_rows": int(inq["category"].isna().sum()),
        "by_channel": inq["channel"].value_counts().to_dict(),
        "by_category": inq["category"].fillna("(未分類)").value_counts().to_dict(),
    }
    for _, row in inq.iterrows():
        txt = f"{row.get('subject') or ''}\n{row.get('body') or ''}"
        ext = extract_inquiry_ids(txt, store_names=store_map)
        if ext["order_ids"]:
            cov["regex_order_id_rows"] += 1
            if pd.notna(row["order_id"]) and row["order_id"] in ext["order_ids"]:
                cov["regex_order_id_struct_match"] += 1
            elif pd.isna(row["order_id"]):
                cov["regex_order_id_newly_recovered"] += 1
        if ext["lot_nos"]:
            cov["regex_lot_full_rows"] += 1
            if pd.notna(row["lot_no"]) and row["lot_no"] in ext["lot_nos"]:
                cov["regex_lot_struct_match"] += 1
            elif pd.isna(row["lot_no"]):
                cov["regex_lot_newly_recovered"] += 1
        if ext["partial_lot_nos"]:
            cov["regex_lot_partial_rows"] += 1
            if pd.notna(row["lot_no"]):
                cov["regex_lot_partial_struct_present"] += 1
            else:
                cov["regex_lot_partial_newly_recovered"] += 1
        if ext["store_ids"]:
            cov["regex_store_id_rows"] += 1
            if pd.notna(row["store_id"]) and row["store_id"] in ext["store_ids"]:
                cov["regex_store_id_struct_match"] += 1
            elif pd.isna(row["store_id"]):
                cov["regex_store_id_newly_recovered"] += 1

        s_lot = row["lot_no"] if pd.notna(row["lot_no"]) else None
        if s_lot in recall_lots:
            cov["recall_lot_structured"] += 1
        elif any(lot_id in recall_lots for lot_id in ext["lot_nos"]):
            cov["recall_lot_newly_recovered_full"] += 1
        elif any(
            any(rl.startswith(f"L{pl}-") for rl in recall_lots) for pl in ext["partial_lot_nos"]
        ):
            cov["recall_lot_newly_recovered_partial"] += 1

    # 4. Event 1: RST-02 July 2026 Over-roasting & 51-lot recall
    sr_jul = pd.read_csv(
        data_root / "02_manufacturing_iot/sensor_readings/sensor_readings_2026-07.csv"
    )
    rst2_run = sr_jul[(sr_jul["equipment_id"] == "RST-02") & (sr_jul["status"] == "RUN")].copy()
    rst2_run["date"] = rst2_run["timestamp"].str.slice(0, 10)
    rst2_daily = rst2_run.groupby("date")["temperature_c"].agg(["mean", "max"])
    rst2_lots_recall = lots[lots["hold_status"] == "回収・交換対象"]
    rst2_agtron_oos = int(
        (
            rst2_lots_recall["roast_color_agtron"].notna()
            & (
                (rst2_lots_recall["roast_color_agtron"] < rst2_lots_recall["roast_spec_min"])
                | (rst2_lots_recall["roast_color_agtron"] > rst2_lots_recall["roast_spec_max"])
            )
        ).sum()
    )
    jul_qual = inq[
        (inq["ym"] == "2026-07")
        & inq["body"]
        .fillna("")
        .str.contains("焦げ|苦い|苦すぎ|深煎り|味|香り|焙煎|交換|回収", regex=True)
    ]
    sat_lots = lots[lots["production_date"] == "2026-07-25"]
    f01_0725 = energy[(energy["site_id"] == "F01") & (energy["date"] == "2026-07-25")]
    f01_0718 = energy[(energy["site_id"] == "F01") & (energy["date"] == "2026-07-18")]
    ret_orders = orders[orders["order_status"] == "返品"].copy()
    ret_orders["ret_ym"] = ret_orders["returned_date"].astype(str).str.slice(0, 7)

    att["ym"] = att["work_date"].str.slice(0, 7)
    att_dept = att.merge(emps[["employee_id", "department_id"]], on="employee_id", how="left")
    qa_jul_ot_h = float(
        att_dept[(att_dept["department_id"] == "D108") & (att_dept["ym"] == "2026-07")]
        .groupby("employee_id")["overtime_minutes"]
        .sum()
        .max()
        / 60.0
    )
    f01_0725_att = att[(att["site_id"] == "F01") & (att["work_date"] == "2026-07-25")]
    f01_0725_staff_summary = summarize_active_attendance_day(f01_0725_att)
    wo_rst02 = fails[fails["work_order_id"] == "WO-2026-0072"].iloc[0]

    event_rst02 = {
        "work_order_id": "WO-2026-0072",
        "downtime_minutes": int(wo_rst02["downtime_minutes"]),
        "repair_cost_jpy": int(wo_rst02["repair_cost_jpy"]),
        "temp_mean_2026_07_07": round(float(rst2_daily.loc["2026-07-07", "mean"]), 2),
        "temp_mean_2026_07_08": round(float(rst2_daily.loc["2026-07-08", "mean"]), 2),
        "temp_mean_2026_07_20": round(float(rst2_daily.loc["2026-07-20", "mean"]), 2),
        "temp_max_2026_07_20": round(float(rst2_daily.loc["2026-07-20", "max"]), 2),
        "temp_mean_2026_07_22": round(float(rst2_daily.loc["2026-07-22", "mean"]), 2),
        "spike_999_count_jul": int((rst2_run["temperature_c"] >= 900).sum()),
        "recall_lot_count": int(len(rst2_lots_recall)),
        "recall_produced_qty": int(rst2_lots_recall["produced_qty"].sum()),
        "recall_defect_qty": int(rst2_lots_recall["defect_qty"].sum()),
        "recall_agtron_out_of_spec": rst2_agtron_oos,
        "recall_qc_pass_count": int((rst2_lots_recall["qc_result"] == "合格").sum()),
        "inquiries_recall_structured": cov["recall_lot_structured"],
        "inquiries_recall_regex_new_full": cov["recall_lot_newly_recovered_full"],
        "inquiries_recall_regex_new_partial": cov["recall_lot_newly_recovered_partial"],
        "july_total_inquiries": int((inq["ym"] == "2026-07").sum()),
        "july_quality_inquiries": int(len(jul_qual)),
        "july_quality_csat_mean": round(float(jul_qual["csat_score"].mean()), 2),
        "overall_csat_mean": round(float(inq["csat_score"].mean()), 2),
        "qa_dept_d108_july_max_overtime_hours": round(qa_jul_ot_h, 1),
        "backup_2026_07_25_lots": int(len(sat_lots)),
        "backup_2026_07_25_qty": int(sat_lots["produced_qty"].sum()),
        "backup_2026_07_25_f01_elec_kwh": round(float(f01_0725["electricity_kwh"].sum()), 1),
        "normal_sat_2026_07_18_f01_elec_kwh": round(float(f01_0718["electricity_kwh"].sum()), 1),
        "backup_2026_07_25_f01_gas_m3": round(float(f01_0725["gas_m3"].sum()), 1),
        "normal_sat_2026_07_18_f01_gas_m3": round(float(f01_0718["gas_m3"].sum()), 1),
        "backup_2026_07_25_f01_staff": f01_0725_staff_summary["active_staff"],
        "backup_2026_07_25_f01_attendance_rows": f01_0725_staff_summary["attendance_rows"],
        "backup_2026_07_25_f01_paid_leave_rows": f01_0725_staff_summary["paid_leave_rows"],
        "backup_2026_07_25_f01_holiday_work_true": int(f01_0725_att["holiday_work"].sum()),
        "returns_2026_07": int((ret_orders["ret_ym"] == "2026-07").sum()),
        "returns_2026_08": int((ret_orders["ret_ym"] == "2026-08").sum()),
        "returns_2026_h1_monthly_avg": round(
            float(
                ret_orders[ret_orders["ret_ym"].between("2026-01", "2026-06")]
                .groupby("ret_ym")
                .size()
                .mean()
            ),
            1,
        ),
    }

    # 5. Event 2: Android v5.4.0 Payment SDK Timeout (2026-09-16..25)
    # Deduplicate by event_id before computing funnel/error counts and session completion rates
    app_ev_dedup = app_ev.drop_duplicates(subset=["event_id"]).copy()
    errs_raw = app_ev[app_ev["event_name"] == "error"]
    errs_dedup = app_ev_dedup[app_ev_dedup["event_name"] == "error"]
    and540_win = app_ev_dedup[
        (app_ev_dedup["platform"].astype(str).str.startswith("Android"))
        & (app_ev_dedup["app_version"] == "5.4.0")
        & (app_ev_dedup["file_date"].between("2026-09-16", "2026-09-22"))
    ]
    pay_sessions = set(
        and540_win[and540_win["event_name"] == "add_payment_info"]["session_id"].dropna()
    )
    purch_sessions = set(and540_win[and540_win["event_name"] == "purchase"]["session_id"].dropna())
    err_sessions = set(and540_win[and540_win["event_name"] == "error"]["session_id"].dropna())
    pay_and_purch_sessions = pay_sessions & purch_sessions
    and532_win = app_ev_dedup[
        (app_ev_dedup["platform"].astype(str).str.startswith("Android"))
        & (app_ev_dedup["app_version"] == "5.3.2")
        & (app_ev_dedup["file_date"].between("2026-09-16", "2026-09-22"))
    ]
    and532_pay_sess = set(
        and532_win[and532_win["event_name"] == "add_payment_info"]["session_id"].dropna()
    )
    and532_purch_sess = set(
        and532_win[and532_win["event_name"] == "purchase"]["session_id"].dropna()
    )
    post_err_by_day = (
        errs_dedup[errs_dedup["file_date"] >= "2026-09-23"].groupby("file_date").size().to_dict()
    )
    ec_sep = orders[
        (orders["channel"] == "オンラインストア")
        & (orders["order_status"] == "完了")
        & (orders["date"].between("2026-09-09", "2026-09-29"))
    ]
    app_pre = ec_sep[
        (ec_sep["device"] == "アプリ") & (ec_sep["date"].between("2026-09-09", "2026-09-15"))
    ]
    app_dur = ec_sep[
        (ec_sep["device"] == "アプリ") & (ec_sep["date"].between("2026-09-16", "2026-09-22"))
    ]
    web_pre = ec_sep[
        (ec_sep["device"] == "Web") & (ec_sep["date"].between("2026-09-09", "2026-09-15"))
    ]
    web_dur = ec_sep[
        (ec_sep["device"] == "Web") & (ec_sep["date"].between("2026-09-16", "2026-09-22"))
    ]

    event_android = {
        "total_app_events_raw": int(len(app_ev)),
        "total_app_events_dedup": int(len(app_ev_dedup)),
        "duplicate_event_ids": int(len(app_ev) - len(app_ev_dedup)),
        "v4_legacy_events_raw": int((app_ev["schema"] == "v4").sum()),
        "total_error_events_raw": int(len(errs_raw)),
        "total_error_events_dedup": int(len(errs_dedup)),
        "android_540_timeout_errors_dedup": int(
            (errs_dedup["error_code"] == "PAYMENT_SDK_TIMEOUT").sum()
        ),
        "win_0916_0922_and540_add_payment_events_dedup": int(
            (and540_win["event_name"] == "add_payment_info").sum()
        ),
        "win_0916_0922_and540_error_events_dedup": int((and540_win["event_name"] == "error").sum()),
        "win_0916_0922_and540_purchase_events_dedup": int(
            (and540_win["event_name"] == "purchase").sum()
        ),
        "win_0916_0922_and540_pay_sessions": int(len(pay_sessions)),
        "win_0916_0922_and540_error_sessions": int(len(err_sessions)),
        "win_0916_0922_and540_purchase_sessions": int(len(purch_sessions)),
        "win_0916_0922_and540_session_completion_rate": round(
            len(pay_and_purch_sessions) / len(pay_sessions), 4
        )
        if pay_sessions
        else None,
        "win_0916_0922_and532_pay_sessions": int(len(and532_pay_sess)),
        "win_0916_0922_and532_purchase_sessions": int(len(and532_purch_sess)),
        "win_0916_0922_and532_errors_dedup": int((and532_win["event_name"] == "error").sum()),
        "post_0923_residual_errors_by_day_dedup": post_err_by_day,
        "app_completed_orders_pre_7d_avg": round(len(app_pre) / 7.0, 1),
        "app_completed_orders_dur_7d_avg": round(len(app_dur) / 7.0, 1),
        "web_completed_orders_pre_7d_avg": round(len(web_pre) / 7.0, 1),
        "web_completed_orders_dur_7d_avg": round(len(web_dur) / 7.0, 1),
        "app_sales_pre_7d_jpy": int(app_pre["total_incl_tax"].sum()),
        "app_sales_dur_7d_jpy": int(app_dur["total_incl_tax"].sum()),
    }

    # 6. Event 4: Price revisions 2025-04-01 vs 2026-04-01
    p_changes = detect_price_changes(price_hist).merge(
        products[["product_id", "category"]], on="product_id", how="left"
    )
    subs["cancel_ym"] = subs["cancel_date"].astype(str).str.slice(0, 7)
    price_canc = subs[(subs["status"] == "解約") & (subs["cancel_reason"] == "値上げのため")]
    price_inq = inq[
        inq["body"].fillna("").str.contains("値上|価格改定|高くなっ|値段が上", regex=True)
    ]
    completed_ids = set(orders[orders["order_status"] == "完了"]["order_id"])
    ol_comp = order_lines[order_lines["order_id"].isin(completed_ids)].merge(
        orders[["order_id", "ym"]], on="order_id", how="left"
    )
    pids_2025 = set(p_changes[p_changes["effective_date"] == "2025-04-01"]["product_id"])
    ol_2025 = (
        ol_comp[ol_comp["product_id"].isin(pids_2025) & ol_comp["ym"].between("2025-01", "2025-06")]
        .groupby("ym")
        .agg(qty=("quantity", "sum"), sales_excl=("line_subtotal", "sum"))
        .to_dict(orient="index")
    )
    event_price = {
        "rev_2025_04_products": int((p_changes["effective_date"] == "2025-04-01").sum()),
        "rev_2025_04_mean_pct": round(
            float(p_changes[p_changes["effective_date"] == "2025-04-01"]["pct_change"].mean()), 4
        ),
        "rev_2026_04_products": int((p_changes["effective_date"] == "2026-04-01").sum()),
        "rev_2026_04_mean_pct": round(
            float(p_changes[p_changes["effective_date"] == "2026-04-01"]["pct_change"].mean()), 4
        ),
        "sub_cancel_price_total": int(len(price_canc)),
        "sub_cancel_price_by_ym": price_canc.groupby("cancel_ym").size().to_dict(),
        "price_inquiries_total": int(len(price_inq)),
        "price_inquiries_by_ym": price_inq.groupby("ym").size().to_dict(),
        "rev_2025_monthly_qty_sales": ol_2025,
    }

    # 7. Event 5: GRD-01 Bearing seizure (2026-06-18) -> Drip bag delivery delay
    sr_jun = pd.read_csv(
        data_root / "02_manufacturing_iot/sensor_readings/sensor_readings_2026-06.csv"
    )
    grd_run = sr_jun[(sr_jun["equipment_id"] == "GRD-01") & (sr_jun["status"] == "RUN")].copy()
    grd_run["date"] = grd_run["timestamp"].str.slice(0, 10)
    grd_daily = grd_run.groupby("date")["vibration_mm_s"].agg(["mean", "max"])
    drip_pids = set(products[products["category"] == "ドリップバッグ"]["product_id"])
    drip_oids = set(order_lines[order_lines["product_id"].isin(drip_pids)]["order_id"])
    ec_jun = orders[
        orders["date"].between("2026-06-14", "2026-06-25")
        & orders["delivered_date"].notna()
        & orders["promised_delivery_date"].notna()
    ].copy()
    ec_jun["delayed"] = (
        pd.to_datetime(ec_jun["delivered_date"]) - pd.to_datetime(ec_jun["promised_delivery_date"])
    ).dt.days > 0
    ec_jun["has_drip"] = ec_jun["order_id"].isin(drip_oids)
    drip_18_19 = ec_jun[ec_jun["has_drip"] & ec_jun["date"].isin(["2026-06-18", "2026-06-19"])]
    drip_pre = ec_jun[ec_jun["has_drip"] & ec_jun["date"].between("2026-06-14", "2026-06-17")]
    wo_grd01 = fails[fails["work_order_id"] == "WO-2026-0070"].iloc[0]
    event_grd01 = {
        "work_order_id": "WO-2026-0070",
        "downtime_minutes": int(wo_grd01["downtime_minutes"]),
        "repair_cost_jpy": int(wo_grd01["repair_cost_jpy"]),
        "vib_mean_2026_06_01": round(float(grd_daily.loc["2026-06-01", "mean"]), 2),
        "vib_mean_2026_06_08": round(float(grd_daily.loc["2026-06-08", "mean"]), 2),
        "vib_mean_2026_06_15": round(float(grd_daily.loc["2026-06-15", "mean"]), 2),
        "vib_mean_2026_06_18": round(float(grd_daily.loc["2026-06-18", "mean"]), 2),
        "vib_max_2026_06_18": round(float(grd_daily.loc["2026-06-18", "max"]), 2),
        "vib_mean_2026_06_19": round(float(grd_daily.loc["2026-06-19", "mean"]), 2),
        "drip_delay_rate_0614_0617": round(float(drip_pre["delayed"].mean()), 4),
        "drip_delay_count_0618_0619": f"{int(drip_18_19['delayed'].sum())}/{len(drip_18_19)}",
        "delay_inquiries_0618_0628": int(
            len(
                inq[
                    inq["date"].between("2026-06-18", "2026-06-28")
                    & (inq["subcategory"] == "配送遅延")
                ]
            )
        ),
        "delay_inquiries_0607_0617": int(
            len(
                inq[
                    inq["date"].between("2026-06-07", "2026-06-17")
                    & (inq["subcategory"] == "配送遅延")
                ]
            )
        ),
        "drip_delay_inquiries_0618_0628": int(
            len(
                inq[
                    inq["date"].between("2026-06-18", "2026-06-28")
                    & (inq["subcategory"] == "配送遅延")
                    & inq["product_id"].isin(drip_pids)
                ]
            )
        ),
        "drip_delay_inquiries_0607_0617": int(
            len(
                inq[
                    inq["date"].between("2026-06-07", "2026-06-17")
                    & (inq["subcategory"] == "配送遅延")
                    & inq["product_id"].isin(drip_pids)
                ]
            )
        ),
    }

    # 8. Additional events: S10/S07 Energy-HVAC, S04 Shinjuku Attrition, CHL-01, CRM, S12
    s10_night = (
        energy[(energy["site_id"] == "S10") & (energy["hour"].between(0, 4))]
        .groupby("date")["electricity_kwh"]
        .sum()
    )
    s10_hv_stops = hvac[
        (hvac["site_id"] == "S10")
        & (hvac["event_type"] == "運転停止")
        & (hvac["event_time"].str.slice(0, 10).between("2026-06-10", "2026-07-03"))
    ]
    s07_e_ym = energy[energy["site_id"] == "S07"].groupby("ym")["electricity_kwh"].sum()
    s04_e = emps[emps["department_id"] == "D304"]
    s04_r = resign.merge(s04_e[["employee_id"]], on="employee_id")
    s04_inq = inq[(inq["store_id"] == "S04") | inq["body"].fillna("").str.contains("新宿店")]
    sr_sep = pd.read_csv(
        data_root / "02_manufacturing_iot/sensor_readings/sensor_readings_2026-09.csv"
    )
    chl_run = sr_sep[(sr_sep["equipment_id"] == "CHL-01") & (sr_sep["status"] == "RUN")].copy()
    chl_run["date"] = chl_run["timestamp"].str.slice(0, 10)
    chl_daily = chl_run.groupby("date").agg(
        press=("pressure_kpa", "mean"), temp=("temperature_c", "mean")
    )
    wo_chl01 = fails[fails["work_order_id"] == "WO-2026-0078"].iloc[0]
    f01_d = energy[energy["site_id"] == "F01"].groupby("date")["electricity_kwh"].sum()
    additional_events = {
        "s10_hvac_stop_missing_2026_0610_0703": {
            "stop_events_count": int(len(s10_hv_stops)),
            "night_00_05_median_kwh": round(float(s10_night.median()), 2),
            "night_00_05_max_kwh_2026_06_22": round(float(s10_night.loc["2026-06-22"]), 2),
        },
        "s07_manual_22c_2026_06_01": {
            "log_id": "HV024044",
            "jul_2025_kwh": round(float(s07_e_ym.loc["2025-07"]), 1),
            "jul_2026_kwh": round(float(s07_e_ym.loc["2026-07"]), 1),
            "aug_2025_kwh": round(float(s07_e_ym.loc["2025-08"]), 1),
            "aug_2026_kwh": round(float(s07_e_ym.loc["2026-08"]), 1),
        },
        "s04_shinjuku_attrition": {
            "ever_headcount": int(len(s04_e)),
            "resigned_total": int(len(s04_r)),
            "resigned_interpersonal": int((s04_r["reason_category"] == "人間関係").sum()),
            "resigned_2025_05_interpersonal": int(
                (
                    (s04_r["reason_category"] == "人間関係")
                    & s04_r["last_working_date"].str.startswith("2025-05")
                ).sum()
            ),
            "company_interpersonal_total": int((resign["reason_category"] == "人間関係").sum()),
            "s04_csat_mean": round(float(s04_inq["csat_score"].mean()), 2),
            "s04_csat_n": int(s04_inq["csat_score"].notna().sum()),
        },
        "chl01_refrigerant_leak_2026_09_28": {
            "work_order_id": "WO-2026-0078",
            "downtime_minutes": int(wo_chl01["downtime_minutes"]),
            "repair_cost_jpy": int(wo_chl01["repair_cost_jpy"]),
            "press_kpa_2026_09_01": round(float(chl_daily.loc["2026-09-01", "press"]), 1),
            "press_kpa_2026_09_28": round(float(chl_daily.loc["2026-09-28", "press"]), 1),
            "temp_c_2026_09_01": round(float(chl_daily.loc["2026-09-01", "temp"]), 2),
            "temp_c_2026_09_28": round(float(chl_daily.loc["2026-09-28", "temp"]), 2),
            "f01_elec_2026_09_25_kwh": round(float(f01_d.loc["2026-09-25"]), 1),
            "f01_elec_2026_09_28_kwh": round(float(f01_d.loc["2026-09-28"]), 1),
        },
        "cmp01_heatwave_trip_2026_08_07": {
            "work_order_id": "WO-2026-0073",
            "downtime_minutes": int(
                fails.loc[fails["work_order_id"] == "WO-2026-0073", "downtime_minutes"].iloc[0]
            ),
        },
        "sales_marketing_crm": {
            "total_leads": int(len(leads)),
            "cs_sourced_leads": int(leads["source_inquiry_id"].notna().sum()),
            "total_opportunities": int(len(opps)),
            "total_b2b_orders": int(len(b2b)),
        },
        "s12_shinsaibashi_close": {
            "close_date": "2025-12-28",
            "closing_reason_resignations": int((resign["reason_category"] == "店舗閉鎖").sum()),
            "energy_rows_2026": int(
                len(energy[(energy["site_id"] == "S12") & (energy["date"] >= "2026-01-01")])
            ),
        },
        "energy_quality": {
            "null_electricity_rows": int(energy["electricity_kwh"].isna().sum()),
            "null_outdoor_temp_rows": int(energy["outdoor_temp_c"].isna().sum()),
        },
    }

    # 9. Excel 8-format vs POS reconciliation (2026-10) on explicit 8 stores x 31 days grid
    df_excel = parse_store_daily_reports(data_root / "07_excel_reports/daily_reports")
    oct_dates = cal[cal["year_month"] == "2026-10"][["date"]]
    expected_grid = report_stores[["store_id"]].merge(oct_dates, how="cross")
    pos_oct = orders[
        (orders["channel"] == "店舗")
        & (orders["order_status"] == "完了")
        & (orders["ym"] == "2026-10")
    ]
    pos_oct_daily = pos_oct.groupby(["store_id", "date"], as_index=False).agg(
        pos_orders=("order_id", "count"),
        pos_incl=("total_incl_tax", "sum"),
        pos_excl=("subtotal_excl_tax", "sum"),
    )
    ex_grid = expected_grid.merge(
        df_excel,
        left_on=["store_id", "date"],
        right_on=["store_id", "report_date"],
        how="left",
    ).merge(pos_oct_daily, on=["store_id", "date"], how="left")
    missing_ex = ex_grid[ex_grid["format_id"].isna()]
    ex_valid = ex_grid[ex_grid["format_id"].notna()].copy()
    ex_valid["expected_diff"] = np.where(
        ex_valid["tax_basis"] == "excl_tax",
        ex_valid["sales_jpy_normalized"] - ex_valid["pos_excl"],
        ex_valid["sales_jpy_normalized"] - ex_valid["pos_incl"],
    )
    excel_summary = {
        "daily_report_files": int(
            sum(
                1
                for p in (data_root / "07_excel_reports/daily_reports").rglob("*")
                if p.is_file() and p.suffix.lower() in {".xlsx", ".csv"}
            )
        ),
        "purchase_order_files": int(
            len(list((data_root / "07_excel_reports/purchase_orders").rglob("*.xlsx")))
        ),
        "parsed_rows": int(len(df_excel)),
        "unique_store_days": int(df_excel[["store_id", "report_date"]].drop_duplicates().shape[0]),
        "duplicate_store_days": (
            df_excel[df_excel.duplicated(subset=["store_id", "report_date"], keep=False)][
                ["store_id", "report_date", "source_file", "sales_jpy_normalized"]
            ].to_dict(orient="records")
        ),
        "expected_store_days": int(len(expected_grid)),
        "missing_store_days": missing_ex[["store_id", "date", "pos_orders", "pos_incl"]].to_dict(
            orient="records"
        ),
        "discrepancies_gt_100_jpy": ex_valid[ex_valid["expected_diff"].abs() > 100][
            [
                "store_id",
                "report_date",
                "source_file",
                "tax_basis",
                "sales_jpy_normalized",
                "pos_incl",
                "pos_excl",
                "expected_diff",
            ]
        ].to_dict(orient="records"),
    }

    # 10. Top sales residuals (non-closure) + JMA weather check
    residuals = compute_sales_residuals(orders, stores, cal).merge(
        closures[["store_id", "date", "closure_id", "closure_type", "reason"]],
        on=["store_id", "date"],
        how="left",
    )
    top_neg = residuals[residuals["closure_id"].isna()].sort_values("z_score").head(10)
    top_pos = residuals.sort_values("z_score", ascending=False).head(5)

    jma_checks = _fetch_target_weather(cache_dir=cache_dir, skip_network=skip_jma_network)

    return {
        "dataset": {
            "url": CONTOSO_ZIP_URL,
            "version": "v1.0.0",
            "release_date": "2026-11-16",
            "size_bytes": dl.size_bytes,
            "sha256": dl.sha256,
            "total_data_files": len(inv_items),
            "domains": inv_summary,
            "non_utf8_files": non_utf8,
        },
        "known_observations": known_obs,
        "events": {
            "rst02_july_recall": event_rst02,
            "android_540_payment_timeout": event_android,
            "price_revisions": event_price,
            "grd01_june_bearing_seizure": event_grd01,
            "additional": additional_events,
        },
        "excel_reconciliation_2026_10": excel_summary,
        "inquiry_id_coverage": cov,
        "sales_residuals": {
            "top_negative_non_closure": top_neg[
                [
                    "store_id",
                    "date",
                    "is_holiday",
                    "order_count",
                    "sales_incl_tax",
                    "baseline_sales",
                    "residual",
                    "z_score",
                ]
            ]
            .round(2)
            .to_dict(orient="records"),
            "top_positive": top_pos[
                [
                    "store_id",
                    "date",
                    "is_holiday",
                    "order_count",
                    "sales_incl_tax",
                    "baseline_sales",
                    "residual",
                    "z_score",
                ]
            ]
            .round(2)
            .to_dict(orient="records"),
        },
        "jma_weather_checks": jma_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Contoso Coffee G0 exploration metrics.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path to write JSON summary.",
    )
    parser.add_argument(
        "--offline-jma",
        action="store_true",
        help="Do not fetch missing JMA pages from network; use local cache only.",
    )
    args = parser.parse_args()

    summary = run_exploration(skip_jma_network=args.offline_jma)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Summary written to: {args.output}")
    print("\n=== JMA WEATHER CHECKS ===")
    for label, entry in summary["jma_weather_checks"].items():
        obs = entry["observation"] or {}
        print(
            f"  {label:36s} {entry['station']} {entry['date']} | "
            f"precip={obs.get('precipitation_mm')}mm max1h={obs.get('max_hourly_precip_mm')}mm "
            f"tmax={obs.get('temp_max_c')}C sun={obs.get('sunshine_hours')}h "
            f"day={obs.get('weather_day')} night={obs.get('weather_night')}"
        )
    print("\n=== INQUIRY ID COVERAGE (UPDATED WITH COLLOQUIAL STORE) ===")
    cov = summary["inquiry_id_coverage"]
    print(
        f"  order_id: struct={cov['structured_order_id']}, regex={cov['regex_order_id_rows']}, "
        f"match={cov['regex_order_id_struct_match']}, new={cov['regex_order_id_newly_recovered']}"
    )
    print(
        f"  lot_no:   struct={cov['structured_lot_no']}, full={cov['regex_lot_full_rows']}, "
        f"partial={cov['regex_lot_partial_rows']}, match={cov['regex_lot_struct_match']}, "
        f"new={cov['regex_lot_newly_recovered']}"
    )
    print(
        f"  store_id: struct={cov['structured_store_id']}, regex={cov['regex_store_id_rows']}, "
        f"match={cov['regex_store_id_struct_match']}, new={cov['regex_store_id_newly_recovered']}"
    )


if __name__ == "__main__":
    main()
