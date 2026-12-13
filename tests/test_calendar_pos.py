"""Unit tests for store lifecycle calendar and 4-source reconciliation (RF-2)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.pipeline.calendar_pos import (
    build_dim_store_date,
    build_store_daily_reconciliation,
)
from scripts.pipeline.gold_schema import validate_gold_parquet, write_gold_parquet


def test_build_dim_store_date_separates_four_statuses_and_store_lifecycle() -> None:
    stores = pd.DataFrame(
        [
            ("S03", "渋谷店", "直営店", "2012-03-01", None),
            ("S09", "金沢香林坊店", "直営店", "2025-04-18", None),
            ("S12", "心斎橋店", "直営店", "2017-07-01", "2025-12-28"),
            ("S16", "那覇国際通り店", "直営店", "2025-11-21", None),
            ("W01", "オンラインストア", "EC", "2016-01-15", None),
        ],
        columns=["store_id", "store_name", "store_type", "open_date", "close_date"],
    )
    calendar = pd.DataFrame(
        [
            ("2025-02-08", "2025-02", 6, True, False),
            ("2025-02-09", "2025-02", 7, True, False),
            ("2025-02-10", "2025-02", 1, False, False),
            ("2025-02-11", "2025-02", 2, False, True),
            ("2025-04-17", "2025-04", 4, False, False),
            ("2025-04-18", "2025-04", 5, False, False),
            ("2025-11-20", "2025-11", 4, False, False),
            ("2025-11-21", "2025-11", 5, False, False),
            ("2025-12-28", "2025-12", 7, True, False),
            ("2025-12-29", "2025-12", 1, False, False),
            ("2026-11-01", "2026-11", 7, True, False),
        ],
        columns=["date", "year_month", "weekday_num", "is_weekend", "is_holiday"],
    )
    closures = pd.DataFrame(
        [
            ("CL0027", "S03", "2025-02-08", "改装休業", "店内改装工事"),
            ("CL0099", "S03", "2025-02-11", "短縮営業", "大雪のため短縮営業"),
        ],
        columns=["closure_id", "store_id", "date", "closure_type", "reason"],
    )
    orders = pd.DataFrame(
        [
            # Duplicate order_id -> counted once
            ("S09-250418-0001", "2025-04-18 10:00:00", "店舗", "S09", "完了", 1500, 1364),
            ("S09-250418-0001", "2025-04-18 10:00:00", "店舗", "S09", "完了", 1500, 1364),
            # Cancelled order on S03 2025-02-10 -> excluded so day remains loaded_zero
            ("S03-250210-0001", "2025-02-10 12:00:00", "店舗", "S03", "キャンセル", 800, 727),
            # EC order on 2025-02-08 -> establishes source coverage without store sales
            (
                "EC250208-00001",
                "2025-02-08 09:00:00",
                "オンラインストア",
                "W01",
                "完了",
                3000,
                2727,
            ),
            ("S12-251228-0001", "2025-12-28 11:00:00", "店舗", "S12", "完了", 2200, 2000),
            ("S16-251121-0001", "2025-11-21 10:00:00", "店舗", "S16", "完了", 1800, 1636),
        ],
        columns=[
            "order_id",
            "order_datetime",
            "channel",
            "store_id",
            "order_status",
            "total_incl_tax",
            "subtotal_excl_tax",
        ],
    )

    dim = build_dim_store_date(
        stores,
        calendar,
        orders,
        closures,
        source_coverage_start="2025-02-08",
        source_coverage_end="2026-10-31",
        missing_store_dates={("S03", "2025-02-09")},
    )

    # EC store W01 must be excluded from physical store calendar
    assert "W01" not in set(dim["store_id"])
    by_key = dim.set_index("store_date_key")

    # Store lifecycle boundaries -> missing_source with NULL metrics
    for key in [
        "S09_2025-04-17",  # before open_date
        "S16_2025-11-20",  # before open_date
        "S12_2025-12-29",  # after close_date
        "S03_2026-11-01",  # outside POS source coverage
        "S03_2025-02-09",  # explicit missing_store_dates
    ]:
        row = by_key.loc[key]
        assert row["sales_day_status"] == "missing_source", key
        assert pd.isna(row["pos_order_count"]), key
        assert pd.isna(row["pos_sales_incl_tax"]), key

    # Active open dates with sales -> active_sales (deduped)
    s09_open = by_key.loc["S09_2025-04-18"]
    assert bool(s09_open["is_store_active"]) is True
    assert s09_open["sales_day_status"] == "active_sales"
    assert s09_open["pos_order_count"] == 1
    assert s09_open["pos_sales_incl_tax"] == 1500

    # Planned full-day closure with 0 orders -> closed_planned with 0
    s03_closed = by_key.loc["S03_2025-02-08"]
    assert s03_closed["sales_day_status"] == "closed_planned"
    assert s03_closed["pos_order_count"] == 0
    assert s03_closed["pos_sales_incl_tax"] == 0
    assert s03_closed["closure_id"] == "CL0027"

    # Loaded open day with 0 completed orders -> loaded_zero with 0
    for key in ["S03_2025-02-10", "S03_2025-02-11"]:
        row = by_key.loc[key]
        assert row["sales_day_status"] == "loaded_zero", key
        assert row["pos_order_count"] == 0
        assert row["pos_sales_incl_tax"] == 0


def test_build_store_daily_reconciliation_detects_all_five_evidence_statuses(
    tmp_path: Path,
) -> None:
    stores = pd.DataFrame(
        [
            ("S03", "渋谷店", "直営店", "2012-03-01", None),
            ("S09", "金沢香林坊店", "直営店", "2025-04-18", None),
        ],
        columns=["store_id", "store_name", "store_type", "open_date", "close_date"],
    )
    dates = [
        "2024-01-01",  # full-day closure before BEMS/att -> missing_evidence
        "2024-05-28",  # rain 16h before BEMS/att, POS after 16h -> conflict_partial
        "2025-02-08",  # CL0027 renovation contrast -> consistent_closed
        "2025-12-31",  # NYE 17h closure -> conflict_2v2
        "2026-09-06",  # normal Sunday -> consistent_open
        "2026-09-13",  # normal Sunday -> consistent_open
        "2026-09-20",  # CL0040 rain 16h closure -> conflict_2v2
    ]
    calendar = pd.DataFrame(
        [(d, d[:7], 7, True, False) for d in dates],
        columns=["date", "year_month", "weekday_num", "is_weekend", "is_holiday"],
    )
    closures = pd.DataFrame(
        [
            ("CL0001", "S03", "2024-01-01", "年始休業", "元日休業"),
            ("CL0019", "S03", "2024-05-28", "短縮営業", "大雨のため 16 時で閉店"),
            ("CL0027", "S03", "2025-02-08", "改装休業", "店内改装工事"),
            ("CL0030", "S03", "2025-12-31", "短縮営業", "大晦日のため 17 時で閉店"),
            ("CL0040", "S03", "2026-09-20", "短縮営業", "大雨のため 16 時で閉店"),
        ],
        columns=["closure_id", "store_id", "date", "closure_type", "reason"],
    )
    orders = pd.DataFrame(
        [
            # 2024-05-28 rain 16h: 2 orders after 16:00
            ("S03-240528-0001", "2024-05-28 17:15:00", "店舗", "S03", "完了", 1000, 909),
            ("S03-240528-0002", "2024-05-28 18:45:00", "店舗", "S03", "完了", 1200, 1091),
            # 2025-12-31 NYE 17h: 17:00:00 exact (not after) + 17:30:00 (after)
            ("S03-251231-0001", "2025-12-31 17:00:00", "店舗", "S03", "完了", 800, 727),
            ("S03-251231-0002", "2025-12-31 17:30:00", "店舗", "S03", "完了", 900, 818),
            # Normal Sundays
            ("S03-260906-0001", "2026-09-06 19:00:00", "店舗", "S03", "完了", 2000, 1818),
            ("S03-260913-0001", "2026-09-13 19:30:00", "店舗", "S03", "完了", 2100, 1909),
            # 2026-09-20 CL0040: 16:00:00 exact + 4 orders strictly after 16:00, last at 20:27:29
            ("S03-260920-0006", "2026-09-20 16:00:00", "店舗", "S03", "完了", 600, 545),
            ("S03-260920-0007", "2026-09-20 17:21:41", "店舗", "S03", "完了", 4860, 4418),
            ("S03-260920-0008", "2026-09-20 17:35:33", "店舗", "S03", "完了", 518, 471),
            ("S03-260920-0009", "2026-09-20 19:34:04", "店舗", "S03", "完了", 1144, 1040),
            ("S03-260920-0010", "2026-09-20 20:27:29", "店舗", "S03", "完了", 712, 647),
            # S09 active open day
            ("S09-260906-0001", "2026-09-06 14:00:00", "店舗", "S09", "完了", 1500, 1364),
        ],
        columns=[
            "order_id",
            "order_datetime",
            "channel",
            "store_id",
            "order_status",
            "total_incl_tax",
            "subtotal_excl_tax",
        ],
    )

    # Energy 30-min starts 2024-11-01 (so 2024-01-01 and 2024-05-28 are missing)
    energy_rows = []
    for d, kwh_per_slot in [
        ("2025-02-08", 2.0),  # closed: 16 kWh in 17..20
        ("2025-12-31", 2.0),  # shortened: 16 kWh
        ("2026-09-06", 9.0),  # normal: 72 kWh
        ("2026-09-13", 9.0),  # normal: 72 kWh
        ("2026-09-20", 2.0),  # CL0040: 16 kWh -> ratio ~ 0.222
    ]:
        for hr in (17, 18, 19, 20):
            for mm in ("00", "30"):
                energy_rows.append(("S03", f"{d} {hr:02d}:{mm}:00", kwh_per_slot))
    # S09 pre-opening low energy (should NOT corrupt S09 open-day baseline!)
    for hr in (17, 18, 19, 20):
        for mm in ("00", "30"):
            energy_rows.append(("S09", f"2025-02-08 {hr:02d}:{mm}:00", 1.0))
            energy_rows.append(("S09", f"2026-09-06 {hr:02d}:{mm}:00", 8.0))
    energy = pd.DataFrame(energy_rows, columns=["site_id", "timestamp", "electricity_kwh"])

    hvac = pd.DataFrame(
        [
            ("HV1", "S03", "2025-12-31 17:00:00", "運転停止"),
            ("HV2", "S03", "2026-09-06 21:15:00", "運転停止"),
            ("HV3", "S03", "2026-09-13 21:15:00", "運転停止"),
            ("HV028890", "S03", "2026-09-20 17:00:00", "運転停止"),
            ("HV4", "S09", "2026-09-06 20:15:00", "運転停止"),
        ],
        columns=["log_id", "site_id", "event_time", "event_type"],
    )

    attendance = pd.DataFrame(
        [
            # Coverage starts 2024-11-01; S03 intentionally has 0 rows on 2025-02-08
            ("A0", "E0", "2024-11-01", "S03", "2024-11-01 21:00:00"),
            ("A1", "E1", "2025-12-31", "S03", "2025-12-31 20:30:00"),
            ("A2", "E1", "2026-09-06", "S03", "2026-09-06 21:00:00"),
            ("A3", "E1", "2026-09-13", "S03", "2026-09-13 21:00:00"),
            ("A4", "E1", "2026-09-20", "S03", "2026-09-20 21:02:00"),
            ("A5", "E2", "2026-09-20", "S03", "2026-09-20 21:45:00"),
            ("A6", "E3", "2026-09-20", "S03", "2026-09-20 15:30:00"),
            ("A7", "E9", "2026-09-06", "S09", "2026-09-06 20:00:00"),
        ],
        columns=["attendance_id", "employee_id", "work_date", "site_id", "clock_out"],
    )

    dim = build_dim_store_date(
        stores,
        calendar,
        orders,
        closures,
        source_coverage_start="2024-01-01",
        source_coverage_end="2026-10-31",
    )
    fact = build_store_daily_reconciliation(
        dim, orders, closures, energy, hvac, attendance
    )
    by_key = fact.set_index("store_date_key")

    # CL0040 -> conflict_2v2
    cl40 = by_key.loc["S03_2026-09-20"]
    assert cl40["closure_id"] == "CL0040"
    assert cl40["evidence_status"] == "conflict_2v2"
    assert bool(cl40["conflict_flag"]) is True
    assert cl40["post_close_order_count"] == 4
    assert cl40["last_order_time"] == "20:27:29"
    assert cl40["last_post_close_order_id"] == "S03-260920-0010"
    assert cl40["evening_energy_ratio"] == pytest.approx(16.0 / 72.0, abs=1e-4)
    assert cl40["late_shift_count"] == 2

    # NYE 17h -> conflict_2v2 with exact 17:00:00 boundary excluded
    nye = by_key.loc["S03_2025-12-31"]
    assert nye["evidence_status"] == "conflict_2v2"
    assert bool(nye["conflict_flag"]) is True
    assert nye["post_close_order_count"] == 1
    assert nye["last_order_time"] == "17:30:00"

    # CL0027 contrast -> consistent_closed
    cl27 = by_key.loc["S03_2025-02-08"]
    assert cl27["evidence_status"] == "consistent_closed"
    assert bool(cl27["conflict_flag"]) is False
    assert cl27["post_close_order_count"] == 0
    assert cl27["late_shift_count"] == 0

    # Normal Sunday -> consistent_open
    norm = by_key.loc["S03_2026-09-13"]
    assert norm["evidence_status"] == "consistent_open"
    assert bool(norm["conflict_flag"]) is False

    # Pre-2024-11 rain 16h with POS after 16h -> conflict_partial
    pre_rain = by_key.loc["S03_2024-05-28"]
    assert pre_rain["evidence_status"] == "conflict_partial"
    assert bool(pre_rain["conflict_flag"]) is True
    assert pre_rain["post_close_order_count"] == 2

    # Pre-2024-11 New Year full-day closure (BEMS/att missing, POS=0) -> missing_evidence
    pre_ny = by_key.loc["S03_2024-01-01"]
    assert pre_ny["evidence_status"] == "missing_evidence"
    assert bool(pre_ny["conflict_flag"]) is False

    # S09 baseline excludes pre-opening 2025-02-08 low energy -> 2026-09-06 ratio is 1.0
    s09_open = by_key.loc["S09_2026-09-06"]
    assert s09_open["evening_energy_ratio"] == pytest.approx(1.0)
    assert s09_open["evidence_status"] == "consistent_open"
    assert by_key.loc["S09_2025-02-08"]["evidence_status"] == "missing_evidence"

    # Both tables satisfy Gold schema contract on disk
    p_dim = write_gold_parquet(
        dim,
        tmp_path / "dim_store_date.parquet",
        table_name="dim_store_date",
        primary_key="store_date_key",
    )
    p_fact = write_gold_parquet(
        fact,
        tmp_path / "fact_store_daily_reconciliation.parquet",
        table_name="fact_store_daily_reconciliation",
        primary_key="store_date_key",
    )
    validate_gold_parquet(p_dim, table_name="dim_store_date", primary_key="store_date_key")
    validate_gold_parquet(
        p_fact, table_name="fact_store_daily_reconciliation", primary_key="store_date_key"
    )


def test_calendar_pos_empty_pos_missing_pos_conflict_attendance_edges_and_incomplete_energy() -> (
    None
):
    stores = pd.DataFrame(
        [
            ("S03", "渋谷店", "直営店", "2020-01-01", None),
            ("S04", "新宿店", "直営店", "2020-01-01", None),
        ],
        columns=["store_id", "store_name", "store_type", "open_date", "close_date"],
    )
    calendar = pd.DataFrame(
        [
            ("2026-09-19", "2026-09", 6, True, False),
            ("2026-09-20", "2026-09", 7, True, False),
            ("2026-09-21", "2026-09", 1, False, True),
            ("2026-09-22", "2026-09", 2, False, False),
        ],
        columns=["date", "year_month", "weekday_num", "is_weekend", "is_holiday"],
    )
    empty_orders = pd.DataFrame(
        columns=[
            "order_id",
            "order_datetime",
            "channel",
            "store_id",
            "order_status",
            "total_incl_tax",
            "subtotal_excl_tax",
        ]
    )
    closures = pd.DataFrame(
        [
            ("CL1", "S03", "2026-09-20", "短縮営業", "大雨のため 16 時で閉店"),
            ("CL2", "S03", "2026-09-21", "短縮営業", "大雨のため 16 時で閉店"),
            ("CL3", "S03", "2026-09-22", "短縮営業", "大雨のため 16 時で閉店"),
        ],
        columns=["closure_id", "store_id", "date", "closure_type", "reason"],
    )

    # 1. Empty POS feed with no coverage bounds -> missing_source (NEVER loaded_zero)
    dim_empty = build_dim_store_date(stores, calendar, empty_orders, closures)
    assert set(dim_empty["sales_day_status"]) == {"missing_source"}
    assert dim_empty["pos_order_count"].isna().all()

    # 2. POS missing on active day must STILL detect conflict among closure vs facility/attendance,
    #    18:00:00 exact and overnight 01:00:00 count as late shifts, NULL clock_out -> missing,
    #    <8 energy slots invalidated, and store without attendance stays missing (not 0)
    orders_partial = pd.DataFrame(
        [("O1", "2026-09-19 12:00:00", "店舗", "S03", "完了", 1000, 909)],
        columns=empty_orders.columns,
    )
    dim = build_dim_store_date(
        stores,
        calendar,
        orders_partial,
        closures,
        source_coverage_start="2026-09-19",
        source_coverage_end="2026-09-22",
        missing_store_dates={("S03", "2026-09-20")},
    )
    # 2026-09-19: complete 8 slots (72 kWh) baseline; 2026-09-20: complete 8 slots (72 kWh, open);
    # 2026-09-21: only 7 slots -> incomplete energy -> facility_signal='missing'
    en_rows = []
    for d, n_slots, kwh in [
        ("2026-09-19", 8, 9.0),
        ("2026-09-20", 8, 9.0),
        ("2026-09-21", 7, 1.0),
    ]:
        slots = [(h, m) for h in (17, 18, 19, 20) for m in ("00", "30")][:n_slots]
        for h, m in slots:
            en_rows.append(("S03", f"{d} {h:02d}:{m}:00", kwh))
    energy = pd.DataFrame(en_rows, columns=["site_id", "timestamp", "electricity_kwh"])
    hvac = pd.DataFrame(columns=["log_id", "site_id", "event_time", "event_type"])

    # Attendance for S03 only (S04 has 0 rows -> must be missing, NOT 0 staff!):
    # - 2026-09-20: exact 18:00:00 clock_out -> late shift (open)
    # - 2026-09-21: overnight 2026-09-22 01:00:00 clock_out -> late shift (open)
    # - 2026-09-22: missing clock_out (NULL) with no leave_type -> attendance_signal='missing'
    attendance = pd.DataFrame(
        [
            ("A1", "E1", "2026-09-19", "S03", "2026-09-19 09:00:00", "2026-09-19 20:00:00", None),
            ("A2", "E1", "2026-09-20", "S03", "2026-09-20 09:00:00", "2026-09-20 18:00:00", None),
            ("A3", "E1", "2026-09-21", "S03", "2026-09-21 15:00:00", "2026-09-22 01:00:00", None),
            ("A4", "E1", "2026-09-22", "S03", "2026-09-22 10:00:00", None, None),
        ],
        columns=[
            "attendance_id",
            "employee_id",
            "work_date",
            "site_id",
            "clock_in",
            "clock_out",
            "leave_type",
        ],
    )

    fact = build_store_daily_reconciliation(dim, orders_partial, closures, energy, hvac, attendance)
    by_k = fact.set_index("store_date_key")

    # 2026-09-20: POS missing, but facility=open & attendance(18:00:00)=open vs closure -> conflict!
    r20 = by_k.loc["S03_2026-09-20"]
    assert r20["pos_signal"] == "missing"
    assert r20["late_shift_count"] == 1
    assert r20["attendance_signal"] == "open"
    assert r20["evidence_status"] == "conflict_partial"
    assert bool(r20["conflict_flag"]) is True

    # 2026-09-21: <8 energy slots -> evening_energy_ratio is NA (not false closed), overnight=late
    r21 = by_k.loc["S03_2026-09-21"]
    assert pd.isna(r21["evening_energy_ratio"])
    assert r21["facility_signal"] == "missing"
    assert r21["late_shift_count"] == 1
    assert r21["attendance_signal"] == "open"
    assert bool(r21["conflict_flag"]) is True

    # 2026-09-22: NULL clock_out on shortened day -> attendance_signal='missing' (not closed)
    r22 = by_k.loc["S03_2026-09-22"]
    assert r22["attendance_signal"] == "missing"
    assert r22["evidence_status"] == "missing_evidence"

    # S04 has no attendance rows at all -> attendance_signal='missing' (not closed/0)
    assert by_k.loc["S04_2026-09-19", "attendance_signal"] == "missing"
