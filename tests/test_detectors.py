"""Unit tests for Fabric-portable pure detection functions."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.contoso.detectors import (
    compute_sales_residuals,
    detect_price_changes,
    extract_inquiry_ids,
    reconcile_closures_and_pos,
)


def test_reconcile_closures_respects_time_boundary_channel_status_and_dedup() -> None:
    closures = pd.DataFrame(
        [
            {
                "closure_id": "CL0040",
                "store_id": "S03",
                "date": "2026-09-20",
                "closure_type": "短縮営業",
                "reason": "大雨のため 16 時で閉店",
            },
            {
                "closure_id": "CL0027",
                "store_id": "S03",
                "date": "2025-02-08",
                "closure_type": "改装休業",
                "reason": "店内改装工事",
            },
        ]
    )
    orders = pd.DataFrame(
        [
            # Exactly 16:00:00 -> NOT strictly after 16:00:00
            {
                "order_id": "S03-260920-0006",
                "order_datetime": "2026-09-20 16:00:00",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 1000,
            },
            # 16:00:01 -> strictly after 16:00:00 (counted once even if duplicated)
            {
                "order_id": "S03-260920-0007",
                "order_datetime": "2026-09-20 16:00:01",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 1200,
            },
            {
                "order_id": "S03-260920-0007",
                "order_datetime": "2026-09-20 16:00:01",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 1200,
            },
            # 20:27:29 -> counted
            {
                "order_id": "S03-260920-0010",
                "order_datetime": "2026-09-20 20:27:29",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 1500,
            },
            # Cancelled after 16:00 -> excluded
            {
                "order_id": "S03-260920-0011",
                "order_datetime": "2026-09-20 19:00:00",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "キャンセル",
                "total_incl_tax": 900,
            },
            # Non-store channel -> excluded
            {
                "order_id": "EC260920-00001",
                "order_datetime": "2026-09-20 21:00:00",
                "channel": "オンラインストア",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 3000,
            },
        ]
    )

    res = reconcile_closures_and_pos(closures, orders, after_time="16:00:00")
    by_id = res.set_index("closure_id")

    assert by_id.loc["CL0040", "total_completed_orders"] == 3
    assert by_id.loc["CL0040", "after_cutoff_orders"] == 2
    assert by_id.loc["CL0040", "last_after_order_id"] == "S03-260920-0010"
    assert by_id.loc["CL0040", "last_after_order_time"] == "20:27:29"
    assert by_id.loc["CL0040", "after_cutoff_sales_incl_tax"] == 2700

    assert by_id.loc["CL0027", "total_completed_orders"] == 0
    assert by_id.loc["CL0027", "after_cutoff_orders"] == 0
    assert pd.isna(by_id.loc["CL0027", "last_after_order_id"])


def test_reconcile_closures_handles_preexisting_date_column_on_orders() -> None:
    closures = pd.DataFrame(
        [
            {
                "closure_id": "CL1",
                "store_id": "S03",
                "date": "2026-09-20",
                "closure_type": "短縮営業",
                "reason": "大雨のため 16 時で閉店",
            }
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "order_id": "S03-260920-0010",
                "order_datetime": "2026-09-20 20:27:29",
                "date": "2026-09-20",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 712,
            }
        ]
    )

    res = reconcile_closures_and_pos(closures, orders, after_time="16:00:00")
    assert res.iloc[0]["after_cutoff_orders"] == 1
    assert res.iloc[0]["last_after_order_id"] == "S03-260920-0010"


def test_detect_price_changes_finds_revisions_and_percentages() -> None:
    ph = pd.DataFrame(
        [
            {
                "price_id": "PR1",
                "product_id": "P001",
                "valid_from": "2024-01-01",
                "valid_to": "2025-04-01",
                "unit_price": 1000,
            },
            {
                "price_id": "PR2",
                "product_id": "P001",
                "valid_from": "2025-04-01",
                "valid_to": None,
                "unit_price": 1150,
            },
            {
                "price_id": "PR3",
                "product_id": "P002",
                "valid_from": "2024-01-01",
                "valid_to": None,
                "unit_price": 500,
            },
        ]
    )

    changes = detect_price_changes(ph)
    assert len(changes) == 1
    row = changes.iloc[0]
    assert row["product_id"] == "P001"
    assert row["effective_date"] == "2025-04-01"
    assert row["old_price"] == 1000
    assert row["new_price"] == 1150
    assert row["price_diff"] == 150
    assert row["pct_change"] == pytest.approx(0.15)


def test_compute_sales_residuals_keeps_zero_sales_days_and_excludes_inactive_dates() -> None:
    stores = pd.DataFrame(
        [
            {
                "store_id": "S03",
                "store_type": "直営店",
                "open_date": "2025-02-01",
                "close_date": "2025-02-22",
            }
        ]
    )
    # Four Saturdays in Feb 2025 (2025-02-01, 08, 15, 22) plus 2025-03-01 (after close)
    calendar = pd.DataFrame(
        [
            {"date": "2025-01-25", "month": 1, "weekday_num": 6, "is_holiday": False},
            {"date": "2025-02-01", "month": 2, "weekday_num": 6, "is_holiday": False},
            {"date": "2025-02-08", "month": 2, "weekday_num": 6, "is_holiday": False},
            {"date": "2025-02-15", "month": 2, "weekday_num": 6, "is_holiday": False},
            {"date": "2025-02-22", "month": 2, "weekday_num": 6, "is_holiday": False},
            {"date": "2025-03-01", "month": 3, "weekday_num": 6, "is_holiday": False},
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "order_id": "S03-250201-0001",
                "order_datetime": "2025-02-01 10:00:00",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 10000,
            },
            # 2025-02-08 intentionally absent -> 0 sales day!
            {
                "order_id": "S03-250215-0001",
                "order_datetime": "2025-02-15 10:00:00",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 10000,
            },
            {
                "order_id": "S03-250222-0001",
                "order_datetime": "2025-02-22 10:00:00",
                "channel": "店舗",
                "store_id": "S03",
                "order_status": "完了",
                "total_incl_tax": 10000,
            },
        ]
    )

    res = compute_sales_residuals(orders, stores, calendar)
    assert list(res["date"]) == ["2025-02-01", "2025-02-08", "2025-02-15", "2025-02-22"]
    feb08 = res.set_index("date").loc["2025-02-08"]
    assert feb08["order_count"] == 0
    assert feb08["sales_incl_tax"] == 0
    assert feb08["baseline_sales"] == pytest.approx(10000.0)
    assert feb08["residual"] == pytest.approx(-10000.0)


def test_extract_inquiry_ids_handles_variants_dedup_and_boundaries() -> None:
    text = (
        "渋谷店で購入した注文番号 Ｓ０３－２６０９２０－００１０ と "
        "ec24010500012（再掲：EC240105-00012）、定期便 sb240602-00003 について。"
        "袋のロットは l240108-d-04、L240124R104、L250110-O-02、L250110-P-03、"
        "一部印字は 240108-D です。"
        "無関係なコード XEC240105-00012Z は無視してください。"
    )
    store_names = {"S03": "渋谷店", "S04": "新宿店"}

    extracted = extract_inquiry_ids(text, store_names=store_names)

    assert extracted["order_ids"] == [
        "S03-260920-0010",
        "EC240105-00012",
        "SB240602-00003",
    ]
    assert extracted["lot_nos"] == [
        "L240108-D-04",
        "L240124-R1-04",
        "L250110-O-02",
        "L250110-P-03",
    ]
    assert extracted["partial_lot_nos"] == ["240108-D"]
    assert extracted["store_ids"] == ["S03"]


def test_extract_inquiry_ids_matches_colloquial_store_reference() -> None:
    text = "昨日、新宿のお店で忘れ物をしました。広島紙屋町のお店は営業していますか？"
    store_names = {"S04": "新宿店", "S14": "広島紙屋町店"}

    extracted = extract_inquiry_ids(text, store_names=store_names)

    assert extracted["store_ids"] == ["S04", "S14"]
