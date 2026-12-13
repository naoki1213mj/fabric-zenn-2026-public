"""Unit tests for app log deduplication, v4/v5 normalization, and payment funnel."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.pipeline.app_logs import (
    compute_payment_funnel,
    load_and_normalize_app_events,
    normalize_app_event_records,
    normalize_os_fields,
    summarize_payment_funnel_window,
)
from scripts.pipeline.gold_schema import validate_gold_parquet, write_gold_parquet


@pytest.mark.parametrize(
    ("platform", "os_version", "expected"),
    [
        ("Android 15", None, ("Android", "15")),
        ("iOS 26.6", None, ("iOS", "26.6")),
        ("Android", "14", ("Android", "14")),
        ("Android 15", "15", ("Android", "15")),
        ("android 16", None, ("Android", "16")),
        ("ios", "27.0", ("iOS", "27.0")),
        ("  ", None, (None, None)),
        (None, None, (None, None)),
    ],
)
def test_normalize_os_fields_splits_combined_platform_and_normalizes_case(
    platform: str | None,
    os_version: str | None,
    expected: tuple[str | None, str | None],
) -> None:
    assert normalize_os_fields(platform, os_version) == expected


def test_normalize_app_event_records_dedup_v5_v4_android15_and_z_tz_fix(
    tmp_path: Path,
) -> None:
    v5_purchase = {
        "event_id": "evt-v5-1",
        "event_name": "purchase",
        "event_timestamp": "2026-09-16T10:15:00.000+09:00",
        "received_at": "2026-09-16T10:15:01.000+09:00",
        "schema_version": "5",
        "user": {"anonymous_id": "a1", "member_id_hash": "m1", "is_logged_in": True},
        "session": {"session_id": "s1", "session_seq": 5, "traffic_source": "organic"},
        "screen": {"name": "order_complete", "previous": "payment"},
        "device": {
            "platform": "Android 15",  # combined platform string mixed into v5
            "os_version": None,
            "model": "Pixel 9",
            "app_version": "5.4.0",
            "locale": "ja-JP",
        },
        "geo": {"prefecture": "東京都"},
        "params": {
            "order_id": "EC260916-00001",
            "value": 3500,
            "payment_method": "クレジットカード",
            "items": [
                {"product_id": "P001", "quantity": 1, "price": 1500},
                {"product_id": "P002", "quantity": 2, "price": 1000},
            ],
        },
    }
    # Exact duplicate of evt-v5-1 -> must be removed
    v5_dup = dict(v5_purchase)

    # v5 with mislabeled Z suffix (JST local clock stamped with Z -> 9h ahead of received_at)
    v5_z_mislabeled = {
        "event_id": "evt-v5-zfix",
        "event_name": "app_open",
        "event_timestamp": "2026-09-16T22:30:00.000Z",
        "received_at": "2026-09-16T22:30:01.200+09:00",
        "schema_version": "5",
        "user": {"anonymous_id": "a2", "member_id_hash": None, "is_logged_in": False},
        "session": {"session_id": "s2", "session_seq": 1, "traffic_source": "direct"},
        "screen": {"name": "home", "previous": None},
        "device": {
            "platform": "Android",
            "os_version": "15",
            "model": "moto g64",
            "app_version": "5.3.2",
            "locale": "ja-JP",
        },
        "geo": {"prefecture": "大阪府"},
        "params": {},
    }

    # v5 with genuine UTC Z suffix (2026-09-16T01:00:00Z == 2026-09-16T10:00:00+09:00)
    v5_z_true_utc = {
        "event_id": "evt-v5-utc",
        "event_name": "app_open",
        "event_timestamp": "2026-09-16T01:00:00.000Z",
        "received_at": "2026-09-16T10:00:01.000+09:00",
        "schema_version": "5",
        "user": {"anonymous_id": "a3", "member_id_hash": None, "is_logged_in": False},
        "session": {"session_id": "s3", "session_seq": 1, "traffic_source": "direct"},
        "screen": {"name": "home", "previous": None},
        "device": {
            "platform": "iOS",
            "os_version": "26.6",
            "model": "iPhone 15",
            "app_version": "5.4.0",
            "locale": "ja-JP",
        },
        "geo": {"prefecture": "東京都"},
        "params": {},
    }

    # v4.9.3 flat schema with epoch ms (2026-09-16T12:00:00+09:00 -> 2026-09-16T03:00:00Z)
    v4_legacy = {
        "eventId": "evt-v4-1",
        "name": "purchase",
        "ts": 1789527600000,
        "uid": "a4",
        "memberHash": "m4",
        "sid": "s4",
        "screenName": "order_complete",
        "os": "iOS 26.4",
        "appVer": "4.9.3",
        "orderNo": "EC260916-00009",
        "amount": 4056,
        "items": "P004x1,P009x2",
        "coupon": "CP10",
    }

    # v4 flat format with Android 15 + 5.4.0 error
    v4_540_err = {
        "eventId": "evt-v4-err",
        "name": "error",
        "ts": 1789984824925,  # 2026-09-21T19:00:24.925+09:00
        "uid": "a5",
        "memberHash": "m5",
        "sid": "s5",
        "screenName": "payment",
        "os": "Android 15",
        "appVer": "5.4.0",
        "err": "PAYMENT_SDK_TIMEOUT",
    }

    records = [
        ("2026-09-16", v5_purchase),
        ("2026-09-16", v5_dup),
        ("2026-09-16", v5_z_mislabeled),
        ("2026-09-16", v5_z_true_utc),
        ("2026-09-16", v4_legacy),
        ("2026-09-21", v4_540_err),
    ]
    df, metrics = normalize_app_event_records(records)

    assert metrics["raw_events"] == 6
    assert metrics["duplicate_events_removed"] == 1
    assert metrics["dedup_events"] == 5
    assert metrics["v5_events_raw"] == 4
    assert metrics["v4_events_raw"] == 2
    assert metrics["tz_corrected_events"] == 1

    by_id = df.set_index("event_id")

    # v5 Android 15 split + items flattened to item count
    r_v5 = by_id.loc["evt-v5-1"]
    assert r_v5["os_family"] == "Android"
    assert r_v5["os_version"] == "15"
    assert r_v5["purchase_item_count"] == 3
    assert r_v5["order_value_jpy"] == 3500

    # v5 mislabeled Z corrected to JST (same day 2026-09-16, NOT 2026-09-17!)
    r_zfix = by_id.loc["evt-v5-zfix"]
    assert bool(r_zfix["tz_corrected"]) is True
    assert r_zfix["event_date"] == "2026-09-16"
    assert r_zfix["event_timestamp_jst"].startswith("2026-09-16T22:30:00")

    # v5 true UTC NOT modified as mislabeled
    r_utc = by_id.loc["evt-v5-utc"]
    assert bool(r_utc["tz_corrected"]) is False
    assert r_utc["event_timestamp_jst"].startswith("2026-09-16T10:00:00")

    # v4 legacy normalized
    r_v4 = by_id.loc["evt-v4-1"]
    assert r_v4["source_schema"] == "v4"
    assert r_v4["event_date"] == "2026-09-16"
    assert r_v4["os_family"] == "iOS"
    assert r_v4["os_version"] == "26.4"
    assert r_v4["order_id"] == "EC260916-00009"
    assert r_v4["purchase_item_count"] == 3
    assert r_v4["coupon_code"] == "CP10"

    # v4 5.4.0 error normalized
    r_err = by_id.loc["evt-v4-err"]
    assert r_err["os_family"] == "Android"
    assert r_err["os_version"] == "15"
    assert r_err["app_version"] == "5.4.0"
    assert r_err["error_code"] == "PAYMENT_SDK_TIMEOUT"

    # Directory loader round-trip & Gold schema check
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    with (ev_dir / "app_events_2026-09-16.jsonl").open("w", encoding="utf-8") as fh:
        for _, obj in records[:5]:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
    with (ev_dir / "app_events_2026-09-21.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(v4_540_err, ensure_ascii=False) + "\n")

    loaded_df, loaded_metrics = load_and_normalize_app_events(ev_dir)
    assert len(loaded_df) == 5
    assert loaded_metrics["duplicate_events_removed"] == 1

    out_events = write_gold_parquet(
        loaded_df,
        tmp_path / "gold_app_events.parquet",
        table_name="gold_app_events",
        primary_key="event_id",
    )
    validate_gold_parquet(out_events, table_name="gold_app_events", primary_key="event_id")


def test_compute_payment_funnel_session_level_dedup_and_window_summary(
    tmp_path: Path,
) -> None:
    # 3 sessions on Android 5.4.0 (2026-09-16):
    # - s1: 2x add_payment_info, 2x error (timeout), 0 purchase -> failed
    # - s2: 1x add_payment_info, 1x error (timeout), 1x purchase -> succeeded after retry
    # - s3: 1x add_payment_info, 0 error, 1x purchase -> succeeded
    def _mk(eid: str, sid: str, name: str, err: str | None = None) -> tuple[str, dict]:
        params = {"error_code": err} if err else {}
        return (
            "2026-09-16",
            {
                "event_id": eid,
                "event_name": name,
                "event_timestamp": "2026-09-16T12:00:00.000+09:00",
                "received_at": "2026-09-16T12:00:01.000+09:00",
                "schema_version": "5",
                "user": {"anonymous_id": "a", "member_id_hash": None, "is_logged_in": True},
                "session": {"session_id": sid, "session_seq": 1, "traffic_source": "organic"},
                "screen": {"name": "payment", "previous": "checkout"},
                "device": {
                    "platform": "Android",
                    "os_version": "15",
                    "model": "Pixel 9",
                    "app_version": "5.4.0",
                    "locale": "ja-JP",
                },
                "geo": {"prefecture": "東京都"},
                "params": params,
            },
        )

    events_df, _ = normalize_app_event_records(
        [
            _mk("e1", "s1", "add_payment_info"),
            _mk("e2", "s1", "error", "PAYMENT_SDK_TIMEOUT"),
            _mk("e3", "s1", "add_payment_info"),
            _mk("e4", "s1", "error", "PAYMENT_SDK_TIMEOUT"),
            _mk("e5", "s2", "add_payment_info"),
            _mk("e6", "s2", "error", "PAYMENT_SDK_TIMEOUT"),
            _mk("e7", "s2", "purchase"),
            _mk("e8", "s3", "add_payment_info"),
            _mk("e9", "s3", "purchase"),
        ]
    )

    funnel = compute_payment_funnel(events_df, date_col="event_date", group_by_date=True)
    assert len(funnel) == 1
    row = funnel.iloc[0]
    assert row["funnel_key"] == "2026-09-16_Android_5.4.0"
    assert row["payment_info_sessions"] == 3
    assert row["error_sessions"] == 2
    assert row["purchase_sessions"] == 2
    assert row["completed_payment_sessions"] == 2
    assert row["payment_completion_rate"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert row["add_payment_events"] == 4
    assert row["error_events"] == 3
    assert row["timeout_error_events"] == 3
    assert row["purchase_events"] == 2

    win = summarize_payment_funnel_window(
        events_df,
        start_date="2026-09-16",
        end_date="2026-09-22",
        os_family="Android",
        app_version="5.4.0",
    )
    assert win["payment_info_sessions"] == 3
    assert win["completed_payment_sessions"] == 2
    assert win["payment_completion_rate"] == pytest.approx(2.0 / 3.0, abs=1e-4)

    out_funnel = write_gold_parquet(
        funnel,
        tmp_path / "gold_app_payment_funnel.parquet",
        table_name="gold_app_payment_funnel",
        primary_key="funnel_key",
    )
    validate_gold_parquet(
        out_funnel, table_name="gold_app_payment_funnel", primary_key="funnel_key"
    )


def test_app_logs_cross_midnight_completion_blank_sid_empty_funnel_and_z_guard() -> None:
    def _mk(
        eid: str,
        sid: str | None,
        name: str,
        ts: str,
        recv: str,
        fdate: str,
    ) -> tuple[str, dict]:
        return (
            fdate,
            {
                "event_id": eid,
                "event_name": name,
                "event_timestamp": ts,
                "received_at": recv,
                "schema_version": "5",
                "user": {"anonymous_id": "a", "member_id_hash": None, "is_logged_in": True},
                "session": {"session_id": sid, "session_seq": 1, "traffic_source": "organic"},
                "screen": {"name": "payment", "previous": "checkout"},
                "device": {
                    "platform": "Android",
                    "os_version": "15",
                    "model": "Pixel 9",
                    "app_version": "5.3.2",
                    "locale": "ja-JP",
                },
                "geo": {"prefecture": "東京都"},
                "params": {},
            },
        )

    events_df, _ = normalize_app_event_records(
        [
            # Cross-midnight session: add_payment_info at 23:58 on 09-16 -> purchase 00:02 on 09-17
            _mk(
                "cm1",
                "s_cross",
                "add_payment_info",
                "2026-09-16T23:58:00.000+09:00",
                "2026-09-16T23:58:01.000+09:00",
                "2026-09-16",
            ),
            _mk(
                "cm2",
                "s_cross",
                "purchase",
                "2026-09-17T00:02:00.000+09:00",
                "2026-09-17T00:02:01.000+09:00",
                "2026-09-17",
            ),
            # Blank session_id must NOT be merged into a bogus "" session, yet event count kept
            _mk(
                "bl1",
                "   ",
                "add_payment_info",
                "2026-09-16T12:00:00.000+09:00",
                "2026-09-16T12:00:01.000+09:00",
                "2026-09-16",
            ),
            # Wildly future Z timestamp (12h ahead of received_at even after UTC->JST): DO NOT fix
            _mk(
                "zbad",
                "s_other",
                "app_open",
                "2026-09-16T22:00:00.000Z",
                "2026-09-16T19:00:00.000+09:00",
                "2026-09-16",
            ),
        ]
    )

    by_id = events_df.set_index("event_id")
    assert bool(by_id.loc["zbad", "tz_corrected"]) is False
    assert pd.isna(by_id.loc["bl1", "session_id"])

    funnel = compute_payment_funnel(events_df, date_col="event_date", group_by_date=True)
    # Only 1 row (2026-09-16): cross-midnight completion preserved under payment-start date!
    assert len(funnel) == 1
    row = funnel.iloc[0]
    assert row["event_date"] == "2026-09-16"
    assert row["payment_info_sessions"] == 1
    assert row["purchase_sessions"] == 1
    assert row["completed_payment_sessions"] == 1
    assert row["payment_completion_rate"] == pytest.approx(1.0)
    assert row["add_payment_events"] == 2  # includes blank-sid event consistently
    assert row["purchase_events"] == 1

    win = summarize_payment_funnel_window(
        events_df,
        start_date="2026-09-16",
        end_date="2026-09-16",
        os_family="Android",
        app_version="5.3.2",
    )
    assert win["completed_payment_sessions"] == 1
    assert win["add_payment_events"] == 2

    # Empty funnel result still carries typed Arrow-compatible columns (no pa.null())
    empty_ev = events_df.iloc[0:0]
    empty_funnel = compute_payment_funnel(empty_ev, date_col="event_date", group_by_date=True)
    from scripts.pipeline.gold_schema import validate_gold_dataframe

    validate_gold_dataframe(
        empty_funnel,
        table_name="gold_app_payment_funnel",
        primary_key="funnel_key",
        allow_empty=True,
    )
