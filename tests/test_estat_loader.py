"""Tests for e-Stat Household Survey loader and RF-2 point-in-time join."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.external.estat_loader import (
    ESTAT_API_CREDIT,
    ESTAT_KAKEI_RELEASE_SCHEDULE,
    ESTAT_SURVEY_ATTRIBUTION,
    audit_estat_leakage,
    build_kakei_release_schedule_df,
    fetch_estat_api_v3,
    load_estat_csv,
    point_in_time_join_estat,
)


def test_point_in_time_join_blocks_2025_02_on_2025_03_15_and_allows_on_2025_04_04() -> None:
    """RF-2 pin: 2025-02 survey (published 2025-04-04) must never leak before release."""
    estat_df = pd.DataFrame(
        [
            {
                "obs_year_month": "2025-01",
                "published_at": "2025-03-11",
                "area_code": "13100",
                "item_name": "喫茶代",
                "expenditure_jpy": 1120.0,
            },
            {
                "obs_year_month": "2025-02",
                "published_at": "2025-04-04",
                "area_code": "13100",
                "item_name": "喫茶代",
                "expenditure_jpy": 1050.0,
            },
        ]
    )
    target_df = pd.DataFrame(
        [
            {"row_id": "before_jan_pub", "as_of_date": "2025-03-10"},
            {"row_id": "mid_march", "as_of_date": "2025-03-15"},
            {"row_id": "day_before_feb_pub", "as_of_date": "2025-04-03"},
            {"row_id": "exact_feb_pub", "as_of_date": "2025-04-04"},
            {"row_id": "after_feb_pub", "as_of_date": "2025-04-20"},
        ]
    )

    joined = point_in_time_join_estat(target_df, estat_df)
    by_id = joined.set_index("row_id")

    assert pd.isna(by_id.loc["before_jan_pub", "estat_obs_year_month"])
    assert by_id.loc["mid_march", "estat_obs_year_month"] == "2025-01"
    assert by_id.loc["mid_march", "expenditure_jpy"] == pytest.approx(1120.0)
    assert by_id.loc["day_before_feb_pub", "estat_obs_year_month"] == "2025-01"
    assert by_id.loc["exact_feb_pub", "estat_obs_year_month"] == "2025-02"
    assert by_id.loc["exact_feb_pub", "expenditure_jpy"] == pytest.approx(1050.0)
    assert by_id.loc["after_feb_pub", "estat_obs_year_month"] == "2025-02"


def test_point_in_time_join_excludes_2025_02_completely_when_only_unreleased_row_exists() -> None:
    estat_df = pd.DataFrame(
        [
            {
                "obs_year_month": "2025-02",
                "published_at": "2025-04-04",
                "expenditure_jpy": 1050.0,
            }
        ]
    )
    target_df = pd.DataFrame([{"as_of_date": "2025-03-15"}])

    joined = point_in_time_join_estat(target_df, estat_df)
    assert len(joined) == 1
    assert pd.isna(joined.loc[0, "estat_obs_year_month"])
    assert pd.isna(joined.loc[0, "expenditure_jpy"])


def test_point_in_time_join_handles_missing_or_invalid_published_at_safely() -> None:
    estat_df = pd.DataFrame(
        [
            {"obs_year_month": "2025-01", "published_at": "2025-03-11", "expenditure_jpy": 1120.0},
            {"obs_year_month": "2025-02", "published_at": None, "expenditure_jpy": 9999.0},
            {
                "obs_year_month": "2025-03",
                "published_at": "invalid-date",
                "expenditure_jpy": 8888.0,
            },
        ]
    )
    target_df = pd.DataFrame([{"as_of_date": "2025-06-01"}])

    dropped = point_in_time_join_estat(target_df, estat_df, missing_published_policy="drop")
    assert dropped.loc[0, "estat_obs_year_month"] == "2025-01"
    assert dropped.loc[0, "expenditure_jpy"] == pytest.approx(1120.0)

    with pytest.raises(ValueError, match="published_at"):
        point_in_time_join_estat(target_df, estat_df, missing_published_policy="raise")


def test_load_estat_csv_reads_utf8_and_cp932_and_attaches_official_release_dates(
    tmp_path: Path,
) -> None:
    csv_text = (
        "obs_year_month,area_code,area_name,item_code,item_name,expenditure_jpy\n"
        "2025-01,13100,東京都区部,01190,喫茶代,1120\n"
        "2025-02,13100,東京都区部,01190,喫茶代,1050\n"
    )
    utf8_path = tmp_path / "kakei_utf8.csv"
    cp932_path = tmp_path / "kakei_cp932.csv"
    utf8_path.write_text(csv_text, encoding="utf-8")
    cp932_path.write_bytes(csv_text.encode("cp932"))

    df_utf8 = load_estat_csv(utf8_path)
    df_cp932 = load_estat_csv(cp932_path)

    pd.testing.assert_frame_equal(df_utf8, df_cp932)
    assert list(df_utf8["published_at"]) == ["2025-03-11", "2025-04-04"]
    # Leading zeros on classification codes must be preserved (e.g. "01190", not "1190")
    assert list(df_utf8["item_code"]) == ["01190", "01190"]
    assert list(df_utf8["area_code"]) == ["13100", "13100"]
    assert (df_utf8["source_attribution"] == ESTAT_SURVEY_ATTRIBUTION).all()
    # CSV-loaded keys must match API-loaded keys identically (leading zeros preserved)
    api_target = pd.DataFrame(
        [{"as_of_date": "2025-04-10", "area_code": "13100", "item_code": "01190"}]
    )
    joined_csv = point_in_time_join_estat(
        api_target, df_utf8, group_cols=["area_code", "item_code"]
    )
    assert joined_csv.loc[0, "estat_obs_year_month"] == "2025-02"
    assert joined_csv.loc[0, "expenditure_jpy"] == pytest.approx(1050.0)


def test_point_in_time_join_handles_retroactive_revisions_and_selects_latest_obs_month() -> None:
    """Revision of an older month released later must never supersede a newer survey month."""
    estat_df = pd.DataFrame(
        [
            {
                "obs_year_month": "2025-01",
                "published_at": "2025-03-11",
                "area_code": "13100",
                "item_code": "01190",
                "revision_version": 1,
                "expenditure_jpy": 1120.0,
            },
            {
                "obs_year_month": "2025-02",
                "published_at": "2025-04-04",
                "area_code": "13100",
                "item_code": "01190",
                "revision_version": 1,
                "expenditure_jpy": 1050.0,
            },
            # Retroactive revision of 2025-01 released AFTER 2025-02
            {
                "obs_year_month": "2025-01",
                "published_at": "2025-04-15",
                "area_code": "13100",
                "item_code": "01190",
                "revision_version": 2,
                "expenditure_jpy": 1135.0,
            },
            # Revision of 2025-02 released later in September
            {
                "obs_year_month": "2025-02",
                "published_at": "2025-09-04",
                "area_code": "13100",
                "item_code": "01190",
                "revision_version": 2,
                "expenditure_jpy": 1080.0,
            },
        ]
    )
    target_df = pd.DataFrame(
        [
            {
                "row_id": "pre_rev_apr",
                "as_of_date": "2025-04-20",
                "area_code": "13100",
                "item_code": "01190",
            },
            {
                "row_id": "post_rev_sep",
                "as_of_date": "2025-09-10",
                "area_code": "13100",
                "item_code": "01190",
            },
        ]
    )

    joined = point_in_time_join_estat(
        target_df, estat_df, group_cols=["area_code", "item_code"]
    ).set_index("row_id")

    # On 2025-04-20, 2025-02 v1 (1050) must win over retroactively revised 2025-01 v2 (1135)
    assert joined.loc["pre_rev_apr", "estat_obs_year_month"] == "2025-02"
    assert joined.loc["pre_rev_apr", "expenditure_jpy"] == pytest.approx(1050.0)
    # On 2025-09-10, 2025-02 v2 (1080) is now published and selected
    assert joined.loc["post_rev_sep", "estat_obs_year_month"] == "2025-02"
    assert joined.loc["post_rev_sep", "expenditure_jpy"] == pytest.approx(1080.0)


def test_point_in_time_join_raises_on_ambiguous_multi_series_and_isolates_with_group_cols() -> None:
    estat_df = pd.DataFrame(
        [
            {
                "obs_year_month": "2025-02",
                "published_at": "2025-04-04",
                "area_code": "13100",
                "item_code": "01190",
                "expenditure_jpy": 1050.0,
            },
            {
                "obs_year_month": "2025-02",
                "published_at": "2025-04-04",
                "area_code": "13100",
                "item_code": "01191",
                "expenditure_jpy": 320.0,
            },
        ]
    )
    target_coffee = pd.DataFrame(
        [{"as_of_date": "2025-04-10", "area_code": "13100", "item_code": "01190"}]
    )

    with pytest.raises(ValueError, match="Ambiguous e-Stat series"):
        point_in_time_join_estat(target_coffee, estat_df)

    joined = point_in_time_join_estat(
        target_coffee, estat_df, group_cols=["area_code", "item_code"]
    )
    assert joined.loc[0, "expenditure_jpy"] == pytest.approx(1050.0)


def test_fetch_estat_api_v3_parses_json_and_never_exposes_app_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_response = {
        "GET_STATS_DATA": {
            "RESULT": {"STATUS": 0, "ERROR_MSG": "正常に終了しました。"},
            "STATISTICAL_DATA": {
                "DATA_INF": {
                    "VALUE": [
                        {
                            "@time": "2025000101",
                            "@area": "13100",
                            "@cat01": "01190",
                            "@cat02": "03",
                            "@tab": "01",
                            "$": "1120",
                        },
                        {
                            "@time": "2025000202",
                            "@area": "13100",
                            "@cat01": "01190",
                            "@cat02": "03",
                            "@tab": "01",
                            "$": "1050",
                        },
                    ]
                }
            },
        }
    }
    captured_urls: list[str] = []

    def fake_fetcher(url: str) -> str:
        captured_urls.append(url)
        return json.dumps(sample_response)

    secret_token = "SUPER_SECRET_ESTAT_APP_ID_12345"
    df = fetch_estat_api_v3(
        stats_data_id="0003343671",
        app_id=secret_token,
        area_code="13100",
        item_code="01190",
        fetcher=fake_fetcher,
    )
    assert len(df) == 2
    assert list(df["obs_year_month"]) == ["2025-01", "2025-02"]
    assert list(df["published_at"]) == ["2025-03-11", "2025-04-04"]
    assert list(df["expenditure_jpy"]) == [1120.0, 1050.0]
    assert list(df["cat02"]) == ["03", "03"]
    assert list(df["tab"]) == ["01", "01"]
    assert ESTAT_API_CREDIT in df.loc[0, "source_attribution"]

    # Secret must never appear in transport or API status error messages
    def failing_fetcher(url: str) -> str:
        raise RuntimeError(f"Connection failed for {url}")

    with pytest.raises(RuntimeError) as exc_info:
        fetch_estat_api_v3(
            stats_data_id="0003343671",
            app_id=secret_token,
            fetcher=failing_fetcher,
        )
    assert secret_token not in str(exc_info.value)

    def echoing_status_fetcher(_url: str) -> str:
        return json.dumps(
            {
                "GET_STATS_DATA": {
                    "RESULT": {
                        "STATUS": f"ERR_{secret_token}",
                        "ERROR_MSG": f"Invalid appId={secret_token}",
                    }
                }
            }
        )

    with pytest.raises(RuntimeError) as status_exc:
        fetch_estat_api_v3(
            stats_data_id="0003343671",
            app_id=secret_token,
            fetcher=echoing_status_fetcher,
        )
    assert secret_token not in str(status_exc.value)

    # Missing ESTAT_APP_ID raises clear ValueError without network call
    monkeypatch.delenv("ESTAT_APP_ID", raising=False)
    with pytest.raises(ValueError, match="ESTAT_APP_ID"):
        fetch_estat_api_v3(stats_data_id="0003343671")


def test_audit_estat_leakage_quantifies_naive_join_leak_and_2025_02_example() -> None:
    schedule_df = build_kakei_release_schedule_df("2024-01", "2026-10")
    assert len(schedule_df) == 34
    assert ESTAT_KAKEI_RELEASE_SCHEDULE["2025-02"] == "2025-04-04"

    dates = pd.date_range("2024-01-01", "2026-10-31", freq="D").strftime("%Y-%m-%d").tolist()
    audit = audit_estat_leakage(dates)

    assert audit["total_days"] == 1035
    assert audit["naive_same_month_leak_days"] == 1035
    assert audit["naive_same_month_leak_rate"] == pytest.approx(1.0)
    assert audit["min_publication_lag_days"] >= 30
    assert audit["max_publication_lag_days"] <= 50
    assert audit["example_2025_02"]["obs_year_month"] == "2025-02"
    assert audit["example_2025_02"]["published_at"] == "2025-04-04"
    assert audit["example_2025_02"]["as_of_2025_03_15_leaks_if_naive"] is True
    assert audit["example_2025_02"]["as_of_2025_03_15_pit_obs_ym"] == "2025-01"
    assert audit["example_2025_02"]["as_of_2025_04_04_pit_obs_ym"] == "2025-02"
