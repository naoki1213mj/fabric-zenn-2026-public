"""Tests for all-station JMA daily weather fetcher and Gold-compatible table builder."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.external.jma_fetcher import (
    GOLD_JMA_COLUMNS,
    JMA_SOURCE_ATTRIBUTION,
    JmaStation,
    extract_jma_stations,
    fetch_all_jma_stations,
    iter_year_months,
)


def _make_month_jma_html(year: int, month: int, *, days: int | None = None) -> str:
    import calendar

    total_days = days if days is not None else calendar.monthrange(year, month)[1]
    rows = ['  <tr class="mtx"><th>日</th><th>気圧</th></tr>']
    for day in range(1, total_days + 1):
        if day == 2:
            rows.append(
                '  <tr class="mtx">'
                f"<td>{day}</td><td>1009.2</td><td>1012.0</td>"
                "<td>71.5</td><td>35.5</td><td>12.0</td>"
                "<td>17.2</td><td>20.6</td><td>14.2</td><td>98</td><td>90</td>"
                "<td>2.5</td><td>4.9</td><td>東北東</td><td>8.9</td><td>北東</td>"
                "<td>0.0</td><td>--</td><td>--</td><td>大雨後一時曇</td><td>雨</td>"
                "</tr>"
            )
        else:
            rows.append(
                '  <tr class="mtx">'
                f"<td>{day}</td><td>1015.0</td><td>1018.0</td>"
                "<td>--</td><td>--</td><td>--</td>"
                "<td>5.2</td><td>10.1 )</td><td>0.4</td><td>45</td><td>28</td>"
                "<td>3.1</td><td>6.2</td><td>北西</td><td>10.5</td><td>北西</td>"
                "<td>9.8</td><td>--</td><td>--</td><td>快晴</td><td>晴</td>"
                "</tr>"
            )
    return '<html><body><table id="tablefix1">\n' + "\n".join(rows) + "\n</table></body></html>"


SAMPLE_JMA_HTML = _make_month_jma_html(2024, 11)
PARTIAL_CORRUPTED_HTML = _make_month_jma_html(2024, 11, days=2)


def test_extract_jma_stations_deduplicates_sorts_and_excludes_ec_only() -> None:
    sites = pd.DataFrame(
        [
            {
                "site_id": "S03",
                "site_type": "店舗",
                "jma_station_name": "東京",
                "jma_prec_no": 44,
                "jma_block_no": 47662,
            },
            {
                "site_id": "H01",
                "site_type": "本社",
                "jma_station_name": "東京",
                "jma_prec_no": 44,
                "jma_block_no": 47662,
            },
            {
                "site_id": "F01",
                "site_type": "工場",
                "jma_station_name": "熊谷",
                "jma_prec_no": 43,
                "jma_block_no": 47626,
            },
            {
                "site_id": "D01",
                "site_type": "物流センター",
                "jma_station_name": "千葉",
                "jma_prec_no": 45,
                "jma_block_no": 47682,
            },
            {
                "site_id": "W01",
                "site_type": "EC",
                "jma_station_name": None,
                "jma_prec_no": None,
                "jma_block_no": None,
            },
        ]
    )

    stations = extract_jma_stations(sites)
    assert [(s.jma_prec_no, s.jma_block_no, s.station_name) for s in stations] == [
        (43, 47626, "熊谷"),
        (44, 47662, "東京"),
        (45, 47682, "千葉"),
    ]
    assert stations[1].site_ids == ("H01", "S03")


def test_extract_jma_stations_raises_on_missing_code_for_physical_site() -> None:
    bad_sites = pd.DataFrame(
        [
            {
                "site_id": "S99",
                "site_type": "店舗",
                "jma_station_name": "架空",
                "jma_prec_no": None,
                "jma_block_no": 47999,
            }
        ]
    )
    with pytest.raises(ValueError, match="Missing JMA station code"):
        extract_jma_stations(bad_sites)


def test_iter_year_months_inclusive_range_and_validation() -> None:
    months = iter_year_months("2024-01", "2026-10")
    assert len(months) == 34
    assert months[0] == (2024, 1)
    assert months[-1] == (2026, 10)

    with pytest.raises(ValueError, match="start_ym"):
        iter_year_months("2026-10", "2024-01")


def test_fetch_all_jma_stations_caches_and_hits_zero_http_on_second_run(
    tmp_path: Path,
) -> None:
    stations = [
        JmaStation("東京", 44, 47662, ("S03",)),
        JmaStation("京都", 61, 47759, ("S10",)),
    ]
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_fetcher(url: str) -> str:
        calls.append(url)
        if "month=12" in url:
            return _make_month_jma_html(2024, 12)
        return _make_month_jma_html(2024, 11)

    df1, rep1 = fetch_all_jma_stations(
        stations,
        start_ym="2024-11",
        end_ym="2024-12",
        cache_dir=tmp_path,
        fetcher=fake_fetcher,
        sleep_seconds=0.35,
        sleep_fn=sleeps.append,
    )

    assert len(calls) == 4
    assert len(sleeps) == 4
    assert rep1.total_station_months == 4
    assert rep1.fetched_from_network == 4
    assert rep1.cache_hits == 0
    assert rep1.failures == ()
    assert tuple(df1.columns) == GOLD_JMA_COLUMNS
    assert df1["weather_obs_id"].is_unique
    assert len(df1) == 2 * (30 + 31)
    assert (df1["source_attribution"] == JMA_SOURCE_ATTRIBUTION).all()
    assert "公共データ利用規約" in JMA_SOURCE_ATTRIBUTION

    # Second run must use cache with zero HTTP calls and zero sleeps
    calls.clear()
    sleeps.clear()
    df2, rep2 = fetch_all_jma_stations(
        stations,
        start_ym="2024-11",
        end_ym="2024-12",
        cache_dir=tmp_path,
        fetcher=fake_fetcher,
        sleep_seconds=0.35,
        sleep_fn=sleeps.append,
    )

    assert calls == []
    assert sleeps == []
    assert rep2.cache_hits == 4
    assert rep2.fetched_from_network == 0
    assert rep2.failures == ()
    pd.testing.assert_frame_equal(df1, df2)


def test_fetch_all_jma_stations_retries_transient_error_and_records_parse_failure(
    tmp_path: Path,
) -> None:
    stations = [
        JmaStation("東京", 44, 47662, ("S03",)),
        JmaStation("京都", 61, 47759, ("S10",)),
    ]
    attempts: dict[str, int] = {}

    def flaky_fetcher(url: str) -> str:
        attempts[url] = attempts.get(url, 0) + 1
        if "block_no=47662" in url and attempts[url] == 1:
            raise TimeoutError("transient timeout")
        if "block_no=47759" in url:
            return "<html><body>503 Service Unavailable</body></html>"
        return SAMPLE_JMA_HTML

    df, rep = fetch_all_jma_stations(
        stations,
        start_ym="2024-11",
        end_ym="2024-11",
        cache_dir=tmp_path,
        fetcher=flaky_fetcher,
        max_retries=2,
        sleep_seconds=0.0,
        retry_backoff_seconds=0.0,
        strict=False,
    )

    assert rep.fetched_from_network == 1
    assert len(rep.failures) == 1
    assert rep.failures[0].jma_block_no == 47759
    assert rep.failures[0].error_type == "ParseError"
    assert len(df) == 30
    assert (df["jma_block_no"] == 47662).all()
    assert not (tmp_path / "jma_61_47759_2024_11.html").exists()

    with pytest.raises(RuntimeError, match="JMA fetch failed"):
        fetch_all_jma_stations(
            stations,
            start_ym="2024-11",
            end_ym="2024-11",
            cache_dir=tmp_path,
            fetcher=flaky_fetcher,
            max_retries=1,
            sleep_seconds=0.0,
            retry_backoff_seconds=0.0,
            strict=True,
        )


def test_fetch_all_jma_stations_offline_reports_missing_and_corrupted_cache(
    tmp_path: Path,
) -> None:
    stations = [
        JmaStation("東京", 44, 47662, ("S03",)),
        JmaStation("京都", 61, 47759, ("S10",)),
    ]
    # Corrupted HTML cached for Tokyo; Kyoto not cached at all
    (tmp_path / "jma_44_47662_2024_11.html").write_text(
        "<html><body>broken</body></html>", encoding="utf-8"
    )
    called = False

    def fail_if_called(_url: str) -> str:
        nonlocal called
        called = True
        return SAMPLE_JMA_HTML

    df, rep = fetch_all_jma_stations(
        stations,
        start_ym="2024-11",
        end_ym="2024-11",
        cache_dir=tmp_path,
        fetcher=fail_if_called,
        offline=True,
        strict=False,
    )

    assert called is False
    assert df.empty
    assert tuple(df.columns) == GOLD_JMA_COLUMNS
    assert rep.missing_offline == 1
    assert len(rep.failures) == 1
    assert rep.failures[0].jma_block_no == 47662
    assert rep.failures[0].error_type == "CorruptedCache"

    # strict=True + offline=True must fail when cached months are missing
    with pytest.raises(RuntimeError, match="missing"):
        fetch_all_jma_stations(
            [JmaStation("京都", 61, 47759, ("S10",))],
            start_ym="2024-11",
            end_ym="2024-11",
            cache_dir=tmp_path,
            fetcher=fail_if_called,
            offline=True,
            strict=True,
        )


def test_fetch_all_jma_stations_rejects_truncated_partial_month_cache_and_response(
    tmp_path: Path,
) -> None:
    station = [JmaStation("東京", 44, 47662, ("S03",))]
    # Only 2 rows in a 30-day month (2024-11) must be treated as corrupted cache
    (tmp_path / "jma_44_47662_2024_11.html").write_text(
        PARTIAL_CORRUPTED_HTML, encoding="utf-8"
    )

    df_off, rep_off = fetch_all_jma_stations(
        station,
        start_ym="2024-11",
        end_ym="2024-11",
        cache_dir=tmp_path,
        offline=True,
        strict=False,
    )
    assert df_off.empty
    assert len(rep_off.failures) == 1
    assert rep_off.failures[0].error_type == "CorruptedCache"

    # Truncated network response must also be rejected and never cached
    cache2 = tmp_path / "net"
    df_net, rep_net = fetch_all_jma_stations(
        station,
        start_ym="2024-11",
        end_ym="2024-11",
        cache_dir=cache2,
        fetcher=lambda _url: PARTIAL_CORRUPTED_HTML,
        max_retries=1,
        sleep_seconds=0.0,
        retry_backoff_seconds=0.0,
        strict=False,
    )
    assert df_net.empty
    assert len(rep_net.failures) == 1
    assert rep_net.failures[0].error_type == "ParseError"
    assert not (cache2 / "jma_44_47662_2024_11.html").exists()
