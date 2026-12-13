"""Tests for JMA daily weather HTML parser and cached fetcher."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.contoso.weather import fetch_jma_month_cached, parse_jma_daily_html

SAMPLE_JMA_HTML = """
<html><body>
<table id="tablefix1">
  <tr class="mtx"><th>日</th><th>気圧</th></tr>
  <tr class="mtx">
    <td>8</td><td>1015.0</td><td>1018.0</td><td>--</td><td>--</td><td>--</td>
    <td>5.2</td><td>10.1 )</td><td>0.4</td><td>45</td><td>28</td>
    <td>3.1</td><td>6.2</td><td>北西</td><td>10.5</td><td>北西</td>
    <td>9.8</td><td>--</td><td>--</td><td>快晴</td><td>晴</td>
  </tr>
  <tr class="mtx">
    <td>20</td><td>1009.2</td><td>1012.0</td><td>103.5</td><td>23.0</td><td>7.5</td>
    <td>22.2</td><td>23.6</td><td>21.2</td><td>98</td><td>90</td>
    <td>2.5</td><td>4.9</td><td>東北東</td><td>8.9</td><td>北東</td>
    <td>0.0</td><td>--</td><td>--</td><td>雨後一時曇</td><td>大雨</td>
  </tr>
</table>
</body></html>
"""


def test_parse_jma_daily_html_handles_dashes_quality_flags_and_weather_text() -> None:
    records = parse_jma_daily_html(SAMPLE_JMA_HTML, year=2026, month=9)
    assert len(records) == 2

    d8 = records[0]
    assert d8.date == "2026-09-08"
    assert d8.precipitation_mm == pytest.approx(0.0)
    assert d8.temp_mean_c == pytest.approx(5.2)
    assert d8.temp_max_c == pytest.approx(10.1)
    assert d8.sunshine_hours == pytest.approx(9.8)
    assert d8.weather_day == "快晴"
    assert d8.weather_night == "晴"

    d20 = records[1]
    assert d20.date == "2026-09-20"
    assert d20.precipitation_mm == pytest.approx(103.5)
    assert d20.max_hourly_precip_mm == pytest.approx(23.0)
    assert d20.weather_day == "雨後一時曇"
    assert d20.weather_night == "大雨"


def test_fetch_jma_month_cached_uses_cache_on_second_call(tmp_path: Path) -> None:
    calls = 0

    def fake_fetcher(_url: str) -> str:
        nonlocal calls
        calls += 1
        return SAMPLE_JMA_HTML

    first = fetch_jma_month_cached(
        prec_no=44,
        block_no=47662,
        year=2026,
        month=9,
        cache_dir=tmp_path,
        fetcher=fake_fetcher,
    )
    second = fetch_jma_month_cached(
        prec_no=44,
        block_no=47662,
        year=2026,
        month=9,
        cache_dir=tmp_path,
        fetcher=fake_fetcher,
    )

    assert calls == 1
    assert len(first) == 2
    assert second == first
    assert (tmp_path / "jma_44_47662_2026_09.html").exists()


def test_fetch_jma_month_cached_offline_never_calls_network_even_on_empty_cache(
    tmp_path: Path,
) -> None:
    empty_cache = tmp_path / "jma_44_47662_2026_09.html"
    empty_cache.write_text("", encoding="utf-8")
    called = False

    def fail_fetcher(_url: str) -> str:
        nonlocal called
        called = True
        return SAMPLE_JMA_HTML

    res = fetch_jma_month_cached(
        prec_no=44,
        block_no=47662,
        year=2026,
        month=9,
        cache_dir=tmp_path,
        fetcher=fail_fetcher,
        offline=True,
    )
    assert called is False
    assert res == []


def test_fetch_jma_month_cached_does_not_cache_invalid_html(tmp_path: Path) -> None:
    def bad_html_fetcher(_url: str) -> str:
        return "<html><body>503 Service Temporarily Unavailable</body></html>"

    with pytest.raises(ValueError, match="No daily observations"):
        fetch_jma_month_cached(
            prec_no=44,
            block_no=47662,
            year=2026,
            month=9,
            cache_dir=tmp_path,
            fetcher=bad_html_fetcher,
        )

    assert not (tmp_path / "jma_44_47662_2026_09.html").exists()
