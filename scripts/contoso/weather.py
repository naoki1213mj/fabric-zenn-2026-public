"""Minimal, polite, cached fetcher and parser for JMA daily historical weather (daily_s1.php)."""

from __future__ import annotations

import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

JMA_DAILY_S1_URL = (
    "https://www.data.jma.go.jp/stats/etrn/view/daily_s1.php"
    "?prec_no={prec_no}&block_no={block_no}&year={year}&month={month}&day=&view="
)
DEFAULT_JMA_CACHE_DIR = Path("data/cache/jma")
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class DailyWeather:
    """Single day's observation from JMA daily_s1 table."""

    date: str
    precipitation_mm: float | None
    max_hourly_precip_mm: float | None
    temp_mean_c: float | None
    temp_max_c: float | None
    temp_min_c: float | None
    wind_mean_ms: float | None
    wind_max_ms: float | None
    sunshine_hours: float | None
    weather_day: str | None
    weather_night: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _JmaTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.rows: list[list[str]] = []
        self._cur_row: list[str] = []
        self._cur_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "table" and attr_map.get("id") == "tablefix1":
            self.in_table = True
        elif self.in_table and tag == "tr":
            self.in_row = True
            self._cur_row = []
        elif self.in_row and tag in ("td", "th"):
            self.in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self.in_table:
            self.in_table = False
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if self._cur_row:
                self.rows.append(self._cur_row)
        elif tag in ("td", "th") and self.in_cell:
            self.in_cell = False
            self._cur_row.append("".join(self._cur_cell).strip())

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self._cur_cell.append(data)


def _parse_jma_float(raw: str, *, dash_as_zero: bool = False) -> float | None:
    s = raw.strip()
    if not s or s in {"×", "///", "#"}:
        return None
    if s == "--":
        return 0.0 if dash_as_zero else None
    m = _NUM_RE.search(s)
    return float(m.group(0)) if m else None


def _clean_text(raw: str) -> str | None:
    s = raw.strip()
    if not s or s in {"--", "×", "///"}:
        return None
    return s


def parse_jma_daily_html(html: str, *, year: int, month: int) -> list[DailyWeather]:
    """Parse JMA daily_s1.php HTML table into DailyWeather records."""
    parser = _JmaTableParser()
    parser.feed(html)
    records: list[DailyWeather] = []
    for row in parser.rows:
        if len(row) < 21 or not row[0].isdigit():
            continue
        day_num = int(row[0])
        if not (1 <= day_num <= 31):
            continue
        records.append(
            DailyWeather(
                date=f"{year:04d}-{month:02d}-{day_num:02d}",
                precipitation_mm=_parse_jma_float(row[3], dash_as_zero=True),
                max_hourly_precip_mm=_parse_jma_float(row[4], dash_as_zero=True),
                temp_mean_c=_parse_jma_float(row[6]),
                temp_max_c=_parse_jma_float(row[7]),
                temp_min_c=_parse_jma_float(row[8]),
                wind_mean_ms=_parse_jma_float(row[11]),
                wind_max_ms=_parse_jma_float(row[12]),
                sunshine_hours=_parse_jma_float(row[16], dash_as_zero=True),
                weather_day=_clean_text(row[19]),
                weather_night=_clean_text(row[20]),
            )
        )
    return records


def _default_html_fetcher(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "fabric-zenn-2026-explorer/0.1 (polite academic/blog check)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def fetch_jma_month_cached(
    *,
    prec_no: int,
    block_no: int,
    year: int,
    month: int,
    cache_dir: Path = DEFAULT_JMA_CACHE_DIR,
    fetcher: Callable[[str], str] | None = None,
    sleep_seconds: float = 1.0,
    offline: bool = False,
) -> list[DailyWeather]:
    """Fetch a single month of JMA daily observations, caching validated HTML locally."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"jma_{prec_no}_{block_no}_{year:04d}_{month:02d}.html"

    if cache_file.exists() and cache_file.stat().st_size > 0:
        html = cache_file.read_text(encoding="utf-8")
        records = parse_jma_daily_html(html, year=year, month=month)
        if records or offline:
            return records

    if offline:
        return []

    url = JMA_DAILY_S1_URL.format(
        prec_no=prec_no,
        block_no=block_no,
        year=year,
        month=month,
    )
    fetch = fetcher or _default_html_fetcher
    html = fetch(url)
    records = parse_jma_daily_html(html, year=year, month=month)
    if not records:
        raise ValueError(
            f"No daily observations parsed from JMA response for {year:04d}-{month:02d}"
        )
    cache_file.write_text(html, encoding="utf-8")
    if sleep_seconds > 0 and fetcher is None:
        time.sleep(sleep_seconds)
    return records
