"""Polite, cached fetcher for all Contoso Coffee JMA weather stations (daily_s1.php).

Extracts unique (jma_prec_no, jma_block_no) stations from Contoso Coffee's
sites.csv (or stores.csv), fetches/caches 2024-01..2026-10 daily observations
via scripts.contoso.weather.parse_jma_daily_html, and outputs a Gold Delta
compatible DataFrame (English snake_case, primitive types, attribution metadata).
"""

from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.contoso.download import ensure_dataset
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.contoso.weather import (
    DEFAULT_JMA_CACHE_DIR,
    JMA_DAILY_S1_URL,
    DailyWeather,
    parse_jma_daily_html,
)

JMA_SOURCE_ATTRIBUTION = (
    "出典：気象庁ホームページ「過去の気象データ検索」"
    "（https://www.data.jma.go.jp/stats/etrn/index.php）を加工して作成"
    "（公共データ利用規約（第1.0版）準拠）"
)

DEFAULT_JMA_PARQUET = Path("data/processed/jma_daily_observations.parquet")
DEFAULT_JMA_REPORT_JSON = Path("data/processed/jma_fetch_report.json")
DEFAULT_START_YM = "2024-01"
DEFAULT_END_YM = "2026-10"

GOLD_JMA_COLUMNS: tuple[str, ...] = (
    "weather_obs_id",
    "jma_prec_no",
    "jma_block_no",
    "station_name",
    "obs_date",
    "precipitation_mm",
    "max_hourly_precip_mm",
    "temp_mean_c",
    "temp_max_c",
    "temp_min_c",
    "wind_mean_ms",
    "wind_max_ms",
    "sunshine_hours",
    "weather_day",
    "weather_night",
    "source_attribution",
)

_YM_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _validate_month_records(
    records: Sequence[DailyWeather],
    *,
    year: int,
    month: int,
    require_full_month: bool = True,
) -> None:
    """Validate parsed JMA daily rows for date validity, uniqueness, and month completeness."""
    if not records:
        raise ValueError(f"No daily observations parsed from JMA HTML for {year:04d}-{month:02d}")

    expected_days = calendar.monthrange(year, month)[1]
    seen_dates: set[str] = set()
    prefix = f"{year:04d}-{month:02d}-"
    for rec in records:
        if not rec.date.startswith(prefix) or len(rec.date) != 10:
            raise ValueError(
                f"Invalid observation date {rec.date!r} for {year:04d}-{month:02d}"
            )
        day_num = int(rec.date[8:10])
        if not (1 <= day_num <= expected_days):
            raise ValueError(
                f"Out-of-range day {day_num} in {rec.date!r} for {year:04d}-{month:02d}"
            )
        if rec.date in seen_dates:
            raise ValueError(f"Duplicate observation date {rec.date!r} in JMA HTML")
        seen_dates.add(rec.date)

    if require_full_month and len(seen_dates) != expected_days:
        raise ValueError(
            f"Incomplete JMA month {year:04d}-{month:02d}: "
            f"parsed {len(seen_dates)} of {expected_days} expected days"
        )


def _validate_jma_gold_df(df: pd.DataFrame) -> None:
    """Enforce Gold Delta / Fabric IQ Ontology contract on jma_daily_observations."""
    if tuple(df.columns) != GOLD_JMA_COLUMNS:
        raise ValueError(f"Unexpected JMA Gold columns: {tuple(df.columns)}")
    for col in df.columns:
        if not _SNAKE_CASE_RE.match(col):
            raise ValueError(f"Column {col!r} violates snake_case rule")
        dtype = df[col].dtype
        if pd.api.types.is_object_dtype(dtype):
            for val in df[col].dropna():
                if not isinstance(val, (str, int, float, bool)):
                    raise ValueError(
                        f"Column {col!r} contains non-primitive value of type {type(val).__name__}"
                    )
    if df["weather_obs_id"].isna().any() or not df["weather_obs_id"].is_unique:
        raise ValueError("Primary key 'weather_obs_id' must be non-null and unique")
    if not df.empty and not all(isinstance(v, str) for v in df["weather_obs_id"]):
        raise ValueError("Primary key 'weather_obs_id' must contain string values")


@dataclass(frozen=True)
class JmaStation:
    """Unique JMA observation station referenced by one or more Contoso sites."""

    station_name: str
    jma_prec_no: int
    jma_block_no: int
    site_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FetchFailure:
    """Structured record of a JMA station-month fetch or parse failure."""

    jma_prec_no: int
    jma_block_no: int
    station_name: str
    year: int
    month: int
    error_type: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FetchReport:
    """Execution summary for a batch JMA fetch run."""

    stations_count: int
    months_requested: int
    total_station_months: int
    cache_hits: int
    fetched_from_network: int
    missing_offline: int
    failures: tuple[FetchFailure, ...]
    row_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "stations_count": self.stations_count,
            "months_requested": self.months_requested,
            "total_station_months": self.total_station_months,
            "cache_hits": self.cache_hits,
            "fetched_from_network": self.fetched_from_network,
            "missing_offline": self.missing_offline,
            "failure_count": len(self.failures),
            "failures": [f.to_dict() for f in self.failures],
            "row_count": self.row_count,
        }


def extract_jma_stations(sites_df: pd.DataFrame) -> list[JmaStation]:
    """Extract deduplicated, sorted JMA stations from sites.csv or stores.csv."""
    required_cols = {"jma_prec_no", "jma_block_no", "jma_station_name"}
    missing_cols = required_cols - set(sites_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required JMA columns: {sorted(missing_cols)}")

    id_col = "site_id" if "site_id" in sites_df.columns else "store_id"
    type_col = "site_type" if "site_type" in sites_df.columns else "store_type"

    grouped: dict[tuple[int, int], tuple[str, set[str]]] = {}

    for idx, row in sites_df.iterrows():
        site_id = str(row[id_col]).strip() if id_col in sites_df.columns else f"row_{idx}"
        site_type = str(row[type_col]).strip() if type_col in sites_df.columns else ""
        if site_type.upper() == "EC":
            continue

        prec_raw = row["jma_prec_no"]
        block_raw = row["jma_block_no"]
        name_raw = row["jma_station_name"]
        if pd.isna(prec_raw) or pd.isna(block_raw) or str(prec_raw).strip() == "":
            raise ValueError(f"Missing JMA station code for site_id={site_id}")

        prec_no = int(float(prec_raw))
        block_no = int(float(block_raw))
        station_name = "" if pd.isna(name_raw) else str(name_raw).strip()
        if not station_name:
            raise ValueError(f"Missing JMA station name for site_id={site_id}")

        key = (prec_no, block_no)
        if key in grouped:
            existing_name, site_set = grouped[key]
            if existing_name != station_name:
                raise ValueError(
                    f"Conflicting JMA station name for {key}: {existing_name!r} vs {station_name!r}"
                )
            site_set.add(site_id)
        else:
            grouped[key] = (station_name, {site_id})

    return [
        JmaStation(
            station_name=name,
            jma_prec_no=prec_no,
            jma_block_no=block_no,
            site_ids=tuple(sorted(site_set)),
        )
        for (prec_no, block_no), (name, site_set) in sorted(grouped.items())
    ]


def iter_year_months(
    start_ym: str = DEFAULT_START_YM,
    end_ym: str = DEFAULT_END_YM,
) -> list[tuple[int, int]]:
    """Return inclusive list of (year, month) tuples between start_ym and end_ym."""
    m_start = _YM_RE.match(start_ym)
    m_end = _YM_RE.match(end_ym)
    if not m_start or not m_end:
        raise ValueError(f"Invalid YYYY-MM format: start_ym={start_ym!r}, end_ym={end_ym!r}")

    sy, sm = int(m_start.group(1)), int(m_start.group(2))
    ey, em = int(m_end.group(1)), int(m_end.group(2))
    if (sy, sm) > (ey, em):
        raise ValueError(f"start_ym ({start_ym}) must be <= end_ym ({end_ym})")

    months: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append((y, m))
        m += 1
        if m > 12:
            y += 1
            m = 1
    return months


def _default_html_fetcher(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "fabric-zenn-2026-explorer/0.2 (polite academic/blog check)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _records_to_gold_rows(
    station: JmaStation,
    records: Sequence[DailyWeather],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        rows.append(
            {
                "weather_obs_id": f"{station.jma_prec_no}_{station.jma_block_no}_{rec.date}",
                "jma_prec_no": station.jma_prec_no,
                "jma_block_no": station.jma_block_no,
                "station_name": station.station_name,
                "obs_date": rec.date,
                "precipitation_mm": rec.precipitation_mm,
                "max_hourly_precip_mm": rec.max_hourly_precip_mm,
                "temp_mean_c": rec.temp_mean_c,
                "temp_max_c": rec.temp_max_c,
                "temp_min_c": rec.temp_min_c,
                "wind_mean_ms": rec.wind_mean_ms,
                "wind_max_ms": rec.wind_max_ms,
                "sunshine_hours": rec.sunshine_hours,
                "weather_day": rec.weather_day,
                "weather_night": rec.weather_night,
                "source_attribution": JMA_SOURCE_ATTRIBUTION,
            }
        )
    return rows


def _empty_gold_jma_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "weather_obs_id": pd.Series(dtype="object"),
            "jma_prec_no": pd.Series(dtype="int64"),
            "jma_block_no": pd.Series(dtype="int64"),
            "station_name": pd.Series(dtype="object"),
            "obs_date": pd.Series(dtype="object"),
            "precipitation_mm": pd.Series(dtype="float64"),
            "max_hourly_precip_mm": pd.Series(dtype="float64"),
            "temp_mean_c": pd.Series(dtype="float64"),
            "temp_max_c": pd.Series(dtype="float64"),
            "temp_min_c": pd.Series(dtype="float64"),
            "wind_mean_ms": pd.Series(dtype="float64"),
            "wind_max_ms": pd.Series(dtype="float64"),
            "sunshine_hours": pd.Series(dtype="float64"),
            "weather_day": pd.Series(dtype="object"),
            "weather_night": pd.Series(dtype="object"),
            "source_attribution": pd.Series(dtype="object"),
        }
    )


def _fetch_with_retries(
    *,
    url: str,
    year: int,
    month: int,
    fetcher: Callable[[str], str],
    max_retries: int,
    retry_backoff_seconds: float,
    sleep_fn: Callable[[float], None],
    require_full_month: bool = True,
) -> tuple[str, list[DailyWeather]]:
    last_exc: Exception | None = None
    attempts = max(1, max_retries)
    for attempt in range(1, attempts + 1):
        try:
            html = fetcher(url)
            records = parse_jma_daily_html(html, year=year, month=month)
            _validate_month_records(
                records, year=year, month=month, require_full_month=require_full_month
            )
            return html, records
        except Exception as exc:
            last_exc = exc
            if attempt < attempts and retry_backoff_seconds > 0:
                sleep_fn(retry_backoff_seconds * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


def fetch_all_jma_stations(
    stations: Sequence[JmaStation],
    *,
    start_ym: str = DEFAULT_START_YM,
    end_ym: str = DEFAULT_END_YM,
    cache_dir: Path = DEFAULT_JMA_CACHE_DIR,
    fetcher: Callable[[str], str] | None = None,
    sleep_seconds: float = 0.35,
    max_retries: int = 3,
    retry_backoff_seconds: float = 1.0,
    offline: bool = False,
    strict: bool = False,
    require_full_month: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, FetchReport]:
    """Fetch and cache daily weather across all stations and months.

    Reuses cache filename convention from scripts.contoso.weather so existing
    cached HTML files are served with zero HTTP requests.
    """
    months = iter_year_months(start_ym, end_ym)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fetch_fn = fetcher or _default_html_fetcher

    total = len(stations) * len(months)
    cache_hits = 0
    fetched_from_network = 0
    missing_offline = 0
    failures: list[FetchFailure] = []
    all_rows: list[dict[str, Any]] = []

    step = 0
    for station in stations:
        for year, month in months:
            step += 1
            cache_file = (
                cache_dir
                / f"jma_{station.jma_prec_no}_{station.jma_block_no}_{year:04d}_{month:02d}.html"
            )
            label = (
                f"{station.station_name}"
                f"({station.jma_prec_no}/{station.jma_block_no}) {year:04d}-{month:02d}"
            )

            if cache_file.exists():
                html = cache_file.read_text(encoding="utf-8", errors="replace")
                cache_err: str | None = None
                records: list[DailyWeather] = []
                if not html.strip():
                    cache_err = f"Empty cached HTML file: {cache_file.name}"
                else:
                    records = parse_jma_daily_html(html, year=year, month=month)
                    try:
                        _validate_month_records(
                            records,
                            year=year,
                            month=month,
                            require_full_month=require_full_month,
                        )
                    except ValueError as exc:
                        cache_err = f"{exc} ({cache_file.name})"
                if cache_err is None:
                    cache_hits += 1
                    all_rows.extend(_records_to_gold_rows(station, records))
                    if progress_callback:
                        progress_callback(step, total, f"cache: {label}")
                    continue
                if offline:
                    failures.append(
                        FetchFailure(
                            jma_prec_no=station.jma_prec_no,
                            jma_block_no=station.jma_block_no,
                            station_name=station.station_name,
                            year=year,
                            month=month,
                            error_type="CorruptedCache",
                            message=cache_err,
                        )
                    )
                    if progress_callback:
                        progress_callback(step, total, f"corrupted-cache: {label}")
                    continue
            elif offline:
                missing_offline += 1
                if progress_callback:
                    progress_callback(step, total, f"offline-miss: {label}")
                continue

            url = JMA_DAILY_S1_URL.format(
                prec_no=station.jma_prec_no,
                block_no=station.jma_block_no,
                year=year,
                month=month,
            )
            try:
                html, records = _fetch_with_retries(
                    url=url,
                    year=year,
                    month=month,
                    fetcher=fetch_fn,
                    max_retries=max_retries,
                    retry_backoff_seconds=retry_backoff_seconds,
                    sleep_fn=sleep_fn,
                    require_full_month=require_full_month,
                )
            except Exception as exc:
                error_type = "ParseError" if isinstance(exc, ValueError) else type(exc).__name__
                failures.append(
                    FetchFailure(
                        jma_prec_no=station.jma_prec_no,
                        jma_block_no=station.jma_block_no,
                        station_name=station.station_name,
                        year=year,
                        month=month,
                        error_type=error_type,
                        message=str(exc),
                    )
                )
                if progress_callback:
                    progress_callback(step, total, f"error({error_type}): {label}")
                continue

            tmp_file = cache_file.with_suffix(".html.part")
            tmp_file.write_text(html, encoding="utf-8")
            tmp_file.replace(cache_file)

            fetched_from_network += 1
            all_rows.extend(_records_to_gold_rows(station, records))
            if progress_callback:
                progress_callback(step, total, f"fetched: {label}")
            if sleep_seconds > 0:
                sleep_fn(sleep_seconds)

    if all_rows:
        df = pd.DataFrame(all_rows, columns=list(GOLD_JMA_COLUMNS))
        df["jma_prec_no"] = df["jma_prec_no"].astype("int64")
        df["jma_block_no"] = df["jma_block_no"].astype("int64")
        for float_col in (
            "precipitation_mm",
            "max_hourly_precip_mm",
            "temp_mean_c",
            "temp_max_c",
            "temp_min_c",
            "wind_mean_ms",
            "wind_max_ms",
            "sunshine_hours",
        ):
            df[float_col] = pd.to_numeric(df[float_col], errors="coerce").astype("float64")
        df = (
            df.drop_duplicates(subset=["weather_obs_id"], keep="last")
            .sort_values(["jma_prec_no", "jma_block_no", "obs_date"])
            .reset_index(drop=True)
        )
    else:
        df = _empty_gold_jma_df()

    _validate_jma_gold_df(df)

    report = FetchReport(
        stations_count=len(stations),
        months_requested=len(months),
        total_station_months=total,
        cache_hits=cache_hits,
        fetched_from_network=fetched_from_network,
        missing_offline=missing_offline,
        failures=tuple(failures),
        row_count=len(df),
    )

    if strict and (failures or missing_offline > 0):
        parts: list[str] = []
        if failures:
            first = failures[0]
            parts.append(
                f"{len(failures)} failure(s) (first: {first.station_name} "
                f"{first.year:04d}-{first.month:02d} {first.error_type}: {first.message})"
            )
        if missing_offline > 0:
            parts.append(f"{missing_offline} station-month(s) missing from offline cache")
        raise RuntimeError("JMA fetch failed: " + "; ".join(parts))

    return df, report


def load_or_fetch_jma_observations(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    sites_csv: Path | None = None,
    start_ym: str = DEFAULT_START_YM,
    end_ym: str = DEFAULT_END_YM,
    cache_dir: Path = DEFAULT_JMA_CACHE_DIR,
    output_parquet: Path | None = DEFAULT_JMA_PARQUET,
    report_json: Path | None = DEFAULT_JMA_REPORT_JSON,
    sleep_seconds: float = 0.35,
    max_retries: int = 3,
    offline: bool = False,
    strict: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, FetchReport]:
    """Load sites.csv, fetch/cache all unique JMA stations, and optionally persist Parquet/JSON."""
    sites_path = sites_csv or (Path(data_root) / "05_facility_energy/sites.csv")
    if not sites_path.exists():
        ensure_dataset()
    sites_df = pd.read_csv(sites_path)
    stations = extract_jma_stations(sites_df)

    df, report = fetch_all_jma_stations(
        stations,
        start_ym=start_ym,
        end_ym=end_ym,
        cache_dir=cache_dir,
        sleep_seconds=sleep_seconds,
        max_retries=max_retries,
        offline=offline,
        strict=strict,
        progress_callback=progress_callback,
    )

    if output_parquet is not None:
        output_parquet = Path(output_parquet)
        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_parquet, index=False)

    if report_json is not None:
        report_json = Path(report_json)
        report_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "start_ym": start_ym,
            "end_ym": end_ym,
            "offline": offline,
            "source_attribution": JMA_SOURCE_ATTRIBUTION,
            "stations": [s.to_dict() for s in stations],
            "report": report.to_dict(),
        }
        report_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return df, report


def _cli_progress(step: int, total: int, msg: str) -> None:
    if step == 1 or step == total or step % 25 == 0 or msg.startswith("error"):
        print(f"[{step:3d}/{total:3d}] {msg}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and cache JMA daily weather for all Contoso Coffee stations."
    )
    parser.add_argument("--start-ym", default=DEFAULT_START_YM, help="Start month (YYYY-MM)")
    parser.add_argument("--end-ym", default=DEFAULT_END_YM, help="End month (YYYY-MM)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_JMA_CACHE_DIR)
    parser.add_argument("--output-parquet", type=Path, default=DEFAULT_JMA_PARQUET)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_JMA_REPORT_JSON)
    parser.add_argument("--sleep", type=float, default=0.35, help="Polite delay between requests")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--offline", action="store_true", help="Use cached HTML only (no HTTP)")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on any fetch failure")
    args = parser.parse_args()

    df, report = load_or_fetch_jma_observations(
        start_ym=args.start_ym,
        end_ym=args.end_ym,
        cache_dir=args.cache_dir,
        output_parquet=args.output_parquet,
        report_json=args.report_json,
        sleep_seconds=args.sleep,
        max_retries=args.max_retries,
        offline=args.offline,
        strict=args.strict,
        progress_callback=_cli_progress,
    )
    print(
        f"Stations={report.stations_count} Months={report.months_requested} "
        f"Total={report.total_station_months} CacheHits={report.cache_hits} "
        f"Fetched={report.fetched_from_network} OfflineMiss={report.missing_offline} "
        f"Failures={len(report.failures)} Rows={len(df)}"
    )
    print(f"Parquet: {args.output_parquet}")
    print(f"Report:  {args.report_json}")


if __name__ == "__main__":
    main()
