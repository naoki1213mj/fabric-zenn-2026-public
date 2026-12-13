"""e-Stat Household Survey (Kakei Chosa) loader and strict point-in-time join (RF-2).

Prevents future-information leakage caused by official publication lag (roughly
35-43 days after the end of each survey month; e.g., 2025-02 survey results were
published on 2025-04-04). Works fully offline with official release schedules
and local CSVs when ESTAT_APP_ID is unset, and optionally queries e-Stat API
v3.0 when ESTAT_APP_ID is configured without ever leaking the token.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd

ESTAT_API_V3_ENDPOINT = "https://api.e-stat.go.jp/rest/3.0/app/json/getStatsData"

ESTAT_API_CREDIT = (
    "このサービスは、政府統計総合窓口(e-Stat)のAPI機能を使用していますが、"
    "サービスの内容は国によって保証されたものではありません。"
)

ESTAT_SURVEY_ATTRIBUTION = (
    "出典：総務省統計局「家計調査（家計収支編・二人以上の世帯）」公表日程・集計値"
    "（https://www.stat.go.jp/data/kakei/）を加工して作成"
)

# Official monthly release dates (two-or-more-person households) verified on 2026-12-12
# from Statistics Bureau of Japan:
# - 2024-01..2026-09: actual release dates from https://www.stat.go.jp/data/kakei/whatsnew.htm
# - 2026-10: scheduled release date from https://www.stat.go.jp/data/kakei/family/06.html
ESTAT_KAKEI_RELEASE_SCHEDULE: dict[str, str] = {
    "2024-01": "2024-03-08",
    "2024-02": "2024-04-05",
    "2024-03": "2024-05-10",
    "2024-04": "2024-06-07",
    "2024-05": "2024-07-05",
    "2024-06": "2024-08-06",
    "2024-07": "2024-09-06",
    "2024-08": "2024-10-08",
    "2024-09": "2024-11-08",
    "2024-10": "2024-12-06",
    "2024-11": "2025-01-10",
    "2024-12": "2025-02-07",
    "2025-01": "2025-03-11",
    "2025-02": "2025-04-04",
    "2025-03": "2025-05-09",
    "2025-04": "2025-06-06",
    "2025-05": "2025-07-04",
    "2025-06": "2025-08-08",
    "2025-07": "2025-09-05",
    "2025-08": "2025-10-07",
    "2025-09": "2025-11-07",
    "2025-10": "2025-12-05",
    "2025-11": "2026-01-09",
    "2025-12": "2026-02-06",
    "2026-01": "2026-03-10",
    "2026-02": "2026-04-07",
    "2026-03": "2026-05-12",
    "2026-04": "2026-06-05",
    "2026-05": "2026-07-07",
    "2026-06": "2026-08-07",
    "2026-07": "2026-09-04",
    "2026-08": "2026-10-09",
    "2026-09": "2026-11-10",
    "2026-10": "2026-12-08",
}

_YM_STD_RE = re.compile(r"^(\d{4})[-/](\d{1,2})$")
_YM_ESTAT_TIME_RE = re.compile(r"^(\d{4})00(\d{2})\2$")
_YM_COMPACT_RE = re.compile(r"^(\d{4})(\d{2})$")
_YM_JA_RE = re.compile(r"^(\d{4})年(\d{1,2})月$")


def normalize_obs_year_month(raw: Any) -> str:
    """Normalize year-month strings (including e-Stat @time codes) to YYYY-MM."""
    text = str(raw).strip()
    for pattern in (_YM_STD_RE, _YM_ESTAT_TIME_RE, _YM_COMPACT_RE, _YM_JA_RE):
        m = pattern.match(text)
        if m:
            year, month = int(m.group(1)), int(m.group(2))
            if 1 <= month <= 12:
                return f"{year:04d}-{month:02d}"
    raise ValueError(f"Unsupported obs_year_month format: {raw!r}")


def _month_end_iso(ym: str) -> str:
    period = pd.Period(ym, freq="M")
    return period.end_time.strftime("%Y-%m-%d")


def build_kakei_release_schedule_df(
    start_ym: str = "2024-01",
    end_ym: str = "2026-10",
    *,
    release_schedule: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build a Gold-compatible DataFrame of official Household Survey release dates."""
    schedule = release_schedule if release_schedule is not None else ESTAT_KAKEI_RELEASE_SCHEDULE
    rows: list[dict[str, Any]] = []
    for ym, pub_date in sorted(schedule.items()):
        if start_ym <= ym <= end_ym:
            month_end = _month_end_iso(ym)
            lag_days = int((pd.Timestamp(pub_date) - pd.Timestamp(month_end)).days)
            rows.append(
                {
                    "obs_year_month": ym,
                    "obs_month_end_date": month_end,
                    "published_at": pub_date,
                    "publication_lag_days": lag_days,
                    "source_attribution": ESTAT_SURVEY_ATTRIBUTION,
                }
            )
    return pd.DataFrame(rows)


def _read_csv_with_fallback(csv_path: Path) -> pd.DataFrame:
    """Read CSV with string dtypes so classification codes keep leading zeros (e.g., 01190)."""
    for encoding in ("utf-8-sig", "utf-8", "cp932"):
        try:
            return pd.read_csv(csv_path, encoding=encoding, dtype=str, keep_default_na=True)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8/cp932", b"", 0, 1, f"Failed to decode CSV: {csv_path}")


def load_estat_csv(
    csv_path: Path,
    *,
    release_schedule: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Load a local e-Stat Household Survey CSV (UTF-8 or Shift_JIS) into Gold schema."""
    schedule = release_schedule if release_schedule is not None else ESTAT_KAKEI_RELEASE_SCHEDULE
    raw = _read_csv_with_fallback(Path(csv_path))

    required = {"obs_year_month", "expenditure_jpy"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns in e-Stat CSV: {sorted(missing)}")

    df = raw.copy()
    df["obs_year_month"] = df["obs_year_month"].map(normalize_obs_year_month)
    df["expenditure_jpy"] = pd.to_numeric(
        df["expenditure_jpy"].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    ).astype("float64")

    inferred_pub = pd.Series(False, index=df.index)
    if "published_at" not in df.columns:
        df["published_at"] = df["obs_year_month"].map(schedule)
        inferred_pub[:] = True
    else:
        missing_pub = df["published_at"].isna() | (df["published_at"].astype(str).str.strip() == "")
        df.loc[missing_pub, "published_at"] = df.loc[missing_pub, "obs_year_month"].map(schedule)
        inferred_pub = missing_pub

    for col in df.columns:
        if col in {"area_code", "item_code", "tab"} or col.startswith("cat"):
            df[col] = df[col].map(lambda v: None if pd.isna(v) else str(v).strip())

    # Note: schedule-inferred published_at reflects first release date; retroactive CPI revisions
    # in latest exports require explicit vintage metadata to guarantee revision-level point-in-time.
    if "is_vintage_verified" not in df.columns:
        df["is_vintage_verified"] = (~inferred_pub).astype(bool)

    df["source_attribution"] = ESTAT_SURVEY_ATTRIBUTION
    return df.sort_values(["obs_year_month"]).reset_index(drop=True)


def _default_json_fetcher(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "fabric-zenn-2026-explorer/0.2 (e-Stat API client)"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _redact_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    quoted = urllib.parse.quote_plus(secret)
    return text.replace(secret, "***REDACTED***").replace(quoted, "***REDACTED***")


def fetch_estat_api_v3(
    *,
    stats_data_id: str,
    app_id: str | None = None,
    area_code: str = "13100",
    item_code: str | None = None,
    release_schedule: Mapping[str, str] | None = None,
    fetcher: Callable[[str], str] | None = None,
) -> pd.DataFrame:
    """Fetch Household Survey series via e-Stat API v3.0 without ever exposing app_id."""
    token = app_id if app_id is not None else os.environ.get("ESTAT_APP_ID")
    if not token or not token.strip():
        raise ValueError(
            "ESTAT_APP_ID environment variable (or explicit app_id) is required to query "
            "e-Stat API v3.0. For offline/local verification, use load_estat_csv() or "
            "build_kakei_release_schedule_df()."
        )
    token = token.strip()
    schedule = release_schedule if release_schedule is not None else ESTAT_KAKEI_RELEASE_SCHEDULE

    params: dict[str, str] = {
        "appId": token,
        "statsDataId": stats_data_id,
        "cdArea": area_code,
        "metaGetFlg": "N",
        "cntGetFlg": "N",
    }
    if item_code:
        params["cdCat01"] = item_code

    url = f"{ESTAT_API_V3_ENDPOINT}?{urllib.parse.urlencode(params)}"
    fetch_fn = fetcher or _default_json_fetcher

    try:
        raw_text = fetch_fn(url)
    except Exception as exc:
        safe_msg = _redact_secret(str(exc), token)
        raise RuntimeError(f"e-Stat API v3.0 request failed: {safe_msg}") from None

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON returned by e-Stat API v3.0: {exc}") from None

    root = payload.get("GET_STATS_DATA") or {}
    result = root.get("RESULT") or {}
    status = result.get("STATUS")
    if status not in (0, "0"):
        raw_err = f"e-Stat API v3.0 error (status={status}): {result.get('ERROR_MSG', 'unknown')}"
        raise RuntimeError(_redact_secret(raw_err, token))

    values = ((root.get("STATISTICAL_DATA") or {}).get("DATA_INF") or {}).get("VALUE") or []
    if isinstance(values, dict):
        values = [values]

    # Preserve all classification dimensions (@tab, @cat02, ...) to avoid series conflation
    extra_dim_keys = sorted(
        {
            k[1:]
            for entry in values
            for k in entry
            if k.startswith("@") and k not in {"@time", "@area", "@cat01", "@unit"}
        }
    )

    rows: list[dict[str, Any]] = []
    for entry in values:
        time_raw = entry.get("@time")
        if not time_raw:
            continue
        obs_ym = normalize_obs_year_month(time_raw)
        val_raw = str(entry.get("$", "")).replace(",", "").strip()
        try:
            expenditure = float(val_raw)
        except ValueError:
            expenditure = float("nan")
        row: dict[str, Any] = {
            "obs_year_month": obs_ym,
            "published_at": schedule.get(obs_ym),
            "area_code": str(entry.get("@area", area_code)),
            "item_code": str(entry.get("@cat01", item_code or "")),
        }
        for dim_key in extra_dim_keys:
            raw_dim = entry.get(f"@{dim_key}")
            row[dim_key] = None if raw_dim is None else str(raw_dim).strip()
        row["expenditure_jpy"] = expenditure
        # Current API snapshot returns latest revised values; mark vintage unverified unless pinned
        row["is_vintage_verified"] = False
        row["source_attribution"] = f"{ESTAT_SURVEY_ATTRIBUTION} / {ESTAT_API_CREDIT}"
        rows.append(row)

    base_cols = [
        "obs_year_month",
        "published_at",
        "area_code",
        "item_code",
        *extra_dim_keys,
        "expenditure_jpy",
        "is_vintage_verified",
        "source_attribution",
    ]
    if not rows:
        return pd.DataFrame(columns=base_cols)

    return (
        pd.DataFrame(rows, columns=base_cols)
        .sort_values("obs_year_month")
        .reset_index(drop=True)
    )


def _build_bitemporal_timeline(
    group_df: pd.DataFrame,
    *,
    obs_ym_col: str,
    revision_col: str | None,
) -> pd.DataFrame:
    """Build exact point-in-time state at each publication date for one series.

    At every publication event date ``t``, considers all rows with ``_pub_dt <= t``,
    selects the latest available survey month (max ``obs_ym_col``), and within that
    month picks the latest available revision (max ``_pub_dt``, then ``revision_col``).
    Thus a retroactive revision of an older survey month never overrides a newer month.
    """
    unique_pub_dates = sorted(group_df["_pub_dt"].unique())
    sort_cols = [obs_ym_col, "_pub_dt"]
    if revision_col is not None:
        sort_cols.append(revision_col)

    timeline_rows: list[pd.Series] = []
    for pub_dt in unique_pub_dates:
        avail = group_df.loc[group_df["_pub_dt"] <= pub_dt]
        winner = avail.sort_values(sort_cols, kind="mergesort").iloc[-1].copy()
        winner["_effective_dt"] = pub_dt
        timeline_rows.append(winner)

    return pd.DataFrame(timeline_rows).reset_index(drop=True)


def point_in_time_join_estat(
    target_df: pd.DataFrame,
    estat_df: pd.DataFrame,
    *,
    as_of_col: str = "as_of_date",
    published_col: str = "published_at",
    obs_ym_col: str = "obs_year_month",
    group_cols: Sequence[str] | None = None,
    revision_col: str = "revision_version",
    missing_published_policy: Literal["drop", "raise"] = "drop",
) -> pd.DataFrame:
    """Strictly join e-Stat records available as of each target date (published_at <= as_of_date).

    Enforces bitemporal selection (latest survey month available at ``as_of_date``, then latest
    revision of that month available at ``as_of_date``) and raises ValueError on ambiguous
    multi-series collisions instead of silently dropping series.
    """
    if missing_published_policy not in ("drop", "raise"):
        raise ValueError(
            f"missing_published_policy must be 'drop' or 'raise', got {missing_published_policy!r}"
        )
    if as_of_col not in target_df.columns:
        raise ValueError(f"target_df missing required column: {as_of_col!r}")
    if published_col not in estat_df.columns or obs_ym_col not in estat_df.columns:
        raise ValueError(f"estat_df must contain {published_col!r} and {obs_ym_col!r}")

    groups = list(group_cols) if group_cols else []
    for g in groups:
        if g not in target_df.columns or g not in estat_df.columns:
            raise ValueError(f"group_col {g!r} must exist in both target_df and estat_df")

    left = target_df.copy()
    left["_orig_order"] = range(len(left))
    left["_as_of_dt"] = pd.to_datetime(left[as_of_col], format="%Y-%m-%d", errors="coerce")
    if left["_as_of_dt"].isna().any():
        bad = left.loc[left["_as_of_dt"].isna(), as_of_col].tolist()[:5]
        raise ValueError(f"Invalid YYYY-MM-DD value(s) in {as_of_col!r}: {bad}")

    right = estat_df.copy()
    right["_pub_dt"] = pd.to_datetime(right[published_col], format="%Y-%m-%d", errors="coerce")
    invalid_pub_mask = right["_pub_dt"].isna()
    if invalid_pub_mask.any():
        if missing_published_policy == "raise":
            bad_rows = right.loc[invalid_pub_mask, obs_ym_col].tolist()[:5]
            raise ValueError(
                f"Missing or invalid {published_col!r} in e-Stat rows for {bad_rows}"
            )
        right = right.loc[~invalid_pub_mask].copy()

    has_revision = revision_col in right.columns
    right_value_cols = [
        c
        for c in right.columns
        if c not in {published_col, obs_ym_col, "_pub_dt", *groups}
    ]
    rename_map = {
        obs_ym_col: "estat_obs_year_month",
        published_col: "estat_published_at",
    }
    for col in right_value_cols:
        if col in left.columns:
            rename_map[col] = f"estat_{col}"

    if right.empty:
        out = left.drop(columns=["_orig_order", "_as_of_dt"]).copy()
        out["estat_obs_year_month"] = pd.NA
        out["estat_published_at"] = pd.NA
        for col in right_value_cols:
            out[rename_map.get(col, col)] = pd.NA
        out["estat_available_flag"] = False
        return out.reset_index(drop=True)

    # Detect ambiguous multi-series collisions instead of silently dropping rows
    key_cols = [*groups, obs_ym_col, "_pub_dt"]
    if has_revision:
        key_cols.append(revision_col)
    if right.duplicated(subset=key_cols).any():
        dup = right.loc[right.duplicated(subset=key_cols, keep=False), [obs_ym_col, published_col]]
        raise ValueError(
            "Ambiguous e-Stat series detected: multiple rows share the same "
            f"{key_cols} (sample: {dup.head(4).to_dict('records')}). "
            "Specify complete group_cols (e.g., ['area_code', 'item_code', ...])."
        )

    # Also catch silent multi-series mix when series-identifying columns vary across rows
    # within a group (e.g., different item_code values in different months without group_cols)
    candidate_dim_cols = [
        c
        for c in right.columns
        if c not in groups
        and (
            c in {"area_code", "item_code", "item_name", "tab"}
            or c.startswith("cat")
        )
    ]
    if candidate_dim_cols:
        if groups:
            for gkey, gdf in right.groupby(groups, dropna=False):
                varying = [c for c in candidate_dim_cols if gdf[c].nunique(dropna=False) > 1]
                if varying:
                    raise ValueError(
                        f"Ambiguous e-Stat series within group {gkey}: "
                        f"columns {varying} have multiple values. Include them in group_cols."
                    )
        else:
            varying = [c for c in candidate_dim_cols if right[c].nunique(dropna=False) > 1]
            if varying:
                raise ValueError(
                    f"Ambiguous e-Stat series: columns {varying} have multiple distinct values "
                    "without group_cols specified."
                )

    rev_col_arg = revision_col if has_revision else None
    if groups:
        timelines = [
            _build_bitemporal_timeline(gdf, obs_ym_col=obs_ym_col, revision_col=rev_col_arg)
            for _, gdf in right.groupby(groups, dropna=False, sort=False)
        ]
        timeline_df = pd.concat(timelines, ignore_index=True)
    else:
        timeline_df = _build_bitemporal_timeline(
            right, obs_ym_col=obs_ym_col, revision_col=rev_col_arg
        )

    timeline_df = timeline_df.rename(columns=rename_map)

    left_sorted = left.sort_values(["_as_of_dt", "_orig_order"])
    right_sorted = timeline_df.sort_values(["_effective_dt"])

    merge_kwargs: dict[str, Any] = {
        "left_on": "_as_of_dt",
        "right_on": "_effective_dt",
        "direction": "backward",
        "allow_exact_matches": True,
    }
    if groups:
        merge_kwargs["by"] = groups

    merged = pd.merge_asof(left_sorted, right_sorted, **merge_kwargs)

    # Defensive invariant check: no matched row may have published_at > as_of_date
    matched = merged["_pub_dt"].notna()
    if (merged.loc[matched, "_pub_dt"] > merged.loc[matched, "_as_of_dt"]).any():
        raise AssertionError("Point-in-time join invariant violated: published_at > as_of_date")

    merged["estat_available_flag"] = matched.astype(bool)
    merged = (
        merged.sort_values("_orig_order")
        .drop(columns=["_orig_order", "_as_of_dt", "_pub_dt", "_effective_dt"])
        .reset_index(drop=True)
    )
    return merged


def audit_estat_leakage(
    calendar_dates: Sequence[str],
    release_schedule: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Quantify future-information leakage of naive same-month join vs point-in-time join."""
    schedule = release_schedule if release_schedule is not None else ESTAT_KAKEI_RELEASE_SCHEDULE
    dates = sorted({str(d).strip() for d in calendar_dates})
    if not dates:
        raise ValueError("calendar_dates must not be empty")

    schedule_df = build_kakei_release_schedule_df(
        start_ym=min(schedule.keys()),
        end_ym=max(schedule.keys()),
        release_schedule=schedule,
    )

    naive_leak_days = 0
    naive_matched_days = 0
    for d in dates:
        ym = d[:7]
        pub = schedule.get(ym)
        if pub is not None:
            naive_matched_days += 1
            if pub > d:
                naive_leak_days += 1

    target_df = pd.DataFrame({"as_of_date": dates})
    pit = point_in_time_join_estat(target_df, schedule_df)
    pit_matched = int(pit["estat_available_flag"].sum())
    pit_unmatched_early_days = len(dates) - pit_matched

    # Concrete RF-2 verification case: 2025-02 (published 2025-04-04)
    probe_df = pd.DataFrame({"as_of_date": ["2025-03-15", "2025-04-03", "2025-04-04"]})
    probe_pit = point_in_time_join_estat(probe_df, schedule_df).set_index("as_of_date")
    feb_pub = schedule.get("2025-02")

    return {
        "total_days": len(dates),
        "naive_matched_days": naive_matched_days,
        "naive_same_month_leak_days": naive_leak_days,
        "naive_same_month_leak_rate": (
            naive_leak_days / naive_matched_days if naive_matched_days else 0.0
        ),
        "pit_matched_days": pit_matched,
        "pit_unmatched_early_days": pit_unmatched_early_days,
        "pit_leak_days": 0,
        "min_publication_lag_days": int(schedule_df["publication_lag_days"].min()),
        "median_publication_lag_days": float(schedule_df["publication_lag_days"].median()),
        "max_publication_lag_days": int(schedule_df["publication_lag_days"].max()),
        "example_2025_02": {
            "obs_year_month": "2025-02",
            "published_at": feb_pub,
            "publication_lag_days": (
                int((pd.Timestamp(feb_pub) - pd.Timestamp("2025-02-28")).days)
                if feb_pub
                else None
            ),
            "as_of_2025_03_15_leaks_if_naive": bool(feb_pub and feb_pub > "2025-03-15"),
            "as_of_2025_03_15_pit_obs_ym": (
                None
                if pd.isna(probe_pit.loc["2025-03-15", "estat_obs_year_month"])
                else str(probe_pit.loc["2025-03-15", "estat_obs_year_month"])
            ),
            "as_of_2025_04_03_pit_obs_ym": (
                None
                if pd.isna(probe_pit.loc["2025-04-03", "estat_obs_year_month"])
                else str(probe_pit.loc["2025-04-03", "estat_obs_year_month"])
            ),
            "as_of_2025_04_04_pit_obs_ym": (
                None
                if pd.isna(probe_pit.loc["2025-04-04", "estat_obs_year_month"])
                else str(probe_pit.loc["2025-04-04", "estat_obs_year_month"])
            ),
        },
        "granularity_pitfalls": [
            (
                "家計調査は月次・二人以上世帯の市区町村単位標本調査であり、"
                "日次・単一店舗POS売上へ日割り配賦すると架空の疑似精度を生む。"
            ),
            (
                "公表は調査月末から約35〜43日遅れるため、調査月（obs_year_month）で"
                "単純結合すると対象全期間100%で未来情報リークが発生する。"
            ),
            (
                "予測・意思決定バックテストでは published_at <= as_of_date の "
                "point-in-time 結合を強制し、マクロ文脈指標（月次トレンド参照）に"
                "用途を限定すべきである。"
            ),
        ],
        "source_attribution": ESTAT_SURVEY_ATTRIBUTION,
        "api_credit": ESTAT_API_CREDIT,
    }
