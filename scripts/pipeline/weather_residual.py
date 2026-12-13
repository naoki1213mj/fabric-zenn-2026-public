"""Deterministic pure-NumPy weather- and holiday-adjusted sales residual pipeline.

Builds the Gold-compatible ``fact_weather_sales_residual`` table by combining:
  - Contoso Coffee daily store POS sales (respecting open_date..close_date lifecycle)
  - Store closure records (separating full-day closures & shortened hours from normal open days)
  - All 14 JMA weather stations' daily observations (2024-01..2026-10)
  - Japanese national holiday x store area_type interactions

Models are estimated strictly with pure NumPy + pandas (no extra dependencies),
ensuring zero dependency conflict and direct portability to Microsoft Fabric Notebooks.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.contoso.download import ensure_dataset
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.contoso.weather import DEFAULT_JMA_CACHE_DIR
from scripts.external.estat_loader import audit_estat_leakage
from scripts.external.jma_fetcher import (
    DEFAULT_END_YM,
    DEFAULT_JMA_PARQUET,
    DEFAULT_START_YM,
    JMA_SOURCE_ATTRIBUTION,
    load_or_fetch_jma_observations,
)

DEFAULT_RESIDUAL_PARQUET = Path("data/processed/fact_weather_sales_residual.parquet")
DEFAULT_SUMMARY_JSON = Path("data/processed/g1_weather_residual_summary.json")

FULL_DAY_CLOSURE_TYPES: frozenset[str] = frozenset({"年始休業", "改装休業", "臨時休業"})
SHORTENED_CLOSURE_TYPES: frozenset[str] = frozenset({"短縮営業"})

RAIN_LIGHT_THRESHOLD_MM = 5.0
HEAVY_RAIN_THRESHOLD_MM = 20.0
EXTREME_RAIN_THRESHOLD_MM = 50.0
HOT_TEMP_THRESHOLD_C = 30.0
EXTREME_HEAT_THRESHOLD_C = 35.0
COLD_TEMP_THRESHOLD_C = 10.0

GOLD_RESIDUAL_COLUMNS: tuple[str, ...] = (
    "store_sales_date_id",
    "store_id",
    "store_name",
    "sales_date",
    "area_type",
    "jma_prec_no",
    "jma_block_no",
    "station_name",
    "operating_status",
    "closure_type",
    "closure_id",
    "is_full_day_closure",
    "is_holiday",
    "is_weekend",
    "weekday_num",
    "month",
    "order_count",
    "actual_sales_jpy",
    "baseline_no_weather_jpy",
    "baseline_residual_jpy",
    "baseline_residual_z",
    "predicted_sales_jpy",
    "residual_jpy",
    "residual_z",
    "weather_effect_jpy",
    "holiday_location_effect_jpy",
    "precipitation_mm",
    "temp_max_c",
    "temp_mean_c",
    "temp_min_c",
    "sunshine_hours",
    "weather_day",
    "weather_night",
    "is_heavy_rain",
    "weather_missing_flag",
)

CONTRAST_CASES: tuple[dict[str, str], ...] = (
    {
        "case_id": "rain_kyoto_2024_11_02",
        "label": "大雨・非休業（京都四条店 71.5mm）",
        "category": "weather_false_positive",
        "store_id": "S10",
        "sales_date": "2024-11-02",
    },
    {
        "case_id": "rain_shibuya_2024_11_02",
        "label": "大雨・非休業（渋谷店 33.5mm）",
        "category": "weather_false_positive",
        "store_id": "S03",
        "sales_date": "2024-11-02",
    },
    {
        "case_id": "rain_naha_2026_09_05",
        "label": "雨天・非休業（那覇国際通り店 15.5mm）",
        "category": "weather_false_positive",
        "store_id": "S16",
        "sales_date": "2026-09-05",
    },
    {
        "case_id": "holiday_marunouchi_2025_05_06",
        "label": "GW振替休日・オフィス街減（丸の内店）",
        "category": "holiday_location_false_positive",
        "store_id": "S05",
        "sales_date": "2025-05-06",
    },
    {
        "case_id": "holiday_sapporo_2026_05_03",
        "label": "憲法記念日GW・商業地増（札幌大通店）",
        "category": "holiday_location_false_positive",
        "store_id": "S01",
        "sales_date": "2026-05-03",
    },
    {
        "case_id": "renovation_shibuya_2025_02_08",
        "label": "快晴改装休業・完全整合（渋谷店 CL0027）",
        "category": "planned_full_closure",
        "store_id": "S03",
        "sales_date": "2025-02-08",
    },
    {
        "case_id": "contradiction_shibuya_2026_09_20",
        "label": "大雨16時閉店4系統矛盾（渋谷店 CL0040）",
        "category": "shortened_hours_contradiction",
        "store_id": "S03",
        "sales_date": "2026-09-20",
    },
)

_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_WEATHER_BASE_COLS = ("precipitation_mm", "temp_max_c", "sunshine_hours")
_WEATHER_DEFAULTS = {
    "precipitation_mm": 0.0,
    "temp_max_c": 20.0,
    "sunshine_hours": 5.0,
}


@dataclass(frozen=True)
class _DesignSpec:
    stores: tuple[str, ...]
    weekdays: tuple[int, ...]
    months: tuple[int, ...]
    area_types: tuple[str, ...]


@dataclass(frozen=True)
class _WeatherImputationStats:
    by_station_month: dict[tuple[int, int, int], dict[str, float]]
    by_month: dict[int, dict[str, float]]
    global_median: dict[str, float]
    global_mean: dict[str, float]


def validate_gold_schema(
    df: pd.DataFrame,
    expected_columns: Sequence[str],
    *,
    primary_key: str,
) -> None:
    """Validate Gold Delta / Fabric IQ Ontology schema contract."""
    if tuple(df.columns) != tuple(expected_columns):
        raise ValueError(
            f"Column mismatch: expected {tuple(expected_columns)}, got {tuple(df.columns)}"
        )

    for col in df.columns:
        if not _SNAKE_CASE_RE.match(col):
            raise ValueError(f"Column {col!r} violates English snake_case naming rule")

        dtype = df[col].dtype
        if not (
            pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
        ):
            raise ValueError(f"Unsupported non-primitive dtype {dtype} on column {col!r}")

        if pd.api.types.is_object_dtype(dtype):
            non_null = df[col].dropna()
            if not non_null.empty:
                invalid_types = {
                    type(v).__name__
                    for v in non_null
                    if not isinstance(v, (str, int, float, bool))
                }
                if invalid_types:
                    raise ValueError(
                        f"Column {col!r} contains non-primitive values: {sorted(invalid_types)}"
                    )

    if primary_key not in df.columns:
        raise ValueError(f"Primary key {primary_key!r} not in DataFrame")
    pk_series = df[primary_key]
    pk_dtype = pk_series.dtype
    if pk_series.isna().any():
        raise ValueError(f"Primary key {primary_key!r} contains null values")
    if pd.api.types.is_bool_dtype(pk_dtype):
        raise ValueError(
            f"Primary key {primary_key!r} must be string or integer dtype, got {pk_dtype}"
        )
    if pd.api.types.is_integer_dtype(pk_dtype):
        pass
    elif pd.api.types.is_string_dtype(pk_dtype) or pd.api.types.is_object_dtype(pk_dtype):
        if not all(isinstance(v, str) for v in pk_series):
            raise ValueError(
                f"Primary key {primary_key!r} must be string or integer values only"
            )
    else:
        raise ValueError(
            f"Primary key {primary_key!r} must be string or integer dtype, got {pk_dtype}"
        )
    if not pk_series.is_unique:
        raise ValueError(f"Primary key {primary_key!r} must be unique")


def fit_ridge_numpy(
    X: np.ndarray,
    y: np.ndarray,
    *,
    alpha: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Fit deterministic OLS (alpha=0) or standardized Ridge regression (alpha>0) in pure NumPy.

    The intercept is never penalized. When alpha > 0, features are standardized by
    their training standard deviation before applying L2 penalty, then rescaled back
    to original units so penalties are invariant to feature scale.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
    if len(X_arr) != len(y_arr) or len(y_arr) == 0:
        raise ValueError(f"Mismatched or empty inputs: X={X_arr.shape}, y={y_arr.shape}")

    x_mean = X_arr.mean(axis=0)
    y_mean = float(y_arr.mean())
    x_centered = X_arr - x_mean
    y_centered = y_arr - y_mean

    if alpha == 0.0:
        coef, _, _, _ = np.linalg.lstsq(x_centered, y_centered, rcond=None)
        intercept = y_mean - float(x_mean @ coef)
        return intercept, coef

    x_std = x_centered.std(axis=0)
    nonzero = x_std > 1e-12
    coef = np.zeros(X_arr.shape[1], dtype=np.float64)
    if np.any(nonzero):
        xs = x_centered[:, nonzero] / x_std[nonzero]
        gram = xs.T @ xs
        gram[np.diag_indices_from(gram)] += float(alpha)
        rhs = xs.T @ y_centered
        try:
            w_scaled = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            w_scaled, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
        coef[nonzero] = w_scaled / x_std[nonzero]

    intercept = y_mean - float(x_mean @ coef)
    return intercept, coef


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


def _fit_weather_imputation_stats(train_df: pd.DataFrame) -> _WeatherImputationStats:
    by_station_month: dict[tuple[int, int, int], dict[str, float]] = {}
    by_month: dict[int, dict[str, float]] = {}
    global_median: dict[str, float] = {}
    global_mean: dict[str, float] = {}

    for col in _WEATHER_BASE_COLS:
        valid = pd.to_numeric(train_df[col], errors="coerce").dropna()
        default = _WEATHER_DEFAULTS[col]
        global_median[col] = float(valid.median()) if not valid.empty else default
        global_mean[col] = float(valid.mean()) if not valid.empty else default

    for month, grp in train_df.groupby("month"):
        m_int = int(month)
        by_month[m_int] = {}
        for col in _WEATHER_BASE_COLS:
            valid = pd.to_numeric(grp[col], errors="coerce").dropna()
            by_month[m_int][col] = (
                float(valid.median()) if not valid.empty else global_median[col]
            )

    for (prec, block, month), grp in train_df.groupby(
        ["jma_prec_no", "jma_block_no", "month"]
    ):
        key = (int(prec), int(block), int(month))
        by_station_month[key] = {}
        for col in _WEATHER_BASE_COLS:
            valid = pd.to_numeric(grp[col], errors="coerce").dropna()
            by_station_month[key][col] = (
                float(valid.median()) if not valid.empty else by_month[int(month)][col]
            )

    return _WeatherImputationStats(
        by_station_month=by_station_month,
        by_month=by_month,
        global_median=global_median,
        global_mean=global_mean,
    )


def _impute_weather_arrays(
    df: pd.DataFrame,
    stats: _WeatherImputationStats,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    precip = pd.to_numeric(df["precipitation_mm"], errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    tmax = pd.to_numeric(df["temp_max_c"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    sun = pd.to_numeric(df["sunshine_hours"], errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    missing_flag = (np.isnan(precip) | np.isnan(tmax) | np.isnan(sun)).astype(np.float64)

    prec_nos = df["jma_prec_no"].to_numpy(dtype=np.int64)
    block_nos = df["jma_block_no"].to_numpy(dtype=np.int64)
    months = df["month"].to_numpy(dtype=np.int64)

    for arr, col in ((precip, "precipitation_mm"), (tmax, "temp_max_c"), (sun, "sunshine_hours")):
        nan_idx = np.flatnonzero(np.isnan(arr))
        for i in nan_idx:
            key = (int(prec_nos[i]), int(block_nos[i]), int(months[i]))
            if key in stats.by_station_month:
                arr[i] = stats.by_station_month[key][col]
            elif int(months[i]) in stats.by_month:
                arr[i] = stats.by_month[int(months[i])][col]
            else:
                arr[i] = stats.global_median[col]

    return precip, tmax, sun, missing_flag


def _build_design_spec(train_df: pd.DataFrame) -> _DesignSpec:
    return _DesignSpec(
        stores=tuple(sorted(train_df["store_id"].astype(str).unique())),
        weekdays=tuple(sorted(int(v) for v in train_df["weekday_num"].unique())),
        months=tuple(sorted(int(v) for v in train_df["month"].unique())),
        area_types=tuple(sorted(train_df["area_type"].astype(str).unique())),
    )


def _build_feature_matrix(
    df: pd.DataFrame,
    spec: _DesignSpec,
    *,
    include_calendar_location: bool,
    include_weather: bool,
    weather_stats: _WeatherImputationStats | None = None,
) -> tuple[np.ndarray, list[str]]:
    n = len(df)
    cols: list[np.ndarray] = []
    names: list[str] = []

    store_vals = df["store_id"].astype(str).to_numpy()
    for sid in spec.stores[1:]:
        cols.append((store_vals == sid).astype(np.float64))
        names.append(f"store_{sid}")

    wday_vals = df["weekday_num"].to_numpy(dtype=np.int64)
    for wd in spec.weekdays[1:]:
        cols.append((wday_vals == wd).astype(np.float64))
        names.append(f"weekday_{wd}")

    month_vals = df["month"].to_numpy(dtype=np.int64)
    for m in spec.months[1:]:
        cols.append((month_vals == m).astype(np.float64))
        names.append(f"month_{m}")

    if include_calendar_location:
        area_vals = df["area_type"].astype(str).to_numpy()
        is_wknd = df["is_weekend"].astype(bool).to_numpy()
        is_hol = df["is_holiday"].astype(bool).to_numpy()
        # Three mutually exclusive non-weekday indicators so weekend holidays never double-count
        wknd_only = (is_wknd & (~is_hol)).astype(np.float64)
        wkday_hol = (is_hol & (~is_wknd)).astype(np.float64)
        wknd_hol = (is_hol & is_wknd).astype(np.float64)
        for area in spec.area_types:
            in_area = (area_vals == area).astype(np.float64)
            cols.append(wknd_only * in_area)
            names.append(f"weekend_only_x_{area}")
        for area in spec.area_types:
            in_area = (area_vals == area).astype(np.float64)
            cols.append(wkday_hol * in_area)
            names.append(f"weekday_holiday_x_{area}")
        for area in spec.area_types:
            in_area = (area_vals == area).astype(np.float64)
            cols.append(wknd_hol * in_area)
            names.append(f"weekend_holiday_x_{area}")

    if include_weather:
        if weather_stats is None:
            raise ValueError("weather_stats is required when include_weather=True")
        precip, tmax, sun, missing_flag = _impute_weather_arrays(df, weather_stats)
        rain_5mm = (precip >= RAIN_LIGHT_THRESHOLD_MM).astype(np.float64)
        heavy_rain = (precip >= HEAVY_RAIN_THRESHOLD_MM).astype(np.float64)
        extreme_rain = (precip >= EXTREME_RAIN_THRESHOLD_MM).astype(np.float64)
        hot_excess = np.maximum(0.0, tmax - HOT_TEMP_THRESHOLD_C)
        extreme_heat = (tmax >= EXTREME_HEAT_THRESHOLD_C).astype(np.float64)
        cold_excess = np.maximum(0.0, COLD_TEMP_THRESHOLD_C - tmax)

        weather_features = [
            ("weather_precipitation_mm", precip),
            ("weather_is_rain_5mm", rain_5mm),
            ("weather_is_heavy_rain_20mm", heavy_rain),
            ("weather_is_extreme_rain_50mm", extreme_rain),
            ("weather_temp_max_c", tmax),
            ("weather_temp_hot_excess_30c", hot_excess),
            ("weather_is_extreme_heat_35c", extreme_heat),
            ("weather_temp_cold_excess_10c", cold_excess),
            ("weather_sunshine_hours", sun),
            ("weather_missing_flag", missing_flag),
        ]
        for fname, arr in weather_features:
            cols.append(arr)
            names.append(fname)

    if not cols:
        return np.zeros((n, 0), dtype=np.float64), []
    return np.column_stack(cols), names


def _assign_time_block_folds(sales_dates: pd.Series, n_splits: int) -> np.ndarray:
    """Assign deterministic 7-day contiguous time blocks into n_splits folds."""
    dt = pd.to_datetime(sales_dates, format="%Y-%m-%d")
    day_offsets = (dt - dt.min()).dt.days.to_numpy(dtype=np.int64)
    max_day = int(day_offsets.max()) if len(day_offsets) else 0
    block_size = 7 if (max_day // 7 + 1) >= n_splits else 1
    folds = (day_offsets // block_size) % n_splits
    if len(np.unique(folds)) < 2:
        folds = np.arange(len(sales_dates)) % min(n_splits, max(1, len(sales_dates)))
    return folds


def _fit_log_smearing(
    X_tr: np.ndarray,
    y_jpy_tr: np.ndarray,
    *,
    alpha: float,
) -> tuple[float, np.ndarray, float]:
    """Fit Ridge in log1p(sales) space and compute Duan's smearing factor."""
    y_log = np.log1p(np.maximum(0.0, y_jpy_tr))
    intercept, coef = fit_ridge_numpy(X_tr, y_log, alpha=alpha)
    log_resid = np.clip(y_log - (intercept + X_tr @ coef), -10.0, 10.0)
    smearing = float(np.mean(np.exp(log_resid)))
    return intercept, coef, smearing


def _predict_jpy_from_log(
    X: np.ndarray,
    intercept: float,
    coef: np.ndarray,
    smearing: float,
) -> np.ndarray:
    """Exact Duan smearing inverse for log1p(y): E[y | X] = exp(eta) * E[exp(eps)] - 1."""
    log_hat = np.clip(intercept + X @ coef, -20.0, 20.0)
    return np.maximum(0.0, np.exp(log_hat) * smearing - 1.0)


def _evaluate_model_cv(
    train_df: pd.DataFrame,
    spec: _DesignSpec,
    *,
    include_calendar_location: bool,
    include_weather: bool,
    alpha: float,
    n_splits: int,
) -> dict[str, float]:
    folds = _assign_time_block_folds(train_df["sales_date"], n_splits)
    y_all = train_df["actual_sales_jpy"].to_numpy(dtype=np.float64)
    oof_pred = np.empty_like(y_all)

    unique_folds = sorted(int(f) for f in np.unique(folds))
    if len(unique_folds) < 2:
        w_stats = _fit_weather_imputation_stats(train_df) if include_weather else None
        X_all, _ = _build_feature_matrix(
            train_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        intercept, coef, smearing = _fit_log_smearing(X_all, y_all, alpha=alpha)
        oof_pred = _predict_jpy_from_log(X_all, intercept, coef, smearing)
        return _regression_metrics(y_all, oof_pred)

    for fold_id in unique_folds:
        val_mask = folds == fold_id
        tr_mask = ~val_mask
        tr_df = train_df.loc[tr_mask]
        va_df = train_df.loc[val_mask]
        w_stats = _fit_weather_imputation_stats(tr_df) if include_weather else None
        X_tr, _ = _build_feature_matrix(
            tr_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        X_va, _ = _build_feature_matrix(
            va_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        y_tr = tr_df["actual_sales_jpy"].to_numpy(dtype=np.float64)
        intercept, coef, smearing = _fit_log_smearing(X_tr, y_tr, alpha=alpha)
        oof_pred[val_mask] = _predict_jpy_from_log(X_va, intercept, coef, smearing)

    return _regression_metrics(y_all, oof_pred)


def _select_best_alpha(
    train_df: pd.DataFrame,
    spec: _DesignSpec,
    *,
    include_calendar_location: bool,
    include_weather: bool,
    alpha: float | None,
    alpha_grid: Sequence[float],
    n_splits: int,
) -> tuple[float, dict[str, float]]:
    if alpha is not None:
        cv = _evaluate_model_cv(
            train_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            alpha=alpha,
            n_splits=n_splits,
        )
        return float(alpha), cv

    best_alpha = float(alpha_grid[0])
    best_cv: dict[str, float] | None = None
    for cand in alpha_grid:
        cv = _evaluate_model_cv(
            train_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            alpha=float(cand),
            n_splits=n_splits,
        )
        if best_cv is None or cv["rmse"] < best_cv["rmse"] - 1e-9:
            best_alpha = float(cand)
            best_cv = cv
    assert best_cv is not None
    return best_alpha, best_cv


def _evaluate_nested_cv(
    train_df: pd.DataFrame,
    spec: _DesignSpec,
    *,
    include_calendar_location: bool,
    include_weather: bool,
    alpha: float | None,
    alpha_grid: Sequence[float],
    n_splits: int,
) -> dict[str, Any]:
    """Nested 5-fold time-block CV: alpha is selected strictly inside each outer train split."""
    folds = _assign_time_block_folds(train_df["sales_date"], n_splits)
    y_all = train_df["actual_sales_jpy"].to_numpy(dtype=np.float64)
    oof_pred = np.empty_like(y_all)
    chosen_alphas: list[float] = []

    unique_folds = sorted(int(f) for f in np.unique(folds))
    if len(unique_folds) < 2:
        a_sel, m = _select_best_alpha(
            train_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            alpha=alpha,
            alpha_grid=alpha_grid,
            n_splits=n_splits,
        )
        return {**m, "outer_alphas": [a_sel]}

    inner_splits = max(2, len(unique_folds) - 1)
    for fold_id in unique_folds:
        val_mask = folds == fold_id
        tr_df = train_df.loc[~val_mask].reset_index(drop=True)
        va_df = train_df.loc[val_mask].reset_index(drop=True)
        a_inner, _ = _select_best_alpha(
            tr_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            alpha=alpha,
            alpha_grid=alpha_grid,
            n_splits=inner_splits,
        )
        chosen_alphas.append(a_inner)
        w_stats = _fit_weather_imputation_stats(tr_df) if include_weather else None
        X_tr, _ = _build_feature_matrix(
            tr_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        X_va, _ = _build_feature_matrix(
            va_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        y_tr = tr_df["actual_sales_jpy"].to_numpy(dtype=np.float64)
        intercept, coef, smearing = _fit_log_smearing(X_tr, y_tr, alpha=a_inner)
        oof_pred[val_mask] = _predict_jpy_from_log(X_va, intercept, coef, smearing)

    metrics = _regression_metrics(y_all, oof_pred)
    return {**metrics, "outer_alphas": chosen_alphas}


def _evaluate_forward_walk(
    train_df: pd.DataFrame,
    spec: _DesignSpec,
    *,
    include_calendar_location: bool,
    include_weather: bool,
    alpha: float | None,
    alpha_grid: Sequence[float],
    n_blocks: int = 4,
) -> dict[str, Any]:
    """Expanding-window forward walk-forward validation (strictly past -> future)."""
    unique_dates = sorted(train_df["sales_date"].astype(str).unique())
    k_blocks = min(n_blocks, max(2, len(unique_dates) // 14))
    date_chunks = [list(c) for c in np.array_split(unique_dates, k_blocks) if len(c) > 0]
    if len(date_chunks) < 2:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n_eval_rows": 0}

    y_trues: list[np.ndarray] = []
    y_preds: list[np.ndarray] = []
    block_alphas: list[float] = []
    for block_idx in range(1, len(date_chunks)):
        train_dates = set(d for c in date_chunks[:block_idx] for d in c)
        val_dates = set(date_chunks[block_idx])
        tr_df = train_df[train_df["sales_date"].isin(train_dates)].reset_index(drop=True)
        va_df = train_df[train_df["sales_date"].isin(val_dates)].reset_index(drop=True)
        if len(tr_df) < 10 or va_df.empty:
            continue
        a_past, _ = _select_best_alpha(
            tr_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            alpha=alpha,
            alpha_grid=alpha_grid,
            n_splits=3,
        )
        block_alphas.append(a_past)
        w_stats = _fit_weather_imputation_stats(tr_df) if include_weather else None
        X_tr, _ = _build_feature_matrix(
            tr_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        X_va, _ = _build_feature_matrix(
            va_df,
            spec,
            include_calendar_location=include_calendar_location,
            include_weather=include_weather,
            weather_stats=w_stats,
        )
        y_tr = tr_df["actual_sales_jpy"].to_numpy(dtype=np.float64)
        intercept, coef, smearing = _fit_log_smearing(X_tr, y_tr, alpha=a_past)
        y_trues.append(va_df["actual_sales_jpy"].to_numpy(dtype=np.float64))
        y_preds.append(_predict_jpy_from_log(X_va, intercept, coef, smearing))

    if not y_trues:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n_eval_rows": 0}
    y_eval = np.concatenate(y_trues)
    p_eval = np.concatenate(y_preds)
    m = _regression_metrics(y_eval, p_eval)
    return {
        **m,
        "n_eval_rows": int(len(y_eval)),
        "eval_start_date": str(date_chunks[1][0]),
        "eval_end_date": str(date_chunks[-1][-1]),
        "block_alphas": block_alphas,
    }


def _compute_composite_effects(
    *,
    spec: _DesignSpec,
    w_stats: _WeatherImputationStats,
    intercept: float,
    coef: np.ndarray,
    smearing: float,
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Compute identifiable composite prediction % contrasts (invariant to collinear dummies)."""
    ref_store = spec.stores[0]
    ref_month = spec.months[0]
    ref_tmax = w_stats.global_mean["temp_max_c"]
    ref_sun = w_stats.global_mean["sunshine_hours"]

    def _predict_profile(
        area: str,
        weekday_num: int,
        is_weekend: bool,
        is_holiday: bool,
        *,
        precip: float = 0.0,
        tmax: float = ref_tmax,
        sun: float = ref_sun,
    ) -> float:
        probe = pd.DataFrame(
            [
                {
                    "store_id": ref_store,
                    "area_type": area,
                    "weekday_num": weekday_num,
                    "month": ref_month,
                    "is_weekend": is_weekend,
                    "is_holiday": is_holiday,
                    "jma_prec_no": 44,
                    "jma_block_no": 47662,
                    "precipitation_mm": precip,
                    "temp_max_c": tmax,
                    "sunshine_hours": sun,
                }
            ]
        )
        Xp, _ = _build_feature_matrix(
            probe,
            spec,
            include_calendar_location=True,
            include_weather=True,
            weather_stats=w_stats,
        )
        return float(_predict_jpy_from_log(Xp, intercept, coef, smearing)[0])

    loc_day_effects: dict[str, dict[str, float]] = {}
    wkdays = [w for w in spec.weekdays if w <= 5] or [1]
    for area in spec.area_types:
        wkday_preds = [_predict_profile(area, w, False, False) for w in wkdays]
        wkday_mean = float(np.mean(wkday_preds))
        sat_pred = _predict_profile(area, 6, True, False)
        sun_pred = _predict_profile(area, 7, True, False)
        wknd_mean = 0.5 * (sat_pred + sun_pred)
        wkday_hol_mean = float(np.mean([_predict_profile(area, w, False, True) for w in wkdays]))
        wknd_hol_mean = 0.5 * (
            _predict_profile(area, 6, True, True) + _predict_profile(area, 7, True, True)
        )
        loc_day_effects[area] = {
            "saturday_vs_weekday_pct": round((sat_pred / wkday_mean - 1.0) * 100.0, 2),
            "sunday_vs_weekday_pct": round((sun_pred / wkday_mean - 1.0) * 100.0, 2),
            "weekend_avg_vs_weekday_pct": round((wknd_mean / wkday_mean - 1.0) * 100.0, 2),
            "weekday_holiday_vs_weekday_pct": round(
                (wkday_hol_mean / wkday_mean - 1.0) * 100.0, 2
            ),
            "weekend_holiday_vs_weekday_pct": round(
                (wknd_hol_mean / wkday_mean - 1.0) * 100.0, 2
            ),
        }

    ref_area = spec.area_types[0]
    base_wx = _predict_profile(ref_area, 1, False, False, precip=0.0, tmax=20.0, sun=ref_sun)
    wx_scenarios = {
        "precip_5mm_vs_dry_pct": (5.0, 20.0),
        "precip_20mm_vs_dry_pct": (20.0, 20.0),
        "precip_50mm_vs_dry_pct": (50.0, 20.0),
        "precip_70mm_vs_dry_pct": (70.0, 20.0),
        "temp_35c_heatwave_vs_20c_pct": (0.0, 35.0),
        "temp_0c_cold_vs_20c_pct": (0.0, 0.0),
    }
    wx_effects = {}
    for k, (p, t) in wx_scenarios.items():
        scen_pred = _predict_profile(ref_area, 1, False, False, precip=p, tmax=t, sun=ref_sun)
        wx_effects[k] = round((scen_pred / base_wx - 1.0) * 100.0, 2)
    return loc_day_effects, wx_effects


def _compute_store_robust_z(
    df: pd.DataFrame,
    residual_col: str,
    *,
    open_mask: pd.Series,
) -> pd.Series:
    """Standardize residuals per store using MAD scale computed on normal open days only."""
    z_out = pd.Series(0.0, index=df.index, dtype="float64")
    for _store_id, idx in df.groupby("store_id").groups.items():
        store_open = df.loc[idx].loc[open_mask.loc[idx], residual_col]
        if store_open.empty:
            store_open = df.loc[idx, residual_col]
        med = float(store_open.median())
        mad = float((store_open - med).abs().median())
        scale = 1.4826 * mad
        if scale <= 1e-9:
            scale = float(store_open.std(ddof=0))
        if scale <= 1e-9 or np.isnan(scale):
            z_out.loc[idx] = 0.0
        else:
            z_out.loc[idx] = (df.loc[idx, residual_col] - med) / scale
    return z_out


def build_store_day_panel(
    orders_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    closures_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    channel: str = "店舗",
    order_status: str = "完了",
) -> pd.DataFrame:
    """Build active store x calendar panel joined with POS sales, closures, and JMA weather."""
    od = orders_df[
        ["order_id", "order_datetime", "channel", "store_id", "order_status", "total_incl_tax"]
    ].copy()
    od = od[(od["channel"] == channel) & (od["order_status"] == order_status)]
    od = od.drop_duplicates(subset=["order_id"])
    od["sales_date"] = od["order_datetime"].astype(str).str.slice(0, 10)

    if start_date is None:
        cand_starts = [str(calendar_df["date"].min())]
        if not od.empty:
            cand_starts.append(str(od["sales_date"].min()))
        start_date = max(cand_starts) if len(cand_starts) > 1 and not od.empty else cand_starts[0]
        # Preserve calendar start when orders begin on Jan 2 due to Jan 1 New Year closure
        if not closures_df.empty and str(closures_df["date"].min()) < start_date:
            start_date = max(str(calendar_df["date"].min()), str(closures_df["date"].min()))
    if end_date is None:
        end_date = str(od["sales_date"].max()) if not od.empty else str(calendar_df["date"].max())

    cal = calendar_df[
        (calendar_df["date"] >= start_date) & (calendar_df["date"] <= end_date)
    ][["date", "month", "weekday_num", "is_weekend", "is_holiday"]].copy()
    cal = cal.rename(columns={"date": "sales_date"})
    cal["month"] = cal["month"].astype("int64")
    cal["weekday_num"] = cal["weekday_num"].astype("int64")
    cal["is_weekend"] = cal["is_weekend"].astype(bool)
    cal["is_holiday"] = cal["is_holiday"].astype(bool)

    retail_stores = stores_df[stores_df["store_type"] == "直営店"][
        [
            "store_id",
            "store_name",
            "area_type",
            "open_date",
            "close_date",
            "jma_station_name",
            "jma_prec_no",
            "jma_block_no",
        ]
    ].copy()
    retail_stores["jma_prec_no"] = retail_stores["jma_prec_no"].astype("int64")
    retail_stores["jma_block_no"] = retail_stores["jma_block_no"].astype("int64")

    grid = retail_stores.merge(cal, how="cross")
    active = grid["sales_date"] >= grid["open_date"].astype(str)
    has_close = grid["close_date"].notna() & (grid["close_date"].astype(str).str.strip() != "")
    active &= (~has_close) | (grid["sales_date"] <= grid["close_date"].astype(str))
    grid = grid.loc[active].drop(columns=["open_date", "close_date"]).reset_index(drop=True)

    daily = (
        od.groupby(["store_id", "sales_date"], as_index=False)
        .agg(
            order_count=("order_id", "count"),
            actual_sales_jpy=("total_incl_tax", "sum"),
        )
    )
    panel = grid.merge(daily, on=["store_id", "sales_date"], how="left")
    panel["order_count"] = panel["order_count"].fillna(0).astype("int64")
    panel["actual_sales_jpy"] = panel["actual_sales_jpy"].fillna(0).astype("int64")

    cl = closures_df[["closure_id", "store_id", "date", "closure_type"]].copy()
    cl = cl.rename(columns={"date": "sales_date"})
    # Deduplicate defensively, preferring full-day closure if multiple entries exist on same day
    cl["_priority"] = cl["closure_type"].isin(FULL_DAY_CLOSURE_TYPES).astype(int)
    cl = (
        cl.sort_values(["store_id", "sales_date", "_priority", "closure_id"])
        .drop_duplicates(subset=["store_id", "sales_date"], keep="last")
        .drop(columns=["_priority"])
    )
    panel = panel.merge(cl, on=["store_id", "sales_date"], how="left")

    is_full_closure = panel["closure_type"].isin(FULL_DAY_CLOSURE_TYPES)
    is_shortened = panel["closure_type"].isin(SHORTENED_CLOSURE_TYPES)
    panel["is_full_day_closure"] = is_full_closure.astype(bool)
    panel["operating_status"] = np.where(
        is_full_closure,
        "full_day_closure",
        np.where(is_shortened, "shortened_hours", "open"),
    )

    weather_cols = [
        "jma_prec_no",
        "jma_block_no",
        "obs_date",
        "precipitation_mm",
        "temp_mean_c",
        "temp_max_c",
        "temp_min_c",
        "sunshine_hours",
        "weather_day",
        "weather_night",
    ]
    w = weather_df[[c for c in weather_cols if c in weather_df.columns]].copy()
    for col in weather_cols:
        if col not in w.columns:
            w[col] = np.nan
    w["jma_prec_no"] = w["jma_prec_no"].astype("int64")
    w["jma_block_no"] = w["jma_block_no"].astype("int64")
    w = w.drop_duplicates(subset=["jma_prec_no", "jma_block_no", "obs_date"], keep="last")

    panel = panel.merge(
        w,
        left_on=["jma_prec_no", "jma_block_no", "sales_date"],
        right_on=["jma_prec_no", "jma_block_no", "obs_date"],
        how="left",
    ).drop(columns=["obs_date"])

    panel = panel.rename(columns={"jma_station_name": "station_name"})
    panel["store_sales_date_id"] = panel["store_id"].astype(str) + "_" + panel["sales_date"]
    panel["is_heavy_rain"] = (
        pd.to_numeric(panel["precipitation_mm"], errors="coerce").fillna(0.0)
        >= HEAVY_RAIN_THRESHOLD_MM
    ).astype(bool)
    panel["weather_missing_flag"] = (
        panel["precipitation_mm"].isna()
        | panel["temp_max_c"].isna()
        | panel["sunshine_hours"].isna()
    ).astype(bool)

    return panel.sort_values(["store_id", "sales_date"]).reset_index(drop=True)


def fit_and_score_weather_residual(
    panel_df: pd.DataFrame,
    *,
    alpha: float | None = None,
    alpha_grid: tuple[float, ...] = (0.0, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 200.0, 500.0),
    n_splits: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train baseline/calendar/weather models on normal open days and score all store-days."""
    df = panel_df.copy().reset_index(drop=True)
    open_mask = df["operating_status"] == "open"
    train_df = df.loc[open_mask].reset_index(drop=True)
    if len(train_df) < 10:
        raise ValueError(f"Too few normal open store-days to fit model: {len(train_df)}")

    spec = _build_design_spec(train_df)
    w_stats = _fit_weather_imputation_stats(train_df)
    y_train = train_df["actual_sales_jpy"].to_numpy(dtype=np.float64)

    model_configs = (
        ("baseline_no_weather", False, False),
        ("calendar_location", True, False),
        ("weather_holiday_full", True, True),
    )

    fitted: dict[str, dict[str, Any]] = {}
    all_preds: dict[str, np.ndarray] = {}

    for name, inc_cal_loc, inc_weather in model_configs:
        best_alpha, cv_metrics = _select_best_alpha(
            train_df,
            spec,
            include_calendar_location=inc_cal_loc,
            include_weather=inc_weather,
            alpha=alpha,
            alpha_grid=alpha_grid,
            n_splits=n_splits,
        )
        nested_cv_metrics = _evaluate_nested_cv(
            train_df,
            spec,
            include_calendar_location=inc_cal_loc,
            include_weather=inc_weather,
            alpha=alpha,
            alpha_grid=alpha_grid,
            n_splits=n_splits,
        )
        forward_metrics = _evaluate_forward_walk(
            train_df,
            spec,
            include_calendar_location=inc_cal_loc,
            include_weather=inc_weather,
            alpha=alpha,
            alpha_grid=alpha_grid,
        )
        X_tr, feat_names = _build_feature_matrix(
            train_df,
            spec,
            include_calendar_location=inc_cal_loc,
            include_weather=inc_weather,
            weather_stats=w_stats if inc_weather else None,
        )
        intercept, coef, smearing = _fit_log_smearing(X_tr, y_train, alpha=best_alpha)
        in_sample = _regression_metrics(
            y_train, _predict_jpy_from_log(X_tr, intercept, coef, smearing)
        )

        X_all, _ = _build_feature_matrix(
            df,
            spec,
            include_calendar_location=inc_cal_loc,
            include_weather=inc_weather,
            weather_stats=w_stats if inc_weather else None,
        )
        all_preds[name] = _predict_jpy_from_log(X_all, intercept, coef, smearing)
        fitted[name] = {
            "alpha": best_alpha,
            "smearing": smearing,
            "feature_count": len(feat_names),
            "feature_names": feat_names,
            "intercept": intercept,
            "coefficients": dict(zip(feat_names, [float(c) for c in coef], strict=True)),
            "in_sample": in_sample,
            "cv": cv_metrics,
            "nested_cv": nested_cv_metrics,
            "forward_walk": forward_metrics,
        }

    # Counterfactual JPY decompositions from the full multiplicative model
    X_full_all, full_names = _build_feature_matrix(
        df,
        spec,
        include_calendar_location=True,
        include_weather=True,
        weather_stats=w_stats,
    )
    full_info = fitted["weather_holiday_full"]
    full_intercept = float(full_info["intercept"])
    full_smearing = float(full_info["smearing"])
    full_coef = np.array(
        [full_info["coefficients"][f] for f in full_names],
        dtype=np.float64,
    )
    weather_ref = {
        "weather_precipitation_mm": 0.0,
        "weather_is_rain_5mm": 0.0,
        "weather_is_heavy_rain_20mm": 0.0,
        "weather_is_extreme_rain_50mm": 0.0,
        "weather_temp_max_c": w_stats.global_mean["temp_max_c"],
        "weather_temp_hot_excess_30c": 0.0,
        "weather_is_extreme_heat_35c": 0.0,
        "weather_temp_cold_excess_10c": 0.0,
        "weather_sunshine_hours": w_stats.global_mean["sunshine_hours"],
        "weather_missing_flag": 0.0,
    }
    X_ref_weather = X_full_all.copy()
    for idx, fname in enumerate(full_names):
        if fname in weather_ref:
            X_ref_weather[:, idx] = weather_ref[fname]
    pred_ref_weather = _predict_jpy_from_log(
        X_ref_weather, full_intercept, full_coef, full_smearing
    )
    weather_effect = all_preds["weather_holiday_full"] - pred_ref_weather

    # Holiday counterfactual: compare each holiday against the same day-type without holiday flag
    df_no_hol = df.copy()
    df_no_hol["is_holiday"] = False
    X_no_hol, _ = _build_feature_matrix(
        df_no_hol,
        spec,
        include_calendar_location=True,
        include_weather=True,
        weather_stats=w_stats,
    )
    pred_no_hol = _predict_jpy_from_log(X_no_hol, full_intercept, full_coef, full_smearing)
    holiday_loc_effect = all_preds["weather_holiday_full"] - pred_no_hol

    df["baseline_no_weather_jpy"] = np.round(all_preds["baseline_no_weather"], 2)
    df["baseline_residual_jpy"] = np.round(
        df["actual_sales_jpy"].astype(np.float64) - df["baseline_no_weather_jpy"], 2
    )
    df["baseline_residual_z"] = np.round(
        _compute_store_robust_z(df, "baseline_residual_jpy", open_mask=open_mask), 4
    )

    df["predicted_sales_jpy"] = np.round(all_preds["weather_holiday_full"], 2)
    df["residual_jpy"] = np.round(
        df["actual_sales_jpy"].astype(np.float64) - df["predicted_sales_jpy"], 2
    )
    df["residual_z"] = np.round(
        _compute_store_robust_z(df, "residual_jpy", open_mask=open_mask), 4
    )
    df["weather_effect_jpy"] = np.round(weather_effect, 2)
    df["holiday_location_effect_jpy"] = np.round(holiday_loc_effect, 2)

    out = df[list(GOLD_RESIDUAL_COLUMNS)].copy()
    validate_gold_schema(out, GOLD_RESIDUAL_COLUMNS, primary_key="store_sales_date_id")

    composite_loc_day_pct, composite_wx_pct = _compute_composite_effects(
        spec=spec,
        w_stats=w_stats,
        intercept=full_intercept,
        coef=full_coef,
        smearing=full_smearing,
    )

    base_cv = fitted["baseline_no_weather"]["cv"]
    full_cv = fitted["weather_holiday_full"]["cv"]
    cal_cv = fitted["calendar_location"]["cv"]
    base_ncv = fitted["baseline_no_weather"]["nested_cv"]
    full_ncv = fitted["weather_holiday_full"]["nested_cv"]
    base_fw = fitted["baseline_no_weather"]["forward_walk"]
    full_fw = fitted["weather_holiday_full"]["forward_walk"]

    metrics: dict[str, Any] = {
        "n_total_store_days": int(len(out)),
        "n_open_store_days": int(open_mask.sum()),
        "n_shortened_store_days": int((out["operating_status"] == "shortened_hours").sum()),
        "n_full_day_closure_store_days": int((out["operating_status"] == "full_day_closure").sum()),
        "n_weather_missing_store_days": int(out["weather_missing_flag"].sum()),
        "n_stations_used_in_store_model": int(
            out[["jma_prec_no", "jma_block_no"]].drop_duplicates().shape[0]
        ),
        "cv_n_splits": int(n_splits),
        "weather_reference": weather_ref,
        "model_family": "log1p_ridge_duan_smearing",
        "evaluation_methodology": {
            "residual_purpose": (
                "Ex-post historical decomposition: residuals and MAD z-scores are scored "
                "from the full-period model to separate weather/calendar noise from past anomalies."
            ),
            "decomposition_note": (
                "Because the model is multiplicative (log1p), weather_effect_jpy (observed "
                "precip/temp/sunshine vs reference weather, calendar fixed) and "
                "holiday_location_effect_jpy (holiday vs non-holiday, weather fixed) are "
                "independent conditional counterfactual differences and are not strictly additive."
            ),
        },
        "models": {
            k: {
                "alpha": v["alpha"],
                "smearing": v["smearing"],
                "feature_count": v["feature_count"],
                "in_sample": v["in_sample"],
                "cv": v["cv"],
                "nested_cv": v["nested_cv"],
                "forward_walk": v["forward_walk"],
            }
            for k, v in fitted.items()
        },
        "improvement_vs_baseline": {
            "cv_rmse_delta_jpy": float(full_cv["rmse"] - base_cv["rmse"]),
            "cv_rmse_reduction_pct": float(
                (base_cv["rmse"] - full_cv["rmse"]) / base_cv["rmse"] * 100.0
                if base_cv["rmse"] > 0
                else 0.0
            ),
            "cv_r2_gain": float(full_cv["r2"] - base_cv["r2"]),
            "cv_r2_gain_from_calendar_location": float(cal_cv["r2"] - base_cv["r2"]),
            "cv_r2_gain_from_weather_over_calendar": float(full_cv["r2"] - cal_cv["r2"]),
            "nested_cv_rmse_delta_jpy": float(full_ncv["rmse"] - base_ncv["rmse"]),
            "nested_cv_r2_gain": float(full_ncv["r2"] - base_ncv["r2"]),
            "forward_walk_rmse_delta_jpy": float(full_fw["rmse"] - base_fw["rmse"]),
            "forward_walk_r2_gain": float(full_fw["r2"] - base_fw["r2"]),
        },
        "composite_location_day_effects_pct": composite_loc_day_pct,
        "composite_weather_effects_pct": composite_wx_pct,
        "full_model_key_coefficients": {
            k: v
            for k, v in fitted["weather_holiday_full"]["coefficients"].items()
            if k.startswith(
                ("weather_", "weekend_only_x_", "weekday_holiday_x_", "weekend_holiday_x_")
            )
        },
        "full_model_key_pct_effects": {
            k: round(float((np.exp(v) - 1.0) * 100.0), 2)
            for k, v in fitted["weather_holiday_full"]["coefficients"].items()
            if k.startswith(
                ("weather_", "weekend_only_x_", "weekday_holiday_x_", "weekend_holiday_x_")
            )
        },
    }
    return out, metrics


def summarize_contrast_and_anomalies(
    scored_df: pd.DataFrame,
    *,
    contrast_cases: Sequence[dict[str, str]] = CONTRAST_CASES,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compare baseline vs weather-adjusted rankings on contrast cases and open-day anomalies."""
    open_df = scored_df[scored_df["operating_status"] == "open"].copy()
    open_df["abs_base_z"] = open_df["baseline_residual_z"].abs()
    open_df["abs_full_z"] = open_df["residual_z"].abs()
    open_df["base_abs_rank"] = (
        open_df["abs_base_z"].rank(ascending=False, method="min").astype(int)
    )
    open_df["full_abs_rank"] = (
        open_df["abs_full_z"].rank(ascending=False, method="min").astype(int)
    )
    open_df["base_neg_rank"] = (
        open_df["baseline_residual_z"].rank(ascending=True, method="min").astype(int)
    )
    open_df["full_neg_rank"] = (
        open_df["residual_z"].rank(ascending=True, method="min").astype(int)
    )

    open_lookup = open_df.set_index(["store_id", "sales_date"])
    all_lookup = scored_df.set_index(["store_id", "sales_date"])

    contrast_results: list[dict[str, Any]] = []
    for case in contrast_cases:
        key = (case["store_id"], case["sales_date"])
        if key not in all_lookup.index:
            continue
        row = all_lookup.loc[key]
        in_open = key in open_lookup.index
        base_z = float(row["baseline_residual_z"])
        full_z = float(row["residual_z"])
        z_reduction_pct = (
            float((abs(base_z) - abs(full_z)) / abs(base_z) * 100.0)
            if abs(base_z) > 1e-9
            else 0.0
        )
        contrast_results.append(
            {
                **case,
                "store_name": str(row["store_name"]),
                "area_type": str(row["area_type"]),
                "station_name": str(row["station_name"]),
                "operating_status": str(row["operating_status"]),
                "closure_id": None if pd.isna(row["closure_id"]) else str(row["closure_id"]),
                "closure_type": None if pd.isna(row["closure_type"]) else str(row["closure_type"]),
                "is_holiday": bool(row["is_holiday"]),
                "precipitation_mm": (
                    None if pd.isna(row["precipitation_mm"]) else float(row["precipitation_mm"])
                ),
                "temp_max_c": None if pd.isna(row["temp_max_c"]) else float(row["temp_max_c"]),
                "sunshine_hours": (
                    None if pd.isna(row["sunshine_hours"]) else float(row["sunshine_hours"])
                ),
                "weather_day": None if pd.isna(row["weather_day"]) else str(row["weather_day"]),
                "actual_sales_jpy": int(row["actual_sales_jpy"]),
                "baseline_no_weather_jpy": float(row["baseline_no_weather_jpy"]),
                "baseline_residual_jpy": float(row["baseline_residual_jpy"]),
                "baseline_residual_z": base_z,
                "predicted_sales_jpy": float(row["predicted_sales_jpy"]),
                "residual_jpy": float(row["residual_jpy"]),
                "residual_z": full_z,
                "abs_z_reduction_pct": round(z_reduction_pct, 2),
                "weather_effect_jpy": float(row["weather_effect_jpy"]),
                "holiday_location_effect_jpy": float(row["holiday_location_effect_jpy"]),
                "open_day_base_abs_rank": (
                    int(open_lookup.loc[key, "base_abs_rank"]) if in_open else None
                ),
                "open_day_full_abs_rank": (
                    int(open_lookup.loc[key, "full_abs_rank"]) if in_open else None
                ),
                "open_day_base_neg_rank": (
                    int(open_lookup.loc[key, "base_neg_rank"]) if in_open else None
                ),
                "open_day_full_neg_rank": (
                    int(open_lookup.loc[key, "full_neg_rank"]) if in_open else None
                ),
            }
        )

    def _row_brief(r: pd.Series) -> dict[str, Any]:
        return {
            "store_id": str(r["store_id"]),
            "store_name": str(r["store_name"]),
            "sales_date": str(r["sales_date"]),
            "area_type": str(r["area_type"]),
            "is_holiday": bool(r["is_holiday"]),
            "precipitation_mm": (
                None if pd.isna(r["precipitation_mm"]) else float(r["precipitation_mm"])
            ),
            "temp_max_c": None if pd.isna(r["temp_max_c"]) else float(r["temp_max_c"]),
            "weather_day": None if pd.isna(r["weather_day"]) else str(r["weather_day"]),
            "actual_sales_jpy": int(r["actual_sales_jpy"]),
            "baseline_residual_jpy": float(r["baseline_residual_jpy"]),
            "baseline_residual_z": float(r["baseline_residual_z"]),
            "residual_jpy": float(r["residual_jpy"]),
            "residual_z": float(r["residual_z"]),
            "weather_effect_jpy": float(r["weather_effect_jpy"]),
            "holiday_location_effect_jpy": float(r["holiday_location_effect_jpy"]),
            "base_abs_rank": int(r["base_abs_rank"]),
            "full_abs_rank": int(r["full_abs_rank"]),
            "base_neg_rank": int(r["base_neg_rank"]),
            "full_neg_rank": int(r["full_neg_rank"]),
        }

    # False-positive reduction stats on open days (|z| >= 3.0 threshold)
    base_anom_mask = open_df["abs_base_z"] >= 3.0
    full_anom_mask = open_df["abs_full_z"] >= 3.0
    cleared_fp = open_df[base_anom_mask & (open_df["abs_full_z"] < 2.5)].copy()
    cleared_fp["z_shrink"] = cleared_fp["abs_base_z"] - cleared_fp["abs_full_z"]
    cleared_fp = cleared_fp.sort_values("z_shrink", ascending=False)

    newly_surfaced = open_df[(~base_anom_mask) & full_anom_mask].copy()
    newly_surfaced["z_gain"] = newly_surfaced["abs_full_z"] - newly_surfaced["abs_base_z"]
    newly_surfaced = newly_surfaced.sort_values("abs_full_z", ascending=False)

    top_neg_after = open_df.sort_values("residual_z", ascending=True).head(top_n)
    top_pos_after = open_df.sort_values("residual_z", ascending=False).head(top_n)

    # Rain false positives: severe baseline drops (z <= -2.0) cleared to normal (z > -1.5)
    rain_fp = open_df[
        (open_df["baseline_residual_z"] <= -2.0)
        & (open_df["residual_z"] > -1.5)
        & (open_df["precipitation_mm"].fillna(0.0) >= 10.0)
    ].copy()
    rain_fp["z_rebound"] = rain_fp["residual_z"] - rain_fp["baseline_residual_z"]
    rain_fp = rain_fp.sort_values("z_rebound", ascending=False)

    # Top-50 anomaly list turnover
    base_top50 = set(
        open_df.sort_values("abs_base_z", ascending=False).head(50)["store_sales_date_id"]
    )
    full_top50 = set(
        open_df.sort_values("abs_full_z", ascending=False).head(50)["store_sales_date_id"]
    )
    base_neg_top50_df = open_df.sort_values("baseline_residual_z", ascending=True).head(50)
    base_neg_top50 = set(base_neg_top50_df["store_sales_date_id"])
    full_neg_top50 = set(
        open_df.sort_values("residual_z", ascending=True).head(50)["store_sales_date_id"]
    )
    dropped_neg = base_neg_top50_df[
        ~base_neg_top50_df["store_sales_date_id"].isin(full_neg_top50)
    ].copy()
    d_rain = dropped_neg["precipitation_mm"].fillna(0.0) >= 10.0
    d_ext_temp = (dropped_neg["temp_max_c"].fillna(20.0) >= 33.0) | (
        dropped_neg["temp_max_c"].fillna(20.0) <= 5.0
    )
    d_hol_or_off_wknd = dropped_neg["is_holiday"].astype(bool) | (
        (dropped_neg["area_type"] == "オフィス街") & dropped_neg["is_weekend"].astype(bool)
    )

    return {
        "contrast_cases": contrast_results,
        "anomaly_shift_counts": {
            "open_days_total": int(len(open_df)),
            "baseline_abs_z_ge_3": int(base_anom_mask.sum()),
            "full_abs_z_ge_3": int(full_anom_mask.sum()),
            "cleared_false_positives_z3_to_lt2_5": int(len(cleared_fp)),
            "cleared_rain_neg_false_positives_z_le_m2_to_gt_m1_5": int(len(rain_fp)),
            "newly_surfaced_abs_z_ge_3": int(len(newly_surfaced)),
            "top50_overlap_count": int(len(base_top50 & full_top50)),
            "top50_replaced_count": int(50 - len(base_top50 & full_top50)),
            "neg_top50_overlap_count": int(len(base_neg_top50 & full_neg_top50)),
            "neg_top50_replaced_count": int(len(dropped_neg)),
        },
        "neg_top50_dropped_breakdown": {
            "total_dropped": int(len(dropped_neg)),
            "with_rain_ge_10mm": int(d_rain.sum()),
            "with_extreme_temp_ge_33c_or_le_5c": int(d_ext_temp.sum()),
            "with_holiday_or_office_weekend": int(d_hol_or_off_wknd.sum()),
            "with_any_weather_or_calendar_signal": int(
                (d_rain | d_ext_temp | d_hol_or_off_wknd).sum()
            ),
            "without_rain_ge_10mm_and_non_holiday": int(
                ((~d_rain) & (~dropped_neg["is_holiday"].astype(bool))).sum()
            ),
            "still_residual_z_le_m2": int((dropped_neg["residual_z"] <= -2.0).sum()),
            "rebounded_to_gt_m1_5": int((dropped_neg["residual_z"] > -1.5).sum()),
        },
        "top_cleared_false_positives": [
            _row_brief(r) for _, r in cleared_fp.head(top_n).iterrows()
        ],
        "top_cleared_rain_false_positives": [
            _row_brief(r) for _, r in rain_fp.head(top_n).iterrows()
        ],
        "top_newly_surfaced_anomalies": [
            _row_brief(r) for _, r in newly_surfaced.head(top_n).iterrows()
        ],
        "top_negative_residuals_after": [
            _row_brief(r) for _, r in top_neg_after.iterrows()
        ],
        "top_positive_residuals_after": [
            _row_brief(r) for _, r in top_pos_after.iterrows()
        ],
    }


def run_weather_residual_pipeline(
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    cache_dir: Path = DEFAULT_JMA_CACHE_DIR,
    jma_parquet: Path = DEFAULT_JMA_PARQUET,
    output_parquet: Path = DEFAULT_RESIDUAL_PARQUET,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    start_ym: str = DEFAULT_START_YM,
    end_ym: str = DEFAULT_END_YM,
    offline_jma: bool = False,
    allow_partial_weather: bool = False,
    sleep_seconds: float = 0.35,
) -> dict[str, Any]:
    """End-to-end reproducible runner for JMA fetch, weather residual model, and e-Stat audit."""
    data_root = Path(data_root)
    if not (data_root / "01_retail_ec/stores.csv").exists():
        ensure_dataset()

    weather_df, fetch_report = load_or_fetch_jma_observations(
        data_root=data_root,
        start_ym=start_ym,
        end_ym=end_ym,
        cache_dir=cache_dir,
        output_parquet=jma_parquet,
        offline=offline_jma,
        strict=not allow_partial_weather,
        sleep_seconds=sleep_seconds,
    )
    weather_quality_warning: str | None = None
    if fetch_report.failures or fetch_report.missing_offline > 0:
        weather_quality_warning = (
            f"PARTIAL WEATHER DATA (--allow-partial-weather): "
            f"failures={len(fetch_report.failures)}, missing_offline={fetch_report.missing_offline}"
        )

    stores_df = pd.read_csv(data_root / "01_retail_ec/stores.csv")
    calendar_df = pd.read_csv(data_root / "00_common/calendar.csv")
    closures_df = pd.read_csv(data_root / "01_retail_ec/store_closures.csv")
    orders_df = pd.concat(
        [
            pd.read_csv(p, low_memory=False)
            for p in sorted((data_root / "01_retail_ec/orders").glob("*.csv"))
        ],
        ignore_index=True,
    )

    panel_df = build_store_day_panel(
        orders_df=orders_df,
        stores_df=stores_df,
        calendar_df=calendar_df,
        closures_df=closures_df,
        weather_df=weather_df,
        start_date=f"{start_ym}-01",
        end_date=pd.Period(end_ym, freq="M").end_time.strftime("%Y-%m-%d"),
    )

    scored_df, model_metrics = fit_and_score_weather_residual(panel_df)
    anomaly_summary = summarize_contrast_and_anomalies(scored_df)

    # e-Stat RF-2 leakage audit across the same calendar range
    cal_dates = (
        calendar_df[
            (calendar_df["date"] >= f"{start_ym}-01")
            & (calendar_df["date"] <= pd.Period(end_ym, freq="M").end_time.strftime("%Y-%m-%d"))
        ]["date"]
        .astype(str)
        .tolist()
    )
    estat_audit = audit_estat_leakage(cal_dates)

    output_parquet = Path(output_parquet)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(output_parquet, index=False)

    summary_payload: dict[str, Any] = {
        "period": {"start_ym": start_ym, "end_ym": end_ym},
        "jma_fetch_report": fetch_report.to_dict(),
        "weather_quality_warning": weather_quality_warning,
        "jma_source_attribution": JMA_SOURCE_ATTRIBUTION,
        "model_metrics": model_metrics,
        "anomaly_summary": anomaly_summary,
        "estat_leakage_audit": estat_audit,
        "artifacts": {
            "jma_daily_observations_parquet": str(jma_parquet),
            "fact_weather_sales_residual_parquet": str(output_parquet),
            "summary_json": str(summary_json),
        },
    }

    summary_json = Path(summary_json)
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run JMA 14-station weather-adjusted sales residual model and Gate G1 audit."
    )
    parser.add_argument("--start-ym", default=DEFAULT_START_YM)
    parser.add_argument("--end-ym", default=DEFAULT_END_YM)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_JMA_CACHE_DIR)
    parser.add_argument("--jma-parquet", type=Path, default=DEFAULT_JMA_PARQUET)
    parser.add_argument("--output-parquet", type=Path, default=DEFAULT_RESIDUAL_PARQUET)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--offline-jma", action="store_true", help="Use cached JMA HTML only")
    parser.add_argument(
        "--allow-partial-weather",
        action="store_true",
        help="Continue with explicit quality warning even if JMA station-months are missing/failed",
    )
    parser.add_argument("--sleep", type=float, default=0.35)
    args = parser.parse_args()

    res = run_weather_residual_pipeline(
        cache_dir=args.cache_dir,
        jma_parquet=args.jma_parquet,
        output_parquet=args.output_parquet,
        summary_json=args.summary_json,
        start_ym=args.start_ym,
        end_ym=args.end_ym,
        offline_jma=args.offline_jma,
        allow_partial_weather=args.allow_partial_weather,
        sleep_seconds=args.sleep,
    )
    if res.get("weather_quality_warning"):
        print(f"WARNING: {res['weather_quality_warning']}")
    mm = res["model_metrics"]
    b_cv = mm["models"]["baseline_no_weather"]["cv"]
    c_cv = mm["models"]["calendar_location"]["cv"]
    f_cv = mm["models"]["weather_holiday_full"]["cv"]
    imp = mm["improvement_vs_baseline"]
    print(
        f"JMA: stations={res['jma_fetch_report']['stations_count']} "
        f"rows={res['jma_fetch_report']['row_count']} "
        f"failures={res['jma_fetch_report']['failure_count']}"
    )
    print(
        f"Store-days: total={mm['n_total_store_days']} open={mm['n_open_store_days']} "
        f"shortened={mm['n_shortened_store_days']} "
        f"full_closure={mm['n_full_day_closure_store_days']}"
    )
    print(f"CV Baseline (store+wday+month):   RMSE={b_cv['rmse']:.1f} JPY  R2={b_cv['r2']:.4f}")
    print(f"CV +Holiday/Weekend x Location:   RMSE={c_cv['rmse']:.1f} JPY  R2={c_cv['r2']:.4f}")
    print(f"CV +Weather Full Model:           RMSE={f_cv['rmse']:.1f} JPY  R2={f_cv['r2']:.4f}")
    print(
        f"Improvement vs Baseline: RMSE {imp['cv_rmse_delta_jpy']:+.1f} JPY "
        f"({imp['cv_rmse_reduction_pct']:+.2f}%), R2 {imp['cv_r2_gain']:+.4f}"
    )
    print(f"Saved: {args.output_parquet} & {args.summary_json}")


if __name__ == "__main__":
    main()
