"""Tests for pure-NumPy weather-adjusted sales residual model and Gold schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.pipeline.weather_residual import (
    GOLD_RESIDUAL_COLUMNS,
    _predict_jpy_from_log,
    build_store_day_panel,
    fit_and_score_weather_residual,
    fit_ridge_numpy,
    validate_gold_schema,
)


def _make_synthetic_dataset() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Build a deterministic 2-store x 90-day synthetic dataset with known effects."""
    dates = pd.date_range("2025-01-01", periods=90, freq="D")
    holidays = {
        "2025-01-13",
        "2025-02-11",
        "2025-02-24",
        "2025-03-20",
        "2025-01-27",
        "2025-03-03",
    }
    calendar_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "year": dates.year,
            "month": dates.month,
            "day": dates.day,
            "year_month": dates.strftime("%Y-%m"),
            "weekday_num": dates.weekday + 1,
            "is_weekend": dates.weekday >= 5,
            "is_holiday": [d.strftime("%Y-%m-%d") in holidays for d in dates],
            "holiday_name": [
                "祝日" if d.strftime("%Y-%m-%d") in holidays else "" for d in dates
            ],
        }
    )

    stores_df = pd.DataFrame(
        [
            {
                "store_id": "S05",
                "store_name": "丸の内店",
                "store_type": "直営店",
                "area_type": "オフィス街",
                "open_date": "2015-09-01",
                "close_date": "",
                "jma_station_name": "東京",
                "jma_prec_no": 44,
                "jma_block_no": 47662,
            },
            {
                "store_id": "S10",
                "store_name": "京都四条店",
                "store_type": "直営店",
                "area_type": "観光地",
                "open_date": "2015-04-01",
                "close_date": "",
                "jma_station_name": "京都",
                "jma_prec_no": 61,
                "jma_block_no": 47759,
            },
            {
                "store_id": "S12",
                "store_name": "心斎橋店",
                "store_type": "直営店",
                "area_type": "繁華街",
                "open_date": "2017-07-01",
                "close_date": "2025-01-20",
                "jma_station_name": "大阪",
                "jma_prec_no": 62,
                "jma_block_no": 47772,
            },
            {
                "store_id": "W01",
                "store_name": "オンラインストア",
                "store_type": "EC",
                "area_type": "EC",
                "open_date": "2016-01-15",
                "close_date": "",
                "jma_station_name": None,
                "jma_prec_no": None,
                "jma_block_no": None,
            },
        ]
    )

    closures_df = pd.DataFrame(
        [
            {
                "closure_id": "CL_RENOV",
                "store_id": "S05",
                "date": "2025-02-08",
                "closure_type": "改装休業",
                "reason": "店内改装工事",
            },
            {
                "closure_id": "CL_SHORT",
                "store_id": "S10",
                "date": "2025-03-10",
                "closure_type": "短縮営業",
                "reason": "大雨のため 16 時で閉店",
            },
        ]
    )

    rng = np.random.default_rng(42)
    weather_rows = []
    heavy_rain_dates = {"2025-01-18", "2025-02-02", "2025-02-19", "2025-03-05", "2025-03-10"}
    for prec, block, st_name in [(44, 47662, "東京"), (61, 47759, "京都"), (62, 47772, "大阪")]:
        for d_str in calendar_df["date"]:
            is_rain = d_str in heavy_rain_dates
            precip = 65.0 if is_rain else float(rng.choice([0.0, 0.0, 0.0, 2.0]))
            tmax = 12.0 if d_str < "2025-02-15" else 18.0
            sun = 0.0 if is_rain else 7.5
            weather_rows.append(
                {
                    "jma_prec_no": prec,
                    "jma_block_no": block,
                    "station_name": st_name,
                    "obs_date": d_str,
                    "precipitation_mm": precip,
                    "temp_mean_c": tmax - 4.0,
                    "temp_max_c": tmax,
                    "temp_min_c": tmax - 8.0,
                    "sunshine_hours": sun,
                    "weather_day": "大雨" if is_rain else "快晴",
                    "weather_night": "雨" if is_rain else "晴",
                }
            )
    weather_df = pd.DataFrame(weather_rows)

    orders_rows = []
    order_seq = 0
    for _, st in stores_df[stores_df["store_type"] == "直営店"].iterrows():
        sid = st["store_id"]
        area = st["area_type"]
        close_dt = st["close_date"]
        w_sub = weather_df[
            (weather_df["jma_prec_no"] == st["jma_prec_no"])
            & (weather_df["jma_block_no"] == st["jma_block_no"])
        ].set_index("obs_date")

        for _, crow in calendar_df.iterrows():
            d_str = crow["date"]
            if close_dt and d_str > close_dt:
                continue
            if sid == "S05" and d_str == "2025-02-08":
                # Full-day renovation closure: zero POS orders on sunny day
                continue

            base = 50000.0 if sid == "S05" else (60000.0 if sid == "S10" else 40000.0)
            mult = 1.0
            if area == "オフィス街":
                if crow["is_weekend"] or crow["is_holiday"]:
                    mult *= 0.50
            elif area == "観光地":
                if crow["is_weekend"] and crow["is_holiday"]:
                    mult *= 1.45
                elif crow["is_holiday"]:
                    mult *= 1.40
                elif crow["is_weekend"]:
                    mult *= 1.30

            w = w_sub.loc[d_str]
            rain_mult = 0.55 if w["precipitation_mm"] >= 20 else 1.0
            sun_mult = 1.0 + 0.01 * w["sunshine_hours"]
            noise = float(rng.normal(0.0, 800.0))

            # Genuine non-weather anomaly on S10 2025-02-15 (sunny day, unexplained drop)
            anomaly = -30000.0 if (sid == "S10" and d_str == "2025-02-15") else 0.0
            # Shortened hours drop
            shortened_drop = -18000.0 if (sid == "S10" and d_str == "2025-03-10") else 0.0

            raw_sales = base * mult * rain_mult * sun_mult + noise + anomaly + shortened_drop
            sales = max(1000, round(raw_sales))
            order_seq += 1
            orders_rows.append(
                {
                    "order_id": f"{sid}-{order_seq:06d}",
                    "order_datetime": f"{d_str} 12:00:00",
                    "channel": "店舗",
                    "store_id": sid,
                    "order_status": "完了",
                    "total_incl_tax": sales,
                }
            )
    orders_df = pd.DataFrame(orders_rows)
    return orders_df, stores_df, calendar_df, closures_df, weather_df


def test_fit_ridge_numpy_recovers_exact_ols_and_handles_collinearity() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 3))
    true_intercept = 1000.0
    true_coef = np.array([250.0, -120.0, 50.0])
    y = true_intercept + X @ true_coef

    intercept, coef = fit_ridge_numpy(X, y, alpha=0.0)
    assert intercept == pytest.approx(true_intercept, abs=1e-6)
    np.testing.assert_allclose(coef, true_coef, atol=1e-6)

    # Exact collinearity: column 3 == column 0
    X_collinear = np.column_stack([X, X[:, 0]])
    intercept_r, coef_r = fit_ridge_numpy(X_collinear, y, alpha=1.0)
    assert np.isfinite(intercept_r)
    assert np.all(np.isfinite(coef_r))
    # Deterministic on repeated calls
    intercept_r2, coef_r2 = fit_ridge_numpy(X_collinear, y, alpha=1.0)
    assert intercept_r == intercept_r2
    np.testing.assert_array_equal(coef_r, coef_r2)


def test_build_store_day_panel_respects_lifecycle_and_closure_types() -> None:
    orders_df, stores_df, calendar_df, closures_df, weather_df = _make_synthetic_dataset()
    panel = build_store_day_panel(orders_df, stores_df, calendar_df, closures_df, weather_df)

    # EC store excluded; S12 excluded after close_date 2025-01-20
    assert "W01" not in set(panel["store_id"])
    assert panel.loc[panel["store_id"] == "S12", "sales_date"].max() == "2025-01-20"
    assert len(panel.loc[panel["store_id"] == "S12"]) == 20

    # Closure classifications separated properly
    renov = panel[(panel["store_id"] == "S05") & (panel["sales_date"] == "2025-02-08")].iloc[0]
    assert renov["operating_status"] == "full_day_closure"
    assert bool(renov["is_full_day_closure"]) is True
    assert renov["actual_sales_jpy"] == 0

    shortened = panel[(panel["store_id"] == "S10") & (panel["sales_date"] == "2025-03-10")].iloc[0]
    assert shortened["operating_status"] == "shortened_hours"
    assert bool(shortened["is_full_day_closure"]) is False


def test_weather_residual_shrinks_rain_and_holiday_false_positives_and_surfaces_anomaly() -> None:
    orders_df, stores_df, calendar_df, closures_df, weather_df = _make_synthetic_dataset()
    panel = build_store_day_panel(orders_df, stores_df, calendar_df, closures_df, weather_df)
    scored, metrics = fit_and_score_weather_residual(panel, n_splits=5)

    assert tuple(scored.columns) == GOLD_RESIDUAL_COLUMNS
    validate_gold_schema(scored, GOLD_RESIDUAL_COLUMNS, primary_key="store_sales_date_id")

    # Weather + holiday x location model clearly beats baseline on CV RMSE and R^2
    base_cv = metrics["models"]["baseline_no_weather"]["cv"]
    full_cv = metrics["models"]["weather_holiday_full"]["cv"]
    assert full_cv["rmse"] < base_cv["rmse"] * 0.5
    assert full_cv["r2"] > base_cv["r2"] + 0.3

    # Heavy rain day (S10 2025-02-02) residual shrinks sharply after weather adjustment
    rain_mask = (scored["store_id"] == "S10") & (scored["sales_date"] == "2025-02-02")
    rain_row = scored[rain_mask].iloc[0]
    assert rain_row["weather_effect_jpy"] < -15000.0
    assert abs(rain_row["residual_jpy"]) < abs(rain_row["baseline_residual_jpy"]) * 0.3

    # Office holiday drop (S05 2025-02-11) residual shrinks sharply after holiday x location
    hol_row = scored[(scored["store_id"] == "S05") & (scored["sales_date"] == "2025-02-11")].iloc[0]
    assert hol_row["holiday_location_effect_jpy"] < -15000.0
    assert abs(hol_row["residual_jpy"]) < abs(hol_row["baseline_residual_jpy"]) * 0.3

    # Genuine non-weather anomaly (S10 2025-02-15) stands out as #1 negative residual on open days
    open_days = scored[scored["operating_status"] == "open"].sort_values("residual_z")
    worst = open_days.iloc[0]
    assert worst["store_id"] == "S10"
    assert worst["sales_date"] == "2025-02-15"
    assert worst["residual_z"] < -5.0

    # Sunny renovation day stays isolated as full_day_closure
    renov = scored[(scored["store_id"] == "S05") & (scored["sales_date"] == "2025-02-08")].iloc[0]
    assert bool(renov["is_full_day_closure"]) is True
    assert renov["weather_effect_jpy"] > -2000.0


def test_weather_residual_handles_missing_weather_without_nan_predictions() -> None:
    orders_df, stores_df, calendar_df, closures_df, weather_df = _make_synthetic_dataset()
    weather_with_nulls = weather_df.copy()
    mask = (weather_with_nulls["jma_block_no"] == 47759) & (
        weather_with_nulls["obs_date"] == "2025-02-20"
    )
    weather_with_nulls.loc[mask, ["precipitation_mm", "temp_max_c", "sunshine_hours"]] = np.nan

    panel = build_store_day_panel(
        orders_df, stores_df, calendar_df, closures_df, weather_with_nulls
    )
    scored, _ = fit_and_score_weather_residual(panel, n_splits=5)

    target = scored[(scored["store_id"] == "S10") & (scored["sales_date"] == "2025-02-20")].iloc[0]
    assert bool(target["weather_missing_flag"]) is True
    # Raw observed NaNs must NOT be mutated by internal imputation
    assert pd.isna(target["precipitation_mm"])
    assert pd.isna(target["temp_max_c"])
    assert pd.isna(target["sunshine_hours"])
    assert np.isfinite(target["predicted_sales_jpy"])
    assert np.isfinite(target["residual_jpy"])
    assert np.isfinite(target["residual_z"])
    assert scored["predicted_sales_jpy"].notna().all()


def test_weather_residual_does_not_double_count_weekend_holiday_and_stays_nonnegative() -> None:
    orders_df, stores_df, calendar_df, closures_df, weather_df = _make_synthetic_dataset()
    # Mark two Saturdays as holidays too (mirroring May 3 / May 4 overlapping weekends)
    cal2 = calendar_df.copy()
    cal2.loc[cal2["date"].isin(["2025-01-11", "2025-02-01"]), "is_holiday"] = True
    panel = build_store_day_panel(orders_df, stores_df, cal2, closures_df, weather_df)
    scored, metrics = fit_and_score_weather_residual(panel, n_splits=5)

    assert (scored["predicted_sales_jpy"] >= 0.0).all()
    assert (scored["baseline_no_weather_jpy"] >= 0.0).all()
    coefs = metrics["full_model_key_coefficients"]
    # Orthogonal weekend/holiday interaction terms must exist instead of double-counted sum
    assert any(k.startswith("weekend_only_x_") for k in coefs)
    assert any(k.startswith("weekday_holiday_x_") for k in coefs)
    assert any(k.startswith("weekend_holiday_x_") for k in coefs)

    # Identifiable composite location x day-type contrasts & forward validation metrics
    comp = metrics["composite_location_day_effects_pct"]
    assert comp["オフィス街"]["weekday_holiday_vs_weekday_pct"] < -20.0
    assert comp["観光地"]["weekday_holiday_vs_weekday_pct"] > 15.0
    assert "forward_walk" in metrics["models"]["weather_holiday_full"]
    assert np.isfinite(metrics["models"]["weather_holiday_full"]["forward_walk"]["rmse"])


def test_predict_jpy_from_log_uses_exact_duan_smearing_inverse() -> None:
    X = np.zeros((1, 1), dtype=np.float64)
    coef = np.zeros(1, dtype=np.float64)
    # log1p(y) = 0 -> E[y] = exp(0) * smearing - 1 = 0.25 (NOT expm1(0) * smearing = 0.0)
    pred = _predict_jpy_from_log(X, intercept=0.0, coef=coef, smearing=1.25)
    assert pred[0] == pytest.approx(0.25, abs=1e-9)


def test_validate_gold_schema_rejects_bad_column_names_duplicate_float_pk_and_late_object() -> None:
    good = pd.DataFrame({"pk_id": ["a", "b"], "sales_jpy": [100, 200]})
    validate_gold_schema(good, ("pk_id", "sales_jpy"), primary_key="pk_id")

    bad_name = pd.DataFrame({"PkId": ["a"], "sales_jpy": [100]})
    with pytest.raises(ValueError, match="snake_case"):
        validate_gold_schema(bad_name, ("PkId", "sales_jpy"), primary_key="PkId")

    dup_pk = pd.DataFrame({"pk_id": ["a", "a"], "sales_jpy": [100, 200]})
    with pytest.raises(ValueError, match="unique"):
        validate_gold_schema(dup_pk, ("pk_id", "sales_jpy"), primary_key="pk_id")

    float_pk = pd.DataFrame({"pk_id": [1.0, 2.0], "sales_jpy": [100, 200]})
    with pytest.raises(ValueError, match="string or integer"):
        validate_gold_schema(float_pk, ("pk_id", "sales_jpy"), primary_key="pk_id")

    # Non-primitive value after row 200 must still be caught
    vals: list[object] = ["ok"] * 250 + [["bad_list"]]
    late_bad = pd.DataFrame({"pk_id": [f"id_{i}" for i in range(251)], "note": vals})
    with pytest.raises(ValueError, match="non-primitive"):
        validate_gold_schema(late_bad, ("pk_id", "note"), primary_key="pk_id")


def test_pipeline_stops_by_default_when_offline_jma_cache_is_missing(tmp_path: Path) -> None:
    from scripts.pipeline.weather_residual import run_weather_residual_pipeline

    empty_cache = tmp_path / "empty_jma_cache"
    empty_cache.mkdir()
    with pytest.raises(RuntimeError, match="missing"):
        run_weather_residual_pipeline(
            cache_dir=empty_cache,
            jma_parquet=tmp_path / "jma.parquet",
            output_parquet=tmp_path / "res.parquet",
            summary_json=tmp_path / "summary.json",
            start_ym="2024-11",
            end_ym="2024-11",
            offline_jma=True,
        )
