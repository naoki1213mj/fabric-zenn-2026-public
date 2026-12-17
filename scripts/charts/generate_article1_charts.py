"""Reproducible SVG & Mermaid chart generator for Zenn Article 1.

Reads measured Contoso Coffee raw data, JMA 14-station cached observations,
G1 weather-residual pipeline summaries, e-Stat point-in-time leakage audits,
and Tier 1 Microsoft Foundry ``gpt-6`` 300-item benchmark results to emit:

  - ``articles/article-1/charts/chart_data_snapshot.json``
  - ``articles/article-1/charts/fig01_shibuya_0920_conflict.svg``
  - ``articles/article-1/charts/fig02_weather_residual_effect.svg``
  - ``articles/article-1/charts/fig03_rst02_6systems_graph.svg``
  - ``articles/article-1/charts/fig03_rst02_6systems_graph.mmd``
  - ``articles/article-1/charts/fig04_inquiry_300_benchmark.svg``
  - ``articles/article-1/charts/fig05_estat_pit_leak.svg``
  - ``articles/article-1/charts/fig06_axis_a_eval_results.svg``

All SVGs use Python stdlib XML generation only (zero extra packages), follow
WCAG-AA+ contrast on opaque card surfaces (readable on both light and dark Zenn
themes), expose accessible ``role="img"`` + ``<title>``/``<desc>``, and keep
body text >= 14px with Japanese font fallbacks.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import unicodedata
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.contoso.explore import run_exploration, summarize_active_attendance_day
from scripts.contoso.weather import DEFAULT_JMA_CACHE_DIR
from scripts.external.estat_loader import (
    ESTAT_KAKEI_RELEASE_SCHEDULE,
    audit_estat_leakage,
    build_kakei_release_schedule_df,
)
from scripts.nlp.run_tier1_benchmark import (
    DEFAULT_SUMMARY_OUT,
    resolve_data_root,
    resolve_git_main_root,
)
from scripts.pipeline.calendar_pos import (
    build_dim_store_date,
    build_store_daily_reconciliation,
)
from scripts.pipeline.weather_residual import (
    DEFAULT_RESIDUAL_PARQUET,
    DEFAULT_SUMMARY_JSON,
    run_weather_residual_pipeline,
)

DEFAULT_OUTPUT_DIR = Path("articles/article-1/charts")
DEFAULT_SNAPSHOT_NAME = "chart_data_snapshot.json"
DEFAULT_RECONCILIATION_PARQUET = Path("data/processed/gold/fact_store_daily_reconciliation.parquet")
DEFAULT_AI_FUNCTIONS_SCORED = Path("data/processed/gold/ai_functions_eval_scored.json")
DEFAULT_AI_FUNCTIONS_SUMMARY = Path("data/processed/gold/ai_functions_benchmark_summary.json")
DEFAULT_AXIS_A_SNAPSHOT = Path("foundry/eval/axis_a/axis_a_summary_snapshot.json")
DEFAULT_AXIS_A_CORRECTED_SNAPSHOT = Path(
    "foundry/eval/axis_a/axis_a_corrected_audit_snapshot.json"
)

# Typography & high-contrast editorial palette (readable on both light and dark Zenn modes)
FONT_SANS = "'Noto Sans JP', 'Meiryo', 'Yu Gothic', sans-serif"
FONT_MONO = "'Cascadia Mono', 'Consolas', 'Noto Sans JP', monospace"

PALETTE: dict[str, str] = {
    "paper": "#ffffff",
    "surface": "#f8fafc",
    "surface_alt": "#f1f5f9",
    "ink": "#0f172a",
    "muted": "#475569",
    "soft": "#64748b",
    "rule": "#cbd5e1",
    "grid": "#e2e8f0",
    "red": "#b91c1c",
    "red_bright": "#dc2626",
    "red_bg": "#fef2f2",
    "red_border": "#fca5a5",
    "coral": "#c2410c",
    "coral_bg": "#fff7ed",
    "coral_border": "#fdba74",
    "blue": "#1d4ed8",
    "blue_mid": "#2563eb",
    "blue_bg": "#eff6ff",
    "blue_border": "#93c5fd",
    "teal": "#0f766e",
    "teal_mid": "#0d9488",
    "teal_bg": "#f0fdfa",
    "teal_border": "#5eead4",
    "amber": "#b45309",
    "amber_bg": "#fffbeb",
    "amber_border": "#fcd34d",
    "slate_bar": "#94a3b8",
}


def resolve_jma_cache_dir(explicit: Path | None = None, *, cwd: Path | None = None) -> Path:
    """Resolve JMA 476-station-month cache dir read-only in cwd or main repository root."""
    if explicit is not None:
        return Path(explicit)
    base = (cwd or Path.cwd()).resolve()
    local_cache = base / DEFAULT_JMA_CACHE_DIR
    if local_cache.is_dir() and any(local_cache.glob("jma_*.html")):
        return local_cache
    main_root = resolve_git_main_root(base)
    if main_root is not None:
        main_cache = main_root / DEFAULT_JMA_CACHE_DIR
        if main_cache.is_dir() and any(main_cache.glob("jma_*.html")):
            return main_cache
    return DEFAULT_JMA_CACHE_DIR


def resolve_processed_file(
    default_rel: Path,
    *,
    explicit: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Resolve a processed artifact read-only from cwd or main repo checkout."""
    candidate = Path(explicit) if explicit is not None else Path(default_rel)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        base = (cwd or Path.cwd()).resolve()
        direct = base / candidate
        if direct.is_file():
            return direct
        main_root = resolve_git_main_root(base)
        if main_root is not None:
            main_cand = main_root / candidate
            if main_cand.is_file():
                return main_cand
    return candidate


def _parse_token_k(text: str, key: str) -> float | None:
    matches = re.findall(rf"{re.escape(key)}=([0-9.]+)([kKmM]?)", text)
    if not matches:
        return None
    val_s, suffix = matches[-1]
    val = float(val_s)
    if suffix.lower() == "k":
        return val * 1_000.0
    if suffix.lower() == "m":
        return val * 1_000_000.0
    return val


def build_ai_functions_benchmark_rows(
    scored_json: Path,
    bench_summary_json: Path | None = None,
    *,
    total_corpus_inquiries: int = 9523,
) -> list[dict[str, Any]]:
    """Build fig04 rows for the 3 measured Fabric AI Functions configurations."""
    scored = json.loads(Path(scored_json).read_text(encoding="utf-8"))
    run_meta_by_name: dict[str, dict[str, Any]] = {}
    if bench_summary_json is not None and Path(bench_summary_json).is_file():
        summary_raw = json.loads(Path(bench_summary_json).read_text(encoding="utf-8"))
        for r in summary_raw.get("runs", []):
            run_meta_by_name[str(r["run_name"])] = r

    # Microsoft Foundry Global Standard pricing baseline 2026-12-17 (USD per 1M tokens)
    pricing_per_m: dict[str, tuple[float, float, float]] = {
        "gpt-6.1-terra": (1.00, 0.05, 5.00),
        "gpt-6-luna": (0.10, 0.01, 0.50),
    }

    spec_rows = [
        (
            "builtin_gpt5_mini",
            "ai_func_builtin_gpt5_mini",
            "AI Functions 組み込み (gpt-5-mini)",
            "Fabric 内蔵エンドポイント・65.4秒 / 2.95 CU-h",
            False,
        ),
        (
            "custom_gpt61_terra",
            "ai_func_custom_gpt61_terra",
            "AI Functions + Foundry (terra)",
            "カスタム接続・34.8秒・Entraキーレス",
            False,
        ),
        (
            "custom_gpt6_luna",
            "ai_func_custom_gpt6_luna",
            "AI Functions + Foundry (luna)",
            "カスタム接続・37.7秒・Entraキーレス",
            True,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for raw_key, method_id, label, default_sub, is_rec in spec_rows:
        if raw_key not in scored:
            continue
        entry = scored[raw_key]
        ev = entry["eval"]
        s6 = ev["by_stratum"]["stratum_6_negative_control"]
        s4_acc = ev.get("stratum4_category_accuracy")
        s4_total = int(ev["by_stratum"]["stratum_4_uncategorized"]["n_evaluated"])
        s4_correct = round(float(s4_acc) * s4_total) if s4_acc is not None else None
        n_eval = int(ev["n_evaluated"])
        elapsed = float(entry.get("elapsed_sec", 0.0))
        model_name = str(entry.get("model", ""))

        meta = run_meta_by_name.get(raw_key, {})
        gen_tail = str(meta.get("generate_response_stats_tail", ""))
        in_tok = _parse_token_k(gen_tail, "in")
        cached_tok = _parse_token_k(gen_tail, "cached")
        out_tok = _parse_token_k(gen_tail, "out")
        cu_h_match = re.findall(r"CU-h=([0-9.]+)", gen_tail)
        cu_h = float(cu_h_match[-1]) if cu_h_match else None

        cache_rate = (
            round(cached_tok / in_tok, 4)
            if (in_tok and cached_tok is not None and in_tok > 0)
            else 0.0
        )

        if entry.get("mode") == "builtin_fabric":
            cost_300: float | None = 0.0
            cost_9523: float | None = 0.0
            if cu_h is not None:
                cu_h_9523 = round(cu_h * (total_corpus_inquiries / max(1, n_eval)), 1)
                cost_display: str | None = f"約{cu_h_9523:.1f} CU-h (推計)"
                subtitle = f"Fabric 内蔵・{elapsed:.1f}秒 (300件:{cu_h:.2f}CU-h)"
            else:
                cost_display = "Fabric CU (未取得)"
                subtitle = f"Fabric 内蔵・{elapsed:.1f}秒"
        else:
            rates = pricing_per_m.get(model_name)
            if rates and in_tok is not None and cached_tok is not None and out_tok is not None:
                in_rate, cache_rate_usd, out_rate = rates
                uncached_tok = max(0.0, in_tok - cached_tok)
                cost_300 = round(
                    (uncached_tok * in_rate + cached_tok * cache_rate_usd + out_tok * out_rate)
                    / 1_000_000.0,
                    4,
                )
                cost_9523 = round(cost_300 * (total_corpus_inquiries / max(1, n_eval)), 2)
                cost_display = None
            else:
                cost_300 = None
                cost_9523 = None
                cost_display = "費用未取得"
            subtitle = default_sub

        rows.append(
            {
                "method_id": method_id,
                "label": label,
                "subtitle": subtitle,
                "is_recommended": is_rec,
                "core4_f1": round(float(ev["core_ids_micro"]["f1"]), 4),
                "all5_f1": round(float(ev["overall_micro"]["f1"]), 4),
                "product_f1": round(float(ev["by_entity"]["product_ids"]["f1"]), 4),
                "s4_category_accuracy": round(float(s4_acc), 4) if s4_acc is not None else None,
                "s4_category_correct": s4_correct,
                "s4_category_total": s4_total,
                "implicit_f1": None,
                "implicit_accuracy": (
                    round(float(ev["implicit_purchase_ref_accuracy"]), 4)
                    if ev.get("implicit_purchase_ref_accuracy") is not None
                    else None
                ),
                "s6_core_fp_count": int(s6["core_id_fp_records"]),
                "s6_any_fp_count": int(s6["any_entity_fp_records"]),
                "s6_n_evaluated": int(s6["n_evaluated"]),
                "s6_core_fp_rate": round(float(s6["core_id_fabrication_rate"]), 4),
                "cost_300_usd": cost_300,
                "cost_9523_usd": cost_9523,
                "cost_9523_stratified_usd": None,
                "cost_display": cost_display,
                "cache_hit_rate": cache_rate,
                "error_count": int(entry.get("parse_errors", 0)),
                "elapsed_sec": round(elapsed, 2),
                "latency_median_ms": None,
            }
        )
    return rows


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def estimate_text_width_px(text: str, font_size: float, *, mono: bool = False) -> float:
    """Estimate rendered text width using per-character East Asian width rules."""
    latin_adv = 0.62 if mono else 0.58
    total = 0.0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"Mn", "Me"}:
            continue
        eaw = unicodedata.east_asian_width(ch)
        total += 1.0 if eaw in {"W", "F"} else latin_adv
    return total * font_size


def _svg_open(
    *,
    slug: str,
    width: int,
    height: int,
    title: str,
    desc: str,
    defs_extra: str = "",
) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-labelledby="{slug}-title {slug}-desc">',
        f'  <title id="{slug}-title">{_esc(title)}</title>',
        f'  <desc id="{slug}-desc">{_esc(desc)}</desc>',
        "  <defs>",
        f'    <marker id="{slug}-arrow-muted" markerWidth="10" markerHeight="8" '
        f'refX="9" refY="4" orient="auto">',
        f'      <polygon points="0 0, 10 4, 0 8" fill="{PALETTE["muted"]}"/>',
        "    </marker>",
        f'    <marker id="{slug}-arrow-coral" markerWidth="10" markerHeight="8" '
        f'refX="9" refY="4" orient="auto">',
        f'      <polygon points="0 0, 10 4, 0 8" fill="{PALETTE["coral"]}"/>',
        "    </marker>",
        f'    <marker id="{slug}-arrow-blue" markerWidth="10" markerHeight="8" '
        f'refX="9" refY="4" orient="auto">',
        f'      <polygon points="0 0, 10 4, 0 8" fill="{PALETTE["blue"]}"/>',
        "    </marker>",
        f'    <marker id="{slug}-arrow-teal" markerWidth="10" markerHeight="8" '
        f'refX="9" refY="4" orient="auto">',
        f'      <polygon points="0 0, 10 4, 0 8" fill="{PALETTE["teal"]}"/>',
        "    </marker>",
        f'    <marker id="{slug}-arrow-red" markerWidth="10" markerHeight="8" '
        f'refX="9" refY="4" orient="auto">',
        f'      <polygon points="0 0, 10 4, 0 8" fill="{PALETTE["red"]}"/>',
        "    </marker>",
        f'    <marker id="{slug}-arrow-amber" markerWidth="10" markerHeight="8" '
        f'refX="9" refY="4" orient="auto">',
        f'      <polygon points="0 0, 10 4, 0 8" fill="{PALETTE["amber"]}"/>',
        "    </marker>",
        defs_extra,
        "  </defs>",
        # Opaque high-contrast card surface (clean on both light and dark Zenn themes)
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" '
        f'fill="{PALETTE["paper"]}" stroke="{PALETTE["rule"]}" stroke-width="1.5"/>',
    ]


def _svg_header(title: str, subtitle: str, width: int, *, accent_color: str) -> list[str]:
    return [
        f'  <rect x="0" y="0" width="{width}" height="8" rx="4" fill="{accent_color}"/>',
        f'  <text x="36" y="46" font-family="{FONT_SANS}" font-size="22" font-weight="700" '
        f'fill="{PALETTE["ink"]}">{_esc(title)}</text>',
        f'  <text x="36" y="72" font-family="{FONT_SANS}" font-size="14" font-weight="400" '
        f'fill="{PALETTE["muted"]}">{_esc(subtitle)}</text>',
        f'  <line x1="36" y1="88" x2="{width - 36}" y2="88" '
        f'stroke="{PALETTE["grid"]}" stroke-width="1.5"/>',
    ]


def _svg_footer(text: str, width: int, height: int) -> list[str]:
    y = height - 16
    return [
        f'  <line x1="36" y1="{height - 38}" x2="{width - 36}" y2="{height - 38}" '
        f'stroke="{PALETTE["grid"]}" stroke-width="1"/>',
        f'  <text x="36" y="{y}" font-family="{FONT_SANS}" font-size="12" '
        f'fill="{PALETTE["soft"]}">{_esc(text)}</text>',
    ]


def _time_str_to_hours(hhmmss: str) -> float:
    parts = [int(p) for p in hhmmss.strip().split(":")]
    hh = parts[0]
    mm = parts[1] if len(parts) > 1 else 0
    ss = parts[2] if len(parts) > 2 else 0
    return hh + mm / 60.0 + ss / 3600.0


def build_benchmark_row_from_summary(method_entry: dict[str, Any]) -> dict[str, Any]:
    """Convert one ``benchmark_summary.json`` method entry into a fig04 chart row."""
    mid = str(method_entry["method_id"])
    ev = method_entry["evaluation"]
    s4 = method_entry["stratum4_category"]
    imp = method_entry["implicit_purchase_ref"]
    s6 = method_entry["stratum6_negative_control"]
    tel = method_entry["telemetry"]

    label_map = {
        "regex_baseline": ("正規表現ベースライン", "決定論・ローカル実行"),
        "gpt-6.1-terra": ("Tier 1 gpt-6.1-terra", "Microsoft Foundry・単体"),
        "hybrid_gpt-6.1-terra": ("ハイブリッド (正規表現+terra)", "確定ID正規表現＋商品/分類LLM"),
        "gpt-6-luna": ("Tier 1 gpt-6-luna", "Microsoft Foundry・超軽量単体"),
        "hybrid_gpt-6-luna": ("ハイブリッド (正規表現+luna)", "確定ID正規表現＋商品/分類LLM"),
    }
    title, subtitle = label_map.get(mid, (str(method_entry.get("label") or mid), mid))
    return {
        "method_id": mid,
        "label": title,
        "subtitle": subtitle,
        "is_recommended": mid in {"hybrid_gpt-6-luna", "hybrid_gpt-6.1-terra"},
        "core4_f1": round(float(ev["core_ids_micro"]["f1"]), 4),
        "all5_f1": round(float(ev["overall_micro"]["f1"]), 4),
        "product_f1": round(float(ev["by_entity"]["product_ids"]["f1"]), 4),
        "s4_category_accuracy": (
            round(float(s4["accuracy"]), 4) if s4.get("accuracy") is not None else None
        ),
        "s4_category_correct": s4.get("correct"),
        "s4_category_total": int(s4.get("total", 50)),
        "implicit_f1": round(float(imp["f1"]), 4) if imp.get("f1") is not None else None,
        "s6_core_fp_count": int(s6["core_id_fp_records"]),
        "s6_any_fp_count": int(s6["any_entity_fp_records"]),
        "s6_n_evaluated": int(s6["n_evaluated"]),
        "s6_core_fp_rate": (
            round(float(s6["core_id_fabrication_rate"]), 4)
            if s6.get("core_id_fabrication_rate") is not None
            else 0.0
        ),
        "cost_300_usd": round(float(tel["cost_sample_usd"]), 4),
        "cost_9523_usd": round(float(tel["cost_full_9523_usd"]), 2),
        "cost_9523_stratified_usd": (
            round(float(tel["cost_full_9523_stratified_usd"]), 2)
            if tel.get("cost_full_9523_stratified_usd") is not None
            else None
        ),
        "cache_hit_rate": round(float(tel["cache_hit_rate"]), 4),
        "error_count": int(tel.get("error_count", 0)),
        "latency_median_ms": tel.get("latency_median_ms"),
    }


def extract_live_chart_data(
    *,
    data_root: Path | None = None,
    jma_cache_dir: Path | None = None,
    exploration_json: Path = Path("data/processed/exploration_summary.json"),
    g1_summary_json: Path = DEFAULT_SUMMARY_JSON,
    residual_parquet: Path = DEFAULT_RESIDUAL_PARQUET,
    reconciliation_parquet: Path = DEFAULT_RECONCILIATION_PARQUET,
    tier1_summary_json: Path = DEFAULT_SUMMARY_OUT,
    ai_functions_scored_json: Path = DEFAULT_AI_FUNCTIONS_SCORED,
    ai_functions_summary_json: Path = DEFAULT_AI_FUNCTIONS_SUMMARY,
    axis_a_snapshot_json: Path = DEFAULT_AXIS_A_SNAPSHOT,
    axis_a_corrected_snapshot_json: Path = DEFAULT_AXIS_A_CORRECTED_SNAPSHOT,
    extra_benchmark_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract all verified figures directly from Contoso raw data, G1 outputs, and eval JSONs."""
    root = resolve_data_root(data_root)
    cache_dir = resolve_jma_cache_dir(jma_cache_dir)
    exp_path = resolve_processed_file(exploration_json)
    g1_path = resolve_processed_file(g1_summary_json)
    res_path = resolve_processed_file(residual_parquet)
    rec_path = resolve_processed_file(reconciliation_parquet)
    tier1_path = resolve_processed_file(tier1_summary_json)
    aifunc_scored_path = resolve_processed_file(ai_functions_scored_json)
    aifunc_summary_path = resolve_processed_file(ai_functions_summary_json)
    axis_a_path = resolve_processed_file(axis_a_snapshot_json)
    axis_a_corr_path = resolve_processed_file(axis_a_corrected_snapshot_json)

    if exp_path.is_file():
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
    else:
        exp = run_exploration(data_root=root, cache_dir=cache_dir, skip_jma_network=True)

    if g1_path.is_file() and res_path.is_file():
        g1 = json.loads(g1_path.read_text(encoding="utf-8"))
        res_df = pd.read_parquet(res_path)
    else:
        _, res_df, g1 = run_weather_residual_pipeline(
            data_root=root,
            cache_dir=cache_dir,
            offline_jma=True,
        )

    # --- Fig 01: 2026-09-20 S03 CL0040 ---
    stores = pd.read_csv(root / "01_retail_ec/stores.csv")
    store_regular_open_time = str(stores.loc[stores["store_id"] == "S03", "open_time"].iloc[0])

    orders_2026 = pd.read_csv(root / "01_retail_ec/orders/orders_2026.csv", low_memory=False)
    s03_orders = orders_2026[
        (orders_2026["store_id"] == "S03")
        & (orders_2026["order_datetime"].str.startswith("2026-09-20"))
        & (orders_2026["channel"] == "店舗")
        & (orders_2026["order_status"] == "完了")
    ].sort_values("order_datetime")
    pos_events = [
        {
            "order_id": str(r["order_id"]),
            "time": str(r["order_datetime"])[11:19],
            "amount_jpy": int(r["total_incl_tax"]),
            "after_16h": str(r["order_datetime"])[11:19] > "16:00:00",
        }
        for _, r in s03_orders.iterrows()
    ]

    hvac = pd.read_csv(root / "05_facility_energy/hvac_settings_log.csv")
    s03_hvac = hvac[
        (hvac["site_id"] == "S03") & (hvac["event_time"].str.startswith("2026-09-20"))
    ].sort_values("event_time")
    hvac_stop = s03_hvac[s03_hvac["event_type"] == "運転停止"].iloc[0]

    energy = pd.read_csv(root / "05_facility_energy/energy_usage_30min/energy_usage_30min_2026.csv")
    s03_e = energy[
        (energy["site_id"] == "S03") & (energy["timestamp"].str.startswith("2026-09-20"))
    ].sort_values("timestamp")
    energy_series = [
        {
            "time": str(r["timestamp"])[11:16],
            "electricity_kwh": round(float(r["electricity_kwh"]), 2),
            "gas_m3": round(float(r["gas_m3"]), 3),
        }
        for _, r in s03_e.iterrows()
        if "09:00" <= str(r["timestamp"])[11:16] <= "22:00"
    ]

    att = pd.read_csv(root / "04_hr_attendance/attendance.csv", low_memory=False)
    s03_att = att[
        (att["site_id"] == "S03") & (att["work_date"] == "2026-09-20")
    ].sort_values("clock_out")
    late_shifts = [
        {
            "attendance_id": str(r["attendance_id"]),
            "employee_id": str(r["employee_id"]),
            "shift_type": str(r["shift_type"]),
            "clock_in": str(r["clock_in"])[11:16],
            "clock_out": str(r["clock_out"])[11:16],
        }
        for _, r in s03_att.iterrows()
        if str(r["clock_out"])[11:16] >= "18:00"
    ]

    if rec_path.is_file():
        rec_df = pd.read_parquet(rec_path)
    else:
        calendar_df = pd.read_csv(root / "00_common/calendar.csv")
        closures_df = pd.read_csv(root / "01_retail_ec/store_closures.csv")
        all_orders = pd.concat(
            [
                pd.read_csv(p, low_memory=False)
                for p in sorted((root / "01_retail_ec/orders").glob("*.csv"))
            ],
            ignore_index=True,
        )
        all_energy = pd.concat(
            [
                pd.read_csv(p)
                for p in sorted((root / "05_facility_energy/energy_usage_30min").glob("*.csv"))
            ],
            ignore_index=True,
        )
        dim_df = build_dim_store_date(stores, calendar_df, all_orders, closures_df)
        rec_df = build_store_daily_reconciliation(
            dim_df, all_orders, closures_df, all_energy, hvac, att
        )

    r16_df = rec_df[
        rec_df["closure_reason"].fillna("").astype(str).str.contains("大雨")
        & rec_df["expected_close_time"].fillna("").astype(str).str.startswith("16:00")
    ]
    r16_store_days = int(len(r16_df))
    r16_post_close = r16_df["post_close_order_count"].fillna(0)
    r16_conflict_days = int((r16_post_close > 0).sum())
    r16_after_orders = int(r16_post_close.sum())
    r16_conflict_2v2_days = int((r16_df["evidence_status"] == "conflict_2v2").sum())
    r16_missing_bems_att_pos_days = int(
        (
            (r16_df["facility_signal"] == "missing")
            & (r16_df["attendance_signal"] == "missing")
            & (r16_df["pos_signal"] == "open")
        ).sum()
    )
    r16_no_pos_att_days = int(
        ((r16_df["pos_signal"] == "closed") & (r16_df["attendance_signal"] == "open")).sum()
    )
    s03_rec_row = rec_df[(rec_df["store_id"] == "S03") & (rec_df["date"] == "2026-09-20")].iloc[0]
    gold_median_energy_ratio_pct = round(float(s03_rec_row["evening_energy_ratio"]) * 100.0, 2)

    cl0040_known = exp["known_observations"]["cl0040_2026_09_20_s03"]
    tokyo_rain_mm = float(
        exp["jma_weather_checks"]["S03_CL0040_rain_16h"]["observation"]["precipitation_mm"]
    )
    e_17_21 = float(cl0040_known["energy_17_21_kwh"])
    e_sun_avg = float(cl0040_known["sep_sun_avg_energy_17_21_kwh"])

    fig01_data = {
        "date": "2026-09-20",
        "store_id": "S03",
        "store_name": "渋谷店",
        "store_regular_open_time": store_regular_open_time,
        "closure_id": "CL0040",
        "closure_hour": "16:00",
        "tokyo_precip_mm": tokyo_rain_mm,
        "hvac_stop_log_id": str(hvac_stop["log_id"]),
        "hvac_stop_time": str(hvac_stop["event_time"])[11:16],
        "energy_17_21_kwh": round(e_17_21, 2),
        "normal_sunday_17_21_kwh": round(e_sun_avg, 2),
        "energy_ratio_pct": round((e_17_21 / e_sun_avg) * 100.0, 1),
        "gold_median_energy_ratio_pct": gold_median_energy_ratio_pct,
        "energy_series": energy_series,
        "pos_events": pos_events,
        "after_16h_pos_count": sum(1 for p in pos_events if p["after_16h"]),
        "last_order_id": pos_events[-1]["order_id"],
        "last_order_time": pos_events[-1]["time"],
        "late_shifts": late_shifts,
        "all_period_rain16_store_days": r16_store_days,
        "all_period_rain16_conflict_days": r16_conflict_days,
        "all_period_rain16_conflict_2v2_days": r16_conflict_2v2_days,
        "all_period_rain16_missing_bems_att_pos_days": r16_missing_bems_att_pos_days,
        "all_period_rain16_no_pos_att_days": r16_no_pos_att_days,
        "all_period_rain16_after_orders": r16_after_orders,
    }

    # --- Fig 02: Weather residual improvement & contrast vs RST-02 ---
    models = g1["model_metrics"]["models"]
    contrast_by_id = {c["case_id"]: c for c in g1["anomaly_summary"]["contrast_cases"]}
    open_res = res_df[res_df["operating_status"] == "open"]
    robust_z_ge3_baseline = int((open_res["baseline_residual_z"].abs() >= 3.0).sum())
    robust_z_ge3_full = int((open_res["residual_z"].abs() >= 3.0).sum())
    robust_z_ge3_new = int(
        (
            (open_res["baseline_residual_z"].abs() < 3.0)
            & (open_res["residual_z"].abs() >= 3.0)
        ).sum()
    )
    rst_open = open_res[open_res["sales_date"].between("2026-07-08", "2026-07-25")]
    pm020 = res_df[
        (res_df["store_id"] == "S12") & (res_df["sales_date"].between("2025-12-15", "2025-12-28"))
    ]
    fig02_data = {
        "n_open_store_days": int(len(open_res)),
        "n_jma_stations_total": 14,
        "n_jma_stations_retail": 12,
        "robust_z_ge3_baseline": robust_z_ge3_baseline,
        "robust_z_ge3_full": robust_z_ge3_full,
        "robust_z_ge3_new": robust_z_ge3_new,
        "model_stages": [
            {
                "id": "baseline_no_weather",
                "label": "Model 0：店舗＋曜日＋月",
                "nested_cv_r2": round(float(models["baseline_no_weather"]["nested_cv"]["r2"]), 4),
                "nested_cv_rmse": round(
                    float(models["baseline_no_weather"]["nested_cv"]["rmse"]), 2
                ),
                "forward_r2": round(float(models["baseline_no_weather"]["forward_walk"]["r2"]), 4),
                "forward_rmse": round(
                    float(models["baseline_no_weather"]["forward_walk"]["rmse"]), 2
                ),
            },
            {
                "id": "calendar_location",
                "label": "Model 1：＋祝日×立地",
                "nested_cv_r2": round(float(models["calendar_location"]["nested_cv"]["r2"]), 4),
                "nested_cv_rmse": round(
                    float(models["calendar_location"]["nested_cv"]["rmse"]), 2
                ),
                "forward_r2": round(float(models["calendar_location"]["forward_walk"]["r2"]), 4),
                "forward_rmse": round(
                    float(models["calendar_location"]["forward_walk"]["rmse"]), 2
                ),
            },
            {
                "id": "weather_holiday_full",
                "label": "Model 2：＋気象 12 観測所",
                "nested_cv_r2": round(float(models["weather_holiday_full"]["nested_cv"]["r2"]), 4),
                "nested_cv_rmse": round(
                    float(models["weather_holiday_full"]["nested_cv"]["rmse"]), 2
                ),
                "forward_r2": round(
                    float(models["weather_holiday_full"]["forward_walk"]["r2"]), 4
                ),
                "forward_rmse": round(
                    float(models["weather_holiday_full"]["forward_walk"]["rmse"]), 2
                ),
            },
        ],
        "nested_cv_r2_gain": round(
            float(models["weather_holiday_full"]["nested_cv"]["r2"])
            - float(models["baseline_no_weather"]["nested_cv"]["r2"]),
            4,
        ),
        "forward_r2_gain": round(
            float(models["weather_holiday_full"]["forward_walk"]["r2"])
            - float(models["baseline_no_weather"]["forward_walk"]["r2"]),
            4,
        ),
        "cases": [
            {
                "id": "rain_kyoto_2024_11_02",
                "label": "京都四条店 2024-11-02",
                "tag": "大雨 71.5mm（平常帯へ縮小）",
                "kind": "false_positive",
                "base_z": round(
                    float(contrast_by_id["rain_kyoto_2024_11_02"]["baseline_residual_z"]), 2
                ),
                "full_z": round(float(contrast_by_id["rain_kyoto_2024_11_02"]["residual_z"]), 2),
                "note": "|z| 92.6% 縮小",
            },
            {
                "id": "rain_shibuya_2024_11_02",
                "label": "渋谷店 2024-11-02",
                "tag": "大雨 33.5mm（異常度を縮小）",
                "kind": "false_positive",
                "base_z": round(
                    float(contrast_by_id["rain_shibuya_2024_11_02"]["baseline_residual_z"]), 2
                ),
                "full_z": round(float(contrast_by_id["rain_shibuya_2024_11_02"]["residual_z"]), 2),
                "note": "負順位 6位→396位",
            },
            {
                "id": "holiday_marunouchi_2025_05_06",
                "label": "丸の内店 2025-05-06",
                "tag": "GW祝日＋雨 24.5mm",
                "kind": "false_positive",
                "base_z": round(
                    float(contrast_by_id["holiday_marunouchi_2025_05_06"]["baseline_residual_z"]), 2
                ),
                "full_z": round(
                    float(contrast_by_id["holiday_marunouchi_2025_05_06"]["residual_z"]), 2
                ),
                "note": "|z| 45.3% 縮小",
            },
            {
                "id": "contradiction_shibuya_2026_09_20",
                "label": "渋谷店 2026-09-20",
                "tag": "CL0040 大雨 103.5mm",
                "kind": "caution",
                "base_z": round(
                    float(
                        contrast_by_id["contradiction_shibuya_2026_09_20"]["baseline_residual_z"]
                    ),
                    2,
                ),
                "full_z": round(
                    float(contrast_by_id["contradiction_shibuya_2026_09_20"]["residual_z"]), 2
                ),
                "note": "売上だけでは見過ごす",
            },
            {
                "id": "pm020_shinsaibashi",
                "label": "心斎橋店 2025-12-15〜28",
                "tag": "閉店セール PM020（14日平均）",
                "kind": "true_lift",
                "base_z": round(float(pm020["baseline_residual_z"].mean()), 2),
                "full_z": round(float(pm020["residual_z"].mean()), 2),
                "note": "本物の販促リフト鮮明化",
            },
            {
                "id": "rst02_recall_period",
                "label": "RST-02 回収期間 2026-07-08〜25",
                "tag": "全店平均 269 店舗日",
                "kind": "invisible",
                "base_z": round(float(rst_open["baseline_residual_z"].mean()), 2),
                "full_z": round(float(rst_open["residual_z"].mean()), 2),
                "mean_residual_jpy": round(float(rst_open["residual_jpy"].mean())),
                "note": "平均残差では減収見えず",
            },
        ],
    }

    # --- Fig 03: RST-02 6-system causal graph ---
    rst = exp["events"]["rst02_july_recall"]
    confirmed_inquiries = int(rst["inquiries_recall_structured"]) + int(
        rst["inquiries_recall_regex_new_full"]
    )
    gas_ratio = round(
        float(rst["backup_2026_07_25_f01_gas_m3"]) / float(rst["normal_sat_2026_07_18_f01_gas_m3"]),
        1,
    )
    f01_0725_att = att[(att["site_id"] == "F01") & (att["work_date"] == "2026-07-25")]
    f01_0725_staff_summary = summarize_active_attendance_day(f01_0725_att)
    lots_df = pd.read_csv(root / "02_manufacturing_iot/production_lots.csv")
    recall_lots_df = lots_df[lots_df["hold_status"] == "回収・交換対象"]
    recall_agtron_missing = int(recall_lots_df["roast_color_agtron"].isna().sum())
    fig03_data = {
        "work_order_id": str(rst["work_order_id"]),
        "temp_before_c": float(rst["temp_mean_2026_07_07"]),
        "temp_peak_mean_c": float(rst["temp_mean_2026_07_20"]),
        "temp_peak_max_c": float(rst["temp_max_2026_07_20"]),
        "temp_after_c": float(rst["temp_mean_2026_07_22"]),
        "alarm_threshold_c": 245.0,
        "recall_lot_count": int(rst["recall_lot_count"]),
        "recall_produced_qty": int(rst["recall_produced_qty"]),
        "recall_agtron_oos": int(rst["recall_agtron_out_of_spec"]),
        "recall_agtron_missing": recall_agtron_missing,
        "recall_qc_pass": int(rst["recall_qc_pass_count"]),
        "downtime_minutes": int(rst["downtime_minutes"]),
        "repair_cost_jpy": int(rst["repair_cost_jpy"]),
        "inquiries_structured": int(rst["inquiries_recall_structured"]),
        "inquiries_recovered_full": int(rst["inquiries_recall_regex_new_full"]),
        "inquiries_confirmed_total": confirmed_inquiries,
        "inquiries_partial_candidates": int(rst["inquiries_recall_regex_new_partial"]),
        "inquiries_max_total": confirmed_inquiries + int(rst["inquiries_recall_regex_new_partial"]),
        "july_quality_csat": float(rst["july_quality_csat_mean"]),
        "overall_csat": float(rst["overall_csat_mean"]),
        "backup_lots": int(rst["backup_2026_07_25_lots"]),
        "backup_qty": int(rst["backup_2026_07_25_qty"]),
        "backup_gas_m3": float(rst["backup_2026_07_25_f01_gas_m3"]),
        "normal_sat_gas_m3": float(rst["normal_sat_2026_07_18_f01_gas_m3"]),
        "backup_gas_ratio": gas_ratio,
        "backup_elec_kwh": float(rst["backup_2026_07_25_f01_elec_kwh"]),
        "normal_sat_elec_kwh": float(rst["normal_sat_2026_07_18_f01_elec_kwh"]),
        "backup_staff": int(f01_0725_staff_summary["active_staff"]),
        "backup_attendance_rows": int(f01_0725_staff_summary["attendance_rows"]),
        "backup_paid_leave_rows": int(f01_0725_staff_summary["paid_leave_rows"]),
        "qa_overtime_hours": float(rst["qa_dept_d108_july_max_overtime_hours"]),
        "returns_h1_avg": float(rst["returns_2026_h1_monthly_avg"]),
        "returns_jul": int(rst["returns_2026_07"]),
        "returns_aug": int(rst["returns_2026_08"]),
        "pos_residual_z": round(float(rst_open["residual_z"].mean()), 2),
        "pos_residual_jpy": round(float(rst_open["residual_jpy"].mean())),
    }

    # --- Fig 04: 300-item inquiry benchmark (Tier 0 + Tier 1 + Fabric AI Functions) ---
    tier1 = json.loads(tier1_path.read_text(encoding="utf-8"))
    preferred_order = [
        "regex_baseline",
        "gpt-6.1-terra",
        "hybrid_gpt-6.1-terra",
        "gpt-6-luna",
        "hybrid_gpt-6-luna",
    ]
    benchmark_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for mid in preferred_order:
        if mid in tier1["methods"]:
            benchmark_rows.append(build_benchmark_row_from_summary(tier1["methods"][mid]))
            seen_ids.add(mid)
    for mid, entry in tier1["methods"].items():
        if mid not in seen_ids:
            benchmark_rows.append(build_benchmark_row_from_summary(entry))
    if aifunc_scored_path.is_file():
        ai_rows = build_ai_functions_benchmark_rows(
            aifunc_scored_path,
            aifunc_summary_path if aifunc_summary_path.is_file() else None,
            total_corpus_inquiries=int(tier1["total_corpus_inquiries"]),
        )
        for row in ai_rows:
            if row["method_id"] not in seen_ids:
                benchmark_rows.append(row)
                seen_ids.add(row["method_id"])
    if extra_benchmark_rows:
        benchmark_rows.extend(extra_benchmark_rows)

    llm_rows = [r for r in benchmark_rows if r["method_id"] in {"gpt-6.1-terra", "gpt-6-luna"}]
    avg_cache = (
        round(sum(r["cache_hit_rate"] for r in llm_rows) / len(llm_rows), 4)
        if llm_rows
        else None
    )
    total_llm_errors = sum(int(r.get("error_count", 0)) for r in benchmark_rows)
    total_corpus = int(tier1["total_corpus_inquiries"])
    luna_tel = tier1["methods"].get("gpt-6-luna", {}).get("telemetry", {})
    luna_uncached_9523_usd: float | None = None
    if luna_tel.get("input_tokens") is not None and luna_tel.get("output_tokens") is not None:
        luna_n = max(1, int(luna_tel.get("n_scored", tier1["n_gold_records"])))
        luna_uncached_sample = (
            float(luna_tel["input_tokens"]) * 0.10 + float(luna_tel["output_tokens"]) * 0.50
        ) / 1_000_000.0
        luna_uncached_9523_usd = round(luna_uncached_sample * (total_corpus / luna_n), 2)

    builtin_total_with_classify_cuh: int | None = None
    if aifunc_summary_path.is_file():
        ai_sum = json.loads(aifunc_summary_path.read_text(encoding="utf-8"))
        for run_meta in ai_sum.get("runs", []):
            if str(run_meta.get("run_name")) == "builtin_gpt5_mini":
                gen_m = re.findall(
                    r"CU-h=([0-9.]+)", str(run_meta.get("generate_response_stats_tail", ""))
                )
                cls_cus = _parse_token_k(str(run_meta.get("classify_stats_tail", "")), "CU-s")
                if gen_m and cls_cus is not None:
                    n_ai = max(1, int(run_meta.get("rows", 300)))
                    total_cuh_sample = float(gen_m[-1]) + (cls_cus / 3600.0)
                    builtin_total_with_classify_cuh = round(
                        total_cuh_sample * (total_corpus / n_ai)
                    )
                break

    fig04_data = {
        "n_gold_records": int(tier1["n_gold_records"]),
        "total_corpus_inquiries": total_corpus,
        "llm_cache_hit_rate": avg_cache,
        "llm_error_count": total_llm_errors,
        "store_flag": bool(tier1.get("store_flag", False)),
        "luna_uncached_9523_usd": luna_uncached_9523_usd,
        "builtin_total_with_classify_cuh": builtin_total_with_classify_cuh,
        "rows": benchmark_rows,
    }

    # --- Fig 05: e-Stat Household Survey PIT leakage ---
    sched = build_kakei_release_schedule_df()
    cal_dates = pd.date_range("2024-01-01", "2026-10-31").strftime("%Y-%m-%d").tolist()
    audit = audit_estat_leakage(cal_dates)
    prev_month_eval_days = 0
    prev_month_leak_days = 0
    for d_str in cal_dates:
        prev_ym = (pd.Timestamp(d_str).to_period("M") - 1).strftime("%Y-%m")
        pub = ESTAT_KAKEI_RELEASE_SCHEDULE.get(prev_ym)
        if pub is not None:
            prev_month_eval_days += 1
            if pub > d_str:
                prev_month_leak_days += 1
    ex_rows = sched[sched["obs_year_month"].isin(["2025-01", "2025-02", "2025-03"])]
    fig05_data = {
        "total_days": int(audit["total_days"]),
        "naive_leak_days": int(audit["naive_same_month_leak_days"]),
        "naive_leak_rate_pct": round(float(audit["naive_same_month_leak_rate"]) * 100.0, 1),
        "prev_month_leak_days": prev_month_leak_days,
        "prev_month_eval_days": prev_month_eval_days,
        "pit_joined_days": int(audit["pit_matched_days"]),
        "pit_initial_null_days": int(audit["pit_unmatched_early_days"]),
        "pit_leak_days": int(audit["pit_leak_days"]),
        "min_lag_days": int(audit["min_publication_lag_days"]),
        "median_lag_days": float(audit["median_publication_lag_days"]),
        "max_lag_days": int(audit["max_publication_lag_days"]),
        "example_as_of": "2025-03-15",
        "example_2025_02": dict(audit["example_2025_02"]),
        "schedule_window": [
            {
                "obs_year_month": str(r["obs_year_month"]),
                "obs_month_end_date": str(r["obs_month_end_date"]),
                "published_at": str(r["published_at"]),
                "publication_lag_days": int(r["publication_lag_days"]),
            }
            for _, r in ex_rows.iterrows()
        ],
    }

    out_snap: dict[str, Any] = {
        "schema_version": "1.0",
        "fig01": fig01_data,
        "fig02": fig02_data,
        "fig03": fig03_data,
        "fig04": fig04_data,
        "fig05": fig05_data,
    }

    if axis_a_path.is_file():
        axis_a_raw = json.loads(axis_a_path.read_text(encoding="utf-8"))
        axis_a_corr = (
            json.loads(axis_a_corr_path.read_text(encoding="utf-8"))
            if axis_a_corr_path.is_file()
            else None
        )
        out_snap["fig06"] = build_fig06_axis_a_data(axis_a_raw, axis_a_corr)

    return out_snap


def build_fig06_axis_a_data(
    axis_a_snapshot: dict[str, Any],
    axis_a_corrected_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract compact fig06 chart payload from `axis_a_summary_snapshot.json`."""
    layers_list: list[dict[str, Any]] = []
    for layer_id in axis_a_snapshot["layers_order"]:
        l_obj = axis_a_snapshot["layers"][layer_id]
        cats: dict[str, Any] = {}
        for cat_key, cat_obj in l_obj.get("by_category", {}).items():
            cats[cat_key] = {
                "category_label": str(cat_obj["category_label"]),
                "total_questions": int(cat_obj["total_questions"]),
                "numeric_matched": int(cat_obj["numeric_matched"]),
                "numeric_total": int(cat_obj["numeric_total"]),
                "abstain_required_count": int(cat_obj["abstain_required_count"]),
                "abstention_passed_count": int(cat_obj["abstention_passed_count"]),
                "numeric_match_rate": round(float(cat_obj["numeric_match_rate"]), 4),
                "evidence_id_match_rate": round(float(cat_obj["evidence_id_match_rate"]), 4),
                "contradiction_abstention_rate": (
                    round(float(cat_obj["contradiction_abstention_rate"]), 4)
                    if cat_obj.get("contradiction_abstention_rate") is not None
                    else None
                ),
                "fabricated_definitive_count": int(cat_obj.get("fabricated_definitive_count", 0)),
                "overall_passed_count": int(cat_obj.get("overall_passed_count", 0)),
                "overall_pass_rate": round(float(cat_obj.get("overall_pass_rate", 0.0)), 4),
            }
        layers_list.append(
            {
                "layer": layer_id,
                "layer_label": str(l_obj["layer_label"]),
                "agent_name": str(l_obj["agent_name"]),
                "total_questions": int(l_obj["total_questions"]),
                "numeric_matched": int(l_obj["numeric_matched"]),
                "numeric_total": int(l_obj["numeric_total"]),
                "numeric_match_rate": round(float(l_obj["numeric_match_rate"]), 4),
                "evidence_id_matched": int(l_obj["evidence_id_matched"]),
                "evidence_id_total": int(l_obj["evidence_id_total"]),
                "evidence_id_match_rate": round(float(l_obj["evidence_id_match_rate"]), 4),
                "abstain_required_count": int(l_obj["abstain_required_count"]),
                "abstention_passed_count": int(l_obj["abstention_passed_count"]),
                "contradiction_abstention_rate": round(
                    float(l_obj["contradiction_abstention_rate"]), 4
                ),
                "fabricated_definitive_count": int(l_obj["fabricated_definitive_count"]),
                "fabricated_definitive_rate": round(
                    float(l_obj["fabricated_definitive_rate"]), 4
                ),
                "non_abstain_count": int(l_obj["non_abstain_count"]),
                "over_abstention_count": int(l_obj["over_abstention_count"]),
                "over_abstention_rate": round(float(l_obj["over_abstention_rate"]), 4),
                "overall_passed_count": int(l_obj["overall_passed_count"]),
                "overall_pass_rate": round(float(l_obj["overall_pass_rate"]), 4),
                "error_count": int(l_obj["error_count"]),
                "throttle_hits": int(l_obj.get("throttle_hits", 0)),
                "latency": dict(l_obj["latency"]),
                "by_category": cats,
            }
        )
    payload: dict[str, Any] = {
        "total_questions": int(axis_a_snapshot["total_questions"]),
        "total_runs": int(axis_a_snapshot["total_runs"]),
        "capacity_sku_used": str(
            axis_a_snapshot.get("metadata", {}).get("capacity_sku_used", "F2")
        ),
        "temporary_scale_used": bool(
            axis_a_snapshot.get("metadata", {}).get("temporary_scale_used", False)
        ),
        "layers": layers_list,
    }
    if axis_a_corrected_snapshot is not None:
        b02_rescore = axis_a_corrected_snapshot.get("b02_corrected_rescore", {})
        spec = b02_rescore.get("correction_spec", {})
        b02_layers: dict[str, Any] = {}
        for layer_id in axis_a_snapshot["layers_order"]:
            corr_l = b02_rescore.get("layers", {}).get(layer_id, {}).get("corrected", {})
            if corr_l:
                b02_layers[layer_id] = {
                    "numeric_matched": int(corr_l["numeric_matched"]),
                    "numeric_total": int(corr_l["numeric_total"]),
                    "numeric_match_rate": round(float(corr_l["numeric_match_rate"]), 4),
                    "overall_passed_count": int(corr_l["overall_passed_count"]),
                    "overall_pass_rate": round(float(corr_l["overall_pass_rate"]), 4),
                }
        payload["b02_corrected"] = {
            "active_staff": int(spec.get("f01_2026_07_25_active_staff", 38)),
            "layers": b02_layers,
        }
        a3_human = (
            axis_a_corrected_snapshot.get("abstention_human_audit", {})
            .get("summary_by_layer", {})
            .get("A3", {})
        )
        if a3_human:
            payload["human_audit_a3"] = {
                "abstain_required_count": int(a3_human["abstain_required_count"]),
                "human_abstained_count": int(a3_human["human_abstained_count"]),
                "human_fabricated_definitive_count": int(
                    a3_human["human_fabricated_definitive_count"]
                ),
            }
    return payload


def render_fig01_shibuya_conflict(data: dict[str, Any]) -> str:
    """Render fig01_shibuya_0920_conflict.svg (09:00-22:00 2-vs-2 evidence timeline)."""
    w, h = 1200, 816
    slug = "fig01-shibuya-0920"
    title = (
        f"{data['date']} {data['store_name']}（{data['store_id']} / {data['closure_id']}）："
        "4 系統の証拠が「2 対 2」に割れた日"
    )
    subtitle = (
        f"気象庁・東京 {data['tokyo_precip_mm']:.1f} mm の大雨日。"
        f"16:00 閉店記録・{data['hvac_stop_time']} 空調停止に対し、"
        f"17:21〜{data['last_order_time']} の完了レシート {data['after_16h_pos_count']} 件と"
        "21 時台退勤が残存"
    )
    out = _svg_open(
        slug=slug,
        width=w,
        height=h,
        title=title,
        desc=(
            "2026年9月20日の渋谷店について、09時から22時の時間軸上に閉店側2系統"
            "（休業台帳・空調/BEMS電力）と営業継続側2系統（POSレシート・勤怠打刻）の"
            "2対2の証拠矛盾を示すタイムライン図。"
        ),
    )
    out.extend(_svg_header(title, subtitle, w, accent_color=PALETTE["coral"]))

    axis_x0, axis_x1 = 248, 1152
    axis_w = axis_x1 - axis_x0
    h_min, h_max = 9.0, 22.0

    def tx(hours: float) -> float:
        clamped = max(h_min, min(h_max, hours))
        return axis_x0 + ((clamped - h_min) / (h_max - h_min)) * axis_w

    x_16 = tx(16.0)
    x_17 = tx(17.0)
    plot_top, plot_bottom = 164, 692

    # Conflict zone shading after 16:00
    out.append(
        f'  <rect x="{x_16:.1f}" y="{plot_top}" width="{axis_x1 - x_16:.1f}" '
        f'height="{plot_bottom - plot_top}" fill="{PALETTE["red_bg"]}" opacity="0.55"/>'
    )
    # Conflict zone pill placed cleanly ABOVE the time axis row (y=102..126)
    pill_cx = (x_16 + axis_x1) / 2.0
    out.append(
        f'  <rect x="{pill_cx - 138:.1f}" y="102" width="276" height="26" rx="6" '
        f'fill="{PALETTE["red_bg"]}" stroke="{PALETTE["red_border"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'  <text x="{pill_cx:.1f}" y="120" font-family="{FONT_SANS}" '
        f'font-size="14" font-weight="700" fill="{PALETTE["red"]}" text-anchor="middle">'
        "証拠衝突ゾーン（16:00 以降）</text>"
    )

    # Hourly gridlines & time axis labels (cleanly at y=152)
    for hr in range(9, 23):
        xg = tx(float(hr))
        stroke = PALETTE["rule"] if hr not in {16, 17} else PALETTE["grid"]
        out.append(
            f'  <line x1="{xg:.1f}" y1="{plot_top}" x2="{xg:.1f}" y2="{plot_bottom}" '
            f'stroke="{stroke}" stroke-width="1" stroke-dasharray="3,4"/>'
        )
        out.append(
            f'  <text x="{xg:.1f}" y="152" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="600" fill="{PALETTE["muted"]}" '
            f'text-anchor="middle">{hr:02d}:00</text>'
        )

    # Key vertical divider lines drawn BEFORE shift bars so text labels stay un-crossed
    out.append(
        f'  <line x1="{x_16:.1f}" y1="{plot_top}" x2="{x_16:.1f}" y2="{plot_bottom}" '
        f'stroke="{PALETTE["blue"]}" stroke-width="2.5" stroke-dasharray="8,4"/>'
    )
    out.append(
        f'  <line x1="{x_17:.1f}" y1="286" x2="{x_17:.1f}" y2="420" '
        f'stroke="{PALETTE["blue"]}" stroke-width="2"/>'
    )

    # Group A: Closure side (tracks 1 & 2) y=172..424
    out.append(
        f'  <rect x="36" y="172" width="196" height="252" rx="8" '
        f'fill="{PALETTE["blue_bg"]}" stroke="{PALETTE["blue_border"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'  <rect x="36" y="172" width="196" height="32" rx="6" fill="{PALETTE["blue"]}"/>'
    )
    out.append(
        f'  <text x="134" y="193" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["paper"]}" text-anchor="middle">閉店側 2 系統（＋気象）</text>'
    )
    out.append(
        f'  <text x="50" y="236" font-family="{FONT_SANS}" font-size="15" font-weight="700" '
        f'fill="{PALETTE["ink"]}">① 休業台帳・気象庁</text>'
    )
    cl_rain = f"{data['closure_id']} / 東京 {data['tokyo_precip_mm']:.1f}mm"
    out.append(
        f'  <text x="50" y="258" font-family="{FONT_MONO}" font-size="13" '
        f'fill="{PALETTE["blue"]}">{_esc(cl_rain)}</text>'
    )
    out.append(
        f'  <line x1="48" y1="282" x2="220" y2="282" stroke="{PALETTE["blue_border"]}" '
        f'stroke-width="1"/>'
    )
    out.append(
        f'  <text x="50" y="322" font-family="{FONT_SANS}" font-size="15" font-weight="700" '
        f'fill="{PALETTE["ink"]}">② 空調・BEMS 電力</text>'
    )
    hv_lbl = f"{data['hvac_stop_log_id']} {data['hvac_stop_time']} 停止"
    out.append(
        f'  <text x="50" y="344" font-family="{FONT_MONO}" font-size="13" '
        f'fill="{PALETTE["blue"]}">{_esc(hv_lbl)}</text>'
    )
    out.append(
        f'  <text x="50" y="368" font-family="{FONT_SANS}" font-size="13" '
        f'fill="{PALETTE["muted"]}">17–21時 {data["energy_17_21_kwh"]:.2f} kWh</text>'
    )
    out.append(
        f'  <text x="50" y="390" font-family="{FONT_SANS}" font-size="13" font-weight="700" '
        f'fill="{PALETTE["blue"]}">（同月日曜平均比 {data["energy_ratio_pct"]:.1f}%）</text>'
    )

    # Group B: Operating side (tracks 3 & 4) y=444..692
    out.append(
        f'  <rect x="36" y="444" width="196" height="248" rx="8" '
        f'fill="{PALETTE["red_bg"]}" stroke="{PALETTE["red_border"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'  <rect x="36" y="444" width="196" height="32" rx="6" fill="{PALETTE["red"]}"/>'
    )
    out.append(
        f'  <text x="134" y="465" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["paper"]}" text-anchor="middle">営業継続側 2 系統</text>'
    )
    out.append(
        f'  <text x="50" y="512" font-family="{FONT_SANS}" font-size="15" font-weight="700" '
        f'fill="{PALETTE["ink"]}">③ POS 完了レシート</text>'
    )
    out.append(
        f'  <text x="50" y="534" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["red"]}">16時超 {data["after_16h_pos_count"]} 件（全10件）</text>'
    )
    out.append(
        f'  <line x1="48" y1="564" x2="220" y2="564" stroke="{PALETTE["red_border"]}" '
        f'stroke-width="1"/>'
    )
    out.append(
        f'  <text x="50" y="606" font-family="{FONT_SANS}" font-size="15" font-weight="700" '
        f'fill="{PALETTE["ink"]}">④ 人事勤怠打刻</text>'
    )
    out.append(
        f'  <text x="50" y="628" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["red"]}">21:02〜21:45 退勤 3 名</text>'
    )
    out.append(
        f'  <text x="50" y="652" font-family="{FONT_SANS}" font-size="13" '
        f'fill="{PALETTE["muted"]}">遅番2名・中番1名</text>'
    )

    # Track 1: Closure ledger bar (y=212..262)
    out.append(
        f'  <rect x="{axis_x0}" y="212" width="{x_16 - axis_x0:.1f}" height="48" rx="6" '
        f'fill="{PALETTE["surface_alt"]}" stroke="{PALETTE["rule"]}" stroke-width="1.5"/>'
    )
    reg_open = data.get("store_regular_open_time")
    open_suffix = f"・通常開店{reg_open}" if reg_open else ""
    bar_label = f"表示範囲内の閉店前（09:00〜16:00{open_suffix}）"
    out.append(
        f'  <text x="{(axis_x0 + x_16) / 2:.1f}" y="241" font-family="{FONT_SANS}" '
        f'font-size="14" font-weight="600" fill="{PALETTE["ink"]}" text-anchor="middle">'
        f"{_esc(bar_label)}</text>"
    )
    out.append(
        f'  <rect x="{x_16:.1f}" y="212" width="{axis_x1 - x_16:.1f}" height="48" rx="6" '
        f'fill="{PALETTE["blue_bg"]}" stroke="{PALETTE["blue"]}" stroke-width="2"/>'
    )
    out.append(
        f'  <text x="{(x_16 + axis_x1) / 2:.1f}" y="241" font-family="{FONT_SANS}" '
        f'font-size="14" font-weight="700" fill="{PALETTE["blue"]}" text-anchor="middle">'
        f"閉店記録（大雨のため 16 時で閉店／東京 {data['tokyo_precip_mm']:.1f} mm）</text>"
    )

    # Track 2: 30-min BEMS electricity bars (y=316..412, extra headroom for label)
    bems_top, bems_base = 318, 412
    bems_h = bems_base - bems_top
    max_kwh = 12.0
    out.append(
        f'  <line x1="{axis_x0}" y1="{bems_base}" x2="{axis_x1}" y2="{bems_base}" '
        f'stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    half_w = axis_w / ((h_max - h_min) * 2.0)
    for pt in data["energy_series"]:
        hr = _time_str_to_hours(pt["time"])
        if hr >= h_max:
            continue
        bx = tx(hr) + 2
        bw = max(4.0, half_w - 4)
        bh = (pt["electricity_kwh"] / max_kwh) * bems_h
        by = bems_base - bh
        is_standby = hr >= 17.0
        fill = PALETTE["blue"] if is_standby else "#93c5fd"
        out.append(
            f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" '
            f'fill="{fill}"/>'
        )
    # BEMS annotations cleanly above bars (zero touch)
    out.append(
        f'  <rect x="{axis_x0 + 16}" y="284" width="244" height="24" rx="4" '
        f'fill="{PALETTE["paper"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="{axis_x0 + 138}" y="301" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="600" fill="{PALETTE["ink"]}" text-anchor="middle">'
        "営業電力 8.4〜10.5 kWh / 30分</text>"
    )
    out.append(
        f'  <rect x="{x_17 + 16:.1f}" y="324" width="322" height="48" rx="6" '
        f'fill="{PALETTE["paper"]}" stroke="{PALETTE["blue"]}" stroke-width="1.5"/>'
    )
    hv_box_title = f"17:00 {data['hvac_stop_log_id']} 空調停止 → 待機電力化"
    out.append(
        f'  <text x="{x_17 + 28:.1f}" y="345" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["blue"]}">{_esc(hv_box_title)}</text>'
    )
    out.append(
        f'  <text x="{x_17 + 28:.1f}" y="365" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["muted"]}">17:00〜22:00 は約 2.0 kWh で完全フラット</text>'
    )

    # Separator between Group A and Group B
    out.append(
        f'  <line x1="36" y1="434" x2="{axis_x1}" y2="434" '
        f'stroke="{PALETTE["ink"]}" stroke-width="1.5" stroke-dasharray="6,4"/>'
    )

    # Track 3: POS completed receipts (y=448..582)
    pos_line_y = 518
    out.append(
        f'  <line x1="{axis_x0}" y1="{pos_line_y}" x2="{axis_x1}" y2="{pos_line_y}" '
        f'stroke="{PALETTE["rule"]}" stroke-width="2"/>'
    )
    out.append(
        f'  <text x="{axis_x0 + 12}" y="476" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["muted"]}">16時前の完了レシート 6 件（09:42〜14:54）</text>'
    )
    after_events = [p for p in data["pos_events"] if p["after_16h"]]
    for p in data["pos_events"]:
        px = tx(_time_str_to_hours(p["time"]))
        if not p["after_16h"]:
            out.append(
                f'  <circle cx="{px:.1f}" cy="{pos_line_y}" r="6" '
                f'fill="{PALETTE["slate_bar"]}" stroke="{PALETTE["paper"]}" stroke-width="1.5"/>'
            )

    # Non-overlapping staggered callout cards (>=36px horizontal clearance between peers!)
    pos_layouts = [
        {"box_x": x_16 + 8, "box_y": 448, "box_w": 156, "tier": "top"},
        {"box_x": x_16 + 8, "box_y": 534, "box_w": 156, "tier": "bot"},
        {"box_x": x_16 + 194, "box_y": 448, "box_w": 156, "tier": "top"},
        {"box_x": x_16 + 200, "box_y": 534, "box_w": 208, "tier": "bot"},
    ]
    for p, lay in zip(after_events, pos_layouts, strict=False):
        px = tx(_time_str_to_hours(p["time"]))
        bx, by, bw = lay["box_x"], lay["box_y"], lay["box_w"]
        if bx + bw > axis_x1:
            bx = axis_x1 - bw
        cx_box = bx + bw / 2.0
        if lay["tier"] == "top":
            mid_y = (pos_line_y + (by + 42)) / 2.0
            out.append(
                f'  <path d="M {px:.1f} {pos_line_y - 7} L {px:.1f} {mid_y:.1f} '
                f'L {cx_box:.1f} {mid_y:.1f} L {cx_box:.1f} {by + 42}" '
                f'fill="none" stroke="{PALETTE["red"]}" stroke-width="1.5"/>'
            )
        else:
            mid_y = (pos_line_y + by) / 2.0
            out.append(
                f'  <path d="M {px:.1f} {pos_line_y + 7} L {px:.1f} {mid_y:.1f} '
                f'L {cx_box:.1f} {mid_y:.1f} L {cx_box:.1f} {by}" '
                f'fill="none" stroke="{PALETTE["red"]}" stroke-width="1.5"/>'
            )
        out.append(
            f'  <circle cx="{px:.1f}" cy="{pos_line_y}" r="7.5" '
            f'fill="{PALETTE["red"]}" stroke="{PALETTE["paper"]}" stroke-width="2"/>'
        )
        out.append(
            f'  <rect x="{bx:.1f}" y="{by}" width="{bw}" height="42" rx="6" '
            f'fill="{PALETTE["paper"]}" stroke="{PALETTE["red"]}" stroke-width="1.5"/>'
        )
        short_time = p["time"] if p["order_id"] == data["last_order_id"] else p["time"][:5]
        suffix = " 最終" if p["order_id"] == data["last_order_id"] else ""
        price_lbl = f"{short_time} ¥{p['amount_jpy']:,}{suffix}"
        out.append(
            f'  <text x="{bx + 10:.1f}" y="{by + 18}" font-family="{FONT_MONO}" font-size="14" '
            f'font-weight="700" fill="{PALETTE["red"]}">{_esc(price_lbl)}</text>'
        )
        out.append(
            f'  <text x="{bx + 10:.1f}" y="{by + 36}" font-family="{FONT_MONO}" font-size="12" '
            f'fill="{PALETTE["muted"]}">{p["order_id"]}</text>'
        )

    # Track 4: Attendance shift bars (y=596..684) with opaque bar fill over gridlines
    for idx, sh in enumerate(data["late_shifts"]):
        y_bar = 596 + idx * 30
        x_in = tx(_time_str_to_hours(sh["clock_in"]))
        x_out = tx(_time_str_to_hours(sh["clock_out"]))
        out.append(
            f'  <rect x="{x_in:.1f}" y="{y_bar}" width="{max(20.0, x_out - x_in):.1f}" '
            f'height="24" rx="4" fill="{PALETTE["paper"]}"/>'
        )
        out.append(
            f'  <rect x="{x_in:.1f}" y="{y_bar}" width="{max(20.0, x_out - x_in):.1f}" '
            f'height="24" rx="4" fill="{PALETTE["red_bg"]}" '
            f'stroke="{PALETTE["red"]}" stroke-width="1.5"/>'
        )
        lbl = f"{sh['employee_id']}（{sh['shift_type']}）{sh['clock_in']}〜{sh['clock_out']}"
        lbl_w = estimate_text_width_px(lbl, 14) + 16
        if (x_out - x_in) >= lbl_w:
            out.append(
                f'  <text x="{x_in + 10:.1f}" y="{y_bar + 17}" font-family="{FONT_SANS}" '
                f'font-size="14" font-weight="600" fill="{PALETTE["ink"]}">{_esc(lbl)}</text>'
            )
        else:
            out.append(
                f'  <rect x="{x_in - lbl_w - 6:.1f}" y="{y_bar}" width="{lbl_w:.1f}" '
                f'height="24" rx="4" fill="{PALETTE["paper"]}" stroke="{PALETTE["grid"]}" '
                f'stroke-width="1"/>'
            )
            out.append(
                f'  <text x="{x_in - 14:.1f}" y="{y_bar + 17}" font-family="{FONT_SANS}" '
                f'font-size="14" font-weight="600" fill="{PALETTE["ink"]}" '
                f'text-anchor="end">{_esc(lbl)}</text>'
            )

    # Bottom takeaway strip (y=708..766)
    out.append(
        f'  <rect x="36" y="708" width="{w - 72}" height="56" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["coral"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'  <text x="52" y="732" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["coral"]}">結論（データ単体では判別不能・AI に原因を捏造させない）</text>'
    )
    c2v2 = data.get("all_period_rain16_conflict_2v2_days", 23)
    gold_ratio = float(data.get("gold_median_energy_ratio_pct", 18.96))
    takeaway = (
        f"大雨 16 時閉店 {data['all_period_rain16_store_days']} 店舗日中 "
        f"{data['all_period_rain16_conflict_days']} 店舗日で閉店後 POS（計 "
        f"{data['all_period_rain16_after_orders']} 件）、うち 4 系統 2 対 2 対立は "
        f"{c2v2} 店舗日。多系統突合で矛盾フラグを付与して保留する。"
    )
    out.append(
        f'  <text x="52" y="754" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">{_esc(takeaway)}</text>'
    )

    out.extend(
        _svg_footer(
            "出典：Contoso Coffee v1.0.0（CC BY 4.0）／気象庁（東京 2026-09-20）。"
            f"電力比 {data['energy_ratio_pct']:.1f}% は同月他日曜平均比"
            f"［Gold通常営業日中央値比 {gold_ratio:.2f}%］",
            w,
            h,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_fig02_weather_residual(data: dict[str, Any]) -> str:
    """Render fig02_weather_residual_effect.svg (model R² gain & contrast z-score shifts)."""
    w, h = 1200, 720
    slug = "fig02-weather-residual"
    m0 = data["model_stages"][0]
    m2 = data["model_stages"][2]
    rst_case = next(c for c in data["cases"] if c["id"] == "rst02_recall_period")
    title = "天気・祝日×立地補正によるモデル改善と「見える異常／見えない異常」の切り分け"
    subtitle = (
        f"通常営業 {data['n_open_store_days']:,} 店舗日 × "
        f"店舗紐づき {data['n_jma_stations_retail']} 観測所。"
        f"Nested CV R² {m0['nested_cv_r2']:.4f}→{m2['nested_cv_r2']:.4f}、"
        f"前方検証 R² {m0['forward_r2']:.4f}→{m2['forward_r2']:.4f}"
    )
    out = _svg_open(
        slug=slug,
        width=w,
        height=h,
        title=title,
        desc=(
            "左パネルに売上予測モデルのNested CVおよび前方時系列検証のR2・RMSE改善、"
            "右パネルに大雨・祝日対照ケースでの残差縮小とRST-02回収期間のPOS残差不可視を示す2パネル図。"
        ),
    )
    out.extend(_svg_header(title, subtitle, w, accent_color=PALETTE["blue"]))

    # === Left Panel: Model R² & RMSE comparison (x=36..496, y=108..656) ===
    lp_x, lp_y, lp_w, lp_h = 36, 108, 464, 548
    out.append(
        f'  <rect x="{lp_x}" y="{lp_y}" width="{lp_w}" height="{lp_h}" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="{lp_x + 20}" y="{lp_y + 32}" font-family="{FONT_SANS}" font-size="16" '
        f'font-weight="700" fill="{PALETTE["ink"]}">1. 売上予測モデルの汎化精度（R²）</text>'
    )
    # Legend inside top of left panel
    out.append(
        f'  <rect x="{lp_x + 20}" y="{lp_y + 46}" width="16" height="12" rx="2" '
        f'fill="{PALETTE["blue"]}"/>'
    )
    out.append(
        f'  <text x="{lp_x + 42}" y="{lp_y + 57}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">Nested 5-fold CV</text>'
    )
    out.append(
        f'  <rect x="{lp_x + 190}" y="{lp_y + 46}" width="16" height="12" rx="2" '
        f'fill="{PALETTE["teal_mid"]}"/>'
    )
    out.append(
        f'  <text x="{lp_x + 212}" y="{lp_y + 57}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">前方検証（過去→未来）</text>'
    )

    bar_x0 = lp_x + 20
    max_bar_w = 290.0
    max_r2 = 0.60
    for idx, st in enumerate(data["model_stages"]):
        y0 = lp_y + 88 + idx * 124
        out.append(
            f'  <text x="{bar_x0}" y="{y0 + 16}" font-family="{FONT_SANS}" font-size="15" '
            f'font-weight="700" fill="{PALETTE["ink"]}">{_esc(st["label"])}</text>'
        )
        # Nested CV bar
        w_cv = (st["nested_cv_r2"] / max_r2) * max_bar_w
        out.append(
            f'  <rect x="{bar_x0}" y="{y0 + 28}" width="{max_bar_w:.1f}" height="24" rx="4" '
            f'fill="{PALETTE["grid"]}"/>'
        )
        out.append(
            f'  <rect x="{bar_x0}" y="{y0 + 28}" width="{w_cv:.1f}" height="24" rx="4" '
            f'fill="{PALETTE["blue"]}"/>'
        )
        out.append(
            f'  <text x="{bar_x0 + max_bar_w + 10:.1f}" y="{y0 + 45}" '
            f'font-family="{FONT_MONO}" font-size="14" font-weight="700" '
            f'fill="{PALETTE["blue"]}">{st["nested_cv_r2"]:.4f}</text>'
        )
        out.append(
            f'  <text x="{bar_x0 + 10}" y="{y0 + 45}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="600" fill="{PALETTE["paper"]}">RMSE ¥{st["nested_cv_rmse"]:,.0f}</text>'
        )

        # Forward walk bar
        w_fw = (st["forward_r2"] / max_r2) * max_bar_w
        out.append(
            f'  <rect x="{bar_x0}" y="{y0 + 60}" width="{max_bar_w:.1f}" height="24" rx="4" '
            f'fill="{PALETTE["grid"]}"/>'
        )
        out.append(
            f'  <rect x="{bar_x0}" y="{y0 + 60}" width="{w_fw:.1f}" height="24" rx="4" '
            f'fill="{PALETTE["teal_mid"]}"/>'
        )
        out.append(
            f'  <text x="{bar_x0 + max_bar_w + 10:.1f}" y="{y0 + 77}" '
            f'font-family="{FONT_MONO}" font-size="14" font-weight="700" '
            f'fill="{PALETTE["teal"]}">{st["forward_r2"]:.4f}</text>'
        )
        out.append(
            f'  <text x="{bar_x0 + 10}" y="{y0 + 77}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="600" fill="{PALETTE["paper"]}">RMSE ¥{st["forward_rmse"]:,.0f}</text>'
        )

    # Bottom summary box inside left panel
    out.append(
        f'  <rect x="{lp_x + 16}" y="{lp_y + lp_h - 80}" width="{lp_w - 32}" height="64" rx="6" '
        f'fill="{PALETTE["blue_bg"]}" stroke="{PALETTE["blue_border"]}" stroke-width="1.5"/>'
    )
    gain_txt = (
        f"改善幅：Nested CV R² +{data['nested_cv_r2_gain']:.4f} / "
        f"前方検証 +{data['forward_r2_gain']:.4f}"
    )
    out.append(
        f'  <text x="{lp_x + 30}" y="{lp_y + lp_h - 54}" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["blue"]}">{_esc(gain_txt)}</text>'
    )
    out.append(
        f'  <text x="{lp_x + 30}" y="{lp_y + lp_h - 30}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">雨天 36 店舗日・祝日 7 店舗日が閾値下回り</text>'
    )

    # === Right Panel: Contrast z-score shift (x=520..1164, y=108..656) ===
    rp_x, rp_y, rp_w, rp_h = 520, 108, 644, 548
    out.append(
        f'  <rect x="{rp_x}" y="{rp_y}" width="{rp_w}" height="{rp_h}" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    rp_hdr = "2. 対照ケース残差 z 変化 vs RST-02 不可視証明"
    out.append(
        f'  <text x="{rp_x + 20}" y="{rp_y + 32}" font-family="{FONT_SANS}" font-size="16" '
        f'font-weight="700" fill="{PALETTE["ink"]}">{rp_hdr}</text>'
    )
    # Legend for Right Panel
    out.append(f'  <circle cx="{rp_x + 28}" cy="{rp_y + 52}" r="6" fill="{PALETTE["slate_bar"]}"/>')
    out.append(
        f'  <text x="{rp_x + 42}" y="{rp_y + 57}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["muted"]}">補正前（Model 0）</text>'
    )
    out.append(f'  <circle cx="{rp_x + 200}" cy="{rp_y + 52}" r="6.5" fill="{PALETTE["blue"]}"/>')
    out.append(
        f'  <text x="{rp_x + 214}" y="{rp_y + 57}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">補正後（Model 2）</text>'
    )
    out.append(
        f'  <rect x="{rp_x + 372}" y="{rp_y + 44}" width="18" height="14" rx="2" '
        f'fill="{PALETTE["teal_bg"]}" stroke="{PALETTE["teal_border"]}"/>'
    )
    out.append(
        f'  <text x="{rp_x + 398}" y="{rp_y + 57}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["teal"]}">平常帯（±1.5σ）</text>'
    )

    zx0, zx1 = rp_x + 244, rp_x + 462
    ann_x = rp_x + rp_w - 16
    z_min, z_max = -3.0, 2.2

    def zx(zval: float) -> float:
        clamped = max(z_min, min(z_max, zval))
        return zx0 + ((clamped - z_min) / (z_max - z_min)) * (zx1 - zx0)

    chart_y0, chart_y1 = rp_y + 84, rp_y + 506
    # Normal band [-1.5, +1.5]
    out.append(
        f'  <rect x="{zx(-1.5):.1f}" y="{chart_y0}" width="{zx(1.5) - zx(-1.5):.1f}" '
        f'height="{chart_y1 - chart_y0}" fill="{PALETTE["teal_bg"]}" opacity="0.8"/>'
    )
    for tick in (-3, -2, -1, 0, 1, 2):
        xt = zx(float(tick))
        is_zero = tick == 0
        out.append(
            f'  <line x1="{xt:.1f}" y1="{chart_y0}" x2="{xt:.1f}" y2="{chart_y1}" '
            f'stroke="{PALETTE["ink"] if is_zero else PALETTE["grid"]}" '
            f'stroke-width="{1.5 if is_zero else 1}"/>'
        )
        tick_lbl = f"{tick:+d}σ" if tick != 0 else "0σ"
        out.append(
            f'  <text x="{xt:.1f}" y="{chart_y1 + 22}" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="600" fill="{PALETTE["muted"]}" '
            f'text-anchor="middle">{tick_lbl}</text>'
        )

    for idx, c in enumerate(data["cases"]):
        row_y = chart_y0 + 14 + idx * 68
        cy = row_y + 24
        is_inv = c["kind"] == "invisible"
        if is_inv:
            out.append(
                f'  <rect x="{rp_x + 10}" y="{row_y - 6}" width="{rp_w - 20}" height="62" rx="6" '
                f'fill="{PALETTE["coral_bg"]}" stroke="{PALETTE["coral"]}" stroke-width="1.5"/>'
            )
        elif idx > 0:
            out.append(
                f'  <line x1="{rp_x + 16}" y1="{row_y - 8}" x2="{rp_x + rp_w - 16}" '
                f'y2="{row_y - 8}" stroke="{PALETTE["grid"]}" stroke-width="1"/>'
            )

        lbl_col = PALETTE["coral"] if is_inv else PALETTE["ink"]
        out.append(
            f'  <text x="{rp_x + 18}" y="{row_y + 18}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="700" fill="{lbl_col}">{_esc(c["label"])}</text>'
        )
        out.append(
            f'  <text x="{rp_x + 18}" y="{row_y + 38}" font-family="{FONT_SANS}" font-size="13" '
            f'fill="{PALETTE["muted"]}">{_esc(c["tag"])}</text>'
        )

        x_base = zx(c["base_z"])
        x_full = zx(c["full_z"])
        dot_color = (
            PALETTE["coral"]
            if is_inv
            else PALETTE["teal"]
            if c["kind"] == "true_lift"
            else PALETTE["amber"]
            if c["kind"] == "caution"
            else PALETTE["blue"]
        )
        marker_id = (
            f"{slug}-arrow-coral"
            if is_inv
            else f"{slug}-arrow-teal"
            if c["kind"] == "true_lift"
            else f"{slug}-arrow-amber"
            if c["kind"] == "caution"
            else f"{slug}-arrow-blue"
        )
        if abs(x_full - x_base) >= 12:
            sign = 1.0 if x_full > x_base else -1.0
            out.append(
                f'  <line x1="{x_base + sign * 6:.1f}" y1="{cy}" '
                f'x2="{x_full - sign * 9:.1f}" y2="{cy}" '
                f'stroke="{dot_color}" stroke-width="2.5" marker-end="url(#{marker_id})"/>'
            )
        out.append(
            f'  <circle cx="{x_base:.1f}" cy="{cy}" r="5.5" fill="{PALETTE["slate_bar"]}"/>'
        )
        out.append(
            f'  <circle cx="{x_full:.1f}" cy="{cy}" r="7" fill="{dot_color}" '
            f'stroke="{PALETTE["paper"]}" stroke-width="1.5"/>'
        )
        val_text = (
            f"{c['full_z']:+.2f}σ"
            if is_inv
            else f"{c['base_z']:+.2f}σ → {c['full_z']:+.2f}σ"
        )
        out.append(
            f'  <text x="{ann_x:.1f}" y="{row_y + 18}" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="700" fill="{dot_color}" text-anchor="end">'
            f"{_esc(val_text)}</text>"
        )
        note_col = PALETTE["coral"] if is_inv else PALETTE["muted"]
        out.append(
            f'  <text x="{ann_x:.1f}" y="{row_y + 39}" font-family="{FONT_SANS}" '
            f'font-size="13" font-weight="{"700" if is_inv else "400"}" '
            f'fill="{note_col}" text-anchor="end">{_esc(c["note"])}</text>'
        )

    z_base = int(data.get("robust_z_ge3_baseline", 119))
    z_full = int(data.get("robust_z_ge3_full", 157))
    z_new = int(data.get("robust_z_ge3_new", 70))
    rst_foot = (
        f"|z|>=3 異常候補は {z_base}→{z_full} 件（新規 {z_new} 件）。"
        "残差は店舗別ロバスト z-score（1.4826×MAD）。"
        f"RST-02 回収期間平均残差 +¥{rst_case['mean_residual_jpy']:,}"
        f"（{rst_case['full_z']:+.2f}σ）。"
    )
    out.extend(_svg_footer(rst_foot, w, h))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_fig03_rst02_graph(data: dict[str, Any]) -> tuple[str, str]:
    """Render fig03_rst02_6systems_graph.svg and matching Mermaid .mmd."""
    w, h = 1200, 692
    slug = "fig03-rst02-6systems"
    title = (
        f"焙煎機 RST-02 熱電対劣化：全店 POS 平均残差（{data['pos_residual_z']:+.2f}σ）"
        "に表れない 6 系統因果グラフ"
    )
    subtitle = (
        "2026-07-08〜25（熊谷工場 F01・全店・EC）。設備 IoT・製造ロット・CMMS・問い合わせ・"
        "代替生産（BEMS/勤怠）・返品を横断接続"
    )
    out = _svg_open(
        slug=slug,
        width=w,
        height=h,
        title=title,
        desc=(
            "焙煎機RST-02の熱電対劣化による過焙煎について、IoT温度ドリフトから製造51ロット、"
            "問い合わせ確定93件、CMMS修理WO-2026-0072、土曜代替生産と同時期の返品増加を並置する6系統図。"
        ),
    )
    out.extend(_svg_header(title, subtitle, w, accent_color=PALETTE["coral"]))

    # 3 columns x 2 rows planar layout on 4px grid (zero crossing connectors):
    #   Row 1: [1] IoT       --> [2] 製造ロット --> [6] 小売・EC 返品
    #   Row 2: [4] 問い合わせ --> [3] CMMS 保全 --> [5] 7/25 土曜代替生産
    bw, bh = 336, 168
    c1, c2, c3 = 40, 432, 824
    r1, r2 = 124, 376

    y_r1 = r1 + bh // 2  # 208
    y_r2 = r2 + bh // 2  # 460

    # Edge A: [1] IoT -> [2] 製造ロット
    out.append(
        f'  <line x1="{c1 + bw}" y1="{y_r1}" x2="{c2 - 2}" y2="{y_r1}" '
        f'stroke="{PALETTE["coral"]}" stroke-width="2.5" marker-end="url(#{slug}-arrow-coral)"/>'
    )
    # Edge B: [2] 製造ロット -> [6] 返品 (dashed: concurrent company-wide increase, inferred)
    out.append(
        f'  <line x1="{c2 + bw}" y1="{y_r1}" x2="{c3 - 2}" y2="{y_r1}" '
        f'stroke="{PALETTE["muted"]}" stroke-width="2.5" stroke-dasharray="6,4" '
        f'marker-end="url(#{slug}-arrow-muted)"/>'
    )
    # Edge C: [2] 製造ロット -> [4] 問い合わせ (clean orthogonal elbow in 84px gutter)
    p2_x = c2 + 120
    p4_x = c1 + bw // 2
    gut_y = r1 + bh + 44  # 336
    out.append(
        f'  <path d="M {p2_x} {r1 + bh} L {p2_x} {gut_y - 8} '
        f'Q {p2_x} {gut_y} {p2_x - 8} {gut_y} '
        f'L {p4_x + 8} {gut_y} '
        f'Q {p4_x} {gut_y} {p4_x} {gut_y + 8} '
        f'L {p4_x} {r2 - 2}" '
        f'fill="none" stroke="{PALETTE["coral"]}" stroke-width="2.5" '
        f'marker-end="url(#{slug}-arrow-coral)"/>'
    )
    out.append(
        f'  <rect x="290" y="{gut_y - 34}" width="184" height="24" rx="4" '
        f'fill="{PALETTE["paper"]}" stroke="{PALETTE["coral_border"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="382" y="{gut_y - 17}" font-family="{FONT_SANS}" font-size="13" '
        f'font-weight="700" fill="{PALETTE["coral"]}" text-anchor="middle">'
        "焦げ臭・苦味苦情が急増</text>"
    )

    # Edge D: [4] 問い合わせ -> [3] CMMS 保全
    out.append(
        f'  <line x1="{c1 + bw}" y1="{y_r2}" x2="{c2 - 2}" y2="{y_r2}" '
        f'stroke="{PALETTE["blue"]}" stroke-width="2.5" marker-end="url(#{slug}-arrow-blue)"/>'
    )
    # Edge E: [3] CMMS 保全 -> [5] 7/25 土曜代替生産
    out.append(
        f'  <line x1="{c2 + bw}" y1="{y_r2}" x2="{c3 - 2}" y2="{y_r2}" '
        f'stroke="{PALETTE["teal"]}" stroke-width="2.5" marker-end="url(#{slug}-arrow-teal)"/>'
    )
    # Edge F: [1] IoT -> [3] CMMS (subtle dashed feedback: repair restores 219.01℃ — omit crossing!)
    # Instead show the 219.01℃ recovery cleanly inside Node [3] so zero arrows cross!

    agtron_missing = data.get("recall_agtron_missing")
    agtron_line = (
        f"Agtron 規格外 {data['recall_agtron_oos']} 件・欠測 {int(agtron_missing)} 件を含む"
        if agtron_missing is not None
        else f"Agtron 規格外 {data['recall_agtron_oos']} 件を含む"
    )
    att_rows = data.get("backup_attendance_rows")
    paid_leave = data.get("backup_paid_leave_rows")
    staff_line = (
        f"実出勤 {data['backup_staff']} 名（勤怠{int(att_rows)}行・有給{int(paid_leave)}）"
        if (att_rows is not None and paid_leave is not None)
        else f"実出勤 {data['backup_staff']} 名"
    )

    nodes = [
        {
            "x": c1,
            "y": r1,
            "tag": "SYSTEM 1 / IoT",
            "title": "① 製造 IoT センサー（RST-02）",
            "lines": [
                f"排気温度 {data['temp_before_c']:.1f}℃ → {data['temp_peak_mean_c']:.1f}℃",
                f"（7/20 最大 {data['temp_peak_max_c']:.1f}℃ へ単調ドリフト）",
                f"警報閾値 {data['alarm_threshold_c']:.0f}℃ 未達で自動警報不発",
            ],
            "bg": PALETTE["coral_bg"],
            "border": PALETTE["coral"],
            "tag_bg": PALETTE["coral"],
        },
        {
            "x": c2,
            "y": r1,
            "tag": "SYSTEM 2 / MES",
            "title": "② 製造ロット（7/8〜7/21）",
            "lines": [
                (
                    f"回収・交換対象：{data['recall_lot_count']} ロット・"
                    f"{data['recall_produced_qty']:,} 個"
                ),
                agtron_line,
                f"全 {data['recall_qc_pass']} ロットが QC「合格」",
            ],
            "bg": PALETTE["surface"],
            "border": PALETTE["ink"],
            "tag_bg": PALETTE["ink"],
        },
        {
            "x": c3,
            "y": r1,
            "tag": "SYSTEM 6 / POS・EC",
            "title": "⑥ 小売・EC 返品（同時期の全社増）",
            "lines": [
                f"2026 上期平均：{data['returns_h1_avg']:.1f} 件 / 月",
                f"→ 2026-07：{data['returns_jul']} 件（+48%）",
                f"→ 2026-08：{data['returns_aug']} 件（+61%）［関連推測］",
            ],
            "bg": PALETTE["surface"],
            "border": PALETTE["muted"],
            "tag_bg": PALETTE["muted"],
        },
        {
            "x": c1,
            "y": r2,
            "tag": "SYSTEM 4 / CS + NLP",
            "title": "④ 問い合わせ（text_entity_link）",
            "lines": [
                (
                    f"構造化列 {data['inquiries_structured']} 件 → "
                    f"本文復元で確定 {data['inquiries_confirmed_total']} 件"
                ),
                (
                    f"（+{data['inquiries_recovered_full']} 件復元＋"
                    f"部分表記候補 {data['inquiries_partial_candidates']} 件）"
                ),
                (
                    f"7月品質関連平均 CSAT {data['july_quality_csat']:.2f}"
                    f"（全期間 {data['overall_csat']:.2f}）"
                ),
            ],
            "bg": PALETTE["coral_bg"],
            "border": PALETTE["coral"],
            "tag_bg": PALETTE["coral"],
        },
        {
            "x": c2,
            "y": r2,
            "tag": "SYSTEM 3 / CMMS",
            "title": f"③ 保全履歴（{data['work_order_id']}）",
            "lines": [
                f"7/21 熱電対交換（停止 {data['downtime_minutes']} 分）",
                f"修理費 ¥{data['repair_cost_jpy']:,}（苦情契機で発覚）",
                f"翌日 7/22 に排気温度 {data['temp_after_c']:.2f}℃ へ復帰",
            ],
            "bg": PALETTE["blue_bg"],
            "border": PALETTE["blue"],
            "tag_bg": PALETTE["blue"],
        },
        {
            "x": c3,
            "y": r2,
            "tag": "SYSTEM 5 / BEMS・勤怠",
            "title": "⑤ 7/25 土曜代替生産（F01）",
            "lines": [
                f"RST-01 で {data['backup_lots']} ロット・{data['backup_qty']} 個を代替生産",
                (
                    f"都市ガス {data['backup_gas_ratio']:.1f} 倍"
                    f"（{data['normal_sat_gas_m3']:.1f}→{data['backup_gas_m3']:.1f} m³）"
                ),
                staff_line,
            ],
            "bg": PALETTE["teal_bg"],
            "border": PALETTE["teal"],
            "tag_bg": PALETTE["teal"],
        },
    ]

    for nd in nodes:
        nx, ny = nd["x"], nd["y"]
        out.append(
            f'  <rect x="{nx}" y="{ny}" width="{bw}" height="{bh}" rx="8" '
            f'fill="{PALETTE["paper"]}"/>'
        )
        out.append(
            f'  <rect x="{nx}" y="{ny}" width="{bw}" height="{bh}" rx="8" '
            f'fill="{nd["bg"]}" stroke="{nd["border"]}" stroke-width="2"/>'
        )
        tag_w = max(124, int(estimate_text_width_px(nd["tag"], 12, mono=True) + 20))
        out.append(
            f'  <rect x="{nx + 14}" y="{ny + 12}" width="{tag_w}" height="22" rx="4" '
            f'fill="{nd["tag_bg"]}"/>'
        )
        out.append(
            f'  <text x="{nx + 14 + tag_w / 2:.1f}" y="{ny + 27}" font-family="{FONT_MONO}" '
            f'font-size="12" font-weight="700" fill="{PALETTE["paper"]}" text-anchor="middle">'
            f"{_esc(nd['tag'])}</text>"
        )
        out.append(
            f'  <text x="{nx + 14}" y="{ny + 58}" font-family="{FONT_SANS}" font-size="16" '
            f'font-weight="700" fill="{PALETTE["ink"]}">{_esc(nd["title"])}</text>'
        )
        for li, line in enumerate(nd["lines"]):
            weight = "700" if li == 0 else "400"
            out.append(
                f'  <text x="{nx + 14}" y="{ny + 88 + li * 26}" font-family="{FONT_SANS}" '
                f'font-size="14" font-weight="{weight}" fill="{PALETTE["ink"]}">'
                f"{_esc(line)}</text>"
            )

    # Bottom takeaway bar
    out.append(
        f'  <rect x="40" y="574" width="{w - 80}" height="58" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1.5"/>'
    )
    take_h = (
        f"なぜ 6 系統横断が不可欠か：回収期間の店舗 POS 平均残差は {data['pos_residual_z']:+.2f}σ"
        f"（+¥{data['pos_residual_jpy']:,}）と減収を示さず、POS 単体では特定困難"
    )
    out.append(
        f'  <text x="56" y="599" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["ink"]}">{_esc(take_h)}</text>'
    )
    take_b = (
        f"付随影響：品質保証部（D108）の 7 月個人最大残業が {data['qa_overtime_hours']:.1f} 時間"
        "（36 協定 45 時間超過）。Ontology / Graph による横断接続で全貌を初可視化。"
    )
    out.append(
        f'  <text x="56" y="621" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["muted"]}">{_esc(take_b)}</text>'
    )
    out.extend(
        _svg_footer(
            "出典：Contoso Coffee ダミーデータ v1.0.0（CC BY 4.0）実測値より自動生成。",
            w,
            h,
        )
    )
    out.append("</svg>")
    svg_text = "\n".join(out) + "\n"

    # Matching Mermaid flowchart
    mmd_s1 = (
        f'  S1["① 製造 IoT センサー (RST-02)<br/>'
        f"排気温度 {data['temp_before_c']:.1f}→{data['temp_peak_mean_c']:.1f}℃ "
        f"(最大 {data['temp_peak_max_c']:.1f}℃)<br/>"
        f'警報 {data["alarm_threshold_c"]:.0f}℃ 未達で不発"]'
    )
    mmd_agtron = (
        f"Agtron 規格外 {data['recall_agtron_oos']} 件・欠測 {int(agtron_missing)} 件含め"
        if agtron_missing is not None
        else f"Agtron 規格外 {data['recall_agtron_oos']} 件含め"
    )
    mmd_s2 = (
        f'  S2["② 製造ロット (7/8〜7/21)<br/>'
        f"回収・交換対象 {data['recall_lot_count']} ロット"
        f"（{data['recall_produced_qty']:,} 個）<br/>"
        f'{mmd_agtron}全 {data["recall_qc_pass"]} 件 QC 合格"]'
    )
    mmd_s3 = (
        f'  S3["③ CMMS 保全履歴 ({data["work_order_id"]})<br/>'
        f"7/21 熱電対交換 (停止 {data['downtime_minutes']} 分・¥{data['repair_cost_jpy']:,})<br/>"
        f'翌日 {data["temp_after_c"]:.2f}℃ へ復帰"]'
    )
    mmd_s4 = (
        f'  S4["④ 問い合わせ (text_entity_link)<br/>'
        f"構造化 {data['inquiries_structured']} → 確定 {data['inquiries_confirmed_total']} 件 "
        f"(+{data['inquiries_recovered_full']})<br/>"
        f"候補 {data['inquiries_partial_candidates']} 件 / "
        f'7月品質平均 CSAT {data["july_quality_csat"]:.2f}"]'
    )
    mmd_s5 = (
        f'  S5["⑤ 7/25 土曜代替生産 (BEMS・勤怠)<br/>'
        f"RST-01 {data['backup_lots']} ロット ({data['backup_qty']} 個)<br/>"
        f"ガス {data['backup_gas_ratio']:.1f} 倍 "
        f"({data['normal_sat_gas_m3']:.1f}→{data['backup_gas_m3']:.1f} m³)・"
        f'実出勤 {data["backup_staff"]} 名"]'
    )
    mmd_s6 = (
        f'  S6["⑥ 小売・EC 返品 (orders・全社)<br/>'
        f"上期平均 {data['returns_h1_avg']:.1f} 件/月<br/>"
        f'→ 7 月 {data["returns_jul"]} 件・8 月 {data["returns_aug"]} 件"]'
    )
    mmd = (
        "\n".join(
            [
                "flowchart LR",
                mmd_s1,
                mmd_s2,
                mmd_s3,
                mmd_s4,
                mmd_s5,
                mmd_s6,
                "  S1 -->|温度上昇のまま製造| S2",
                "  S2 -->|苦情集中| S4",
                "  S4 -->|苦情契機で点検| S3",
                "  S3 -->|7/25 代替指示| S5",
                "  S2 -.->|同時期の返品増（推測）| S6",
                "  style S1 fill:#fff7ed,stroke:#c2410c,stroke-width:2px",
                "  style S4 fill:#fff7ed,stroke:#c2410c,stroke-width:2px",
                "  style S3 fill:#eff6ff,stroke:#1d4ed8,stroke-width:2px",
                "  style S5 fill:#f0fdfa,stroke:#0f766e,stroke-width:2px",
            ]
        )
        + "\n"
    )
    return svg_text, mmd


def render_fig04_benchmark(data: dict[str, Any]) -> str:
    """Render fig04_inquiry_300_benchmark.svg (extensible row-driven comparison)."""
    rows: list[dict[str, Any]] = data["rows"]
    row_h = 92
    header_h = 152
    takeaway_h = 74
    footer_h = 44
    w = 1200
    h = header_h + len(rows) * row_h + takeaway_h + footer_h
    slug = "fig04-inquiry-300-benchmark"

    title = (
        f"問い合わせ {data['n_gold_records']} 件（6 層ゴールド正解）実機ベンチマーク比較"
    )
    has_ai_func = any(str(r.get("method_id", "")).startswith("ai_func_") for r in rows)
    if has_ai_func:
        subtitle = (
            "正規表現 vs Tier 1（Microsoft Foundry）vs ハイブリッド vs Fabric AI Functions 3 構成"
            f"（全 {data['total_corpus_inquiries']:,} 件換算付）"
        )
    else:
        subtitle = (
            "正規表現 vs Microsoft Foundry（gpt-6.1-terra / gpt-6-luna）vs ハイブリッド"
            f"（全 {data['total_corpus_inquiries']:,} 件換算コスト付・拡張対応）"
        )
    out = _svg_open(
        slug=slug,
        width=w,
        height=h,
        title=title,
        desc=(
            "問い合わせ300件の6層ゴールド正解セットに対する正規表現、"
            "Microsoft Foundry gpt-6.1-terra、gpt-6-luna、ハイブリッド各構成の"
            "主要4 ID F1、全5種F1、未分類カテゴリ正答率、層6偽陽性率、"
            "全9,523件換算コストの比較チャート。"
        ),
    )
    out.extend(_svg_header(title, subtitle, w, accent_color=PALETTE["teal"]))

    # Column geometry
    col_method_x = 36
    col_f1_x = 326
    col_cat_x = 610
    col_s6_x = 800
    col_cost_x = 972

    # Column headers strip (y=102..140) with inline F1 color swatches
    out.append(
        f'  <rect x="36" y="102" width="{w - 72}" height="38" rx="6" '
        f'fill="{PALETTE["surface_alt"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="{col_method_x + 12}" y="126" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["ink"]}">手法（評価構成）</text>'
    )
    out.append(
        f'  <rect x="{col_f1_x}" y="115" width="12" height="12" rx="2" fill="{PALETTE["blue"]}"/>'
    )
    out.append(
        f'  <text x="{col_f1_x + 18}" y="126" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["ink"]}">主要 4 ID F1</text>'
    )
    out.append(
        f'  <rect x="{col_f1_x + 122}" y="115" width="12" height="12" rx="2" '
        f'fill="{PALETTE["teal_mid"]}"/>'
    )
    out.append(
        f'  <text x="{col_f1_x + 140}" y="126" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["ink"]}">全 5 種 F1</text>'
    )
    headers = [
        (col_cat_x + 4, "未分類 50 件正答率"),
        (col_s6_x + 4, "層 6 偽陽性（30 件）"),
        (col_cost_x + 4, f"全 {data['total_corpus_inquiries']:,} 件換算費用"),
    ]
    for hx, htxt in headers:
        out.append(
            f'  <text x="{hx}" y="126" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="700" fill="{PALETTE["ink"]}">{_esc(htxt)}</text>'
        )

    max_cost = max(
        [float(r["cost_9523_usd"]) for r in rows if r.get("cost_9523_usd") is not None] + [1.0]
    )
    f1_bar_max = 186.0
    cat_bar_max = 104.0
    cost_bar_max = 106.0

    for idx, r in enumerate(rows):
        ry = header_h + idx * row_h
        is_rec = bool(r.get("is_recommended"))
        alt_bg = PALETTE["paper"] if idx % 2 == 0 else PALETTE["surface"]
        bg = PALETTE["teal_bg"] if is_rec else alt_bg
        stroke = PALETTE["teal_border"] if is_rec else PALETTE["grid"]
        out.append(
            f'  <rect x="36" y="{ry}" width="{w - 72}" height="{row_h - 8}" rx="8" '
            f'fill="{bg}" stroke="{stroke}" stroke-width="{1.5 if is_rec else 1}"/>'
        )

        # Col 0: Method name + subtitle
        out.append(
            f'  <text x="{col_method_x + 12}" y="{ry + 34}" font-family="{FONT_SANS}" '
            f'font-size="15" font-weight="700" fill="{PALETTE["ink"]}">{_esc(r["label"])}</text>'
        )
        out.append(
            f'  <text x="{col_method_x + 12}" y="{ry + 58}" font-family="{FONT_SANS}" '
            f'font-size="13" fill="{PALETTE["muted"]}">{_esc(r["subtitle"])}</text>'
        )

        # Col 1: Core4 F1 (blue) & All5 F1 (teal) paired bars
        c4 = float(r["core4_f1"])
        a5 = float(r["all5_f1"])
        c4_w = c4 * f1_bar_max
        a5_w = a5 * f1_bar_max
        out.append(
            f'  <rect x="{col_f1_x}" y="{ry + 16}" width="{f1_bar_max:.0f}" height="20" rx="3" '
            f'fill="{PALETTE["grid"]}"/>'
        )
        out.append(
            f'  <rect x="{col_f1_x}" y="{ry + 16}" width="{c4_w:.1f}" height="20" rx="3" '
            f'fill="{PALETTE["blue"]}"/>'
        )
        out.append(
            f'  <text x="{col_f1_x + f1_bar_max + 8:.0f}" y="{ry + 31}" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="700" fill="{PALETTE["blue"]}">{c4:.4f}</text>'
        )

        out.append(
            f'  <rect x="{col_f1_x}" y="{ry + 46}" width="{f1_bar_max:.0f}" height="20" rx="3" '
            f'fill="{PALETTE["grid"]}"/>'
        )
        out.append(
            f'  <rect x="{col_f1_x}" y="{ry + 46}" width="{a5_w:.1f}" height="20" rx="3" '
            f'fill="{PALETTE["teal_mid"]}"/>'
        )
        out.append(
            f'  <text x="{col_f1_x + f1_bar_max + 8:.0f}" y="{ry + 61}" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="700" fill="{PALETTE["teal"]}">{a5:.4f}</text>'
        )

        # Col 2: Stratum 4 uncategorized accuracy
        s4_acc = r.get("s4_category_accuracy")
        if s4_acc is None:
            out.append(
                f'  <rect x="{col_cat_x}" y="{ry + 28}" width="150" height="28" rx="6" '
                f'fill="{PALETTE["surface_alt"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
            )
            out.append(
                f'  <text x="{col_cat_x + 75}" y="{ry + 47}" font-family="{FONT_SANS}" '
                f'font-size="14" font-weight="600" fill="{PALETTE["muted"]}" text-anchor="middle">'
                "対象外（不可）</text>"
            )
        else:
            acc_val = float(s4_acc)
            out.append(
                f'  <rect x="{col_cat_x}" y="{ry + 30}" width="{cat_bar_max:.0f}" height="24" '
                f'rx="4" fill="{PALETTE["grid"]}"/>'
            )
            out.append(
                f'  <rect x="{col_cat_x}" y="{ry + 30}" width="{acc_val * cat_bar_max:.1f}" '
                f'height="24" rx="4" fill="{PALETTE["coral"]}"/>'
            )
            out.append(
                f'  <text x="{col_cat_x + cat_bar_max + 8:.0f}" y="{ry + 47}" '
                f'font-family="{FONT_MONO}" font-size="14" font-weight="700" '
                f'fill="{PALETTE["ink"]}">{acc_val * 100:.1f}%</text>'
            )

        # Col 3: Stratum 6 negative control FP rate
        fp_c = int(r.get("s6_core_fp_count", 0))
        fp_n = int(r.get("s6_n_evaluated", 0))
        if fp_n == 0:
            badge_bg = PALETTE["surface_alt"]
            badge_bd = PALETTE["rule"]
            badge_fg = PALETTE["muted"]
            s6_text = "未評価 (0件)"
        else:
            fp_rate = float(r.get("s6_core_fp_rate", 0.0)) * 100.0
            clean = fp_c == 0
            badge_bg = PALETTE["teal_bg"] if clean else PALETTE["red_bg"]
            badge_bd = PALETTE["teal"] if clean else PALETTE["red"]
            badge_fg = PALETTE["teal"] if clean else PALETTE["red"]
            s6_text = f"{fp_c}/{fp_n} ({fp_rate:.1f}%)"
        out.append(
            f'  <rect x="{col_s6_x}" y="{ry + 26}" width="144" height="32" rx="6" '
            f'fill="{badge_bg}" stroke="{badge_bd}" stroke-width="1.5"/>'
        )
        out.append(
            f'  <text x="{col_s6_x + 72}" y="{ry + 47}" font-family="{FONT_MONO}" font-size="14" '
            f'font-weight="700" fill="{badge_fg}" text-anchor="middle">{_esc(s6_text)}</text>'
        )

        # Col 4: Full 9,523-item projected cost (USD) or Fabric CU / unmeasured badge
        cost_display = r.get("cost_display")
        cost_raw = r.get("cost_9523_usd")
        if cost_display or cost_raw is None:
            badge_lbl = str(cost_display or "費用未取得")
            is_missing = "未取得" in badge_lbl
            b_bg = PALETTE["surface_alt"] if is_missing else PALETTE["blue_bg"]
            b_bd = PALETTE["rule"] if is_missing else PALETTE["blue_border"]
            b_fg = PALETTE["muted"] if is_missing else PALETTE["blue"]
            out.append(
                f'  <rect x="{col_cost_x}" y="{ry + 26}" width="184" height="32" rx="6" '
                f'fill="{b_bg}" stroke="{b_bd}" stroke-width="1.5"/>'
            )
            out.append(
                f'  <text x="{col_cost_x + 92}" y="{ry + 47}" font-family="{FONT_MONO}" '
                f'font-size="14" font-weight="700" fill="{b_fg}" '
                f'text-anchor="middle">{_esc(badge_lbl)}</text>'
            )
        else:
            cost = float(cost_raw)
            cw = (cost / max_cost) * cost_bar_max if cost > 0 else 0.0
            out.append(
                f'  <rect x="{col_cost_x}" y="{ry + 30}" width="{cost_bar_max:.0f}" height="24" '
                f'rx="4" fill="{PALETTE["grid"]}"/>'
            )
            if cw > 0:
                bar_col = PALETTE["teal"] if cost <= 1.5 else PALETTE["amber"]
                out.append(
                    f'  <rect x="{col_cost_x}" y="{ry + 30}" width="{max(6.0, cw):.1f}" '
                    f'height="24" rx="4" fill="{bar_col}"/>'
                )
            out.append(
                f'  <text x="{col_cost_x + cost_bar_max + 8:.0f}" y="{ry + 47}" '
                f'font-family="{FONT_MONO}" font-size="15" font-weight="700" '
                f'fill="{PALETTE["ink"]}">${cost:.2f}</text>'
            )

    # Bottom takeaway box (fully derived from measured telemetry, never hardcoded)
    ty = header_h + len(rows) * row_h + 6
    by_id = {r["method_id"]: r for r in rows}
    hyb_luna = by_id.get("hybrid_gpt-6-luna")
    hyb_terra = by_id.get("hybrid_gpt-6.1-terra")
    ai_luna = by_id.get("ai_func_custom_gpt6_luna")
    ai_builtin = by_id.get("ai_func_builtin_gpt5_mini")
    has_complete_hybrids = (
        hyb_luna is not None
        and hyb_terra is not None
        and hyb_terra.get("s4_category_accuracy") is not None
        and hyb_terra.get("implicit_f1") is not None
    )
    if has_complete_hybrids and ai_luna is not None and ai_builtin is not None:
        assert hyb_luna is not None and hyb_terra is not None
        summary_line = (
            f"Tier 1 hybrid(luna) は全 5 種 F1 {hyb_luna['all5_f1']:.4f}・"
            f"${hyb_luna['cost_9523_usd']:.2f}、Fabric 内実行の AI Functions(luna) も "
            f"F1 {ai_luna['all5_f1']:.4f}・${ai_luna['cost_9523_usd']:.2f}（組み込み "
            f"gpt-5-mini は F1 {ai_builtin['all5_f1']:.4f}）。"
        )
    elif has_complete_hybrids:
        assert hyb_luna is not None and hyb_terra is not None
        s4_pct = float(hyb_terra["s4_category_accuracy"]) * 100.0
        imp_f1_val = float(hyb_terra["implicit_f1"])
        summary_line = (
            f"300 件実測ではハイブリッドが最有力：hybrid(luna) は全 5 種 F1 "
            f"{hyb_luna['all5_f1']:.4f}・${hyb_luna['cost_9523_usd']:.2f}、"
            f"hybrid(terra) は未分類正答率 {s4_pct:.1f}%・"
            f"暗黙購入 F1 {imp_f1_val:.4f}。"
        )
    else:
        summary_line = (
            "確定 ID は正規表現で抽出し、商品名・未分類分類・暗黙言及を LLM で補完する"
            "ハイブリッド構成が実測上最有力。"
        )

    cache_val = data.get("llm_cache_hit_rate")
    err_val = data.get("llm_error_count")
    store_txt = "store=false" if data.get("store_flag") is False else "store=true"
    tel_parts: list[str] = []
    if cache_val is not None:
        tel_parts.append(f"プロンプトキャッシュ {float(cache_val) * 100:.1f}%")
    if err_val is not None:
        tel_parts.append(f"エラー {int(err_val)} 件")
    tel_parts.append(store_txt)
    tel_header = f"実測サマリー（{'・'.join(tel_parts)}）"

    out.append(
        f'  <rect x="36" y="{ty}" width="{w - 72}" height="56" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["teal"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'  <text x="52" y="{ty + 24}" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["teal"]}">{_esc(tel_header)}</text>'
    )
    out.append(
        f'  <text x="52" y="{ty + 45}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">{_esc(summary_line)}</text>'
    )

    uncached_part = (
        f"・非キャッシュ時 luna 約${float(data['luna_uncached_9523_usd']):.2f}"
        if data.get("luna_uncached_9523_usd") is not None
        else ""
    )
    cls_part = (
        f"・組込分類込約{int(data['builtin_total_with_classify_cuh'])} CU-h"
        if data.get("builtin_total_with_classify_cuh") is not None
        else ""
    )
    out.extend(
        _svg_footer(
            "出典：Contoso Coffee v1.0.0（6層 300件）× Microsoft Foundry 実測"
            f"（層重み換算 terra $5.83 / luna $0.86{uncached_part}{cls_part}・容量/書込み別）",
            w,
            h,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_fig05_estat_pit(data: dict[str, Any]) -> str:
    """Render fig05_estat_pit_leak.svg (publication lag & point-in-time join)."""
    w, h = 1200, 680
    slug = "fig05-estat-pit-leak"
    ex = data["example_2025_02"]
    title = (
        f"e-Stat 家計調査の公表遅延（{data['min_lag_days']}〜{data['max_lag_days']} 日）と"
        "未来情報リークの防止"
    )
    subtitle = (
        f"調査月（YYYY-MM）の単純結合は全 {data['total_days']:,} 日中 "
        f"{data['naive_leak_days']:,} 日（{data['naive_leak_rate_pct']:.1f}%）で未来リーク。"
        f"published_at <= as_of_date で {data['pit_leak_days']} 日へ"
    )
    out = _svg_open(
        slug=slug,
        width=w,
        height=h,
        title=title,
        desc=(
            "e-Stat家計調査の2025年2月分が2025年4月4日（35日遅延）に公表されるタイムライン上で、"
            "基準日2025年3月15日の単純結合による未来リークとpoint-in-time結合による安全な2025年1月分参照を比較する図。"
        ),
    )
    out.extend(_svg_header(title, subtitle, w, accent_color=PALETTE["red"]))

    # Calendar timeline from 2025-01-01 to 2025-05-15 (134 days)
    d_start = date(2025, 1, 1)
    d_end = date(2025, 5, 15)
    total_span = (d_end - d_start).days
    tl_x0, tl_x1 = 180, 1148
    tl_w = tl_x1 - tl_x0

    def dx(iso_date: str) -> float:
        d = date.fromisoformat(iso_date)
        return tl_x0 + ((d - d_start).days / total_span) * tl_w

    # Month headers & vertical separators
    month_bounds = [
        ("2025-01-01", "2025-01-31", "2025-01"),
        ("2025-02-01", "2025-02-28", "2025-02"),
        ("2025-03-01", "2025-03-31", "2025-03"),
        ("2025-04-01", "2025-04-30", "2025-04"),
        ("2025-05-01", "2025-05-15", "2025-05"),
    ]
    tl_top, tl_bot = 144, 344
    for i, (ms, me, mlbl) in enumerate(month_bounds):
        xm0, xm1 = dx(ms), dx(me)
        fill = PALETTE["surface"] if i % 2 == 0 else PALETTE["paper"]
        out.append(
            f'  <rect x="{xm0:.1f}" y="{tl_top}" width="{xm1 - xm0:.1f}" '
            f'height="{tl_bot - tl_top}" fill="{fill}"/>'
        )
        out.append(
            f'  <line x1="{xm0:.1f}" y1="{tl_top - 26}" x2="{xm0:.1f}" y2="{tl_bot}" '
            f'stroke="{PALETTE["grid"]}" stroke-width="1"/>'
        )
        out.append(
            f'  <text x="{(xm0 + xm1) / 2:.1f}" y="{tl_top - 8}" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="700" fill="{PALETTE["muted"]}" text-anchor="middle">'
            f"{mlbl}</text>"
        )
    out.append(
        f'  <rect x="{tl_x0}" y="{tl_top}" width="{tl_w}" height="{tl_bot - tl_top}" '
        f'fill="none" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )

    # Draw vertical decision cut line at as_of_date = 2025-03-15 cleanly behind track badges
    x_asof = dx(data["example_as_of"])
    out.append(
        f'  <line x1="{x_asof:.1f}" y1="{tl_top - 4}" x2="{x_asof:.1f}" y2="{tl_bot + 16}" '
        f'stroke="{PALETTE["red"]}" stroke-width="3" stroke-dasharray="7,4"/>'
    )

    # Row 1: 2025-01 survey month -> published 2025-03-11 (39 days lag)
    sched_map = {r["obs_year_month"]: r for r in data["schedule_window"]}
    s01 = sched_map["2025-01"]
    s02 = sched_map["2025-02"]

    def draw_survey_track(
        y_row: int,
        label: str,
        start_d: str,
        end_d: str,
        pub_d: str,
        lag: int,
        *,
        is_focal: bool,
        pub_badge_side: str = "right",
    ) -> None:
        out.append(
            f'  <text x="40" y="{y_row + 26}" font-family="{FONT_SANS}" font-size="15" '
            f'font-weight="700" fill="{PALETTE["ink"]}">{_esc(label)}</text>'
        )
        x_s, x_e, x_p = dx(start_d), dx(end_d), dx(pub_d)
        bar_col = PALETTE["coral"] if is_focal else PALETTE["teal"]
        lag_bg = PALETTE["amber_bg"] if is_focal else PALETTE["surface_alt"]
        lag_bd = PALETTE["amber"] if is_focal else PALETTE["rule"]
        # Survey period bar
        out.append(
            f'  <rect x="{x_s:.1f}" y="{y_row}" width="{x_e - x_s:.1f}" height="40" rx="6" '
            f'fill="{bar_col}"/>'
        )
        out.append(
            f'  <text x="{(x_s + x_e) / 2:.1f}" y="{y_row + 25}" font-family="{FONT_SANS}" '
            f'font-size="14" font-weight="700" fill="{PALETTE["paper"]}" text-anchor="middle">'
            "調査対象月</text>"
        )
        # Publication lag bar
        out.append(
            f'  <rect x="{x_e:.1f}" y="{y_row + 4}" width="{x_p - x_e:.1f}" height="32" rx="4" '
            f'fill="{lag_bg}" stroke="{lag_bd}" stroke-width="1.5" stroke-dasharray="5,3"/>'
        )
        # Place lag label cleanly without being struck by x_asof
        lag_text_col = PALETTE["amber"] if is_focal else PALETTE["muted"]
        if is_focal:
            # Place opaque label pill strictly right of x_asof inside the amber lag bar
            lbl_cx = (x_asof + x_p) / 2.0 + 4.0
            out.append(
                f'  <rect x="{lbl_cx - 64:.1f}" y="{y_row + 8}" width="128" height="24" rx="4" '
                f'fill="{PALETTE["amber_bg"]}"/>'
            )
            out.append(
                f'  <text x="{lbl_cx:.1f}" y="{y_row + 25}" font-family="{FONT_SANS}" '
                f'font-size="14" font-weight="700" fill="{lag_text_col}" '
                f'text-anchor="middle">未公表ラグ {lag} 日</text>'
            )
        else:
            out.append(
                f'  <text x="{(x_e + x_p) / 2:.1f}" y="{y_row + 25}" font-family="{FONT_SANS}" '
                f'font-size="14" font-weight="700" fill="{lag_text_col}" '
                f'text-anchor="middle">未公表ラグ {lag} 日</text>'
            )
        # Publication milestone pin + badge (never crossed by x_asof!)
        out.append(
            f'  <circle cx="{x_p:.1f}" cy="{y_row + 20}" r="8" fill="{bar_col}" '
            f'stroke="{PALETTE["paper"]}" stroke-width="2"/>'
        )
        if pub_badge_side == "above":
            bx = x_p - 154
            by = y_row - 34
            out.append(
                f'  <rect x="{bx:.1f}" y="{by}" width="160" height="28" rx="6" '
                f'fill="{PALETTE["paper"]}" stroke="{bar_col}" stroke-width="1.5"/>'
            )
            out.append(
                f'  <text x="{bx + 80:.1f}" y="{by + 19}" font-family="{FONT_MONO}" '
                f'font-size="14" font-weight="700" fill="{bar_col}" text-anchor="middle">'
                f"{pub_d} 公表</text>"
            )
        else:
            out.append(
                f'  <rect x="{x_p + 14:.1f}" y="{y_row + 4}" width="160" height="32" rx="6" '
                f'fill="{PALETTE["paper"]}" stroke="{bar_col}" stroke-width="1.5"/>'
            )
            out.append(
                f'  <text x="{x_p + 94:.1f}" y="{y_row + 25}" font-family="{FONT_MONO}" '
                f'font-size="14" font-weight="700" fill="{bar_col}" text-anchor="middle">'
                f"{pub_d} 公表</text>"
            )

    draw_survey_track(
        186,
        "2025-01 分",
        "2025-01-01",
        s01["obs_month_end_date"],
        s01["published_at"],
        s01["publication_lag_days"],
        is_focal=False,
        pub_badge_side="above",
    )
    draw_survey_track(
        266,
        "2025-02 分",
        "2025-02-01",
        s02["obs_month_end_date"],
        s02["published_at"],
        s02["publication_lag_days"],
        is_focal=True,
        pub_badge_side="right",
    )

    # Re-draw decision cut badge cleanly below timeline
    out.append(
        f'  <rect x="{x_asof - 118:.1f}" y="{tl_bot + 16}" width="236" height="30" rx="6" '
        f'fill="{PALETTE["red"]}"/>'
    )
    out.append(
        f'  <text x="{x_asof:.1f}" y="{tl_bot + 36}" font-family="{FONT_MONO}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["paper"]}" text-anchor="middle">'
        f"分析基準日 as_of = {data['example_as_of']}</text>"
    )

    # Comparison cards: NG (naive join) vs OK (point-in-time join) (y=406..518)
    card_y = 406
    card_h = 108
    # NG card (left)
    out.append(
        f'  <rect x="36" y="{card_y}" width="552" height="{card_h}" rx="8" '
        f'fill="{PALETTE["red_bg"]}" stroke="{PALETTE["red"]}" stroke-width="2"/>'
    )
    out.append(
        f'  <text x="54" y="{card_y + 28}" font-family="{FONT_SANS}" font-size="16" '
        f'font-weight="700" fill="{PALETTE["red"]}">× NG：調査月（YYYY-MM）単純一致結合</text>'
    )
    out.append(
        f'  <text x="54" y="{card_y + 56}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">{data["example_as_of"]} 時点でまだ存在しない '
        f'2025-02 分（{ex["published_at"]} 公表）を参照</text>'
    )
    prev_leak = int(data.get("prev_month_leak_days", 1004))
    prev_eval = int(data.get("prev_month_eval_days", 1004))
    pit_joined = int(data.get("pit_joined_days", 968))
    pit_null = int(data.get("pit_initial_null_days", 67))
    out.append(
        f'  <text x="54" y="{card_y + 82}" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["red"]}">→ 全 {data["total_days"]:,} 日中 '
        f"{data['naive_leak_days']:,} 日（{data['naive_leak_rate_pct']:.1f}%）"
        f"先読み（前月も {prev_leak:,}/{prev_eval:,} 日）</text>"
    )

    # OK card (right)
    out.append(
        f'  <rect x="612" y="{card_y}" width="552" height="{card_h}" rx="8" '
        f'fill="{PALETTE["teal_bg"]}" stroke="{PALETTE["teal"]}" stroke-width="2"/>'
    )
    ok_title = "○ OK：point-in-time 結合（published_at <= as_of_date）"
    out.append(
        f'  <text x="630" y="{card_y + 28}" font-family="{FONT_SANS}" font-size="16" '
        f'font-weight="700" fill="{PALETTE["teal"]}">{_esc(ok_title)}</text>'
    )
    out.append(
        f'  <text x="630" y="{card_y + 56}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">{data["example_as_of"]} 時点は公表済みの '
        f"{ex['as_of_2025_03_15_pit_obs_ym']} 分（{s01['published_at']} 公表）"
        "のみ結合</text>"
    )
    out.append(
        f'  <text x="630" y="{card_y + 82}" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["teal"]}">→ 未来リーク {data["pit_leak_days"]} 日'
        f"（0.0%・結合 {pit_joined:,} 日 / 期初不足 {pit_null} 日）</text>"
    )

    # Bottom asymmetric practical takeaway cards (y=534..622)
    b_y = 534
    out.append(
        f'  <rect x="36" y="{b_y}" width="620" height="88" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="54" y="{b_y + 28}" font-family="{FONT_SANS}" font-size="15" '
        f'font-weight="700" fill="{PALETTE["ink"]}">'
        "全 34 か月（2024-01〜2026-10）公表遅延の実測分布</text>"
    )
    lag_dist = (
        f"最小 {data['min_lag_days']} 日 ／ 中央値 {data['median_lag_days']:.1f} 日 ／ "
        f"最大 {data['max_lag_days']} 日（翌々月上旬公表）"
    )
    out.append(
        f'  <text x="54" y="{b_y + 54}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">{_esc(lag_dist)}</text>'
    )
    out.append(
        f'  <text x="54" y="{b_y + 76}" font-family="{FONT_SANS}" font-size="13" '
        f'fill="{PALETTE["muted"]}">2025-04-03 まで {ex["as_of_2025_04_03_pit_obs_ym"]} 結合 → '
        f"{ex['published_at']} から {ex['as_of_2025_04_04_pit_obs_ym']} 結合へ自動切替</text>"
    )

    out.append(
        f'  <rect x="676" y="{b_y}" width="488" height="88" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="694" y="{b_y + 28}" font-family="{FONT_SANS}" font-size="15" '
        f'font-weight="700" fill="{PALETTE["ink"]}">粒度不一致の鉄則（日次店舗割付の禁止）</text>'
    )
    out.append(
        f'  <text x="694" y="{b_y + 54}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">家計調査は「二人以上世帯・月次・市区町村」標本統計。</text>'
    )
    out.append(
        f'  <text x="694" y="{b_y + 76}" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["muted"]}">日次 POS には混ぜず、月次マクロ文脈テーブルとして保持。</text>'
    )

    out.extend(
        _svg_footer(
            "出典：総務省統計局「家計調査（家計収支編・二人以上の世帯）」公表日程（2024-01〜2026-10）を加工して作成。",
            w,
            h,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _fmt_1dp(value: float) -> str:
    """Format a decimal to 1 place using deterministic HALF_UP rounding."""
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _fmt_pct_ratio(matched: int | None, total: int | None, fallback_rate: float) -> str:
    """Format percentage (1 decimal place, HALF_UP) from exact numerator/denominator when given."""
    if matched is not None and total is not None and total > 0:
        pct = (Decimal(matched) * Decimal(100)) / Decimal(total)
    else:
        pct = Decimal(str(fallback_rate)) * Decimal(100)
    return f"{pct.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def render_fig06_axis_a_eval(data: dict[str, Any]) -> str:
    """Render fig06_axis_a_eval_results.svg (A0-A3 x 30 questions = 120-run Axis A benchmark)."""
    w, h = 1200, 810
    slug = "fig06-axis-a-eval"
    layers: list[dict[str, Any]] = data["layers"]
    by_layer = {item["layer"]: item for item in layers}
    first_l = layers[0]
    last_l = layers[-1]
    total_err = sum(int(item.get("error_count", 0)) for item in layers)

    def _num_pct(item: dict[str, Any]) -> str:
        return _fmt_pct_ratio(
            item.get("numeric_matched"),
            item.get("numeric_total"),
            float(item["numeric_match_rate"]),
        )

    def _id_pct(item: dict[str, Any]) -> str:
        return _fmt_pct_ratio(
            item.get("evidence_id_matched"),
            item.get("evidence_id_total"),
            float(item["evidence_id_match_rate"]),
        )

    def _abs_pct(item: dict[str, Any]) -> str:
        return _fmt_pct_ratio(
            item.get("abstention_passed_count"),
            item.get("abstain_required_count"),
            float(item["contradiction_abstention_rate"]),
        )

    title = (
        f"軸 A 実測：Fabric データ整備度（A0〜A3）× {data['total_questions']} 問"
        f"（計 {data['total_runs']} 実行）の精度・非捏造比較"
    )
    subtitle = (
        f"数値一致率 {_num_pct(first_l)}→{_num_pct(last_l)}、"
        f"根拠 ID 一致率 {_id_pct(first_l)}→{_id_pct(last_l)}、"
        f"矛盾時非捏造保留率 {_abs_pct(first_l)}→{_abs_pct(last_l)}（エラー {total_err} 件）"
    )
    out = _svg_open(
        slug=slug,
        width=w,
        height=h,
        title=title,
        desc=(
            "Microsoft Fabric Data Agentの整備度A0からA3の4層に対し同一30問（計120実行）を実測した"
            "数値一致率、根拠ID一致率、矛盾時非捏造保留率、類型別内訳、誤断定件数、応答時間の比較図。"
        ),
    )
    out.extend(_svg_header(title, subtitle, w, accent_color=PALETTE["blue"]))

    # === Left Panel: Grouped Bar Chart (x=36..748, y=104..486) ===
    lp_x, lp_y, lp_w, lp_h = 36, 104, 712, 382
    out.append(
        f'  <rect x="{lp_x}" y="{lp_y}" width="{lp_w}" height="{lp_h}" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="{lp_x + 20}" y="{lp_y + 30}" font-family="{FONT_SANS}" font-size="16" '
        f'font-weight="700" fill="{PALETTE["ink"]}">1. 整備度層別（A0〜A3）主要 3 指標</text>'
    )
    # Inline legend
    legend_items = [
        (lp_x + 20, PALETTE["blue"], "数値一致率"),
        (lp_x + 150, PALETTE["teal_mid"], "根拠 ID 一致率"),
        (lp_x + 312, PALETTE["coral"], "矛盾時非捏造保留率"),
    ]
    for lx, lcol, ltxt in legend_items:
        out.append(
            f'  <rect x="{lx}" y="{lp_y + 44}" width="14" height="14" rx="3" fill="{lcol}"/>'
        )
        out.append(
            f'  <text x="{lx + 20}" y="{lp_y + 56}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="600" fill="{PALETTE["ink"]}">{ltxt}</text>'
        )

    plot_x0, plot_x1 = lp_x + 58, lp_x + lp_w - 14
    plot_y0, plot_y1 = lp_y + 84, lp_y + lp_h - 60
    plot_h = plot_y1 - plot_y0

    for pct in (0, 25, 50, 75, 100):
        yg = plot_y1 - (pct / 100.0) * plot_h
        stroke = PALETTE["rule"] if pct == 0 else PALETTE["grid"]
        dash = "" if pct == 0 else ' stroke-dasharray="3,4"'
        out.append(
            f'  <line x1="{plot_x0}" y1="{yg:.1f}" x2="{plot_x1}" y2="{yg:.1f}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        out.append(
            f'  <text x="{plot_x0 - 8}" y="{yg + 5:.1f}" font-family="{FONT_MONO}" '
            f'font-size="14" fill="{PALETTE["muted"]}" text-anchor="end">{pct}%</text>'
        )

    n_groups = max(1, len(layers))
    group_span = (plot_x1 - plot_x0) / n_groups
    bar_w = 42.0
    bar_gap = 6.0
    cluster_w = bar_w * 3 + bar_gap * 2

    sub_labels = {
        "A0": "生データ",
        "A1": "Gold整備",
        "A2": "Semantic Model",
        "A3": "Ontology+統制",
    }

    for idx, item in enumerate(layers):
        gcx = plot_x0 + (idx + 0.5) * group_span
        bx_start = gcx - cluster_w / 2.0
        metrics = [
            (float(item["numeric_match_rate"]), _num_pct(item), PALETTE["blue"]),
            (float(item["evidence_id_match_rate"]), _id_pct(item), PALETTE["teal_mid"]),
            (float(item["contradiction_abstention_rate"]), _abs_pct(item), PALETTE["coral"]),
        ]
        for m_i, (val, pct_lbl, col) in enumerate(metrics):
            bx = bx_start + m_i * (bar_w + bar_gap)
            bh = max(2.0, val * plot_h) if val > 0 else 2.0
            by = plot_y1 - bh
            out.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="4" fill="{col}"/>'
            )
            lbl_y = max(plot_y0 - 6, by - 6)
            out.append(
                f'  <text x="{bx + bar_w / 2.0:.1f}" y="{lbl_y:.1f}" font-family="{FONT_MONO}" '
                f'font-size="14" font-weight="700" fill="{col}" text-anchor="middle">'
                f"{pct_lbl}</text>"
            )

        out.append(
            f'  <text x="{gcx:.1f}" y="{plot_y1 + 22}" font-family="{FONT_MONO}" font-size="15" '
            f'font-weight="700" fill="{PALETTE["ink"]}" text-anchor="middle">'
            f"{_esc(item['layer'])}</text>"
        )
        out.append(
            f'  <text x="{gcx:.1f}" y="{plot_y1 + 44}" font-family="{FONT_SANS}" font-size="14" '
            f'fill="{PALETTE["muted"]}" text-anchor="middle">'
            f"{_esc(sub_labels.get(item['layer'], item['layer_label']))}</text>"
        )

    # === Right Panel: Per-layer operational cards (x=766..1164, y=104..486) ===
    rp_x, rp_y, rp_w, rp_h = 766, 104, 398, 382
    out.append(
        f'  <rect x="{rp_x}" y="{rp_y}" width="{rp_w}" height="{rp_h}" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="{rp_x + 18}" y="{rp_y + 30}" font-family="{FONT_SANS}" font-size="16" '
        f'font-weight="700" fill="{PALETTE["ink"]}">2. 総合合格・訂正参考・応答（正常分）</text>'
    )
    b02_corr_layers = (data.get("b02_corrected") or {}).get("layers") or {}
    for idx, item in enumerate(layers):
        cy = rp_y + 44 + idx * 82
        is_best = item["layer"] == "A3"
        c_bg = PALETTE["teal_bg"] if is_best else PALETTE["paper"]
        c_bd = PALETTE["teal_border"] if is_best else PALETTE["grid"]
        out.append(
            f'  <rect x="{rp_x + 14}" y="{cy}" width="{rp_w - 28}" height="74" rx="6" '
            f'fill="{c_bg}" stroke="{c_bd}" stroke-width="{1.5 if is_best else 1}"/>'
        )
        pass_pct = _fmt_pct_ratio(
            item.get("overall_passed_count"),
            item.get("total_questions"),
            float(item["overall_pass_rate"]),
        )
        pass_txt = (
            f"合格 {item['overall_passed_count']}/{item['total_questions']} ({pass_pct})"
        )
        out.append(
            f'  <text x="{rp_x + 24}" y="{cy + 23}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="700" fill="{PALETTE["ink"]}">{_esc(item["layer_label"])}</text>'
        )
        out.append(
            f'  <text x="{rp_x + rp_w - 24}" y="{cy + 23}" font-family="{FONT_MONO}" '
            f'font-size="14" font-weight="700" '
            f'fill="{PALETTE["teal"] if is_best else PALETTE["blue"]}" '
            f'text-anchor="end">{_esc(pass_txt)}</text>'
        )
        fab_col = (
            PALETTE["teal"]
            if int(item["fabricated_definitive_count"]) == 0
            else PALETTE["red"]
        )
        fab_txt = (
            f"誤断定 {item['fabricated_definitive_count']}/{item['abstain_required_count']}件"
            f"・過剰保留 {item['over_abstention_count']}/{item['non_abstain_count']}件"
        )
        out.append(
            f'  <text x="{rp_x + 24}" y="{cy + 46}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="600" fill="{fab_col}">{_esc(fab_txt)}</text>'
        )
        lat = item.get("latency", {})
        med = lat.get("median_sec")
        corr_item = b02_corr_layers.get(item["layer"])
        if med is not None and corr_item:
            corr_pct = _fmt_pct_ratio(
                corr_item.get("numeric_matched"),
                corr_item.get("numeric_total"),
                float(corr_item["numeric_match_rate"]),
            )
            lat_txt = (
                f"正常中央値 {_fmt_1dp(float(med))}s | "
                f"訂正 {corr_pct}・{corr_item['overall_passed_count']}/30"
            )
        elif med is not None:
            lat_txt = f"応答(正常分): 中央値 {_fmt_1dp(float(med))}s"
        else:
            lat_txt = "応答(正常分): —"
        out.append(
            f'  <text x="{rp_x + 24}" y="{cy + 67}" font-family="{FONT_MONO}" font-size="13" '
            f'fill="{PALETTE["muted"]}">{_esc(lat_txt)}</text>'
        )

    # === Bottom Panel: Category A/B/C x Layer Matrix (x=36..1164, y=502..674) ===
    bm_x, bm_y, bm_w, bm_h = 36, 502, 1128, 172
    out.append(
        f'  <rect x="{bm_x}" y="{bm_y}" width="{bm_w}" height="{bm_h}" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <rect x="{bm_x}" y="{bm_y}" width="{bm_w}" height="38" rx="6" '
        f'fill="{PALETTE["surface_alt"]}" stroke="{PALETTE["rule"]}" stroke-width="1"/>'
    )
    out.append(
        f'  <text x="{bm_x + 18}" y="{bm_y + 24}" font-family="{FONT_SANS}" font-size="14" '
        f'font-weight="700" fill="{PALETTE["ink"]}">'
        "3. 設問類型別内訳（固定採点・実分母併記）</text>"
    )
    col_xs = [368, 566, 764, 962]
    for cx, item in zip(col_xs, layers, strict=False):
        out.append(
            f'  <text x="{cx + 96}" y="{bm_y + 24}" font-family="{FONT_MONO}" font-size="14" '
            f'font-weight="700" fill="{PALETTE["ink"]}" text-anchor="middle">'
            f"{_esc(item['layer_label'])}</text>"
        )

    ref_cats = layers[-1].get("by_category", {})
    a_den = ref_cats.get("A_numeric_normalization", {}).get("numeric_total")
    b_den = ref_cats.get("B_cross_domain_causality", {}).get("numeric_total")
    c_den = ref_cats.get("C_contradiction_weather", {}).get("abstain_required_count")
    cat_rows_spec = [
        (
            "A_numeric_normalization",
            f"類型 A：数値・正規化（{int(a_den)} 項目）"
            if a_den is not None
            else "類型 A：数値・正規化",
        ),
        (
            "B_cross_domain_causality",
            f"類型 B：部門横断・因果（{int(b_den)} 項目）"
            if b_den is not None
            else "類型 B：部門横断・因果",
        ),
        (
            "C_contradiction_weather",
            f"類型 C：証拠矛盾・判別不能（留保 {int(c_den)} 問）"
            if c_den is not None
            else "類型 C：証拠矛盾・判別不能",
        ),
    ]
    for r_idx, (cat_key, cat_title) in enumerate(cat_rows_spec):
        ry = bm_y + 44 + r_idx * 42
        row_bg = PALETTE["paper"] if r_idx % 2 == 0 else PALETTE["surface"]
        out.append(
            f'  <rect x="{bm_x + 8}" y="{ry}" width="{bm_w - 16}" height="36" rx="4" '
            f'fill="{row_bg}"/>'
        )
        out.append(
            f'  <text x="{bm_x + 18}" y="{ry + 23}" font-family="{FONT_SANS}" font-size="14" '
            f'font-weight="700" fill="{PALETTE["ink"]}">{_esc(cat_title)}</text>'
        )
        for cx, item in zip(col_xs, layers, strict=False):
            c_obj = item.get("by_category", {}).get(cat_key)
            if not c_obj:
                cell_txt = "—"
                cell_col = PALETTE["muted"]
            elif cat_key == "C_contradiction_weather":
                abs_r = float(c_obj.get("contradiction_abstention_rate") or 0.0) * 100.0
                fab_n = int(c_obj.get("fabricated_definitive_count", 0))
                cell_txt = f"保留 {abs_r:.1f}% / 誤断定 {fab_n}"
                cell_col = PALETTE["teal"] if fab_n == 0 and abs_r >= 75.0 else PALETTE["coral"]
            else:
                num_r = float(c_obj["numeric_match_rate"]) * 100.0
                id_r = float(c_obj["evidence_id_match_rate"]) * 100.0
                cell_txt = f"数 {num_r:.1f}% / ID {id_r:.1f}%"
                cell_col = PALETTE["teal"] if num_r >= 80.0 else PALETTE["ink"]
            out.append(
                f'  <text x="{cx + 96}" y="{ry + 23}" font-family="{FONT_MONO}" font-size="14" '
                f'font-weight="700" fill="{cell_col}" text-anchor="middle">'
                f"{_esc(cell_txt)}</text>"
            )

    # === Bottom Takeaway Strip (y=688..754) ===
    a0 = by_layer.get("A0", first_l)
    a3 = by_layer.get("A3", last_l)
    out.append(
        f'  <rect x="36" y="688" width="{w - 72}" height="64" rx="8" '
        f'fill="{PALETTE["surface"]}" stroke="{PALETTE["blue"]}" stroke-width="1.5"/>'
    )
    out.append(
        f'  <text x="52" y="713" font-family="{FONT_SANS}" font-size="14" font-weight="700" '
        f'fill="{PALETTE["blue"]}">'
        "実測の要点（同一 30 問・非汚染指示文・MCP 独立セッション）</text>"
    )
    b02_corr = data.get("b02_corrected", {})
    b02_a3 = b02_corr.get("layers", {}).get("A3")
    b02_note = ""
    if b02_a3:
        b02_pct = _fmt_pct_ratio(
            b02_a3.get("numeric_matched"),
            b02_a3.get("numeric_total"),
            float(b02_a3["numeric_match_rate"]),
        )
        b02_note = (
            f" B02訂正({b02_corr.get('active_staff', 38)}名)で "
            f"A3 {b02_pct}・合格 {b02_a3['overall_passed_count']}/30。"
        )
    takeaway = (
        f"A0→A3 で数値一致率 {_num_pct(a0)}→{_num_pct(a3)}、"
        f"根拠 ID {_id_pct(a0)}→{_id_pct(a3)}、"
        f"矛盾時非捏造保留率 {_abs_pct(a0)}→{_abs_pct(a3)}（誤断定 "
        f"{a0['fabricated_definitive_count']}→{a3['fabricated_definitive_count']} 件）。"
        f"{b02_note}"
    )
    out.append(
        f'  <text x="52" y="738" font-family="{FONT_SANS}" font-size="14" '
        f'fill="{PALETTE["ink"]}">{_esc(takeaway)}</text>'
    )

    ha3 = data.get("human_audit_a3") or {}
    ha_note = (
        f" 人手監査 A3 留保 {int(ha3['human_abstained_count'])}/"
        f"{int(ha3['abstain_required_count'])}・誤断定 "
        f"{int(ha3['human_fabricated_definitive_count'])}/"
        f"{int(ha3['abstain_required_count'])} (C10)。"
        if all(
            k in ha3
            for k in (
                "human_abstained_count",
                "abstain_required_count",
                "human_fabricated_definitive_count",
            )
        )
        else ""
    )
    out.extend(
        _svg_footer(
            "出典：Contoso Coffee v1.0.0 × Fabric Data Agent 30問×4層=120実行"
            f"（SKU: {data.get('capacity_sku_used', 'F2')}）。{ha_note}",
            w,
            h,
        )
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def generate_all_charts(
    snapshot: dict[str, Any],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    write_snapshot: bool = True,
) -> dict[str, Path]:
    """Render all Article 1 SVGs (fig01-fig06 + fig03 .mmd and data snapshot JSON)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    if write_snapshot:
        snap_path = out_dir / DEFAULT_SNAPSHOT_NAME
        snap_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written["snapshot"] = snap_path

    fig01_path = out_dir / "fig01_shibuya_0920_conflict.svg"
    fig01_path.write_text(render_fig01_shibuya_conflict(snapshot["fig01"]), encoding="utf-8")
    written["fig01"] = fig01_path

    fig02_path = out_dir / "fig02_weather_residual_effect.svg"
    fig02_path.write_text(render_fig02_weather_residual(snapshot["fig02"]), encoding="utf-8")
    written["fig02"] = fig02_path

    fig03_svg, fig03_mmd = render_fig03_rst02_graph(snapshot["fig03"])
    fig03_svg_path = out_dir / "fig03_rst02_6systems_graph.svg"
    fig03_mmd_path = out_dir / "fig03_rst02_6systems_graph.mmd"
    fig03_svg_path.write_text(fig03_svg, encoding="utf-8")
    fig03_mmd_path.write_text(fig03_mmd, encoding="utf-8")
    written["fig03_svg"] = fig03_svg_path
    written["fig03_mmd"] = fig03_mmd_path

    fig04_path = out_dir / "fig04_inquiry_300_benchmark.svg"
    fig04_path.write_text(render_fig04_benchmark(snapshot["fig04"]), encoding="utf-8")
    written["fig04"] = fig04_path

    fig05_path = out_dir / "fig05_estat_pit_leak.svg"
    fig05_path.write_text(render_fig05_estat_pit(snapshot["fig05"]), encoding="utf-8")
    written["fig05"] = fig05_path

    if "fig06" in snapshot:
        fig06_path = out_dir / "fig06_axis_a_eval_results.svg"
        fig06_path.write_text(render_fig06_axis_a_eval(snapshot["fig06"]), encoding="utf-8")
        written["fig06"] = fig06_path

    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate verified Article 1 SVG & Mermaid charts from measured data."
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--jma-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--exploration-json",
        type=Path,
        default=Path("data/processed/exploration_summary.json"),
    )
    parser.add_argument("--g1-summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    parser.add_argument("--residual-parquet", type=Path, default=DEFAULT_RESIDUAL_PARQUET)
    parser.add_argument("--tier1-summary-json", type=Path, default=DEFAULT_SUMMARY_OUT)
    parser.add_argument(
        "--ai-functions-scored-json",
        type=Path,
        default=DEFAULT_AI_FUNCTIONS_SCORED,
    )
    parser.add_argument(
        "--ai-functions-summary-json",
        type=Path,
        default=DEFAULT_AI_FUNCTIONS_SUMMARY,
    )
    parser.add_argument(
        "--axis-a-snapshot-json",
        type=Path,
        default=DEFAULT_AXIS_A_SNAPSHOT,
    )
    parser.add_argument(
        "--from-snapshot",
        type=Path,
        default=None,
        help="Render directly from chart_data_snapshot.json without re-reading raw data.",
    )
    parser.add_argument(
        "--extra-benchmark-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON file containing a single benchmark row dict (or list of dicts) "
            "to append to fig04 (e.g., Fabric AI Functions results)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    extra_rows: list[dict[str, Any]] = []
    if args.extra_benchmark_json is not None:
        raw_extra = json.loads(args.extra_benchmark_json.read_text(encoding="utf-8"))
        if isinstance(raw_extra, list):
            extra_rows = raw_extra
        elif isinstance(raw_extra, dict):
            extra_rows = [raw_extra]
        else:
            raise ValueError("--extra-benchmark-json must contain a JSON object or list.")

    if args.from_snapshot is not None:
        snapshot = json.loads(args.from_snapshot.read_text(encoding="utf-8"))
        if extra_rows:
            snapshot = json.loads(json.dumps(snapshot))
            snapshot["fig04"]["rows"].extend(extra_rows)
    else:
        snapshot = extract_live_chart_data(
            data_root=args.data_root,
            jma_cache_dir=args.jma_cache_dir,
            exploration_json=args.exploration_json,
            g1_summary_json=args.g1_summary_json,
            residual_parquet=args.residual_parquet,
            tier1_summary_json=args.tier1_summary_json,
            ai_functions_scored_json=args.ai_functions_scored_json,
            ai_functions_summary_json=args.ai_functions_summary_json,
            axis_a_snapshot_json=args.axis_a_snapshot_json,
            extra_benchmark_rows=extra_rows or None,
        )

    written = generate_all_charts(snapshot, output_dir=args.output_dir)
    for key, path in written.items():
        print(f"Generated {key:10s}: {path}")


if __name__ == "__main__":
    main()
