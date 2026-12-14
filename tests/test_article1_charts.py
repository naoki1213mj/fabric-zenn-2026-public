"""Automated verification tests for Article 1 SVG & Mermaid chart generation."""

from __future__ import annotations

import copy
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from scripts.charts.generate_article1_charts import (
    DEFAULT_AI_FUNCTIONS_SCORED,
    DEFAULT_AXIS_A_SNAPSHOT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SNAPSHOT_NAME,
    _fmt_pct_ratio,
    build_ai_functions_benchmark_rows,
    extract_live_chart_data,
    generate_all_charts,
    render_fig01_shibuya_conflict,
    render_fig04_benchmark,
    render_fig06_axis_a_eval,
    resolve_jma_cache_dir,
    resolve_processed_file,
)
from scripts.nlp.run_tier1_benchmark import DEFAULT_SUMMARY_OUT, resolve_data_root

SVG_NS = "{http://www.w3.org/2000/svg}"
CHART_FILES = (
    "fig01_shibuya_0920_conflict.svg",
    "fig02_weather_residual_effect.svg",
    "fig03_rst02_6systems_graph.svg",
    "fig04_inquiry_300_benchmark.svg",
    "fig05_estat_pit_leak.svg",
    "fig06_axis_a_eval_results.svg",
)

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ARM subscription path", re.compile(r"/subscriptions/[0-9a-f-]{8,}", re.IGNORECASE)),
    ("ARM resource group path", re.compile(r"/resourceGroups/", re.IGNORECASE)),
    ("Azure OpenAI hostname", re.compile(r"\.openai\.azure\.com", re.IGNORECASE)),
    ("Foundry endpoint hostname", re.compile(r"\.services\.ai\.azure\.com", re.IGNORECASE)),
    ("Custom PyPI index URL", re.compile(r"https?://[^\s'\"]+/pypi/simple", re.IGNORECASE)),
    ("UV index env variable", re.compile(r"UV_DEFAULT_INDEX", re.IGNORECASE)),
    ("Email / UPN address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("Article 2 reference", re.compile(r"記事\s*[2２]|Article\s*2", re.IGNORECASE)),
    (
        "Raw UUID (potential tenant/subscription ID)",
        re.compile(
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
            re.IGNORECASE,
        ),
    ),
)


def _load_snapshot() -> dict[str, Any]:
    snap_path = DEFAULT_OUTPUT_DIR / DEFAULT_SNAPSHOT_NAME
    assert snap_path.is_file(), f"Missing chart snapshot: {snap_path}"
    return json.loads(snap_path.read_text(encoding="utf-8"))


def _parse_svg(svg_text: str) -> ET.Element:
    root = ET.fromstring(svg_text)
    assert root.tag == f"{SVG_NS}svg"
    return root


def _assert_svg_accessibility_typography_and_bounds(svg_text: str, filename: str) -> None:
    root = _parse_svg(svg_text)
    assert root.attrib.get("role") == "img", f"{filename}: missing role='img'"
    labelledby = (root.attrib.get("aria-labelledby") or "").split()
    assert len(labelledby) == 2, f"{filename}: expected 2 aria-labelledby IDs"

    children = list(root)
    assert children[0].tag == f"{SVG_NS}title", f"{filename}: <title> must be first child"
    assert children[1].tag == f"{SVG_NS}desc", f"{filename}: <desc> must be second child"
    assert children[0].attrib.get("id") == labelledby[0]
    assert children[1].attrib.get("id") == labelledby[1]
    assert (children[0].text or "").strip()
    assert (children[1].text or "").strip()

    vb_parts = [float(p) for p in root.attrib["viewBox"].split()]
    assert len(vb_parts) == 4
    _, _, vb_w, vb_h = vb_parts
    assert vb_w >= 1000 and vb_h >= 500

    assert "Noto Sans JP" in svg_text, f"{filename}: missing Japanese font fallback"

    text_nodes = root.findall(f".//{SVG_NS}text")
    assert len(text_nodes) >= 10, f"{filename}: unexpectedly few text nodes"
    body_count = 0
    for node in text_nodes:
        fs = float(node.attrib.get("font-size", "0"))
        assert fs >= 12.0, f"{filename}: text '{node.text}' font-size {fs} < 12px"
        if fs >= 14.0:
            body_count += 1
        x = float(node.attrib["x"])
        y = float(node.attrib["y"])
        assert 0 <= x <= vb_w, f"{filename}: text x={x} out of viewBox [0,{vb_w}]"
        assert 0 <= y <= vb_h, f"{filename}: text y={y} out of viewBox [0,{vb_h}]"
    assert body_count / len(text_nodes) >= 0.65, (
        f"{filename}: expected majority of text labels >= 14px"
    )


def test_all_article1_charts_exist_accessible_and_well_formed() -> None:
    for fname in CHART_FILES:
        path = DEFAULT_OUTPUT_DIR / fname
        assert path.is_file(), f"Missing generated chart: {path}"
        _assert_svg_accessibility_typography_and_bounds(path.read_text(encoding="utf-8"), fname)

    mmd_path = DEFAULT_OUTPUT_DIR / "fig03_rst02_6systems_graph.mmd"
    assert mmd_path.is_file()
    mmd_text = mmd_path.read_text(encoding="utf-8")
    assert mmd_text.startswith("flowchart LR")


def test_every_chart_number_matches_measured_snapshot() -> None:
    snap = _load_snapshot()

    # Fig 01: 2026-09-20 S03 CL0040
    f1_svg = (DEFAULT_OUTPUT_DIR / "fig01_shibuya_0920_conflict.svg").read_text(encoding="utf-8")
    d1 = snap["fig01"]
    assert d1["store_regular_open_time"] == "08:00"
    assert d1["all_period_rain16_conflict_2v2_days"] == 23
    assert d1["all_period_rain16_missing_bems_att_pos_days"] == 6
    assert d1["all_period_rain16_no_pos_att_days"] == 3
    assert d1["gold_median_energy_ratio_pct"] == pytest.approx(18.96)
    for token in (
        d1["date"],
        d1["store_id"],
        d1["closure_id"],
        f"通常開店{d1['store_regular_open_time']}",
        f"{d1['tokyo_precip_mm']:.1f}",
        d1["hvac_stop_log_id"],
        d1["hvac_stop_time"],
        f"{d1['energy_17_21_kwh']:.2f}",
        f"{d1['energy_ratio_pct']:.1f}%",
        f"{d1['gold_median_energy_ratio_pct']:.2f}%",
        d1["last_order_id"],
        d1["last_order_time"],
        f"{d1['all_period_rain16_store_days']} 店舗日",
        f"{d1['all_period_rain16_conflict_days']} 店舗日",
        f"{d1['all_period_rain16_conflict_2v2_days']} 店舗日",
        f"{d1['all_period_rain16_after_orders']} 件",
    ):
        assert token in f1_svg, f"fig01 missing measured token: {token}"
    for ev in [p for p in d1["pos_events"] if p["after_16h"]]:
        assert ev["order_id"] in f1_svg
        assert f"¥{ev['amount_jpy']:,}" in f1_svg
    for sh in d1["late_shifts"]:
        assert sh["employee_id"] in f1_svg
        assert sh["clock_out"] in f1_svg

    # Fig 02: Weather residual improvement & contrast cases
    f2_svg = (DEFAULT_OUTPUT_DIR / "fig02_weather_residual_effect.svg").read_text(encoding="utf-8")
    d2 = snap["fig02"]
    assert d2["robust_z_ge3_baseline"] == 119
    assert d2["robust_z_ge3_full"] == 157
    assert d2["robust_z_ge3_new"] == 70
    assert f"{d2['n_open_store_days']:,}" in f2_svg
    assert f"{d2['robust_z_ge3_baseline']}→{d2['robust_z_ge3_full']}" in f2_svg
    assert f"新規 {d2['robust_z_ge3_new']} 件" in f2_svg
    assert "1.4826×MAD" in f2_svg
    for st in d2["model_stages"]:
        assert f"{st['nested_cv_r2']:.4f}" in f2_svg
        assert f"{st['forward_r2']:.4f}" in f2_svg
        assert f"¥{st['nested_cv_rmse']:,.0f}" in f2_svg
        assert f"¥{st['forward_rmse']:,.0f}" in f2_svg
    for c in d2["cases"]:
        assert f"{c['full_z']:+.2f}σ" in f2_svg
        if c["kind"] != "invisible":
            assert f"{c['base_z']:+.2f}σ" in f2_svg
        else:
            assert f"¥{c['mean_residual_jpy']:,}" in f2_svg

    # Fig 03: RST-02 6-system causal graph (SVG + Mermaid)
    f3_svg = (DEFAULT_OUTPUT_DIR / "fig03_rst02_6systems_graph.svg").read_text(encoding="utf-8")
    f3_mmd = (DEFAULT_OUTPUT_DIR / "fig03_rst02_6systems_graph.mmd").read_text(encoding="utf-8")
    d3 = snap["fig03"]
    assert d3["backup_staff"] == 38
    assert d3["backup_attendance_rows"] == 40
    assert d3["backup_paid_leave_rows"] == 2
    assert d3["recall_agtron_missing"] == 11
    assert 'stroke-dasharray="6,4"' in f3_svg
    assert "S2 -.->|同時期の返品増（推測）| S6" in f3_mmd
    for token in (
        f"{d3['temp_before_c']:.1f}",
        f"{d3['temp_peak_mean_c']:.1f}",
        f"{d3['temp_peak_max_c']:.1f}",
        f"{d3['alarm_threshold_c']:.0f}",
        f"{d3['recall_lot_count']} ロット",
        f"{d3['recall_produced_qty']:,}",
        d3["work_order_id"],
        f"{d3['downtime_minutes']} 分",
        f"¥{d3['repair_cost_jpy']:,}",
        f"{d3['inquiries_structured']}",
        f"{d3['inquiries_confirmed_total']} 件",
        f"{d3['inquiries_partial_candidates']} 件",
        f"{d3['july_quality_csat']:.2f}",
        f"{d3['backup_gas_ratio']:.1f} 倍",
        f"{d3['backup_gas_m3']:.1f}",
        f"{d3['backup_staff']} 名",
        f"{d3['returns_h1_avg']:.1f}",
        f"{d3['returns_jul']} 件",
        f"{d3['returns_aug']} 件",
    ):
        assert token in f3_svg, f"fig03 SVG missing token: {token}"
        assert token in f3_mmd, f"fig03 Mermaid missing token: {token}"
    assert f"{d3['pos_residual_z']:+.2f}σ" in f3_svg
    assert f"{d3['qa_overtime_hours']:.1f}" in f3_svg

    # Fig 04: 300-item inquiry benchmark (Tier 0 + Tier 1 + Fabric AI Functions 3 configs)
    f4_svg = (DEFAULT_OUTPUT_DIR / "fig04_inquiry_300_benchmark.svg").read_text(encoding="utf-8")
    d4 = snap["fig04"]
    assert d4["luna_uncached_9523_usd"] == pytest.approx(2.62)
    assert d4["builtin_total_with_classify_cuh"] == 121
    assert f"{d4['n_gold_records']} 件" in f4_svg
    assert f"{d4['total_corpus_inquiries']:,}" in f4_svg
    assert "主要 4 ID F1" in f4_svg
    assert f"${d4['luna_uncached_9523_usd']:.2f}" in f4_svg
    assert f"{d4['builtin_total_with_classify_cuh']} CU-h" in f4_svg
    method_ids = {r["method_id"] for r in d4["rows"]}
    for required_ai in (
        "ai_func_builtin_gpt5_mini",
        "ai_func_custom_gpt61_terra",
        "ai_func_custom_gpt6_luna",
    ):
        assert required_ai in method_ids, f"fig04 missing Fabric AI Functions row: {required_ai}"
    for row in d4["rows"]:
        assert row["label"] in f4_svg
        assert f"{row['core4_f1']:.4f}" in f4_svg
        assert f"{row['all5_f1']:.4f}" in f4_svg
        if row["s4_category_accuracy"] is not None:
            assert f"{row['s4_category_accuracy'] * 100:.1f}%" in f4_svg
        assert f"{row['s6_core_fp_count']}/{row['s6_n_evaluated']}" in f4_svg
        if row.get("cost_display"):
            assert row["cost_display"] in f4_svg
        else:
            assert f"${row['cost_9523_usd']:.2f}" in f4_svg

    # Fig 05: e-Stat PIT lag
    f5_svg = (DEFAULT_OUTPUT_DIR / "fig05_estat_pit_leak.svg").read_text(encoding="utf-8")
    d5 = snap["fig05"]
    assert d5["prev_month_leak_days"] == 1004
    assert d5["prev_month_eval_days"] == 1004
    assert d5["pit_joined_days"] == 968
    assert d5["pit_initial_null_days"] == 67
    ex = d5["example_2025_02"]
    for token in (
        f"{d5['min_lag_days']}〜{d5['max_lag_days']} 日",
        f"{d5['median_lag_days']:.1f} 日",
        f"{d5['total_days']:,} 日",
        f"{d5['naive_leak_days']:,} 日",
        f"{d5['naive_leak_rate_pct']:.1f}%",
        f"{d5['prev_month_leak_days']:,}/{d5['prev_month_eval_days']:,}",
        f"{d5['pit_joined_days']:,} 日",
        f"{d5['pit_initial_null_days']} 日",
        f"{d5['pit_leak_days']} 日",
        d5["example_as_of"],
        ex["published_at"],
        f"{ex['publication_lag_days']} 日",
    ):
        assert token in f5_svg, f"fig05 missing token: {token}"

    # Fig 06: Axis A (A0-A3 x 30 = 120 runs) evaluation comparison
    f6_svg = (DEFAULT_OUTPUT_DIR / "fig06_axis_a_eval_results.svg").read_text(encoding="utf-8")
    d6 = snap["fig06"]
    assert d6["b02_corrected"]["active_staff"] == 38
    assert d6["b02_corrected"]["layers"]["A3"]["numeric_matched"] == 85
    assert d6["b02_corrected"]["layers"]["A3"]["overall_passed_count"] == 11
    for tok in (
        "82.5%",
        "11/30",
        "55.3%",
        "正常中央値",
        "32 項目",
        "47 項目",
        "留保 8 問",
        "人手監査 A3 留保 7/8",
    ):
        assert tok in f6_svg, f"fig06 SVG missing token: {tok}"
    assert "各 10 問" not in f6_svg

    # XML-escaping check for store_regular_open_time in fig01 SVG
    d1_special = copy.deepcopy(d1)
    d1_special["store_regular_open_time"] = "08:00 & <09:00>"
    f1_escaped = render_fig01_shibuya_conflict(d1_special)
    _parse_svg(f1_escaped)
    assert "08:00 &amp; &lt;09:00&gt;" in f1_escaped
    assert f"{d6['total_questions']} 問" in f6_svg
    assert f"{d6['total_runs']} 実行" in f6_svg
    assert len(d6["layers"]) == 4
    for layer_item in d6["layers"]:
        assert layer_item["layer"] in f6_svg
        assert (
            _fmt_pct_ratio(
                layer_item["numeric_matched"],
                layer_item["numeric_total"],
                layer_item["numeric_match_rate"],
            )
            in f6_svg
        )
        assert (
            _fmt_pct_ratio(
                layer_item["evidence_id_matched"],
                layer_item["evidence_id_total"],
                layer_item["evidence_id_match_rate"],
            )
            in f6_svg
        )
        assert (
            _fmt_pct_ratio(
                layer_item["abstention_passed_count"],
                layer_item["abstain_required_count"],
                layer_item["contradiction_abstention_rate"],
            )
            in f6_svg
        )
        assert f"誤断定 {layer_item['fabricated_definitive_count']}/" in f6_svg
        assert f"合格 {layer_item['overall_passed_count']}/{layer_item['total_questions']}" in (
            f6_svg
        )
    # Also verify render_fig06_axis_a_eval reproduces committed SVG deterministically
    assert render_fig06_axis_a_eval(d6) == f6_svg


def test_fig04_extensible_with_fabric_ai_functions_row() -> None:
    snap = _load_snapshot()
    d4_base = snap["fig04"]
    base_svg = render_fig04_benchmark(d4_base)
    base_h = float(_parse_svg(base_svg).attrib["height"])

    d4_ext = copy.deepcopy(d4_base)
    d4_ext["rows"].append(
        {
            "method_id": "fabric_ai_functions",
            "label": "Fabric AI Functions",
            "subtitle": "Microsoft Fabric 内蔵 LLM",
            "is_recommended": False,
            "core4_f1": 0.9850,
            "all5_f1": 0.9720,
            "product_f1": 0.9550,
            "s4_category_accuracy": 0.88,
            "s4_category_correct": 44,
            "s4_category_total": 50,
            "implicit_f1": 0.8300,
            "s6_core_fp_count": 0,
            "s6_any_fp_count": 0,
            "s6_n_evaluated": 30,
            "s6_core_fp_rate": 0.0,
            "cost_300_usd": 0.0,
            "cost_9523_usd": 0.0,
            "cache_hit_rate": 0.0,
            "latency_median_ms": None,
        }
    )
    ext_svg = render_fig04_benchmark(d4_ext)
    _assert_svg_accessibility_typography_and_bounds(ext_svg, "fig04_extended.svg")
    ext_h = float(_parse_svg(ext_svg).attrib["height"])
    assert ext_h == pytest.approx(base_h + 92.0)
    for expected in ("Fabric AI Functions", "0.9850", "0.9720", "88.0%", "0/30 (0.0%)"):
        assert expected in ext_svg


def test_fig04_handles_incomplete_runs_without_crashing_or_hardcoding_telemetry() -> None:
    snap = _load_snapshot()
    d4_partial = copy.deepcopy(snap["fig04"])
    d4_partial["llm_cache_hit_rate"] = 0.725
    d4_partial["llm_error_count"] = 3
    for row in d4_partial["rows"]:
        if row["method_id"] == "hybrid_gpt-6.1-terra":
            row["s4_category_accuracy"] = None
            row["implicit_f1"] = None
            row["s6_n_evaluated"] = 0
            row["s6_core_fp_count"] = 0
    svg = render_fig04_benchmark(d4_partial)
    _assert_svg_accessibility_typography_and_bounds(svg, "fig04_partial.svg")
    assert "未評価 (0件)" in svg
    assert "0/0 (0.0%)" not in svg
    assert "プロンプトキャッシュ 72.5%" in svg
    assert "エラー 3 件" in svg


def test_ai_functions_missing_pricing_renders_unmeasured_instead_of_zero_usd(
    tmp_path: Path,
) -> None:
    scored_path = resolve_processed_file(DEFAULT_AI_FUNCTIONS_SCORED)
    if not scored_path.is_file():
        pytest.skip("AI Functions scored JSON not present locally.")
    rows = build_ai_functions_benchmark_rows(scored_path, bench_summary_json=None)
    custom_terra = next(r for r in rows if r["method_id"] == "ai_func_custom_gpt61_terra")
    assert custom_terra["cost_9523_usd"] is None
    assert custom_terra["cost_display"] == "費用未取得"

    snap = copy.deepcopy(_load_snapshot())
    snap["fig04"]["rows"] = [custom_terra]
    svg = render_fig04_benchmark(snap["fig04"])
    assert "費用未取得" in svg
    assert "$0.00" not in svg


def test_no_sensitive_info_or_article2_mentions_in_charts_and_report() -> None:
    files_to_scan = [
        *sorted(DEFAULT_OUTPUT_DIR.glob("*")),
        Path("docs/reports/2026-12-12-tier1-gpt6-benchmark.md"),
        Path("docs/reports/2026-12-12-axis-a-results.md"),
        Path("docs/superpowers/plans/2026-12-12-p1c-axis-a-eval-and-pbi.md"),
        DEFAULT_AXIS_A_SNAPSHOT,
    ]
    for path in files_to_scan:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for label, pattern in FORBIDDEN_PATTERNS:
            m = pattern.search(text)
            assert m is None, f"Forbidden pattern ({label}) found in {path}: {m.group(0)!r}"


def test_snapshot_and_svgs_match_live_recomputation_when_local_data_available(
    tmp_path: Path,
) -> None:
    data_root = resolve_data_root()
    jma_cache = resolve_jma_cache_dir()
    tier1_path = resolve_processed_file(DEFAULT_SUMMARY_OUT)
    aifunc_path = resolve_processed_file(DEFAULT_AI_FUNCTIONS_SCORED)
    if not (
        (data_root / "01_retail_ec/stores.csv").is_file()
        and jma_cache.is_dir()
        and any(jma_cache.glob("jma_*.html"))
        and tier1_path.is_file()
        and aifunc_path.is_file()
        and DEFAULT_AXIS_A_SNAPSHOT.is_file()
    ):
        pytest.skip("Local raw dataset, JMA cache, Tier 1, AI Functions, or Axis A JSON missing.")

    live_snap = extract_live_chart_data(
        data_root=data_root,
        jma_cache_dir=jma_cache,
        tier1_summary_json=tier1_path,
        ai_functions_scored_json=aifunc_path,
        axis_a_snapshot_json=DEFAULT_AXIS_A_SNAPSHOT,
    )
    committed_snap = _load_snapshot()
    assert live_snap == committed_snap

    # Also verify deterministic regeneration reproduces committed SVGs byte-for-byte
    generate_all_charts(live_snap, output_dir=tmp_path, write_snapshot=True)
    for fname in (*CHART_FILES, "fig03_rst02_6systems_graph.mmd"):
        assert (tmp_path / fname).read_text(encoding="utf-8") == (
            DEFAULT_OUTPUT_DIR / fname
        ).read_text(encoding="utf-8"), f"Non-deterministic output mismatch in {fname}"
