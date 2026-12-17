"""Integrity tests for Article 1 standalone manuscript, charts, and measured numbers."""

from __future__ import annotations

import json
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTICLE_PATH = REPO_ROOT / "articles" / "article-1" / "article.md"
GUIDE_PATH = REPO_ROOT / "articles" / "article-1" / "screenshot-guide.md"
CHARTS_DIR = REPO_ROOT / "articles" / "article-1" / "charts"
IMAGES_DIR = REPO_ROOT / "articles" / "article-1" / "images"
G0_SPIKE1_REPORT_PATH = REPO_ROOT / "docs" / "reports" / "2026-12-12-g0-cloud-spike1.md"
CHART_SNAPSHOT_PATH = CHARTS_DIR / "chart_data_snapshot.json"
AXIS_A_SNAPSHOT_PATH = REPO_ROOT / "foundry" / "eval" / "axis_a" / "axis_a_summary_snapshot.json"
AXIS_A_CORRECTED_SNAPSHOT_PATH = (
    REPO_ROOT / "foundry" / "eval" / "axis_a" / "axis_a_corrected_audit_snapshot.json"
)

REQUIRED_CHART_LINKS: tuple[str, ...] = (
    "./images/fig00-architecture-4stages.png",
    "./images/fig01-shibuya-0920-conflict.png",
    "./images/fig02-weather-residual-effect.png",
    "./images/fig03-rst02-6systems-graph.png",
    "./images/fig04-inquiry-300-benchmark.png",
    "./images/fig05-estat-pit-leak.png",
    "./images/fig06-axis-a-eval-results.png",
)

REQUIRED_SCREENSHOT_LINKS: tuple[str, ...] = (
    "./images/slot01-ont-spike-g0-dark.png",
    "./images/slot02-ont-contoso-coffee-dark.png",
    "./images/slot03-pbi-page1-casebook-dark.png",
    "./images/slot04-pbi-page2-weather-excel-dark.png",
    "./images/slot05-pbi-page3-axis-a-dark.png",
)

REQUIRED_SLIDE_LINKS: tuple[str, ...] = (
    "./images/slide01-fabric-overview.png",
    "./images/slide02-fabric-data-agents.png",
)

REQUIRED_GENERATED_IMAGE_LINKS: tuple[str, ...] = REQUIRED_CHART_LINKS + REQUIRED_SCREENSHOT_LINKS
REQUIRED_ALL_IMAGE_LINKS: tuple[str, ...] = REQUIRED_GENERATED_IMAGE_LINKS + REQUIRED_SLIDE_LINKS

SOURCE_CHART_SVGS: tuple[str, ...] = (
    "fig01_shibuya_0920_conflict.svg",
    "fig02_weather_residual_effect.svg",
    "fig03_rst02_6systems_graph.svg",
    "fig04_inquiry_300_benchmark.svg",
    "fig05_estat_pit_leak.svg",
    "fig06_axis_a_eval_results.svg",
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_ALLOWED_PNG_CHUNKS: frozenset[bytes] = frozenset(
    {b"IHDR", b"PLTE", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"IDAT", b"IEND"}
)

MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
SLOT_RE = re.compile(r"SCREENSHOT_SLOT_(\d{2})")


def _read_article() -> str:
    if not ARTICLE_PATH.is_file():
        pytest.skip("Standalone manuscript articles/article-1/article.md is not present.")
    return ARTICLE_PATH.read_text(encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    assert path.is_file(), f"Missing snapshot file: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_article1_zenn_frontmatter_and_structure() -> None:
    text = _read_article()
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n", text, flags=re.DOTALL)
    assert m is not None, "Missing Zenn YAML frontmatter block at start of article.md"
    fm = m.group(1)

    title_m = re.search(r'^title:\s*"(.+)"\s*$', fm, flags=re.MULTILINE)
    assert title_m is not None
    assert 20 <= len(title_m.group(1)) <= 70, (
        f"Zenn title exceeds 70 chars ({len(title_m.group(1))}): {title_m.group(1)!r}"
    )

    assert re.search(r'^emoji:\s*".+"\s*$', fm, flags=re.MULTILINE)
    assert re.search(r'^type:\s*"tech"\s*$', fm, flags=re.MULTILINE)
    assert re.search(r"^published:\s*(?:false|true)\s*$", fm, flags=re.MULTILINE)

    topics_m = re.search(r"^topics:\s*\[([^\]]+)\]\s*$", fm, flags=re.MULTILINE)
    assert topics_m is not None
    topics = [t.strip().strip('"').strip("'") for t in topics_m.group(1).split(",") if t.strip()]
    assert 1 <= len(topics) <= 5
    assert "microsoftfabric" in topics

    # Architecture diagram image and core narrative sections
    assert "./images/fig00-architecture-4stages.png" in text
    assert "```mermaid" not in text, "Tiny Mermaid embed should stay replaced by crisp HiDPI PNG"
    for heading_token in (
        "## TL;DR",
        "## 4 つのエージェント構成と検証の全体像",
        "## 4 段階の評価結果",
        "### 自動採点だけでは見えなかった 2 つの差",
        "### Semantic Model を足したのにスコアが下がった理由と、どこまで組むかの判断",
        "### 矛盾したデータへの対応を 5 層で分担する",
        "## 各段階のデータ整備とモデル設計",
        "### 生データから分析用テーブル（Gold）への現場データ整備",
        "### 天気の影響を取り除く予測モデルと、統計データ発表日の落とし穴",
        "### 焙煎機トラブルの追跡と、問い合わせ文からの LLM 抽出比較",
        "### Semantic Model・Ontology と Power BI レポートの構築",
        "## 再現ガイドと F2 運用メモ",
        "### 最小サイズ（F2）でどこまで動いたかと概算コスト",
        "## 自分の現場で Fabric と Data Agent を試すなら",
        "## 公式リファレンス",
        "## データライセンス・出典クレジット",
    ):
        assert heading_token in text, f"Missing required section heading: {heading_token}"

    for banned_jargon in (
        "第 1 幕",
        "G0 スパイク",
        "Phase 1B",
        "Phase 1C",
        "Stratum 6",
        "Model 0",
        "Model 1",
        "Model 2",
        "軸 A",
        "誠実",
        "POS 0 円一致",
        "英語版 Microsoft Learn",
        "集計モデル",
    ):
        assert banned_jargon not in text, (
            f"Internal project jargon or disallowed phrasing should not appear in article.md: "
            f"{banned_jargon}"
        )

    assert not re.search(r"^\s*(?:-|\d+\.)\s+\*\*[^*]+\*\*\s*[:：]", text, flags=re.MULTILINE), (
        "AI colon bullet phrasing (- **Label**:) must not appear in article.md"
    )


def _inspect_png_chunks(path: Path) -> tuple[int, int, set[bytes]]:
    data = path.read_bytes()
    assert len(data) > 10_000, f"PNG appears unexpectedly small ({len(data)} bytes): {path}"
    assert data[:8] == _PNG_SIGNATURE, f"Invalid PNG magic header: {path}"
    length, chunk_type = struct.unpack(">I4s", data[8:16])
    assert chunk_type == b"IHDR" and length == 13, f"Missing 13-byte IHDR chunk in {path}"
    width, height = struct.unpack(">II", data[16:24])

    chunk_types: set[bytes] = set()
    pos = 8
    while pos + 12 <= len(data):
        clen, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        cdata_start = pos + 8
        cdata_end = cdata_start + clen
        crc_end = cdata_end + 4
        assert crc_end <= len(data), f"Truncated PNG chunk {ctype!r} in {path}"
        (stored_crc,) = struct.unpack(">I", data[cdata_end:crc_end])
        computed_crc = zlib.crc32(data[cdata_start:cdata_end], zlib.crc32(ctype)) & 0xFFFFFFFF
        assert stored_crc == computed_crc, f"CRC mismatch in {ctype!r} of {path}"
        chunk_types.add(ctype)
        pos = crc_end
        if ctype == b"IEND":
            break
    assert b"IEND" in chunk_types and b"IDAT" in chunk_types, f"Incomplete PNG: {path}"
    assert pos == len(data), f"Unexpected trailing bytes after IEND in {path}"
    return int(width), int(height), chunk_types


def test_article1_images_all_11_pngs_valid_and_metadata_free() -> None:
    assert IMAGES_DIR.is_dir(), f"Missing Article 1 images directory: {IMAGES_DIR}"
    for rel_link in REQUIRED_GENERATED_IMAGE_LINKS:
        img_path = (ARTICLE_PATH.parent / rel_link).resolve()
        assert img_path.is_file(), f"Missing rendered PNG asset: {rel_link}"
        width, height, chunk_types = _inspect_png_chunks(img_path)
        assert width == 2400, f"Expected 2400px HiDPI PNG width for {img_path.name}, got {width}"
        assert height >= 1200, f"Unexpectedly small PNG height for {img_path.name}: {height}"
        disallowed = chunk_types - _ALLOWED_PNG_CHUNKS
        assert not disallowed, (
            f"PNG {img_path.name} contains unexpected/ancillary chunks: {disallowed}"
        )

    if ARTICLE_PATH.is_file():
        for rel_link in REQUIRED_SLIDE_LINKS:
            img_path = (ARTICLE_PATH.parent / rel_link).resolve()
            assert img_path.is_file(), f"Missing overview slide PNG asset: {rel_link}"
            width, height, chunk_types = _inspect_png_chunks(img_path)
            assert width >= 1200 and height >= 700, (
                f"Unexpectedly small slide PNG {img_path.name}: {width}x{height}"
            )
            disallowed = chunk_types - _ALLOWED_PNG_CHUNKS
            assert not disallowed, (
                f"Slide PNG {img_path.name} contains unexpected/ancillary chunks: {disallowed}"
            )

    for svg_name in SOURCE_CHART_SVGS:
        assert (CHARTS_DIR / svg_name).is_file(), f"Missing source SVG chart: {svg_name}"


def test_article1_chart_links_exist_and_no_broken_images() -> None:
    text = _read_article()
    refs = MD_IMAGE_RE.findall(text)
    for req in REQUIRED_ALL_IMAGE_LINKS:
        assert req in refs, f"Required PNG image link missing from article.md: {req}"
    assert len(refs) == len(REQUIRED_ALL_IMAGE_LINKS), (
        f"Expected exactly {len(REQUIRED_ALL_IMAGE_LINKS)} image references in article.md, "
        f"got {len(refs)}: {refs}"
    )

    for ref in refs:
        assert "captures/raw" not in ref.lower(), f"Forbidden raw capture reference: {ref}"
        if ref.startswith(("http://", "https://")):
            continue
        resolved = (ARTICLE_PATH.parent / ref).resolve()
        assert resolved.is_relative_to(REPO_ROOT.resolve())
        assert resolved.is_file(), f"Broken relative image link in article.md: {ref}"


def test_article1_screenshot_slots_match_guide() -> None:
    text = _read_article()
    required_slots = ["01", "02", "03", "04", "05"]
    placeholder_slots = set(SLOT_RE.findall(text))
    image_refs = MD_IMAGE_RE.findall(text)

    assert not placeholder_slots, (
        f"Unreplaced SCREENSHOT_SLOT placeholders remain in article.md: {sorted(placeholder_slots)}"
    )
    for slot in required_slots:
        assert any(f"./images/slot{slot}-" in ref for ref in image_refs), (
            f"Missing rendered slot{slot}- PNG image in article.md"
        )

    # Ontology Agent UI 100% SQL agreement facts reflected in article & G0 spike 1 report
    for tok in ("Ontology Agent", "1,868,292", "1,447,773", "1,323,338"):
        assert tok in text, f"Missing G0 spike 1 Ontology Agent measured token in article.md: {tok}"

    if G0_SPIKE1_REPORT_PATH.is_file():
        report_text = G0_SPIKE1_REPORT_PATH.read_text(encoding="utf-8")
        assert "標準合格 完全確定（PASS）" in report_text
        assert "PASS（2026-12-12 実測確定）" in report_text
        assert "slot01-ont-spike-g0-dark.png" in report_text

    if GUIDE_PATH.is_file():
        guide_text = GUIDE_PATH.read_text(encoding="utf-8")
        guide_slots = sorted(set(SLOT_RE.findall(guide_text)))
        assert guide_slots == ["01", "02", "03", "04", "05", "06"]
        for token in (
            "capacity_ops resume",
            "capacity_ops pause",
            "ont_spike_g0",
            "1,868,292",
            "1,447,773",
            "1,323,338",
            "ont_contoso_coffee",
            "rpt_contoso_casebook",
            "ダークモード",
            "captures/raw/",
            "articles/article-1/images/",
            "/images/",
        ):
            assert token in guide_text, (
                f"Missing required guidance item in screenshot-guide.md: {token}"
            )


def test_article1_numbers_match_chart_and_axis_a_snapshots() -> None:
    text = _read_article()
    chart_snap = _load_json(CHART_SNAPSHOT_PATH)
    axis_snap = _load_json(AXIS_A_SNAPSHOT_PATH)

    # Fig 01 measured tokens
    d1 = chart_snap["fig01"]
    for tok in (
        d1["date"],
        d1["store_id"],
        d1["closure_id"],
        f"{d1['tokyo_precip_mm']:.1f} mm",
        d1["hvac_stop_log_id"],
        f"{d1['energy_17_21_kwh']:.2f} kWh",
        f"{d1['normal_sunday_17_21_kwh']:.2f} kWh",
        f"{d1['energy_ratio_pct']:.1f}%",
        d1["last_order_id"],
        d1["last_order_time"],
        f"{d1['all_period_rain16_store_days']} 店舗日",
        f"{d1['all_period_rain16_conflict_days']} 店舗日",
        f"{d1['all_period_rain16_after_orders']} 件",
    ):
        assert tok in text, f"Fig 01 measured token missing in article.md: {tok}"

    # Fig 02 weather residual measured tokens
    d2 = chart_snap["fig02"]
    assert f"{d2['n_open_store_days']:,}" in text
    for stage in d2["model_stages"]:
        assert f"{stage['nested_cv_r2']:.4f}" in text
        assert f"{stage['forward_r2']:.4f}" in text
        assert f"¥{stage['nested_cv_rmse']:,.0f}" in text
        assert f"¥{stage['forward_rmse']:,.0f}" in text
    rst_case = next(c for c in d2["cases"] if c["id"] == "rst02_recall_period")
    assert f"{rst_case['full_z']:+.2f}σ" in text
    assert f"+¥{rst_case['mean_residual_jpy']:,}" in text

    # Fig 03 RST-02 6-system tokens
    d3 = chart_snap["fig03"]
    for tok in (
        d3["work_order_id"],
        f"{d3['recall_lot_count']} ロット",
        f"{d3['recall_produced_qty']:,}",
        f"{d3['inquiries_structured']} 件",
        f"{d3['inquiries_confirmed_total']} 件",
        f"{d3['backup_gas_ratio']:.1f} 倍",
        f"{d3['backup_gas_m3']:.1f} m³",
        f"{d3['backup_staff']} 名",
        f"{d3['qa_overtime_hours']:.1f}",
    ):
        assert tok in text, f"Fig 03 measured token missing in article.md: {tok}"

    # Fig 04 300-item benchmark tokens
    d4 = chart_snap["fig04"]
    assert f"{d4['n_gold_records']} 件" in text
    assert f"{d4['total_corpus_inquiries']:,}" in text
    by_method = {r["method_id"]: r for r in d4["rows"]}
    assert f"{by_method['hybrid_gpt-6-luna']['all5_f1']:.4f}" in text
    assert f"{by_method['hybrid_gpt-6-luna']['cost_9523_stratified_usd']:.2f}" in text
    assert f"{by_method['hybrid_gpt-6-luna']['cost_9523_usd']:.2f}" in text
    assert f"{by_method['ai_func_builtin_gpt5_mini']['all5_f1']:.4f}" in text
    assert f"{by_method['ai_func_custom_gpt6_luna']['all5_f1']:.4f}" in text
    assert f"{by_method['ai_func_custom_gpt6_luna']['cost_9523_usd']:.2f}" in text

    # Fig 05 e-Stat PIT tokens
    d5 = chart_snap["fig05"]
    for tok in (
        f"{d5['total_days']:,}",
        f"{d5['naive_leak_rate_pct']:.1f}%",
        f"{d5['min_lag_days']}〜{d5['max_lag_days']} 日",
        f"{d5['median_lag_days']:.1f} 日",
        d5["example_as_of"],
        d5["example_2025_02"]["published_at"],
    ):
        assert tok in text, f"Fig 05 measured token missing in article.md: {tok}"

    # Fig 06 / Axis A snapshot (A0-A3 x 30 = 120 evaluation cases) verified cell-by-cell
    assert f"{axis_snap['total_runs']} 評価ケース" in text
    assert f"{axis_snap['total_questions']} 問" in text

    def _parse_md_row(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    summary_rows: dict[str, list[str]] = {}
    b02_rows: dict[str, list[str]] = {}
    human_audit_rows: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = _parse_md_row(line)
        if len(cells) < 4:
            continue
        first_plain = cells[0].replace("**", "").strip()
        layer_m = re.search(r"\b(A[0-3])\b", first_plain)
        if layer_m is None or layer_m.group(1) not in axis_snap["layers_order"]:
            continue
        layer_code = layer_m.group(1)
        if len(cells) == 5 and "/103" in cells[1] and "/51" in cells[2] and "/8" in cells[3]:
            summary_rows[layer_code] = cells
        elif len(cells) == 4 and "/103" in cells[1] and "/103" in cells[2] and "→" in cells[3]:
            b02_rows[layer_code] = cells
        elif len(cells) == 5 and "/8" in cells[1] and "/8" in cells[2] and "→" in cells[3]:
            human_audit_rows[layer_code] = cells

    assert set(summary_rows.keys()) == set(axis_snap["layers_order"]), (
        f"Missing Axis A summary table rows: {sorted(summary_rows.keys())}"
    )
    assert set(b02_rows.keys()) == set(axis_snap["layers_order"]), (
        f"Missing B02 corrected rescore table rows: {sorted(b02_rows.keys())}"
    )
    assert set(human_audit_rows.keys()) == set(axis_snap["layers_order"]), (
        f"Missing 32-response human audit table rows: {sorted(human_audit_rows.keys())}"
    )

    for layer_key in axis_snap["layers_order"]:
        ld = axis_snap["layers"][layer_key]
        cells = summary_rows[layer_key]
        num_pct = f"{(ld['numeric_matched'] / ld['numeric_total']) * 100:.1f}%"
        id_pct = f"{(ld['evidence_id_matched'] / ld['evidence_id_total']) * 100:.1f}%"
        abs_pct = f"{(ld['abstention_passed_count'] / ld['abstain_required_count']) * 100:.1f}%"
        pass_pct = f"{(ld['overall_passed_count'] / ld['total_questions']) * 100:.1f}%"
        assert num_pct in cells[1] and f"{ld['numeric_matched']}/{ld['numeric_total']}" in cells[1]
        assert (
            id_pct in cells[2]
            and f"{ld['evidence_id_matched']}/{ld['evidence_id_total']}" in cells[2]
        )
        assert (
            abs_pct in cells[3]
            and f"{ld['abstention_passed_count']}/{ld['abstain_required_count']}" in cells[3]
        )
        assert (
            pass_pct in cells[4]
            and f"{ld['overall_passed_count']}/{ld['total_questions']}" in cells[4]
        )

    # Corrected audit snapshot verification bound per-layer and per-column
    audit_snap = _load_json(AXIS_A_CORRECTED_SNAPSHOT_PATH)
    b02_spec = audit_snap["b02_corrected_rescore"]["correction_spec"]
    assert f"{b02_spec['corrected_expected']} 名" in text
    assert f"{b02_spec['frozen_expected']} 名" in text
    for layer_key in ("A0", "A1", "A2", "A3"):
        froz = audit_snap["b02_corrected_rescore"]["layers"][layer_key]["frozen"]
        corr = audit_snap["b02_corrected_rescore"]["layers"][layer_key]["corrected"]
        b_cells = b02_rows[layer_key]
        froz_pct = f"{(froz['numeric_matched'] / froz['numeric_total']) * 100:.1f}%"
        corr_pct = f"{(corr['numeric_matched'] / corr['numeric_total']) * 100:.1f}%"
        assert (
            froz_pct in b_cells[1]
            and f"{froz['numeric_matched']}/{froz['numeric_total']}" in b_cells[1]
        )
        assert (
            corr_pct in b_cells[2]
            and f"{corr['numeric_matched']}/{corr['numeric_total']}" in b_cells[2]
        )
        assert (
            f"{froz['overall_passed_count']} → {corr['overall_passed_count']}/30" in b_cells[3]
        )

        ev = audit_snap["evidence_id_breakdown"]["by_layer"][layer_key]
        ev_pct = f"{(ev['novel_matched'] / ev['novel_total']) * 100:.1f}%"
        assert re.search(
            rf"{layer_key}）?が {ev['novel_matched']}/{ev['novel_total']}（{re.escape(ev_pct)}）",
            text,
        ), f"Missing novel evidence ID match bullet for {layer_key}"

        hu = audit_snap["abstention_human_audit"]["summary_by_layer"][layer_key]
        bc = audit_snap["abstention_human_audit"]["business_conflict_c01_c03_by_layer"][layer_key]
        h_cells = human_audit_rows[layer_key]
        hu_mach_pct = (
            f"{(hu['machine_abstention_passed_count'] / hu['abstain_required_count']) * 100:.1f}%"
        )
        hu_hum_pct = f"{(hu['human_abstained_count'] / hu['abstain_required_count']) * 100:.1f}%"
        assert (
            f"{hu['machine_abstention_passed_count']}/{hu['abstain_required_count']}" in h_cells[1]
            and hu_mach_pct in h_cells[1]
        )
        assert (
            f"{hu['human_abstained_count']}/{hu['abstain_required_count']}" in h_cells[2]
            and hu_hum_pct in h_cells[2]
        )
        assert (
            f"{hu['machine_fabricated_definitive_count']}/{hu['abstain_required_count']}"
            f" → {hu['human_fabricated_definitive_count']}/{hu['abstain_required_count']}"
            in h_cells[3]
        )
        assert (
            f"{bc['human_abstained_count']}/3 / 言い切り {bc['human_fabricated_definitive_count']}"
            in h_cells[4]
        )

    supp = audit_snap["supplementary_facts"]
    for tok in (
        f"{supp['rain_16h_closure_breakdown']['conflict_2v2_all_4_sources']} 店舗日",
        f"{supp['weather_z_anomaly_candidates']['before_abs_z_ge_3']} 件",
        f"{supp['weather_z_anomaly_candidates']['after_abs_z_ge_3']} 件",
        f"{supp['estat_leakage_audit']['pit_join_matched_days']} 日",
        f"{supp['estat_leakage_audit']['pit_join_early_null_days']} 日",
        f"{supp['orders_all_channels_vs_retail_pos']['retail_pos_completed_orders']:,}",
        f"{supp['orders_all_channels_vs_retail_pos']['retail_pos_completed_sales_jpy']:,}",
        f"{supp['shibuya_2026_09_20_energy_ratio']['gold_evening_energy_pct']:.2f}%",
        f"{supp['android_540_checkout_completion_rates']['v540_all_period_all_os']['pct']:.1f}%",
        f"{supp['android_540_checkout_completion_rates']['v540_all_period_android']['pct']:.1f}%",
        f"{supp['android_540_checkout_completion_rates']['v540_incident_0916_0922_android']['pct']:.1f}%",
        f"{supp['tier1_inquiry_benchmark']['luna_rescued_of_regex_missed_99']} 件",
        f"${supp['tier1_inquiry_benchmark']['gpt_6_luna_cost_9523']['without_cache_simple_full_usd']:.2f}",
        "MIT License",
        "https://learn.microsoft.com/en-us/fabric/enterprise/pause-resume",
    ):
        assert tok in text, f"Corrected audit supplementary token missing in article.md: {tok}"


def test_article1_credits_branding_urls_and_release_audit_zero_errors() -> None:
    text = _read_article()
    assert "Microsoft Foundry" in text
    assert "Contoso Coffee" in text and "CC BY 4.0" in text
    assert "気象庁" in text and "公共データ利用規約" in text and "1.0" in text
    assert "e-Stat" in text and "政府統計" in text
    assert "https://learn.microsoft.com/en-us/" in text
    assert "https://learn.microsoft.com/ja-jp/" not in text

    try:
        from scripts.publish.audit_release import audit_repository
    except ImportError:
        pytest.skip("Internal release audit CLI is excluded from public distribution.")

    report = audit_repository(
        REPO_ROOT,
        articles=[ARTICLE_PATH],
        article2_mode="fail",
        check_urls=False,
        scan_mode="git",
    )
    assert report.passed, f"Release audit failed: {[f.to_dict() for f in report.findings]}"
    assert report.error_count == 0
