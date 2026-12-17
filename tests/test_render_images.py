"""Unit tests for Article 1 screenshot annotator and SVG-to-PNG renderer."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path
from unittest import mock

import pytest

from scripts.charts.render_article1_images import (
    CHART_SPECS,
    DEFAULT_AXIS_A_CORRECTED_SNAPSHOT,
    DEFAULT_AXIS_A_SNAPSHOT,
    DEFAULT_CHARTS_DIR,
    DEFAULT_OUTPUT_DIR,
    PNG_SIGNATURE,
    SAFE_PNG_CHUNKS,
    SCREENSHOT_SPECS,
    HighlightBox,
    LegendItem,
    ScreenshotSpec,
    build_chart_html,
    build_modern_chart_html,
    build_screenshot_html,
    find_chromium_browser,
    load_chart_snapshots,
    parse_svg_dimensions,
    read_png_dimensions,
    render_all_images,
    resolve_raw_captures_dir,
    strip_png_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_synthetic_png(
    width: int = 1920,
    height: int = 889,
    *,
    extra_chunks: list[tuple[bytes, bytes]] | None = None,
) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # Minimal 1-row-like valid zlib payload (not decoded by header/chunk helpers)
    idat_data = zlib.compress(b"\x00" * 16)
    parts = [PNG_SIGNATURE, _make_png_chunk(b"IHDR", ihdr_data)]
    for ctype, cdata in extra_chunks or []:
        parts.append(_make_png_chunk(ctype, cdata))
    parts.append(_make_png_chunk(b"IDAT", idat_data))
    parts.append(_make_png_chunk(b"IEND", b""))
    return b"".join(parts)


def _make_synthetic_png_for_spec(spec: ScreenshotSpec) -> bytes:
    raw_w, raw_h = spec.expected_raw_size or (1920, 889)
    return _make_synthetic_png(raw_w, raw_h)


def test_strip_png_metadata_removes_sensitive_ancillary_chunks() -> None:
    dirty = _make_synthetic_png(
        640,
        480,
        extra_chunks=[
            (b"tEXt", b"Author\x00alice@example.com"),
            (b"iTXt", b"Comment\x00\x00\x00\x00\x00secret-note"),
            (b"zTXt", b"Description\x00\x00" + zlib.compress(b"private-info")),
            (b"eXIf", b"MM\x00\x2aFAKEEXIF"),
            (b"tIME", b"\x07\xea\x0c\x0c\x00\x00\x00"),
            (b"sRGB", b"\x00"),
        ],
    )
    cleaned = strip_png_metadata(dirty)
    assert read_png_dimensions(cleaned) == (640, 480)
    for forbidden in (b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME", b"alice@example.com"):
        assert forbidden not in cleaned
    assert b"sRGB" in cleaned
    assert b"IDAT" in cleaned
    assert b"IEND" in cleaned


def test_strip_png_metadata_rejects_bad_crc_and_unknown_critical_chunks() -> None:
    bad_crc = bytearray(_make_synthetic_png(64, 64))
    bad_crc[-1] ^= 0xFF  # corrupt IEND CRC
    with pytest.raises(ValueError, match="CRC mismatch"):
        strip_png_metadata(bytes(bad_crc))

    unknown_critical = _make_synthetic_png(64, 64, extra_chunks=[(b"ABCD", b"data")])
    with pytest.raises(ValueError, match="Unsupported critical PNG chunk"):
        strip_png_metadata(unknown_critical)


def test_parse_svg_dimensions_reads_root_element_only() -> None:
    assert parse_svg_dimensions(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="816" '
        'viewBox="0 0 1200 816"></svg>'
    ) == (1200, 816)
    # Must ignore child <rect width="25" height="30"/> and use root viewBox
    assert parse_svg_dimensions(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 800">'
        '<rect width="25" height="30"/></svg>'
    ) == (1200, 800)
    with pytest.raises(ValueError, match="width/height"):
        parse_svg_dimensions("<svg></svg>")


def test_all_screenshot_and_chart_specs_have_valid_geometry_and_unique_outputs() -> None:
    assert len(SCREENSHOT_SPECS) == 5
    assert len(CHART_SPECS) == 7
    outputs = [s.output_filename for s in SCREENSHOT_SPECS] + [
        c.output_filename for c in CHART_SPECS
    ]
    assert len(outputs) == len(set(outputs)) == 12

    for spec in SCREENSHOT_SPECS:
        # Must exclude top global bar (y >= 48) and left Fabric rail (x >= 68)
        assert spec.crop_y >= 48, f"{spec.slot_id} does not crop out top Fabric global bar"
        assert spec.crop_x >= 68, f"{spec.slot_id} does not crop out left Fabric nav rail"
        assert spec.boxes, f"{spec.slot_id} must define at least one highlight box"
        html_doc, w_css, h_css = build_screenshot_html(spec, _make_synthetic_png_for_spec(spec))
        assert w_css == 1200
        assert h_css > 600
        assert "file://" not in html_doc.lower()
        assert "data:image/png;base64," in html_doc


def test_build_screenshot_html_escapes_text_supports_multiline_and_rejects_oob() -> None:
    raw = _make_synthetic_png(1000, 600)
    spec = ScreenshotSpec(
        slot_id="test",
        raw_filename="raw.png",
        output_filename="out.png",
        crop_x=100,
        crop_y=50,
        crop_w=800,
        crop_h=500,
        banner_title="Line 1 <A&B>\nLine 2",
        legend_items=(LegendItem("#EF4444", "Box <1>"),),
        boxes=(HighlightBox(x=120, y=80, width=200, height=100, color="#EF4444"),),
        expected_raw_size=(1000, 600),
    )
    html_doc, w_css, _ = build_screenshot_html(spec, raw)
    assert w_css == 1200
    assert "Line 1 &lt;A&amp;B&gt;<br />Line 2" in html_doc
    assert "Box &lt;1&gt;" in html_doc

    wrong_size = ScreenshotSpec(
        slot_id="wrongsize",
        raw_filename="raw.png",
        output_filename="out.png",
        crop_x=100,
        crop_y=50,
        crop_w=400,
        crop_h=300,
        banner_title="wrong",
        legend_items=(),
        boxes=(),
        expected_raw_size=(1920, 889),
    )
    with pytest.raises(ValueError, match="expected 1920x889"):
        build_screenshot_html(wrong_size, raw)

    bad_crop = ScreenshotSpec(
        slot_id="bad",
        raw_filename="raw.png",
        output_filename="out.png",
        crop_x=500,
        crop_y=50,
        crop_w=600,
        crop_h=400,
        banner_title="bad",
        legend_items=(),
        boxes=(),
        expected_raw_size=None,
    )
    with pytest.raises(ValueError, match="exceeds raw image size"):
        build_screenshot_html(bad_crop, raw)

    bad_box = ScreenshotSpec(
        slot_id="badbox",
        raw_filename="raw.png",
        output_filename="out.png",
        crop_x=100,
        crop_y=50,
        crop_w=400,
        crop_h=300,
        banner_title="badbox",
        legend_items=(),
        boxes=(HighlightBox(x=50, y=60, width=100, height=50),),
        expected_raw_size=None,
    )
    with pytest.raises(ValueError, match="outside cropped area"):
        build_screenshot_html(bad_box, raw)


def test_build_chart_html_preserves_svg_dimensions() -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'width="1200" height="720" viewBox="0 0 1200 720"></svg>'
    )
    html_doc, w, h = build_chart_html(svg)
    assert (w, h) == (1200, 720)
    assert "width: 1200px;" in html_doc
    assert "height: 720px;" in html_doc
    assert "<svg " in html_doc


def test_modern_editorial_figures_match_snapshots_and_ban_ai_slop_and_jargon() -> None:
    chart_snap, axis_snap = load_chart_snapshots(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
    )
    assert axis_snap is not None

    forbidden_jargon = (
        "軸 A",
        "軸A",
        "設問類型",
        "類型 A",
        "類型A",
        "類型 B",
        "類型B",
        "類型 C",
        "類型C",
        "Model 0",
        "Model 1",
        "Model 2",
        "6 層",
        "6層",
        "層 6",
        "層6",
        "SKU:",
        "F2-&gt;F4",
        "F2->F4",
        "F4(temp)",
    )
    forbidden_slop = (
        "box-shadow",
        "in oklch",
        "#1D4ED8",
        "#B91C1C",
        "#047857",
        "#C2410C",
    )
    expected_tokens: dict[str, tuple[str, ...]] = {
        "fig00": (
            "Microsoft Fabric ワークスペース",
            "Contoso Coffee v1.0.0",
            "気象庁 過去データ",
            "整備済みテーブル Gold",
            "① 生データ",
            "② Gold 整備",
            "③ ＋Semantic Model",
            "④ ＋Ontology",
            "事件簿レポート",
            "e-Stat 家計調査",
            "問い合わせ 300 件の LLM 比較",
        ),
        "fig01": (
            "103.5 mm",
            "16.17 kWh",
            "22.8%",
            "18.96%",
            "表示範囲内の閉店前",
            "通常開店08:00",
            "1.89〜2.13",
            "¥4,860",
            "29 店舗日",
            "23 店舗日",
            "74 件",
            "CL0040",
        ),
        "fig02": (
            "0.3665",
            "0.4540",
            "0.5047",
            "0.4644",
            "+0.36σ",
            "+¥3,835",
            "119→157",
            "新規 70 件",
            "1.4826×MAD",
        ),
        "fig03": (
            "温度上昇のまま製造",
            "回収・交換対象 51 ロット",
            "12,444",
            "欠測 11 件",
            'stroke-dasharray="6 4"',
            "同時期の返品増（推測）",
            "同時期に全社の月間返品が増加",
            "復元後 計 93 件",
            "+30 件を本文復元",
            "7月品質関連平均 CSAT 2.61",
            "WO-2026-0072",
            "3.8 倍",
            "217.6 m³",
            "実出勤 38 名",
            "勤怠40行・有給2",
            "7月QA個人残業最大 47.4h",
        ),
        "fig04": (
            "ハイブリッド (luna) / luna 単体",
            "0.9892→0.9910",
            "主要4ID F1",
            "分類込約121 CU-h",
            "約$2.62",
            "容量/書込み課金別",
            "0.9910",
            "$0.91",
            "0.9800",
            "$1.05",
            "0/30 (0%)",
            "9,523",
        ),
        "fig05": (
            "1,035",
            "100.0%",
            "1,004/1,004",
            "968 日",
            "67 日（NULL）",
            "34〜42 日",
            "38.0 日",
            "2025-03-15",
            "2025-04-04",
            "2025-05-09",
        ),
        "fig06": (
            "参照先・集計条件の取り違え疑い（推測）",
            "56.3%",
            "71.8%",
            "62.1%",
            "81.6%",
            "+25.2 pt",
            "70.6%",
            "72.5%",
            "76.5%",
            "78.4%",
            "25.0%",
            "50.0%",
            "37.5%",
            "62.5%",
            "+37.5 pt",
            "10/30",
            "B02訂正参考（38名）",
            "82.5%",
            "85/103",
            "11/30",
            "応答中央値（正常分）",
            "数値一致 / 32 項目",
            "数値一致 / 47 項目",
            "適切な留保 / 8 問",
            "+19.1 pt",
            "人手監査 A3 留保 7/8",
            "変化量は丸め前算出",
            "1/8*",
            "46.1s",
            "120",
        ),
    }
    forbidden_per_chart: dict[str, tuple[str, ...]] = {
        "fig01": ("通常営業（09:00〜16:00）",),
        "fig03": ("温度上昇のまま出荷", "不良ロット連続出荷", "返品波及", "工場 40 名出勤"),
        "fig06": ("2ソース間の選択迷い", "各 10 問", "+19.2 pt"),
    }

    for cspec in CHART_SPECS:
        html_doc, w_css, h_css = build_modern_chart_html(
            cspec.chart_id,
            chart_snap,
            axis_a_snapshot=axis_snap,
        )
        assert w_css == 1200
        assert 700 <= h_css <= 1360, f"{cspec.chart_id} CSS height out of range: {h_css}"
        assert "color-mix(in oklab," in html_doc
        assert "tabular-nums" in html_doc
        assert "text-wrap: balance" in html_doc
        assert 'role="img"' in html_doc
        assert "<title id=" in html_doc

        for banned in forbidden_jargon:
            assert banned not in html_doc, f"{cspec.chart_id} leaked internal jargon: {banned!r}"
        for slop in forbidden_slop:
            assert slop.lower() not in html_doc.lower(), (
                f"{cspec.chart_id} contains banned AI-slop token: {slop!r}"
            )
        for token in expected_tokens[cspec.chart_id]:
            assert token in html_doc, f"{cspec.chart_id} missing measured token: {token!r}"
        for old_tok in forbidden_per_chart.get(cspec.chart_id, ()):
            assert old_tok not in html_doc, (
                f"{cspec.chart_id} still contains superseded text: {old_tok!r}"
            )

    # Verify slot03-slot05 banner accuracy and zero internal jargon
    slot_expected: dict[str, tuple[str, ...]] = {
        "slot03": ("74.6%", "49.6%", "34.2%", "23 店舗日"),
        "slot04": ("京都 +¥900", "名古屋 -¥1,018"),
        "slot05": ("68.0%", "4 段階全体集計", "82.5%", "11/30"),
    }
    for spec in SCREENSHOT_SPECS:
        if spec.slot_id not in slot_expected:
            continue
        html_doc, _, _ = build_screenshot_html(spec, _make_synthetic_png_for_spec(spec))
        assert "軸 A" not in html_doc and "軸A" not in html_doc
        if spec.slot_id == "slot05":
            # Ensure crop excludes the raw Power BI top title line (y=147..169) containing 軸 A
            assert spec.crop_y >= 174
        for tok in slot_expected[spec.slot_id]:
            assert tok in html_doc, f"{spec.slot_id} banner missing expected token: {tok!r}"


def test_modern_chart_builder_rejects_unknown_id_and_snapshot_mismatch(
    tmp_path: Path,
) -> None:
    chart_snap, axis_snap = load_chart_snapshots(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
    )
    assert axis_snap is not None

    with pytest.raises(ValueError, match="Unknown Article 1 chart_id"):
        build_modern_chart_html("fig99", chart_snap, axis_a_snapshot=axis_snap)

    tampered_count = copy.deepcopy(axis_snap)
    tampered_count["layers"]["A3"]["numeric_matched"] = 0
    with pytest.raises(ValueError, match="Snapshot mismatch on A3.numeric_matched"):
        build_modern_chart_html("fig06", chart_snap, axis_a_snapshot=tampered_count)

    tampered_latency = copy.deepcopy(axis_snap)
    tampered_latency["layers"]["A3"]["latency"]["median_sec"] = 99.9
    with pytest.raises(ValueError, match="latency.median_sec"):
        build_modern_chart_html("fig06", chart_snap, axis_a_snapshot=tampered_latency)

    tampered_cat = copy.deepcopy(axis_snap)
    tampered_cat["layers"]["A0"]["by_category"]["A_numeric_normalization"]["numeric_match_rate"] = 0
    with pytest.raises(ValueError, match="by_category"):
        build_modern_chart_html("fig06", chart_snap, axis_a_snapshot=tampered_cat)

    tampered_order = copy.deepcopy(axis_snap)
    tampered_order["layers_order"] = ["A0", "A1", "A2"]
    with pytest.raises(ValueError, match="layers_order"):
        build_modern_chart_html("fig06", chart_snap, axis_a_snapshot=tampered_order)

    # Cross-check against axis_a_corrected_audit_snapshot.json catches tampered B02/audit values
    axis_corr = json.loads(
        (REPO_ROOT / DEFAULT_AXIS_A_CORRECTED_SNAPSHOT).read_text(encoding="utf-8")
    )
    tampered_b02 = copy.deepcopy(chart_snap)
    tampered_b02["fig06"]["b02_corrected"]["layers"]["A3"]["numeric_matched"] = 1
    with pytest.raises(ValueError, match="b02_corrected.A3.numeric_matched"):
        build_modern_chart_html(
            "fig06",
            tampered_b02,
            axis_a_snapshot=axis_snap,
            axis_a_corrected_snapshot=axis_corr,
        )

    tampered_ha = copy.deepcopy(chart_snap)
    tampered_ha["fig06"]["human_audit_a3"]["human_abstained_count"] = 2
    with pytest.raises(ValueError, match="human_audit_a3.human_abstained_count"):
        build_modern_chart_html(
            "fig06",
            tampered_ha,
            axis_a_snapshot=axis_snap,
            axis_a_corrected_snapshot=axis_corr,
        )

    tampered_denom = copy.deepcopy(chart_snap)
    tampered_denom["fig06"]["layers"][0]["by_category"]["A_numeric_normalization"][
        "numeric_total"
    ] = 99
    with pytest.raises(ValueError, match="numeric_total"):
        build_modern_chart_html("fig06", tampered_denom, axis_a_snapshot=axis_snap)

    # Missing Axis A snapshot must fail loudly by default (not silently skipped)
    with pytest.raises(FileNotFoundError, match="Axis A summary snapshot not found"):
        load_chart_snapshots(
            charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
            axis_a_snapshot_path=tmp_path / "missing_axis_a.json",
        )


def test_modern_chart_edge_cases_cardinality_partial_bench_and_cli_selection(
    tmp_path: Path,
) -> None:
    chart_snap, axis_snap = load_chart_snapshots(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
    )

    # Fig01 handles >4 post-closure orders and !=3 shifts without crashing
    extra_fig01 = copy.deepcopy(chart_snap)
    extra_fig01["fig01"]["pos_events"].append(
        {
            "order_id": "S03-260920-0011",
            "time": "21:10:00",
            "amount_jpy": 640,
            "after_16h": True,
        }
    )
    extra_fig01["fig01"]["late_shifts"].append(
        {
            "attendance_id": "AT9999999",
            "employee_id": "E10999",
            "shift_type": "遅番",
            "clock_in": "16:30",
            "clock_out": "21:30",
        }
    )
    fig01_html, w1, _ = build_modern_chart_html("fig01", extra_fig01, axis_a_snapshot=axis_snap)
    assert w1 == 1200
    assert "S03-260920-0011" in fig01_html
    assert "E10999" in fig01_html
    # Verify collision-aware placement prevents overlapping receipt labels even with 5+ events
    receipt_coords = [
        (float(m.group(1)), float(m.group(2)), m.group(3))
        for m in re.finditer(
            r'<text x="([0-9.]+)" y="([0-9.]+)"[^>]*>(S03-260920-\d+)</text>',
            fig01_html,
        )
    ]
    assert len(receipt_coords) == 5
    for i in range(len(receipt_coords)):
        for j in range(i + 1, len(receipt_coords)):
            x1, y1, id1 = receipt_coords[i]
            x2, y2, id2 = receipt_coords[j]
            assert abs(x1 - x2) >= 140.0 or abs(y1 - y2) >= 48.0, (
                f"Overlapping fig01 receipt labels: {id1}@({x1},{y1}) vs {id2}@({x2},{y2})"
            )

    # Fig04 handles partial method list, missing cache rate, & differing costs cleanly
    partial_fig04 = copy.deepcopy(chart_snap)
    partial_fig04["fig04"]["llm_cache_hit_rate"] = None
    partial_fig04["fig04"]["rows"] = [
        {
            "method_id": "regex_baseline",
            "label": "正規表現ベースライン",
            "subtitle": "決定論",
            "core4_f1": 1.0,
            "all5_f1": 0.7843,
            "s4_category_accuracy": None,
            "s6_core_fp_count": 0,
            "s6_n_evaluated": 0,
            "s6_core_fp_rate": 0.0,
            "cost_9523_usd": None,
            "cost_display": None,
        }
    ]
    fig04_html, w4, _ = build_modern_chart_html("fig04", partial_fig04, axis_a_snapshot=axis_snap)
    assert w4 == 1200
    assert "未評価" in fig04_html
    assert "N/A" in fig04_html

    diff_cost_fig04 = copy.deepcopy(chart_snap)
    for r in diff_cost_fig04["fig04"]["rows"]:
        if r["method_id"] == "gpt-6-luna":
            r["cost_9523_usd"] = 1.25
        elif r["method_id"] == "ai_func_builtin_gpt5_mini":
            r["cost_display"] = "Fabric CU (未取得)"
            r["subtitle"] = "Fabric 内蔵・65.4秒"
    fig04_diff_html, _, _ = build_modern_chart_html(
        "fig04", diff_cost_fig04, axis_a_snapshot=axis_snap
    )
    assert "同コスト" not in fig04_diff_html
    assert "$1.25→$0.91" in fig04_diff_html
    assert "2.95 CU-h" not in fig04_diff_html

    # Fig05 computes PIT leak rate dynamically rather than hardcoding 0.0%
    nonzero_pit_fig05 = copy.deepcopy(chart_snap)
    nonzero_pit_fig05["fig05"]["pit_leak_days"] = 10
    fig05_nz_html, _, _ = build_modern_chart_html(
        "fig05", nonzero_pit_fig05, axis_a_snapshot=axis_snap
    )
    assert "10 / 1,035 日（1.0%）" in fig05_nz_html

    # --only all --ids slot01 must not load chart snapshots when no chart is selected
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / SCREENSHOT_SPECS[0].raw_filename).write_bytes(_make_synthetic_png(1920, 889))
    with (
        mock.patch(
            "scripts.charts.render_article1_images.find_chromium_browser",
            return_value=Path("fake-chrome"),
        ),
        mock.patch(
            "scripts.charts.render_article1_images.render_html_to_png",
            return_value=(2400, 1400, 12345),
        ),
    ):
        rendered = render_all_images(
            raw_dir=raw_dir,
            charts_dir=tmp_path / "nonexistent_charts",
            output_dir=tmp_path / "out",
            only="all",
            selected_ids=["slot01"],
        )
    assert [r["id"] for r in rendered] == ["slot01"]


def _parse_font_size_token(raw: str, *, root_px: float = 16.0) -> float:
    """Convert a CSS/SVG font-size value (px, rem, em, pt, or unitless SVG px) to float px."""
    token = raw.strip().split("/")[0].strip()  # strip optional CSS line-height (/1.4)
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(px|rem|em|pt)?$", token, flags=re.IGNORECASE)
    if not m:
        raise AssertionError(f"Unparseable font-size token (cannot verify >=16px): {raw!r}")
    val = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit in ("", "px"):
        return val
    if unit in ("rem", "em"):
        return val * root_px
    if unit == "pt":
        return val * (96.0 / 72.0)
    raise AssertionError(f"Unsupported font-size unit: {raw!r}")


def _extract_font_sizes_px(html_doc: str, *, root_px: float = 16.0) -> list[tuple[str, float]]:
    """Parse every CSS font-size/font shorthand and SVG font-size attribute to CSS px."""
    raw_matches: list[str] = []
    # 1) CSS font-size declarations (stylesheet & inline style="...")
    for match in re.finditer(r"font-size\s*:\s*([^;}\"\']+)", html_doc, flags=re.IGNORECASE):
        raw_matches.append(match.group(1).strip())
    # 2) CSS font shorthand declarations (must not bypass font-size floor)
    for match in re.finditer(
        r"(?<![-\w])font\s*:\s*([^;}\"\']+)", html_doc, flags=re.IGNORECASE
    ):
        shorthand = match.group(1).strip()
        size_m = re.search(
            r"(?:^|\s)([0-9]+(?:\.[0-9]+)?\s*(?:px|rem|em|pt|%)(?:\s*/\s*[^\s]+)?)\b",
            shorthand,
            flags=re.IGNORECASE,
        )
        if not size_m:
            raise AssertionError(
                f"CSS font shorthand without parseable size token: {shorthand!r}"
            )
        raw_matches.append(size_m.group(1).strip())
    # 3) SVG font-size attributes (both quoted and valid unquoted forms)
    for match in re.finditer(
        r'font-size\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|([^\s/>]+))',
        html_doc,
        flags=re.IGNORECASE,
    ):
        raw_val = next(g for g in match.groups() if g is not None).strip()
        raw_matches.append(raw_val)

    return [(raw, _parse_font_size_token(raw, root_px=root_px)) for raw in raw_matches]


def _extract_selector_font_size_px(html_doc: str, selector: str) -> float:
    """Extract the CSS font-size (in px) declared inside a specific CSS rule block."""
    pattern = re.compile(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", flags=re.DOTALL)
    match = pattern.search(html_doc)
    assert match is not None, f"CSS selector {selector!r} not found in HTML"
    sizes = _extract_font_sizes_px(match.group(1))
    assert len(sizes) == 1, f"Expected single font-size for {selector!r}, got {sizes}"
    return sizes[0][1]


def test_font_size_extractor_catches_unquoted_svg_and_css_font_shorthand() -> None:
    sample = (
        "<style>.a { font: 700 12px/1.3 sans-serif; } .b { font-size: 0.9rem; }</style>"
        "<svg><text font-size=11>x</text><text font-size='15.5px'>y</text></svg>"
    )
    extracted = _extract_font_sizes_px(sample)
    px_values = sorted(px for _, px in extracted)
    assert px_values == pytest.approx([11.0, 12.0, 14.4, 15.5])


def test_modern_figures_and_slot_banners_enforce_minimum_readable_font_sizes() -> None:
    chart_snap, axis_snap = load_chart_snapshots(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
    )
    assert axis_snap is not None

    for cspec in CHART_SPECS:
        html_doc, w_css, _ = build_modern_chart_html(
            cspec.chart_id,
            chart_snap,
            axis_a_snapshot=axis_snap,
        )
        assert w_css == 1200
        sizes = _extract_font_sizes_px(html_doc)
        assert len(sizes) >= 15, f"{cspec.chart_id} returned unexpectedly few font-size rules"
        too_small = [(raw, px) for raw, px in sizes if px < 16.0]
        assert not too_small, (
            f"{cspec.chart_id} contains font-size(s) below 16px floor: {too_small}"
        )
        # Ensure every inline SVG renders at 1:1 scale (no viewBox downscaling or scale() shrink)
        assert not re.search(r"scale\s*\(", html_doc, flags=re.IGNORECASE), (
            f"{cspec.chart_id} must not downscale SVG/CSS text with scale()"
        )
        svg_tags = re.findall(r"<svg\b[^>]*>", html_doc, flags=re.IGNORECASE)
        assert svg_tags, f"{cspec.chart_id} must contain at least one inline <svg>"
        for tag in svg_tags:
            vb = re.search(r'viewBox="0 0 ([0-9.]+) ([0-9.]+)"', tag)
            wm = re.search(r'\bwidth="([0-9.]+)"', tag)
            hm = re.search(r'\bheight="([0-9.]+)"', tag)
            assert vb and wm and hm, f"{cspec.chart_id} SVG missing viewBox/width/height: {tag}"
            assert float(wm.group(1)) >= float(vb.group(1)), (
                f"{cspec.chart_id} SVG downscales horizontally: {tag}"
            )
            assert float(hm.group(1)) >= float(vb.group(2)), (
                f"{cspec.chart_id} SVG downscales vertically: {tag}"
            )

    for spec in SCREENSHOT_SPECS:
        html_doc, w_css, _ = build_screenshot_html(spec, _make_synthetic_png_for_spec(spec))
        assert w_css == 1200
        title_px = _extract_selector_font_size_px(html_doc, ".banner-title")
        legend_px = _extract_selector_font_size_px(html_doc, ".legend-row")
        assert title_px == 30.0, f"{spec.slot_id} .banner-title expected 30px, got {title_px}"
        assert legend_px == 21.0, f"{spec.slot_id} .legend-row expected 21px, got {legend_px}"
        all_sizes = _extract_font_sizes_px(html_doc)
        assert min(px for _, px in all_sizes) >= 21.0, (
            f"{spec.slot_id} banner contains text below 21px: {all_sizes}"
        )


def _find_svg_vertical_accent_bars(html_doc: str) -> list[str]:
    """Detect decorative thin vertical bars anywhere in SVG (w<=10, h>=32, aspect>=4)."""
    hits: list[str] = []
    for match in re.finditer(r"<rect\b([^>]+)/?>", html_doc, flags=re.IGNORECASE):
        attrs = match.group(1)
        wm = re.search(r'\bwidth\s*=\s*["\']?([0-9.]+)', attrs)
        hm = re.search(r'\bheight\s*=\s*["\']?([0-9.]+)', attrs)
        if not (wm and hm):
            continue
        w_val, h_val = float(wm.group(1)), float(hm.group(1))
        if w_val <= 10.0 and h_val >= 32.0 and (w_val == 0 or h_val / w_val >= 4.0):
            hits.append(match.group(0))
    return hits


def _has_css_left_accent_border(html_doc: str) -> bool:
    """Detect any CSS border-left / border-inline-start declaration (shorthand or longhand)."""
    return bool(
        re.search(
            r"border-(?:left|inline-start)(?:-(?:width|style|color))?\s*:",
            html_doc,
            flags=re.IGNORECASE,
        )
    )


def test_no_left_accent_bars_eyebrows_or_leads_in_figures_and_banners() -> None:
    # Self-checks for the SVG & CSS accent-bar detectors (including omitted x and non-zero x)
    assert _find_svg_vertical_accent_bars('<rect y="72" width="4" height="220" fill="#BF4520" />')
    assert _find_svg_vertical_accent_bars(
        '<rect x="160" y="72" width="4" height="120" fill="#23538A" />'
    )
    assert not _find_svg_vertical_accent_bars('<rect x="0" y="6" width="1120" height="50" />')
    assert _has_css_left_accent_border(".x { border-left-width: 4px; border-left-style: solid; }")
    assert _has_css_left_accent_border(".x { border-inline-start: 4px solid red; }")

    chart_snap, axis_snap = load_chart_snapshots(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
    )
    assert axis_snap is not None

    banned_class_re = re.compile(
        r"\b(?:eyebrow|panel-kicker|fig-lead|fig-subtitle)\b", flags=re.IGNORECASE
    )
    all_caps_eyebrow_re = re.compile(r"\b[A-Z]{3,}\s+(?:[·×&]\s+)?[A-Z]{3,}\b")
    banned_eyebrow_copy = (
        "EVIDENCE TIMELINE",
        "WEATHER & HOLIDAY",
        "MODEL FIT",
        "RESIDUAL Z-SCORE",
        "CROSS-SYSTEM PROPAGATION",
        "STAGE 1",
        "STAGE 2",
        "STAGE 3",
        "INQUIRY EXTRACTION BENCHMARK",
        "PRECISION ×",
        "ALL 8 CONFIGURATIONS",
        "POINT-IN-TIME JOIN",
        "DATA READINESS EVALUATION",
        "READINESS TRAJECTORY",
        "PASS RATE",
        "BY QUESTION CATEGORY",
        "CLOSED ·",
        "OPEN ·",
        "NG ·",
        "OK ·",
    )

    for cspec in CHART_SPECS:
        html_doc, _, _ = build_modern_chart_html(
            cspec.chart_id,
            chart_snap,
            axis_a_snapshot=axis_snap,
        )
        assert not _has_css_left_accent_border(html_doc), (
            f"{cspec.chart_id} must not use colored border-left accent bars"
        )
        svg_bars = _find_svg_vertical_accent_bars(html_doc)
        assert not svg_bars, (
            f"{cspec.chart_id} contains decorative SVG vertical bar(s): {svg_bars}"
        )
        assert "--paper: #FFFFFF;" in html_doc, f"{cspec.chart_id} must use clean white background"
        assert not banned_class_re.search(html_doc), (
            f"{cspec.chart_id} must not include eyebrow/kicker/lead classes"
        )
        for copy_tok in banned_eyebrow_copy:
            assert copy_tok not in html_doc, (
                f"{cspec.chart_id} must not include ALL-CAPS eyebrow {copy_tok!r}"
            )
        # Strip <style> and HTML tags and ensure no multi-word ALL-CAPS English eyebrows remain
        visible_text = re.sub(r"<style[^>]*>.*?</style>", " ", html_doc, flags=re.DOTALL)
        visible_text = re.sub(r"<[^>]+>", " ", visible_text)
        caps_hits = [
            m.group(0)
            for m in all_caps_eyebrow_re.finditer(visible_text)
            if m.group(0) not in {"RMSE", "POS", "CSAT", "YYYY"}
        ]
        assert not caps_hits, f"{cspec.chart_id} contains ALL-CAPS English phrase(s): {caps_hits}"

    # Verify fig03 uses a top-to-bottom 5-tier vertical flow + expected 5 causal connectors
    fig03_html, _, _ = build_modern_chart_html("fig03", chart_snap, axis_a_snapshot=axis_snap)
    node_ys = sorted(
        {
            float(m.group(1))
            for m in re.finditer(
                r'<text x="[0-9.]+" y="([0-9.]+)"[^>]*>0[1-6]\s\s',
                fig03_html,
            )
        }
    )
    assert len(node_ys) == 5, f"fig03 must arrange 6 nodes across 5 vertical tiers, got y={node_ys}"
    # Confirm 5 arrowed connectors (01->02, 02->03, 02->04, 03->05, 05->06)
    assert len(re.findall(r'marker-end="url\(#f3-arr-', fig03_html)) == 5

    # Verify fig05 uses clean 2-row comparison table (no left-bar 2-column cards)
    fig05_html, _, _ = build_modern_chart_html("fig05", chart_snap, axis_a_snapshot=axis_snap)
    assert '<table class="pit-table">' in fig05_html
    assert "pit-compare" not in fig05_html

    # Verify fig06 stacks its 2 tables vertically (no side-by-side grid)
    fig06_html, _, _ = build_modern_chart_html("fig06", chart_snap, axis_a_snapshot=axis_snap)
    assert fig06_html.count('<table class="eval-table">') == 2
    assert "grid-template-columns" not in fig06_html

    for spec in SCREENSHOT_SPECS:
        html_doc, _, _ = build_screenshot_html(spec, _make_synthetic_png_for_spec(spec))
        assert not _has_css_left_accent_border(html_doc), (
            f"{spec.slot_id} banner must not use border-left accent bar"
        )
        assert not _find_svg_vertical_accent_bars(html_doc), (
            f"{spec.slot_id} contains decorative SVG vertical bar"
        )
        assert not banned_class_re.search(html_doc), (
            f"{spec.slot_id} must not include eyebrow/kicker/lead classes"
        )


def test_rendered_fig01_to_fig06_pngs_match_fresh_renders_and_safe_chunks(
    tmp_path: Path,
) -> None:
    out_dir = REPO_ROOT / DEFAULT_OUTPUT_DIR
    chart_snap, axis_snap = load_chart_snapshots(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
    )

    digests: set[str] = set()
    for cspec in CHART_SPECS:
        png_path = out_dir / cspec.output_filename
        assert png_path.is_file(), f"Missing rendered figure PNG: {png_path}"
        raw = png_path.read_bytes()
        width, height = read_png_dimensions(raw)
        _, expected_w_css, expected_h_css = build_modern_chart_html(
            cspec.chart_id, chart_snap, axis_a_snapshot=axis_snap
        )
        assert (width, height) == (expected_w_css * 2, expected_h_css * 2), (
            f"{png_path.name} dimensions {(width, height)} != "
            f"{(expected_w_css * 2, expected_h_css * 2)}"
        )
        assert 1400 <= height <= 2720
        # Stripping metadata must be a no-op (proves valid CRCs & safe chunks only)
        assert strip_png_metadata(raw) == raw
        pos = 8
        while pos + 12 <= len(raw):
            clen, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
            assert ctype in SAFE_PNG_CHUNKS, f"Unsafe chunk {ctype!r} in {png_path.name}"
            pos += 12 + clen
            if ctype == b"IEND":
                break
        assert pos == len(raw)
        digests.add(hashlib.sha256(raw).hexdigest())

    assert len(digests) == len(CHART_SPECS), "All figure PNGs must have unique visual content"

    # When a local Chromium binary is available, verify committed PNGs match fresh renders
    try:
        browser = find_chromium_browser()
    except FileNotFoundError:
        return
    render_all_images(
        charts_dir=REPO_ROOT / DEFAULT_CHARTS_DIR,
        axis_a_snapshot_path=REPO_ROOT / DEFAULT_AXIS_A_SNAPSHOT,
        output_dir=tmp_path,
        browser_exe=browser,
        only="charts",
    )
    from scripts.charts.render_article1_images import _resolve_icons_dir

    has_local_icons = _resolve_icons_dir() is not None
    for cspec in CHART_SPECS:
        committed = (out_dir / cspec.output_filename).read_bytes()
        fresh = (tmp_path / cspec.output_filename).read_bytes()
        if cspec.chart_id == "fig00" and not has_local_icons:
            # Official Microsoft Fabric/Azure SVG icons are not redistributed in Git;
            # without FABRIC_ARCH_ICONS_DIR, verify fallback geometry and clean chunks.
            assert read_png_dimensions(fresh) == read_png_dimensions(committed)
            assert strip_png_metadata(fresh) == fresh
            continue
        assert committed == fresh, f"Committed {cspec.output_filename} drifted from fresh render"


def test_rendered_slot01_to_slot05_pngs_have_expected_dimensions_safe_chunks_and_match_renders(
    tmp_path: Path,
) -> None:
    out_dir = REPO_ROOT / DEFAULT_OUTPUT_DIR

    digests: set[str] = set()
    for spec in SCREENSHOT_SPECS:
        png_path = out_dir / spec.output_filename
        assert png_path.is_file(), f"Missing rendered slot PNG: {png_path}"
        raw = png_path.read_bytes()
        width, height = read_png_dimensions(raw)
        _, expected_w_css, expected_h_css = build_screenshot_html(
            spec, _make_synthetic_png_for_spec(spec)
        )
        assert (width, height) == (expected_w_css * 2, expected_h_css * 2), (
            f"{png_path.name} dimensions {(width, height)} != "
            f"{(expected_w_css * 2, expected_h_css * 2)}"
        )
        assert strip_png_metadata(raw) == raw
        pos = 8
        while pos + 12 <= len(raw):
            clen, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
            assert ctype in SAFE_PNG_CHUNKS, f"Unsafe chunk {ctype!r} in {png_path.name}"
            pos += 12 + clen
            if ctype == b"IEND":
                break
        assert pos == len(raw)
        digests.add(hashlib.sha256(raw).hexdigest())

    assert len(digests) == len(SCREENSHOT_SPECS), "All 5 slot PNGs must have unique visual content"

    raw_dir = resolve_raw_captures_dir(cwd=REPO_ROOT)
    if not all((raw_dir / s.raw_filename).is_file() for s in SCREENSHOT_SPECS):
        return
    try:
        browser = find_chromium_browser()
    except FileNotFoundError:
        return
    render_all_images(
        raw_dir=raw_dir,
        output_dir=tmp_path,
        browser_exe=browser,
        only="screenshots",
    )
    for spec in SCREENSHOT_SPECS:
        committed = (out_dir / spec.output_filename).read_bytes()
        fresh = (tmp_path / spec.output_filename).read_bytes()
        assert committed == fresh, f"Committed {spec.output_filename} drifted from fresh render"
