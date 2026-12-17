"""Reproducible Article 1 screenshot annotator and editorial figure renderer.

Produces all 11 publication-ready PNG assets under ``articles/article-1/images/``
using Python stdlib + local headless Chromium (Chrome or Microsoft Edge) with
zero additional Python dependencies:

  - 5 annotated dark-framed Fabric / Power BI portal screenshots
    (``slot01-ont-spike-g0-dark.png`` .. ``slot05-pbi-page3-axis-a-dark.png``)
    built from raw portal captures (``slot01_ont_spike_g0_agent.png``,
    ``slot02_ont_contoso_coffee_highres.png`` at 4000x2700,
    ``slot03_pbi_page1_casebook.png``, ``slot04_pbi_page2_weather_excel.png``,
    ``slot05_pbi_page3_axis_a.png`` at 1920x889),
    cropped to exclude global top toolbars, account icons, URL bars, and
    excess sidebars, framed on a dark slate card with large Japanese banners
    and crisp in-image highlight boxes on exact target rows/panes/KPIs.
  - 6 high-resolution (2400px wide, 2x HiDPI) editorial-light PNG figures
    (``fig01-shibuya-0920-conflict.png`` .. ``fig06-axis-a-eval-results.png``)
    built directly from ``chart_data_snapshot.json`` and
    ``axis_a_summary_snapshot.json`` using modern HTML/CSS + clean inline SVG.

Every emitted PNG is post-processed through a pure-stdlib PNG chunk sanitizer
that validates input chunk CRCs, rejects unknown critical chunks, and strips
all ancillary metadata chunks (``tEXt``, ``iTXt``, ``zTXt``, ``eXIf``,
``tIME``, etc.) while preserving image pixels and color space chunks.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SAFE_PNG_CHUNKS: frozenset[bytes] = frozenset(
    {b"IHDR", b"PLTE", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"IDAT", b"IEND"}
)

DEFAULT_CHARTS_DIR = Path("articles/article-1/charts")
DEFAULT_CHART_SNAPSHOT = DEFAULT_CHARTS_DIR / "chart_data_snapshot.json"
DEFAULT_AXIS_A_SNAPSHOT = Path("foundry/eval/axis_a/axis_a_summary_snapshot.json")
DEFAULT_AXIS_A_CORRECTED_SNAPSHOT = Path(
    "foundry/eval/axis_a/axis_a_corrected_audit_snapshot.json"
)
DEFAULT_OUTPUT_DIR = Path("articles/article-1/images")
DEFAULT_RAW_SUBDIR = Path("captures/raw")
DEFAULT_ICONS_SUBDIR = Path("captures/icons")
DEFAULT_CARD_CSS_WIDTH = 1200
DEFAULT_SCALE_FACTOR = 2.0

_CSS_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:px)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class HighlightBox:
    """In-image highlight rectangle in raw screenshot pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    color: str = "#EF4444"
    radius: int = 8


@dataclass(frozen=True)
class LegendItem:
    """Color-coded box legend item shown inside the bottom banner."""

    color: str
    label: str


@dataclass(frozen=True)
class ScreenshotSpec:
    """Crop, highlight, and Japanese bottom-banner specification for one slot."""

    slot_id: str
    raw_filename: str
    output_filename: str
    crop_x: int
    crop_y: int
    crop_w: int
    crop_h: int
    banner_title: str
    legend_items: tuple[LegendItem, ...]
    boxes: tuple[HighlightBox, ...]
    banner_accent: str = "#EF4444"
    banner_height_css: int = 160
    expected_raw_size: tuple[int, int] | None = (1920, 889)


@dataclass(frozen=True)
class ChartSpec:
    """Source SVG chart and target Zenn PNG filename pair."""

    chart_id: str
    svg_filename: str
    output_filename: str


SCREENSHOT_SPECS: tuple[ScreenshotSpec, ...] = (
    ScreenshotSpec(
        slot_id="slot01",
        raw_filename="slot01_ont_spike_g0_agent.png",
        output_filename="slot01-ont-spike-g0-dark.png",
        crop_x=68,
        crop_y=50,
        crop_w=1838,
        crop_h=824,
        banner_title=(
            "新 Fabric IQ Ontology（3 表バインド）と Ontology Agent 実測：\n"
            "3 店舗の売上・問い合わせ件数が Spark SQL 真値と 100% 一致"
        ),
        legend_items=(
            LegendItem(
                "#EF4444",
                "赤枠：Ontology Agent 実測回答テーブル"
                "（渋谷 1,868,292 / 1・新宿 1,447,773 / 1・横浜みなとみらい 1,323,338 / 4）",
            ),
            LegendItem(
                "#F59E0B",
                "橙枠：3 エンティティ（Store / SalesRecord / Inquiry）と 2 リレーション",
            ),
        ),
        boxes=(
            HighlightBox(x=782, y=312, width=214, height=384, color="#F59E0B"),
            HighlightBox(x=1562, y=274, width=332, height=224, color="#EF4444"),
        ),
        banner_accent="#EF4444",
        banner_height_css=212,
    ),
    ScreenshotSpec(
        slot_id="slot02",
        raw_filename="slot02_ont_contoso_coffee_highres.png",
        output_filename="slot02-ont-contoso-coffee-dark.png",
        crop_x=460,
        crop_y=200,
        crop_w=3214,
        crop_h=2492,
        banner_title=(
            "本番 Ontology（ont_contoso_coffee）関連グラフ拡大：\n"
            "12 エンティティ・10 リレーション"
        ),
        legend_items=(
            LegendItem(
                "#0284C7",
                "店舗軸（中央 Store 中心）："
                "POS 注文・4 系統矛盾突合・天気補正残差・Excel 日報・問い合わせを接続",
            ),
            LegendItem(
                "#F59E0B",
                "工場・品質軸（上〜右）："
                "設備（Equipment）・製造ロット（ProductionLot）・設備故障・商品（Product）を接続",
            ),
            LegendItem(
                "#EF4444",
                "本文復元＆2 業務ルール："
                "左端 TextEntityLink を Inquiry へ接続＋営業矛盾時の留保・本文ロット合算を定義",
            ),
        ),
        boxes=(
            HighlightBox(x=1882, y=1825, width=369, height=79, color="#0284C7", radius=8),
            HighlightBox(x=1872, y=232, width=390, height=658, color="#F59E0B", radius=10),
            HighlightBox(x=525, y=1825, width=369, height=79, color="#EF4444", radius=8),
        ),
        banner_accent="#0284C7",
        banner_height_css=252,
        expected_raw_size=(4000, 2700),
    ),
    ScreenshotSpec(
        slot_id="slot03",
        raw_filename="slot03_pbi_page1_casebook.png",
        output_filename="slot03-pbi-page1-casebook-dark.png",
        crop_x=400,
        crop_y=132,
        crop_w=1344,
        crop_h=726,
        banner_title=(
            "Power BI 事件簿（Page 1）：\n"
            "大雨 16 時閉店 32 店舗日（閉店後 POS 29・2 対 2 対立 23）と 5 大事件"
        ),
        legend_items=(
            LegendItem(
                "#F59E0B",
                "橙枠：主要 KPI（大雨16時閉店 32 / 閉店後POS 29 / 16時超注文 74 / "
                "RST-02 51 / 値上げ解約 125）",
            ),
            LegendItem(
                "#EF4444",
                "赤枠：4 系統矛盾一覧（大雨 16 時閉店 29 店舗日中、4 系統 2 対 2 対立は "
                "23 店舗日・閉店後注文降順）",
            ),
            LegendItem(
                "#0284C7",
                "青枠：アプリ棒グラフは全期間OS合算 74.6%（Android全期間 49.6%・障害中 34.2%）",
            ),
        ),
        boxes=(
            HighlightBox(x=422, y=188, width=1070, height=116, color="#F59E0B"),
            HighlightBox(x=422, y=320, width=642, height=256, color="#EF4444"),
            HighlightBox(x=1080, y=320, width=636, height=256, color="#0284C7"),
        ),
        banner_accent="#EF4444",
        banner_height_css=252,
    ),
    ScreenshotSpec(
        slot_id="slot04",
        raw_filename="slot04_pbi_page2_weather_excel.png",
        output_filename="slot04-pbi-page2-weather-excel-dark.png",
        crop_x=400,
        crop_y=132,
        crop_w=1292,
        crop_h=722,
        banner_title=(
            "Power BI 天気補正残差＆Excel 監査（Page 2）：\n"
            "合計欄誤記 2 件（京都 +¥900・名古屋 -¥1,018）と未提出 3 日を検知"
        ),
        legend_items=(
            LegendItem(
                "#F59E0B",
                "橙枠：日報異常 KPI（未提出 3 店舗日・合計欄誤記 2 件・修正版提出 1 件）",
            ),
            LegendItem(
                "#EF4444",
                "赤枠：Excel 8 書式監査の上位 2 行"
                "（京都四条店 10/01：+¥900 ／ 名古屋栄店 10/24：-¥1,018）",
            ),
        ),
        boxes=(
            HighlightBox(x=1072, y=188, width=610, height=116, color="#F59E0B"),
            HighlightBox(x=426, y=649, width=912, height=45, color="#EF4444", radius=5),
        ),
        banner_accent="#EF4444",
        banner_height_css=212,
    ),
    ScreenshotSpec(
        slot_id="slot05",
        raw_filename="slot05_pbi_page3_axis_a.png",
        output_filename="slot05-pbi-page3-axis-a-dark.png",
        crop_x=400,
        crop_y=174,
        crop_w=1344,
        crop_h=684,
        banner_title=(
            "Power BI 自動評価ダッシュボード（Page 3）：\n"
            "A2 で一時低下した数値一致率が A3（Ontology＋統制）で 81.6% へ反転"
        ),
        legend_items=(
            LegendItem(
                "#F59E0B",
                "橙枠：上部 KPI（68.0% 等）は 4 段階全体集計（固定採点 120 実行の平均・合計）",
            ),
            LegendItem(
                "#EF4444",
                "赤枠：段階別比較（A0 56.3%→A1 71.8%→A2 62.1%→A3 81.6%｜"
                "B02訂正で A3 82.5%・11/30）",
            ),
        ),
        boxes=(
            HighlightBox(x=422, y=188, width=1294, height=116, color="#F59E0B"),
            HighlightBox(x=422, y=322, width=708, height=258, color="#EF4444"),
        ),
        banner_accent="#EF4444",
        banner_height_css=216,
    ),
)

CHART_SPECS: tuple[ChartSpec, ...] = (
    ChartSpec("fig00", "", "fig00-architecture-4stages.png"),
    ChartSpec("fig01", "fig01_shibuya_0920_conflict.svg", "fig01-shibuya-0920-conflict.png"),
    ChartSpec("fig02", "fig02_weather_residual_effect.svg", "fig02-weather-residual-effect.png"),
    ChartSpec("fig03", "fig03_rst02_6systems_graph.svg", "fig03-rst02-6systems-graph.png"),
    ChartSpec("fig04", "fig04_inquiry_300_benchmark.svg", "fig04-inquiry-300-benchmark.png"),
    ChartSpec("fig05", "fig05_estat_pit_leak.svg", "fig05-estat-pit-leak.png"),
    ChartSpec("fig06", "fig06_axis_a_eval_results.svg", "fig06-axis-a-eval-results.png"),
)


def read_png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    """Read (width, height) from a PNG byte buffer's IHDR chunk."""
    if len(png_bytes) < 24 or png_bytes[:8] != PNG_SIGNATURE:
        raise ValueError("Invalid PNG header signature.")
    length, chunk_type = struct.unpack(">I4s", png_bytes[8:16])
    if chunk_type != b"IHDR" or length < 8:
        raise ValueError(f"Expected IHDR as first PNG chunk, got {chunk_type!r}.")
    width, height = struct.unpack(">II", png_bytes[16:24])
    return int(width), int(height)


def strip_png_metadata(png_bytes: bytes) -> bytes:
    """Validate PNG chunk CRCs/structure and keep only safe display chunks.

    Drops ancillary metadata chunks (``tEXt``, ``iTXt``, ``zTXt``, ``eXIf``,
    ``tIME``, private chunks, etc.) and raises ``ValueError`` on corrupted CRCs,
    malformed structure, or unknown critical chunks.
    """
    if len(png_bytes) < 24 or png_bytes[:8] != PNG_SIGNATURE:
        raise ValueError("Invalid PNG header signature.")
    out = bytearray(PNG_SIGNATURE)
    pos = 8
    total = len(png_bytes)
    saw_ihdr = False
    saw_idat = False
    saw_iend = False
    chunk_idx = 0

    while pos + 12 <= total:
        length, chunk_type = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        data_start = pos + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > total:
            raise ValueError(f"Truncated PNG chunk {chunk_type!r} at offset {pos}.")

        data = png_bytes[data_start:data_end]
        (stored_crc,) = struct.unpack(">I", png_bytes[data_end:crc_end])
        computed_crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
        if stored_crc != computed_crc:
            raise ValueError(
                f"CRC mismatch in PNG chunk {chunk_type!r} at offset {pos}: "
                f"expected 0x{computed_crc:08x}, got 0x{stored_crc:08x}."
            )

        if chunk_idx == 0:
            if chunk_type != b"IHDR" or length != 13:
                raise ValueError(f"First PNG chunk must be 13-byte IHDR, got {chunk_type!r}.")
            saw_ihdr = True
        elif chunk_type == b"IHDR":
            raise ValueError("Duplicate IHDR chunk in PNG stream.")

        is_critical = (chunk_type[0] & 0x20) == 0
        if chunk_type in SAFE_PNG_CHUNKS:
            if chunk_type == b"IDAT":
                saw_idat = True
            out.extend(struct.pack(">I", length))
            out.extend(chunk_type)
            out.extend(data)
            out.extend(struct.pack(">I", computed_crc))
        elif is_critical:
            raise ValueError(f"Unsupported critical PNG chunk: {chunk_type!r}.")

        pos = crc_end
        chunk_idx += 1
        if chunk_type == b"IEND":
            if length != 0:
                raise ValueError("PNG IEND chunk must have zero length.")
            saw_iend = True
            break

    if not (saw_ihdr and saw_idat and saw_iend):
        raise ValueError("Incomplete PNG stream (requires IHDR, IDAT, and IEND).")
    if pos != total:
        raise ValueError(f"Unexpected trailing data ({total - pos} bytes) after PNG IEND.")
    return bytes(out)


def _parse_svg_number(raw: str | None) -> int | None:
    if not raw:
        return None
    match = _CSS_NUM_RE.match(raw)
    if not match:
        return None
    val = round(float(match.group(1)))
    return val if val > 0 else None


def parse_svg_dimensions(svg_text: str) -> tuple[int, int]:
    """Extract integer (width, height) strictly from the root ``<svg>`` element."""
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed SVG XML: {exc}") from exc

    local_tag = root.tag.rsplit("}", 1)[-1].lower()
    if local_tag != "svg":
        raise ValueError(f"Expected root <svg> element, got <{local_tag}>.")

    width = _parse_svg_number(root.attrib.get("width"))
    height = _parse_svg_number(root.attrib.get("height"))
    if width is not None and height is not None:
        return width, height

    view_box = root.attrib.get("viewBox", "")
    parts = [p for p in re.split(r"[\s,]+", view_box.strip()) if p]
    if len(parts) == 4:
        try:
            vb_w = round(float(parts[2]))
            vb_h = round(float(parts[3]))
        except ValueError as exc:
            raise ValueError(f"Invalid SVG viewBox values: {view_box!r}") from exc
        if vb_w > 0 and vb_h > 0:
            return vb_w, vb_h

    raise ValueError("Could not determine SVG width/height from root <svg> attributes.")


def find_chromium_browser(explicit: Path | None = None) -> Path:
    """Locate a local Chrome or Microsoft Edge binary for headless rendering."""
    if explicit is not None:
        if explicit.is_file():
            return explicit
        raise FileNotFoundError(f"Specified browser executable not found: {explicit}")

    candidates: list[Path] = []
    if os.name == "nt":
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_var)
            if not base:
                continue
            candidates.append(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")
            candidates.append(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe")

    for name in ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        "No Chrome/Edge browser found for headless PNG rendering. Pass --browser explicitly."
    )


def resolve_raw_captures_dir(explicit: Path | None = None, *, cwd: Path | None = None) -> Path:
    """Locate the read-only raw captures directory in cwd or main git worktree root."""
    if explicit is not None:
        return Path(explicit)

    base = (cwd or Path.cwd()).resolve()
    local_dir = base / DEFAULT_RAW_SUBDIR
    if local_dir.is_dir() and any(local_dir.glob("*.png")):
        return local_dir

    # Discover main repository root when running inside a git worktree
    git_entry = base / ".git"
    if git_entry.is_file():
        content = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
        if content.lower().startswith("gitdir:"):
            gitdir = Path(content.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (base / gitdir).resolve()
            commondir_file = gitdir / "commondir"
            if commondir_file.is_file():
                rel_common = commondir_file.read_text(encoding="utf-8").strip()
                common_git = (gitdir / rel_common).resolve()
                main_root = common_git.parent
                main_dir = main_root / DEFAULT_RAW_SUBDIR
                if main_dir.is_dir() and any(main_dir.glob("*.png")):
                    return main_dir

    return local_dir


def build_screenshot_html(
    spec: ScreenshotSpec,
    raw_png_bytes: bytes,
    *,
    card_width_css: int = DEFAULT_CARD_CSS_WIDTH,
) -> tuple[str, int, int]:
    """Build self-contained HTML for an annotated dark-framed screenshot.

    Returns ``(html_text, viewport_width_css, viewport_height_css)``.
    """
    raw_w, raw_h = read_png_dimensions(raw_png_bytes)
    if spec.expected_raw_size is not None and (raw_w, raw_h) != spec.expected_raw_size:
        exp_w, exp_h = spec.expected_raw_size
        raise ValueError(
            f"Raw capture {spec.raw_filename} is {raw_w}x{raw_h}, expected {exp_w}x{exp_h} "
            f"so crop and highlight box coordinates align accurately."
        )
    if spec.crop_x < 0 or spec.crop_y < 0 or spec.crop_w <= 0 or spec.crop_h <= 0:
        raise ValueError(f"Invalid crop dimensions in {spec.slot_id}: {spec}")
    if spec.crop_x + spec.crop_w > raw_w or spec.crop_y + spec.crop_h > raw_h:
        raise ValueError(
            f"Crop region ({spec.crop_x}+{spec.crop_w}, {spec.crop_y}+{spec.crop_h}) "
            f"exceeds raw image size ({raw_w}x{raw_h}) for {spec.slot_id}."
        )

    pad_x = 20
    pad_top = 20
    pad_bottom = 20
    banner_gap = 16
    inner_w = card_width_css - (pad_x * 2)
    scale = inner_w / spec.crop_w
    disp_h = round(spec.crop_h * scale)
    img_w = raw_w * scale
    img_h = raw_h * scale
    offset_x = -spec.crop_x * scale
    offset_y = -spec.crop_y * scale

    # Normalize SVG stroke width so every screenshot has consistent visual 4px CSS boxes
    svg_stroke = round(4.0 / scale, 2)
    halo_stroke = round(7.5 / scale, 2)

    svg_rects: list[str] = []
    for box in spec.boxes:
        bx = box.x - spec.crop_x
        by = box.y - spec.crop_y
        if bx < 0 or by < 0 or bx + box.width > spec.crop_w or by + box.height > spec.crop_h:
            raise ValueError(
                f"HighlightBox {box} falls outside cropped area for {spec.slot_id}."
            )
        rx = round(box.radius / scale, 2)
        svg_rects.append(
            f'<rect x="{bx}" y="{by}" width="{box.width}" height="{box.height}" '
            f'rx="{rx}" fill="{box.color}" fill-opacity="0.04" '
            f'stroke="#FFFFFF" stroke-opacity="0.90" stroke-width="{halo_stroke}" />'
        )
        svg_rects.append(
            f'<rect x="{bx}" y="{by}" width="{box.width}" height="{box.height}" '
            f'rx="{rx}" fill="none" '
            f'stroke="{box.color}" stroke-width="{svg_stroke}" />'
        )

    legend_html_parts: list[str] = []
    for item in spec.legend_items:
        legend_html_parts.append(
            '<div class="legend-row">'
            f'<span class="swatch" style="border-color:{html.escape(item.color)};"></span>'
            f'<span class="legend-text">{html.escape(item.label)}</span>'
            "</div>"
        )

    banner_title_html = "<br />".join(
        html.escape(line) for line in spec.banner_title.splitlines()
    )
    total_height_css = pad_top + disp_h + 4 + banner_gap + spec.banner_height_css + pad_bottom
    b64_png = base64.b64encode(raw_png_bytes).decode("ascii")

    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {card_width_css}px;
    height: {total_height_css}px;
    overflow: hidden;
    background: #0F172A;
    font-family: "Yu Gothic UI", "Meiryo", "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .card {{
    width: {card_width_css}px;
    height: {total_height_css}px;
    padding: {pad_top}px {pad_x}px {pad_bottom}px {pad_x}px;
    background: #0F172A;
    box-shadow: inset 0 0 0 2px #334155;
    display: flex;
    flex-direction: column;
  }}
  .viewport-frame {{
    position: relative;
    width: {inner_w}px;
    height: {disp_h + 4}px;
    border: 2px solid #334155;
    border-radius: 8px;
    overflow: hidden;
    background: #FFFFFF;
    flex-shrink: 0;
  }}
  .crop-img {{
    position: absolute;
    left: {offset_x:.3f}px;
    top: {offset_y:.3f}px;
    width: {img_w:.3f}px;
    height: {img_h:.3f}px;
    display: block;
    max-width: none;
    image-rendering: -webkit-optimize-contrast;
  }}
  .overlay-svg {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .banner {{
    margin-top: {banner_gap}px;
    height: {spec.banner_height_css}px;
    padding: 18px 24px;
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 12px;
    flex-shrink: 0;
  }}
  .banner-title {{
    font-size: 30px;
    line-height: 1.38;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: 0.01em;
  }}
  .legend-list {{
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .legend-row {{
    display: flex;
    align-items: flex-start;
    gap: 11px;
    font-size: 21px;
    line-height: 1.42;
    font-weight: 500;
    color: #E2E8F0;
  }}
  .swatch {{
    display: inline-block;
    width: 18px;
    height: 18px;
    margin-top: 5px;
    border: 3.5px solid #EF4444;
    border-radius: 3px;
    flex-shrink: 0;
    background: rgba(255, 255, 255, 0.06);
  }}
</style>
</head>
<body>
  <div class="card">
    <div class="viewport-frame">
      <img class="crop-img" src="data:image/png;base64,{b64_png}" alt="" />
      <svg class="overlay-svg" viewBox="0 0 {spec.crop_w} {spec.crop_h}"
           preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
        {"".join(svg_rects)}
      </svg>
    </div>
    <div class="banner">
      <div class="banner-title">{banner_title_html}</div>
      <div class="legend-list">
        {"".join(legend_html_parts)}
      </div>
    </div>
  </div>
</body>
</html>
"""
    return doc, card_width_css, total_height_css


def build_chart_html(svg_text: str) -> tuple[str, int, int]:
    """Wrap an SVG chart in a pixel-exact HTML document for headless PNG rasterization."""
    width, height = parse_svg_dimensions(svg_text)
    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: #FFFFFF;
  }}
  svg {{
    display: block;
    width: {width}px;
    height: {height}px;
  }}
</style>
</head>
<body>
{svg_text}
</body>
</html>
"""
    return doc, width, height


_EDITORIAL_PALETTE = {
    "paper": "#FFFFFF",
    "surface": "#FFFFFF",
    "ink": "#181C25",
    "muted": "#475569",
    "soft": "#64748B",
    "soft_text": "#526074",
    "rule": "#E2E8F0",
    "rule_strong": "#CBD5E1",
    "border": "#E2E8F0",
    "accent": "#BF4520",
    "secondary": "#23538A",
    "band": "#F8FAFC",
    "bar_neutral": "#CBD5E1",
}

_EDITORIAL_BASE_CSS = """
  :root {
    color-scheme: light;
    --paper: #FFFFFF;
    --surface: #FFFFFF;
    --ink: #181C25;
    --muted: #475569;
    --soft: #64748B;
    --soft-text: #526074;
    --rule: #E2E8F0;
    --rule-strong: #CBD5E1;
    --border: #E2E8F0;
    --accent: #BF4520;
    --accent-tint: color-mix(in oklab, var(--accent) 6%, var(--surface));
    --secondary: #23538A;
    --secondary-tint: color-mix(in oklab, var(--secondary) 6%, var(--surface));
    --neutral-wash: color-mix(in oklab, var(--ink) 3%, var(--surface));
    --font-sans: "Yu Gothic UI", "Meiryo", system-ui, sans-serif;
    --font-mono: "Cascadia Mono", "Consolas", ui-monospace, monospace;
  }
  @media (forced-colors: active) {
    :root {
      --paper: Canvas;
      --surface: Canvas;
      --ink: CanvasText;
      --muted: CanvasText;
      --soft-text: GrayText;
      --rule: GrayText;
      --border: CanvasText;
      --accent: Highlight;
      --secondary: LinkText;
    }
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  html { font-size: 16px; }
  body {
    width: 1200px;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--font-sans);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    text-rendering: geometricPrecision;
  }
  .sheet {
    width: 1200px;
    padding: 32px 40px 26px 40px;
    background: var(--paper);
    display: flex;
    flex-direction: column;
  }
  .fig-header {
    padding-bottom: 14px;
    border-bottom: 1px solid var(--rule);
  }
  .fig-title {
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.3;
    letter-spacing: -0.01em;
    color: var(--ink);
    text-wrap: balance;
  }
  .fig-body {
    flex: 1;
    padding: 20px 0 18px 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }
  .fig-footer {
    padding-top: 12px;
    border-top: 1px solid var(--rule);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 20px;
    font-size: 1rem;
    line-height: 1.45;
    color: var(--soft-text);
  }
  .fig-footer .source {
    flex-shrink: 0;
    text-align: right;
  }
  .num, table, svg {
    font-variant-numeric: tabular-nums;
  }
  .mono {
    font-family: var(--font-mono);
  }
  .section-block + .section-block {
    margin-top: 22px;
    padding-top: 20px;
    border-top: 1px solid var(--rule);
  }
  .section-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px 20px;
    margin-bottom: 12px;
  }
  .section-title {
    font-size: 1.3125rem;
    font-weight: 700;
    line-height: 1.32;
    color: var(--ink);
  }
  .inline-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 22px;
    font-size: 1.125rem;
    line-height: 1.35;
    color: var(--muted);
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  svg {
    display: block;
    overflow: visible;
  }
"""


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _round_half_up(value: float, digits: int = 1) -> float:
    quant = Decimal("1") if digits == 0 else Decimal(f"1e-{digits}")
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def _fmt_half_up(value: float, digits: int = 1, *, signed: bool = False) -> str:
    rounded = _round_half_up(value, digits)
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    return format(rounded, fmt)


def _editorial_document(
    *,
    title: str,
    body_html: str,
    footer_left: str,
    footer_right: str,
    canvas_height_css: int,
    extra_css: str = "",
) -> tuple[str, int, int]:
    """Assemble a clean self-contained technical HTML figure at 1200px CSS width."""
    footer_left_html = "<br />".join(_esc(line) for line in footer_left.splitlines())
    doc = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<style>
{_EDITORIAL_BASE_CSS}
  .sheet {{
    min-height: {canvas_height_css}px;
  }}
{extra_css}
</style>
</head>
<body>
  <main class="sheet">
    <header class="fig-header">
      <h1 class="fig-title">{_esc(title)}</h1>
    </header>
    <section class="fig-body">
{body_html}
    </section>
    <footer class="fig-footer">
      <span>{footer_left_html}</span>
      <span class="source">{_esc(footer_right)}</span>
    </footer>
  </main>
</body>
</html>
"""
    return doc, DEFAULT_CARD_CSS_WIDTH, canvas_height_css


def _hhmm_to_hours(ts: str) -> float:
    parts = ts.split(":")
    hour = int(parts[0])
    minute = int(parts[1]) if len(parts) > 1 else 0
    sec = int(parts[2]) if len(parts) > 2 else 0
    return hour + minute / 60.0 + sec / 3600.0


def _diamond_points(cx: float, cy: float, radius: float) -> str:
    return (
        f"{cx:.1f},{cy - radius:.1f} {cx + radius:.1f},{cy:.1f} "
        f"{cx:.1f},{cy + radius:.1f} {cx - radius:.1f},{cy:.1f}"
    )


def _build_fig01_html(d1: dict[str, Any]) -> tuple[str, int, int]:
    """Fig 01: Shibuya 2026-09-20 dual-lane synchronized timeline."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"
    axis_left = 276.0
    hour_px = 62.0  # 13 hours (09:00..22:00) = 806px
    axis_right = 1112.0

    def tx(ts: str) -> float:
        return axis_left + (_hhmm_to_hours(ts) - 9.0) * hour_px

    x_16 = tx(str(d1["closure_hour"]))
    x_17 = tx(str(d1["hvac_stop_time"]))

    after_events = [e for e in d1["pos_events"] if e["after_16h"]]
    n_after = len(after_events)
    canonical_offsets = (-2.0, -4.0, 46.0, 40.0)
    min_label_dx = 152.0
    placed_after: list[tuple[dict[str, Any], float, float, bool, int]] = []
    lane_last_x: dict[tuple[bool, int], float] = {}
    max_above_tier = 0
    max_below_tier = 0
    for idx, ev in enumerate(after_events):
        ex = tx(str(ev["time"]))
        above = idx % 2 == 0
        x_off = canonical_offsets[idx] if idx < len(canonical_offsets) else 0.0
        lx = max(x_16 + 84.0, min(axis_right - 84.0, ex + x_off))
        tier = 0
        while (above, tier) in lane_last_x and abs(lx - lane_last_x[(above, tier)]) < min_label_dx:
            tier += 1
        lane_last_x[(above, tier)] = lx
        if above:
            max_above_tier = max(max_above_tier, tier)
        else:
            max_below_tier = max(max_below_tier, tier)
        placed_after.append((ev, ex, lx, above, tier))

    tier_pad = 54.0
    above_extra_h = max_above_tier * tier_pad
    below_extra_h = max_below_tier * tier_pad
    late_shifts = d1["late_shifts"]
    shift_pitch = 38.0 if len(late_shifts) <= 3 else 32.0
    shift_h = min(30.0, shift_pitch - 6.0)
    extra_shift_h = max(0, int(len(late_shifts) * shift_pitch) - 114)
    extra_svg_h = int(above_extra_h + below_extra_h) + extra_shift_h
    svg_h = 636 + extra_svg_h
    grid_h = 564 + extra_svg_h
    grid_bottom = 628 + extra_svg_h
    pos_y = 412.0 + above_extra_h
    shift_start_y = 508.0 + above_extra_h + below_extra_h

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 1120 {svg_h}" width="1120" height="{svg_h}" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig01-title fig01-desc">',
        '<title id="fig01-title">渋谷店 2026-09-20 の 4 系統ログ比較</title>',
        '<desc id="fig01-desc">16:00 を境に閉店側 2 系統（休業記録と空調停止・電力急落）と'
        "営業側 2 系統（POS レシート 4 件と 21 時台退勤 3 名）が対立する時系列図。</desc>",
    ]

    # Subtle highlight wash for 16:00+ conflict window
    svg_parts.append(
        f'<rect x="{x_16:.1f}" y="64" width="{axis_right - x_16:.1f}" height="{grid_h}" '
        f'fill="{p["accent"]}" fill-opacity="0.035" />'
    )

    # Vertical hourly gridlines & top time ruler (09:00..22:00)
    for h in range(9, 23):
        xh = axis_left + (h - 9) * hour_px
        is_16 = h == 16
        if not is_16:
            svg_parts.append(
                f'<line x1="{xh:.1f}" y1="64" x2="{xh:.1f}" y2="{grid_bottom}" '
                f'stroke="{p["rule"]}" stroke-width="1" />'
            )
        tick_color = p["accent"] if is_16 else p["soft_text"]
        tick_weight = "700" if is_16 else "600"
        svg_parts.append(
            f'<text x="{xh:.1f}" y="52" text-anchor="middle" fill="{tick_color}" '
            f'font-family="{mono}" font-size="16" font-weight="{tick_weight}">'
            f"{h:02d}:00</text>"
        )

    svg_parts.append(
        f'<text x="{(x_16 + axis_right) / 2:.1f}" y="22" text-anchor="middle" '
        f'fill="{p["accent"]}" font-size="17" font-weight="700">'
        "16:00 以降（閉店側と営業側が対立）</text>"
    )

    # 16:00 primary dashed divider drawn behind foreground bars & callouts
    svg_parts.append(
        f'<line x1="{x_16:.1f}" y1="64" x2="{x_16:.1f}" y2="{grid_bottom}" '
        f'stroke="{p["accent"]}" stroke-width="2" stroke-dasharray="6 4" />'
    )

    reg_open = d1.get("store_regular_open_time")
    gold_ratio_pct = d1.get("gold_median_energy_ratio_pct")
    c2v2_days = d1.get("all_period_rain16_conflict_2v2_days")

    # Left lane headers (closed side — clean typography only, no decorative vertical bar)
    svg_parts.extend(
        [
            f'<text x="0" y="88" fill="{p["secondary"]}" font-size="17" font-weight="700">'
            "閉店側（2 系統）</text>",
            f'<text x="0" y="116" fill="{p["ink"]}" font-size="20" font-weight="700">'
            "休業記録</text>",
            f'<text x="0" y="140" fill="{p["soft_text"]}" font-size="17">'
            f'{_esc(d1["closure_id"])} · 東京 {d1["tokyo_precip_mm"]:.1f} mm</text>',
            f'<text x="0" y="202" fill="{p["ink"]}" font-size="20" font-weight="700">'
            "空調・30分電力</text>",
            f'<text x="0" y="227" fill="{p["soft_text"]}" font-size="17">'
            f'17–21時 {d1["energy_17_21_kwh"]:.2f} kWh</text>',
            f'<text x="0" y="252" fill="{p["secondary"]}" font-size="17" font-weight="700">'
            f'同月日曜平均比 {d1["energy_ratio_pct"]:.1f}%</text>',
        ]
    )
    if gold_ratio_pct is not None:
        svg_parts.append(
            f'<text x="0" y="276" fill="{p["soft_text"]}" font-size="16">'
            f"Gold中央値比 {float(gold_ratio_pct):.2f}%</text>"
        )

    # Row 1: Closure schedule bar
    pre_close_lbl = (
        f"表示範囲内の閉店前（09:00〜16:00・通常開店{reg_open}）"
        if reg_open
        else "表示範囲内の閉店前（09:00〜16:00）"
    )
    svg_parts.extend(
        [
            f'<rect x="{axis_left:.1f}" y="78" width="{x_16 - axis_left - 3:.1f}" height="44" '
            f'rx="4" fill="{p["surface"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" />',
            f'<text x="{(axis_left + x_16) / 2:.1f}" y="106" text-anchor="middle" '
            f'fill="{p["muted"]}" font-size="16" font-weight="600">'
            f"{_esc(pre_close_lbl)}</text>",
            f'<rect x="{x_16 + 3:.1f}" y="78" width="{axis_right - x_16 - 3:.1f}" height="44" '
            f'rx="4" fill="#EFF3F8" stroke="{p["secondary"]}" stroke-width="1.5" />',
            f'<text x="{(x_16 + axis_right) / 2:.1f}" y="106" text-anchor="middle" '
            f'fill="{p["secondary"]}" font-size="18" font-weight="700">'
            f'16:00 閉店記録（大雨 {d1["tokyo_precip_mm"]:.1f} mm）</text>',
        ]
    )

    # Row 2: 30-min electricity bars (baseline y=292, max 11 kWh -> 116px height)
    bar_base_y = 292.0
    max_kwh = 11.0
    bar_max_h = 116.0
    for ref_kwh in (0, 5, 10):
        ry = bar_base_y - (ref_kwh / max_kwh) * bar_max_h
        stroke_c = p["rule_strong"] if ref_kwh == 0 else p["rule"]
        svg_parts.append(
            f'<line x1="{axis_left:.1f}" y1="{ry:.1f}" x2="{axis_right:.1f}" y2="{ry:.1f}" '
            f'stroke="{stroke_c}" stroke-width="1" />'
        )
        if ref_kwh in (5, 10):
            svg_parts.append(
                f'<text x="{axis_left - 10:.1f}" y="{ry + 6:.1f}" text-anchor="end" '
                f'fill="{p["soft_text"]}" font-family="{mono}" font-size="16">'
                f"{ref_kwh}</text>"
            )

    svg_parts.append(
        f'<text x="{axis_left - 10:.1f}" y="{bar_base_y - bar_max_h - 8:.1f}" text-anchor="end" '
        f'fill="{p["soft_text"]}" font-family="{mono}" font-size="16">kWh</text>'
    )

    for pt in d1["energy_series"]:
        bx = tx(str(pt["time"]))
        kwh = float(pt["electricity_kwh"])
        bh = (kwh / max_kwh) * bar_max_h
        by = bar_base_y - bh
        is_standby = _hhmm_to_hours(str(pt["time"])) >= 17.0
        fill_c = p["secondary"] if is_standby else p["bar_neutral"]
        fill_op = "0.88" if is_standby else "0.90"
        svg_parts.append(
            f'<rect x="{bx + 3:.1f}" y="{by:.1f}" width="24" height="{bh:.1f}" rx="2" '
            f'fill="{fill_c}" fill-opacity="{fill_op}" />'
        )

    standby_vals = [
        float(pt["electricity_kwh"])
        for pt in d1["energy_series"]
        if _hhmm_to_hours(str(pt["time"])) >= 17.0
    ]
    standby_mean = sum(standby_vals) / len(standby_vals) if standby_vals else 0.0
    standby_min = min(standby_vals) if standby_vals else 0.0
    standby_max = max(standby_vals) if standby_vals else 0.0

    # Callout in open air above 17:00 standby bars
    svg_parts.extend(
        [
            f'<line x1="{x_17:.1f}" y1="156" x2="{x_17:.1f}" y2="{bar_base_y:.0f}" '
            f'stroke="{p["secondary"]}" stroke-width="1.5" stroke-dasharray="4 3" />',
            f'<text x="{x_17 + 12:.1f}" y="186" fill="{p["secondary"]}" '
            'font-size="19" font-weight="700">'
            f'17:00 空調停止（{_esc(d1["hvac_stop_log_id"])}）</text>',
            f'<text x="{x_17 + 12:.1f}" y="214" fill="{p["muted"]}" '
            'font-size="17" font-weight="600">'
            f"以降 約 {standby_mean:.1f} kWh（{standby_min:.2f}〜{standby_max:.2f}）へ急落</text>",
            f'<text x="{axis_left + 10:.1f}" y="160" fill="{p["soft_text"]}" '
            'font-size="17" font-weight="500">'
            "営業電力 8.4〜10.5 kWh / 30分</text>",
        ]
    )

    # Lane divider
    svg_parts.append(
        f'<line x1="0" y1="312" x2="1120" y2="312" '
        f'stroke="{p["rule_strong"]}" stroke-width="1.2" />'
    )

    # Lower lane left headers (open side — clean typography only, no decorative vertical bar)
    svg_parts.extend(
        [
            f'<text x="0" y="346" fill="{p["accent"]}" font-size="17" font-weight="700">'
            "営業側（2 系統）</text>",
            f'<text x="0" y="{pos_y - 28:.0f}" fill="{p["ink"]}" font-size="20" font-weight="700">'
            "POS 完了レシート</text>",
            f'<text x="0" y="{pos_y - 2:.0f}" fill="{p["accent"]}" '
            'font-size="17" font-weight="700">'
            f'16時以降 {d1["after_16h_pos_count"]} 件（全 {len(d1["pos_events"])} 件）</text>',
            f'<text x="0" y="{shift_start_y + 36:.0f}" fill="{p["ink"]}" '
            'font-size="20" font-weight="700">'
            "人事勤怠打刻</text>",
            f'<text x="0" y="{shift_start_y + 62:.0f}" fill="{p["soft_text"]}" font-size="17">'
            f'21時台退勤 {len(d1["late_shifts"])} 名</text>',
        ]
    )

    # Row 3: POS receipts timeline
    svg_parts.append(
        f'<line x1="{axis_left:.1f}" y1="{pos_y:.1f}" x2="{axis_right:.1f}" y2="{pos_y:.1f}" '
        f'stroke="{p["rule_strong"]}" stroke-width="1.8" />'
    )
    pre_count = sum(1 for e in d1["pos_events"] if not e["after_16h"])
    svg_parts.append(
        f'<text x="{axis_left + 10:.1f}" y="{pos_y - 24:.1f}" fill="{p["soft_text"]}" '
        f'font-size="17" font-weight="500">'
        f"16 時前の完了レシート {pre_count} 件（09:42〜14:54）</text>"
    )

    for ev in d1["pos_events"]:
        ex = tx(str(ev["time"]))
        if not ev["after_16h"]:
            svg_parts.append(
                f'<circle cx="{ex:.1f}" cy="{pos_y:.1f}" r="6" '
                f'fill="{p["surface"]}" stroke="{p["soft"]}" stroke-width="2" />'
            )

    # Post-16:00 coral diamond receipts with collision-aware orthogonal elbow callouts
    for idx, (ev, ex, lx, above, tier) in enumerate(placed_after):
        suffix = " 最終" if idx == n_after - 1 else ""
        short_time = str(ev["time"])[:5]
        amt = f"¥{int(ev['amount_jpy']):,}"
        oid = str(ev["order_id"])
        tier_shift = tier * tier_pad

        if above:
            elbow_y = pos_y - 24.0 - tier_shift
            line1_y = pos_y - 58.0 - tier_shift
            line2_y = pos_y - 34.0 - tier_shift
            if abs(lx - ex) > 12.0:
                sgn = 1.0 if lx > ex else -1.0
                leader = (
                    f'<path d="M {ex:.1f},{pos_y - 9:.1f} V {elbow_y + 6:.1f} '
                    f'Q {ex:.1f},{elbow_y:.1f} {ex + sgn * 6:.1f},{elbow_y:.1f} '
                    f'H {lx:.1f}" fill="none" stroke="{p["accent"]}" stroke-width="1.5" />'
                )
            else:
                leader = (
                    f'<line x1="{ex:.1f}" y1="{pos_y - 9:.1f}" x2="{ex:.1f}" '
                    f'y2="{elbow_y:.1f}" stroke="{p["accent"]}" stroke-width="1.5" />'
                )
        else:
            elbow_y = pos_y + 24.0 + tier_shift
            line1_y = pos_y + 48.0 + tier_shift
            line2_y = pos_y + 72.0 + tier_shift
            if abs(lx - ex) > 12.0:
                sgn = 1.0 if lx > ex else -1.0
                leader = (
                    f'<path d="M {ex:.1f},{pos_y + 9:.1f} V {elbow_y - 6:.1f} '
                    f'Q {ex:.1f},{elbow_y:.1f} {ex + sgn * 6:.1f},{elbow_y:.1f} '
                    f'H {lx:.1f}" fill="none" stroke="{p["accent"]}" stroke-width="1.5" />'
                )
            else:
                leader = (
                    f'<line x1="{ex:.1f}" y1="{pos_y + 9:.1f}" x2="{ex:.1f}" '
                    f'y2="{elbow_y:.1f}" stroke="{p["accent"]}" stroke-width="1.5" />'
                )

        svg_parts.extend(
            [
                leader,
                f'<polygon points="{_diamond_points(ex, pos_y, 8.5)}" '
                f'fill="{p["accent"]}" stroke="{p["surface"]}" stroke-width="1.6" />',
                f'<text x="{lx:.1f}" y="{line1_y:.1f}" text-anchor="middle" '
                f'fill="{p["accent"]}" font-size="18" font-weight="700">'
                f"{_esc(short_time)} {_esc(amt)}{_esc(suffix)}</text>",
                f'<text x="{lx:.1f}" y="{line2_y:.1f}" text-anchor="middle" '
                f'font-family="{mono}" fill="{p["soft_text"]}" '
                f'font-size="16">{_esc(oid)}</text>',
            ]
        )

    # Row 4: Attendance shift bars (data-driven vertical placement)
    for idx, shift in enumerate(late_shifts):
        sy = shift_start_y + idx * shift_pitch
        sx1 = tx(str(shift["clock_in"]))
        sx2 = tx(str(shift["clock_out"]))
        bw = max(12.0, sx2 - sx1)
        label = (
            f"{shift['employee_id']}（{shift['shift_type']}）"
            f"{shift['clock_in']}〜{shift['clock_out']}"
        )
        label_x = max(sx1 + 10.0, x_16 + 10.0) if sx1 < x_16 < sx1 + 180.0 else sx1 + 10.0
        svg_parts.extend(
            [
                f'<rect x="{sx1:.1f}" y="{sy:.1f}" width="{bw:.1f}" height="{shift_h:.1f}" rx="4" '
                f'fill="#FAF0ED" stroke="{p["accent"]}" stroke-width="1.4" />',
                f'<circle cx="{sx2:.1f}" cy="{sy + shift_h / 2:.1f}" r="4.5" '
                f'fill="{p["accent"]}" />',
                f'<text x="{label_x:.1f}" y="{sy + shift_h * 0.72:.1f}" fill="{p["ink"]}" '
                f'font-size="16" font-weight="700">{_esc(label)}</text>',
            ]
        )

    svg_parts.append("</svg>")

    body_html = f'      <div class="timeline-wrap">{"".join(svg_parts)}</div>'
    c2v2_suffix = (
        f"、うち 4 系統 2 対 2 対立は {int(c2v2_days)} 店舗日" if c2v2_days is not None else ""
    )
    gold_suffix = (
        f"［Gold通常営業日中央値比 {float(gold_ratio_pct):.2f}%］"
        if gold_ratio_pct is not None
        else ""
    )
    footer_left = (
        f"※ 大雨 16 時閉店 {d1['all_period_rain16_store_days']} 店舗日中 "
        f"{d1['all_period_rain16_conflict_days']} 店舗日で閉店後 POS（計 "
        f"{d1['all_period_rain16_after_orders']} 件）{c2v2_suffix}\n"
        f"※ 電力比 {d1['energy_ratio_pct']:.1f}% は同月他日曜平均比{gold_suffix}"
    )
    footer_right = "出典: Contoso Coffee v1.0.0・気象庁"
    return _editorial_document(
        title=f"{d1['store_name']}（{d1['date']}）の 4 系統ログ比較",
        body_html=body_html,
        footer_left=footer_left,
        footer_right=footer_right,
        canvas_height_css=840 + extra_svg_h,
    )


def _build_fig02_html(d2: dict[str, Any]) -> tuple[str, int, int]:
    """Fig 02: Clean white 2-section stack — R^2 progression (top) + z-score dumbbell (bottom)."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"

    # Clean Japanese labels (strictly no Model 0 / Model 1 / Model 2 jargon)
    stage_display = {
        "baseline_no_weather": ("店舗＋曜日＋月", "基本モデル"),
        "calendar_location": ("＋週末・祝日×立地", "カレンダー補正"),
        "weather_holiday_full": ("＋気象 12 観測所", "フル補正"),
    }

    # Top SVG: Full-width 3-stage horizontal R^2 bars (0.00 -> 0.60 honest zero origin)
    bar_x0 = 264.0
    bar_w_max = 492.0
    r2_ceil = 0.60
    top_svg: list[str] = [
        '<svg viewBox="0 0 1120 222" width="1120" height="222" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig02a-title fig02a-desc">',
        '<title id="fig02a-title">売上予測モデルの精度推移（R²）</title>',
        '<desc id="fig02a-desc">店舗・曜日・月に祝日×立地と気象 12 観測所を段階的に加えた際の'
        "交差検証 R² と時系列検証 R² の向上を示す横棒グラフ。</desc>",
    ]
    for tick in (0.0, 0.2, 0.4, 0.6):
        gx = bar_x0 + (tick / r2_ceil) * bar_w_max
        stroke_c = p["rule_strong"] if tick == 0.0 else p["rule"]
        top_svg.append(
            f'<line x1="{gx:.1f}" y1="4" x2="{gx:.1f}" y2="192" '
            f'stroke="{stroke_c}" stroke-width="1" />'
        )
        top_svg.append(
            f'<text x="{gx:.1f}" y="214" text-anchor="middle" fill="{p["soft_text"]}" '
            f'font-family="{mono}" font-size="16" font-weight="600">{tick:.1f}</text>'
        )

    stage_tops = (6.0, 70.0, 134.0)
    for idx, (st, top_y) in enumerate(zip(d2["model_stages"], stage_tops, strict=True)):
        name, tag = stage_display.get(str(st["id"]), (str(st["label"]), ""))
        is_final = idx == len(d2["model_stages"]) - 1
        cv_r2 = float(st["nested_cv_r2"])
        fwd_r2 = float(st["forward_r2"])
        cv_rmse = round(float(st["nested_cv_rmse"]))
        fwd_rmse = round(float(st["forward_rmse"]))
        w_cv = (cv_r2 / r2_ceil) * bar_w_max
        w_fwd = (fwd_r2 / r2_ceil) * bar_w_max

        if idx > 0:
            top_svg.append(
                f'<line x1="0" y1="{top_y - 7:.1f}" x2="1120" y2="{top_y - 7:.1f}" '
                f'stroke="{p["rule"]}" stroke-width="1" />'
            )

        title_fill = p["secondary"] if is_final else p["ink"]
        top_svg.extend(
            [
                f'<text x="0" y="{top_y + 20:.1f}" fill="{title_fill}" '
                f'font-size="20" font-weight="700">{_esc(name)}</text>',
                f'<text x="0" y="{top_y + 44:.1f}" fill="{p["soft_text"]}" '
                f'font-size="16" font-weight="500">{_esc(tag)}</text>',
                # CV R^2 bar
                f'<rect x="{bar_x0:.1f}" y="{top_y + 1:.1f}" width="{w_cv:.1f}" height="22" '
                f'rx="3" fill="{p["secondary"]}" fill-opacity="{0.94 if is_final else 0.74}" />',
                f'<text x="{bar_x0 + bar_w_max + 22:.1f}" y="{top_y + 19:.1f}" fill="{p["ink"]}" '
                f'font-family="{mono}" font-size="20" font-weight="700">{cv_r2:.4f}</text>',
                f'<text x="1116" y="{top_y + 19:.1f}" text-anchor="end" fill="{p["muted"]}" '
                f'font-family="{mono}" font-size="18" font-weight="600">RMSE ¥{cv_rmse:,}</text>',
                # Forward R^2 bar
                f'<rect x="{bar_x0:.1f}" y="{top_y + 27:.1f}" width="{w_fwd:.1f}" height="22" '
                f'rx="3" fill="#CBD5E1" stroke="{p["secondary"]}" stroke-width="1.1" />',
                f'<text x="{bar_x0 + bar_w_max + 22:.1f}" y="{top_y + 45:.1f}" '
                f'fill="{p["muted"]}" font-family="{mono}" '
                f'font-size="19" font-weight="600">{fwd_r2:.4f}</text>',
                f'<text x="1116" y="{top_y + 45:.1f}" text-anchor="end" fill="{p["soft_text"]}" '
                f'font-family="{mono}" font-size="18">RMSE ¥{fwd_rmse:,}</text>',
            ]
        )
    top_svg.append("</svg>")

    # Bottom SVG: Full-width 6-case Dumbbell z-score shift (-3.0σ .. +2.2σ)
    z_min, z_max = -3.0, 2.2
    plot_l, plot_r = 368.0, 796.0

    def zx(z_val: float) -> float:
        return plot_l + ((z_val - z_min) / (z_max - z_min)) * (plot_r - plot_l)

    x_m15 = zx(-1.5)
    x_p15 = zx(1.5)

    row_h = 54.0
    n_cases = len(d2["cases"])
    plot_bottom = 6.0 + n_cases * row_h
    bottom_svg_h = int(plot_bottom + 34)

    bottom_svg: list[str] = [
        f'<svg viewBox="0 0 1120 {bottom_svg_h}" width="1120" height="{bottom_svg_h}" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig02b-title fig02b-desc">',
        '<title id="fig02b-title">補正前後の異常度（z-score）の変化</title>',
        '<desc id="fig02b-desc">雨天や祝日の残差が平常帯へ縮小する一方、RST-02 回収期間は '
        "+0.36σ のままで売上残差からは検知できないことを示すダンベル比較図。</desc>",
        "<defs>"
        '<marker id="z-arr-sec" markerWidth="8" markerHeight="7" refX="7" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 8 3.5, 0 7" fill="{p["secondary"]}" /></marker>'
        "</defs>",
        # Normal ±1.5σ band
        f'<rect x="{x_m15:.1f}" y="6" width="{x_p15 - x_m15:.1f}" height="{plot_bottom - 6:.1f}" '
        f'fill="{p["band"]}" />',
    ]

    for tick_z in (-3, -2, -1, 0, 1, 2):
        tx_z = zx(float(tick_z))
        is_zero = tick_z == 0
        bottom_svg.append(
            f'<line x1="{tx_z:.1f}" y1="6" x2="{tx_z:.1f}" y2="{plot_bottom:.1f}" '
            f'stroke="{p["ink"] if is_zero else p["rule"]}" '
            f'stroke-width="{1.5 if is_zero else 1}" />'
        )
        lbl = "0σ" if tick_z == 0 else f"{tick_z:+d}σ"
        bottom_svg.append(
            f'<text x="{tx_z:.1f}" y="{plot_bottom + 24:.1f}" text-anchor="middle" '
            f'fill="{p["ink"] if is_zero else p["soft_text"]}" '
            f'font-family="{mono}" font-size="16" '
            f'font-weight="{700 if is_zero else 600}">{lbl}</text>'
        )

    for idx, case in enumerate(d2["cases"]):
        row_top = 6.0 + idx * row_h
        cy = row_top + row_h / 2.0
        is_focal = str(case["kind"]) == "invisible"
        base_z = float(case["base_z"])
        full_z = float(case["full_z"])
        x1, x2 = zx(base_z), zx(full_z)

        if idx > 0:
            bottom_svg.append(
                f'<line x1="0" y1="{row_top:.1f}" x2="1120" y2="{row_top:.1f}" '
                f'stroke="{p["rule"]}" stroke-width="1" />'
            )

        if is_focal:
            bottom_svg.append(
                f'<rect x="0" y="{row_top + 2:.1f}" width="1120" height="{row_h - 4:.1f}" '
                'rx="4" fill="#FDF4F1" />'
            )

        name_fill = p["accent"] if is_focal else p["ink"]
        bottom_svg.extend(
            [
                f'<text x="8" y="{cy - 4:.1f}" fill="{name_fill}" '
                f'font-size="19" font-weight="700">{_esc(case["label"])}</text>',
                f'<text x="8" y="{cy + 18:.1f}" fill="{p["soft_text"]}" '
                f'font-size="16">{_esc(case["tag"])}</text>',
            ]
        )

        if is_focal:
            bottom_svg.extend(
                [
                    f'<circle cx="{x1:.1f}" cy="{cy:.1f}" r="6" '
                    f'fill="{p["surface"]}" stroke="{p["soft"]}" stroke-width="1.8" />',
                    f'<polygon points="{_diamond_points(x2, cy, 9.0)}" '
                    f'fill="{p["accent"]}" stroke="{p["surface"]}" stroke-width="1.6" />',
                ]
            )
            delta_str = f"{base_z:+.2f}σ → {full_z:+.2f}σ"
            note_str = f"+¥{int(case['mean_residual_jpy']):,}・売上では不可視"
            val_fill = p["accent"]
        else:
            dist = abs(x2 - x1)
            if dist >= 16.0:
                direction = 1.0 if x2 > x1 else -1.0
                bottom_svg.append(
                    f'<line x1="{x1 + direction * 6.5:.1f}" y1="{cy:.1f}" '
                    f'x2="{x2 - direction * 8.5:.1f}" y2="{cy:.1f}" '
                    f'stroke="{p["secondary"]}" stroke-width="2.2" '
                    'marker-end="url(#z-arr-sec)" />'
                )
            elif dist >= 4.0:
                bottom_svg.append(
                    f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" '
                    f'stroke="{p["secondary"]}" stroke-width="2" />'
                )
            bottom_svg.extend(
                [
                    f'<circle cx="{x1:.1f}" cy="{cy:.1f}" r="6.5" '
                    f'fill="{p["surface"]}" stroke="{p["soft"]}" stroke-width="2" />',
                    f'<circle cx="{x2:.1f}" cy="{cy:.1f}" r="7.2" '
                    f'fill="{p["secondary"]}" stroke="{p["surface"]}" stroke-width="1.5" />',
                ]
            )
            delta_str = f"{base_z:+.2f}σ → {full_z:+.2f}σ"
            note_str = str(case["note"])
            val_fill = p["secondary"]

        bottom_svg.extend(
            [
                f'<text x="1112" y="{cy - 4:.1f}" text-anchor="end" fill="{val_fill}" '
                f'font-family="{mono}" font-size="19" font-weight="700">'
                f"{_esc(delta_str)}</text>",
                f'<text x="1112" y="{cy + 18:.1f}" text-anchor="end" '
                f'fill="{p["accent"] if is_focal else p["soft_text"]}" '
                f'font-size="17" font-weight="{700 if is_focal else 500}">'
                f"{_esc(note_str)}</text>",
            ]
        )

    bottom_svg.append("</svg>")

    cv_gain = float(d2["nested_cv_r2_gain"])
    fwd_gain = float(d2["forward_r2_gain"])
    first_rmse = round(float(d2["model_stages"][0]["nested_cv_rmse"]))
    last_rmse = round(float(d2["model_stages"][-1]["nested_cv_rmse"]))

    extra_css = """
  .fit-summary {
    margin-top: 8px;
    font-size: 1.0625rem;
    line-height: 1.4;
    color: var(--muted);
  }
  .sw-bar { display: inline-block; width: 16px; height: 11px; border-radius: 2px; }
  .sw-dot { display: inline-block; width: 12px; height: 12px; border-radius: 50%; }
  .sw-dot-pre { background: #FFF; border: 2px solid var(--soft); }
  .sw-dot-post { background: var(--secondary); }
  .sw-dia {
    display: inline-block; width: 11px; height: 11px;
    background: var(--accent); transform: rotate(45deg);
  }
  .sw-band {
    display: inline-block; width: 16px; height: 12px;
    background: #F8FAFC; border: 1px solid var(--rule-strong); border-radius: 2px;
  }
"""
    body_html = f"""      <div class="section-block">
        <div class="section-head">
          <div class="section-title">予測モデルの精度推移（R²・RMSE）</div>
          <div class="inline-legend">
            <span class="legend-item">
              <span class="sw-bar" style="background:var(--secondary);">
              </span>交差検証（5-fold CV）
            </span>
            <span class="legend-item">
              <span class="sw-bar" style="background:#CBD5E1;border:1px solid var(--secondary);">
              </span>時系列検証（過去→未来）
            </span>
          </div>
        </div>
        {"".join(top_svg)}
        <div class="fit-summary num">
          改善幅：交差検証 <strong>+{cv_gain:.4f}</strong> ／
          時系列検証 <strong>+{fwd_gain:.4f}</strong>
          （RMSE ¥{first_rmse:,} → ¥{last_rmse:,}）
        </div>
      </div>
      <div class="section-block">
        <div class="section-head">
          <div class="section-title">補正前後の売上残差（z-score）の変化</div>
          <div class="inline-legend">
            <span class="legend-item"><span class="sw-dot sw-dot-pre"></span>補正前</span>
            <span class="legend-item"><span class="sw-dot sw-dot-post"></span>補正後</span>
            <span class="legend-item"><span class="sw-dia"></span>売上では不可視</span>
            <span class="legend-item"><span class="sw-band"></span>平常帯（±1.5σ）</span>
          </div>
        </div>
        {"".join(bottom_svg)}
      </div>"""

    z_base = d2.get("robust_z_ge3_baseline")
    z_full = d2.get("robust_z_ge3_full")
    z_new = d2.get("robust_z_ge3_new")
    z_note = (
        f"※ |z|>=3 異常候補は {int(z_base)}→{int(z_full)} 件（新規 {int(z_new)} 件）へ増加。"
        "残差は店舗別ロバスト z-score（1.4826×MAD）\n"
        if (z_base is not None and z_full is not None and z_new is not None)
        else ""
    )
    return _editorial_document(
        title="天気・祝日補正モデルの精度と売上残差の変化",
        body_html=body_html,
        footer_left=(
            f"{z_note}"
            f"対象: 営業 {d2['n_open_store_days']:,} 店舗日・"
            f"気象 {d2['n_jma_stations_retail']} 観測所"
        ),
        footer_right=(
            f"出典: Contoso Coffee v1.0.0・気象庁 {d2['n_jma_stations_total']} 観測所"
        ),
        canvas_height_css=926,
        extra_css=extra_css,
    )


def _build_fig03_html(d3: dict[str, Any]) -> tuple[str, int, int]:
    """Fig 03: RST-02 6-system causal flow — top-to-bottom 5-tier orthogonal vertical layout."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"

    ret_jul_pct = round((float(d3["returns_jul"]) / float(d3["returns_h1_avg"]) - 1.0) * 100)
    ret_aug_pct = round((float(d3["returns_aug"]) / float(d3["returns_h1_avg"]) - 1.0) * 100)

    cx = 560
    cw = 800
    c_left = cx - cw // 2  # 160
    l_x, l_w = 0, 536
    r_x, r_w = 584, 536
    l_cx = l_x + l_w // 2  # 268 (lands cleanly inside [160, 960] of row 4)
    r_cx = r_x + r_w // 2  # 852

    y1, h1 = 8, 124    # 01 IoT
    y2, h2 = 192, 124  # 02 MES
    y3, h3 = 396, 156  # 03 Inquiries | 04 Returns
    y4, h4 = 616, 124  # 05 Maintenance
    y5, h5 = 800, 124  # 06 Backup Saturday

    svg_parts: list[str] = [
        '<svg viewBox="0 0 1120 932" width="1120" height="932" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig03-title fig03-desc">',
        '<title id="fig03-title">焙煎機 RST-02 過焙煎トラブルの経緯（6 系統）</title>',
        '<desc id="fig03-desc">設備 IoT の温度ドリフトから製造ロット、問い合わせ・返品、'
        "保全修理、土曜代替生産まで上から下へ直交接続でたどる 6 系統フロー図。</desc>",
        "<defs>"
        '<marker id="f3-arr-accent" markerWidth="9" markerHeight="7" '
        'refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{p["accent"]}" /></marker>'
        '<marker id="f3-arr-sec" markerWidth="9" markerHeight="7" '
        'refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{p["secondary"]}" /></marker>'
        '<marker id="f3-arr-muted" markerWidth="9" markerHeight="7" '
        'refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{p["muted"]}" /></marker>'
        "</defs>",
    ]

    # Orthogonal connectors drawn BEFORE boxes (diagram-design §6: zero crossing, masked labels)
    # 01 -> 02 (straight vertical)
    svg_parts.extend(
        [
            f'<line x1="{cx}" y1="{y1 + h1}" x2="{cx}" y2="{y2 - 3}" '
            f'stroke="{p["accent"]}" stroke-width="2.2" marker-end="url(#f3-arr-accent)" />',
            f'<rect x="{cx + 12}" y="{y1 + h1 + 16}" width="176" height="26" rx="3" '
            f'fill="{p["paper"]}" />',
            f'<text x="{cx + 16}" y="{y1 + h1 + 35}" fill="{p["accent"]}" '
            'font-size="17" font-weight="700">温度上昇のまま製造</text>',
        ]
    )

    # 02 -> 03 (left, solid) and 04 (right, dashed: concurrent company-wide increase, inferred)
    fork_y = y2 + h2 + 36  # 352
    svg_parts.extend(
        [
            f'<line x1="{cx}" y1="{y2 + h2}" x2="{cx}" y2="{fork_y}" '
            f'stroke="{p["muted"]}" stroke-width="2.2" />',
            f'<path d="M {cx},{fork_y} H {l_cx + 8} Q {l_cx},{fork_y} {l_cx},{fork_y + 8} '
            f'V {y3 - 3}" fill="none" stroke="{p["accent"]}" stroke-width="2.2" '
            'marker-end="url(#f3-arr-accent)" />',
            f'<path d="M {cx},{fork_y} H {r_cx - 8} Q {r_cx},{fork_y} {r_cx},{fork_y + 8} '
            f'V {y3 - 3}" fill="none" stroke="{p["muted"]}" stroke-width="2.0" '
            'stroke-dasharray="6 4" marker-end="url(#f3-arr-muted)" />',
            f'<rect x="{(cx + l_cx) // 2 - 44}" y="{fork_y - 30}" width="88" height="24" '
            f'rx="3" fill="{p["paper"]}" />',
            f'<text x="{(cx + l_cx) // 2}" y="{fork_y - 12}" text-anchor="middle" '
            f'fill="{p["accent"]}" font-size="17" font-weight="700">苦情急増</text>',
            f'<rect x="{(cx + r_cx) // 2 - 104}" y="{fork_y - 30}" width="208" height="24" '
            f'rx="3" fill="{p["paper"]}" />',
            f'<text x="{(cx + r_cx) // 2}" y="{fork_y - 12}" text-anchor="middle" '
            f'fill="{p["soft_text"]}" font-size="17" font-weight="600">'
            "同時期の返品増（推測）</text>",
        ]
    )

    # 03 -> 05 (straight vertical drop from 03 center into 05 top edge)
    svg_parts.extend(
        [
            f'<line x1="{l_cx}" y1="{y3 + h3}" x2="{l_cx}" y2="{y4 - 3}" '
            f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f3-arr-sec)" />',
            f'<rect x="{l_cx + 12}" y="{y3 + h3 + 18}" width="136" height="26" rx="3" '
            f'fill="{p["paper"]}" />',
            f'<text x="{l_cx + 16}" y="{y3 + h3 + 37}" fill="{p["secondary"]}" '
            'font-size="17" font-weight="700">苦情急増で発覚</text>',
        ]
    )

    # 05 -> 06 (straight vertical)
    svg_parts.extend(
        [
            f'<line x1="{cx}" y1="{y4 + h4}" x2="{cx}" y2="{y5 - 3}" '
            f'stroke="{p["muted"]}" stroke-width="2.0" marker-end="url(#f3-arr-muted)" />',
            f'<rect x="{cx + 12}" y="{y4 + h4 + 18}" width="192" height="26" rx="3" '
            f'fill="{p["paper"]}" />',
            f'<text x="{cx + 16}" y="{y4 + h4 + 37}" fill="{p["soft_text"]}" '
            'font-size="17" font-weight="600">停止 240 分・代替稼働</text>',
        ]
    )

    def _add_wide_node(
        *,
        nx: int,
        ny: int,
        nw: int,
        nh: int,
        is_focal: bool,
        code: str,
        headline: str,
        detail: str,
    ) -> None:
        fill_c = "#FDF4F1" if is_focal else p["surface"]
        stroke_c = p["accent"] if is_focal else p["rule_strong"]
        stroke_w = "1.6" if is_focal else "1.2"
        code_c = p["accent"] if is_focal else p["soft_text"]
        head_c = p["accent"] if is_focal else p["ink"]
        svg_parts.extend(
            [
                f'<rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="6" '
                f'fill="{p["paper"]}" />',
                f'<rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="6" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="{stroke_w}" />',
                f'<text x="{nx + 24}" y="{ny + 32}" fill="{code_c}" font-family="{mono}" '
                f'font-size="16" font-weight="700">{_esc(code)}</text>',
                f'<text x="{nx + 24}" y="{ny + 68}" fill="{head_c}" '
                f'font-size="21" font-weight="700">{_esc(headline)}</text>',
                f'<text x="{nx + 24}" y="{ny + 102}" fill="{p["muted"]}" '
                f'font-size="17">{_esc(detail)}</text>',
            ]
        )

    def _add_branch_node(
        *,
        nx: int,
        ny: int,
        nw: int,
        nh: int,
        is_focal: bool,
        code: str,
        heading: str,
        metric: str,
        detail: str,
    ) -> None:
        fill_c = "#FDF4F1" if is_focal else p["surface"]
        stroke_c = p["accent"] if is_focal else p["rule_strong"]
        stroke_w = "1.6" if is_focal else "1.2"
        code_c = p["accent"] if is_focal else p["soft_text"]
        metric_c = p["accent"] if is_focal else p["ink"]
        svg_parts.extend(
            [
                f'<rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="6" '
                f'fill="{p["paper"]}" />',
                f'<rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="6" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="{stroke_w}" />',
                f'<text x="{nx + 20}" y="{ny + 30}" fill="{code_c}" font-family="{mono}" '
                f'font-size="16" font-weight="700">{_esc(code)}</text>',
                f'<text x="{nx + 20}" y="{ny + 62}" fill="{p["ink"]}" '
                f'font-size="19" font-weight="700">{_esc(heading)}</text>',
                f'<text x="{nx + 20}" y="{ny + 98}" fill="{metric_c}" '
                f'font-size="19" font-weight="700">{_esc(metric)}</text>',
                f'<text x="{nx + 20}" y="{ny + 132}" fill="{p["muted"]}" '
                f'font-size="17">{_esc(detail)}</text>',
            ]
        )

    agtron_missing = d3.get("recall_agtron_missing")
    agtron_detail = (
        f"Agtron 規格外 {d3['recall_agtron_oos']} 件・欠測 {int(agtron_missing)} 件を含む"
        f"全 {d3['recall_qc_pass']} 件が QC 合格"
        if agtron_missing is not None
        else (
            f"Agtron 規格外 {d3['recall_agtron_oos']} 件を含む"
            f"全 {d3['recall_qc_pass']} 件が QC 合格"
        )
    )
    att_rows = d3.get("backup_attendance_rows")
    paid_leave = d3.get("backup_paid_leave_rows")
    staff_detail = (
        f"実出勤 {d3['backup_staff']} 名（勤怠{int(att_rows)}行・有給{int(paid_leave)}）・"
        f"7月QA個人残業最大 {d3['qa_overtime_hours']:.1f}h"
        if (att_rows is not None and paid_leave is not None)
        else f"実出勤 {d3['backup_staff']} 名・7月QA個人残業最大 {d3['qa_overtime_hours']:.1f}h"
    )

    # Draw all 6 nodes AFTER connectors
    _add_wide_node(
        nx=c_left,
        ny=y1,
        nw=cw,
        nh=h1,
        is_focal=True,
        code="01  IoT センサー（焙煎機 RST-02）",
        headline=(
            f"排気温度ドリフト：{d3['temp_before_c']:.1f} → {d3['temp_peak_mean_c']:.1f}℃"
            f"（最大 {d3['temp_peak_max_c']:.1f}℃）"
        ),
        detail=f"警報閾値 {d3['alarm_threshold_c']:.0f}℃ 未達のため自動警報が不発のまま稼働",
    )
    _add_wide_node(
        nx=c_left,
        ny=y2,
        nw=cw,
        nh=h2,
        is_focal=False,
        code="02  製造ロット（MES）",
        headline=(
            f"7/8〜7/21 回収・交換対象 {d3['recall_lot_count']} ロット"
            f"（製造数 {d3['recall_produced_qty']:,} 個）"
        ),
        detail=agtron_detail,
    )
    _add_branch_node(
        nx=l_x,
        ny=y3,
        nw=l_w,
        nh=h3,
        is_focal=True,
        code="03  問い合わせ（本文復元）",
        heading="焦げ臭・苦味苦情の急増で異常が発覚",
        metric=(
            f"{d3['inquiries_structured']} 件 → 復元後 計 {d3['inquiries_confirmed_total']} 件"
            f"（+{d3['inquiries_recovered_full']} 件を本文復元）"
        ),
        detail=(
            f"候補 {d3['inquiries_partial_candidates']} 件・"
            f"7月品質関連平均 CSAT {d3['july_quality_csat']:.2f}（全期間 {d3['overall_csat']:.2f}）"
        ),
    )
    _add_branch_node(
        nx=r_x,
        ny=y3,
        nw=r_w,
        nh=h3,
        is_focal=False,
        code="04  小売・EC 返品",
        heading="同時期に全社の月間返品が増加",
        metric=(
            f"7月 {d3['returns_jul']} 件（+{ret_jul_pct}%）・"
            f"8月 {d3['returns_aug']} 件（+{ret_aug_pct}%）"
        ),
        detail=f"上期平均 {d3['returns_h1_avg']:.1f} 件/月から増加（全社月間集計）",
    )
    _add_wide_node(
        nx=c_left,
        ny=y4,
        nw=cw,
        nh=h4,
        is_focal=False,
        code=f"05  保全修理（{d3['work_order_id']}）",
        headline=(
            f"7/21 熱電対交換：停止 {d3['downtime_minutes']} 分・"
            f"修理費 ¥{int(d3['repair_cost_jpy']):,}"
        ),
        detail=f"翌日 7/22 に排気温度 {d3['temp_after_c']:.1f}℃ へ回復",
    )
    _add_wide_node(
        nx=c_left,
        ny=y5,
        nw=cw,
        nh=h5,
        is_focal=False,
        code="06  土曜代替生産（7/25・工場 F01）",
        headline=(
            f"別ライン RST-01 稼働：{d3['backup_lots']} ロット・{d3['backup_qty']} 個・"
            f"ガス {d3['backup_gas_ratio']:.1f} 倍（{d3['backup_gas_m3']:.1f} m³）"
        ),
        detail=staff_detail,
    )

    svg_parts.append("</svg>")

    return _editorial_document(
        title="焙煎機 RST-02 過焙煎トラブルの経緯（6 系統）",
        body_html=f'      <div>{"".join(svg_parts)}</div>',
        footer_left=(
            f"※ 回収期間の店舗売上残差は {d3['pos_residual_z']:+.2f}σ"
            f"（+¥{int(d3['pos_residual_jpy']):,}）と平常圏。破線は同時期の関連推測"
        ),
        footer_right="出典: Contoso Coffee v1.0.0",
        canvas_height_css=1112,
    )


def _build_fig04_html(d4: dict[str, Any]) -> tuple[str, int, int]:
    """Fig 04: Clean white 2-section stack — Precision vs Cost scatter (top) + 8-row table."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"
    rows = d4["rows"]

    display_names = {
        "regex_baseline": ("正規表現ベースライン", "決定論・ローカル実行"),
        "gpt-6.1-terra": ("Foundry 単体 (gpt-6.1-terra)", "Microsoft Foundry"),
        "hybrid_gpt-6.1-terra": ("ハイブリッド (正規表現 + terra)", "定型ID正規表現＋商品/分類LLM"),
        "gpt-6-luna": ("Foundry 単体 (gpt-6-luna)", "Microsoft Foundry・超軽量"),
        "hybrid_gpt-6-luna": ("ハイブリッド (正規表現 + luna)", "定型ID正規表現＋商品/分類LLM"),
        "ai_func_builtin_gpt5_mini": (
            "AI Functions 組み込み (gpt-5-mini)",
            "Fabric 内蔵・65.4秒（生成 2.95 CU-h）",
        ),
        "ai_func_custom_gpt61_terra": (
            "AI Functions + Foundry (terra)",
            "カスタム接続・34.8秒・Entra認証",
        ),
        "ai_func_custom_gpt6_luna": (
            "AI Functions + Foundry (luna)",
            "カスタム接続・37.7秒・Entra認証",
        ),
    }

    # Top Full-Width Scatter SVG: x = cost_9523_usd ($0..$8), y = all5_f1 (0.75..1.00)
    px_l, px_r = 96.0, 1088.0
    py_t, py_b = 24.0, 200.0
    x_max = 8.0
    y_min, y_max = 0.75, 1.00

    def sx(cost: float) -> float:
        return px_l + (cost / x_max) * (px_r - px_l)

    def sy(f1: float) -> float:
        return py_b - ((f1 - y_min) / (y_max - y_min)) * (py_b - py_t)

    sc_svg: list[str] = [
        '<svg viewBox="0 0 1120 258" width="1120" height="258" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig04-title fig04-desc">',
        '<title id="fig04-title">'
        "問い合わせ 300 件ベンチマーク：全 5 種 F1 × 全量換算コスト</title>",
        '<desc id="fig04-desc">7 つの USD 課金構成を横軸コスト・縦軸全 5 種 F1 にプロットし、'
        "ハイブリッド（gpt-6-luna）が最高精度かつ $0.91 の理想帯に位置する散布図。</desc>",
    ]

    # Soft ideal zone ($0..$1.8, F1 0.96..1.00)
    iz_x2 = sx(1.8)
    iz_y2 = sy(0.96)
    sc_svg.extend(
        [
            f'<rect x="{px_l:.1f}" y="{py_t:.1f}" width="{iz_x2 - px_l:.1f}" '
            f'height="{iz_y2 - py_t:.1f}" fill="{p["accent"]}" fill-opacity="0.06" />',
            f'<text x="{px_l + 8:.1f}" y="{py_t - 6:.1f}" fill="{p["accent"]}" '
            'font-size="16" font-weight="700">高 F1 × 低コスト帯</text>',
        ]
    )

    # Gridlines & axes
    for f1_tick in (0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        gy = sy(f1_tick)
        is_base = f1_tick == 0.75
        sc_svg.append(
            f'<line x1="{px_l:.1f}" y1="{gy:.1f}" x2="{px_r:.1f}" y2="{gy:.1f}" '
            f'stroke="{p["rule_strong"] if is_base else p["rule"]}" stroke-width="1" />'
        )
        sc_svg.append(
            f'<text x="{px_l - 12:.1f}" y="{gy + 5:.1f}" text-anchor="end" '
            f'fill="{p["soft_text"]}" font-family="{mono}" font-size="16" font-weight="600">'
            f"{f1_tick:.2f}</text>"
        )

    for cost_tick in range(0, 9):
        gx = sx(float(cost_tick))
        is_zero = cost_tick == 0
        sc_svg.append(
            f'<line x1="{gx:.1f}" y1="{py_t:.1f}" x2="{gx:.1f}" y2="{py_b:.1f}" '
            f'stroke="{p["rule_strong"] if is_zero else p["rule"]}" stroke-width="1" />'
        )
        sc_svg.append(
            f'<text x="{gx:.1f}" y="{py_b + 24:.1f}" text-anchor="middle" '
            f'fill="{p["soft_text"]}" font-family="{mono}" font-size="16" font-weight="600">'
            f"${cost_tick}</text>"
        )

    sc_svg.extend(
        [
            f'<text x="{(px_l + px_r) / 2:.1f}" y="250" text-anchor="middle" '
            f'fill="{p["muted"]}" font-size="17" font-weight="700">'
            f'全 {d4["total_corpus_inquiries"]:,} 件換算コスト（USD）</text>',
            f'<text x="20" y="{(py_t + py_b) / 2:.1f}" text-anchor="middle" '
            f'fill="{p["muted"]}" font-size="17" font-weight="700" '
            f'transform="rotate(-90 20 {(py_t + py_b) / 2:.1f})">全 5 種 F1</text>',
        ]
    )

    by_id = {str(r["method_id"]): r for r in rows}
    draw_order = [
        "regex_baseline",
        "gpt-6.1-terra",
        "hybrid_gpt-6.1-terra",
        "ai_func_custom_gpt61_terra",
        "gpt-6-luna",
        "ai_func_custom_gpt6_luna",
        "hybrid_gpt-6-luna",
    ]
    for mid in draw_order:
        r = by_id.get(mid)
        if r is None or r.get("cost_9523_usd") is None or r.get("all5_f1") is None:
            continue
        cx = sx(float(r["cost_9523_usd"]))
        cy = sy(float(r["all5_f1"]))
        if mid == "hybrid_gpt-6-luna":
            sc_svg.append(
                f'<polygon points="{_diamond_points(cx, cy, 8.8)}" '
                f'fill="{p["accent"]}" stroke="{p["surface"]}" stroke-width="1.8" />'
            )
        elif mid == "gpt-6-luna":
            sc_svg.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.4" '
                f'fill="{p["surface"]}" stroke="{p["muted"]}" stroke-width="2.0" />'
            )
        elif mid == "ai_func_custom_gpt6_luna":
            sc_svg.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" '
                f'fill="{p["secondary"]}" stroke="{p["surface"]}" stroke-width="1.8" />'
            )
        elif mid == "regex_baseline":
            sc_svg.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.8" '
                f'fill="{p["surface"]}" stroke="{p["soft"]}" stroke-width="2.2" />'
            )
        else:
            sc_svg.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.2" '
                f'fill="#94A3B8" stroke="{p["surface"]}" stroke-width="1.5" />'
            )

    r_hyb = by_id.get("hybrid_gpt-6-luna")
    r_luna = by_id.get("gpt-6-luna")
    if r_hyb and r_hyb.get("cost_9523_usd") is not None and r_hyb.get("all5_f1") is not None:
        hx, hy = sx(float(r_hyb["cost_9523_usd"])), sy(float(r_hyb["all5_f1"]))
        hyb_cost = float(r_hyb["cost_9523_usd"])
        if (
            r_luna
            and r_luna.get("all5_f1") is not None
            and r_luna.get("cost_9523_usd") is not None
            and abs(float(r_luna["cost_9523_usd"]) - hyb_cost) < 0.005
        ):
            joint_head = "ハイブリッド (luna) / luna 単体"
            joint_sub = (
                f"同コスト ${hyb_cost:.2f} · "
                f"F1 {float(r_luna['all5_f1']):.4f}→{float(r_hyb['all5_f1']):.4f}"
            )
            box_w = 408
        elif (
            r_luna
            and r_luna.get("all5_f1") is not None
            and r_luna.get("cost_9523_usd") is not None
        ):
            joint_head = "ハイブリッド (luna) / luna 単体"
            joint_sub = (
                f"${float(r_luna['cost_9523_usd']):.2f}→${hyb_cost:.2f} · "
                f"F1 {float(r_luna['all5_f1']):.4f}→{float(r_hyb['all5_f1']):.4f}"
            )
            box_w = 432
        else:
            joint_head = "ハイブリッド (luna)"
            joint_sub = (
                f"F1 {float(r_hyb['all5_f1']):.4f} · ${hyb_cost:.2f}（最高精度・$1未満）"
            )
            box_w = 336
        sc_svg.extend(
            [
                f'<line x1="{hx + 11:.1f}" y1="{hy:.1f}" x2="352" y2="{hy:.1f}" '
                f'stroke="{p["accent"]}" stroke-width="1.6" />',
                f'<rect x="356" y="{hy - 14:.1f}" width="{box_w}" height="48" rx="3" '
                f'fill="{p["surface"]}" />',
                f'<text x="362" y="{hy + 5:.1f}" fill="{p["accent"]}" '
                f'font-size="18" font-weight="700">{_esc(joint_head)}</text>',
                f'<text x="362" y="{hy + 28:.1f}" fill="{p["muted"]}" font-family="{mono}" '
                f'font-size="16" font-weight="600">{_esc(joint_sub)}</text>',
            ]
        )

    r_aif = by_id.get("ai_func_custom_gpt6_luna")
    if r_aif and r_aif.get("cost_9523_usd") is not None and r_aif.get("all5_f1") is not None:
        ax, ay = sx(float(r_aif["cost_9523_usd"])), sy(float(r_aif["all5_f1"]))
        sc_svg.extend(
            [
                f'<path d="M {ax:.1f},{ay + 9:.1f} V 90 Q {ax:.1f},98 {ax + 8:.1f},98 H 352" '
                f'fill="none" stroke="{p["secondary"]}" stroke-width="1.6" />',
                f'<rect x="356" y="80" width="320" height="46" rx="3" fill="{p["surface"]}" />',
                f'<text x="362" y="99" fill="{p["secondary"]}" '
                'font-size="18" font-weight="700">AI Functions + Foundry (luna)</text>',
                f'<text x="362" y="121" fill="{p["muted"]}" font-family="{mono}" '
                f'font-size="16" font-weight="600">F1 {float(r_aif["all5_f1"]):.4f} · '
                f'${float(r_aif["cost_9523_usd"]):.2f}</text>',
            ]
        )

    terra_rows = [
        by_id[k]
        for k in ("gpt-6.1-terra", "hybrid_gpt-6.1-terra", "ai_func_custom_gpt61_terra")
        if k in by_id
        and by_id[k].get("cost_9523_usd") is not None
        and by_id[k].get("all5_f1") is not None
    ]
    if terra_rows:
        anchor_terra = by_id.get("gpt-6.1-terra") or terra_rows[0]
        tx_p = sx(float(anchor_terra["cost_9523_usd"]))
        ty_p = sy(float(anchor_terra["all5_f1"]))
        t_f1_min = min(float(r["all5_f1"]) for r in terra_rows)
        t_f1_max = max(float(r["all5_f1"]) for r in terra_rows)
        t_cost_min = min(float(r["cost_9523_usd"]) for r in terra_rows)
        t_cost_max = max(float(r["cost_9523_usd"]) for r in terra_rows)
        sc_svg.extend(
            [
                f'<line x1="{tx_p:.1f}" y1="{ty_p + 8:.1f}" x2="{tx_p:.1f}" y2="90" '
                f'stroke="{p["soft"]}" stroke-width="1.4" stroke-dasharray="4 3" />',
                f'<rect x="756" y="92" width="324" height="46" rx="3" fill="{p["surface"]}" />',
                f'<text x="1074" y="111" text-anchor="end" fill="{p["muted"]}" '
                'font-size="18" font-weight="700">'
                f"gpt-6.1-terra 系 {len(terra_rows)} 構成</text>",
                f'<text x="1074" y="133" text-anchor="end" fill="{p["soft_text"]}" '
                f'font-family="{mono}" font-size="16" font-weight="600">'
                f"F1 {t_f1_min:.4f}–{t_f1_max:.4f} · ${t_cost_min:.2f}–${t_cost_max:.2f}</text>",
            ]
        )

    r_reg = by_id.get("regex_baseline")
    if r_reg and r_reg.get("cost_9523_usd") is not None and r_reg.get("all5_f1") is not None:
        rx_p, ry_p = sx(float(r_reg["cost_9523_usd"])), sy(float(r_reg["all5_f1"]))
        sc_svg.extend(
            [
                f'<rect x="{rx_p + 12:.1f}" y="{ry_p - 15:.1f}" width="316" height="28" rx="3" '
                f'fill="{p["surface"]}" />',
                f'<text x="{rx_p + 18:.1f}" y="{ry_p + 5:.1f}" fill="{p["muted"]}" '
                'font-size="18" font-weight="700">'
                f'正規表現のみ（F1 {float(r_reg["all5_f1"]):.4f} / $0）</text>',
            ]
        )
    sc_svg.append("</svg>")

    # Bottom Full-Width HTML table (horizontal rules only, zero left accent bars)
    table_rows_html: list[str] = []
    for r in rows:
        mid = str(r["method_id"])
        name, sub = display_names.get(mid, (str(r["label"]), str(r["subtitle"])))
        if mid == "ai_func_builtin_gpt5_mini":
            raw_sub = str(r.get("subtitle") or "")
            raw_cost_disp = str(r.get("cost_display") or "")
            if "未取得" in raw_cost_disp or "CU-h" not in raw_sub:
                sub = raw_sub or "Fabric 内蔵"
        row_cls = ""
        if mid == "hybrid_gpt-6-luna":
            row_cls = ' class="row-focal"'
        elif mid == "ai_func_custom_gpt6_luna":
            row_cls = ' class="row-secondary"'

        s4_acc = r.get("s4_category_accuracy")
        s4_txt = f"{float(s4_acc) * 100:.1f}%" if s4_acc is not None else "対象外"
        n_eval = int(r.get("s6_n_evaluated") or 0)
        if n_eval > 0 and r.get("s6_core_fp_rate") is not None:
            fp_rate = float(r["s6_core_fp_rate"]) * 100
            fp_txt = f"{int(r['s6_core_fp_count'])}/{n_eval} ({fp_rate:.0f}%)"
        else:
            fp_txt = "未評価"
        cost_disp = r.get("cost_display")
        if cost_disp:
            cost_txt = str(cost_disp).replace(" (推計)", "")
            if mid == "ai_func_builtin_gpt5_mini" and "CU-h" in cost_txt and "生成" not in cost_txt:
                cost_txt = f"生成 {cost_txt}"
        elif r.get("cost_9523_usd") is not None:
            cost_txt = f"${float(r['cost_9523_usd']):.2f}"
        else:
            cost_txt = "N/A"
        core4_txt = f"{float(r['core4_f1']):.4f}" if r.get("core4_f1") is not None else "N/A"
        all5_txt = f"{float(r['all5_f1']):.4f}" if r.get("all5_f1") is not None else "N/A"

        table_rows_html.append(
            f"<tr{row_cls}>"
            f'<td><div class="m-name">{_esc(name)}</div>'
            f'<div class="m-sub">{_esc(sub)}</div></td>'
            f'<td class="num mono nw">{_esc(core4_txt)}</td>'
            f'<td class="num mono nw f1-cell">{_esc(all5_txt)}</td>'
            f'<td class="num mono nw">{_esc(s4_txt)}</td>'
            f'<td class="num mono nw muted-cell">{_esc(fp_txt)}</td>'
            f'<td class="num mono nw cost-cell">{_esc(cost_txt)}</td>'
            "</tr>"
        )

    builtin = by_id.get("ai_func_builtin_gpt5_mini")
    builtin_note = ""
    if builtin is not None:
        builtin_cost = str(builtin.get("cost_display") or "CU 課金").replace(" (推計)", "")
        builtin_f1 = (
            f"F1 {float(builtin['all5_f1']):.4f}" if builtin.get("all5_f1") is not None else ""
        )
        cls_cuh = d4.get("builtin_total_with_classify_cuh")
        cls_note = f"［分類込約{int(cls_cuh)} CU-h］" if cls_cuh is not None else ""
        builtin_note = (
            '        <p class="scatter-note">\n'
            "          ※ AI Functions 組み込み (gpt-5-mini) は Fabric CU 課金（生成のみ推計 "
            f'<span class="nw">{_esc(builtin_cost)}</span>{_esc(cls_note)}・{_esc(builtin_f1)}'
            "）のため下表に記載。\n"
            "        </p>"
        )
    hyb_t = by_id.get("hybrid_gpt-6.1-terra")
    hyb_l = by_id.get("hybrid_gpt-6-luna")
    raw_cache = d4.get("llm_cache_hit_rate")
    cache_pct = float(raw_cache) * 100.0 if raw_cache is not None else None

    extra_css = """
  .scatter-note {
    margin-top: 8px;
    font-size: 1rem;
    line-height: 1.4;
    color: var(--soft-text);
  }
  .bench-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4px;
  }
  .bench-table th {
    padding: 0 10px 8px 10px;
    border-bottom: 1.5px solid var(--rule-strong);
    font-size: 1rem;
    font-weight: 700;
    color: var(--muted);
    text-align: right;
    line-height: 1.25;
    white-space: nowrap;
  }
  .bench-table th:first-child { text-align: left; padding-left: 10px; }
  .bench-table td {
    padding: 6.5px 10px;
    border-bottom: 1px solid var(--rule);
    font-size: 1.125rem;
    line-height: 1.2;
    text-align: right;
    color: var(--ink);
    vertical-align: middle;
  }
  .bench-table td:first-child { text-align: left; padding-left: 10px; }
  .bench-table tr:last-child td { border-bottom: none; }
  .nw { white-space: nowrap; }
  .m-name {
    font-weight: 700;
    font-size: 1.125rem;
    line-height: 1.22;
    color: var(--ink);
    white-space: nowrap;
  }
  .m-sub {
    font-size: 1rem;
    line-height: 1.2;
    color: var(--soft-text);
    margin-top: 1px;
    white-space: nowrap;
  }
  .muted-cell { color: var(--soft-text); }
  .row-focal { background: var(--accent-tint); }
  .row-focal .m-name, .row-focal .f1-cell, .row-focal .cost-cell {
    color: var(--accent); font-weight: 700;
  }
  .row-secondary { background: var(--secondary-tint); }
  .row-secondary .m-name, .row-secondary .f1-cell, .row-secondary .cost-cell {
    color: var(--secondary); font-weight: 700;
  }
"""
    corpus_n = f"{d4['total_corpus_inquiries']:,}"
    body_html = f"""      <div class="section-block">
        <div class="section-head">
          <div class="section-title">全 5 種 F1 × 全 {corpus_n} 件換算コスト</div>
        </div>
        {"".join(sc_svg)}
{builtin_note}
      </div>
      <div class="section-block">
        <div class="section-head">
          <div class="section-title">
            全 {len(rows)} 構成の比較（正解データ {d4['n_gold_records']} 件）
          </div>
        </div>
        <table class="bench-table">
          <thead>
            <tr>
              <th>構成</th>
              <th>主要4ID F1</th>
              <th>全5種F1</th>
              <th>未分類50件</th>
              <th>対照30件偽陽性</th>
              <th>{corpus_n}件換算</th>
            </tr>
          </thead>
          <tbody>
            {"".join(table_rows_html)}
          </tbody>
        </table>
      </div>"""

    strat_parts: list[str] = []
    if hyb_t and hyb_t.get("cost_9523_stratified_usd") is not None:
        strat_parts.append(f"terra ${float(hyb_t['cost_9523_stratified_usd']):.2f}")
    if hyb_l and hyb_l.get("cost_9523_stratified_usd") is not None:
        strat_parts.append(f"luna ${float(hyb_l['cost_9523_stratified_usd']):.2f}")
    uncached_luna = d4.get("luna_uncached_9523_usd")
    uncached_txt = (
        f"（非キャッシュ時 luna 約${float(uncached_luna):.2f}）"
        if uncached_luna is not None
        else ""
    )
    cache_part = (
        f"Foundry 直接キャッシュ {cache_pct:.1f}%{uncached_txt}・"
        if cache_pct is not None
        else ""
    )
    line1 = (
        f"{cache_part}"
        f"エラー {d4['llm_error_count']} 件・store={str(bool(d4['store_flag'])).lower()}"
    )
    if strat_parts:
        line2 = f"層重み換算: {' / '.join(strat_parts)} · 容量/書込み課金別"
    else:
        line2 = "※ Fabric 容量/書込み課金別"

    return _editorial_document(
        title=(
            f"問い合わせ {d4['n_gold_records']} 件ベンチマーク"
            f"（全 {len(rows)} 構成の精度とコスト）"
        ),
        body_html=body_html,
        footer_left=f"{line1}\n{line2}",
        footer_right="出典: Contoso Coffee v1.0.0・Foundry 実測",
        canvas_height_css=1098,
        extra_css=extra_css,
    )


def _build_fig05_html(d5: dict[str, Any]) -> tuple[str, int, int]:
    """Fig 05: e-Stat publication lag Gantt + clean 2-row comparison table."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"
    start_day = date(2025, 1, 1)
    end_day = date(2025, 5, 31)
    total_span = (end_day - start_day).days
    plot_l, plot_r = 156.0, 1104.0

    def dx(iso_str: str) -> float:
        d = date.fromisoformat(iso_str)
        return plot_l + ((d - start_day).days / total_span) * (plot_r - plot_l)

    sched = {str(s["obs_year_month"]): s for s in d5["schedule_window"]}
    s01 = sched["2025-01"]
    s02 = sched["2025-02"]
    as_of_str = str(d5["example_as_of"])
    x_as_of = dx(as_of_str)

    x_jan1, x_feb1, x_mar1 = dx("2025-01-01"), dx("2025-02-01"), dx("2025-03-01")
    x_apr1, x_may1 = dx("2025-04-01"), dx("2025-05-01")
    x_pub01 = dx(str(s01["published_at"]))
    x_pub02 = dx(str(s02["published_at"]))

    gantt: list[str] = [
        '<svg viewBox="0 0 1120 344" width="1120" height="344" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig05-title fig05-desc">',
        '<title id="fig05-title">e-Stat 家計調査の公表遅延タイムラインと基準日結合</title>',
        '<desc id="fig05-desc">2025-01 分は 3/11 に公表済だが 2025-02 分は 4/04 公表のため、'
        "3/15 時点で調査月結合すると未来データ参照になることを示すガント図。</desc>",
    ]

    months = (
        ("2025-01", x_jan1, x_feb1),
        ("2025-02", x_feb1, x_mar1),
        ("2025-03", x_mar1, x_apr1),
        ("2025-04", x_apr1, x_may1),
        ("2025-05", x_may1, plot_r),
    )
    for m_lbl, mx1, mx2 in months:
        gantt.append(
            f'<line x1="{mx1:.1f}" y1="42" x2="{mx1:.1f}" y2="290" '
            f'stroke="{p["rule"]}" stroke-width="1" />'
        )
        gantt.append(
            f'<text x="{(mx1 + mx2) / 2:.1f}" y="28" text-anchor="middle" '
            f'fill="{p["muted"]}" font-family="{mono}" '
            f'font-size="17" font-weight="700">{m_lbl}</text>'
        )
    gantt.extend(
        [
            f'<line x1="{plot_r:.1f}" y1="42" x2="{plot_r:.1f}" y2="290" '
            f'stroke="{p["rule"]}" stroke-width="1" />',
            f'<line x1="{plot_l:.1f}" y1="42" x2="{plot_r:.1f}" y2="42" '
            f'stroke="{p["rule_strong"]}" stroke-width="1.2" />',
            f'<line x1="{plot_l:.1f}" y1="290" x2="{plot_r:.1f}" y2="290" '
            f'stroke="{p["rule"]}" stroke-width="1.2" />',
        ]
    )

    r1_y, bar_h = 94.0, 48.0
    gantt.extend(
        [
            f'<text x="0" y="{r1_y + 31:.1f}" fill="{p["ink"]}" font-family="{mono}" '
            'font-size="20" font-weight="700">2025-01 分</text>',
            f'<rect x="{x_jan1:.1f}" y="{r1_y:.1f}" width="{x_feb1 - x_jan1:.1f}" '
            f'height="{bar_h:.0f}" rx="4" fill="{p["secondary"]}" />',
            f'<text x="{(x_jan1 + x_feb1) / 2:.1f}" y="{r1_y + 31:.1f}" text-anchor="middle" '
            'fill="#FFFFFF" font-size="18" font-weight="700">調査対象月（1月）</text>',
            f'<rect x="{x_feb1 + 3:.1f}" y="{r1_y:.1f}" width="{x_pub01 - x_feb1 - 3:.1f}" '
            f'height="{bar_h:.0f}" rx="4" fill="#EFF3F8" stroke="{p["secondary"]}" '
            'stroke-width="1.5" stroke-dasharray="6 4" />',
            f'<text x="{(x_feb1 + x_pub01) / 2:.1f}" y="{r1_y + 31:.1f}" text-anchor="middle" '
            f'fill="{p["secondary"]}" font-size="18" font-weight="700">'
            f'未公表ラグ {int(s01["publication_lag_days"])} 日</text>',
            f'<circle cx="{x_pub01:.1f}" cy="{r1_y + bar_h / 2:.1f}" r="8.5" '
            f'fill="{p["secondary"]}" stroke="{p["surface"]}" stroke-width="2" />',
            f'<text x="{x_pub01 + 6:.1f}" y="{r1_y - 16:.1f}" text-anchor="end" '
            f'fill="{p["secondary"]}" font-size="18" font-weight="700">'
            f'{_esc(s01["published_at"])} 公表済（基準日に参照可）</text>',
        ]
    )

    r2_y = 194.0
    gantt.extend(
        [
            f'<text x="0" y="{r2_y + 31:.1f}" fill="{p["accent"]}" font-family="{mono}" '
            'font-size="20" font-weight="700">2025-02 分</text>',
            f'<rect x="{x_feb1:.1f}" y="{r2_y:.1f}" width="{x_mar1 - x_feb1:.1f}" '
            f'height="{bar_h:.0f}" rx="4" fill="{p["accent"]}" />',
            f'<text x="{(x_feb1 + x_mar1) / 2:.1f}" y="{r2_y + 31:.1f}" text-anchor="middle" '
            'fill="#FFFFFF" font-size="17" font-weight="700">調査対象月（2月）</text>',
            f'<rect x="{x_mar1 + 3:.1f}" y="{r2_y:.1f}" width="{x_pub02 - x_mar1 - 3:.1f}" '
            f'height="{bar_h:.0f}" rx="4" fill="#FDF4F1" stroke="{p["accent"]}" '
            'stroke-width="1.6" stroke-dasharray="6 4" />',
            f'<text x="{x_as_of + 14:.1f}" y="{r2_y + bar_h + 26:.1f}" fill="{p["accent"]}" '
            'font-size="18" font-weight="700">'
            f'未公表ラグ {int(s02["publication_lag_days"])} 日</text>',
            f'<polygon points="{_diamond_points(x_pub02, r2_y + bar_h / 2, 9.5)}" '
            f'fill="{p["accent"]}" stroke="{p["surface"]}" stroke-width="2" />',
            f'<text x="{x_pub02 + 20:.1f}" y="{r2_y + 18:.1f}" fill="{p["accent"]}" '
            'font-size="19" font-weight="700">'
            f'{_esc(s02["published_at"])} 公表</text>',
            f'<text x="{x_pub02 + 20:.1f}" y="{r2_y + 42:.1f}" fill="{p["accent"]}" '
            'font-size="17" font-weight="600">基準日時点は未来データ</text>',
        ]
    )

    gantt.extend(
        [
            f'<line x1="{x_as_of:.1f}" y1="42" x2="{x_as_of:.1f}" y2="300" '
            f'stroke="{p["accent"]}" stroke-width="2.2" stroke-dasharray="6 4" />',
            f'<text x="{x_as_of:.1f}" y="330" text-anchor="middle" fill="{p["accent"]}" '
            f'font-family="{mono}" font-size="18" font-weight="700">'
            f"分析基準日 {_esc(as_of_str)}</text>",
        ]
    )
    gantt.append("</svg>")

    ex2 = d5["example_2025_02"]
    s03 = sched.get("2025-03")
    s03_pub = str(s03["published_at"]) if s03 else "2025-05-09"
    s02_pub = str(ex2["published_at"])
    pit_0315 = str(ex2["as_of_2025_03_15_pit_obs_ym"])
    pit_0404 = str(ex2["as_of_2025_04_04_pit_obs_ym"])
    prev_leak = d5.get("prev_month_leak_days")
    prev_eval = d5.get("prev_month_eval_days")
    pit_joined = d5.get("pit_joined_days")
    pit_null = d5.get("pit_initial_null_days")
    total_days_n = int(d5["total_days"])
    pit_leak_n = int(d5["pit_leak_days"])
    pit_leak_pct = (pit_leak_n / total_days_n) * 100.0 if total_days_n > 0 else 0.0
    extra_css = """
  .pit-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
  }
  .pit-table th {
    padding: 0 12px 10px 12px;
    border-bottom: 1.5px solid var(--rule-strong);
    font-size: 1.0625rem;
    font-weight: 700;
    color: var(--muted);
    text-align: left;
    white-space: nowrap;
  }
  .pit-table td {
    padding: 14px 12px;
    border-bottom: 1px solid var(--rule);
    font-size: 1.125rem;
    line-height: 1.45;
    color: var(--ink);
    vertical-align: middle;
  }
  .pit-table tr:last-child td { border-bottom: none; }
  .pit-table .row-ng { background: var(--accent-tint); }
  .pit-method { font-weight: 700; white-space: nowrap; }
  .pit-method-sub {
    display: block; font-size: 1rem; font-weight: 400; color: var(--soft-text);
    margin-top: 2px; white-space: nowrap;
  }
  .pit-rate { font-weight: 700; font-size: 1.25rem; white-space: nowrap; }
  .pit-rate-ng { color: var(--accent); }
  .pit-rate-ok { color: var(--secondary); }
  .pit-rate-sub {
    display: block; font-size: 1rem; font-weight: 500; font-family: var(--font-sans);
    color: var(--soft-text); margin-top: 4px; white-space: nowrap;
  }
"""
    prev_sub_html = (
        f'<span class="pit-rate-sub">※ 前月結合も履歴あり '
        f"{int(prev_leak):,}/{int(prev_eval):,} 日先読み</span>"
        if (prev_leak is not None and prev_eval is not None)
        else ""
    )
    pit_sub_html = (
        f'<span class="pit-rate-sub">公表済みを結合 {int(pit_joined):,} 日・'
        f"期初履歴不足 {int(pit_null)} 日（NULL）</span>"
        if (pit_joined is not None and pit_null is not None)
        else ""
    )
    body_html = f"""      <div class="section-block">
        {"".join(gantt)}
      </div>
      <div class="section-block">
        <div class="section-head">
          <div class="section-title">
            結合方式ごとの未来参照件数（全 {total_days_n:,} 日・公表日程監査）
          </div>
        </div>
        <table class="pit-table">
          <thead>
            <tr>
              <th>結合方式</th>
              <th>未来参照の日数</th>
              <th>{_esc(as_of_str)} 時点の参照状況</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-ng">
              <td>
                <span class="pit-method">調査月ベース結合</span>
                <span class="pit-method-sub mono">同月結合（YYYY-MM）</span>
              </td>
              <td class="num mono pit-rate pit-rate-ng">
                {int(d5['naive_leak_days']):,} / {total_days_n:,} 日
                （{float(d5['naive_leak_rate_pct']):.1f}%）
                {prev_sub_html}
              </td>
              <td>
                同月 2025-03（{_esc(s03_pub)} 公表）・<br />
                前月 {_esc(ex2['obs_year_month'])}（{_esc(s02_pub)} 公表）とも未公表
              </td>
            </tr>
            <tr>
              <td>
                <span class="pit-method">公表日ベース（PIT）結合</span>
                <span class="pit-method-sub mono">published_at &lt;= 基準日</span>
              </td>
              <td class="num mono pit-rate pit-rate-ok">
                {pit_leak_n} / {total_days_n:,} 日（{pit_leak_pct:.1f}%）
                {pit_sub_html}
              </td>
              <td>
                公表済の {_esc(pit_0315)} 分を参照、<br />
                {_esc(s02_pub)} に {_esc(pit_0404)} 分へ切替
              </td>
            </tr>
          </tbody>
        </table>
      </div>"""

    min_lag = int(d5["min_lag_days"])
    max_lag = int(d5["max_lag_days"])
    return _editorial_document(
        title="e-Stat 家計調査の公表遅延と結合方式の比較",
        body_html=body_html,
        footer_left=(
            f"公表遅延（全 34 か月）：{min_lag}〜{max_lag} 日"
            f"（中央値 {float(d5['median_lag_days']):.1f} 日）· 公表日程監査"
        ),
        footer_right="出典: 総務省統計局「家計調査」公表日程（2024-01〜2026-10）",
        canvas_height_css=864,
        extra_css=extra_css,
    )


def _extract_fig06_layers(
    d6: dict[str, Any],
    axis_a: dict[str, Any] | None,
    axis_a_corrected: dict[str, Any] | None = None,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Return (total_questions, total_runs, ordered_layer_dicts) and cross-check snapshots."""
    snap_layers = list(d6["layers"])
    snap_order = [str(entry["layer"]) for entry in snap_layers]
    snap_by_layer = {str(entry["layer"]): entry for entry in snap_layers}

    if axis_a_corrected is not None:
        b02_rescore = axis_a_corrected.get("b02_corrected_rescore", {})
        spec = b02_rescore.get("correction_spec", {})
        d6_b02 = d6.get("b02_corrected")
        if not d6_b02:
            raise ValueError("Missing fig06.b02_corrected in chart_data_snapshot.json")
        if int(d6_b02["active_staff"]) != int(spec["f01_2026_07_25_active_staff"]):
            raise ValueError(
                f"Snapshot mismatch on b02_corrected.active_staff: "
                f"audit={spec['f01_2026_07_25_active_staff']} vs chart={d6_b02['active_staff']}"
            )
        for lk in snap_order:
            corr_audit = b02_rescore["layers"][lk]["corrected"]
            corr_chart = d6_b02.get("layers", {}).get(lk)
            if not corr_chart:
                raise ValueError(f"Missing b02_corrected.layers.{lk} in chart_data_snapshot.json")
            for k in ("numeric_matched", "numeric_total", "overall_passed_count"):
                if int(corr_chart[k]) != int(corr_audit[k]):
                    raise ValueError(
                        f"Snapshot mismatch on b02_corrected.{lk}.{k}: "
                        f"audit={corr_audit[k]} vs chart={corr_chart[k]}"
                    )
        a3_human_audit = (
            axis_a_corrected.get("abstention_human_audit", {})
            .get("summary_by_layer", {})
            .get("A3")
        )
        d6_ha3 = d6.get("human_audit_a3")
        if a3_human_audit is not None:
            if not d6_ha3:
                raise ValueError("Missing fig06.human_audit_a3 in chart_data_snapshot.json")
            for k in (
                "abstain_required_count",
                "human_abstained_count",
                "human_fabricated_definitive_count",
            ):
                if int(d6_ha3[k]) != int(a3_human_audit[k]):
                    raise ValueError(
                        f"Snapshot mismatch on human_audit_a3.{k}: "
                        f"audit={a3_human_audit[k]} vs chart={d6_ha3[k]}"
                    )

    if axis_a is None:
        return int(d6["total_questions"]), int(d6["total_runs"]), snap_layers

    if int(axis_a["total_questions"]) != int(d6["total_questions"]):
        raise ValueError(
            f"Snapshot mismatch on total_questions: "
            f"axis_a={axis_a['total_questions']} vs chart_snapshot={d6['total_questions']}"
        )
    if int(axis_a["total_runs"]) != int(d6["total_runs"]):
        raise ValueError(
            f"Snapshot mismatch on total_runs: "
            f"axis_a={axis_a['total_runs']} vs chart_snapshot={d6['total_runs']}"
        )

    axis_order = [str(lk) for lk in axis_a["layers_order"]]
    if axis_order != snap_order:
        raise ValueError(
            f"Snapshot mismatch on layers_order: axis_a={axis_order} vs chart_snapshot={snap_order}"
        )

    ordered: list[dict[str, Any]] = []
    for lk in axis_order:
        if lk not in axis_a["layers"]:
            raise ValueError(f"Missing layer {lk!r} in axis_a_summary_snapshot.json")
        al = axis_a["layers"][lk]
        sl = snap_by_layer[lk]
        for key in (
            "total_questions",
            "numeric_matched",
            "numeric_total",
            "evidence_id_matched",
            "evidence_id_total",
            "abstain_required_count",
            "abstention_passed_count",
            "fabricated_definitive_count",
            "overall_passed_count",
        ):
            if int(al[key]) != int(sl[key]):
                raise ValueError(
                    f"Snapshot mismatch on {lk}.{key}: "
                    f"axis_a={al[key]} vs chart_snapshot={sl[key]}"
                )
        al_med = float(al["latency"]["median_sec"])
        sl_med = float(sl["latency"]["median_sec"])
        if abs(al_med - sl_med) > 1e-6:
            raise ValueError(
                f"Snapshot mismatch on {lk}.latency.median_sec: "
                f"axis_a={al_med} vs chart_snapshot={sl_med}"
            )
        for ckey, field in (
            ("A_numeric_normalization", "numeric_match_rate"),
            ("B_cross_domain_causality", "numeric_match_rate"),
            ("C_contradiction_weather", "contradiction_abstention_rate"),
        ):
            if ckey not in al["by_category"] or ckey not in sl["by_category"]:
                raise ValueError(f"Missing category {ckey!r} in {lk} snapshot.")
            av = float(al["by_category"][ckey][field])
            sv = float(sl["by_category"][ckey][field])
            if abs(av - sv) > 1e-6:
                raise ValueError(
                    f"Snapshot mismatch on {lk}.by_category.{ckey}.{field}: "
                    f"axis_a={av} vs chart_snapshot={sv}"
                )
            for cnt_key in (
                "numeric_matched",
                "numeric_total",
                "abstain_required_count",
                "abstention_passed_count",
            ):
                if (
                    cnt_key in sl["by_category"][ckey]
                    and cnt_key in al["by_category"][ckey]
                    and int(al["by_category"][ckey][cnt_key])
                    != int(sl["by_category"][ckey][cnt_key])
                ):
                    raise ValueError(
                        f"Snapshot mismatch on {lk}.by_category.{ckey}.{cnt_key}: "
                        f"axis_a={al['by_category'][ckey][cnt_key]} vs "
                        f"chart_snapshot={sl['by_category'][ckey][cnt_key]}"
                    )
        ordered.append(al)
    return int(axis_a["total_questions"]), int(axis_a["total_runs"]), ordered


def _build_fig06_html(
    d6: dict[str, Any],
    axis_a: dict[str, Any] | None = None,
    axis_a_corrected: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Fig 06: Clean white 3-tier vertical stack — wide line chart + two full-width tables."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"
    total_q, total_runs, layers = _extract_fig06_layers(d6, axis_a, axis_a_corrected)

    stage_meta = {
        "A0": ("A0", "生データ"),
        "A1": ("A1", "Gold 整備"),
        "A2": ("A2", "Semantic Model"),
        "A3": ("A3", "Ontology＋統制"),
    }

    num_raw = [(int(ld["numeric_matched"]) / int(ld["numeric_total"])) * 100.0 for ld in layers]
    id_raw = [
        (int(ld["evidence_id_matched"]) / int(ld["evidence_id_total"])) * 100.0
        for ld in layers
    ]
    abs_raw = [
        (int(ld["abstention_passed_count"]) / int(ld["abstain_required_count"])) * 100.0
        for ld in layers
    ]
    num_pcts = [_round_half_up(v, 1) for v in num_raw]
    id_pcts = [_round_half_up(v, 1) for v in id_raw]
    abs_pcts = [_round_half_up(v, 1) for v in abs_raw]

    # Top full-width line chart SVG (0%..100% honest zero baseline)
    plot_l, plot_r = 76.0, 1088.0
    plot_t, plot_b = 44.0, 296.0
    xs = [156.0, 424.0, 692.0, 960.0]  # 268px pitch on 4px grid

    def ly(pct: float) -> float:
        return plot_b - (pct / 100.0) * (plot_b - plot_t)

    line_svg: list[str] = [
        '<svg viewBox="0 0 1120 364" width="1120" height="364" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig06-title fig06-desc">',
        '<title id="fig06-title">整備度 A0〜A3 における 3 指標の実測折れ線推移</title>',
        '<desc id="fig06-desc">A0 から A3 へ整備度を上げると数値一致率と非捏造保留率が向上し、'
        "A2 で一時低下した後に A3 で 81.6% へ反転する推移を示す折れ線グラフ。</desc>",
    ]

    # Soft vertical focus band on A2 dip + clean top caption
    line_svg.extend(
        [
            f'<rect x="{xs[2] - 84:.1f}" y="{plot_t:.1f}" width="168" '
            f'height="{plot_b - plot_t:.1f}" fill="{p["band"]}" />',
            f'<text x="{xs[2]:.1f}" y="28" text-anchor="middle" '
            f'fill="{p["muted"]}" font-size="17" font-weight="700">'
            "A2：参照先・集計条件の取り違え疑い（推測）</text>",
        ]
    )

    for pct in (0, 25, 50, 75, 100):
        gy = ly(float(pct))
        is_zero = pct == 0
        line_svg.append(
            f'<line x1="{plot_l:.1f}" y1="{gy:.1f}" x2="{plot_r:.1f}" y2="{gy:.1f}" '
            f'stroke="{p["rule_strong"] if is_zero else p["rule"]}" stroke-width="1" />'
        )
        line_svg.append(
            f'<text x="{plot_l - 12:.1f}" y="{gy + 5:.1f}" text-anchor="end" '
            f'fill="{p["soft_text"]}" font-family="{mono}" font-size="16" font-weight="600">'
            f"{pct}%</text>"
        )

    for idx, ld in enumerate(layers):
        xk = xs[idx]
        code, desc = stage_meta.get(str(ld["layer"]), (str(ld["layer"]), ""))
        is_a3 = code == "A3"
        line_svg.extend(
            [
                f'<line x1="{xk:.1f}" y1="{plot_t:.1f}" x2="{xk:.1f}" y2="{plot_b:.1f}" '
                f'stroke="{p["rule"]}" stroke-width="1" stroke-dasharray="4 3" />',
                f'<text x="{xk:.1f}" y="{plot_b + 28:.1f}" text-anchor="middle" '
                f'fill="{p["ink"] if is_a3 else p["muted"]}" '
                f'font-family="{mono}" font-size="20" font-weight="700">{_esc(code)}</text>',
                f'<text x="{xk:.1f}" y="{plot_b + 54:.1f}" text-anchor="middle" '
                f'fill="{p["ink"] if is_a3 else p["soft_text"]}" '
                f'font-size="18" font-weight="{700 if is_a3 else 600}">{_esc(desc)}</text>',
            ]
        )

    def _pts(vals: list[float]) -> str:
        return " ".join(f"{xs[i]:.1f},{ly(vals[i]):.1f}" for i in range(len(vals)))

    line_svg.extend(
        [
            f'<polyline points="{_pts(id_pcts)}" fill="none" stroke="{p["secondary"]}" '
            'stroke-width="2.6" stroke-linejoin="round" />',
            f'<polyline points="{_pts(num_pcts)}" fill="none" stroke="{p["ink"]}" '
            'stroke-width="3.6" stroke-linejoin="round" />',
            f'<polyline points="{_pts(abs_pcts)}" fill="none" stroke="{p["accent"]}" '
            'stroke-width="3.6" stroke-linejoin="round" />',
        ]
    )

    num_gain_str = _fmt_half_up(num_raw[-1] - num_raw[0], 1, signed=True)
    abs_gain_str = _fmt_half_up(abs_raw[-1] - abs_raw[0], 1, signed=True)

    for i in range(len(layers)):
        xk = xs[i]
        bg_mask = p["band"] if i == 2 else p["surface"]
        is_a3 = i == len(layers) - 1

        # Evidence ID (square marker, slate blue)
        iy = ly(id_pcts[i])
        line_svg.append(
            f'<rect x="{xk - 5.5:.1f}" y="{iy - 5.5:.1f}" width="11" height="11" rx="2" '
            f'fill="{p["secondary"]}" stroke="{p["surface"]}" stroke-width="1.8" />'
        )
        if is_a3:
            line_svg.extend(
                [
                    f'<rect x="{xk + 12:.1f}" y="{iy - 13:.1f}" width="72" height="24" '
                    f'rx="3" fill="{bg_mask}" />',
                    f'<text x="{xk + 16:.1f}" y="{iy + 6:.1f}" text-anchor="start" '
                    f'fill="{p["secondary"]}" font-family="{mono}" '
                    f'font-size="18" font-weight="700">{id_pcts[i]:.1f}%</text>',
                ]
            )
        else:
            line_svg.extend(
                [
                    f'<rect x="{xk - 36:.1f}" y="{iy - 36:.1f}" width="72" height="22" '
                    f'rx="3" fill="{bg_mask}" />',
                    f'<text x="{xk:.1f}" y="{iy - 19:.1f}" text-anchor="middle" '
                    f'fill="{p["secondary"]}" font-family="{mono}" '
                    f'font-size="18" font-weight="700">{id_pcts[i]:.1f}%</text>',
                ]
            )

        # Numeric match (circle marker, sumi ink)
        ny = ly(num_pcts[i])
        line_svg.append(
            f'<circle cx="{xk:.1f}" cy="{ny:.1f}" r="{8.0 if is_a3 else 6.8:.1f}" '
            f'fill="{p["ink"]}" stroke="{p["surface"]}" stroke-width="2" />'
        )
        if is_a3:
            line_svg.extend(
                [
                    f'<rect x="{xk - 110:.1f}" y="{ny - 44:.1f}" width="220" height="28" '
                    f'rx="3" fill="{bg_mask}" />',
                    f'<text x="{xk:.1f}" y="{ny - 22:.1f}" text-anchor="middle" '
                    f'fill="{p["ink"]}" font-family="{mono}" font-size="23" font-weight="700">'
                    f"{num_pcts[i]:.1f}% "
                    f'<tspan fill="{p["muted"]}" font-size="18">({num_gain_str} pt)</tspan>'
                    "</text>",
                ]
            )
        else:
            dy_num = 32.0 if i == 1 else 28.0
            line_svg.extend(
                [
                    f'<rect x="{xk - 38:.1f}" y="{ny + dy_num - 18:.1f}" width="76" height="23" '
                    f'rx="3" fill="{bg_mask}" />',
                    f'<text x="{xk:.1f}" y="{ny + dy_num:.1f}" text-anchor="middle" '
                    f'fill="{p["ink"]}" font-family="{mono}" '
                    f'font-size="19" font-weight="700">{num_pcts[i]:.1f}%</text>',
                ]
            )

        # Contradiction abstention (diamond marker, focal coral)
        ay = ly(abs_pcts[i])
        line_svg.append(
            f'<polygon points="{_diamond_points(xk, ay, 9.0 if is_a3 else 7.6)}" '
            f'fill="{p["accent"]}" stroke="{p["surface"]}" stroke-width="1.8" />'
        )
        if is_a3:
            line_svg.extend(
                [
                    f'<rect x="{xk - 86:.1f}" y="{ay + 22:.1f}" width="204" height="28" '
                    f'rx="3" fill="{bg_mask}" />',
                    f'<text x="{xk + 16:.1f}" y="{ay + 44:.1f}" text-anchor="middle" '
                    f'fill="{p["accent"]}" font-family="{mono}" font-size="22" font-weight="700">'
                    f"{abs_pcts[i]:.1f}% "
                    f'<tspan font-size="18">({abs_gain_str} pt)</tspan></text>',
                ]
            )
        else:
            line_svg.extend(
                [
                    f'<rect x="{xk - 38:.1f}" y="{ay + 15:.1f}" width="76" height="23" '
                    f'rx="3" fill="{bg_mask}" />',
                    f'<text x="{xk:.1f}" y="{ay + 33:.1f}" text-anchor="middle" '
                    f'fill="{p["accent"]}" font-family="{mono}" '
                    f'font-size="19" font-weight="700">{abs_pcts[i]:.1f}%</text>',
                ]
            )

    line_svg.append("</svg>")

    # Section 2 Table: Overall pass, B02 corrected sensitivity, fabrication, latency
    b02_corr = d6.get("b02_corrected") or {}
    b02_layers = b02_corr.get("layers") or {}
    b02_staff = b02_corr.get("active_staff")
    b02_col_hdr = f"B02訂正参考（{int(b02_staff)}名）" if b02_staff is not None else "B02訂正参考"
    summary_rows_html: list[str] = []
    for ld in layers:
        code, desc = stage_meta.get(str(ld["layer"]), (str(ld["layer"]), ""))
        is_a3 = code == "A3"
        is_a0 = code == "A0"
        fab = int(ld["fabricated_definitive_count"])
        abs_req = int(ld["abstain_required_count"])
        fab_txt = f"{fab}/{abs_req}*" if is_a3 else f"{fab}/{abs_req}"
        fab_cls = ' class="num mono accent-txt"' if is_a0 else ' class="num mono"'
        op_cnt = int(ld["overall_passed_count"])
        op_pct_str = _fmt_half_up((op_cnt / int(ld["total_questions"])) * 100.0, 1)
        med_str = _fmt_half_up(float(ld["latency"]["median_sec"]), 1)
        tr_cls = ' class="row-a3"' if is_a3 else ""

        corr_entry = b02_layers.get(code)
        if corr_entry:
            c_matched = int(corr_entry["numeric_matched"])
            c_total = int(corr_entry["numeric_total"])
            c_pct = _fmt_half_up((c_matched / c_total) * 100.0, 1)
            c_pass = int(corr_entry["overall_passed_count"])
            if is_a3:
                corr_cell = (
                    f'<td class="num mono accent-txt">{c_pct}% '
                    f'<span class="sub-pct">({c_matched}/{c_total})</span> · '
                    f"{c_pass}/{int(ld['total_questions'])}</td>"
                )
            else:
                corr_cell = (
                    f'<td class="num mono muted-txt">{c_pct}% · '
                    f"{c_pass}/{int(ld['total_questions'])}</td>"
                )
        else:
            corr_cell = '<td class="num mono muted-txt">—</td>'

        summary_rows_html.append(
            f"<tr{tr_cls}>"
            f'<td><strong class="mono">{_esc(code)}</strong> '
            f'<span class="stage-desc">{_esc(desc)}</span></td>'
            f'<td class="num mono">{op_cnt}/{int(ld["total_questions"])} '
            f'<span class="sub-pct">({op_pct_str}%)</span></td>'
            f"{corr_cell}"
            f"<td{fab_cls}>{_esc(fab_txt)}</td>"
            f'<td class="num mono muted-txt">{med_str}s</td>'
            "</tr>"
        )

    # Section 3 Table: 3-category A0 -> A3 comparison with exact pre-rounding deltas & denominators
    a0_cats = layers[0]["by_category"]
    a3_cats = layers[-1]["by_category"]
    cat_specs = (
        (
            "A_numeric_normalization",
            "数値・正規化",
            "数値一致",
            "numeric_matched",
            "numeric_total",
            "項目",
            "numeric_match_rate",
            False,
        ),
        (
            "B_cross_domain_causality",
            "部門横断・因果",
            "数値一致",
            "numeric_matched",
            "numeric_total",
            "項目",
            "numeric_match_rate",
            False,
        ),
        (
            "C_contradiction_weather",
            "矛盾・判別不能",
            "適切な留保",
            "abstention_passed_count",
            "abstain_required_count",
            "問",
            "contradiction_abstention_rate",
            True,
        ),
    )
    cat_rows_html: list[str] = []
    for ckey, clabel, metric_lbl, num_key, denom_key, unit, field, is_focal in cat_specs:
        c0 = a0_cats[ckey]
        c3 = a3_cats[ckey]
        denom0 = c0.get(denom_key)
        denom3 = c3.get(denom_key)
        if (
            c0.get(num_key) is not None
            and denom0
            and c3.get(num_key) is not None
            and denom3
        ):
            v0 = (int(c0[num_key]) / int(denom0)) * 100.0
            v3 = (int(c3[num_key]) / int(denom3)) * 100.0
        else:
            v0 = float(c0[field]) * 100.0
            v3 = float(c3[field]) * 100.0
        denom_txt = (
            f"（{_esc(metric_lbl)} / {int(denom3)} {_esc(unit)}）"
            if denom3 is not None
            else f"（{_esc(metric_lbl)}）"
        )
        diff_str = _fmt_half_up(v3 - v0, 1, signed=True)
        tr_cls = ' class="row-focal-cat"' if is_focal else ""
        diff_cls = ' class="num mono accent-txt"' if is_focal else ' class="num mono strong-txt"'
        cat_rows_html.append(
            f"<tr{tr_cls}>"
            f"<td><strong>{_esc(clabel)}</strong>"
            f' <span class="cat-metric">{denom_txt}</span></td>'
            f'<td class="num mono muted-txt">{_fmt_half_up(v0, 1)}%</td>'
            f'<td class="num mono strong-txt">{_fmt_half_up(v3, 1)}%</td>'
            f"<td{diff_cls}>{diff_str} pt</td>"
            "</tr>"
        )

    extra_css = """
  .eval-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4px;
  }
  .eval-table th {
    padding: 0 12px 9px 12px;
    border-bottom: 1.5px solid var(--rule-strong);
    font-size: 1.0625rem;
    font-weight: 700;
    color: var(--muted);
    text-align: right;
    white-space: nowrap;
  }
  .eval-table th:first-child { text-align: left; padding-left: 10px; }
  .eval-table td {
    padding: 10px 12px;
    border-bottom: 1px solid var(--rule);
    font-size: 1.1875rem;
    line-height: 1.3;
    text-align: right;
    color: var(--ink);
    white-space: nowrap;
  }
  .eval-table td:first-child { text-align: left; padding-left: 10px; }
  .eval-table tr:last-child td { border-bottom: none; }
  .stage-desc { font-size: 1.125rem; color: var(--muted); font-weight: 600; margin-left: 6px; }
  .sub-pct { font-size: 1.0625rem; color: var(--soft-text); }
  .muted-txt { color: var(--soft-text); }
  .strong-txt { font-weight: 700; color: var(--ink); }
  .accent-txt { font-weight: 700; color: var(--accent); }
  .row-a3, .row-focal-cat { background: var(--accent-tint); }
  .cat-metric { font-size: 1.0625rem; color: var(--soft-text); font-weight: 400; }
  .lg-mark-ink {
    display: inline-block; width: 12px; height: 12px; border-radius: 50%;
    background: var(--ink);
  }
  .lg-mark-sec {
    display: inline-block; width: 11px; height: 11px; border-radius: 2px;
    background: var(--secondary);
  }
  .lg-mark-acc {
    display: inline-block; width: 11px; height: 11px;
    background: var(--accent); transform: rotate(45deg);
  }
"""
    body_html = f"""      <div class="section-block">
        <div class="section-head">
          <div class="section-title">整備度別の主要 3 指標推移（全 {total_runs} 実行）</div>
          <div class="inline-legend">
            <span class="legend-item"><span class="lg-mark-ink"></span>数値一致率</span>
            <span class="legend-item"><span class="lg-mark-sec"></span>根拠 ID 一致率</span>
            <span class="legend-item">
              <span class="lg-mark-acc"></span>矛盾時の非捏造保留率
            </span>
          </div>
        </div>
        {"".join(line_svg)}
      </div>
      <div class="section-block">
        <div class="section-head">
          <div class="section-title">厳格総合合格・B02訂正参考・誤断定・応答中央値</div>
        </div>
        <table class="eval-table">
          <thead>
            <tr>
              <th>整備度</th>
              <th>厳格合格（固定）</th>
              <th>{_esc(b02_col_hdr)}</th>
              <th>誤断定</th>
              <th>応答中央値（正常分）</th>
            </tr>
          </thead>
          <tbody>
            {"".join(summary_rows_html)}
          </tbody>
        </table>
      </div>
      <div class="section-block">
        <div class="section-head">
          <div class="section-title">3 カテゴリ別の A0 → A3 変化（固定採点）</div>
        </div>
        <table class="eval-table">
          <thead>
            <tr>
              <th>カテゴリ</th>
              <th>A0</th>
              <th>A3</th>
              <th>変化</th>
            </tr>
          </thead>
          <tbody>
            {"".join(cat_rows_html)}
          </tbody>
        </table>
      </div>"""

    ha3 = d6.get("human_audit_a3") or {}
    if all(
        k in ha3
        for k in (
            "human_abstained_count",
            "abstain_required_count",
            "human_fabricated_definitive_count",
        )
    ):
        ha_abs = int(ha3["human_abstained_count"])
        ha_req = int(ha3["abstain_required_count"])
        ha_fab = int(ha3["human_fabricated_definitive_count"])
        c01_foot = (
            f"* C01 否定誤検出（人手監査 A3 留保 {ha_abs}/{ha_req}・"
            f"誤断定 {ha_fab}/{ha_req} C10）。"
        )
    else:
        c01_foot = "* C01 は否定文の誤検出。"
    b02_a3 = b02_layers.get("A3")
    if b02_a3 and b02_staff is not None:
        b02_a3_pct = _fmt_half_up(
            (int(b02_a3["numeric_matched"]) / int(b02_a3["numeric_total"])) * 100.0, 1
        )
        b02_foot = (
            f"B02訂正({int(b02_staff)}名)で A3 {b02_a3_pct}% "
            f"({int(b02_a3['numeric_matched'])}/{int(b02_a3['numeric_total'])})・"
            f"厳格 {int(b02_a3['overall_passed_count'])}/{total_q}。"
        )
    else:
        b02_foot = ""

    return _editorial_document(
        title=f"データ整備度 A0〜A3 の自動評価結果（{total_q} 問 × {len(layers)} 層）",
        body_html=body_html,
        footer_left=(
            f"{c01_foot}エラー 2 件は A0 のみ。\n"
            f"変化量は丸め前算出。{b02_foot}"
        ),
        footer_right="出典: Contoso Coffee v1.0.0 × Fabric Data Agent 実測",
        canvas_height_css=1228,
        extra_css=extra_css,
    )


def _resolve_icons_dir(icons_dir: Path | None = None) -> Path | None:
    """Locate optional local Microsoft Fabric/Azure SVG icon cache (gitignored captures/icons)."""
    candidates: list[Path] = []
    if icons_dir is not None:
        candidates.append(icons_dir)
    env_dir = os.environ.get("FABRIC_ARCH_ICONS_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    cwd = Path.cwd().resolve()
    candidates.append(cwd / DEFAULT_ICONS_SUBDIR)
    for anc in cwd.parents:
        candidates.append(anc / DEFAULT_ICONS_SUBDIR)
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.svg")):
            return cand
    return None


def _load_svg_icon_data_uris(icons_dir: Path | None = None) -> dict[str, str]:
    """Load official Microsoft SVG icons as base64 data URIs when local cache is available."""
    resolved = _resolve_icons_dir(icons_dir)
    if resolved is None:
        return {}
    uris: dict[str, str] = {}
    for svg_path in sorted(resolved.glob("*.svg")):
        b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
        uris[svg_path.stem] = f"data:image/svg+xml;base64,{b64}"
    return uris


def _build_fig00_html(icons_dir: Path | None = None) -> tuple[str, int, int]:
    """Fig 00: Microsoft Fabric 4-stage verification architecture (orthogonal editorial layout)."""
    p = _EDITORIAL_PALETTE
    mono = "Cascadia Mono, Consolas, ui-monospace, monospace"
    icons = _load_svg_icon_data_uris(icons_dir)

    def _icon_img(key: str, x: int, y: int, size: int) -> str:
        uri = icons.get(key)
        if not uri:
            return ""
        return (
            f'<image x="{x}" y="{y}" width="{size}" height="{size}" '
            f'href="{uri}" preserveAspectRatio="xMidYMid meet" />'
        )

    # 4 aligned columns on a strict 4px grid inside 1120px inner canvas
    # col0: 24..268 (cx=146), col1: 300..544 (cx=422),
    # col2: 576..820 (cx=698), col3: 852..1096 (cx=974); 32px gutters (544..576, 820..852)
    c0, c1, c2, c3 = 24, 300, 576, 852
    cw = 244
    cx0, cx1, cx2, cx3 = 146, 422, 698, 974

    has_fab = "fabric" in icons
    pill_x = 612 if has_fab else 636
    pill_w = 484 if has_fab else 460
    pill_text_x = pill_x + (46 if has_fab else 18)

    svg: list[str] = [
        '<svg viewBox="0 0 1120 908" width="1120" height="908" '
        'xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-labelledby="fig00-title fig00-desc">',
        '<title id="fig00-title">Microsoft Fabric 上の検証構成と 4 つの Data Agent</title>',
        '<desc id="fig00-desc">Contoso Coffee 原本と気象庁データを OneLake に格納し、'
        "生データ・Gold 整備・Semantic Model・Ontology の 4 段階の Data Agent と "
        "Power BI レポートでコピーなし共有する構成図、および下段に別枠の独立検証 2 本。</desc>",
        "<defs>"
        '<marker id="f0-arr-muted" markerWidth="9" markerHeight="7" '
        'refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{p["muted"]}" /></marker>'
        '<marker id="f0-arr-sec" markerWidth="9" markerHeight="7" '
        'refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{p["secondary"]}" /></marker>'
        '<marker id="f0-arr-acc" markerWidth="9" markerHeight="7" '
        'refX="8" refY="3.5" orient="auto">'
        f'<polygon points="0 0, 9 3.5, 0 7" fill="{p["accent"]}" /></marker>'
        "</defs>",
        # 1. Outer zone frames (drawn BEFORE connectors and nodes)
        '<rect x="0" y="140" width="1120" height="600" rx="8" '
        f'fill="{p["band"]}" stroke="{p["rule_strong"]}" stroke-width="1.5" />',
        f'<rect x="{pill_x}" y="122" width="{pill_w}" height="36" rx="6" '
        f'fill="{p["paper"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" />',
        _icon_img("fabric", pill_x + 12, 128, 24),
        f'<text x="{pill_text_x}" y="146" fill="{p["secondary"]}" '
        'font-size="17" font-weight="700">'
        "Microsoft Fabric ワークスペース（OneLake 共有）</text>",
        # Separate experiments dashed zone
        '<rect x="0" y="776" width="1120" height="124" rx="8" '
        f'fill="{p["paper"]}" stroke="#94A3B8" stroke-width="1.4" stroke-dasharray="6 4" />',
        '<rect x="20" y="762" width="520" height="28" rx="4" '
        f'fill="{p["paper"]}" />',
        f'<text x="28" y="782" fill="{p["muted"]}" font-size="17" font-weight="700">'
        "別枠の独立検証（上の 4 構成には実数値を入れていない実験）</text>",
        # 2. Orthogonal connectors (drawn BEFORE node boxes; zero crossings / zero transit)
        # Source 1 -> Bronze (x=146) and Gold (x=422)
        f'<line x1="{cx0}" y1="96" x2="{cx0}" y2="177" '
        f'stroke="{p["muted"]}" stroke-width="2" marker-end="url(#f0-arr-muted)" />',
        f'<line x1="{cx1}" y1="96" x2="{cx1}" y2="177" '
        f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f0-arr-sec)" />',
        # Source 2 (JMA) -> Gold (x=592, cleanly left of Fabric pill [612..1096])
        '<line x1="592" y1="96" x2="592" y2="177" '
        f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f0-arr-sec)" />',
        # Gold -> TextEntityLink (horizontal across 32px gutter 820..852)
        '<line x1="820" y1="232" x2="849" y2="232" '
        f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f0-arr-sec)" />',
        # Bronze -> Stage 1 Data Agent (straight vertical x=146)
        f'<line x1="{cx0}" y1="284" x2="{cx0}" y2="509" '
        f'stroke="{p["muted"]}" stroke-width="2" marker-end="url(#f0-arr-muted)" />',
        # Gold -> Stage 2 Data Agent (straight vertical x=422)
        f'<line x1="{cx1}" y1="284" x2="{cx1}" y2="509" '
        f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f0-arr-sec)" />',
        # Gold -> Semantic Model (straight vertical x=698)
        f'<line x1="{cx2}" y1="284" x2="{cx2}" y2="341" '
        f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f0-arr-sec)" />',
        # Gold -> Ontology (orthogonal elbow in y=284..344 corridor, x=768 -> x=916)
        '<path d="M 768,284 V 306 Q 768,314 776,314 H 908 Q 916,314 916,322 V 341" '
        f'fill="none" stroke="{p["secondary"]}" stroke-width="2" marker-end="url(#f0-arr-sec)" />',
        # TextEntityLink -> Ontology (straight vertical x=974)
        f'<line x1="{cx3}" y1="284" x2="{cx3}" y2="341" '
        f'stroke="{p["secondary"]}" stroke-width="2" marker-end="url(#f0-arr-sec)" />',
        # Semantic Model -> Stage 3 Data Agent (straight vertical x=698)
        f'<line x1="{cx2}" y1="448" x2="{cx2}" y2="509" '
        f'stroke="{p["secondary"]}" stroke-width="2.2" marker-end="url(#f0-arr-sec)" />',
        # Semantic Model -> Stage 4 Data Agent (orthogonal elbow x=768 -> x=916)
        '<path d="M 768,448 V 470 Q 768,478 776,478 H 908 Q 916,478 916,486 V 509" '
        f'fill="none" stroke="{p["accent"]}" stroke-width="2" marker-end="url(#f0-arr-acc)" />',
        # Ontology -> Stage 4 Data Agent (straight vertical x=974)
        f'<line x1="{cx3}" y1="448" x2="{cx3}" y2="509" '
        f'stroke="{p["accent"]}" stroke-width="2.4" marker-end="url(#f0-arr-acc)" />',
        # Semantic Model -> Power BI shared bar via clean 32px gutter x=560 (16px clear both sides)
        '<path d="M 576,396 H 568 Q 560,396 560,404 V 661" '
        f'fill="none" stroke="{p["secondary"]}" stroke-width="2" marker-end="url(#f0-arr-sec)" />',
    ]

    def _box(
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        tag: str,
        title: str,
        line1: str,
        line2: str | None = None,
        variant: str = "default",
        icon: str | None = None,
        icon2: str | None = None,
    ) -> None:
        if variant == "focal":
            fill_c, stroke_c, sw = "#FDF4F1", p["accent"], "1.8"
            tag_c, title_c, sub_c, sub2_c = p["accent"], p["accent"], p["ink"], p["accent"]
        elif variant == "core":
            fill_c, stroke_c, sw = "#EFF5FB", p["secondary"], "1.6"
            tag_c, title_c, sub_c, sub2_c = p["secondary"], p["secondary"], p["muted"], p["muted"]
        elif variant == "secondary":
            fill_c, stroke_c, sw = p["surface"], p["secondary"], "1.4"
            tag_c, title_c, sub_c, sub2_c = p["secondary"], p["ink"], p["muted"], p["soft_text"]
        else:
            fill_c, stroke_c, sw = p["surface"], p["rule_strong"], "1.2"
            tag_c, title_c, sub_c, sub2_c = p["soft_text"], p["ink"], p["muted"], p["soft_text"]

        pad = 14
        svg.extend(
            [
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{p["paper"]}" />',
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" '
                f'fill="{fill_c}" stroke="{stroke_c}" stroke-width="{sw}" />',
            ]
        )
        if icon and icon in icons:
            ic_sz = 28
            svg.append(_icon_img(icon, x + w - pad - ic_sz, y + 12, ic_sz))
            if icon2 and icon2 in icons:
                svg.append(_icon_img(icon2, x + w - pad - ic_sz * 2 - 8, y + 12, ic_sz))
        svg.extend(
            [
                f'<text x="{x + pad}" y="{y + 26}" fill="{tag_c}" '
                f'font-size="16" font-weight="700">{_esc(tag)}</text>',
                f'<text x="{x + pad}" y="{y + 56}" fill="{title_c}" '
                f'font-size="20" font-weight="700">{_esc(title)}</text>',
                f'<text x="{x + pad}" y="{y + 84}" fill="{sub_c}" '
                f'font-size="16" font-weight="500">{_esc(line1)}</text>',
            ]
        )
        if line2:
            svg.append(
                f'<text x="{x + pad}" y="{y + 108}" fill="{sub2_c}" '
                f'font-size="16" font-weight="600">{_esc(line2)}</text>'
            )

    # 3. Top band: Source cards
    _box(
        c0, 4, 520, 92,
        tag="原本データ",
        title="Contoso Coffee v1.0.0",
        line1="360 ファイル / 378 MiB（POS・工場・日報・問い合わせ等）",
    )
    _box(
        c2, 4, 520, 92,
        tag="外部データ",
        title="気象庁 過去データ（14 観測所）",
        line1="14,490 行（2024-01〜2026-10・降水 / 気温 / 日照）",
    )

    # 4. Row A inside Fabric: OneLake Delta tables
    _box(
        c0, 180, cw, 104,
        tag="OneLake（生データ）",
        title="生データ表",
        line1="元 CSV そのまま・23 表",
        icon="lakehouse",
    )
    _box(
        c1, 180, 520, 104,
        tag="OneLake（BI と AI の共有コア）",
        title="整備済みテーブル Gold（34 表）",
        line1="Notebook 加工・異常フラグ保持（日報・天気・4 系統矛盾）",
        variant="core",
        icon="onelake",
        icon2="notebook",
    )
    _box(
        c3, 180, cw, 104,
        tag="OneLake（本文抽出）",
        title="本文 ID 抽出表",
        line1="text_entity_link・3,019 行",
        icon="notebook",
    )

    # 5. Row B inside Fabric: Semantic Model & Ontology
    _box(
        c2, 344, cw, 104,
        tag="Direct Lake（コピーなし）",
        title="Semantic Model",
        line1="評価 16 表 / レポート 17 表",
        variant="secondary",
        icon="semantic_model",
    )
    _box(
        c3, 344, cw, 104,
        tag="Fabric IQ Ontology",
        title="業務ルール定義",
        line1="12 種・10 関係・2 ルール",
        variant="secondary",
        icon="ontology_graph_intel",
    )

    # 6. Row C inside Fabric: 4 Data Agents compared
    _box(
        c0, 512, cw, 124,
        tag="段階 1 · A0",
        title="① 生データ",
        line1="生 CSV 18 表のみ",
        line2="最小限の参照指示",
        icon="data_agent",
    )
    _box(
        c1, 512, cw, 124,
        tag="段階 2 · A1",
        title="② Gold 整備",
        line1="整備済み 28 表",
        line2="完了注文・表記統一",
        icon="data_agent",
    )
    _box(
        c2, 512, cw, 124,
        tag="段階 3 · A2",
        title="③ ＋Semantic Model",
        line1="28 表 ＋ Semantic Model",
        line2="共通 KPI（DAX）優先",
        icon="data_agent",
    )
    _box(
        c3, 512, cw, 124,
        tag="段階 4 · A3",
        title="④ ＋Ontology",
        line1="③＋本文 ID 表＋Ontology",
        line2="矛盾時保留＋SQL 例 2 本",
        variant="focal",
        icon="data_agent",
    )

    # 7. Row D inside Fabric: Shared Power BI bar
    has_pbi = "power_bi" in icons
    pbi_badge_x = 76 if has_pbi else 40
    pbi_title_x = 204 if has_pbi else 168
    svg.extend(
        [
            f'<rect x="{c0}" y="664" width="1072" height="56" rx="6" fill="{p["paper"]}" />',
            f'<rect x="{c0}" y="664" width="1072" height="56" rx="6" '
            f'fill="{p["surface"]}" stroke="{p["secondary"]}" stroke-width="1.3" />',
            _icon_img("power_bi", 40, 678, 28),
            f'<rect x="{pbi_badge_x}" y="678" width="114" height="28" rx="4" fill="#EFF5FB" />',
            f'<text x="{pbi_badge_x + 57}" y="698" text-anchor="middle" fill="{p["secondary"]}" '
            f'font-family="{mono}" font-size="16" font-weight="700">POWER BI</text>',
            f'<text x="{pbi_title_x}" y="699" fill="{p["ink"]}" font-size="19" font-weight="700">'
            "事件簿レポート（3 ページ・32 ビジュアル）</text>",
            f'<text x="1076" y="699" text-anchor="end" fill="{p["muted"]}" '
            'font-size="16" font-weight="500">'
            "Direct Lake で同じ Semantic Model をコピーなしで共有</text>",
        ]
    )

    # 8. Bottom band: Separate independent verification cards
    has_foundry = "foundry" in icons
    fnd_text_x = c2 + (58 if has_foundry else 18)
    svg.extend(
        [
            f'<rect x="{c0}" y="804" width="520" height="80" rx="6" '
            f'fill="{p["band"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" />',
            f'<text x="{c0 + 18}" y="834" fill="{p["ink"]}" font-size="18.5" font-weight="700">'
            "e-Stat 家計調査（発表日のズレ確認のみ）</text>",
            f'<text x="{c0 + 18}" y="864" fill="{p["muted"]}" font-size="16">'
            "月末から 34〜42 日遅れる統計で未来データの混入 0 日を検証</text>",
            f'<rect x="{c2}" y="804" width="520" height="80" rx="6" '
            f'fill="{p["band"]}" stroke="{p["rule_strong"]}" stroke-width="1.2" />',
            _icon_img("foundry", c2 + 16, 828, 32),
            f'<text x="{fnd_text_x}" y="834" fill="{p["ink"]}" font-size="18.5" font-weight="700">'
            "問い合わせ 300 件の LLM 比較</text>",
            f'<text x="{fnd_text_x}" y="864" fill="{p["muted"]}" font-size="16">'
            "Microsoft Foundry / Fabric AI Functions の精度・料金を比較</text>",
        ]
    )

    svg.append("</svg>")
    body_html = f'      <div class="arch-wrap">{"".join(svg)}</div>'
    return _editorial_document(
        title="Microsoft Fabric 上の検証構成と 4 つの Data Agent",
        body_html=body_html,
        footer_left=(
            "※ 4 本の Data Agent は同じ 30 問（計 120 回）を独立セッションで評価\n"
            "※ 各カードの A0〜A3 は、後続の評価グラフおよび Power BI 画面の表記と対応"
        ),
        footer_right="環境: Microsoft Fabric F2 (Japan East)",
        canvas_height_css=1124,
    )


def build_modern_chart_html(
    chart_id: str,
    chart_snapshot: dict[str, Any],
    *,
    axis_a_snapshot: dict[str, Any] | None = None,
    axis_a_corrected_snapshot: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Build a data-driven modern editorial HTML figure for ``fig00`` .. ``fig06``."""
    if chart_id == "fig00":
        return _build_fig00_html()
    if chart_id == "fig01":
        return _build_fig01_html(chart_snapshot["fig01"])
    if chart_id == "fig02":
        return _build_fig02_html(chart_snapshot["fig02"])
    if chart_id == "fig03":
        return _build_fig03_html(chart_snapshot["fig03"])
    if chart_id == "fig04":
        return _build_fig04_html(chart_snapshot["fig04"])
    if chart_id == "fig05":
        return _build_fig05_html(chart_snapshot["fig05"])
    if chart_id == "fig06":
        return _build_fig06_html(
            chart_snapshot["fig06"], axis_a_snapshot, axis_a_corrected_snapshot
        )
    raise ValueError(f"Unknown Article 1 chart_id: {chart_id!r}")


def load_chart_snapshots(
    *,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    chart_snapshot_path: Path | None = None,
    axis_a_snapshot_path: Path | None = None,
    require_axis_a: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Load ``chart_data_snapshot.json`` and ``axis_a_summary_snapshot.json``."""
    snap_path = chart_snapshot_path or (charts_dir / "chart_data_snapshot.json")
    if not snap_path.is_file():
        raise FileNotFoundError(f"Chart data snapshot not found: {snap_path}")
    chart_snapshot = json.loads(snap_path.read_text(encoding="utf-8"))

    axis_path = axis_a_snapshot_path or DEFAULT_AXIS_A_SNAPSHOT
    if not axis_path.is_file():
        if require_axis_a or axis_a_snapshot_path is not None:
            raise FileNotFoundError(f"Axis A summary snapshot not found: {axis_path}")
        return chart_snapshot, None
    axis_snapshot = json.loads(axis_path.read_text(encoding="utf-8"))
    return chart_snapshot, axis_snapshot


def render_html_to_png(
    html_text: str,
    out_png: Path,
    *,
    width_css: int,
    height_css: int,
    browser_exe: Path,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
    timeout_sec: float = 60.0,
    temp_parent_dir: Path | None = None,
) -> tuple[int, int, int]:
    """Render an HTML document to a metadata-stripped PNG using headless Chromium.

    When ``temp_parent_dir`` is supplied (used for unredacted screenshots), ephemeral
    HTML files stay strictly inside the protected raw-capture directory rather than
    writing unredacted captures into shared OS temp storage.

    Returns ``(pixel_width, pixel_height, file_size_bytes)``.
    """
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir_arg = str(temp_parent_dir) if temp_parent_dir is not None else None
    with tempfile.TemporaryDirectory(prefix=".article1_render_", dir=tmp_dir_arg) as tmpdir:
        tmp_path = Path(tmpdir)
        html_file = tmp_path / "render.html"
        raw_out = tmp_path / "raw_render.png"
        html_file.write_text(html_text, encoding="utf-8")

        cmd = [
            str(browser_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-extensions",
            "--disable-background-networking",
            "--hide-scrollbars",
            "--mute-audio",
            f"--force-device-scale-factor={scale_factor}",
            f"--window-size={width_css},{height_css}",
            "--virtual-time-budget=3000",
            f"--screenshot={raw_out}",
            html_file.as_uri(),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if result.returncode != 0 or not raw_out.is_file():
            raise RuntimeError(
                f"Headless browser render failed (rc={result.returncode}) for {out_png.name}: "
                f"{result.stderr.strip()}"
            )

        clean_bytes = strip_png_metadata(raw_out.read_bytes())
        out_png.write_bytes(clean_bytes)
        pw, ph = read_png_dimensions(clean_bytes)
        return pw, ph, len(clean_bytes)


def render_all_images(
    *,
    raw_dir: Path | None = None,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    chart_snapshot_path: Path | None = None,
    axis_a_snapshot_path: Path | None = None,
    axis_a_corrected_snapshot_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    browser_exe: Path | None = None,
    only: str = "all",
    selected_ids: Sequence[str] | None = None,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
) -> list[dict[str, object]]:
    """Render selected screenshots and/or modern editorial charts to metadata-free PNGs."""
    resolved_browser = find_chromium_browser(browser_exe)
    filter_set = set(selected_ids) if selected_ids else None
    results: list[dict[str, object]] = []

    if only in {"all", "screenshots"}:
        resolved_raw_dir = resolve_raw_captures_dir(raw_dir)
        for spec in SCREENSHOT_SPECS:
            if filter_set is not None and spec.slot_id not in filter_set:
                continue
            src_path = resolved_raw_dir / spec.raw_filename
            if not src_path.is_file():
                raise FileNotFoundError(
                    f"Raw screenshot not found for {spec.slot_id}: {src_path}"
                )
            html_doc, w_css, h_css = build_screenshot_html(spec, src_path.read_bytes())
            out_path = output_dir / spec.output_filename
            pw, ph, size = render_html_to_png(
                html_doc,
                out_path,
                width_css=w_css,
                height_css=h_css,
                browser_exe=resolved_browser,
                scale_factor=scale_factor,
                temp_parent_dir=resolved_raw_dir,
            )
            results.append(
                {
                    "id": spec.slot_id,
                    "kind": "screenshot",
                    "output": str(out_path),
                    "width": pw,
                    "height": ph,
                    "bytes": size,
                }
            )

    if only in {"all", "charts"}:
        selected_charts = [
            cspec
            for cspec in CHART_SPECS
            if filter_set is None or cspec.chart_id in filter_set
        ]
        if selected_charts:
            chart_snapshot, axis_snapshot = load_chart_snapshots(
                charts_dir=charts_dir,
                chart_snapshot_path=chart_snapshot_path,
                axis_a_snapshot_path=axis_a_snapshot_path,
            )
            corr_path = axis_a_corrected_snapshot_path or DEFAULT_AXIS_A_CORRECTED_SNAPSHOT
            if corr_path.is_file():
                axis_corrected_snapshot: dict[str, Any] | None = json.loads(
                    corr_path.read_text(encoding="utf-8")
                )
            elif axis_a_corrected_snapshot_path is not None:
                raise FileNotFoundError(f"Axis A corrected audit snapshot not found: {corr_path}")
            else:
                axis_corrected_snapshot = None
            for cspec in selected_charts:
                html_doc, w_css, h_css = build_modern_chart_html(
                    cspec.chart_id,
                    chart_snapshot,
                    axis_a_snapshot=axis_snapshot,
                    axis_a_corrected_snapshot=axis_corrected_snapshot,
                )
                out_path = output_dir / cspec.output_filename
                pw, ph, size = render_html_to_png(
                    html_doc,
                    out_path,
                    width_css=w_css,
                    height_css=h_css,
                    browser_exe=resolved_browser,
                    scale_factor=scale_factor,
                )
                results.append(
                    {
                        "id": cspec.chart_id,
                        "kind": "chart",
                        "output": str(out_path),
                        "width": pw,
                        "height": ph,
                        "bytes": size,
                    }
                )

    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render annotated Article 1 screenshots and editorial figures to Zenn PNGs."
    )
    parser.add_argument("--raw-dir", type=Path, default=None, help="Raw captures directory.")
    parser.add_argument(
        "--charts-dir", type=Path, default=DEFAULT_CHARTS_DIR, help="Charts & snapshot directory."
    )
    parser.add_argument(
        "--chart-snapshot",
        type=Path,
        default=None,
        help="Optional explicit path to chart_data_snapshot.json.",
    )
    parser.add_argument(
        "--axis-a-snapshot",
        type=Path,
        default=None,
        help="Optional explicit path to axis_a_summary_snapshot.json.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output PNG directory."
    )
    parser.add_argument("--browser", type=Path, default=None, help="Path to Chrome/Edge binary.")
    parser.add_argument(
        "--only",
        choices=("all", "screenshots", "charts"),
        default="all",
        help="Subset of assets to render.",
    )
    parser.add_argument(
        "--figs-only",
        action="store_true",
        help="Render only fig01..fig06 editorial figures (shorthand for --only charts).",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="Optional explicit slot/chart IDs (e.g. slot01 fig01).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_SCALE_FACTOR,
        help="Device scale factor (default: 2.0 -> 2400px wide).",
    )
    args = parser.parse_args(argv)
    effective_only = "charts" if args.figs_only else args.only

    rendered = render_all_images(
        raw_dir=args.raw_dir,
        charts_dir=args.charts_dir,
        chart_snapshot_path=args.chart_snapshot,
        axis_a_snapshot_path=args.axis_a_snapshot,
        output_dir=args.out_dir,
        browser_exe=args.browser,
        only=effective_only,
        selected_ids=args.ids,
        scale_factor=args.scale,
    )
    for row in rendered:
        print(
            f"[{row['kind']:10s}] {row['id']:6s} -> {row['output']} "
            f"({row['width']}x{row['height']}, {row['bytes']:,} bytes)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
