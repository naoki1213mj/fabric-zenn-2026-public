"""Excel 8-format daily report two-stage auditor and 121 PO normalizer (RF-1).

All core transformation and audit functions are Spark-independent pure Python /
pandas functions so they can be invoked directly from Microsoft Fabric
Notebooks via a thin Lakehouse I/O wrapper.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from scripts.contoso.download import ensure_dataset
from scripts.contoso.excel_parser import normalize_numeric_text, normalize_wareki_date
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.pipeline.gold_schema import write_gold_parquet

DEFAULT_GOLD_DIR = Path("data/processed/gold")

_ERA_BOUNDS: dict[str, tuple[int, date, date | None]] = {
    "令和": (2018, date(2019, 5, 1), None),
    "R": (2018, date(2019, 5, 1), None),
    "平成": (1988, date(1989, 1, 8), date(2019, 4, 30)),
    "H": (1988, date(1989, 1, 8), date(2019, 4, 30)),
    "昭和": (1925, date(1926, 12, 25), date(1989, 1, 7)),
    "S": (1925, date(1926, 12, 25), date(1989, 1, 7)),
}
_UNSUPPORTED_ERA_RE = re.compile(r"(明治|大正|(?<![A-Za-z])[MT]\s*[-+]?\d{1,2}[-/.年])")
_HAS_ERA_OR_YEAR_RE = re.compile(
    r"(令和|平成|昭和|明治|大正|(?<![A-Za-z])[RHSMT]\s*[-+]?\d|\d{4}\s*[-/.年])"
)
_STRICT_WAREKI_DATE_RE = re.compile(
    r"(令和|平成|昭和|(?<![A-Za-z])[RHS])\s*(元|\d{1,2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?"
)
_STRICT_WAREKI_YM_RE = re.compile(
    r"(令和|平成|昭和|(?<![A-Za-z])[RHS])\s*(元|\d{1,2})[-/.年](\d{1,2})月?"
)
_STRICT_ISO_DATE_RE = re.compile(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?")
_STRICT_MD_RE = re.compile(r"(?<!\d)(\d{1,2})[/月.](\d{1,2})日?")
_STRICT_NUMERIC_RE = re.compile(
    r"^[+-]?\d+(?:\.\d+)?(?:\s*(?:円|千円|人|名|個|本|袋|枚|ケース|箱|cs|c/s))?$",
    re.IGNORECASE,
)
_NAHA_PO_HEADER_RE = re.compile(
    r"^No\.?\s*(\S+)\s*/\s*(\d{4}[./-]\d{1,2}[./-]\d{1,2})"
    r"(?:\s*/\s*納品\s*(\d{1,4}[./-]\d{1,2}(?:[./-]\d{1,2})?))?$",
    re.IGNORECASE,
)
_REVISION_RE = re.compile(
    r"(修正版|改訂版?|訂正版?|revised|rev(?:ision)?|v(\d+))", re.IGNORECASE
)
_QTY_UNIT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(.+?)\s*$")
_STORE_ID_IN_TEXT_RE = re.compile(r"(S\d{2})")

_PO_UNIT_MAP: dict[str, str] = {
    "cs": "case",
    "c/s": "case",
    "case": "case",
    "ケース": "case",
    "箱": "case",
    "袋": "bag",
    "個": "piece",
    "本": "bottle",
    "枚": "sheet",
}

# Deterministic canonical alias map from canonicalized raw item name -> supply_items.item_code.
# Canonicalized keys are NFKC-normalized, lowercased, and whitespace-collapsed.
SUPPLY_ITEM_ALIAS_MAP: dict[str, str] = {
    # SP001: コーヒー豆 ハウスブレンド（業務用）
    "hb 1kg": "SP001",
    "ハウスブレンド": "SP001",
    "ハウスブレンド 1kg": "SP001",
    "ハウスブレンド業務用": "SP001",
    "豆(ハウス)": "SP001",
    # SP002: コーヒー豆 エスプレッソブレンド（業務用）
    "esp豆 1kg": "SP002",
    "エスプレッソブレンド": "SP002",
    "エスプレッソ用": "SP002",
    "エスプレッソ豆": "SP002",
    # SP003: コーヒー豆 カフェインレス（業務用）
    "カフェインレス 500g": "SP003",
    "カフェインレス豆": "SP003",
    "デカフェ豆": "SP003",
    # SP004: 牛乳
    "ミルク": "SP004",
    "牛乳 1l": "SP004",
    "牛乳(1000ml)": "SP004",
    # SP005: オーツミルク
    "oat milk": "SP005",
    "オーツ": "SP005",
    "オートミルク": "SP005",
    # SP006: ホットカップ M
    "hotカップ(m)": "SP006",
    "ホットカップm": "SP006",
    "紙コップ m ホット": "SP006",
    # SP007: ホットカップ L
    "hotカップ(l)": "SP007",
    "ホットカップl": "SP007",
    # SP008: アイスカップ M
    "iceカップ(m)": "SP008",
    "アイスカップm": "SP008",
    "プラカップm": "SP008",
    # SP009: アイスカップ L
    "iceカップ(l)": "SP009",
    "アイスカップl": "SP009",
    "プラカップl": "SP009",
    # SP010: ホット用リッド
    "ホットリッド": "SP010",
    "ホット用フタ": "SP010",
    "リッド(ホット)": "SP010",
    # SP011: アイス用リッド
    "アイスリッド": "SP011",
    "アイス用フタ": "SP011",
    "ドームリッド": "SP011",
    "リッド(アイス)": "SP011",
    # SP012: 紙ストロー
    "ストロー": "SP012",
    # SP013: カップスリーブ
    "スリーブ": "SP013",
    "ホルダー": "SP013",
    # SP014: ガムシロップ
    "ガムシロ": "SP014",
    "シロップ(ガム)": "SP014",
    # SP015: コーヒーフレッシュ
    "フレッシュ": "SP015",
    "ミルクポーション": "SP015",
    # SP016: 抹茶パウダー
    "抹茶": "SP016",
    "抹茶粉": "SP016",
    # SP017: ほうじ茶パウダー
    "ほうじ茶": "SP017",
    # SP018: チャイシロップ
    "チャイ": "SP018",
    # SP019: チョコレートソース
    "チョコソース": "SP019",
    # SP020: パンプキンスパイスシロップ（季節限定）
    "pslシロップ": "SP020",
    "パンプキンシロップ": "SP020",
    "パンプキンスパイス": "SP020",
    # SP021: クッキー（個包装）
    "クッキー": "SP021",
    "クッキー個包装": "SP021",
    # SP022: フィナンシェ（個包装）
    "フィナンシェ": "SP022",
    "フィナンシエ": "SP022",
    # SP023: スコーン（冷凍）
    "スコーン": "SP023",
    "スコーン冷凍": "SP023",
    # SP024: 紙袋 S
    "ショッパーs": "SP024",
    "手提げ袋(小)": "SP024",
    "紙袋s": "SP024",
    # SP025: 紙袋 M
    "ショッパーm": "SP025",
    "手提げ袋(中)": "SP025",
    "紙袋m": "SP025",
    # SP026: ペーパーナプキン
    "ナプキン": "SP026",
    "紙ナプキン": "SP026",
}


class ExcelFormatError(ValueError):
    """Raised when an Excel/CSV report violates expected format, unit, or date rules."""


def parse_wareki_date_strict(
    value: Any,
    *,
    default_year: int | None = None,
    context: str = "",
) -> date:
    """Strictly parse Western, Wareki (Reiwa/Heisei/Showa), datetime, or M/D date.

    Unlike `normalize_wareki_date`, invalid Wareki eras, out-of-range era years,
    non-existent calendar dates, or unparseable/empty inputs raise `ExcelFormatError`.
    """
    ctx = f" ({context})" if context else ""
    if value is None:
        raise ExcelFormatError(f"Missing date value{ctx}.")
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        raise ExcelFormatError(f"Empty date string{ctx}.")

    if _UNSUPPORTED_ERA_RE.search(text):
        raise ExcelFormatError(f"Unsupported Japanese era in date {value!r}{ctx}.")

    m_iso = _STRICT_ISO_DATE_RE.search(text)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        except ValueError as exc:
            raise ExcelFormatError(f"Invalid calendar date {value!r}{ctx}: {exc}") from exc

    m_w = _STRICT_WAREKI_DATE_RE.search(text)
    if m_w:
        era = m_w.group(1).upper() if m_w.group(1).isascii() else m_w.group(1)
        era_year = 1 if m_w.group(2) == "元" else int(m_w.group(2))
        if era_year < 1:
            raise ExcelFormatError(f"Invalid Wareki year {era_year} in {value!r}{ctx}.")
        offset, min_d, max_d = _ERA_BOUNDS[era]
        year = offset + era_year
        try:
            parsed = date(year, int(m_w.group(3)), int(m_w.group(4)))
        except ValueError as exc:
            raise ExcelFormatError(f"Invalid Wareki calendar date {value!r}{ctx}: {exc}") from exc
        if parsed < min_d or (max_d is not None and parsed > max_d):
            raise ExcelFormatError(
                f"Wareki date {value!r} ({parsed.isoformat()}) is outside era {era!r} bounds{ctx}."
            )
        return parsed

    if default_year is not None and not _HAS_ERA_OR_YEAR_RE.search(text):
        m_md = _STRICT_MD_RE.search(text)
        if m_md:
            try:
                return date(default_year, int(m_md.group(1)), int(m_md.group(2)))
            except ValueError as exc:
                raise ExcelFormatError(f"Invalid month/day date {value!r}{ctx}: {exc}") from exc

    # Reject strings containing malformed era/year markers instead of falling back
    if _HAS_ERA_OR_YEAR_RE.search(text):
        raise ExcelFormatError(f"Malformed era or year date value {value!r}{ctx}.")

    # Fallback delegate to W2 parser only if it succeeds cleanly
    try:
        fallback = normalize_wareki_date(text, default_year=default_year)
    except ValueError as exc:
        raise ExcelFormatError(f"Invalid date {value!r}{ctx}: {exc}") from exc
    if fallback is None:
        raise ExcelFormatError(f"Unparseable date value {value!r}{ctx}.")
    return fallback


def _parse_year_month_strict(text: str, *, context: str = "") -> tuple[int, int]:
    ctx = f" ({context})" if context else ""
    norm = unicodedata.normalize("NFKC", str(text)).strip()
    if _UNSUPPORTED_ERA_RE.search(norm):
        raise ExcelFormatError(f"Unsupported era in year-month {text!r}{ctx}.")
    m_w = _STRICT_WAREKI_YM_RE.search(norm)
    if m_w:
        era = m_w.group(1).upper() if m_w.group(1).isascii() else m_w.group(1)
        era_year = 1 if m_w.group(2) == "元" else int(m_w.group(2))
        month = int(m_w.group(3))
        if era_year < 1 or not (1 <= month <= 12):
            raise ExcelFormatError(f"Invalid Wareki year-month {text!r}{ctx}.")
        offset, min_d, max_d = _ERA_BOUNDS[era]
        year = offset + era_year
        first_day = date(year, month, 1)
        if (max_d is not None and first_day > max_d) or date(year, month, 28) < min_d:
            raise ExcelFormatError(f"Wareki year-month {text!r} out of era bounds{ctx}.")
        return year, month
    m_y = re.search(r"(\d{4})[-/.年](\d{1,2})月?", norm)
    if m_y:
        year, month = int(m_y.group(1)), int(m_y.group(2))
        if not (1 <= month <= 12):
            raise ExcelFormatError(f"Invalid year-month {text!r}{ctx}.")
        return year, month
    raise ExcelFormatError(f"Cannot extract year-month from {text!r}{ctx}.")


def _require_numeric(value: Any, *, unit_multiplier: float = 1.0, context: str) -> float:
    if value is None or isinstance(value, bool):
        raise ExcelFormatError(f"Missing or non-numeric required value {value!r} ({context}).")
    if isinstance(value, str):
        cleaned = unicodedata.normalize("NFKC", value).strip().replace(",", "")
        if not cleaned or not _STRICT_NUMERIC_RE.fullmatch(cleaned):
            raise ExcelFormatError(
                f"Malformed numeric text {value!r} (must be full numeric token) ({context})."
            )
    parsed = normalize_numeric_text(value, unit_multiplier=unit_multiplier)
    if parsed is None:
        raise ExcelFormatError(f"Missing or non-numeric required value {value!r} ({context}).")
    return parsed


def _check_store_dir_files(store_dir: Path, *, expected_suffix: str, strict: bool) -> list[Path]:
    matched: list[Path] = []
    for entry in sorted(store_dir.iterdir()):
        if entry.name.startswith(".") or entry.name.startswith("~$"):
            continue
        if not entry.is_file() or entry.suffix.lower() != expected_suffix:
            if strict:
                raise ExcelFormatError(
                    f"Unexpected entry {entry.name!r} in {store_dir.name} "
                    f"(expected *{expected_suffix})."
                )
            continue
        matched.append(entry)
    return matched


def _detect_revision(filename: str) -> tuple[bool, int]:
    norm = unicodedata.normalize("NFKC", filename)
    m = _REVISION_RE.search(norm)
    if not m:
        return False, 0
    if m.group(2):
        return True, max(1, int(m.group(2)))
    num_m = re.search(r"(?:修正版|改訂版?|訂正版?|rev(?:ision)?)\s*(\d+)", norm, re.IGNORECASE)
    if num_m:
        return True, max(1, int(num_m.group(1)))
    return True, 1


def _parse_s01_detailed(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            d = parse_wareki_date_strict(ws["B3"].value, context=f"{path.name}:B3")
            sales = _require_numeric(ws["B12"].value, context=f"{path.name}:B12")
            drink = _require_numeric(ws["B8"].value, context=f"{path.name}:B8")
            beans = _require_numeric(ws["B9"].value, context=f"{path.name}:B9")
            sweets = _require_numeric(ws["B10"].value, context=f"{path.name}:B10")
            other = _require_numeric(ws["B11"].value, context=f"{path.name}:B11")
            customers = normalize_numeric_text(ws["B14"].value)
            is_rev, rev_rank = _detect_revision(path.name)
            records.append(
                {
                    "store_id": "S01",
                    "report_date": d.isoformat(),
                    "weather_text": str(ws["F3"].value).strip()
                    if ws["F3"].value is not None
                    else None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": sales,
                    "breakdown_drink_jpy": drink,
                    "breakdown_beans_jpy": beans,
                    "breakdown_sweets_jpy": sweets,
                    "breakdown_other_jpy": other,
                    "has_complete_breakdown": True,
                    "breakdown_sum_jpy": drink + beans + sweets + other,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(ws["A21"].value).strip() if ws["A21"].value is not None else None,
                    "source_file": path.name,
                    "format_id": "S01_daily_vertical_merged",
                    "is_revision": is_rev,
                    "revision_rank": rev_rank,
                }
            )
        finally:
            wb.close()
    return records


def _parse_s03_detailed(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            is_rev, rev_rank = _detect_revision(path.name)
            for name in wb.sheetnames:
                ws = wb[name]
                header = str(ws["A2"].value or "")
                d = parse_wareki_date_strict(
                    header, default_year=2026, context=f"{path.name}#{name}:A2"
                )
                w_match = re.search(r"天気[：:]\s*([^\u3000\s]+(?:\s+[^\u3000記入]+)?)", header)
                weather = w_match.group(1).strip() if w_match else None
                sales = _require_numeric(ws["E10"].value, context=f"{path.name}#{name}:E10")
                timeband_sum = sum(
                    _require_numeric(ws.cell(r, 5).value, context=f"{path.name}#{name}:E{r}")
                    for r in range(6, 10)
                )
                channel_sum = sum(
                    _require_numeric(ws.cell(10, c).value, context=f"{path.name}#{name}:R10C{c}")
                    for c in range(2, 5)
                )
                if abs(timeband_sum - channel_sum) > 1e-6:
                    raise ExcelFormatError(
                        f"S03 matrix inconsistency in {path.name}#{name}: "
                        f"timeband_sum={timeband_sum} != channel_sum={channel_sum}"
                    )
                customers = normalize_numeric_text(ws["F10"].value)
                records.append(
                    {
                        "store_id": "S03",
                        "report_date": d.isoformat(),
                        "weather_text": weather,
                        "sales_reported": sales,
                        "sales_unit": "jpy",
                        "tax_basis": "incl_tax",
                        "sales_jpy_normalized": sales,
                        "breakdown_drink_jpy": None,
                        "breakdown_beans_jpy": None,
                        "breakdown_sweets_jpy": None,
                        "breakdown_other_jpy": None,
                        "has_complete_breakdown": True,
                        "breakdown_sum_jpy": timeband_sum,
                        "customer_count": int(customers) if customers is not None else None,
                        "memo": str(ws["B12"].value).strip()
                        if ws["B12"].value is not None
                        else None,
                        "source_file": f"{path.name}#{name}",
                        "format_id": "S03_monthly_multisheet_timeband",
                        "is_revision": is_rev,
                        "revision_rank": rev_rank,
                    }
                )
        finally:
            wb.close()
    return records


def _parse_s04_detailed(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            year, month = _parse_year_month_strict(
                str(ws["A1"].value or path.name), context=f"{path.name}:A1"
            )
            sales_label = unicodedata.normalize("NFKC", str(ws["A6"].value or ""))
            if "千円" in sales_label:
                sales_unit = "thousand_jpy"
                multiplier = 1000.0
            elif "円" in sales_label:
                sales_unit = "jpy"
                multiplier = 1.0
            else:
                raise ExcelFormatError(
                    f"Missing sales unit label in S04 row A6 ({sales_label!r}) for {path.name}."
                )
            is_rev, rev_rank = _detect_revision(path.name)
            for col in range(2, ws.max_column + 1):
                day_val = normalize_numeric_text(ws.cell(3, col).value)
                if day_val is None:
                    continue
                day_int = int(day_val)
                try:
                    d = date(year, month, day_int)
                except ValueError as exc:
                    raise ExcelFormatError(
                        f"Invalid day {day_int} for {year}-{month:02d} in {path.name}: {exc}"
                    ) from exc
                sales_raw = _require_numeric(
                    ws.cell(6, col).value, context=f"{path.name}:R6C{col}"
                )
                drink = _require_numeric(
                    ws.cell(9, col).value,
                    unit_multiplier=multiplier,
                    context=f"{path.name}:R9C{col}",
                )
                beans = _require_numeric(
                    ws.cell(10, col).value,
                    unit_multiplier=multiplier,
                    context=f"{path.name}:R10C{col}",
                )
                sweets = _require_numeric(
                    ws.cell(11, col).value,
                    unit_multiplier=multiplier,
                    context=f"{path.name}:R11C{col}",
                )
                other = _require_numeric(
                    ws.cell(12, col).value,
                    unit_multiplier=multiplier,
                    context=f"{path.name}:R12C{col}",
                )
                customers = normalize_numeric_text(ws.cell(7, col).value)
                weather = ws.cell(5, col).value
                memo = ws.cell(16, col).value
                records.append(
                    {
                        "store_id": "S04",
                        "report_date": d.isoformat(),
                        "weather_text": str(weather).strip() if weather is not None else None,
                        "sales_reported": sales_raw,
                        "sales_unit": sales_unit,
                        "tax_basis": "incl_tax",
                        "sales_jpy_normalized": round(sales_raw * multiplier, 2),
                        "breakdown_drink_jpy": round(drink, 2),
                        "breakdown_beans_jpy": round(beans, 2),
                        "breakdown_sweets_jpy": round(sweets, 2),
                        "breakdown_other_jpy": round(other, 2),
                        "has_complete_breakdown": True,
                        "breakdown_sum_jpy": round(drink + beans + sweets + other, 2),
                        "customer_count": int(customers) if customers is not None else None,
                        "memo": str(memo).strip() if memo is not None else None,
                        "source_file": path.name,
                        "format_id": "S04_monthly_horizontal_wareki",
                        "is_revision": is_rev,
                        "revision_rank": rev_rank,
                    }
                )
        finally:
            wb.close()
    return records


def _parse_s08_detailed(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            kv: dict[str, Any] = {}
            for row in ws.iter_rows(min_row=1, max_row=25, max_col=2, values_only=True):
                if row[0] is not None:
                    kv[unicodedata.normalize("NFKC", str(row[0])).strip()] = row[1]

            if "Sales (千円)" in kv:
                sales_key = "Sales (千円)"
                sales_unit = "thousand_jpy"
                multiplier = 1000.0
                bd_keys = (
                    "Drink (千円)",
                    "Beans/Drip (千円)",
                    "Sweets (千円)",
                    "Others (千円)",
                )
            elif "Sales (円)" in kv or "Sales (JPY)" in kv:
                sales_key = "Sales (円)" if "Sales (円)" in kv else "Sales (JPY)"
                sales_unit = "jpy"
                multiplier = 1.0
                bd_keys = ("Drink (円)", "Beans/Drip (円)", "Sweets (円)", "Others (円)")
            else:
                raise ExcelFormatError(
                    f"Missing required sales unit label (expected 'Sales (千円)' or 'Sales (円)') "
                    f"in S08 file {path.name}; found keys={sorted(kv.keys())}."
                )

            d = parse_wareki_date_strict(kv.get("Date"), context=f"{path.name}:Date")
            sales_raw = _require_numeric(kv.get(sales_key), context=f"{path.name}:{sales_key}")
            if not all(k in kv for k in bd_keys):
                missing_bd = [k for k in bd_keys if k not in kv]
                raise ExcelFormatError(
                    f"Missing required S08 breakdown labels with unit ({missing_bd}) "
                    f"in {path.name}."
                )
            drink = round(
                _require_numeric(
                    kv[bd_keys[0]],
                    unit_multiplier=multiplier,
                    context=f"{path.name}:{bd_keys[0]}",
                ),
                2,
            )
            beans = round(
                _require_numeric(
                    kv[bd_keys[1]],
                    unit_multiplier=multiplier,
                    context=f"{path.name}:{bd_keys[1]}",
                ),
                2,
            )
            sweets = round(
                _require_numeric(
                    kv[bd_keys[2]],
                    unit_multiplier=multiplier,
                    context=f"{path.name}:{bd_keys[2]}",
                ),
                2,
            )
            other = round(
                _require_numeric(
                    kv[bd_keys[3]],
                    unit_multiplier=multiplier,
                    context=f"{path.name}:{bd_keys[3]}",
                ),
                2,
            )
            has_bd = True
            bd_sum: float | None = round(drink + beans + sweets + other, 2)

            customers = normalize_numeric_text(kv.get("Customers"))
            is_rev, rev_rank = _detect_revision(path.name)
            records.append(
                {
                    "store_id": "S08",
                    "report_date": d.isoformat(),
                    "weather_text": str(kv["Weather"]).strip()
                    if kv.get("Weather") is not None
                    else None,
                    "sales_reported": sales_raw,
                    "sales_unit": sales_unit,
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": round(sales_raw * multiplier, 2),
                    "breakdown_drink_jpy": drink,
                    "breakdown_beans_jpy": beans,
                    "breakdown_sweets_jpy": sweets,
                    "breakdown_other_jpy": other,
                    "has_complete_breakdown": has_bd,
                    "breakdown_sum_jpy": bd_sum,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(kv["Memo"]).strip() if kv.get("Memo") is not None else None,
                    "source_file": path.name,
                    "format_id": "S08_daily_english_thousand_jpy",
                    "is_revision": is_rev,
                    "revision_rank": rev_rank,
                }
            )
        finally:
            wb.close()
    return records


def _parse_s10_detailed(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            tax_note = unicodedata.normalize("NFKC", str(ws["A2"].value or ""))
            if "税抜" in tax_note:
                tax_basis = "excl_tax"
            elif "税込" in tax_note:
                tax_basis = "incl_tax"
            else:
                raise ExcelFormatError(
                    f"Missing tax basis note (expected 税抜/税込 in A2) for S10 file {path.name}."
                )
            d = parse_wareki_date_strict(ws["B3"].value, context=f"{path.name}:B3")
            sales = _require_numeric(ws["B5"].value, context=f"{path.name}:B5")
            drink = _require_numeric(ws["B9"].value, context=f"{path.name}:B9")
            beans = _require_numeric(ws["B10"].value, context=f"{path.name}:B10")
            sweets = _require_numeric(ws["B11"].value, context=f"{path.name}:B11")
            other = _require_numeric(ws["B12"].value, context=f"{path.name}:B12")
            customers = normalize_numeric_text(ws["B6"].value)
            is_rev, rev_rank = _detect_revision(path.name)
            records.append(
                {
                    "store_id": "S10",
                    "report_date": d.isoformat(),
                    "weather_text": str(ws["D3"].value).strip()
                    if ws["D3"].value is not None
                    else None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": tax_basis,
                    "sales_jpy_normalized": sales,
                    "breakdown_drink_jpy": drink,
                    "breakdown_beans_jpy": beans,
                    "breakdown_sweets_jpy": sweets,
                    "breakdown_other_jpy": other,
                    "has_complete_breakdown": True,
                    "breakdown_sum_jpy": drink + beans + sweets + other,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(ws["A15"].value).strip() if ws["A15"].value is not None else None,
                    "source_file": path.name,
                    "format_id": "S10_daily_wareki_excl_tax",
                    "is_revision": is_rev,
                    "revision_rank": rev_rank,
                }
            )
        finally:
            wb.close()
    return records


def _parse_s11_detailed(store_dir: Path, *, default_year: int = 2026) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            is_rev, rev_rank = _detect_revision(path.name)
            parsed_in_file = 0
            r = 3
            while r <= ws.max_row:
                date_cell = ws.cell(r, 1).value
                label_cell = ws.cell(r, 2).value
                if date_cell is not None and str(label_cell or "").strip() == "売上":
                    d = parse_wareki_date_strict(
                        date_cell, default_year=default_year, context=f"{path.name}:A{r}"
                    )
                    sales = _require_numeric(ws.cell(r, 3).value, context=f"{path.name}:C{r}")
                    memo = ws.cell(r, 4).value
                    customers = normalize_numeric_text(ws.cell(r + 1, 3).value)
                    drink = normalize_numeric_text(ws.cell(r + 2, 3).value)
                    beans = normalize_numeric_text(ws.cell(r + 3, 3).value)
                    sweets = normalize_numeric_text(ws.cell(r + 4, 3).value)
                    weather = ws.cell(r + 5, 3).value
                    # S11 weekly layout omits the "物販・その他" breakdown row by design.
                    records.append(
                        {
                            "store_id": "S11",
                            "report_date": d.isoformat(),
                            "weather_text": str(weather).strip() if weather is not None else None,
                            "sales_reported": sales,
                            "sales_unit": "jpy",
                            "tax_basis": "incl_tax",
                            "sales_jpy_normalized": sales,
                            "breakdown_drink_jpy": drink,
                            "breakdown_beans_jpy": beans,
                            "breakdown_sweets_jpy": sweets,
                            "breakdown_other_jpy": None,
                            "has_complete_breakdown": False,
                            "breakdown_sum_jpy": None,
                            "customer_count": int(customers) if customers is not None else None,
                            "memo": str(memo).strip() if memo is not None else None,
                            "source_file": path.name,
                            "format_id": "S11_weekly_stacked_blocks",
                            "is_revision": is_rev,
                            "revision_rank": rev_rank,
                        }
                    )
                    parsed_in_file += 1
                    r += 7
                else:
                    r += 1
            if parsed_in_file == 0:
                raise ExcelFormatError(
                    f"No weekly report blocks found in S11 workbook {path.name}."
                )
        finally:
            wb.close()
    return records


def _parse_s15_detailed(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            d = parse_wareki_date_strict(ws["A5"].value, context=f"{path.name}:A5")
            sales = _require_numeric(ws["B11"].value, context=f"{path.name}:B11")
            drink = _require_numeric(ws["E11"].value, context=f"{path.name}:E11")
            beans = _require_numeric(ws["F11"].value, context=f"{path.name}:F11")
            sweets = _require_numeric(ws["G11"].value, context=f"{path.name}:G11")
            other = _require_numeric(ws["H11"].value, context=f"{path.name}:H11")
            customers = normalize_numeric_text(ws["C11"].value)
            is_rev, rev_rank = _detect_revision(path.name)
            records.append(
                {
                    "store_id": "S15",
                    "report_date": d.isoformat(),
                    "weather_text": str(ws["A11"].value).strip()
                    if ws["A11"].value is not None
                    else None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": sales,
                    "breakdown_drink_jpy": drink,
                    "breakdown_beans_jpy": beans,
                    "breakdown_sweets_jpy": sweets,
                    "breakdown_other_jpy": other,
                    "has_complete_breakdown": True,
                    "breakdown_sum_jpy": drink + beans + sweets + other,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(ws["A14"].value).strip() if ws["A14"].value is not None else None,
                    "source_file": path.name,
                    "format_id": "S15_daily_stamp_horizontal",
                    "is_revision": is_rev,
                    "revision_rank": rev_rank,
                }
            )
        finally:
            wb.close()
    return records


def _parse_s16_detailed(store_dir: Path) -> list[dict[str, Any]]:
    required_cols = {"日付", "天気", "売上", "客数", "ドリンク", "豆", "菓子", "その他", "メモ"}
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.csv")):
        is_rev, rev_rank = _detect_revision(path.name)
        raw_bytes = path.read_bytes()
        try:
            text = raw_bytes.decode("cp932")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(text.splitlines())
        fieldnames = set(reader.fieldnames or ())
        missing_cols = required_cols - fieldnames
        if missing_cols:
            raise ExcelFormatError(
                f"S16 CSV {path.name} missing required columns: {sorted(missing_cols)}"
            )
        for idx, row in enumerate(reader, start=2):
            d = parse_wareki_date_strict(row.get("日付"), context=f"{path.name}:row{idx}")
            sales = _require_numeric(row.get("売上"), context=f"{path.name}:row{idx}:売上")
            drink = _require_numeric(row.get("ドリンク"), context=f"{path.name}:row{idx}:ドリンク")
            beans = _require_numeric(row.get("豆"), context=f"{path.name}:row{idx}:豆")
            sweets = _require_numeric(row.get("菓子"), context=f"{path.name}:row{idx}:菓子")
            other = _require_numeric(row.get("その他"), context=f"{path.name}:row{idx}:その他")
            customers = normalize_numeric_text(row.get("客数"))
            memo = (row.get("メモ") or "").strip() or None
            records.append(
                {
                    "store_id": "S16",
                    "report_date": d.isoformat(),
                    "weather_text": (row.get("天気") or "").strip() or None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": sales,
                    "breakdown_drink_jpy": drink,
                    "breakdown_beans_jpy": beans,
                    "breakdown_sweets_jpy": sweets,
                    "breakdown_other_jpy": other,
                    "has_complete_breakdown": True,
                    "breakdown_sum_jpy": drink + beans + sweets + other,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": memo,
                    "source_file": path.name,
                    "format_id": "S16_monthly_cp932_csv",
                    "is_revision": is_rev,
                    "revision_rank": rev_rank,
                }
            )
    return records


_DETAILED_PARSERS = {
    "S01_sapporo": _parse_s01_detailed,
    "S03_shibuya": _parse_s03_detailed,
    "S04_shinjuku": _parse_s04_detailed,
    "S08_nagoya": _parse_s08_detailed,
    "S10_kyoto": _parse_s10_detailed,
    "S11_umeda": _parse_s11_detailed,
    "S15_fukuoka": _parse_s15_detailed,
    "S16_naha": _parse_s16_detailed,
}

_RAW_DAILY_COLS = [
    "store_id",
    "report_date",
    "weather_text",
    "sales_reported",
    "sales_unit",
    "tax_basis",
    "sales_jpy_normalized",
    "breakdown_drink_jpy",
    "breakdown_beans_jpy",
    "breakdown_sweets_jpy",
    "breakdown_other_jpy",
    "has_complete_breakdown",
    "breakdown_sum_jpy",
    "customer_count",
    "memo",
    "source_file",
    "format_id",
    "is_revision",
    "revision_rank",
]


def parse_daily_reports_detailed(
    daily_reports_root: Path,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Parse all 8 store daily report formats with breakdowns and strict error checking."""
    root = Path(daily_reports_root)
    if not root.exists():
        raise ExcelFormatError(f"Daily reports directory does not exist: {root}")

    rows: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if not entry.is_dir():
            if strict:
                raise ExcelFormatError(f"Unexpected file at daily reports root: {entry.name}")
            continue
        parser = _DETAILED_PARSERS.get(entry.name)
        if parser is None:
            if strict:
                raise ExcelFormatError(
                    f"Unknown daily report store format directory: {entry.name!r}"
                )
            continue
        expected_ext = ".csv" if entry.name == "S16_naha" else ".xlsx"
        _check_store_dir_files(entry, expected_suffix=expected_ext, strict=strict)
        rows.extend(parser(entry))

    if not rows:
        return pd.DataFrame(columns=_RAW_DAILY_COLS)
    return (
        pd.DataFrame(rows, columns=_RAW_DAILY_COLS)
        .sort_values(["store_id", "report_date", "revision_rank", "source_file"])
        .reset_index(drop=True)
    )


def _classify_single_report_audit(
    row: Mapping[str, Any],
    *,
    thousand_jpy_tolerance: float,
    thousand_jpy_breakdown_tolerance: float,
) -> tuple[str, str, float | None, float | None, float | None, float | None]:
    """Return (audit_status, breakdown_audit_status, bd_diff, pos_diff, bd_vs_pos, rec_jpy)."""
    sales_norm = row["sales_jpy_normalized"]
    if pd.isna(sales_norm):
        return ("missing_report", "missing_report", None, None, None, None)

    sales_f = float(sales_norm)
    is_thousand = row["sales_unit"] == "thousand_jpy"
    tol = thousand_jpy_tolerance if is_thousand else 1e-6
    bd_tol = thousand_jpy_breakdown_tolerance if is_thousand else 1e-6

    has_bd = bool(row["has_complete_breakdown"]) and pd.notna(row["breakdown_sum_jpy"])
    bd_sum = float(row["breakdown_sum_jpy"]) if has_bd else None
    bd_diff = round(sales_f - bd_sum, 2) if bd_sum is not None else None
    if not has_bd or bd_diff is None:
        bd_status = "incomplete_breakdown"
    elif abs(bd_diff) <= bd_tol:
        bd_status = "matched"
    else:
        bd_status = "mismatch"

    pos_val = (
        row["pos_sales_excl_tax"] if row["tax_basis"] == "excl_tax" else row["pos_sales_incl_tax"]
    )
    has_pos = pd.notna(pos_val)
    pos_f = float(pos_val) if has_pos else None
    pos_diff = round(sales_f - pos_f, 2) if pos_f is not None else None
    bd_vs_pos = round(bd_sum - pos_f, 2) if (bd_sum is not None and pos_f is not None) else None

    if has_pos:
        assert pos_diff is not None
        if abs(pos_diff) <= tol:
            if bd_status == "mismatch":
                return (
                    "pos_match_breakdown_mismatch",
                    bd_status,
                    bd_diff,
                    pos_diff,
                    bd_vs_pos,
                    sales_f,
                )
            if is_thousand and abs(pos_diff) > 1e-6:
                return (
                    "matched_within_rounding",
                    bd_status,
                    bd_diff,
                    pos_diff,
                    bd_vs_pos,
                    sales_f,
                )
            return ("matched_exact", bd_status, bd_diff, pos_diff, bd_vs_pos, sales_f)
        if (
            has_bd
            and bd_vs_pos is not None
            and bd_diff is not None
            and abs(bd_vs_pos) <= bd_tol
            and abs(bd_diff) > tol
        ):
            return (
                "breakdown_match_total_cell_typo",
                bd_status,
                bd_diff,
                pos_diff,
                bd_vs_pos,
                bd_sum,
            )
        return ("pos_mismatch_unexplained", bd_status, bd_diff, pos_diff, bd_vs_pos, sales_f)

    # No POS data supplied: audit solely against breakdown sum
    if bd_status == "matched":
        return ("breakdown_matched_no_pos", bd_status, bd_diff, None, None, sales_f)
    if bd_status == "mismatch":
        return ("breakdown_mismatch_no_pos", bd_status, bd_diff, None, None, bd_sum)
    return ("unverified_no_pos", bd_status, None, None, None, sales_f)


def _cast_daily_report_dtypes(df: pd.DataFrame, *, include_revision_cols: bool) -> pd.DataFrame:
    out = df.copy()
    str_cols = [
        "store_id",
        "report_date",
        "weather_text",
        "sales_unit",
        "tax_basis",
        "memo",
        "source_file",
        "format_id",
        "report_status",
        "audit_status",
        "breakdown_audit_status",
    ]
    if include_revision_cols:
        str_cols = ["revision_key", *str_cols, "superseded_by_file"]
    else:
        str_cols = ["daily_report_key", *str_cols]

    float_cols = [
        "sales_reported",
        "sales_jpy_normalized",
        "breakdown_drink_jpy",
        "breakdown_beans_jpy",
        "breakdown_sweets_jpy",
        "breakdown_other_jpy",
        "breakdown_sum_jpy",
        "breakdown_diff_jpy",
        "pos_sales_incl_tax",
        "pos_sales_excl_tax",
        "pos_diff_jpy",
        "breakdown_vs_pos_diff_jpy",
        "sales_recommended_jpy",
    ]
    int_cols = ["customer_count", "pos_order_count", "duplicate_file_count", "revision_rank"]
    bool_cols = ["has_complete_breakdown", "is_revision", "is_duplicate_detected"]
    if include_revision_cols:
        bool_cols.append("selected_flag")

    for col in str_cols:
        if col in out.columns:
            out[col] = out[col].astype("string")
    for col in float_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
    for col in int_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    for col in bool_cols:
        if col in out.columns:
            out[col] = out[col].astype("boolean")
    return out


def audit_and_normalize_daily_reports(
    raw_reports_df: pd.DataFrame,
    *,
    report_stores_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    pos_orders_df: pd.DataFrame | None = None,
    target_year_month: str | None = None,
    thousand_jpy_tolerance: float = 100.0,
    thousand_jpy_breakdown_tolerance: float = 200.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-stage daily report audit: revision dedup, breakdown/POS check, and missing grid.

    Returns `(gold_daily_store_reports, gold_daily_report_revisions)`.
    Missing store-days are explicitly separated with `audit_status='missing_report'`
    and NULL sales fields (never zero-filled).
    """
    if target_year_month is None:
        if raw_reports_df.empty:
            raise ExcelFormatError("Cannot infer target_year_month from empty raw_reports_df.")
        yms = sorted(raw_reports_df["report_date"].astype(str).str.slice(0, 7).unique())
        cal_dates = calendar_df[calendar_df["year_month"].isin(yms)][["date"]].drop_duplicates()
    else:
        cal_dates = calendar_df[calendar_df["year_month"] == target_year_month][
            ["date"]
        ].drop_duplicates()

    # Aggregate completed retail POS orders if provided
    if pos_orders_df is not None and not pos_orders_df.empty:
        pos = pos_orders_df[
            (pos_orders_df["channel"] == "店舗") & (pos_orders_df["order_status"] == "完了")
        ].drop_duplicates(subset=["order_id"]).copy()
        pos["report_date"] = pos["order_datetime"].astype(str).str.slice(0, 10)
        pos_daily = pos.groupby(["store_id", "report_date"], as_index=False).agg(
            pos_order_count=("order_id", "count"),
            pos_sales_incl_tax=("total_incl_tax", "sum"),
            pos_sales_excl_tax=("subtotal_excl_tax", "sum"),
        )
    else:
        pos_daily = pd.DataFrame(
            columns=[
                "store_id",
                "report_date",
                "pos_order_count",
                "pos_sales_incl_tax",
                "pos_sales_excl_tax",
            ]
        )

    # Enrich raw rows with POS and audit status before deduplication
    raw_enriched = raw_reports_df.merge(pos_daily, on=["store_id", "report_date"], how="left")
    audit_results = [
        _classify_single_report_audit(
            row,
            thousand_jpy_tolerance=thousand_jpy_tolerance,
            thousand_jpy_breakdown_tolerance=thousand_jpy_breakdown_tolerance,
        )
        for row in raw_enriched.to_dict(orient="records")
    ]
    if audit_results:
        raw_enriched["audit_status"] = [r[0] for r in audit_results]
        raw_enriched["breakdown_audit_status"] = [r[1] for r in audit_results]
        raw_enriched["breakdown_diff_jpy"] = [r[2] for r in audit_results]
        raw_enriched["pos_diff_jpy"] = [r[3] for r in audit_results]
        raw_enriched["breakdown_vs_pos_diff_jpy"] = [r[4] for r in audit_results]
        raw_enriched["sales_recommended_jpy"] = [r[5] for r in audit_results]
    else:
        for c in (
            "audit_status",
            "breakdown_audit_status",
            "breakdown_diff_jpy",
            "pos_diff_jpy",
            "breakdown_vs_pos_diff_jpy",
            "sales_recommended_jpy",
        ):
            raw_enriched[c] = pd.Series(dtype="object")

    # Stage 1: duplicate detection & revision priority resolution
    selected_rows: list[dict[str, Any]] = []
    revision_rows: list[dict[str, Any]] = []

    for (_sid, _rdate), grp in raw_enriched.groupby(["store_id", "report_date"], sort=True):
        grp_sorted = grp.sort_values(
            by=["revision_rank", "is_revision", "source_file"],
            ascending=[False, False, True],
        )
        dup_count = len(grp_sorted)
        is_dup = dup_count > 1
        top_rank = int(grp_sorted.iloc[0]["revision_rank"])
        top_is_rev = bool(grp_sorted.iloc[0]["is_revision"])
        tied_top = grp_sorted[
            (grp_sorted["revision_rank"] == top_rank) & (grp_sorted["is_revision"] == top_is_rev)
        ]
        # Detect ambiguous same-rank duplicates with conflicting figures
        ambiguous_conflict = len(tied_top) > 1 and (
            tied_top["sales_jpy_normalized"].nunique(dropna=False) > 1
            or tied_top["breakdown_sum_jpy"].nunique(dropna=False) > 1
        )

        winner = grp_sorted.iloc[0].to_dict()
        winner["is_duplicate_detected"] = is_dup
        winner["duplicate_file_count"] = dup_count
        if ambiguous_conflict:
            winner["report_status"] = "duplicate_conflict"
            winner["audit_status"] = "duplicate_conflict"
            winner["sales_recommended_jpy"] = None
        else:
            winner["report_status"] = (
                "submitted_revised" if bool(winner["is_revision"]) else "submitted"
            )
        selected_rows.append(winner)

        if is_dup:
            winner_file = None if ambiguous_conflict else str(winner["source_file"])
            for idx, rec in enumerate(grp_sorted.to_dict(orient="records")):
                is_selected = (not ambiguous_conflict) and (idx == 0)
                rec["revision_key"] = f"{rec['store_id']}_{rec['report_date']}_{rec['source_file']}"
                rec["is_duplicate_detected"] = True
                rec["duplicate_file_count"] = dup_count
                rec["report_status"] = (
                    "duplicate_conflict"
                    if ambiguous_conflict
                    else ("submitted_revised" if bool(rec["is_revision"]) else "submitted")
                )
                rec["selected_flag"] = is_selected
                rec["superseded_by_file"] = None if is_selected else winner_file
                revision_rows.append(rec)

    selected_df = pd.DataFrame(selected_rows) if selected_rows else pd.DataFrame(
        columns=list(raw_enriched.columns)
        + ["is_duplicate_detected", "duplicate_file_count", "report_status"]
    )

    # Left-join onto complete store x date calendar grid to isolate missing reports
    grid = (
        report_stores_df[["store_id"]]
        .drop_duplicates()
        .merge(cal_dates.rename(columns={"date": "report_date"}), how="cross")
    )
    grid = grid.merge(pos_daily, on=["store_id", "report_date"], how="left")

    merge_cols = [
        c
        for c in selected_df.columns
        if c not in {"pos_order_count", "pos_sales_incl_tax", "pos_sales_excl_tax"}
    ]
    gold = grid.merge(selected_df[merge_cols], on=["store_id", "report_date"], how="left")
    gold["daily_report_key"] = gold["store_id"].astype(str) + "_" + gold["report_date"].astype(str)

    missing_mask = gold["source_file"].isna()
    gold.loc[missing_mask, "report_status"] = "missing_report"
    gold.loc[missing_mask, "audit_status"] = "missing_report"
    gold.loc[missing_mask, "breakdown_audit_status"] = "missing_report"
    gold.loc[missing_mask, "is_duplicate_detected"] = False
    gold.loc[missing_mask, "duplicate_file_count"] = 0
    gold.loc[missing_mask, "is_revision"] = False
    gold.loc[missing_mask, "revision_rank"] = 0
    gold.loc[missing_mask, "has_complete_breakdown"] = False

    gold_cols = [
        "daily_report_key",
        "store_id",
        "report_date",
        "report_status",
        "audit_status",
        "breakdown_audit_status",
        "format_id",
        "source_file",
        "weather_text",
        "sales_unit",
        "tax_basis",
        "sales_reported",
        "sales_jpy_normalized",
        "breakdown_drink_jpy",
        "breakdown_beans_jpy",
        "breakdown_sweets_jpy",
        "breakdown_other_jpy",
        "has_complete_breakdown",
        "breakdown_sum_jpy",
        "breakdown_diff_jpy",
        "pos_order_count",
        "pos_sales_incl_tax",
        "pos_sales_excl_tax",
        "pos_diff_jpy",
        "breakdown_vs_pos_diff_jpy",
        "sales_recommended_jpy",
        "customer_count",
        "is_revision",
        "revision_rank",
        "is_duplicate_detected",
        "duplicate_file_count",
        "memo",
    ]
    gold = gold[gold_cols].sort_values(["store_id", "report_date"]).reset_index(drop=True)
    gold = _cast_daily_report_dtypes(gold, include_revision_cols=False)

    rev_cols = [
        "revision_key",
        "store_id",
        "report_date",
        "source_file",
        "selected_flag",
        "superseded_by_file",
        "report_status",
        "audit_status",
        "breakdown_audit_status",
        "format_id",
        "sales_unit",
        "tax_basis",
        "sales_reported",
        "sales_jpy_normalized",
        "breakdown_sum_jpy",
        "breakdown_diff_jpy",
        "pos_sales_incl_tax",
        "pos_sales_excl_tax",
        "pos_diff_jpy",
        "breakdown_vs_pos_diff_jpy",
        "sales_recommended_jpy",
        "has_complete_breakdown",
        "is_revision",
        "revision_rank",
        "is_duplicate_detected",
        "duplicate_file_count",
    ]
    revisions_df = (
        pd.DataFrame(revision_rows)[rev_cols]
        .sort_values(
            ["store_id", "report_date", "selected_flag", "source_file"],
            ascending=[True, True, False, True],
        )
        .reset_index(drop=True)
        if revision_rows
        else pd.DataFrame(columns=rev_cols)
    )
    revisions_df = _cast_daily_report_dtypes(revisions_df, include_revision_cols=True)
    return gold, revisions_df


def canonicalize_supply_item_name(raw_name: str) -> str:
    """Normalize halfwidth kana, fullwidth alphanumerics/symbols, case, and whitespace."""
    norm = unicodedata.normalize("NFKC", str(raw_name)).strip().lower()
    norm = re.sub(r"\s+", " ", norm)
    return norm


def normalize_po_unit(raw_unit: str | None, *, strict: bool = True, context: str = "") -> str:
    """Normalize Japanese/English purchase order unit variants into canonical English tokens."""
    ctx = f" ({context})" if context else ""
    if raw_unit is None:
        if strict:
            raise ExcelFormatError(f"Missing purchase order unit{ctx}.")
        return "unmatched"
    norm = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(raw_unit))).lower()
    if not norm:
        if strict:
            raise ExcelFormatError(f"Empty purchase order unit{ctx}.")
        return "unmatched"
    mapped = _PO_UNIT_MAP.get(norm)
    if mapped is None:
        if strict:
            raise ExcelFormatError(f"Unknown purchase order unit {raw_unit!r}{ctx}.")
        return "unmatched"
    return mapped


def _parse_embedded_qty_unit(value: Any, *, context: str) -> tuple[float, str, str]:
    if value is None:
        raise ExcelFormatError(f"Missing embedded quantity/unit value ({context}).")
    norm = unicodedata.normalize("NFKC", str(value)).strip()
    m = _QTY_UNIT_RE.match(norm)
    if not m:
        raise ExcelFormatError(f"Cannot split quantity and unit from {value!r} ({context}).")
    qty = float(m.group(1))
    raw_unit = m.group(2).strip()
    unit_norm = normalize_po_unit(raw_unit, strict=True, context=context)
    return qty, raw_unit, unit_norm


def _resolve_po_delivery_date(raw_text: str, order_d: date, *, context: str) -> date:
    """Resolve delivery date without shifting explicit years; handle year-rollover M/D safely."""
    norm = unicodedata.normalize("NFKC", raw_text).strip()
    if _HAS_ERA_OR_YEAR_RE.search(norm) or _STRICT_ISO_DATE_RE.search(norm):
        return parse_wareki_date_strict(norm, context=context)
    m_md = _STRICT_MD_RE.fullmatch(norm)
    if not m_md:
        return parse_wareki_date_strict(norm, default_year=order_d.year, context=context)
    month, day = int(m_md.group(1)), int(m_md.group(2))
    target_year = order_d.year + 1 if (month, day) < (order_d.month, order_d.day) else order_d.year
    try:
        return date(target_year, month, day)
    except ValueError as exc:
        raise ExcelFormatError(
            f"Invalid month/day delivery date {raw_text!r} for year {target_year} ({context}): "
            f"{exc}"
        ) from exc


def _parse_po_date_pair_from_header(
    header: str, *, default_year: int, context: str
) -> tuple[date, date | None]:
    norm = unicodedata.normalize("NFKC", header)
    m_ord = re.search(r"発注日\s*([0-9]{1,4}[/.年][0-9]{1,2}(?:[/.月][0-9]{1,2})?)", norm)
    if not m_ord:
        raise ExcelFormatError(f"Cannot find 発注日 in PO header {header!r} ({context}).")
    order_d = parse_wareki_date_strict(
        m_ord.group(1), default_year=default_year, context=f"{context}:order_date"
    )
    m_del = re.search(r"納品希望\s*([0-9]{1,4}[/.年][0-9]{1,2}(?:[/.月][0-9]{1,2})?)", norm)
    deliv_d: date | None = None
    if m_del:
        deliv_d = _resolve_po_delivery_date(
            m_del.group(1), order_d, context=f"{context}:delivery_date"
        )
    return order_d, deliv_d


def _parse_naha_po_header(header: str, *, context: str) -> tuple[str, date, date | None]:
    norm = unicodedata.normalize("NFKC", header).strip()
    m = _NAHA_PO_HEADER_RE.match(norm)
    if not m:
        raise ExcelFormatError(f"Unexpected Naha PO header {header!r} ({context}).")
    po_num = m.group(1).strip()
    order_d = parse_wareki_date_strict(m.group(2), context=f"{context}:order_date")
    deliv_d: date | None = None
    if m.group(3):
        deliv_d = _resolve_po_delivery_date(
            m.group(3), order_d, context=f"{context}:delivery_date"
        )
    return po_num, order_d, deliv_d


def _extract_store_id_from_dir(store_dir: Path) -> str:
    m = _STORE_ID_IN_TEXT_RE.search(store_dir.name)
    if not m:
        raise ExcelFormatError(f"Cannot infer store_id from directory name {store_dir.name!r}.")
    return m.group(1)


def _extract_raw_po_lines(
    purchase_orders_root: Path,
    *,
    default_year: int = 2026,
    strict: bool = True,
) -> list[dict[str, Any]]:
    root = Path(purchase_orders_root)
    if not root.exists():
        raise ExcelFormatError(f"Purchase orders directory does not exist: {root}")

    rows: list[dict[str, Any]] = []
    for store_dir in sorted(root.iterdir()):
        if store_dir.name.startswith("."):
            continue
        if not store_dir.is_dir():
            if strict:
                raise ExcelFormatError(
                    f"Unexpected file at purchase orders root: {store_dir.name}"
                )
            continue
        store_id = _extract_store_id_from_dir(store_dir)
        po_files = _check_store_dir_files(store_dir, expected_suffix=".xlsx", strict=strict)

        for path in po_files:
            wb = load_workbook(path, data_only=True)
            try:
                for sheet_name in wb.sheetnames:
                    ws = wb[sheet_name]
                    r2_f = unicodedata.normalize("NFKC", str(ws.cell(2, 6).value or ""))
                    r4_a = unicodedata.normalize("NFKC", str(ws.cell(4, 1).value or "")).strip()
                    r5_a = unicodedata.normalize("NFKC", str(ws.cell(5, 1).value or "")).strip()
                    r5_c = unicodedata.normalize("NFKC", str(ws.cell(5, 3).value or "")).strip()
                    r9_b = unicodedata.normalize("NFKC", str(ws.cell(9, 2).value or "")).strip()

                    source_ref = (
                        f"{path.name}#{sheet_name}" if len(wb.sheetnames) > 1 else path.name
                    )

                    if "HQ-PO" in r2_f or r9_b == "品目コード":
                        # Layout 1: HQ-PO v2 (S03, S08, S11, S15)
                        po_num = str(ws.cell(3, 2).value or path.stem).strip()
                        order_d = parse_wareki_date_strict(
                            ws.cell(4, 2).value, context=f"{source_ref}:B4"
                        )
                        deliv_raw = ws.cell(7, 2).value
                        deliv_d = (
                            parse_wareki_date_strict(deliv_raw, context=f"{source_ref}:B7")
                            if deliv_raw is not None
                            else None
                        )
                        line_seq = 0
                        for r in range(10, ws.max_row + 1):
                            raw_code = ws.cell(r, 2).value
                            raw_name = ws.cell(r, 3).value
                            if raw_name is None and raw_code is None:
                                continue
                            line_seq += 1
                            qty = _require_numeric(
                                ws.cell(r, 5).value, context=f"{source_ref}:E{r}"
                            )
                            raw_unit = ws.cell(r, 6).value
                            unit_norm = normalize_po_unit(
                                str(raw_unit) if raw_unit is not None else None,
                                strict=strict,
                                context=f"{source_ref}:F{r}",
                            )
                            note = ws.cell(r, 7).value
                            rows.append(
                                {
                                    "po_line_id": f"{store_id}_{po_num}_{line_seq:03d}",
                                    "po_number": po_num,
                                    "store_id": store_id,
                                    "order_date": order_d.isoformat(),
                                    "requested_delivery_date": deliv_d.isoformat()
                                    if deliv_d
                                    else None,
                                    "po_format_id": "hq_po_v2",
                                    "source_file": path.name,
                                    "source_sheet": sheet_name,
                                    "line_no": line_seq,
                                    "raw_item_code": str(raw_code).strip()
                                    if raw_code is not None and str(raw_code).strip()
                                    else None,
                                    "raw_item_name": str(raw_name).strip()
                                    if raw_name is not None
                                    else "",
                                    "quantity": qty,
                                    "raw_unit": str(raw_unit).strip()
                                    if raw_unit is not None
                                    else None,
                                    "unit_normalized": unit_norm,
                                    "note": str(note).strip() if note is not None else None,
                                }
                            )
                    elif r5_a == "ドリンク資材" and r5_c == "食材・その他":
                        # Layout 2: S04 2-column parallel multi-sheet layout
                        title = unicodedata.normalize("NFKC", str(ws.cell(1, 1).value or ""))
                        m_po = re.search(r"\(([^)]+)\)", title)
                        po_num = m_po.group(1).strip() if m_po else f"{store_id}-{sheet_name}"
                        order_d = parse_wareki_date_strict(
                            ws.cell(2, 2).value, context=f"{source_ref}:B2"
                        )
                        deliv_raw = ws.cell(3, 2).value
                        deliv_d = (
                            parse_wareki_date_strict(deliv_raw, context=f"{source_ref}:B3")
                            if deliv_raw is not None
                            else None
                        )
                        order_ymd = order_d.strftime("%Y%m%d")
                        file_tag = path.stem
                        line_seq = 0
                        for r in range(6, ws.max_row + 1):
                            l_name = ws.cell(r, 1).value
                            l_val = ws.cell(r, 2).value
                            if l_name is not None and str(l_name).strip():
                                line_seq += 1
                                qty, raw_unit, unit_norm = _parse_embedded_qty_unit(
                                    l_val, context=f"{source_ref}:B{r}"
                                )
                                line_id = (
                                    f"{store_id}_{file_tag}_{order_ymd}_{sheet_name}_"
                                    f"{line_seq:03d}"
                                )
                                rows.append(
                                    {
                                        "po_line_id": line_id,
                                        "po_number": po_num,
                                        "store_id": store_id,
                                        "order_date": order_d.isoformat(),
                                        "requested_delivery_date": deliv_d.isoformat()
                                        if deliv_d
                                        else None,
                                        "po_format_id": "s04_parallel_multisheet",
                                        "source_file": path.name,
                                        "source_sheet": sheet_name,
                                        "line_no": line_seq,
                                        "raw_item_code": None,
                                        "raw_item_name": str(l_name).strip(),
                                        "quantity": qty,
                                        "raw_unit": raw_unit,
                                        "unit_normalized": unit_norm,
                                        "note": None,
                                    }
                                )
                            r_name = ws.cell(r, 3).value
                            r_qty = ws.cell(r, 4).value
                            r_unit = ws.cell(r, 5).value
                            if r_name is not None and str(r_name).strip():
                                line_seq += 1
                                qty = _require_numeric(r_qty, context=f"{source_ref}:D{r}")
                                unit_norm = normalize_po_unit(
                                    str(r_unit) if r_unit is not None else None,
                                    strict=strict,
                                    context=f"{source_ref}:E{r}",
                                )
                                line_id = (
                                    f"{store_id}_{file_tag}_{order_ymd}_{sheet_name}_"
                                    f"{line_seq:03d}"
                                )
                                rows.append(
                                    {
                                        "po_line_id": line_id,
                                        "po_number": po_num,
                                        "store_id": store_id,
                                        "order_date": order_d.isoformat(),
                                        "requested_delivery_date": deliv_d.isoformat()
                                        if deliv_d
                                        else None,
                                        "po_format_id": "s04_parallel_multisheet",
                                        "source_file": path.name,
                                        "source_sheet": sheet_name,
                                        "line_no": line_seq,
                                        "raw_item_code": None,
                                        "raw_item_name": str(r_name).strip(),
                                        "quantity": qty,
                                        "raw_unit": str(r_unit).strip()
                                        if r_unit is not None
                                        else None,
                                        "unit_normalized": unit_norm,
                                        "note": None,
                                    }
                                )
                    elif r4_a == "品名":
                        # Layout 3: S01 / S10 simple table with embedded qty+unit
                        header_r2 = str(ws.cell(2, 1).value or "")
                        order_d, deliv_d = _parse_po_date_pair_from_header(
                            header_r2, default_year=default_year, context=f"{source_ref}:A2"
                        )
                        po_num = path.stem
                        line_seq = 0
                        for r in range(5, ws.max_row + 1):
                            raw_name = ws.cell(r, 1).value
                            if raw_name is None or not str(raw_name).strip():
                                continue
                            line_seq += 1
                            qty, raw_unit, unit_norm = _parse_embedded_qty_unit(
                                ws.cell(r, 2).value, context=f"{source_ref}:B{r}"
                            )
                            note = ws.cell(r, 3).value
                            line_id = f"{store_id}_{po_num}_{line_seq:03d}"
                            rows.append(
                                {
                                    "po_line_id": line_id,
                                    "po_number": po_num,
                                    "store_id": store_id,
                                    "order_date": order_d.isoformat(),
                                    "requested_delivery_date": deliv_d.isoformat()
                                    if deliv_d
                                    else None,
                                    "po_format_id": "simple_embedded_unit",
                                    "source_file": path.name,
                                    "source_sheet": sheet_name,
                                    "line_no": line_seq,
                                    "raw_item_code": None,
                                    "raw_item_name": str(raw_name).strip(),
                                    "quantity": qty,
                                    "raw_unit": raw_unit,
                                    "unit_normalized": unit_norm,
                                    "note": str(note).strip() if note is not None else None,
                                }
                            )
                    elif r4_a.lower() == "item":
                        # Layout 4: S16 English header with fullwidth digits
                        header_r2 = str(ws.cell(2, 1).value or "")
                        po_num, order_d, deliv_d = _parse_naha_po_header(
                            header_r2, context=f"{source_ref}:A2"
                        )
                        line_seq = 0
                        for r in range(5, ws.max_row + 1):
                            raw_name = ws.cell(r, 1).value
                            if raw_name is None or not str(raw_name).strip():
                                continue
                            line_seq += 1
                            qty = _require_numeric(
                                ws.cell(r, 2).value, context=f"{source_ref}:B{r}"
                            )
                            raw_unit = ws.cell(r, 3).value
                            unit_norm = normalize_po_unit(
                                str(raw_unit) if raw_unit is not None else None,
                                strict=strict,
                                context=f"{source_ref}:C{r}",
                            )
                            rows.append(
                                {
                                    "po_line_id": f"{store_id}_{po_num}_{line_seq:03d}",
                                    "po_number": po_num,
                                    "store_id": store_id,
                                    "order_date": order_d.isoformat(),
                                    "requested_delivery_date": deliv_d.isoformat()
                                    if deliv_d
                                    else None,
                                    "po_format_id": "naha_english_header",
                                    "source_file": path.name,
                                    "source_sheet": sheet_name,
                                    "line_no": line_seq,
                                    "raw_item_code": None,
                                    "raw_item_name": str(raw_name).strip(),
                                    "quantity": qty,
                                    "raw_unit": str(raw_unit).strip()
                                    if raw_unit is not None
                                    else None,
                                    "unit_normalized": unit_norm,
                                    "note": None,
                                }
                            )
                    elif strict:
                        raise ExcelFormatError(
                            f"Unknown purchase order sheet layout in {source_ref}."
                        )
            finally:
                wb.close()
    return rows


def parse_and_normalize_purchase_orders(
    purchase_orders_root: Path,
    supply_items_df: pd.DataFrame,
    *,
    default_year: int = 2026,
    strict: bool = True,
) -> pd.DataFrame:
    """Parse all purchase order Excel files and deterministically match against supply_items.

    Unresolved item names are never dropped; they are preserved with
    `match_status='unmatched'` and `matched_item_code=NA`.
    """
    raw_lines = _extract_raw_po_lines(
        purchase_orders_root, default_year=default_year, strict=strict
    )
    master_by_code: dict[str, dict[str, Any]] = {}
    master_by_canon_name: dict[str, str] = {}
    for rec in supply_items_df.to_dict(orient="records"):
        code = str(rec["item_code"]).strip()
        master_by_code[code] = rec
        master_by_canon_name[canonicalize_supply_item_name(str(rec["item_name"]))] = code

    enriched: list[dict[str, Any]] = []
    for line in raw_lines:
        raw_code = line["raw_item_code"]
        raw_name = line["raw_item_name"]
        canon = canonicalize_supply_item_name(raw_name)

        name_matched_code: str | None = None
        name_method: str | None = None
        if canon in master_by_canon_name:
            name_matched_code = master_by_canon_name[canon]
            name_method = "master_name_exact"
        elif canon in SUPPLY_ITEM_ALIAS_MAP and SUPPLY_ITEM_ALIAS_MAP[canon] in master_by_code:
            name_matched_code = SUPPLY_ITEM_ALIAS_MAP[canon]
            name_method = "alias_dict"

        matched_code: str | None = None
        match_status = "unmatched"
        match_method = "unmatched"
        if raw_code is not None and raw_code in master_by_code:
            if name_matched_code is not None and name_matched_code != raw_code:
                matched_code = None
                match_status = "conflict"
                match_method = "code_name_conflict"
            else:
                matched_code = raw_code
                match_status = "matched"
                match_method = "item_code_exact"
        elif name_matched_code is not None and name_method is not None:
            matched_code = name_matched_code
            match_status = "matched"
            match_method = name_method

        unit_conversion_status = "unresolved"
        if matched_code is not None:
            m_rec = master_by_code[matched_code]
            matched_name = str(m_rec["item_name"])
            base_unit = str(m_rec["unit"])
            base_unit_norm = normalize_po_unit(base_unit, strict=False)
            case_qty = float(m_rec["case_quantity"])
            unit_price = float(m_rec["unit_price"])
            if line["unit_normalized"] == "case":
                qty_base: float | None = line["quantity"] * case_qty
                est_amount: float | None = round(qty_base * unit_price, 2)
                unit_conversion_status = "case_converted"
            elif line["unit_normalized"] == base_unit_norm:
                qty_base = line["quantity"]
                est_amount = round(qty_base * unit_price, 2)
                unit_conversion_status = "base_unit_exact"
            else:
                qty_base = None
                est_amount = None
                unit_conversion_status = "unit_mismatch"
        else:
            matched_name = None
            base_unit = None
            qty_base = None
            est_amount = None

        enriched.append(
            {
                **line,
                "canonical_item_name": canon,
                "matched_item_code": matched_code,
                "matched_item_name": matched_name,
                "match_status": match_status,
                "match_method": match_method,
                "base_unit": base_unit,
                "unit_conversion_status": unit_conversion_status,
                "quantity_in_base_unit": qty_base,
                "estimated_amount_jpy": est_amount,
            }
        )

    cols = [
        "po_line_id",
        "po_number",
        "store_id",
        "order_date",
        "requested_delivery_date",
        "po_format_id",
        "source_file",
        "source_sheet",
        "line_no",
        "raw_item_code",
        "raw_item_name",
        "canonical_item_name",
        "matched_item_code",
        "matched_item_name",
        "match_status",
        "match_method",
        "quantity",
        "raw_unit",
        "unit_normalized",
        "base_unit",
        "unit_conversion_status",
        "quantity_in_base_unit",
        "estimated_amount_jpy",
        "note",
    ]
    df = pd.DataFrame(enriched, columns=cols) if enriched else pd.DataFrame(columns=cols)
    str_cols = [
        "po_line_id",
        "po_number",
        "store_id",
        "order_date",
        "requested_delivery_date",
        "po_format_id",
        "source_file",
        "source_sheet",
        "raw_item_code",
        "raw_item_name",
        "canonical_item_name",
        "matched_item_code",
        "matched_item_name",
        "match_status",
        "match_method",
        "raw_unit",
        "unit_normalized",
        "base_unit",
        "unit_conversion_status",
        "note",
    ]
    for c in str_cols:
        df[c] = df[c].astype("string")
    df["line_no"] = pd.to_numeric(df["line_no"], errors="coerce").astype("Int64")
    for c in ("quantity", "quantity_in_base_unit", "estimated_amount_jpy"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Float64")
    return df.sort_values(["store_id", "order_date", "po_line_id"]).reset_index(drop=True)


def summarize_purchase_orders(po_df: pd.DataFrame) -> dict[str, Any]:
    """Compute deterministic resolution metrics for normalized purchase orders."""
    total_lines = int(len(po_df))
    matched_lines = int((po_df["match_status"] == "matched").sum()) if total_lines else 0
    conflict_lines = int((po_df["match_status"] == "conflict").sum()) if total_lines else 0
    unit_mismatch_lines = (
        int((po_df["unit_conversion_status"] == "unit_mismatch").sum())
        if total_lines and "unit_conversion_status" in po_df.columns
        else 0
    )
    unmatched_df = po_df[po_df["match_status"] == "unmatched"] if total_lines else po_df
    hq_blank_resolved = (
        int(
            (
                (po_df["po_format_id"] == "hq_po_v2")
                & po_df["raw_item_code"].isna()
                & (po_df["match_status"] == "matched")
            ).sum()
        )
        if total_lines
        else 0
    )
    return {
        "total_files": int(po_df[["store_id", "source_file"]].drop_duplicates().shape[0])
        if total_lines
        else 0,
        "total_lines": total_lines,
        "unique_raw_item_names": int(po_df["raw_item_name"].nunique()) if total_lines else 0,
        "matched_lines": matched_lines,
        "conflict_lines": conflict_lines,
        "unit_mismatch_lines": unit_mismatch_lines,
        "unmatched_lines": int(len(unmatched_df)),
        "match_rate": round(matched_lines / total_lines, 6) if total_lines else 0.0,
        "by_match_method": po_df["match_method"].value_counts().to_dict() if total_lines else {},
        "hq_po_blank_code_resolved": hq_blank_resolved,
        "unmatched_raw_names": sorted(unmatched_df["raw_item_name"].dropna().unique().tolist())
        if len(unmatched_df)
        else [],
    }


def run_excel_pipeline(
    data_root: Path = DEFAULT_DATA_ROOT,
    output_dir: Path = DEFAULT_GOLD_DIR,
) -> dict[str, Any]:
    """Execute full Excel daily report audit and PO normalization, writing validated Parquets."""
    root = Path(data_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    report_stores = pd.read_csv(root / "07_excel_reports/master/report_stores.csv")
    supply_items = pd.read_csv(root / "07_excel_reports/master/supply_items.csv")
    calendar = pd.read_csv(root / "00_common/calendar.csv")
    orders = pd.concat(
        [
            pd.read_csv(p, low_memory=False)
            for p in sorted((root / "01_retail_ec/orders").glob("*.csv"))
        ],
        ignore_index=True,
    )

    raw_daily = parse_daily_reports_detailed(
        root / "07_excel_reports/daily_reports", strict=True
    )
    gold_daily, gold_revisions = audit_and_normalize_daily_reports(
        raw_daily,
        report_stores_df=report_stores,
        calendar_df=calendar,
        pos_orders_df=orders,
    )
    gold_po = parse_and_normalize_purchase_orders(
        root / "07_excel_reports/purchase_orders", supply_items, strict=True
    )

    write_gold_parquet(
        gold_daily,
        out / "gold_daily_store_reports.parquet",
        table_name="gold_daily_store_reports",
        primary_key="daily_report_key",
    )
    write_gold_parquet(
        gold_revisions,
        out / "gold_daily_report_revisions.parquet",
        table_name="gold_daily_report_revisions",
        primary_key="revision_key",
        allow_empty=True,
    )
    write_gold_parquet(
        gold_po,
        out / "gold_purchase_order_lines.parquet",
        table_name="gold_purchase_order_lines",
        primary_key="po_line_id",
    )

    typos = gold_daily[gold_daily["audit_status"] == "breakdown_match_total_cell_typo"]
    missing = gold_daily[gold_daily["audit_status"] == "missing_report"]
    return {
        "daily_reports": {
            "raw_parsed_rows": int(len(raw_daily)),
            "calendar_grid_store_days": int(len(gold_daily)),
            "submitted_store_days": int(
                gold_daily["report_status"].isin(["submitted", "submitted_revised"]).sum()
            ),
            "revised_duplicates_resolved": int(gold_daily["is_duplicate_detected"].sum()),
            "missing_report_store_days": int(len(missing)),
            "missing_store_day_keys": missing["daily_report_key"].tolist(),
            "total_cell_typo_store_days": int(len(typos)),
            "total_cell_typos": typos[
                [
                    "store_id",
                    "report_date",
                    "tax_basis",
                    "sales_jpy_normalized",
                    "breakdown_sum_jpy",
                    "pos_diff_jpy",
                ]
            ].to_dict(orient="records"),
            "audit_status_counts": gold_daily["audit_status"].value_counts().to_dict(),
        },
        "purchase_orders": summarize_purchase_orders(gold_po),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Normalize and audit Contoso Excel reports.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_GOLD_DIR)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    if not args.no_download:
        ensure_dataset()
    summary = run_excel_pipeline(data_root=args.data_root, output_dir=args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
