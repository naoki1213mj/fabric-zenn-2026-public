"""Normalization helpers and unified parser for Contoso Coffee's 8 store report formats."""

from __future__ import annotations

import csv
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

_ERA_OFFSET = {
    "令和": 2018,
    "R": 2018,
    "平成": 1988,
    "H": 1988,
    "昭和": 1925,
    "S": 1925,
}

_ISO_DATE_RE = re.compile(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?")
_WAREKI_DATE_RE = re.compile(
    r"(令和|平成|昭和|[RHS])\s*(\d{1,2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?"
)
_WAREKI_YM_RE = re.compile(r"(令和|平成|昭和|[RHS])\s*(\d{1,2})[-/.年](\d{1,2})月?")
_MD_RE = re.compile(r"(\d{1,2})[/月.](\d{1,2})日?")
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def normalize_wareki_date(value: Any, *, default_year: int | None = None) -> date | None:
    """Parse Western, Wareki (Reiwa/Heisei), datetime, or month/day text into a date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        return None

    m = _ISO_DATE_RE.search(text)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    m = _WAREKI_DATE_RE.search(text)
    if m:
        era = m.group(1).upper() if m.group(1).isascii() else m.group(1)
        year = _ERA_OFFSET[era] + int(m.group(2))
        return date(year, int(m.group(3)), int(m.group(4)))

    if default_year is not None:
        m = _MD_RE.search(text)
        if m:
            return date(default_year, int(m.group(1)), int(m.group(2)))

    return None


def _extract_year_month(text: str) -> tuple[int, int] | None:
    norm = unicodedata.normalize("NFKC", str(text))
    m_w = _WAREKI_YM_RE.search(norm)
    if m_w:
        era = m_w.group(1).upper() if m_w.group(1).isascii() else m_w.group(1)
        return _ERA_OFFSET[era] + int(m_w.group(2)), int(m_w.group(3))
    m_y = re.search(r"(\d{4})[-/.年](\d{1,2})月?", norm)
    if m_y:
        return int(m_y.group(1)), int(m_y.group(2))
    return None


def normalize_numeric_text(value: Any, *, unit_multiplier: float = 1.0) -> float | None:
    """Parse int, float, fullwidth digits, commas, and unit-suffixed numbers."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return None
        return float(value) * unit_multiplier

    norm = unicodedata.normalize("NFKC", str(value)).strip()
    if not norm or norm in {"-", "—", "―", "N/A", "なし"}:
        return None
    cleaned = norm.replace(",", "")
    m = _NUM_RE.search(cleaned)
    if not m:
        return None
    return float(m.group(0)) * unit_multiplier


def _parse_s01_sapporo(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            d = normalize_wareki_date(ws["B3"].value)
            weather = ws["F3"].value
            sales = normalize_numeric_text(ws["B12"].value)
            customers = normalize_numeric_text(ws["B14"].value)
            memo = ws["A21"].value
            records.append(
                {
                    "store_id": "S01",
                    "report_date": d.isoformat() if d else None,
                    "weather_text": str(weather).strip() if weather is not None else None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": sales,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(memo).strip() if memo is not None else None,
                    "source_file": path.name,
                    "format_id": "S01_daily_vertical_merged",
                }
            )
        finally:
            wb.close()
    return records


def _parse_s03_shibuya(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            for name in wb.sheetnames:
                ws = wb[name]
                header = str(ws["A2"].value or "")
                d = normalize_wareki_date(header, default_year=2026)
                w_match = re.search(r"天気[：:]\s*([^\u3000\s]+(?:\s+[^\u3000記入]+)?)", header)
                weather = w_match.group(1).strip() if w_match else None
                sales = normalize_numeric_text(ws["E10"].value)
                customers = normalize_numeric_text(ws["F10"].value)
                memo = ws["B12"].value
                records.append(
                    {
                        "store_id": "S03",
                        "report_date": d.isoformat() if d else None,
                        "weather_text": weather,
                        "sales_reported": sales,
                        "sales_unit": "jpy",
                        "tax_basis": "incl_tax",
                        "sales_jpy_normalized": sales,
                        "customer_count": int(customers) if customers is not None else None,
                        "memo": str(memo).strip() if memo is not None else None,
                        "source_file": f"{path.name}#{name}",
                        "format_id": "S03_monthly_multisheet_timeband",
                    }
                )
        finally:
            wb.close()
    return records


def _parse_s04_shinjuku(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            ym = _extract_year_month(str(ws["A1"].value or path.name))
            year, month = ym if ym else (2026, 10)
            for col in range(2, ws.max_column + 1):
                day_val = normalize_numeric_text(ws.cell(3, col).value)
                if day_val is None:
                    continue
                day_int = int(day_val)
                if not (1 <= day_int <= 31):
                    continue
                d = date(year, month, day_int)
                weather = ws.cell(5, col).value
                sales = normalize_numeric_text(ws.cell(6, col).value)
                customers = normalize_numeric_text(ws.cell(7, col).value)
                memo = ws.cell(16, col).value
                records.append(
                    {
                        "store_id": "S04",
                        "report_date": d.isoformat(),
                        "weather_text": str(weather).strip() if weather is not None else None,
                        "sales_reported": sales,
                        "sales_unit": "jpy",
                        "tax_basis": "incl_tax",
                        "sales_jpy_normalized": sales,
                        "customer_count": int(customers) if customers is not None else None,
                        "memo": str(memo).strip() if memo is not None else None,
                        "source_file": path.name,
                        "format_id": "S04_monthly_horizontal_wareki",
                    }
                )
        finally:
            wb.close()
    return records


def _parse_s08_nagoya(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            kv: dict[str, Any] = {}
            for row in ws.iter_rows(min_row=1, max_row=25, max_col=2, values_only=True):
                if row[0] is not None:
                    kv[str(row[0]).strip()] = row[1]
            d = normalize_wareki_date(kv.get("Date"))
            weather = kv.get("Weather")
            sales_raw = normalize_numeric_text(kv.get("Sales (千円)"))
            sales_norm = round(sales_raw * 1000.0, 2) if sales_raw is not None else None
            customers = normalize_numeric_text(kv.get("Customers"))
            memo = kv.get("Memo")
            records.append(
                {
                    "store_id": "S08",
                    "report_date": d.isoformat() if d else None,
                    "weather_text": str(weather).strip() if weather is not None else None,
                    "sales_reported": sales_raw,
                    "sales_unit": "thousand_jpy",
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": sales_norm,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(memo).strip() if memo is not None else None,
                    "source_file": path.name,
                    "format_id": "S08_daily_english_thousand_jpy",
                }
            )
        finally:
            wb.close()
    return records


def _parse_s10_kyoto(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            d = normalize_wareki_date(ws["B3"].value)
            weather = ws["D3"].value
            sales = normalize_numeric_text(ws["B5"].value)
            customers = normalize_numeric_text(ws["B6"].value)
            memo = ws["A15"].value
            records.append(
                {
                    "store_id": "S10",
                    "report_date": d.isoformat() if d else None,
                    "weather_text": str(weather).strip() if weather is not None else None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": "excl_tax",
                    "sales_jpy_normalized": sales,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(memo).strip() if memo is not None else None,
                    "source_file": path.name,
                    "format_id": "S10_daily_wareki_excl_tax",
                }
            )
        finally:
            wb.close()
    return records


def _parse_s11_umeda(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            r = 3
            while r <= ws.max_row:
                date_cell = ws.cell(r, 1).value
                label_cell = ws.cell(r, 2).value
                if date_cell is not None and str(label_cell or "").strip() == "売上":
                    d = normalize_wareki_date(date_cell, default_year=2026)
                    sales = normalize_numeric_text(ws.cell(r, 3).value)
                    memo = ws.cell(r, 4).value
                    customers = normalize_numeric_text(ws.cell(r + 1, 3).value)
                    weather = ws.cell(r + 5, 3).value
                    records.append(
                        {
                            "store_id": "S11",
                            "report_date": d.isoformat() if d else None,
                            "weather_text": str(weather).strip() if weather is not None else None,
                            "sales_reported": sales,
                            "sales_unit": "jpy",
                            "tax_basis": "incl_tax",
                            "sales_jpy_normalized": sales,
                            "customer_count": int(customers) if customers is not None else None,
                            "memo": str(memo).strip() if memo is not None else None,
                            "source_file": path.name,
                            "format_id": "S11_weekly_stacked_blocks",
                        }
                    )
                    r += 7
                else:
                    r += 1
        finally:
            wb.close()
    return records


def _parse_s15_fukuoka(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.xlsx")):
        wb = load_workbook(path, data_only=True)
        try:
            ws = wb[wb.sheetnames[0]]
            d = normalize_wareki_date(ws["A5"].value)
            weather = ws["A11"].value
            sales = normalize_numeric_text(ws["B11"].value)
            customers = normalize_numeric_text(ws["C11"].value)
            memo = ws["A14"].value
            records.append(
                {
                    "store_id": "S15",
                    "report_date": d.isoformat() if d else None,
                    "weather_text": str(weather).strip() if weather is not None else None,
                    "sales_reported": sales,
                    "sales_unit": "jpy",
                    "tax_basis": "incl_tax",
                    "sales_jpy_normalized": sales,
                    "customer_count": int(customers) if customers is not None else None,
                    "memo": str(memo).strip() if memo is not None else None,
                    "source_file": path.name,
                    "format_id": "S15_daily_stamp_horizontal",
                }
            )
        finally:
            wb.close()
    return records


def _parse_s16_naha(store_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(store_dir.glob("*.csv")):
        with path.open("r", encoding="cp932", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                d = normalize_wareki_date(row.get("日付"))
                sales = normalize_numeric_text(row.get("売上"))
                customers = normalize_numeric_text(row.get("客数"))
                memo = row.get("メモ")
                records.append(
                    {
                        "store_id": "S16",
                        "report_date": d.isoformat() if d else None,
                        "weather_text": (row.get("天気") or "").strip() or None,
                        "sales_reported": sales,
                        "sales_unit": "jpy",
                        "tax_basis": "incl_tax",
                        "sales_jpy_normalized": sales,
                        "customer_count": int(customers) if customers is not None else None,
                        "memo": memo.strip() if memo else None,
                        "source_file": path.name,
                        "format_id": "S16_monthly_cp932_csv",
                    }
                )
    return records


_STORE_PARSERS = {
    "S01_sapporo": _parse_s01_sapporo,
    "S03_shibuya": _parse_s03_shibuya,
    "S04_shinjuku": _parse_s04_shinjuku,
    "S08_nagoya": _parse_s08_nagoya,
    "S10_kyoto": _parse_s10_kyoto,
    "S11_umeda": _parse_s11_umeda,
    "S15_fukuoka": _parse_s15_fukuoka,
    "S16_naha": _parse_s16_naha,
}


def parse_store_daily_reports(daily_reports_root: Path) -> pd.DataFrame:
    """Parse all 8 store daily report formats into a single normalized DataFrame."""
    root = Path(daily_reports_root)
    rows: list[dict[str, Any]] = []
    for folder_name, parser in _STORE_PARSERS.items():
        store_dir = root / folder_name
        if store_dir.exists():
            rows.extend(parser(store_dir))

    columns = [
        "store_id",
        "report_date",
        "weather_text",
        "sales_reported",
        "sales_unit",
        "tax_basis",
        "sales_jpy_normalized",
        "customer_count",
        "memo",
        "source_file",
        "format_id",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["store_id", "report_date", "source_file"])
        .reset_index(drop=True)
    )
