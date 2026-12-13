"""Unit tests for Excel 8-format normalization helpers and store report parser."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest
from openpyxl import Workbook

from scripts.contoso.excel_parser import (
    normalize_numeric_text,
    normalize_wareki_date,
    parse_store_daily_reports,
)


@pytest.mark.parametrize(
    ("raw", "default_year", "expected"),
    [
        (datetime(2026, 10, 1, 0, 0), None, date(2026, 10, 1)),
        ("2026-10-01", None, date(2026, 10, 1)),
        ("2026/10/1", None, date(2026, 10, 1)),
        ("日付：2026年10月1日（木）　天気：☀ 晴", None, date(2026, 10, 1)),
        ("R8.10.1", None, date(2026, 10, 1)),
        ("Ｒ８．１０．１５", None, date(2026, 10, 15)),
        ("令和8年10月31日", None, date(2026, 10, 31)),
        ("平成31年4月30日", None, date(2019, 4, 30)),
        ("10/1\n(木)", 2026, date(2026, 10, 1)),
        ("", 2026, None),
        (None, 2026, None),
    ],
)
def test_normalize_wareki_date_variants(
    raw: object, default_year: int | None, expected: date | None
) -> None:
    assert normalize_wareki_date(raw, default_year=default_year) == expected


@pytest.mark.parametrize(
    ("raw", "multiplier", "expected"),
    [
        (61661, 1.0, 61661.0),
        ("96,830円", 1.0, 96830.0),
        ("１２，３４５円", 1.0, 12345.0),
        (50.1, 1000.0, 50100.0),
        ("46人", 1.0, 46.0),
        ("-", 1.0, None),
        ("", 1.0, None),
        (None, 1.0, None),
    ],
)
def test_normalize_numeric_text_variants(
    raw: object, multiplier: float, expected: float | None
) -> None:
    res = normalize_numeric_text(raw, unit_multiplier=multiplier)
    if expected is None:
        assert res is None
    else:
        assert res == pytest.approx(expected)


def test_parse_store_daily_reports_handles_nagoya_kyoto_shinjuku_and_naha_sjis(
    tmp_path: Path,
) -> None:
    # S08 Nagoya: English key-value, sales in thousand yen
    s08_dir = tmp_path / "S08_nagoya"
    s08_dir.mkdir()
    wb8 = Workbook()
    ws8 = wb8.active
    ws8.title = "report"
    for row in [
        ("Date", "2026-10-01"),
        ("Store", "名古屋栄店 (S08)"),
        ("Weather", "☀"),
        ("Sales (千円)", 50.1),
        ("Customers", 30),
        ("Memo", "好調"),
    ]:
        ws8.append(list(row))
    wb8.save(s08_dir / "daily_report_S08_2026-10-01.xlsx")

    # S10 Kyoto: Wareki date + excl tax + yen/person suffixes
    s10_dir = tmp_path / "S10_kyoto"
    s10_dir.mkdir()
    wb10 = Workbook()
    ws10 = wb10.active
    ws10["A1"] = "京都四条店　日報"
    ws10["A2"] = "※金額はすべて税抜"
    ws10["A3"], ws10["B3"], ws10["C3"], ws10["D3"] = "日付", "R8.10.1", "天気", "はれ"
    ws10["A5"], ws10["B5"] = "売上", "96,830円"
    ws10["A6"], ws10["B6"] = "客数", "46人"
    ws10["A15"] = "所感テスト"
    wb10.save(s10_dir / "【京都四条店】日報 10.1.xlsx")

    # S04 Shinjuku: Horizontal layout with Wareki title
    s04_dir = tmp_path / "S04_shinjuku"
    s04_dir.mkdir()
    wb4 = Workbook()
    ws4 = wb4.active
    ws4["A1"] = "令和8年10月 新宿店 売上日報"
    ws4["A3"], ws4["B3"], ws4["C3"] = "項目", "1", "2"
    ws4["A5"], ws4["B5"], ws4["C5"] = "天気", "晴", "曇"
    ws4["A6"], ws4["B6"], ws4["C6"] = "売上（円）", 92797, 80126
    ws4["A7"], ws4["B7"], ws4["C7"] = "客数", 49, 44
    ws4["A16"], ws4["B16"] = "備考", "初日コメント"
    wb4.save(s04_dir / "新宿店 売上日報 R8.10.xlsx")

    # S16 Naha: Shift_JIS CSV with quoted comma numbers
    s16_dir = tmp_path / "S16_naha"
    s16_dir.mkdir()
    (s16_dir / "naha_daily_202610.csv").write_bytes(
        '日付,天気,売上,客数,ドリンク,豆,菓子,その他,メモ\n2026/10/1,晴,"46,823",26,"11,102","30,773","4,119",829,暑い日\n'.encode(
            "cp932"
        )
    )

    df = parse_store_daily_reports(tmp_path)
    assert len(df) == 5

    s08 = df[df["store_id"] == "S08"].iloc[0]
    assert s08["report_date"] == "2026-10-01"
    assert s08["sales_jpy_normalized"] == pytest.approx(50100.0)
    assert s08["sales_unit"] == "thousand_jpy"
    assert s08["customer_count"] == 30

    s10 = df[df["store_id"] == "S10"].iloc[0]
    assert s10["report_date"] == "2026-10-01"
    assert s10["sales_jpy_normalized"] == pytest.approx(96830.0)
    assert s10["tax_basis"] == "excl_tax"
    assert s10["customer_count"] == 46
    assert s10["memo"] == "所感テスト"

    s04_days = df[df["store_id"] == "S04"].sort_values("report_date")
    assert list(s04_days["report_date"]) == ["2026-10-01", "2026-10-02"]
    assert list(s04_days["sales_jpy_normalized"]) == [92797.0, 80126.0]

    s16 = df[df["store_id"] == "S16"].iloc[0]
    assert s16["report_date"] == "2026-10-01"
    assert s16["sales_jpy_normalized"] == pytest.approx(46823.0)
    assert s16["memo"] == "暑い日"
