"""Unit tests for Excel 8-format two-stage audit and 121 purchase order normalizer (RF-1)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from scripts.pipeline.excel_normalizer import (
    ExcelFormatError,
    audit_and_normalize_daily_reports,
    canonicalize_supply_item_name,
    normalize_po_unit,
    parse_and_normalize_purchase_orders,
    parse_daily_reports_detailed,
    parse_wareki_date_strict,
    summarize_purchase_orders,
)
from scripts.pipeline.gold_schema import validate_gold_parquet, write_gold_parquet


@pytest.mark.parametrize(
    ("raw", "default_year", "expected"),
    [
        (datetime(2026, 10, 1, 0, 0), None, date(2026, 10, 1)),
        ("2026-10-01", None, date(2026, 10, 1)),
        ("2026/10/1", None, date(2026, 10, 1)),
        ("R8.10.1", None, date(2026, 10, 1)),
        ("Ｒ８．１０．１５", None, date(2026, 10, 15)),
        ("令和8年10月31日", None, date(2026, 10, 31)),
        ("令和元年5月1日", None, date(2019, 5, 1)),
        ("平成31年4月30日", None, date(2019, 4, 30)),
        ("10/1\n(木)", 2026, date(2026, 10, 1)),
    ],
)
def test_parse_wareki_date_strict_valid(
    raw: object, default_year: int | None, expected: date
) -> None:
    assert parse_wareki_date_strict(raw, default_year=default_year) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "令和8年2月30日",
        "R8.02.30",
        "令和0年10月1日",
        "令和-1年10月1日",
        "R-1.10.1",
        "令和1年4月30日",
        "平成32年1月1日",
        "明治10年1月1日",
        "日付不明",
        "",
        None,
    ],
)
def test_parse_wareki_date_strict_invalid_raises(raw: object) -> None:
    with pytest.raises(ExcelFormatError):
        parse_wareki_date_strict(raw, default_year=2026)


def test_parse_daily_reports_detailed_rejects_unknown_folder_missing_unit_and_bad_wareki(
    tmp_path: Path,
) -> None:
    # 1. Unknown store folder -> explicit error, not silently skipped
    unk_dir = tmp_path / "case_unknown"
    (unk_dir / "S99_mystery").mkdir(parents=True)
    wb = Workbook()
    wb.save(unk_dir / "S99_mystery" / "report.xlsx")
    with pytest.raises(ExcelFormatError, match="S99_mystery"):
        parse_daily_reports_detailed(unk_dir, strict=True)

    # 2. S08 missing unit notation "(千円)" on Sales row -> explicit error
    s08_dir = tmp_path / "case_missing_unit" / "S08_nagoya"
    s08_dir.mkdir(parents=True)
    wb8 = Workbook()
    ws8 = wb8.active
    for row in [
        ("Date", "2026-10-01"),
        ("Store", "名古屋栄店 (S08)"),
        ("Weather", "☀"),
        ("Sales", 50.1),  # missing "(千円)" unit label!
        ("Customers", 30),
    ]:
        ws8.append(list(row))
    wb8.save(s08_dir / "daily_report_S08_2026-10-01.xlsx")
    with pytest.raises(ExcelFormatError, match="unit"):
        parse_daily_reports_detailed(tmp_path / "case_missing_unit", strict=True)

    # 3. S10 invalid Wareki date -> explicit error
    s10_dir = tmp_path / "case_bad_wareki" / "S10_kyoto"
    s10_dir.mkdir(parents=True)
    wb10 = Workbook()
    ws10 = wb10.active
    ws10["A1"] = "京都四条店　日報"
    ws10["A2"] = "※金額はすべて税抜"
    ws10["A3"], ws10["B3"], ws10["C3"], ws10["D3"] = "日付", "R8.02.30", "天気", "はれ"
    ws10["A5"], ws10["B5"] = "売上", "96,830円"
    ws10["A6"], ws10["B6"] = "客数", "46人"
    wb10.save(s10_dir / "【京都四条店】日報 2.30.xlsx")
    with pytest.raises(ExcelFormatError):
        parse_daily_reports_detailed(tmp_path / "case_bad_wareki", strict=True)

    # 4. S10 missing tax basis note -> explicit error
    s10_notax = tmp_path / "case_missing_tax" / "S10_kyoto"
    s10_notax.mkdir(parents=True)
    wb10b = Workbook()
    ws10b = wb10b.active
    ws10b["A1"] = "京都四条店　日報"
    ws10b["A2"] = ""
    ws10b["A3"], ws10b["B3"] = "日付", "R8.10.1"
    ws10b["A5"], ws10b["B5"] = "売上", "95,930円"
    wb10b.save(s10_notax / "【京都四条店】日報 10.1.xlsx")
    with pytest.raises(ExcelFormatError, match="tax"):
        parse_daily_reports_detailed(tmp_path / "case_missing_tax", strict=True)

    # 5. Malformed numeric token "12x34" must raise instead of parsing 12
    s10_badnum = tmp_path / "case_bad_num" / "S10_kyoto"
    s10_badnum.mkdir(parents=True)
    wb10c = Workbook()
    ws10c = wb10c.active
    ws10c["A2"] = "※金額はすべて税抜"
    ws10c["A3"], ws10c["B3"] = "日付", "R8.10.1"
    ws10c["A5"], ws10c["B5"] = "売上", "12x34円"
    ws10c["A9"], ws10c["B9"] = "ドリンク", "10円"
    ws10c["A10"], ws10c["B10"] = "豆・ドリップ", "1円"
    ws10c["A11"], ws10c["B11"] = "焼き菓子", "1円"
    ws10c["A12"], ws10c["B12"] = "物販・その他", "0円"
    wb10c.save(s10_badnum / "【京都四条店】日報 10.1.xlsx")
    with pytest.raises(ExcelFormatError, match="Malformed numeric"):
        parse_daily_reports_detailed(tmp_path / "case_bad_num", strict=True)

    # 6. Unexpected file extension inside known store folder -> explicit error
    bad_ext_dir = tmp_path / "case_bad_ext" / "S01_sapporo"
    bad_ext_dir.mkdir(parents=True)
    (bad_ext_dir / "unexpected.txt").write_text("oops", encoding="utf-8")
    with pytest.raises(ExcelFormatError, match="Unexpected entry"):
        parse_daily_reports_detailed(tmp_path / "case_bad_ext", strict=True)

    # 7. S08 missing breakdown unit labels -> explicit error
    s08_missing_bd = tmp_path / "case_s08_bd" / "S08_nagoya"
    s08_missing_bd.mkdir(parents=True)
    wb8b = Workbook()
    ws8b = wb8b.active
    for row in [("Date", "2026-10-01"), ("Sales (千円)", 50.1), ("Drink", 13.8)]:
        ws8b.append(list(row))
    wb8b.save(s08_missing_bd / "daily_report_S08_2026-10-01.xlsx")
    with pytest.raises(ExcelFormatError, match="breakdown"):
        parse_daily_reports_detailed(tmp_path / "case_s08_bd", strict=True)

    # 8. S11 weekly workbook with zero recognizable blocks -> explicit error
    s11_empty = tmp_path / "case_s11_empty" / "S11_umeda"
    s11_empty.mkdir(parents=True)
    wb11b = Workbook()
    wb11b.active["A1"] = "無関係シート"
    wb11b.save(s11_empty / "empty.xlsx")
    with pytest.raises(ExcelFormatError, match="No weekly report blocks"):
        parse_daily_reports_detailed(tmp_path / "case_s11_empty", strict=True)


def _build_synthetic_8_store_reports(root: Path) -> None:
    # S01 Sapporo: exact match on 2026-10-01
    d1 = root / "S01_sapporo"
    d1.mkdir(parents=True)
    wb1 = Workbook()
    ws1 = wb1.active
    ws1["B3"], ws1["F3"] = datetime(2026, 10, 1), "雨"
    ws1["B8"], ws1["B9"], ws1["B10"], ws1["B11"] = 13265, 44802, 2860, 734
    ws1["B12"], ws1["B14"], ws1["A21"] = 61661, 29, "通常営業"
    wb1.save(d1 / "日報_札幌大通店_20261001.xlsx")

    # S03 Shibuya: multi-sheet timeband matrix
    d3 = root / "S03_shibuya"
    d3.mkdir(parents=True)
    wb3 = Workbook()
    ws3 = wb3.active
    ws3.title = "10月1日"
    ws3["A2"] = "日付：2026年10月1日（木）　天気：☀ 晴　記入：橋本"
    ws3["E6"], ws3["E7"], ws3["E8"], ws3["E9"] = 9557, 51066, 26612, 17710
    ws3["B10"], ws3["C10"], ws3["D10"], ws3["E10"], ws3["F10"] = 14344, 24048, 66553, 104945, 61
    ws3["B12"] = "暑い一日"
    wb3.save(d3 / "【渋谷店】日報_2026年10月.xlsx")

    # S04 Shinjuku: horizontal Wareki
    d4 = root / "S04_shinjuku"
    d4.mkdir(parents=True)
    wb4 = Workbook()
    ws4 = wb4.active
    ws4["A1"] = "令和8年10月 新宿店 売上日報"
    ws4["A3"], ws4["B3"] = "項目", "1"
    ws4["A5"], ws4["B5"] = "天気", "晴"
    ws4["A6"], ws4["B6"] = "売上（円）", 92797
    ws4["A7"], ws4["B7"] = "客数", 49
    ws4["A9"], ws4["B9"] = "ドリンク", 22398
    ws4["A10"], ws4["B10"] = "豆・ドリップ", 44616
    ws4["A11"], ws4["B11"] = "菓子", 5372
    ws4["A12"], ws4["B12"] = "その他", 20411
    ws4["A16"], ws4["B16"] = "備考", "好調"
    wb4.save(d4 / "新宿店 売上日報 R8.10.xlsx")

    # S08 Nagoya: 10/01 normal rounding (+42 JPY), 10/24 total cell typo (-1,018 JPY vs POS)
    d8 = root / "S08_nagoya"
    d8.mkdir(parents=True)
    for dt_s, tot, dr, bn, sw, ot in [
        ("2026-10-01", 50.1, 13.8, 26.3, 5.5, 4.6),
        ("2026-10-24", 64, 16.4, 25.2, 7.6, 15.9),
    ]:
        wb8 = Workbook()
        ws8 = wb8.active
        for row in [
            ("Date", dt_s),
            ("Store", "名古屋栄店 (S08)"),
            ("Weather", "☀"),
            ("Sales (千円)", tot),
            ("Customers", 30),
            ("Drink (千円)", dr),
            ("Beans/Drip (千円)", bn),
            ("Sweets (千円)", sw),
            ("Others (千円)", ot),
            ("Memo", "メモ"),
        ]:
            ws8.append(list(row))
        wb8.save(d8 / f"daily_report_S08_{dt_s}.xlsx")

    # S10 Kyoto: 10/01 excl_tax total typo (+900 JPY); 10/19 missing report
    d10 = root / "S10_kyoto"
    d10.mkdir(parents=True)
    wb10 = Workbook()
    ws10 = wb10.active
    ws10["A1"] = "京都四条店　日報"
    ws10["A2"] = "※金額はすべて税抜"
    ws10["A3"], ws10["B3"], ws10["C3"], ws10["D3"] = "日付", "R8.10.1", "天気", "はれ"
    ws10["A5"], ws10["B5"] = "売上", "96,830円"
    ws10["A6"], ws10["B6"] = "客数", "46人"
    ws10["A9"], ws10["B9"] = "ドリンク", "22,680円"
    ws10["A10"], ws10["B10"] = "豆・ドリップ", "50,520円"
    ws10["A11"], ws10["B11"] = "焼き菓子", "8,450円"
    ws10["A12"], ws10["B12"] = "物販・その他", "14,280円"
    ws10["A15"] = "所感"
    wb10.save(d10 / "【京都四条店】日報 10.1.xlsx")

    # S11 Umeda: weekly stacked block (only 3 breakdown items, no 'その他')
    d11 = root / "S11_umeda"
    d11.mkdir(parents=True)
    wb11 = Workbook()
    ws11 = wb11.active
    ws11["A1"] = "梅田店　週報（10/1〜10/7）"
    ws11["A3"], ws11["B3"], ws11["C3"], ws11["D3"] = "10/1\n(木)", "売上", 69194, "好調"
    ws11["B4"], ws11["C4"] = "客数", 40
    ws11["B5"], ws11["C5"] = "ドリンク", 20152
    ws11["B6"], ws11["C6"] = "豆・ドリップ", 33084
    ws11["B7"], ws11["C7"] = "焼き菓子", 9680
    ws11["B8"], ws11["C8"] = "天気", "晴れ"
    wb11.save(d11 / "梅田店_週報_1001-1007.xlsx")

    # S15 Fukuoka: 10/10 duplicate (original 84,846 vs revised 74,846); 10/18 missing
    d15 = root / "S15_fukuoka"
    d15.mkdir(parents=True)
    for fname, sales_val in [
        ("福岡天神店_日報_20261010.xlsx", 84846),
        ("福岡天神店_日報_20261010(修正版).xlsx", 74846),
    ]:
        wb15 = Workbook()
        ws15 = wb15.active
        ws15["A5"] = "福岡天神店　日報　2026年10月10日（土）"
        ws15["A11"], ws15["B11"], ws15["C11"] = "曇り", sales_val, 37
        ws15["E11"], ws15["F11"], ws15["G11"], ws15["H11"] = 24415, 27442, 8834, 14155
        ws15["A14"] = "週末混雑"
        wb15.save(d15 / fname)

    # S16 Naha: Shift_JIS CSV
    d16 = root / "S16_naha"
    d16.mkdir(parents=True)
    (d16 / "naha_daily_202610.csv").write_bytes(
        (
            "日付,天気,売上,客数,ドリンク,豆,菓子,その他,メモ\n"
            '2026/10/1,晴,"46,823",26,"11,102","30,773","4,119",829,暑い日\n'
        ).encode("cp932")
    )


def test_audit_daily_reports_revision_priority_typo_audit_and_missing_null(
    tmp_path: Path,
) -> None:
    dr_root = tmp_path / "daily_reports"
    _build_synthetic_8_store_reports(dr_root)

    raw_df = parse_daily_reports_detailed(dr_root, strict=True)
    assert len(raw_df) == 10  # includes both original and revised S15 10/10

    report_stores = pd.DataFrame(
        {"store_id": ["S01", "S03", "S04", "S08", "S10", "S11", "S15", "S16"]}
    )
    calendar = pd.DataFrame(
        {
            "date": ["2026-10-01", "2026-10-10", "2026-10-18", "2026-10-19", "2026-10-24"],
            "year_month": ["2026-10"] * 5,
        }
    )
    pos_orders = pd.DataFrame(
        [
            ("O1", "2026-10-01 10:00:00", "店舗", "S01", "完了", 61661, 56000),
            ("O2", "2026-10-01 10:00:00", "店舗", "S03", "完了", 104945, 95400),
            ("O3", "2026-10-01 10:00:00", "店舗", "S04", "完了", 92797, 84300),
            ("O4", "2026-10-01 10:00:00", "店舗", "S08", "完了", 50058, 45500),
            ("O5", "2026-10-24 10:00:00", "店舗", "S08", "完了", 65018, 59100),
            ("O6", "2026-10-01 10:00:00", "店舗", "S10", "完了", 104500, 95930),
            ("O7", "2026-10-19 10:00:00", "店舗", "S10", "完了", 97391, 88500),
            ("O8", "2026-10-01 10:00:00", "店舗", "S11", "完了", 69194, 62900),
            ("O9", "2026-10-10 10:00:00", "店舗", "S15", "完了", 74846, 68000),
            ("O10", "2026-10-18 10:00:00", "店舗", "S15", "完了", 86783, 78900),
            ("O11", "2026-10-01 10:00:00", "店舗", "S16", "完了", 46823, 42500),
        ],
        columns=[
            "order_id",
            "order_datetime",
            "channel",
            "store_id",
            "order_status",
            "total_incl_tax",
            "subtotal_excl_tax",
        ],
    )

    gold_df, revisions_df = audit_and_normalize_daily_reports(
        raw_df,
        report_stores_df=report_stores,
        calendar_df=calendar,
        pos_orders_df=pos_orders,
        target_year_month="2026-10",
    )
    by_key = gold_df.set_index("daily_report_key")

    # S15 2026-10-10: revised wins over original 84,846
    s15_10 = by_key.loc["S15_2026-10-10"]
    assert s15_10["sales_jpy_normalized"] == pytest.approx(74846.0)
    assert bool(s15_10["is_duplicate_detected"]) is True
    assert s15_10["duplicate_file_count"] == 2
    assert s15_10["report_status"] == "submitted_revised"
    assert s15_10["audit_status"] == "matched_exact"
    assert len(revisions_df) == 2
    rev_orig = revisions_df[revisions_df["source_file"] == "福岡天神店_日報_20261010.xlsx"].iloc[0]
    assert bool(rev_orig["selected_flag"]) is False
    assert rev_orig["audit_status"] == "breakdown_match_total_cell_typo"

    # S08 2026-10-01: rounding within +-100 JPY
    s08_01 = by_key.loc["S08_2026-10-01"]
    assert s08_01["sales_unit"] == "thousand_jpy"
    assert s08_01["audit_status"] == "matched_within_rounding"

    # S08 2026-10-24: -1,018 JPY total cell typo (breakdown matches POS within rounding)
    s08_24 = by_key.loc["S08_2026-10-24"]
    assert s08_24["pos_diff_jpy"] == pytest.approx(-1018.0)
    assert s08_24["audit_status"] == "breakdown_match_total_cell_typo"
    assert s08_24["sales_recommended_jpy"] == pytest.approx(65100.0)

    # S10 2026-10-01: excl_tax +900 JPY total cell typo (breakdown matches POS excl_tax)
    s10_01 = by_key.loc["S10_2026-10-01"]
    assert s10_01["tax_basis"] == "excl_tax"
    assert s10_01["pos_diff_jpy"] == pytest.approx(900.0)
    assert s10_01["audit_status"] == "breakdown_match_total_cell_typo"
    assert s10_01["sales_recommended_jpy"] == pytest.approx(95930.0)

    # S11 2026-10-01: incomplete breakdown (no 'その他') still matches POS directly
    s11_01 = by_key.loc["S11_2026-10-01"]
    assert bool(s11_01["has_complete_breakdown"]) is False
    assert s11_01["audit_status"] == "matched_exact"

    # Missing reports: separated as missing_report, NEVER zero-filled
    for key, expected_pos in [("S10_2026-10-19", 97391.0), ("S15_2026-10-18", 86783.0)]:
        row = by_key.loc[key]
        assert row["report_status"] == "missing_report"
        assert row["audit_status"] == "missing_report"
        assert pd.isna(row["sales_reported"])
        assert pd.isna(row["sales_jpy_normalized"])
        assert pd.isna(row["sales_recommended_jpy"])
        assert row["pos_sales_incl_tax"] == pytest.approx(expected_pos)

    # Verify Gold schema contract on disk
    p_gold = write_gold_parquet(
        gold_df,
        tmp_path / "gold_daily_store_reports.parquet",
        table_name="gold_daily_store_reports",
        primary_key="daily_report_key",
    )
    p_rev = write_gold_parquet(
        revisions_df,
        tmp_path / "gold_daily_report_revisions.parquet",
        table_name="gold_daily_report_revisions",
        primary_key="revision_key",
    )
    validate_gold_parquet(
        p_gold, table_name="gold_daily_store_reports", primary_key="daily_report_key"
    )
    validate_gold_parquet(
        p_rev, table_name="gold_daily_report_revisions", primary_key="revision_key"
    )


def test_parse_purchase_orders_all_four_layouts_and_unmatched_preservation(
    tmp_path: Path,
) -> None:
    assert normalize_po_unit("c/s") == "case"
    assert normalize_po_unit("ケース") == "case"
    assert normalize_po_unit("箱") == "case"
    assert normalize_po_unit("ｃｓ") == "case"
    assert canonicalize_supply_item_name("ﾊｳｽﾌﾞﾚﾝﾄﾞ") == "ハウスブレンド"

    supply_items = pd.DataFrame(
        [
            ("SP001", "コーヒー豆 ハウスブレンド（業務用）", "1kg", "袋", 10, 2400),
            ("SP004", "牛乳", "1L", "本", 12, 230),
            ("SP005", "オーツミルク", "1L", "本", 6, 380),
            ("SP006", "ホットカップ M", "240ml", "個", 1000, 12),
            ("SP012", "紙ストロー", "6mm", "本", 2000, 3),
            ("SP014", "ガムシロップ", "11g", "個", 500, 4),
        ],
        columns=["item_code", "item_name", "spec", "unit", "case_quantity", "unit_price"],
    )

    po_root = tmp_path / "purchase_orders"

    # 1. HQ-PO v2 (S03) with blank item_code row
    d3 = po_root / "S03_shibuya"
    d3.mkdir(parents=True)
    wb3 = Workbook()
    ws3 = wb3.active
    ws3.title = "発注書"
    ws3["A1"] = "発　注　書"
    ws3["F2"] = "様式 HQ-PO v2"
    ws3["A3"], ws3["B3"] = "発注書番号", "PO-S03-20260903"
    ws3["A4"], ws3["B4"] = "発注日", datetime(2026, 9, 3)
    ws3["A5"], ws3["B5"] = "店舗", "渋谷店（S03）"
    ws3["A6"], ws3["B6"] = "発注者", "中川 剛"
    ws3["A7"], ws3["B7"] = "納品希望日", datetime(2026, 9, 5)
    ws3.append([])
    ws3.append(["No", "品目コード", "品名", "規格", "数量", "単位", "備考"])
    ws3.append([1, None, "コーヒー豆 ハウスブレンド（業務用）", "1kg", 1, "袋", None])
    ws3.append([2, "SP004", "牛乳", "1L", 2, "ケース", "至急"])
    wb3.save(d3 / "発注書_S03_20260903.xlsx")

    # 2. S04 2-column parallel multi-sheet layout
    d4 = po_root / "S04_shinjuku"
    d4.mkdir(parents=True)
    wb4 = Workbook()
    ws4 = wb4.active
    ws4.title = "1001"
    ws4["A1"] = "新宿店 発注（新宿-009）"
    ws4["A2"], ws4["B2"] = "発注日", datetime(2026, 10, 1)
    ws4["A3"], ws4["B3"] = "納品日", datetime(2026, 10, 3)
    ws4["A5"], ws4["C5"] = "ドリンク資材", "食材・その他"
    ws4["A6"], ws4["B6"] = "紙コップ M ホット", "1cs"
    ws4["C6"], ws4["D6"], ws4["E6"] = "牛乳(1000ml)", 2, "ケース"
    ws4["A7"], ws4["B7"] = "ｽﾄﾛｰ", "1c/s"
    ws4["C7"], ws4["D7"], ws4["E7"] = "未登録シーズナルボトル", 3, "本"
    wb4.save(d4 / "新宿店_発注_2026年10月.xlsx")

    # 3. S01 embedded qty+unit + halfwidth kana + English + fullwidth digits
    d1 = po_root / "S01_sapporo"
    d1.mkdir(parents=True)
    wb1 = Workbook()
    ws1 = wb1.active
    ws1["A1"] = "札幌大通店　発注表"
    ws1["A2"] = "発注日 9/3　納品希望 9/6　担当 佐々木"
    ws1["A4"], ws1["B4"], ws1["C4"] = "品名", "数量", "メモ"
    ws1["A5"], ws1["B5"] = "HB 1kg", "1袋"
    ws1["A6"], ws1["B6"] = "Oat milk", "１cs"
    ws1["A7"], ws1["B7"] = "ガムシロ", "１箱"
    wb1.save(d1 / "S01_発注_0903.xlsx")

    # 4. S16 English header + fullwidth qty
    d16 = po_root / "S16_naha"
    d16.mkdir(parents=True)
    wb16 = Workbook()
    ws16 = wb16.active
    ws16["A1"] = "那覇国際通り店 Order Sheet"
    ws16["A2"] = "No. NAHA001 / 2026.09.03 / 納品 09/06"
    ws16["A4"], ws16["B4"], ws16["C4"] = "Item", "Qty", "Unit"
    ws16["A5"], ws16["B5"], ws16["C5"] = "ﾊｳｽﾌﾞﾚﾝﾄﾞ", "２", "袋"
    wb16.save(d16 / "naha_order_20260903.xlsx")

    po_df = parse_and_normalize_purchase_orders(po_root, supply_items, strict=True)
    assert len(po_df) == 10

    # Blank item_code in HQ-PO v2 resolved via master name
    s03_blank = po_df[(po_df["store_id"] == "S03") & (po_df["raw_item_code"].isna())].iloc[0]
    assert s03_blank["matched_item_code"] == "SP001"
    assert s03_blank["match_method"] == "master_name_exact"

    # Fullwidth digit, halfwidth kana, and Naha delivery date preserved (not broken by '/')
    s16_row = po_df[po_df["store_id"] == "S16"].iloc[0]
    assert s16_row["matched_item_code"] == "SP001"
    assert s16_row["quantity"] == pytest.approx(2.0)
    assert s16_row["requested_delivery_date"] == "2026-09-06"

    # S01 case unit normalization & base unit conversion (1 case Oat milk = 6 bottles)
    s01_oat = po_df[(po_df["store_id"] == "S01") & (po_df["raw_item_name"] == "Oat milk")].iloc[0]
    assert s01_oat["matched_item_code"] == "SP005"
    assert s01_oat["unit_normalized"] == "case"
    assert s01_oat["quantity_in_base_unit"] == pytest.approx(6.0)

    # Unmatched item preserved explicitly (not silently dropped)
    unmatched = po_df[po_df["match_status"] == "unmatched"]
    assert len(unmatched) == 1
    assert unmatched.iloc[0]["raw_item_name"] == "未登録シーズナルボトル"
    assert pd.isna(unmatched.iloc[0]["matched_item_code"])

    summary = summarize_purchase_orders(po_df)
    assert summary["total_files"] == 4
    assert summary["total_lines"] == 10
    assert summary["matched_lines"] == 9
    assert summary["unmatched_lines"] == 1
    assert summary["unmatched_raw_names"] == ["未登録シーズナルボトル"]
    assert summary["hq_po_blank_code_resolved"] == 1

    # Gold schema contract validation
    out_po = write_gold_parquet(
        po_df,
        tmp_path / "gold_purchase_order_lines.parquet",
        table_name="gold_purchase_order_lines",
        primary_key="po_line_id",
    )
    validate_gold_parquet(
        out_po, table_name="gold_purchase_order_lines", primary_key="po_line_id"
    )


def test_audit_catches_pos_match_breakdown_mismatch_and_same_rank_duplicate_conflict() -> None:
    raw = pd.DataFrame(
        [
            # Total == POS (100), but breakdown sum is 60 -> pos_match_breakdown_mismatch
            {
                "store_id": "S01",
                "report_date": "2026-10-01",
                "weather_text": "晴",
                "sales_reported": 100.0,
                "sales_unit": "jpy",
                "tax_basis": "incl_tax",
                "sales_jpy_normalized": 100.0,
                "breakdown_drink_jpy": 30.0,
                "breakdown_beans_jpy": 20.0,
                "breakdown_sweets_jpy": 10.0,
                "breakdown_other_jpy": 0.0,
                "has_complete_breakdown": True,
                "breakdown_sum_jpy": 60.0,
                "customer_count": 1,
                "memo": None,
                "source_file": "a.xlsx",
                "format_id": "S01_daily_vertical_merged",
                "is_revision": False,
                "revision_rank": 0,
            },
            # Two same-rank duplicates with conflicting amounts -> duplicate_conflict
            {
                "store_id": "S01",
                "report_date": "2026-10-02",
                "weather_text": "晴",
                "sales_reported": 1000.0,
                "sales_unit": "jpy",
                "tax_basis": "incl_tax",
                "sales_jpy_normalized": 1000.0,
                "breakdown_drink_jpy": 1000.0,
                "breakdown_beans_jpy": 0.0,
                "breakdown_sweets_jpy": 0.0,
                "breakdown_other_jpy": 0.0,
                "has_complete_breakdown": True,
                "breakdown_sum_jpy": 1000.0,
                "customer_count": 5,
                "memo": None,
                "source_file": "dup_a.xlsx",
                "format_id": "S01_daily_vertical_merged",
                "is_revision": False,
                "revision_rank": 0,
            },
            {
                "store_id": "S01",
                "report_date": "2026-10-02",
                "weather_text": "晴",
                "sales_reported": 2000.0,
                "sales_unit": "jpy",
                "tax_basis": "incl_tax",
                "sales_jpy_normalized": 2000.0,
                "breakdown_drink_jpy": 2000.0,
                "breakdown_beans_jpy": 0.0,
                "breakdown_sweets_jpy": 0.0,
                "breakdown_other_jpy": 0.0,
                "has_complete_breakdown": True,
                "breakdown_sum_jpy": 2000.0,
                "customer_count": 5,
                "memo": None,
                "source_file": "dup_b.xlsx",
                "format_id": "S01_daily_vertical_merged",
                "is_revision": False,
                "revision_rank": 0,
            },
        ]
    )
    stores = pd.DataFrame({"store_id": ["S01"]})
    cal = pd.DataFrame(
        {"date": ["2026-10-01", "2026-10-02"], "year_month": ["2026-10", "2026-10"]}
    )
    pos = pd.DataFrame(
        [
            ("O1", "2026-10-01 10:00:00", "店舗", "S01", "完了", 100, 91),
            ("O2", "2026-10-02 10:00:00", "店舗", "S01", "完了", 1000, 909),
        ],
        columns=[
            "order_id",
            "order_datetime",
            "channel",
            "store_id",
            "order_status",
            "total_incl_tax",
            "subtotal_excl_tax",
        ],
    )
    gold, revs = audit_and_normalize_daily_reports(
        raw, report_stores_df=stores, calendar_df=cal, pos_orders_df=pos
    )
    by_k = gold.set_index("daily_report_key")
    assert by_k.loc["S01_2026-10-01", "audit_status"] == "pos_match_breakdown_mismatch"
    assert by_k.loc["S01_2026-10-01", "breakdown_audit_status"] == "mismatch"

    assert by_k.loc["S01_2026-10-02", "report_status"] == "duplicate_conflict"
    assert by_k.loc["S01_2026-10-02", "audit_status"] == "duplicate_conflict"
    assert pd.isna(by_k.loc["S01_2026-10-02", "sales_recommended_jpy"])
    assert len(revs) == 2
    assert not any(bool(v) for v in revs["selected_flag"])


def test_po_detects_code_name_conflict_unit_mismatch_leap_rollover_and_same_day_files(
    tmp_path: Path,
) -> None:
    supply_items = pd.DataFrame(
        [
            ("SP004", "牛乳", "1L", "本", 12, 230),
            ("SP005", "オーツミルク", "1L", "本", 6, 380),
        ],
        columns=["item_code", "item_name", "spec", "unit", "case_quantity", "unit_price"],
    )
    po_root = tmp_path / "po"

    # HQ-PO v2 with (1) code-name conflict SP004 + Oat milk, (2) unit mismatch SP004 + 袋
    d3 = po_root / "S03_shibuya"
    d3.mkdir(parents=True)
    wb3 = Workbook()
    ws3 = wb3.active
    ws3["F2"] = "様式 HQ-PO v2"
    ws3["A3"], ws3["B3"] = "発注書番号", "PO-S03-TEST"
    ws3["A4"], ws3["B4"] = "発注日", datetime(2026, 9, 3)
    ws3["A7"], ws3["B7"] = "納品希望日", datetime(2026, 9, 5)
    ws3.cell(9, 2, "品目コード")
    ws3.append([1, "SP004", "Oat milk", "1L", 1, "ケース", None])
    ws3.append([2, "SP004", "牛乳", "1L", 3, "袋", None])
    wb3.save(d3 / "po_conflict.xlsx")

    # S01 two separate files on the same day -> unique po_line_id + leap-year rollover 12/30 -> 2/29
    d1 = po_root / "S01_sapporo"
    d1.mkdir(parents=True)
    for fname, hdr in [
        ("S01_発注_1230_a.xlsx", "発注日 12/30　納品希望 2/29　担当 佐藤"),
        ("S01_発注_1230_b.xlsx", "発注日 12/30　納品希望 2027/01/05　担当 佐藤"),
    ]:
        wb1 = Workbook()
        ws1 = wb1.active
        ws1["A2"] = hdr
        ws1["A4"], ws1["B4"] = "品名", "数量"
        ws1["A5"], ws1["B5"] = "牛乳", "2本"
        wb1.save(d1 / fname)

    df = parse_and_normalize_purchase_orders(po_root, supply_items, default_year=2027, strict=True)
    assert df["po_line_id"].is_unique

    conflict = df[df["raw_item_name"] == "Oat milk"].iloc[0]
    assert conflict["match_status"] == "conflict"
    assert conflict["match_method"] == "code_name_conflict"
    assert pd.isna(conflict["matched_item_code"])
    assert pd.isna(conflict["quantity_in_base_unit"])

    unit_bad = df[(df["store_id"] == "S03") & (df["raw_item_name"] == "牛乳")].iloc[0]
    assert unit_bad["match_status"] == "matched"
    assert unit_bad["unit_conversion_status"] == "unit_mismatch"
    assert pd.isna(unit_bad["quantity_in_base_unit"])
    assert pd.isna(unit_bad["estimated_amount_jpy"])

    s01_a = df[df["source_file"] == "S01_発注_1230_a.xlsx"].iloc[0]
    assert s01_a["order_date"] == "2027-12-30"
    assert s01_a["requested_delivery_date"] == "2028-02-29"

    # Explicit past year in delivery date is preserved verbatim (never shifted forward)
    s01_b = df[df["source_file"] == "S01_発注_1230_b.xlsx"].iloc[0]
    assert s01_b["requested_delivery_date"] == "2027-01-05"
