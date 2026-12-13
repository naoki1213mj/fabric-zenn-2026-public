"""Tests for dataset encoding detection and file inventory."""

from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook

from scripts.contoso.inventory import detect_text_encoding, inventory_dataset


def test_detect_text_encoding_distinguishes_utf8_bom_and_cp932(tmp_path: Path) -> None:
    utf8_file = tmp_path / "utf8.csv"
    utf8_file.write_bytes("店舗名,売上\n渋谷店,1000\n".encode())

    bom_file = tmp_path / "bom.csv"
    bom_file.write_bytes("店舗名,売上\n渋谷店,1000\n".encode("utf-8-sig"))

    sjis_file = tmp_path / "naha.csv"
    sjis_file.write_bytes("店舗名,売上\n那覇国際通り店,1000\n".encode("cp932"))

    assert detect_text_encoding(utf8_file) == "utf-8"
    assert detect_text_encoding(bom_file) == "utf-8-sig"
    assert detect_text_encoding(sjis_file) == "cp932"


def test_detect_text_encoding_handles_multibyte_boundary_truncation(tmp_path: Path) -> None:
    # 65536 % 3 == 1, so repeating a 3-byte Japanese char splits a character at 65536 bytes
    utf8_large = tmp_path / "large_utf8.csv"
    utf8_large.write_bytes(("あ" * 25000).encode())

    sjis_large = tmp_path / "large_sjis.csv"
    # 1 ASCII byte + repeated 2-byte cp932 chars splits a char at 65536 bytes
    sjis_large.write_bytes(b"a" + ("あ" * 35000).encode("cp932"))

    assert detect_text_encoding(utf8_large, sample_bytes=65536) == "utf-8"
    assert detect_text_encoding(sjis_large, sample_bytes=65536) == "cp932"


def test_inventory_dataset_inspects_csv_jsonl_and_xlsx(tmp_path: Path) -> None:
    d1 = tmp_path / "01_retail_ec"
    d1.mkdir()
    (d1 / "orders.csv").write_text(
        "order_id,order_datetime,amount\nO1,2025-01-02 10:00:00,500\nO2,2025-03-15 18:30:00,900\n",
        encoding="utf-8",
    )

    d6 = tmp_path / "06_customer_support"
    d6.mkdir()
    records = [
        {"inquiry_id": "INQ1", "received_at": "2025-02-01 09:00:00", "body": "テスト1"},
        {"inquiry_id": "INQ2", "received_at": "2025-04-10 11:00:00", "body": "テスト2"},
    ]
    (d6 / "inquiries.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    d7 = tmp_path / "07_excel_reports"
    d7.mkdir()
    (d7 / "naha.csv").write_bytes("日付,売上\n2026-10-01,10000\n".encode("cp932"))
    wb = Workbook()
    ws = wb.active
    ws.title = "10月1日"
    ws.append(["日付", "売上"])
    ws.append(["2026-10-01", 20000])
    wb.save(d7 / "report.xlsx")

    items = inventory_dataset(tmp_path)
    by_rel = {item.rel_path: item for item in items}

    assert set(by_rel.keys()) == {
        "01_retail_ec/orders.csv",
        "06_customer_support/inquiries.jsonl",
        "07_excel_reports/naha.csv",
        "07_excel_reports/report.xlsx",
    }

    orders = by_rel["01_retail_ec/orders.csv"]
    assert orders.domain == "01_retail_ec"
    assert orders.encoding == "utf-8"
    assert orders.rows == 2
    assert orders.columns == ["order_id", "order_datetime", "amount"]
    assert orders.min_date == "2025-01-02"
    assert orders.max_date == "2025-03-15"

    inq = by_rel["06_customer_support/inquiries.jsonl"]
    assert inq.rows == 2
    assert inq.min_date == "2025-02-01"
    assert inq.max_date == "2025-04-10"

    naha = by_rel["07_excel_reports/naha.csv"]
    assert naha.encoding == "cp932"
    assert naha.rows == 1

    xlsx = by_rel["07_excel_reports/report.xlsx"]
    assert xlsx.file_format == "xlsx"
    assert xlsx.sheet_count == 1
