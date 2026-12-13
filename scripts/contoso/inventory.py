"""Dataset inventory and encoding inspection utilities."""

from __future__ import annotations

import codecs
import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
DATE_COL_HINTS = (
    "date",
    "datetime",
    "timestamp",
    "received_at",
    "created_at",
    "occurred_at",
    "event_time",
    "work_date",
    "event_timestamp",
)
DEFAULT_DATA_ROOT = Path("data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data")


@dataclass(frozen=True)
class FileInventory:
    """Summary metadata for a single data file."""

    domain: str
    rel_path: str
    file_format: str
    size_bytes: int
    encoding: str | None = None
    rows: int | None = None
    columns: list[str] = field(default_factory=list)
    min_date: str | None = None
    max_date: str | None = None
    sheet_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_text_encoding(path: Path, sample_bytes: int = 65536) -> str:
    """Detect UTF-8-SIG, UTF-8, or CP932 (Shift_JIS) for a text/CSV file."""
    with path.open("rb") as fh:
        raw = fh.read(sample_bytes)
        is_eof = fh.read(1) == b""
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for enc in ("utf-8", "cp932"):
        try:
            codecs.getincrementaldecoder(enc)().decode(raw, final=is_eof)
            return enc
        except UnicodeDecodeError:
            continue
    return "unknown"


def _is_date_column(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in DATE_COL_HINTS) or name in {"日付", "発生日", "発注日"}


def _inspect_csv(path: Path, encoding: str) -> tuple[int, list[str], str | None, str | None]:
    enc = encoding if encoding != "unknown" else "utf-8"
    row_count = 0
    min_d: str | None = None
    max_d: str | None = None

    with path.open("r", encoding=enc, errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        date_idxs = [i for i, col in enumerate(header) if _is_date_column(col)]
        # Pick primary time column (prefer order_datetime/timestamp/date/received_at/work_date)
        primary_idx = date_idxs[0] if date_idxs else None
        for row in reader:
            if not row:
                continue
            row_count += 1
            if primary_idx is not None and primary_idx < len(row):
                m = DATE_PREFIX_RE.match(row[primary_idx].strip())
                if m:
                    d = m.group(1)
                    if min_d is None or d < min_d:
                        min_d = d
                    if max_d is None or d > max_d:
                        max_d = d
    return row_count, header, min_d, max_d


def _inspect_jsonl(path: Path, encoding: str) -> tuple[int, list[str], str | None, str | None]:
    enc = encoding if encoding != "unknown" else "utf-8"
    row_count = 0
    keys: list[str] = []
    min_d: str | None = None
    max_d: str | None = None

    with path.open("r", encoding=enc, errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            row_count += 1
            obj = json.loads(text)
            if not keys and isinstance(obj, dict):
                keys = list(obj.keys())
            if isinstance(obj, dict):
                for k in ("received_at", "event_timestamp", "ts"):
                    val = obj.get(k)
                    if isinstance(val, str):
                        m = DATE_PREFIX_RE.match(val)
                        if m:
                            d = m.group(1)
                            if min_d is None or d < min_d:
                                min_d = d
                            if max_d is None or d > max_d:
                                max_d = d
                            break
    return row_count, keys, min_d, max_d


def _inspect_xlsx(path: Path) -> int:
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        return len(wb.sheetnames)
    finally:
        wb.close()


def inventory_dataset(root_dir: Path = DEFAULT_DATA_ROOT) -> list[FileInventory]:
    """Inspect all CSV, JSONL, and XLSX data files under root_dir."""
    root_dir = Path(root_dir)
    results: list[FileInventory] = []

    for path in sorted(root_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in {".csv", ".jsonl", ".xlsx"}:
            continue
        rel = path.relative_to(root_dir).as_posix()
        parts = rel.split("/")
        domain = parts[0] if len(parts) > 1 else "_root"
        size_bytes = path.stat().st_size

        if ext == ".csv":
            enc = detect_text_encoding(path)
            rows, cols, min_d, max_d = _inspect_csv(path, enc)
            results.append(
                FileInventory(
                    domain=domain,
                    rel_path=rel,
                    file_format="csv",
                    size_bytes=size_bytes,
                    encoding=enc,
                    rows=rows,
                    columns=cols,
                    min_date=min_d,
                    max_date=max_d,
                )
            )
        elif ext == ".jsonl":
            enc = detect_text_encoding(path)
            rows, cols, min_d, max_d = _inspect_jsonl(path, enc)
            results.append(
                FileInventory(
                    domain=domain,
                    rel_path=rel,
                    file_format="jsonl",
                    size_bytes=size_bytes,
                    encoding=enc,
                    rows=rows,
                    columns=cols,
                    min_date=min_d,
                    max_date=max_d,
                )
            )
        elif ext == ".xlsx":
            sheets = _inspect_xlsx(path)
            results.append(
                FileInventory(
                    domain=domain,
                    rel_path=rel,
                    file_format="xlsx",
                    size_bytes=size_bytes,
                    sheet_count=sheets,
                )
            )
    return results


def summarize_by_domain(items: list[FileInventory]) -> dict[str, dict[str, Any]]:
    """Aggregate inventory items by domain folder."""
    summary: dict[str, dict[str, Any]] = {}
    for item in items:
        bucket = summary.setdefault(
            item.domain,
            {
                "file_count": 0,
                "total_size_bytes": 0,
                "formats": set(),
                "encodings": set(),
                "total_rows": 0,
                "min_date": None,
                "max_date": None,
            },
        )
        bucket["file_count"] += 1
        bucket["total_size_bytes"] += item.size_bytes
        bucket["formats"].add(item.file_format)
        if item.encoding:
            bucket["encodings"].add(item.encoding)
        if item.rows is not None:
            bucket["total_rows"] += item.rows
        if item.min_date and (bucket["min_date"] is None or item.min_date < bucket["min_date"]):
            bucket["min_date"] = item.min_date
        if item.max_date and (bucket["max_date"] is None or item.max_date > bucket["max_date"]):
            bucket["max_date"] = item.max_date

    for bucket in summary.values():
        bucket["formats"] = sorted(bucket["formats"])
        bucket["encodings"] = sorted(bucket["encodings"])
    return summary


def main() -> None:
    items = inventory_dataset()
    by_domain = summarize_by_domain(items)
    print(f"Total data files inspected: {len(items)}")
    for domain, stats in sorted(by_domain.items()):
        mb = stats["total_size_bytes"] / (1024 * 1024)
        print(
            f"{domain:22s} files={stats['file_count']:3d} "
            f"size={mb:6.2f}MB rows={stats['total_rows']:9,d} "
            f"formats={stats['formats']} enc={stats['encodings']} "
            f"period={stats['min_date']}..{stats['max_date']}"
        )
    non_utf8 = [it for it in items if it.encoding and it.encoding != "utf-8"]
    print(f"\nNon-UTF-8 files ({len(non_utf8)}):")
    for it in non_utf8:
        print(f"  {it.rel_path} -> {it.encoding} ({it.rows} rows)")


if __name__ == "__main__":
    main()
