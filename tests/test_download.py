"""Tests for idempotent Contoso Coffee dataset downloader and extractor."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from scripts.contoso.download import (
    compute_sha256,
    download_contoso_zip,
    extract_zip_idempotent,
)


def _make_sample_zip(path: Path, files: dict[str, bytes]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    payload = b"contoso coffee dataset sample"
    target.write_bytes(payload)

    assert compute_sha256(target) == hashlib.sha256(payload).hexdigest()


def test_download_skips_when_existing_sha256_matches(tmp_path: Path) -> None:
    dest = tmp_path / "data.zip"
    expected_sha = _make_sample_zip(dest, {"hello.txt": b"world"})
    called = False

    def fake_fetcher(_url: str, _out: Path) -> None:
        nonlocal called
        called = True

    result = download_contoso_zip(
        url="https://example.invalid/data.zip",
        dest=dest,
        expected_sha256=expected_sha,
        fetcher=fake_fetcher,
    )

    assert result.skipped is True
    assert result.sha256 == expected_sha
    assert result.size_bytes == dest.stat().st_size
    assert called is False


def test_download_refetches_when_existing_sha256_mismatches(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    good_sha = _make_sample_zip(source, {"ok.csv": b"a,b\n1,2\n"})

    dest = tmp_path / "dest.zip"
    dest.write_bytes(b"corrupted content")
    fetch_count = 0

    def fake_fetcher(_url: str, out: Path) -> None:
        nonlocal fetch_count
        fetch_count += 1
        out.write_bytes(source.read_bytes())

    result = download_contoso_zip(
        url="https://example.invalid/data.zip",
        dest=dest,
        expected_sha256=good_sha,
        fetcher=fake_fetcher,
    )

    assert result.skipped is False
    assert result.sha256 == good_sha
    assert fetch_count == 1
    assert compute_sha256(dest) == good_sha


def test_download_raises_if_downloaded_file_still_fails_sha256(tmp_path: Path) -> None:
    dest = tmp_path / "dest.zip"

    def bad_fetcher(_url: str, out: Path) -> None:
        out.write_bytes(b"wrong payload")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_contoso_zip(
            url="https://example.invalid/data.zip",
            dest=dest,
            expected_sha256="0" * 64,
            fetcher=bad_fetcher,
        )


def test_extract_zip_idempotent_extracts_once_and_skips_when_marker_matches(
    tmp_path: Path,
) -> None:
    zip_path = tmp_path / "contoso.zip"
    sha = _make_sample_zip(
        zip_path,
        {"sub/data.csv": b"id,val\n1,100\n", "README.txt": b"v1.0.0"},
    )
    extract_dir = tmp_path / "extracted"

    first_dir, first_extracted = extract_zip_idempotent(zip_path, extract_dir)
    assert first_extracted is True
    assert first_dir == extract_dir
    assert (extract_dir / "sub" / "data.csv").read_bytes() == b"id,val\n1,100\n"
    assert (extract_dir / ".extracted_sha256").read_text(encoding="utf-8").strip() == sha

    second_dir, second_extracted = extract_zip_idempotent(zip_path, extract_dir)
    assert second_extracted is False
    assert second_dir == extract_dir


def test_extract_zip_rejects_zip_slip_path_traversal(tmp_path: Path) -> None:
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../escape.txt", b"bad")

    with pytest.raises(ValueError, match="Unsafe zip entry"):
        extract_zip_idempotent(zip_path, tmp_path / "out")
