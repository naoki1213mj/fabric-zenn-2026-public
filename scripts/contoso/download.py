"""Idempotent downloader and safe extractor for Contoso Coffee dummy data."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

CONTOSO_ZIP_URL = (
    "https://static.zenn.studio/permanent/contest/microsoft-fabric-2026/"
    "contoso-coffee-dummy-data.zip"
)
CONTOSO_ZIP_SHA256: str = "ee6e05e4969cbbcf467dad175ed49a0d286a8052bf75d7ca111fef9940fdec46"
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_ZIP_PATH = DEFAULT_RAW_DIR / "contoso-coffee-dummy-data.zip"
DEFAULT_EXTRACT_DIR = DEFAULT_RAW_DIR / "contoso-coffee-dummy-data"
EXTRACTED_MARKER = ".extracted_sha256"


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of an idempotent download call."""

    path: Path
    sha256: str
    size_bytes: int
    skipped: bool


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _default_fetcher(url: str, dest: Path) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "fabric-zenn-2026-explorer/0.1"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def download_contoso_zip(
    url: str = CONTOSO_ZIP_URL,
    dest: Path = DEFAULT_ZIP_PATH,
    expected_sha256: str | None = CONTOSO_ZIP_SHA256,
    fetcher: Callable[[str, Path], None] | None = None,
) -> DownloadResult:
    """Download the dataset ZIP idempotently using SHA-256 verification."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0:
        existing_sha = compute_sha256(dest)
        if expected_sha256 is None or existing_sha.lower() == expected_sha256.lower():
            return DownloadResult(
                path=dest,
                sha256=existing_sha,
                size_bytes=dest.stat().st_size,
                skipped=True,
            )

    fetch = fetcher or _default_fetcher
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        fetch(url, tmp_path)
        actual_sha = compute_sha256(tmp_path)
        if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
            )
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return DownloadResult(
        path=dest,
        sha256=actual_sha,
        size_bytes=dest.stat().st_size,
        skipped=False,
    )


def _decode_member_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437")
        return raw.decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        try:
            return info.filename.encode("cp437").decode("cp932")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return info.filename


def extract_zip_idempotent(
    zip_path: Path = DEFAULT_ZIP_PATH,
    extract_dir: Path = DEFAULT_EXTRACT_DIR,
    sha256: str | None = None,
) -> tuple[Path, bool]:
    """Safely extract a ZIP archive once per content SHA-256."""
    zip_path = Path(zip_path)
    extract_dir = Path(extract_dir)
    actual_sha = sha256 or compute_sha256(zip_path)
    marker = extract_dir / EXTRACTED_MARKER

    if marker.exists() and marker.read_text(encoding="utf-8").strip() == actual_sha:
        return extract_dir, False

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            decoded_name = _decode_member_name(info)
            if decoded_name.startswith("__MACOSX/") or "/__MACOSX/" in decoded_name:
                continue
            target = (extract_dir / decoded_name).resolve()
            if not target.is_relative_to(root_resolved):
                raise ValueError(f"Unsafe zip entry outside target directory: {decoded_name}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    marker.write_text(actual_sha + "\n", encoding="utf-8")
    return extract_dir, True


def ensure_dataset(
    url: str = CONTOSO_ZIP_URL,
    zip_path: Path = DEFAULT_ZIP_PATH,
    extract_dir: Path = DEFAULT_EXTRACT_DIR,
    expected_sha256: str | None = CONTOSO_ZIP_SHA256,
) -> tuple[DownloadResult, Path, bool]:
    """Download and extract the Contoso Coffee dataset idempotently."""
    dl = download_contoso_zip(url=url, dest=zip_path, expected_sha256=expected_sha256)
    out_dir, extracted = extract_zip_idempotent(
        zip_path=dl.path, extract_dir=extract_dir, sha256=dl.sha256
    )
    return dl, out_dir, extracted


def main() -> None:
    dl, out_dir, extracted = ensure_dataset()
    status = "skipped (SHA-256 matched)" if dl.skipped else "downloaded"
    ext_status = "extracted" if extracted else "skipped (marker matched)"
    print(f"ZIP: {dl.path} ({status})")
    print(f"Size: {dl.size_bytes:,} bytes")
    print(f"SHA-256: {dl.sha256}")
    print(f"Extracted dir: {out_dir} ({ext_status})")


if __name__ == "__main__":
    main()
