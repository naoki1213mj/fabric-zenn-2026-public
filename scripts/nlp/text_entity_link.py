"""Fabric IQ Ontology-compatible text_entity_link Gold table generator.

Reads Contoso Coffee inquiries from ``inquiries.jsonl`` (avoiding multiline CSV
parsing pitfalls), extracts canonical order/lot/store/product entity links using
``scripts.contoso.detectors`` plus conservative product dictionary matching, and
writes ``data/processed/gold/text_entity_link.parquet``.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.contoso.detectors import extract_inquiry_ids
from scripts.contoso.inventory import DEFAULT_DATA_ROOT

DEFAULT_OUTPUT_PARQUET = Path("data/processed/gold/text_entity_link.parquet")

ONTOLOGY_GOLD_COLUMNS: tuple[str, ...] = (
    "link_id",
    "inquiry_id",
    "entity_type",
    "entity_id",
    "extraction_method",
    "match_type",
    "match_confidence",
    "was_missing_in_structured",
)

_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_POS_ORDER_STORE_RE = re.compile(r"^(S\d{2})-\d{6}-\d{4}$")
_STANDALONE_STORE_ID_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(S(?:0[1-9]|1[0-6]))(?![A-Za-z0-9\-])",
    re.IGNORECASE,
)
_FLAVOR_MODIFIER_SUFFIX_RE = re.compile(r"^(?:風味|味|風|系)")
_VALID_ENTITY_TYPES = frozenset({"order", "lot", "store", "product"})
_STRING_COLUMNS: tuple[str, ...] = (
    "link_id",
    "inquiry_id",
    "entity_type",
    "entity_id",
    "extraction_method",
    "match_type",
)

# Conservative unambiguous compound aliases that prevent shorter drink/bean
# product names (e.g. "アイスコーヒー" P031, "コールドブリュー" P037) from
# colliding with longer bottle/gift phrases in inquiry bodies.
_DISAMBIGUATING_PRODUCT_ALIASES: tuple[tuple[str, str], ...] = (
    ("お中元ギフト アイスコーヒーリキッド3本", "P085"),
    ("お中元のアイスコーヒーセット", "P085"),
    ("アイスコーヒーリキッド3本", "P085"),
    ("アイスコーヒーリキッド 1L", "P073"),
    ("アイスコーヒーリキッド", "P073"),
    ("アイスコーヒーの1L", "P073"),
    ("アイスコーヒー1L", "P073"),
    ("ボトルのコールドブリュー", "P074"),
    ("コールドブリューのボトル", "P074"),
    ("コールドブリューボトル", "P074"),
)


def load_inquiries_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load inquiry records from JSONL (preferred over CSV due to multiline bodies)."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def load_retail_store_names(data_root: Path = DEFAULT_DATA_ROOT) -> dict[str, str]:
    """Load direct-managed store_id -> store_name mapping from stores.csv."""
    stores = pd.read_csv(Path(data_root) / "01_retail_ec/stores.csv")
    retail = stores[stores["store_type"] == "直営店"]
    return dict(zip(retail["store_id"], retail["store_name"], strict=False))


def _build_product_patterns(products_df: pd.DataFrame) -> list[tuple[str, str, str, float]]:
    """Build longest-first (pattern, product_id, match_type, confidence) matcher list."""
    valid_pids = set(products_df["product_id"].dropna().astype(str))
    patterns: list[tuple[str, str, str, float]] = []
    seen_patterns: set[str] = set()

    for alias, pid in _DISAMBIGUATING_PRODUCT_ALIASES:
        if pid in valid_pids:
            norm_alias = unicodedata.normalize("NFKC", alias)
            if norm_alias not in seen_patterns:
                seen_patterns.add(norm_alias)
                patterns.append((norm_alias, pid, "product_alias", 0.90))

    for _, row in products_df.iterrows():
        pid = str(row["product_id"])
        pname = row["product_name"]
        if pd.isna(pname) or not str(pname).strip():
            continue
        norm_name = unicodedata.normalize("NFKC", str(pname).strip())
        if norm_name not in seen_patterns:
            seen_patterns.add(norm_name)
            patterns.append((norm_name, pid, "product_exact", 0.95))

    # Longest patterns first so compound names block shorter substring collisions.
    patterns.sort(key=lambda item: len(item[0]), reverse=True)
    return patterns


def extract_product_ids(
    text: str | None,
    products_df: pd.DataFrame | None = None,
    *,
    _compiled_patterns: list[tuple[str, str, str, float]] | None = None,
) -> list[tuple[str, str, float]]:
    """Extract unambiguous product IDs from text using longest-match non-overlapping spans."""
    if not text or (products_df is None and _compiled_patterns is None):
        return []

    patterns = (
        _compiled_patterns
        if _compiled_patterns is not None
        else _build_product_patterns(products_df)  # type: ignore[arg-type]
    )
    norm_text = unicodedata.normalize("NFKC", str(text))

    occupied_spans: list[tuple[int, int]] = []
    hits: list[tuple[int, str, str, float]] = []

    for pat, pid, match_type, conf in patterns:
        start = 0
        while True:
            idx = norm_text.find(pat, start)
            if idx == -1:
                break
            end = idx + len(pat)
            # Reject flavor/style compounds such as "アイスコーヒー味のお菓子"
            if _FLAVOR_MODIFIER_SUFFIX_RE.match(norm_text[end:]):
                start = idx + 1
                continue
            overlaps = any(not (end <= s or idx >= e) for s, e in occupied_spans)
            if not overlaps:
                occupied_spans.append((idx, end))
                hits.append((idx, pid, match_type, conf))
            start = idx + 1

    hits.sort(key=lambda item: item[0])
    seen_pids: set[str] = set()
    out: list[tuple[str, str, float]] = []
    for _, pid, match_type, conf in hits:
        if pid not in seen_pids:
            seen_pids.add(pid)
            out.append((pid, match_type, conf))
    return out


def extract_inquiry_entities(
    text: str | None,
    *,
    store_names: dict[str, str] | None = None,
    products_df: pd.DataFrame | None = None,
    _compiled_product_patterns: list[tuple[str, str, str, float]] | None = None,
) -> dict[str, Any]:
    """Extract canonical order, lot (full & partial), store, and product entities."""
    base = extract_inquiry_ids(text, store_names=store_names)

    direct_stores = set(base["store_ids"])
    standalone_store_ids: list[str] = []
    if text:
        norm_text = unicodedata.normalize("NFKC", str(text))
        for m in _STANDALONE_STORE_ID_RE.finditer(norm_text):
            sid = m.group(1).upper()
            if sid in direct_stores or sid in standalone_store_ids:
                continue
            if store_names is None or sid in store_names:
                standalone_store_ids.append(sid)

    pos_derived_stores: list[str] = []
    known_stores = direct_stores | set(standalone_store_ids)
    for oid in base["order_ids"]:
        m = _POS_ORDER_STORE_RE.match(oid)
        if not m:
            continue
        sid = m.group(1)
        if sid in known_stores or sid in pos_derived_stores:
            continue
        if store_names is None or sid in store_names:
            pos_derived_stores.append(sid)

    product_hits = extract_product_ids(
        text,
        products_df=products_df,
        _compiled_patterns=_compiled_product_patterns,
    )

    return {
        "order_ids": base["order_ids"],
        "lot_nos": base["lot_nos"],
        "partial_lot_nos": base["partial_lot_nos"],
        "store_ids": base["store_ids"],
        "standalone_store_ids": standalone_store_ids,
        "pos_derived_store_ids": pos_derived_stores,
        "product_hits": product_hits,
    }


def _clean_structured_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _make_link_row(
    inquiry_id: str,
    entity_type: str,
    entity_id: str,
    extraction_method: str,
    match_type: str,
    confidence: float,
    missing_in_struct: bool,
) -> dict[str, Any]:
    return {
        "link_id": f"{inquiry_id}:{entity_type}:{entity_id}:{match_type}",
        "inquiry_id": inquiry_id,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "extraction_method": extraction_method,
        "match_type": match_type,
        "match_confidence": float(confidence),
        "was_missing_in_structured": bool(missing_in_struct),
    }


def build_text_entity_links(
    inquiries: list[dict[str, Any]],
    *,
    store_names: dict[str, str] | None = None,
    products_df: pd.DataFrame | None = None,
    extraction_method: str = "regex",
) -> pd.DataFrame:
    """Build a Fabric IQ Ontology-compatible ``text_entity_link`` DataFrame."""
    compiled_products = _build_product_patterns(products_df) if products_df is not None else None
    rows: list[dict[str, Any]] = []

    for rec in inquiries:
        inquiry_id = str(rec["inquiry_id"])
        combined_text = f"{rec.get('subject') or ''}\n{rec.get('body') or ''}"
        entities = extract_inquiry_entities(
            combined_text,
            store_names=store_names,
            _compiled_product_patterns=compiled_products,
        )

        struct_order = _clean_structured_str(rec.get("order_id"))
        struct_lot = _clean_structured_str(rec.get("lot_no"))
        struct_store = _clean_structured_str(rec.get("store_id"))
        struct_product = _clean_structured_str(rec.get("product_id"))

        for oid in entities["order_ids"]:
            rows.append(
                _make_link_row(
                    inquiry_id, "order", oid, extraction_method, "full_id", 1.0, struct_order != oid
                )
            )

        for lot_id in entities["lot_nos"]:
            rows.append(
                _make_link_row(
                    inquiry_id,
                    "lot",
                    lot_id,
                    extraction_method,
                    "full_id",
                    1.0,
                    struct_lot != lot_id,
                )
            )

        for partial_lot in entities["partial_lot_nos"]:
            covered_by_struct = bool(
                struct_lot and struct_lot.upper().startswith(f"L{partial_lot.upper()}-")
            )
            rows.append(
                _make_link_row(
                    inquiry_id,
                    "lot",
                    partial_lot,
                    extraction_method,
                    "partial_prefix",
                    0.70,
                    not covered_by_struct,
                )
            )

        for sid in entities["store_ids"]:
            rows.append(
                _make_link_row(
                    inquiry_id,
                    "store",
                    sid,
                    extraction_method,
                    "store_name",
                    1.0,
                    struct_store != sid,
                )
            )

        for sid in entities["standalone_store_ids"]:
            rows.append(
                _make_link_row(
                    inquiry_id,
                    "store",
                    sid,
                    extraction_method,
                    "store_id_token",
                    1.0,
                    struct_store != sid,
                )
            )

        for sid in entities["pos_derived_store_ids"]:
            rows.append(
                _make_link_row(
                    inquiry_id,
                    "store",
                    sid,
                    extraction_method,
                    "pos_order_store",
                    0.95,
                    struct_store != sid,
                )
            )

        for pid, match_type, conf in entities["product_hits"]:
            rows.append(
                _make_link_row(
                    inquiry_id,
                    "product",
                    pid,
                    extraction_method,
                    match_type,
                    conf,
                    struct_product != pid,
                )
            )

    if not rows:
        df = pd.DataFrame(columns=list(ONTOLOGY_GOLD_COLUMNS))
    else:
        df = pd.DataFrame(rows, columns=list(ONTOLOGY_GOLD_COLUMNS))

    df["link_id"] = df["link_id"].astype("string")
    df["inquiry_id"] = df["inquiry_id"].astype("string")
    df["entity_type"] = df["entity_type"].astype("string")
    df["entity_id"] = df["entity_id"].astype("string")
    df["extraction_method"] = df["extraction_method"].astype("string")
    df["match_type"] = df["match_type"].astype("string")
    df["match_confidence"] = df["match_confidence"].astype("float64")
    df["was_missing_in_structured"] = df["was_missing_in_structured"].astype("bool")
    return df


def validate_ontology_gold_schema(df: pd.DataFrame) -> None:
    """Validate Fabric IQ Ontology Gold table invariants on ``text_entity_link``."""
    missing = [col for col in ONTOLOGY_GOLD_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"text_entity_link is missing required columns: {missing}")

    for col in df.columns:
        if not _SNAKE_CASE_RE.match(str(col)):
            raise ValueError(f"Column name must be English snake_case: {col!r}")

    if df["link_id"].isna().any():
        raise ValueError("Primary key link_id must not contain nulls")
    if not df["link_id"].is_unique:
        raise ValueError("Primary key link_id must be unique")

    for scol in _STRING_COLUMNS:
        if not (
            pd.api.types.is_string_dtype(df[scol]) or pd.api.types.is_object_dtype(df[scol])
        ):
            raise ValueError(f"Column {scol!r} must be string dtype, got {df[scol].dtype}")
        for val in df[scol].dropna():
            if not isinstance(val, str):
                raise ValueError(
                    f"Column {scol!r} must contain only str values, found {type(val).__name__}"
                )

    if not pd.api.types.is_numeric_dtype(df["match_confidence"]):
        raise ValueError(
            f"match_confidence must be numeric dtype, got {df['match_confidence'].dtype}"
        )
    if not pd.api.types.is_bool_dtype(df["was_missing_in_structured"]):
        raise ValueError(
            "was_missing_in_structured must be bool dtype, "
            f"got {df['was_missing_in_structured'].dtype}"
        )

    invalid_types = set(df["entity_type"].dropna().astype(str)) - _VALID_ENTITY_TYPES
    if invalid_types:
        raise ValueError(f"Unexpected entity_type values: {sorted(invalid_types)}")

    if not df.empty:
        conf = df["match_confidence"]
        if conf.isna().any() or (conf < 0.0).any() or (conf > 1.0).any():
            raise ValueError("match_confidence must be non-null within [0.0, 1.0]")

    for col in df.columns:
        if df[col].dtype == object:
            for val in df[col].dropna():
                if isinstance(val, (dict, list, tuple, set, bytes, bytearray)):
                    raise ValueError(
                        f"Column {col!r} contains non-primitive value {type(val).__name__}"
                    )


def generate_text_entity_link_parquet(
    data_root: Path = DEFAULT_DATA_ROOT,
    output_path: Path = DEFAULT_OUTPUT_PARQUET,
) -> pd.DataFrame:
    """Generate and validate ``text_entity_link.parquet`` from Contoso Coffee data."""
    root = Path(data_root)
    inquiries = load_inquiries_jsonl(root / "06_customer_support/inquiries.jsonl")
    store_names = load_retail_store_names(root)
    products_df = pd.read_csv(root / "01_retail_ec/products.csv")

    df = build_text_entity_links(
        inquiries,
        store_names=store_names,
        products_df=products_df,
        extraction_method="regex",
    )
    validate_ontology_gold_schema(df)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Fabric IQ Ontology-compatible text_entity_link Gold Parquet."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PARQUET)
    args = parser.parse_args()

    df = generate_text_entity_link_parquet(args.data_root, args.output)
    print(f"Wrote {len(df):,} links to {args.output}")
    summary = (
        df.groupby(["entity_type", "match_type"], as_index=False)
        .agg(
            links=("link_id", "count"),
            unique_inquiries=("inquiry_id", "nunique"),
            newly_recovered=("was_missing_in_structured", "sum"),
        )
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
