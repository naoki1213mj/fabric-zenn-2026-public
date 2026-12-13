"""Reproducible 6-stratum stratified sampler (300 inquiries) for Contoso Coffee.

Implements the exclusive priority stratification defined in W2 exploration report
section 8 (seed=20261130, total=300):
  1. stratum_1_lot_quality (70)
  2. stratum_2_store_ops (50)
  3. stratum_3_implicit_purchase (50)
  4. stratum_4_uncategorized (50)
  5. stratum_5_explicit_order (50, channel-balanced)
  6. stratum_6_negative_control (30)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.contoso.detectors import extract_inquiry_ids
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.nlp.text_entity_link import load_inquiries_jsonl, load_retail_store_names

DEFAULT_SEED: int = 20261130

STRATUM_TARGETS: dict[str, int] = {
    "stratum_1_lot_quality": 70,
    "stratum_2_store_ops": 50,
    "stratum_3_implicit_purchase": 50,
    "stratum_4_uncategorized": 50,
    "stratum_5_explicit_order": 50,
    "stratum_6_negative_control": 30,
}


def _is_non_empty(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    return bool(text) and text.lower() != "nan"


def assign_stratum(row: dict[str, Any], extracted: dict[str, list[str]]) -> str:
    """Assign an inquiry to exactly one of the 6 evaluation strata by priority."""
    has_lot = (
        _is_non_empty(row.get("lot_no"))
        or bool(extracted.get("lot_nos"))
        or bool(extracted.get("partial_lot_nos"))
        or row.get("category") == "商品品質"
    )
    if has_lot:
        return "stratum_1_lot_quality"

    has_store = (
        _is_non_empty(row.get("store_id"))
        or bool(extracted.get("store_ids"))
        or row.get("category") == "店舗"
    )
    if has_store:
        return "stratum_2_store_ops"

    has_implicit_order = _is_non_empty(row.get("order_id")) and not bool(extracted.get("order_ids"))
    if has_implicit_order:
        return "stratum_3_implicit_purchase"

    if not _is_non_empty(row.get("category")):
        return "stratum_4_uncategorized"

    if extracted.get("order_ids"):
        return "stratum_5_explicit_order"

    return "stratum_6_negative_control"


def _sample_channel_balanced(
    pool: list[dict[str, Any]],
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample ``target`` records as evenly as possible across channels."""
    if len(pool) < target:
        raise ValueError(
            f"stratum_5_explicit_order pool size ({len(pool)}) is smaller than target ({target})"
        )

    by_channel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in sorted(pool, key=lambda r: str(r["inquiry_id"])):
        by_channel[str(rec.get("channel") or "UNKNOWN")].append(rec)

    channels = sorted(by_channel.keys())
    quotas: dict[str, int] = dict.fromkeys(channels, 0)
    remaining = target

    # Water-filling equal allocation across channels
    while remaining > 0:
        eligible = [ch for ch in channels if quotas[ch] < len(by_channel[ch])]
        if not eligible:
            break
        share = max(1, remaining // len(eligible))
        for ch in eligible:
            if remaining == 0:
                break
            add = min(share, len(by_channel[ch]) - quotas[ch], remaining)
            quotas[ch] += add
            remaining -= add

    selected: list[dict[str, Any]] = []
    for ch in channels:
        chosen = rng.sample(by_channel[ch], quotas[ch])
        selected.extend(chosen)

    selected.sort(key=lambda r: str(r["inquiry_id"]))
    return selected


def sample_stratified_inquiries(
    inquiries: list[dict[str, Any]],
    *,
    store_names: dict[str, str],
    seed: int = DEFAULT_SEED,
    targets: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically sample inquiries across all 6 exclusive strata."""
    effective_targets = targets or STRATUM_TARGETS
    rng = random.Random(seed)

    pools: dict[str, list[dict[str, Any]]] = {name: [] for name in effective_targets}
    for rec in sorted(inquiries, key=lambda r: str(r["inquiry_id"])):
        combined = f"{rec.get('subject') or ''}\n{rec.get('body') or ''}"
        extracted = extract_inquiry_ids(combined, store_names=store_names)
        stratum = assign_stratum(rec, extracted)
        if stratum in pools:
            enriched = dict(rec)
            enriched["stratum"] = stratum
            pools[stratum].append(enriched)

    sampled: list[dict[str, Any]] = []
    for stratum, target in effective_targets.items():
        pool = pools[stratum]
        if len(pool) < target:
            raise ValueError(
                f"Stratum {stratum!r} pool size ({len(pool)}) is smaller than target ({target})"
            )
        if stratum == "stratum_5_explicit_order":
            chosen = _sample_channel_balanced(pool, target, rng)
        else:
            chosen = rng.sample(pool, target)
            chosen.sort(key=lambda r: str(r["inquiry_id"]))
        sampled.extend(chosen)

    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible 6-stratum 300-inquiry sampling on Contoso Coffee."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-ids", type=Path, default=None)
    args = parser.parse_args()

    inquiries = load_inquiries_jsonl(args.data_root / "06_customer_support/inquiries.jsonl")
    store_names = load_retail_store_names(args.data_root)
    sampled = sample_stratified_inquiries(inquiries, store_names=store_names, seed=args.seed)

    counts: dict[str, int] = defaultdict(int)
    s5_channels: dict[str, int] = defaultdict(int)
    for rec in sampled:
        counts[rec["stratum"]] += 1
        if rec["stratum"] == "stratum_5_explicit_order":
            s5_channels[str(rec.get("channel"))] += 1

    print(f"Sampled {len(sampled)} inquiries (seed={args.seed}):")
    for stratum, target in STRATUM_TARGETS.items():
        print(f"  {stratum}: {counts[stratum]} (target={target})")
    print("  stratum_5_explicit_order channels:", dict(sorted(s5_channels.items())))

    if args.output_ids is not None:
        args.output_ids.parent.mkdir(parents=True, exist_ok=True)
        with args.output_ids.open("w", encoding="utf-8") as fh:
            for rec in sampled:
                fh.write(
                    json.dumps(
                        {
                            "inquiry_id": rec["inquiry_id"],
                            "stratum": rec["stratum"],
                            "channel": rec.get("channel"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
