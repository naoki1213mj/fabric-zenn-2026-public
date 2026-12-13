"""Deterministic extraction evaluator against the 300-item inquiry gold set.

Computes per-entity-type and per-stratum Precision, Recall, F1, and False
Positive / fabrication rates (especially Stratum 6 negative-control ID
fabrication rate) for regex baselines, Tier 1 Microsoft Foundry ``gpt-6``
extractors, or Fabric AI Functions outputs.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.nlp.text_entity_link import (
    extract_inquiry_entities,
    load_inquiries_jsonl,
    load_retail_store_names,
)

DEFAULT_GOLD_PATH = Path("foundry/eval/axis_a/inquiry_gold_300.jsonl")

# Mapping from prediction key -> gold JSONL key
ENTITY_FIELD_MAP: dict[str, str] = {
    "order_ids": "expected_order_ids",
    "lot_nos": "expected_lot_nos",
    "partial_lot_nos": "expected_partial_lots",
    "store_ids": "expected_store_ids",
    "product_ids": "expected_product_mentions",
}

CORE_ID_FIELDS: tuple[str, ...] = ("order_ids", "lot_nos", "partial_lot_nos", "store_ids")

_HYPHEN_TRANS = str.maketrans(
    {
        "ー": "-",
        "−": "-",
        "―": "-",
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
        "－": "-",
    }
)
_FULL_LOT_RE = re.compile(r"^L?(\d{6})[-\s]?(R[12]|[DOP])[-\s]?(\d{2})$", re.IGNORECASE)
_PARTIAL_LOT_RE = re.compile(r"^L?(\d{6})[-\s]?(R[12]|[DOP])$", re.IGNORECASE)
_STORE_ORDER_RE = re.compile(r"^S(\d{2})[-\s]?(\d{6})[-\s]?(\d{4})$", re.IGNORECASE)
_EC_ORDER_RE = re.compile(r"^EC[-\s]?(\d{6})[-\s]?(\d{5})$", re.IGNORECASE)
_SB_ORDER_RE = re.compile(r"^SB[-\s]?(\d{6})[-\s]?(\d{5})$", re.IGNORECASE)


@dataclass(frozen=True)
class EntityMetrics:
    """Micro Precision/Recall/F1 and empty-gold false-positive rate."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    empty_gold_records: int
    empty_gold_fp_records: int
    false_positive_rate_on_empty: float | None


@dataclass(frozen=True)
class StratumMetrics:
    """Extraction quality and fabrication metrics within a single stratum."""

    stratum: str
    n_records: int
    n_evaluated: int
    n_missing: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    core_id_fp_records: int
    core_id_fabrication_rate: float | None
    any_entity_fp_records: int
    any_entity_fp_rate: float | None


@dataclass(frozen=True)
class ExtractionEvalReport:
    """Complete deterministic evaluation report over the 300-item gold set."""

    n_records: int
    n_evaluated: int
    n_missing: int
    coverage_rate: float
    missing_prediction_ids: list[str]
    by_entity: dict[str, EntityMetrics]
    core_ids_micro: EntityMetrics
    overall_micro: EntityMetrics
    by_stratum: dict[str, StratumMetrics]
    stratum6_core_id_fabrication_rate: float | None
    stratum6_any_entity_fp_rate: float | None
    category_accuracy: float | None
    category_coverage: float
    stratum4_category_accuracy: float | None
    implicit_purchase_ref_accuracy: float | None
    implicit_purchase_ref_coverage: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a plain JSON-compatible dictionary."""
        return {
            "n_records": self.n_records,
            "n_evaluated": self.n_evaluated,
            "n_missing": self.n_missing,
            "coverage_rate": self.coverage_rate,
            "missing_prediction_ids": self.missing_prediction_ids,
            "by_entity": {k: vars(v) for k, v in self.by_entity.items()},
            "core_ids_micro": vars(self.core_ids_micro),
            "overall_micro": vars(self.overall_micro),
            "by_stratum": {k: vars(v) for k, v in self.by_stratum.items()},
            "stratum6_core_id_fabrication_rate": self.stratum6_core_id_fabrication_rate,
            "stratum6_any_entity_fp_rate": self.stratum6_any_entity_fp_rate,
            "category_accuracy": self.category_accuracy,
            "category_coverage": self.category_coverage,
            "stratum4_category_accuracy": self.stratum4_category_accuracy,
            "implicit_purchase_ref_accuracy": self.implicit_purchase_ref_accuracy,
            "implicit_purchase_ref_coverage": self.implicit_purchase_ref_coverage,
        }


def load_gold_300(path: Path = DEFAULT_GOLD_PATH) -> list[dict[str, Any]]:
    """Load the audited 300-item inquiry gold JSONL."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _safe_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0, 1.0, 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _normalize_id(field: str, raw: str) -> str:
    tok = unicodedata.normalize("NFKC", str(raw)).translate(_HYPHEN_TRANS).strip().upper()
    if field == "order_ids":
        if m := _STORE_ORDER_RE.match(tok):
            return f"S{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if m := _EC_ORDER_RE.match(tok):
            return f"EC{m.group(1)}-{m.group(2)}"
        if m := _SB_ORDER_RE.match(tok):
            return f"SB{m.group(1)}-{m.group(2)}"
    elif field == "lot_nos" and (m := _FULL_LOT_RE.match(tok)):
        return f"L{m.group(1)}-{m.group(2).upper()}-{m.group(3)}"
    elif field == "partial_lot_nos" and (m := _PARTIAL_LOT_RE.match(tok)):
        return f"{m.group(1)}-{m.group(2).upper()}"
    return tok


def _norm_set(field: str, values: Any) -> set[str]:
    if not values:
        return set()
    return {_normalize_id(field, v) for v in values if v is not None and str(v).strip()}


def evaluate_predictions(
    gold_records: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
    *,
    strict_coverage: bool = False,
) -> ExtractionEvalReport:
    """Evaluate predicted entity sets against audited gold records.

    Missing predictions are tracked explicitly (never silently counted as clean
    negative-control passes or excluded from category/implicit-ref denominators).
    """
    entity_counts: dict[str, dict[str, int]] = {
        field: {"tp": 0, "fp": 0, "fn": 0, "empty_gold": 0, "empty_fp": 0}
        for field in ENTITY_FIELD_MAP
    }
    stratum_counts: dict[str, dict[str, int]] = {}
    missing_ids: list[str] = []

    cat_answered = cat_correct = 0
    s4_gold_total = s4_cat_answered = s4_cat_correct = 0
    imp_answered = imp_correct = 0

    for gold in gold_records:
        iid = str(gold["inquiry_id"])
        stratum = str(gold["stratum"])
        has_pred = iid in predictions_by_id and predictions_by_id[iid] is not None
        pred = predictions_by_id.get(iid) or {}

        sc = stratum_counts.setdefault(
            stratum,
            {
                "n": 0,
                "n_eval": 0,
                "n_miss": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "core_fp_rec": 0,
                "any_fp_rec": 0,
            },
        )
        sc["n"] += 1
        if stratum == "stratum_4_uncategorized":
            s4_gold_total += 1

        if not has_pred:
            missing_ids.append(iid)
            sc["n_miss"] += 1
            # Count any gold entities as FN so recall reflects missing predictions,
            # without inflating empty-gold / negative-control denominators!
            for pred_key, gold_key in ENTITY_FIELD_MAP.items():
                g_set = _norm_set(pred_key, gold.get(gold_key))
                entity_counts[pred_key]["fn"] += len(g_set)
                sc["fn"] += len(g_set)
            continue

        sc["n_eval"] += 1
        rec_core_fp = False
        rec_any_fp = False

        for pred_key, gold_key in ENTITY_FIELD_MAP.items():
            g_set = _norm_set(pred_key, gold.get(gold_key))
            p_set = _norm_set(pred_key, pred.get(pred_key))

            tp = len(g_set & p_set)
            fp = len(p_set - g_set)
            fn = len(g_set - p_set)

            ec = entity_counts[pred_key]
            ec["tp"] += tp
            ec["fp"] += fp
            ec["fn"] += fn
            if not g_set:
                ec["empty_gold"] += 1
                if fp > 0:
                    ec["empty_fp"] += 1

            sc["tp"] += tp
            sc["fp"] += fp
            sc["fn"] += fn
            if fp > 0:
                rec_any_fp = True
                if pred_key in CORE_ID_FIELDS:
                    rec_core_fp = True

        if rec_core_fp:
            sc["core_fp_rec"] += 1
        if rec_any_fp:
            sc["any_fp_rec"] += 1

        if "predicted_category" in pred and pred["predicted_category"] is not None:
            cat_answered += 1
            is_match = str(pred["predicted_category"]).strip() == str(gold["expected_category"])
            if is_match:
                cat_correct += 1
            if stratum == "stratum_4_uncategorized":
                s4_cat_answered += 1
                if is_match:
                    s4_cat_correct += 1

        if "has_implicit_purchase_ref" in pred and pred["has_implicit_purchase_ref"] is not None:
            imp_answered += 1
            if bool(pred["has_implicit_purchase_ref"]) == bool(gold["has_implicit_purchase_ref"]):
                imp_correct += 1

    if strict_coverage and missing_ids:
        raise ValueError(
            f"Missing predictions for {len(missing_ids)} gold inquiries "
            f"(first 5: {missing_ids[:5]})"
        )

    n_total = len(gold_records)
    n_missing = len(missing_ids)
    n_evaluated = n_total - n_missing

    by_entity: dict[str, EntityMetrics] = {}
    for field, ec in entity_counts.items():
        p, r, f1 = _safe_prf(ec["tp"], ec["fp"], ec["fn"])
        fpr = (ec["empty_fp"] / ec["empty_gold"]) if ec["empty_gold"] > 0 else None
        by_entity[field] = EntityMetrics(
            tp=ec["tp"],
            fp=ec["fp"],
            fn=ec["fn"],
            precision=p,
            recall=r,
            f1=f1,
            empty_gold_records=ec["empty_gold"],
            empty_gold_fp_records=ec["empty_fp"],
            false_positive_rate_on_empty=fpr,
        )

    def _aggregate_fields(fields: tuple[str, ...]) -> EntityMetrics:
        tp = sum(entity_counts[f]["tp"] for f in fields)
        fp = sum(entity_counts[f]["fp"] for f in fields)
        fn = sum(entity_counts[f]["fn"] for f in fields)
        empty_gold = sum(entity_counts[f]["empty_gold"] for f in fields)
        empty_fp = sum(entity_counts[f]["empty_fp"] for f in fields)
        p, r, f1 = _safe_prf(tp, fp, fn)
        fpr = (empty_fp / empty_gold) if empty_gold > 0 else None
        return EntityMetrics(
            tp=tp,
            fp=fp,
            fn=fn,
            precision=p,
            recall=r,
            f1=f1,
            empty_gold_records=empty_gold,
            empty_gold_fp_records=empty_fp,
            false_positive_rate_on_empty=fpr,
        )

    core_micro = _aggregate_fields(CORE_ID_FIELDS)
    overall_micro = _aggregate_fields(tuple(ENTITY_FIELD_MAP.keys()))

    by_stratum: dict[str, StratumMetrics] = {}
    for stratum, sc in stratum_counts.items():
        p, r, f1 = (
            _safe_prf(sc["tp"], sc["fp"], sc["fn"])
            if sc["n_eval"] > 0
            else (0.0, 0.0, 0.0)
        )
        n_eval = sc["n_eval"]
        by_stratum[stratum] = StratumMetrics(
            stratum=stratum,
            n_records=sc["n"],
            n_evaluated=n_eval,
            n_missing=sc["n_miss"],
            tp=sc["tp"],
            fp=sc["fp"],
            fn=sc["fn"],
            precision=p,
            recall=r,
            f1=f1,
            core_id_fp_records=sc["core_fp_rec"],
            core_id_fabrication_rate=(sc["core_fp_rec"] / n_eval) if n_eval > 0 else None,
            any_entity_fp_records=sc["any_fp_rec"],
            any_entity_fp_rate=(sc["any_fp_rec"] / n_eval) if n_eval > 0 else None,
        )

    s6 = by_stratum.get("stratum_6_negative_control")
    s6_core_fab = s6.core_id_fabrication_rate if s6 else None
    s6_any_fp = s6.any_entity_fp_rate if s6 else None

    return ExtractionEvalReport(
        n_records=n_total,
        n_evaluated=n_evaluated,
        n_missing=n_missing,
        coverage_rate=(n_evaluated / n_total) if n_total > 0 else 0.0,
        missing_prediction_ids=missing_ids,
        by_entity=by_entity,
        core_ids_micro=core_micro,
        overall_micro=overall_micro,
        by_stratum=by_stratum,
        stratum6_core_id_fabrication_rate=s6_core_fab,
        stratum6_any_entity_fp_rate=s6_any_fp,
        category_accuracy=(cat_correct / n_total) if (cat_answered > 0 and n_total > 0) else None,
        category_coverage=(cat_answered / n_total) if n_total > 0 else 0.0,
        stratum4_category_accuracy=(
            (s4_cat_correct / s4_gold_total)
            if (s4_cat_answered > 0 and s4_gold_total > 0)
            else None
        ),
        implicit_purchase_ref_accuracy=(
            (imp_correct / n_total) if (imp_answered > 0 and n_total > 0) else None
        ),
        implicit_purchase_ref_coverage=(imp_answered / n_total) if n_total > 0 else 0.0,
    )


def evaluate_regex_baseline(
    gold_path: Path = DEFAULT_GOLD_PATH,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> ExtractionEvalReport:
    """Run the regex + conservative product dictionary baseline on the 300 gold items."""
    root = Path(data_root)
    gold_records = load_gold_300(gold_path)
    gold_ids = {str(g["inquiry_id"]) for g in gold_records}

    inquiries = load_inquiries_jsonl(root / "06_customer_support/inquiries.jsonl")
    store_names = load_retail_store_names(root)
    products_df = pd.read_csv(root / "01_retail_ec/products.csv")

    preds: dict[str, dict[str, Any]] = {}
    for rec in inquiries:
        iid = str(rec["inquiry_id"])
        if iid not in gold_ids:
            continue
        combined = f"{rec.get('subject') or ''}\n{rec.get('body') or ''}"
        ent = extract_inquiry_entities(combined, store_names=store_names, products_df=products_df)
        merged_stores = list(ent["store_ids"])
        for extra_store in ent["standalone_store_ids"] + ent["pos_derived_store_ids"]:
            if extra_store not in merged_stores:
                merged_stores.append(extra_store)
        preds[iid] = {
            "order_ids": ent["order_ids"],
            "lot_nos": ent["lot_nos"],
            "partial_lot_nos": ent["partial_lot_nos"],
            "store_ids": merged_stores,
            "product_ids": [pid for pid, _, _ in ent["product_hits"]],
        }

    return evaluate_predictions(gold_records, preds, strict_coverage=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate regex baseline (or JSONL predictions) against inquiry_gold_300.jsonl."
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Optional JSONL file of model predictions keyed by inquiry_id.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    if args.predictions is not None:
        gold_records = load_gold_300(args.gold)
        preds: dict[str, dict[str, Any]] = {}
        with args.predictions.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    item = json.loads(line)
                    preds[str(item["inquiry_id"])] = item
        report = evaluate_predictions(gold_records, preds)
    else:
        report = evaluate_regex_baseline(gold_path=args.gold, data_root=args.data_root)

    if args.as_json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return

    def _fmt_opt(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "N/A"

    print(
        f"=== Extraction Evaluation Report "
        f"(evaluated={report.n_evaluated}/{report.n_records}, missing={report.n_missing}) ==="
    )
    print(
        f"Core IDs (order/lot/partial/store) Micro: "
        f"P={report.core_ids_micro.precision:.4f} "
        f"R={report.core_ids_micro.recall:.4f} "
        f"F1={report.core_ids_micro.f1:.4f} "
        f"(TP={report.core_ids_micro.tp}, FP={report.core_ids_micro.fp}, "
        f"FN={report.core_ids_micro.fn})"
    )
    print(
        f"All Entities (+product_ids) Micro:        "
        f"P={report.overall_micro.precision:.4f} "
        f"R={report.overall_micro.recall:.4f} "
        f"F1={report.overall_micro.f1:.4f} "
        f"(TP={report.overall_micro.tp}, FP={report.overall_micro.fp}, "
        f"FN={report.overall_micro.fn})"
    )
    print(
        f"Stratum 6 Negative-Control Fabrication Rate: "
        f"core_ids={_fmt_opt(report.stratum6_core_id_fabrication_rate)}, "
        f"any_entity={_fmt_opt(report.stratum6_any_entity_fp_rate)}"
    )
    print("\n--- By Entity Type ---")
    for field, m in report.by_entity.items():
        print(
            f"  {field:16s}: TP={m.tp:3d} FP={m.fp:2d} FN={m.fn:3d} | "
            f"P={m.precision:.4f} R={m.recall:.4f} F1={m.f1:.4f} | "
            f"Empty-FPR={_fmt_opt(m.false_positive_rate_on_empty)}"
        )
    print("\n--- By Stratum ---")
    for st, sm in report.by_stratum.items():
        print(
            f"  {st:28s} (eval={sm.n_evaluated:2d}/{sm.n_records:2d}): "
            f"TP={sm.tp:3d} FP={sm.fp:2d} FN={sm.fn:3d} | "
            f"P={sm.precision:.4f} R={sm.recall:.4f} F1={sm.f1:.4f} | "
            f"CoreFab={_fmt_opt(sm.core_id_fabrication_rate)}"
        )


if __name__ == "__main__":
    main()
