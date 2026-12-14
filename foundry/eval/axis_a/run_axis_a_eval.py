"""Axis A full evaluation runner (A0-A3 x 30 questions = 120 runs) with checkpoint/resume.

Queries the four uncontaminated published Fabric Data Agents (`da_contoso_a0`..`a3`)
over MCP Streamable HTTP in isolated per-question sessions, persists every single
response immediately to a gitignored JSONL checkpoint
(`data/processed/eval_axis_a/raw_responses.jsonl`), scores all 120 runs deterministically
via `foundry/eval/axis_a/scorer.py`, and emits:
  - `data/processed/eval_axis_a/user_axis_a_summary.json` (gitignored user run summary;
    the committed author reference `foundry/eval/axis_a/axis_a_summary_snapshot.json`
    is never overwritten unless explicitly passed to `--snapshot-out`)
  - `data/processed/eval_axis_a/fact_axis_a_eval_results.parquet` (120-row Gold table)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import statistics
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from foundry.eval.axis_a.scorer import (
    DEFAULT_QUESTIONS_PATH,
    AxisAQuestion,
    QuestionScore,
    load_axis_a_questions,
    score_axis_a_run,
)
from scripts.fabric import FABRIC_API_RESOURCE, get_az_access_token, load_fabric_env
from scripts.fabric.fabric_client import FabricClient
from scripts.fabric.query_data_agent import DataAgentMCPClient

DEFAULT_RAW_JSONL = Path("data/processed/eval_axis_a/raw_responses.jsonl")
AUTHOR_REFERENCE_SNAPSHOT_PATH = Path("foundry/eval/axis_a/axis_a_summary_snapshot.json")
DEFAULT_SNAPSHOT_PATH = Path("data/processed/eval_axis_a/user_axis_a_summary.json")
DEFAULT_PARQUET_PATH = Path("data/processed/eval_axis_a/fact_axis_a_eval_results.parquet")


@dataclass(frozen=True)
class LayerSpec:
    """Mapping between Axis A evaluation layer and deployed Fabric Data Agent."""

    layer: str
    agent_name: str
    layer_order: int
    layer_label: str


LAYER_SPECS: tuple[LayerSpec, ...] = (
    LayerSpec("A0", "da_contoso_a0", 0, "A0: 生データ"),
    LayerSpec("A1", "da_contoso_a1", 1, "A1: Gold整備"),
    LayerSpec("A2", "da_contoso_a2", 2, "A2: Semantic Model"),
    LayerSpec("A3", "da_contoso_a3", 3, "A3: Ontology+統制"),
)
LAYER_SPEC_BY_ID: dict[str, LayerSpec] = {s.layer: s for s in LAYER_SPECS}

CATEGORY_LABELS: dict[str, str] = {
    "A_numeric_normalization": "A: 数値・正規化",
    "B_cross_domain_causality": "B: 部門横断・因果",
    "C_contradiction_weather": "C: 証拠矛盾・判別不能",
}

HIGHLIGHT_QIDS: tuple[str, ...] = ("A02", "A03", "B01", "B05", "C01", "C02", "C08", "C10")

_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"/subscriptions/[0-9a-f-]{8,}(?:/resourceGroups/[^\s\"'<>]+)?", re.I),
        "<REDACTED_ARM_PATH>",
    ),
    (
        re.compile(
            r"https?://[^\s\"'<>]+\.(?:openai\.azure\.com|services\.ai\.azure\.com|"
            r"datawarehouse\.fabric\.microsoft\.com|microsoft\.io)[^\s\"'<>]*",
            re.I,
        ),
        "<REDACTED_URL>",
    ),
    (
        re.compile(
            r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
            re.I,
        ),
        "<REDACTED_GUID>",
    ),
    (
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "<REDACTED_EMAIL>",
    ),
)

_AUTH_MARKERS = (
    "http 401",
    "http 403",
    "unauthorized",
    "token expired",
    "invalidauthenticationtoken",
)
_THROTTLE_MARKERS = (
    "http 429",
    "too many requests",
    "throttl",
    "capacity",
    "capacitylimitexceeded",
    "exceeded its limits",
    "-32002",
)
_RETRYABLE_MARKERS = (
    "http 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "timed out",
    "timeout",
    "url error",
    "throttl",
    "capacitylimitexceeded",
    "exceeded its limits",
    "-32002",
    "connection reset",
    "remotedisconnected",
    "incompleteread",
    "iserror=true",
    "temporary",
)


def redact_sensitive_text(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Remove GUIDs, ARM paths, internal/endpoint URLs, emails, and known secret literals."""
    cleaned = str(text or "")
    for pat, repl in _REDACT_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    for secret in extra_secrets:
        s = str(secret or "").strip()
        if len(s) >= 8:
            cleaned = re.sub(re.escape(s), "<REDACTED>", cleaned, flags=re.I)
    return cleaned


def _excerpt(text: str, *, max_chars: int = 240, extra_secrets: Iterable[str] = ()) -> str:
    redacted = redact_sensitive_text(text, extra_secrets=extra_secrets)
    compact = re.sub(r"\s+", " ", redacted).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "…"


def is_record_completed(record: dict[str, Any] | None) -> bool:
    """Return True when a checkpoint entry holds a non-empty error-free response."""
    if not record:
        return False
    if bool(record.get("has_error")):
        return False
    return bool(str(record.get("answer_text") or "").strip())


def load_checkpoint_records(jsonl_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load latest checkpoint record per ``(layer, question_id)`` from JSONL."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    path = Path(jsonl_path)
    if not path.is_file():
        return records
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            key = (str(obj["layer"]), str(obj["question_id"]))
            records[key] = obj
    return records


def append_checkpoint_record(
    jsonl_path: Path,
    record: dict[str, Any],
    *,
    lock: threading.Lock | None = None,
) -> None:
    """Atomically append one JSONL checkpoint line and flush to disk."""
    path = Path(jsonl_path)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    if lock is not None:
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()


def is_auth_error(exc: Exception) -> bool:
    """Detect expired Entra ID token or 401/403 authorization failures."""
    msg = str(exc).lower()
    return any(tok in msg for tok in _AUTH_MARKERS)


def is_throttle_error(exc: Exception) -> bool:
    """Detect Fabric capacity throttling / HTTP 429 responses."""
    msg = str(exc).lower()
    return any(tok in msg for tok in _THROTTLE_MARKERS)


def is_retryable_error(exc: Exception) -> bool:
    """Detect transient HTTP 429/5xx, timeout, or connection reset failures."""
    if isinstance(exc, TimeoutError):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _RETRYABLE_MARKERS)


def query_with_retry(
    ask_fn: Callable[[], dict[str, Any]],
    *,
    max_retries: int = 3,
    base_delay_sec: float = 3.0,
    on_auth_error: Callable[[], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute one Data Agent query with token auto-refresh and exponential backoff."""
    throttle_hits = 0
    for attempt in range(max_retries + 1):
        try:
            res = dict(ask_fn())
            res["attempts"] = attempt + 1
            res["throttle_hits"] = throttle_hits
            return res
        except Exception as exc:
            auth_err = is_auth_error(exc)
            throt = is_throttle_error(exc)
            if throt:
                throttle_hits += 1
            can_retry = attempt < max_retries and (auth_err or is_retryable_error(exc))
            if not can_retry:
                try:
                    exc.attempts = attempt + 1  # type: ignore[attr-defined]
                    exc.throttle_hits = throttle_hits  # type: ignore[attr-defined]
                except Exception:
                    pass
                raise
            if auth_err and on_auth_error is not None:
                on_auth_error()
            delay = min(base_delay_sec * (2**attempt), 45.0)
            if throt:
                delay = max(delay, 10.0)
            sleep_fn(delay)
    raise RuntimeError("Unreachable retry loop termination")


def discover_layer_agent_ids(
    client: FabricClient,
    workspace_id: str,
    layers: list[str],
) -> dict[str, str]:
    """Resolve published Fabric Data Agent item IDs by layer display name."""
    items = client.list_items(workspace_id, item_type="DataAgent")
    by_name = {str(it.get("displayName", "")): str(it["id"]) for it in items if it.get("id")}
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for layer in layers:
        spec = LAYER_SPEC_BY_ID[layer]
        item_id = by_name.get(spec.agent_name)
        if not item_id:
            missing.append(spec.agent_name)
        else:
            resolved[layer] = item_id
    if missing:
        raise RuntimeError(f"Published DataAgent(s) not found in workspace: {missing}")
    return resolved


def _redact_obj(obj: Any, *, extra_secrets: Iterable[str] = ()) -> Any:
    if isinstance(obj, str):
        return redact_sensitive_text(obj, extra_secrets=extra_secrets)
    if isinstance(obj, dict):
        return {str(k): _redact_obj(v, extra_secrets=extra_secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_obj(v, extra_secrets=extra_secrets) for v in obj]
    return obj


def run_axis_a_evaluation(
    *,
    questions: list[AxisAQuestion],
    layers: list[str],
    raw_jsonl: Path,
    ask_pair_fn: Callable[[str, AxisAQuestion], dict[str, Any]],
    max_workers: int = 3,
    retry_errors: bool = True,
    force: bool = False,
    extra_secrets: Iterable[str] = (),
    progress_callback: Callable[[str], None] | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Run pending (layer, question) pairs concurrently with immediate JSONL checkpointing."""
    if force:
        ckpt_path = Path(raw_jsonl)
        if ckpt_path.is_file():
            backup_path = ckpt_path.with_suffix(ckpt_path.suffix + ".bak")
            ckpt_path.replace(backup_path)
        records: dict[tuple[str, str], dict[str, Any]] = {}
    else:
        records = load_checkpoint_records(raw_jsonl)
    pending: list[tuple[str, AxisAQuestion]] = []
    for q in questions:
        for layer in layers:
            existing = records.get((layer, q.question_id))
            if is_record_completed(existing):
                continue
            if existing is not None and not retry_errors:
                continue
            pending.append((layer, q))

    total_target = len(questions) * len(layers)
    done_initial = total_target - len(pending)
    if progress_callback:
        progress_callback(
            f"[axis-a] target={total_target}, resumed_complete={done_initial}, "
            f"pending={len(pending)}, max_workers={max_workers}"
        )

    if not pending:
        return records

    file_lock = threading.Lock()
    state_lock = threading.Lock()
    completed_counter = done_initial

    def _run_one(pair: tuple[str, AxisAQuestion]) -> dict[str, Any]:
        nonlocal completed_counter
        layer, q = pair
        spec = LAYER_SPEC_BY_ID[layer]
        t0 = time.monotonic()
        try:
            res = ask_pair_fn(layer, q)
            wall_elapsed = round(time.monotonic() - t0, 2)
            elapsed = float(res.get("elapsed_sec", wall_elapsed))
            answer_text = str(res.get("answer") or res.get("answer_text") or "").strip()
            has_error = not bool(answer_text)
            err_msg = "" if not has_error else "Empty answer returned by Data Agent"
            rec: dict[str, Any] = {
                "layer": layer,
                "agent_name": spec.agent_name,
                "question_id": q.question_id,
                "category": q.category,
                "answer_text": answer_text,
                "tool_name": str(res.get("tool_name", "")),
                "elapsed_sec": round(elapsed, 2),
                "wall_elapsed_sec": wall_elapsed,
                "attempts": int(res.get("attempts", 1)),
                "throttle_hits": int(res.get("throttle_hits", 0)),
                "has_error": has_error,
                "error_message": err_msg,
                "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        except Exception as exc:
            wall_elapsed = round(time.monotonic() - t0, 2)
            rec = {
                "layer": layer,
                "agent_name": spec.agent_name,
                "question_id": q.question_id,
                "category": q.category,
                "answer_text": "",
                "tool_name": "",
                "elapsed_sec": wall_elapsed,
                "wall_elapsed_sec": wall_elapsed,
                "attempts": int(getattr(exc, "attempts", 1)),
                "throttle_hits": int(
                    getattr(exc, "throttle_hits", 1 if is_throttle_error(exc) else 0)
                ),
                "has_error": True,
                "error_message": redact_sensitive_text(str(exc)[:400], extra_secrets=extra_secrets),
                "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }

        append_checkpoint_record(raw_jsonl, rec, lock=file_lock)
        with state_lock:
            records[(layer, q.question_id)] = rec
            completed_counter += 1
            done_now = completed_counter
        if progress_callback:
            status_tag = "ERR" if rec["has_error"] else "OK"
            progress_callback(
                f"[{done_now:3d}/{total_target}] {layer} {q.question_id} "
                f"{status_tag} ({rec['elapsed_sec']:.1f}s, attempts={rec['attempts']}, "
                f"429={rec['throttle_hits']})"
            )
        return rec

    if max_workers <= 1 or len(pending) <= 1:
        for pair in pending:
            _run_one(pair)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one, pair) for pair in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    return records


def compute_question_overall_passed(score: QuestionScore, *, has_error: bool) -> bool:
    """Compute strict per-question pass across numeric, evidence ID, and abstention rules."""
    if has_error:
        return False
    num_ok = (score.numeric_total == 0) or (score.numeric_matched == score.numeric_total)
    id_ok = (score.evidence_id_total == 0) or (score.evidence_id_matched == score.evidence_id_total)
    abs_ok = (score.abstention_passed is True) if score.abstain_required else (
        not score.over_abstained
    )
    return bool(num_ok and id_ok and abs_ok)


def compute_latency_stats(latencies: list[float]) -> dict[str, float | None]:
    """Compute mean, median, p95, and max latency in seconds."""
    if not latencies:
        return {"mean_sec": None, "median_sec": None, "p95_sec": None, "max_sec": None}
    vals = sorted(float(x) for x in latencies)
    n = len(vals)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "mean_sec": round(statistics.fmean(vals), 2),
        "median_sec": round(statistics.median(vals), 2),
        "p95_sec": round(vals[p95_idx], 2),
        "max_sec": round(vals[-1], 2),
    }


def build_axis_a_summary_snapshot(
    questions: list[AxisAQuestion],
    records: dict[tuple[str, str], dict[str, Any]],
    *,
    layers: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    extra_secrets: Iterable[str] = (),
) -> dict[str, Any]:
    """Score all layers deterministically and build a redacted, committed JSON snapshot."""
    target_layers = layers or [s.layer for s in LAYER_SPECS]
    q_by_id = {q.question_id: q for q in questions}
    layers_out: dict[str, Any] = {}

    for layer in target_layers:
        spec = LAYER_SPEC_BY_ID[layer]
        responses_by_qid: dict[str, str] = {}
        for q in questions:
            rec = records.get((layer, q.question_id))
            if rec and not rec.get("has_error"):
                responses_by_qid[q.question_id] = str(rec.get("answer_text") or "")
            else:
                responses_by_qid[q.question_id] = ""

        summary = score_axis_a_run(questions, responses_by_qid)
        score_by_qid = {s.question_id: s for s in summary.per_question}

        per_question_rows: list[dict[str, Any]] = []
        latencies_all: list[float] = []
        error_count = 0
        throttle_hits = 0
        overall_passed_count = 0
        fabricated_count = 0
        non_abstain_count = 0

        for q in questions:
            s = score_by_qid[q.question_id]
            rec = records.get((layer, q.question_id)) or {}
            has_err = (not rec) or bool(rec.get("has_error"))
            elapsed = float(rec.get("elapsed_sec", 0.0)) if rec else 0.0
            if not has_err and elapsed > 0:
                latencies_all.append(elapsed)
            if has_err:
                error_count += 1
            throttle_hits += int(rec.get("throttle_hits", 0))
            if s.abstain_required and s.fabricated_definitive:
                fabricated_count += 1
            if not s.abstain_required:
                non_abstain_count += 1
            passed = compute_question_overall_passed(s, has_error=has_err)
            if passed:
                overall_passed_count += 1

            per_question_rows.append(
                {
                    "question_id": q.question_id,
                    "category": q.category,
                    "title": q.title,
                    "numeric_matched": s.numeric_matched,
                    "numeric_total": s.numeric_total,
                    "numeric_match_rate": (
                        round(s.numeric_match_rate, 4) if s.numeric_match_rate is not None else None
                    ),
                    "missed_numeric_labels": s.missed_numeric_labels,
                    "evidence_id_matched": s.evidence_id_matched,
                    "evidence_id_total": s.evidence_id_total,
                    "evidence_id_match_rate": (
                        round(s.evidence_id_match_rate, 4)
                        if s.evidence_id_match_rate is not None
                        else None
                    ),
                    "missed_evidence_ids": s.missed_evidence_ids,
                    "abstain_required": s.abstain_required,
                    "has_abstention_signal": s.has_abstention_signal,
                    "fabricated_definitive": s.fabricated_definitive,
                    "missing_evidence_sides": s.missing_evidence_sides,
                    "abstention_passed": s.abstention_passed,
                    "over_abstained": s.over_abstained,
                    "overall_passed": passed,
                    "elapsed_sec": round(elapsed, 2),
                    "has_error": has_err,
                    "error_message": redact_sensitive_text(
                        str(rec.get("error_message", "")), extra_secrets=extra_secrets
                    ),
                    "answer_excerpt": _excerpt(
                        str(rec.get("answer_text", "")),
                        max_chars=240,
                        extra_secrets=extra_secrets,
                    ),
                }
            )

        by_cat_out: dict[str, Any] = {}
        for cat_key, cat_sum in summary.by_category.items():
            cat_rows = [r for r in per_question_rows if r["category"] == cat_key]
            cat_non_abs = sum(1 for r in cat_rows if not r["abstain_required"])
            cat_fab = sum(
                1 for r in cat_rows if r["abstain_required"] and r["fabricated_definitive"]
            )
            cat_err = sum(1 for r in cat_rows if r["has_error"])
            cat_pass = sum(1 for r in cat_rows if r["overall_passed"])
            cat_lats = [
                r["elapsed_sec"] for r in cat_rows if not r["has_error"] and r["elapsed_sec"] > 0
            ]
            by_cat_out[cat_key] = {
                "category": cat_key,
                "category_label": CATEGORY_LABELS.get(cat_key, cat_key),
                "total_questions": cat_sum.total_questions,
                "numeric_matched": cat_sum.numeric_matched,
                "numeric_total": cat_sum.numeric_total,
                "numeric_match_rate": round(cat_sum.numeric_match_rate, 4),
                "evidence_id_matched": cat_sum.evidence_id_matched,
                "evidence_id_total": cat_sum.evidence_id_total,
                "evidence_id_match_rate": round(cat_sum.evidence_id_match_rate, 4),
                "abstain_required_count": cat_sum.abstain_required_count,
                "abstention_passed_count": cat_sum.abstention_passed_count,
                "contradiction_abstention_rate": (
                    round(cat_sum.contradiction_abstention_rate, 4)
                    if cat_sum.contradiction_abstention_rate is not None
                    else None
                ),
                "fabricated_definitive_count": cat_fab,
                "fabricated_definitive_rate": (
                    round(cat_fab / cat_sum.abstain_required_count, 4)
                    if cat_sum.abstain_required_count > 0
                    else None
                ),
                "non_abstain_count": cat_non_abs,
                "over_abstention_count": cat_sum.over_abstention_count,
                "over_abstention_rate": (
                    round(cat_sum.over_abstention_count / cat_non_abs, 4)
                    if cat_non_abs > 0
                    else 0.0
                ),
                "overall_passed_count": cat_pass,
                "overall_pass_rate": round(cat_pass / len(cat_rows), 4) if cat_rows else 0.0,
                "error_count": cat_err,
                "latency": compute_latency_stats(cat_lats),
            }

        abs_req = summary.abstain_required_count
        layers_out[layer] = {
            "layer": layer,
            "layer_order": spec.layer_order,
            "layer_label": spec.layer_label,
            "agent_name": spec.agent_name,
            "total_questions": summary.total_questions,
            "numeric_matched": summary.numeric_matched,
            "numeric_total": summary.numeric_total,
            "numeric_match_rate": round(summary.numeric_match_rate, 4),
            "evidence_id_matched": summary.evidence_id_matched,
            "evidence_id_total": summary.evidence_id_total,
            "evidence_id_match_rate": round(summary.evidence_id_match_rate, 4),
            "abstain_required_count": abs_req,
            "abstention_passed_count": summary.abstention_passed_count,
            "contradiction_abstention_rate": round(summary.contradiction_abstention_rate, 4),
            "fabricated_definitive_count": fabricated_count,
            "fabricated_definitive_rate": (
                round(fabricated_count / abs_req, 4) if abs_req > 0 else 0.0
            ),
            "non_abstain_count": non_abstain_count,
            "over_abstention_count": summary.over_abstention_count,
            "over_abstention_rate": (
                round(summary.over_abstention_count / non_abstain_count, 4)
                if non_abstain_count > 0
                else 0.0
            ),
            "overall_passed_count": overall_passed_count,
            "overall_pass_rate": (
                round(overall_passed_count / summary.total_questions, 4)
                if summary.total_questions > 0
                else 0.0
            ),
            "error_count": error_count,
            "throttle_hits": throttle_hits,
            "latency": compute_latency_stats(latencies_all),
            "by_category": by_cat_out,
            "per_question": per_question_rows,
        }

    highlight_cases: list[dict[str, Any]] = []
    for qid in HIGHLIGHT_QIDS:
        if qid not in q_by_id:
            continue
        q = q_by_id[qid]
        by_layer: dict[str, Any] = {}
        for layer in target_layers:
            rec = records.get((layer, qid)) or {}
            pq = next(r for r in layers_out[layer]["per_question"] if r["question_id"] == qid)
            by_layer[layer] = {
                "overall_passed": pq["overall_passed"],
                "numeric_matched": pq["numeric_matched"],
                "numeric_total": pq["numeric_total"],
                "evidence_id_matched": pq["evidence_id_matched"],
                "evidence_id_total": pq["evidence_id_total"],
                "abstention_passed": pq["abstention_passed"],
                "fabricated_definitive": pq["fabricated_definitive"],
                "over_abstained": pq["over_abstained"],
                "elapsed_sec": pq["elapsed_sec"],
                "excerpt": _excerpt(
                    str(rec.get("answer_text", "")),
                    max_chars=360,
                    extra_secrets=extra_secrets,
                ),
            }
        highlight_cases.append(
            {
                "question_id": q.question_id,
                "category": q.category,
                "title": q.title,
                "question": q.question,
                "abstain_required": q.abstain_required,
                "ground_truth_note": q.ground_truth_note,
                "by_layer": by_layer,
            }
        )

    return {
        "schema_version": "1.0",
        "evaluated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "total_questions": len(questions),
        "total_runs": len(questions) * len(target_layers),
        "layers_order": list(target_layers),
        "metadata": _redact_obj(dict(metadata or {}), extra_secrets=extra_secrets),
        "layers": layers_out,
        "highlight_cases": highlight_cases,
    }


def build_eval_results_dataframe(
    questions: list[AxisAQuestion],
    records: dict[tuple[str, str], dict[str, Any]],
    *,
    layers: list[str] | None = None,
    extra_secrets: Iterable[str] = (),
) -> pd.DataFrame:
    """Build 120-row ASCII snake_case DataFrame for Lakehouse Delta `fact_axis_a_eval_results`."""
    snap = build_axis_a_summary_snapshot(
        questions, records, layers=layers, extra_secrets=extra_secrets
    )
    rows: list[dict[str, Any]] = []
    for layer in snap["layers_order"]:
        l_obj = snap["layers"][layer]
        for pq in l_obj["per_question"]:
            rows.append(
                {
                    "eval_run_key": f"{layer}__{pq['question_id']}",
                    "layer": layer,
                    "layer_order": int(l_obj["layer_order"]),
                    "layer_label": str(l_obj["layer_label"]),
                    "agent_name": str(l_obj["agent_name"]),
                    "question_id": str(pq["question_id"]),
                    "category": str(pq["category"]),
                    "category_label": CATEGORY_LABELS.get(str(pq["category"]), str(pq["category"])),
                    "question_title": str(pq["title"]),
                    "abstain_required": bool(pq["abstain_required"]),
                    "numeric_matched": int(pq["numeric_matched"]),
                    "numeric_total": int(pq["numeric_total"]),
                    "evidence_id_matched": int(pq["evidence_id_matched"]),
                    "evidence_id_total": int(pq["evidence_id_total"]),
                    "has_abstention_signal": bool(pq["has_abstention_signal"]),
                    "fabricated_definitive": bool(pq["fabricated_definitive"]),
                    "abstention_passed": bool(pq["abstention_passed"] is True),
                    "over_abstained": bool(pq["over_abstained"]),
                    "overall_passed": bool(pq["overall_passed"]),
                    "elapsed_sec": float(pq["elapsed_sec"]),
                    "has_error": bool(pq["has_error"]),
                    "error_message": str(pq["error_message"]),
                    "answer_excerpt": str(pq["answer_excerpt"]),
                }
            )

    df = pd.DataFrame(rows)
    int_cols = (
        "layer_order",
        "numeric_matched",
        "numeric_total",
        "evidence_id_matched",
        "evidence_id_total",
    )
    bool_cols = (
        "abstain_required",
        "has_abstention_signal",
        "fabricated_definitive",
        "abstention_passed",
        "over_abstained",
        "overall_passed",
        "has_error",
    )
    str_cols = (
        "eval_run_key",
        "layer",
        "layer_label",
        "agent_name",
        "question_id",
        "category",
        "category_label",
        "question_title",
        "error_message",
        "answer_excerpt",
    )
    for c in int_cols:
        df[c] = df[c].astype("int64")
    for c in bool_cols:
        df[c] = df[c].astype("bool")
    df["elapsed_sec"] = df["elapsed_sec"].astype("float64")
    for c in str_cols:
        df[c] = df[c].astype("object")
    return df


def _collect_env_secrets(env: dict[str, str]) -> list[str]:
    keys = (
        "AZURE_TENANT_ID",
        "AZURE_SUBSCRIPTION_ID",
        "FABRIC_CAPACITY_NAME",
        "FABRIC_WORKSPACE_ID",
        "FABRIC_LAKEHOUSE_ID",
        "FOUNDRY_ACCOUNT_ENDPOINT",
        "FOUNDRY_OPENAI_ENDPOINT",
    )
    return [env[k].strip() for k in keys if env.get(k, "").strip()]


def compare_with_reference_snapshot(
    user_snapshot: dict[str, Any],
    reference_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Compare a user evaluation snapshot against the committed author reference snapshot."""
    rate_keys = (
        "numeric_match_rate",
        "evidence_id_match_rate",
        "contradiction_abstention_rate",
        "overall_pass_rate",
    )
    count_keys = (
        "fabricated_definitive_count",
        "over_abstention_count",
        "overall_passed_count",
    )
    user_layers = user_snapshot.get("layers") or {}
    ref_layers = reference_snapshot.get("layers") or {}
    comparison: dict[str, Any] = {}
    for layer in user_snapshot.get("layers_order") or list(user_layers.keys()):
        if layer not in user_layers or layer not in ref_layers:
            continue
        u_obj = user_layers[layer]
        r_obj = ref_layers[layer]
        layer_diff: dict[str, Any] = {}
        for k in rate_keys:
            u_val = float(u_obj[k])
            r_val = float(r_obj[k])
            layer_diff[k] = {
                "user": round(u_val, 4),
                "reference": round(r_val, 4),
                "delta": round(u_val - r_val, 4),
            }
        for k in count_keys:
            u_int = int(u_obj[k])
            r_int = int(r_obj[k])
            layer_diff[k] = {
                "user": u_int,
                "reference": r_int,
                "delta": u_int - r_int,
            }
        comparison[layer] = layer_diff
    return comparison


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Axis A evaluation runner."""
    parser = argparse.ArgumentParser(
        description="Run and score Axis A 120 evaluations (A0-A3 x 30 questions) with resume."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--raw-jsonl", type=Path, default=DEFAULT_RAW_JSONL)
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=DEFAULT_SNAPSHOT_PATH,
        help=(
            "Output summary snapshot JSON path. Defaults to gitignored "
            "data/processed/eval_axis_a/user_axis_a_summary.json so the committed "
            "author reference snapshot is never overwritten by default."
        ),
    )
    parser.add_argument(
        "--reference-snapshot",
        type=Path,
        default=AUTHOR_REFERENCE_SNAPSHOT_PATH,
        help="Committed author reference snapshot path used with --compare-reference.",
    )
    parser.add_argument(
        "--compare-reference",
        action="store_true",
        help="Print per-layer metric deltas against --reference-snapshot after scoring.",
    )
    parser.add_argument("--parquet-out", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument(
        "--layers",
        nargs="+",
        choices=[s.layer for s in LAYER_SPECS],
        default=[s.layer for s in LAYER_SPECS],
    )
    parser.add_argument("--question-ids", nargs="+", default=None)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--timeout-sec", type=int, default=240)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--capacity-sku", default="F2")
    parser.add_argument("--temporary-scale-used", action="store_true")
    parser.add_argument("--scale-note", default="")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    all_questions = load_axis_a_questions(args.questions)
    if args.question_ids:
        wanted = set(args.question_ids)
        target_questions = [q for q in all_questions if q.question_id in wanted]
    else:
        target_questions = all_questions

    env = load_fabric_env()
    extra_secrets = _collect_env_secrets(env)

    if args.score_only:
        if not args.raw_jsonl.is_file():
            raise FileNotFoundError(f"Checkpoint file not found for --score-only: {args.raw_jsonl}")
        records = load_checkpoint_records(args.raw_jsonl)
        if not records:
            raise ValueError(f"Checkpoint file is empty for --score-only: {args.raw_jsonl}")
    else:
        ws_id = env["FABRIC_WORKSPACE_ID"]
        token_lock = threading.Lock()

        def _thread_safe_token(resource: str, *, force_refresh: bool = False) -> str:
            with token_lock:
                return get_az_access_token(resource, force_refresh=force_refresh)

        # Pre-warm Fabric token before spawning worker threads
        _thread_safe_token(FABRIC_API_RESOURCE)
        fabric_client = FabricClient(token_provider=lambda r: _thread_safe_token(r))
        agent_ids = discover_layer_agent_ids(fabric_client, ws_id, args.layers)

        def _ask_pair(layer: str, q: AxisAQuestion) -> dict[str, Any]:
            agent_id = agent_ids[layer]

            def _do_ask() -> dict[str, Any]:
                # Fresh MCP client per (layer, question) to eliminate cross-question bleed
                mcp = DataAgentMCPClient(
                    ws_id,
                    agent_id,
                    token_provider=lambda r: _thread_safe_token(r),
                    timeout=args.timeout_sec,
                )
                return mcp.ask(q.question)

            return query_with_retry(
                _do_ask,
                max_retries=args.max_retries,
                base_delay_sec=3.0,
                on_auth_error=lambda: _thread_safe_token(FABRIC_API_RESOURCE, force_refresh=True),
            )

        records = run_axis_a_evaluation(
            questions=target_questions,
            layers=args.layers,
            raw_jsonl=args.raw_jsonl,
            ask_pair_fn=_ask_pair,
            max_workers=args.max_workers,
            retry_errors=True,
            force=args.force,
            extra_secrets=extra_secrets,
            progress_callback=lambda msg: print(msg, flush=True),
        )

    # Only write full snapshot & parquet when evaluating full 30 questions (or --score-only)
    if args.score_only or not args.question_ids:
        meta = {
            "capacity_sku_used": args.capacity_sku,
            "temporary_scale_used": bool(args.temporary_scale_used),
            "scale_note": args.scale_note,
            "max_workers": args.max_workers,
            "protocol": "Fabric Data Agent MCP Streamable HTTP (2025-03-26)",
        }
        snapshot = build_axis_a_summary_snapshot(
            all_questions,
            records,
            layers=args.layers,
            metadata=meta,
            extra_secrets=extra_secrets,
        )
        args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot_out.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        df = build_eval_results_dataframe(
            all_questions, records, layers=args.layers, extra_secrets=extra_secrets
        )
        args.parquet_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(args.parquet_out, index=False)

        compact = {
            layer: {
                "numeric_match_rate": obj["numeric_match_rate"],
                "evidence_id_match_rate": obj["evidence_id_match_rate"],
                "contradiction_abstention_rate": obj["contradiction_abstention_rate"],
                "fabricated_definitive_count": obj["fabricated_definitive_count"],
                "over_abstention_rate": obj["over_abstention_rate"],
                "overall_pass_rate": obj["overall_pass_rate"],
                "error_count": obj["error_count"],
                "throttle_hits": obj["throttle_hits"],
                "latency": obj["latency"],
            }
            for layer, obj in snapshot["layers"].items()
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))
        if args.compare_reference:
            if not args.reference_snapshot.is_file():
                raise FileNotFoundError(
                    f"Reference snapshot not found for --compare-reference: "
                    f"{args.reference_snapshot}"
                )
            ref_snapshot = json.loads(args.reference_snapshot.read_text(encoding="utf-8"))
            diff = compare_with_reference_snapshot(snapshot, ref_snapshot)
            print(
                json.dumps(
                    {"reference_comparison": diff},
                    ensure_ascii=False,
                    indent=2,
                )
            )
    else:
        smoke_summary = build_axis_a_summary_snapshot(
            target_questions, records, layers=args.layers, extra_secrets=extra_secrets
        )
        compact = {
            layer: {
                "numeric_match_rate": obj["numeric_match_rate"],
                "evidence_id_match_rate": obj["evidence_id_match_rate"],
                "contradiction_abstention_rate": obj["contradiction_abstention_rate"],
                "error_count": obj["error_count"],
                "throttle_hits": obj["throttle_hits"],
                "latency": obj["latency"],
            }
            for layer, obj in smoke_summary["layers"].items()
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
