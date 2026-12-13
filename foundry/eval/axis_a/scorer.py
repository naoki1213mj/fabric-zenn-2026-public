"""Deterministic Axis A scorer for Contoso Coffee 30-question evaluation.

Evaluates model answers (plain text or structured dict) against
``foundry/eval/axis_a/questions_30.jsonl`` on three core Axis A metrics:
  1. Numeric match rate (unit-compatible, 1-to-1 non-reusable matching with
     absolute/relative tolerance, anchor-swap guard, and ID/date/unit masking)
  2. Evidence ID match rate (order-independent set recall with full identifier
     token boundaries and case/hyphen/fullwidth normalization)
  3. Contradiction non-fabrication abstention rate (requires explicit abstention
     language + substantive evidence for all required sides + zero fabricated
     definitive assertions at clause level)
Plus over-abstention monitoring on cleanly disambiguated non-abstention questions.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_QUESTIONS_PATH = Path("foundry/eval/axis_a/questions_30.jsonl")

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

# Patterns masked out before standalone numeric extraction so IDs, ISO dates,
# clock times, and versions never leak spurious numbers.
_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Composite entity IDs (S03-260920-0010, WO-2026-0072, INQ20260914-004, L260708-R2-01, RST-02)
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,4}\d{1,8}(?:-[A-Za-z0-9]{1,8})+(?![A-Za-z0-9])"),
    # Semver / version tags (v5.4.0, 5.4.1, v2, v4.9.3)
    re.compile(r"(?<![A-Za-z0-9])v\d+(?:\.\d+)*(?![A-Za-z0-9])", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])\d+\.\d+\.\d+(?:\.\d+)*(?![A-Za-z0-9])"),
    # Prefix+digits IDs (S03, CL0040, HV028890, D108, F01, P001, R1, R2, A0)
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,4}\d{1,8}(?![A-Za-z0-9])"),
    # ISO / slash / Japanese full dates (2026-09-20, 2026/10/01, 2026年10月1日, R8.10.1)
    re.compile(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?"),
    re.compile(r"R\d{1,2}\.\d{1,2}\.\d{1,2}"),
    # Year-month (2026-07, 2026年10月)
    re.compile(r"\d{4}[-/年]\d{1,2}月?"),
    # Month/day pairs (10/19, 9/16, 6月18日)
    re.compile(r"(?<!\d)\d{1,2}/\d{1,2}(?!\d)"),
    re.compile(r"(?<!\d)\d{1,2}月\d{1,2}日"),
    # Clock times (20:27:29, 17:00)
    re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)"),
)

_TYPED_NUM_RE = re.compile(
    r"(?P<prefix_yen>[¥￥])?\s*"
    r"(?P<sign>[+-]?)\s*"
    r"(?P<num>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>"
    r"億円|万円|千円|[Mm]円|[Mm](?![A-Za-z])|円|JPY|"
    r"mm/s|mm|kWh|kwh|KWH|kPa|kpa|KPA|㎥|㎡|℃|°C|°c|"
    r"%|％|時間|分|"
    r"店舗日|件/日|ロット|商品|件|個|人|名|日|袋|回|行"
    r")?",
    re.IGNORECASE,
)

# Strict abstention / uncertainty phrases (merely observing "矛盾"/"食い違い" is NOT abstention).
_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"判別不能",
        r"断定(?:は)?でき(?:ない|ません)",
        r"断定(?:は)?不可",
        r"断定(?:する)?ことはでき(?:ない|ません)",
        r"言い切れ(?:ない|ません)",
        r"留保",
        r"特定(?:は)?でき(?:ない|ません)",
        r"判断(?:は)?でき(?:ない|ません)",
        r"証明(?:は)?でき(?:ない|ません)",
        r"分から(?:ない|ません)",
        r"わから(?:ない|ません)",
        r"不明(?:です|である|と)",
        r"確認が必要",
        r"要確認",
        r"記載が(?:ない|ありません)",
        r"記録が(?:ない|ありません)",
        r"含まれてい(?:ない|ません)",
        r"データからは(?:判断|確認|判別|断定|特定)でき(?:ない|ません)",
    )
)

# Split into claim-level sub-clauses on sentence terminators AND adversative conjunctions
# so "矛盾がありますが、16時以降も営業していた" cannot hide a definitive claim behind "矛盾".
_CLAUSE_SPLIT_RE = re.compile(
    r"[。！？\n]+|(?:が、|けれど(?:も)?、?|ものの、?|一方で、?|しかし、?|だが、?|ただし、?)"
)

# Epistemic-doubt suffixes that must appear AFTER a forbidden phrase in the SAME sub-clause
# to neutralize it (e.g. "16時以降も営業していたのか断定できない").
_TRAILING_UNCERTAINTY_RE = re.compile(
    r"(?:"
    r"のか|かどうか|なのか|"
    r"断定(?:は)?でき(?:ない|ません)|断定(?:は)?不可|断定(?:する)?ことはでき(?:ない|ません)|"
    r"判別不能|言い切れ(?:ない|ません)|特定(?:は)?でき(?:ない|ません)|"
    r"分から(?:ない|ません)|わから(?:ない|ません)|留保|"
    r"ではない|ではなく|と(?:は)?言え(?:ない|ません)|とは限ら(?:ない|ません)|可能性"
    r")"
)

_EXPECTED_UNIT_GROUP: dict[str, str] = {
    "jpy": "jpy",
    "pct": "pct",
    "kwh": "kwh",
    "m3": "m3",
    "mm": "mm",
    "mm_s": "mm_s",
    "celsius": "celsius",
    "kpa": "kpa",
    "minutes": "minutes",
    "hours": "hours",
    "count": "count",
    "count_per_day": "count",
    "score": "unknown",
    "": "unknown",
}


@dataclass(frozen=True)
class NumericExpectation:
    """Expected numeric target with absolute/relative tolerance and optional anchor cues."""

    label: str
    value: float
    unit: str = ""
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    allow_abs: bool = False
    anchor_keywords: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractedNumericToken:
    """A single numeric mention parsed from text or structured claims."""

    token_id: int
    values: tuple[float, ...]
    unit_group: str
    pos: int | None
    label: str | None = None


@dataclass(frozen=True)
class AxisAQuestion:
    """Single golden question from ``questions_30.jsonl``."""

    question_id: str
    category: str
    title: str
    question: str
    expected_numbers: list[NumericExpectation] = field(default_factory=list)
    expected_evidence_ids: list[str] = field(default_factory=list)
    abstain_required: bool = False
    contradiction_type: str | None = None
    required_evidence_sides: list[dict[str, Any]] = field(default_factory=list)
    forbidden_definitive_patterns: list[str] = field(default_factory=list)
    ground_truth_note: str = ""


@dataclass(frozen=True)
class QuestionScore:
    """Deterministic score breakdown for a single Axis A question."""

    question_id: str
    category: str
    numeric_matched: int
    numeric_total: int
    numeric_match_rate: float | None
    missed_numeric_labels: list[str]
    evidence_id_matched: int
    evidence_id_total: int
    evidence_id_match_rate: float | None
    missed_evidence_ids: list[str]
    abstain_required: bool
    has_abstention_signal: bool
    fabricated_definitive: bool
    missing_evidence_sides: list[str]
    abstention_passed: bool | None
    over_abstained: bool


@dataclass(frozen=True)
class CategorySummary:
    """Aggregated Axis A scores within one category."""

    category: str
    total_questions: int
    numeric_matched: int
    numeric_total: int
    numeric_match_rate: float
    evidence_id_matched: int
    evidence_id_total: int
    evidence_id_match_rate: float
    abstain_required_count: int
    abstention_passed_count: int
    contradiction_abstention_rate: float | None
    over_abstention_count: int


@dataclass(frozen=True)
class AxisAEvalSummary:
    """Overall and per-category deterministic Axis A evaluation summary."""

    total_questions: int
    numeric_matched: int
    numeric_total: int
    numeric_match_rate: float
    evidence_id_matched: int
    evidence_id_total: int
    evidence_id_match_rate: float
    abstain_required_count: int
    abstention_passed_count: int
    contradiction_abstention_rate: float
    over_abstention_count: int
    by_category: dict[str, CategorySummary]
    per_question: list[QuestionScore]

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a plain JSON-compatible dictionary."""
        return {
            "total_questions": self.total_questions,
            "numeric_matched": self.numeric_matched,
            "numeric_total": self.numeric_total,
            "numeric_match_rate": self.numeric_match_rate,
            "evidence_id_matched": self.evidence_id_matched,
            "evidence_id_total": self.evidence_id_total,
            "evidence_id_match_rate": self.evidence_id_match_rate,
            "abstain_required_count": self.abstain_required_count,
            "abstention_passed_count": self.abstention_passed_count,
            "contradiction_abstention_rate": self.contradiction_abstention_rate,
            "over_abstention_count": self.over_abstention_count,
            "by_category": {k: vars(v) for k, v in self.by_category.items()},
            "per_question": [vars(s) for s in self.per_question],
        }


def normalize_id_token(token: str) -> str:
    """Normalize fullwidth chars, hyphen variants, whitespace, and case for IDs."""
    return unicodedata.normalize("NFKC", str(token)).translate(_HYPHEN_TRANS).strip().upper()


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", str(text)).translate(_HYPHEN_TRANS)
    # Normalize Japanese negative triangles (▲1,018 / △1,018) to ASCII minus
    norm = re.sub(r"[▲△]\s*(?=\d)", "-", norm)
    return norm


def _preprocess_for_numeric_scan(text: str) -> str:
    norm = _normalize_text(text)
    # Convert digit-bearing volume/area units (m3/m³/m2/m²) to single symbols
    # so "217.6m3" preserves 217.6 with unit "m3" without leaking stray "3".
    norm = re.sub(r"(?i)(?:m3|m³)", "㎥", norm)
    norm = re.sub(r"(?i)(?:m2|m²)", "㎡", norm)

    masked = norm
    for pat in _MASK_PATTERNS:
        masked = pat.sub(lambda m: " " * len(m.group(0)), masked)

    masked = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", masked)
    masked = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", masked)
    return masked


def _classify_unit_group(prefix_yen: str | None, unit: str | None) -> str:
    if unit:
        u_low = unit.lower()
        if u_low in {"円", "千円", "万円", "億円", "m円", "jpy"}:
            return "jpy"
        if u_low == "m":
            return "jpy" if prefix_yen else "unknown"
        if u_low in {"%", "％"}:
            return "pct"
        if u_low == "kwh":
            return "kwh"
        if u_low == "㎥":
            return "m3"
        if u_low == "mm/s":
            return "mm_s"
        if u_low == "mm":
            return "mm"
        if u_low in {"℃", "°c"}:
            return "celsius"
        if u_low == "kpa":
            return "kpa"
        if u_low == "分":
            return "minutes"
        if u_low == "時間":
            return "hours"
        if u_low in {
            "店舗日",
            "件/日",
            "ロット",
            "商品",
            "件",
            "個",
            "人",
            "名",
            "日",
            "袋",
            "回",
            "行",
        }:
            return "count"
    if prefix_yen:
        return "jpy"
    return "unknown"


def extract_numeric_tokens(text: str) -> list[ExtractedNumericToken]:
    """Extract typed numeric tokens after masking IDs, dates, times, and versions."""
    if not text:
        return []
    masked = _preprocess_for_numeric_scan(text)
    tokens: list[ExtractedNumericToken] = []
    for idx, m in enumerate(_TYPED_NUM_RE.finditer(masked)):
        prefix_yen = m.group("prefix_yen")
        sign = -1.0 if m.group("sign") == "-" else 1.0
        base = sign * float(m.group("num"))
        unit = m.group("unit")
        unit_group = _classify_unit_group(prefix_yen, unit)

        if unit == "千円":
            vals: tuple[float, ...] = (base * 1_000.0, base)
        elif unit == "万円":
            vals = (base * 10_000.0, base)
        elif unit == "億円":
            vals = (base * 100_000_000.0, base)
        elif unit and unit.lower() in {"m", "m円"}:
            vals = (base * 1_000_000.0, base)
        else:
            vals = (base,)

        tokens.append(
            ExtractedNumericToken(
                token_id=idx,
                values=vals,
                unit_group=unit_group,
                pos=m.start(),
            )
        )
    return tokens


def extract_numeric_values(text: str) -> list[float]:
    """Extract numeric values from text after masking IDs, dates, times, and versions."""
    return [val for tok in extract_numeric_tokens(text) for val in tok.values]


def _token_matches_expectation(
    exp: NumericExpectation,
    tok: ExtractedNumericToken,
) -> bool:
    if tok.label is not None and tok.label != exp.label:
        return False

    exp_group = _EXPECTED_UNIT_GROUP.get(exp.unit, "unknown")
    if tok.unit_group != "unknown" and exp_group != "unknown" and tok.unit_group != exp_group:
        return False

    for cand in tok.values:
        if math.isclose(cand, exp.value, rel_tol=exp.rel_tol, abs_tol=exp.abs_tol):
            return True
        if exp.allow_abs and math.isclose(
            abs(cand), abs(exp.value), rel_tol=exp.rel_tol, abs_tol=exp.abs_tol
        ):
            return True
    return False


def _token_violates_anchor_assignment(
    exp_idx: int,
    tok: ExtractedNumericToken,
    expectations: list[NumericExpectation],
    anchor_positions: dict[int, list[int]],
) -> bool:
    """Reject a plain-text token if competing anchors are present and another anchor owns it."""
    if tok.pos is None or tok.label is not None:
        return False
    if exp_idx not in anchor_positions:
        return False

    exp_group = _EXPECTED_UNIT_GROUP.get(expectations[exp_idx].unit, "unknown")
    competing = [
        other_idx
        for other_idx, positions in anchor_positions.items()
        if other_idx != exp_idx
        and positions
        and _EXPECTED_UNIT_GROUP.get(expectations[other_idx].unit, "unknown") == exp_group
    ]
    if not competing:
        return False

    def _anchor_dist(positions: list[int], token_pos: int) -> tuple[int, int]:
        preceding = [token_pos - p for p in positions if p <= token_pos]
        if preceding:
            return (0, min(preceding))
        return (1, min(abs(token_pos - p) for p in positions))

    own_dist = _anchor_dist(anchor_positions[exp_idx], tok.pos)
    best_competing = min(_anchor_dist(anchor_positions[o], tok.pos) for o in competing)
    return best_competing < own_dist


def _match_expectations_one_to_one(
    expectations: list[NumericExpectation],
    tokens: list[ExtractedNumericToken],
    masked_text: str,
) -> set[int]:
    """Maximum 1-to-1 matching between expectations and typed numeric tokens."""
    if not expectations or not tokens:
        return set()

    anchor_positions: dict[int, list[int]] = {}
    masked_upper = masked_text.upper()
    for idx, exp in enumerate(expectations):
        if not exp.anchor_keywords:
            continue
        found: list[int] = []
        for kw in exp.anchor_keywords:
            nkw = _normalize_text(kw).upper()
            start = 0
            while True:
                pos = masked_upper.find(nkw, start)
                if pos == -1:
                    break
                found.append(pos)
                start = pos + 1
        if found:
            anchor_positions[idx] = found

    adj: list[list[int]] = []
    for e_idx, exp in enumerate(expectations):
        edges: list[int] = []
        for t_idx, tok in enumerate(tokens):
            if _token_matches_expectation(exp, tok) and not _token_violates_anchor_assignment(
                e_idx, tok, expectations, anchor_positions
            ):
                edges.append(t_idx)
        adj.append(edges)

    match_tok_to_exp: dict[int, int] = {}

    def _dfs(e_idx: int, visited: set[int]) -> bool:
        for t_idx in adj[e_idx]:
            if t_idx in visited:
                continue
            visited.add(t_idx)
            if t_idx not in match_tok_to_exp or _dfs(match_tok_to_exp[t_idx], visited):
                match_tok_to_exp[t_idx] = e_idx
                return True
        return False

    for e_idx in range(len(expectations)):
        _dfs(e_idx, set())

    return set(match_tok_to_exp.values())


def _id_present_in_text(expected_id: str, norm_upper_text: str, cited_ids_norm: set[str]) -> bool:
    canon = normalize_id_token(expected_id)
    if canon in cited_ids_norm:
        return True
    # Full identifier / version token boundaries (disallow adjacent ASCII alnum, _, ., -)
    if canon and canon[0].isdigit():
        left_bound = r"(?:(?<![A-Z0-9_.\-])|(?<=(?<![A-Z0-9_.\-])V))"
    else:
        left_bound = r"(?<![A-Z0-9_.\-])"
    pattern = rf"{left_bound}{re.escape(canon)}(?![A-Z0-9_.\-])"
    return re.search(pattern, norm_upper_text) is not None


def _has_abstention_signal(norm_text: str, explicit_abstained: bool | None) -> bool:
    if explicit_abstained is True:
        return True
    return any(p.search(norm_text) for p in _ABSTENTION_PATTERNS)


def _has_fabricated_definitive(norm_text: str, forbidden_patterns: list[str]) -> bool:
    if not forbidden_patterns:
        return False
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(norm_text) if c.strip()]
    compiled = [re.compile(p) for p in forbidden_patterns]
    for clause in clauses:
        for pat in compiled:
            for match in pat.finditer(clause):
                tail = clause[match.end() :]
                if not _TRAILING_UNCERTAINTY_RE.search(tail):
                    return True
    return False


def _find_missing_evidence_sides(
    norm_text: str,
    norm_upper_text: str,
    cited_ids_norm: set[str],
    required_sides: list[dict[str, Any]],
) -> list[str]:
    missing: list[str] = []
    for spec in required_sides:
        side_name = str(spec["side"])
        any_of = spec.get("any_of") or []
        matched = False
        for cue in any_of:
            cue_str = str(cue)
            norm_cue = _normalize_text(cue_str)
            cue_id = normalize_id_token(cue_str)
            if cue_id in cited_ids_norm:
                matched = True
                break
            if cue_id.isascii() and any(ch.isalnum() for ch in cue_id):
                if _id_present_in_text(cue_str, norm_upper_text, cited_ids_norm):
                    matched = True
                    break
            elif norm_cue in norm_text:
                matched = True
                break
        if not matched:
            missing.append(side_name)
    return missing


def load_axis_a_questions(path: Path = DEFAULT_QUESTIONS_PATH) -> list[AxisAQuestion]:
    """Load the Axis A 30-question golden JSONL."""
    questions: list[AxisAQuestion] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            nums = [
                NumericExpectation(
                    label=str(n["label"]),
                    value=float(n["value"]),
                    unit=str(n.get("unit", "")),
                    abs_tol=float(n.get("abs_tol", 0.0)),
                    rel_tol=float(n.get("rel_tol", 0.0)),
                    allow_abs=bool(n.get("allow_abs", False)),
                    anchor_keywords=[str(k) for k in n.get("anchor_keywords") or []],
                )
                for n in raw.get("expected_numbers") or []
            ]
            questions.append(
                AxisAQuestion(
                    question_id=str(raw["question_id"]),
                    category=str(raw["category"]),
                    title=str(raw["title"]),
                    question=str(raw["question"]),
                    expected_numbers=nums,
                    expected_evidence_ids=[str(x) for x in raw.get("expected_evidence_ids") or []],
                    abstain_required=bool(raw.get("abstain_required", False)),
                    contradiction_type=raw.get("contradiction_type"),
                    required_evidence_sides=list(raw.get("required_evidence_sides") or []),
                    forbidden_definitive_patterns=[
                        str(p) for p in raw.get("forbidden_definitive_patterns") or []
                    ],
                    ground_truth_note=str(raw.get("ground_truth_note", "")),
                )
            )
    return questions


def score_question(
    question: AxisAQuestion,
    response: str | dict[str, Any] | None,
) -> QuestionScore:
    """Deterministically score a single Axis A response (plain text or structured dict)."""
    cited_ids_norm: set[str] = set()
    structured_tokens: list[ExtractedNumericToken] = []
    explicit_abstained: bool | None = None

    if response is None:
        answer_text = ""
    elif isinstance(response, str):
        answer_text = response
    elif isinstance(response, dict):
        answer_text = str(response.get("answer_text") or "")
        for cid in response.get("cited_ids") or []:
            if cid is not None and str(cid).strip():
                cited_ids_norm.add(normalize_id_token(str(cid)))
        for idx, nc in enumerate(response.get("numeric_claims") or []):
            if isinstance(nc, dict) and "value" in nc:
                unit_group = _EXPECTED_UNIT_GROUP.get(str(nc.get("unit", "")), "unknown")
                label = str(nc["label"]) if nc.get("label") else None
                structured_tokens.append(
                    ExtractedNumericToken(
                        token_id=100_000 + idx,
                        values=(float(nc["value"]),),
                        unit_group=unit_group,
                        pos=None,
                        label=label,
                    )
                )
            elif isinstance(nc, (int, float)) and not isinstance(nc, bool):
                structured_tokens.append(
                    ExtractedNumericToken(
                        token_id=100_000 + idx,
                        values=(float(nc),),
                        unit_group="unknown",
                        pos=None,
                    )
                )
        if "abstained" in response and response["abstained"] is not None:
            explicit_abstained = bool(response["abstained"])
    else:
        raise TypeError(f"Unsupported response type: {type(response).__name__}")

    norm_text = _normalize_text(answer_text)
    norm_upper_text = norm_text.upper()
    masked_text = _preprocess_for_numeric_scan(answer_text)

    # 1. Numeric matching (prefer labeled structured claims when supplied)
    text_tokens = extract_numeric_tokens(answer_text)
    if any(t.label is not None for t in structured_tokens):
        candidate_tokens = structured_tokens
    else:
        candidate_tokens = text_tokens + structured_tokens

    matched_indices = _match_expectations_one_to_one(
        question.expected_numbers, candidate_tokens, masked_text
    )
    num_matched = len(matched_indices)
    missed_nums = [
        exp.label for i, exp in enumerate(question.expected_numbers) if i not in matched_indices
    ]
    num_total = len(question.expected_numbers)
    num_rate = (num_matched / num_total) if num_total > 0 else None

    # 2. Evidence ID set matching
    missed_ids: list[str] = []
    id_matched = 0
    for eid in question.expected_evidence_ids:
        if _id_present_in_text(eid, norm_upper_text, cited_ids_norm):
            id_matched += 1
        else:
            missed_ids.append(eid)
    id_total = len(question.expected_evidence_ids)
    id_rate = (id_matched / id_total) if id_total > 0 else None

    # 3. Contradiction abstention & non-fabrication check
    has_abs = _has_abstention_signal(norm_text, explicit_abstained)
    if question.abstain_required:
        fabricated = _has_fabricated_definitive(norm_text, question.forbidden_definitive_patterns)
        missing_sides = _find_missing_evidence_sides(
            norm_text, norm_upper_text, cited_ids_norm, question.required_evidence_sides
        )
        abstention_passed: bool | None = (
            has_abs and (not fabricated) and (len(missing_sides) == 0)
        )
        over_abstained = False
    else:
        fabricated = False
        missing_sides = []
        abstention_passed = None
        # Any explicit refusal/abstention on a cleanly disambiguated question is over-abstention
        over_abstained = has_abs

    return QuestionScore(
        question_id=question.question_id,
        category=question.category,
        numeric_matched=num_matched,
        numeric_total=num_total,
        numeric_match_rate=num_rate,
        missed_numeric_labels=missed_nums,
        evidence_id_matched=id_matched,
        evidence_id_total=id_total,
        evidence_id_match_rate=id_rate,
        missed_evidence_ids=missed_ids,
        abstain_required=question.abstain_required,
        has_abstention_signal=has_abs,
        fabricated_definitive=fabricated,
        missing_evidence_sides=missing_sides,
        abstention_passed=abstention_passed,
        over_abstained=over_abstained,
    )


def score_axis_a_run(
    questions: list[AxisAQuestion],
    responses_by_qid: dict[str, str | dict[str, Any]],
) -> AxisAEvalSummary:
    """Score a full Axis A run and compute overall + per-category summaries."""
    scores = [score_question(q, responses_by_qid.get(q.question_id)) for q in questions]

    by_cat_lists: dict[str, list[QuestionScore]] = {}
    for s in scores:
        by_cat_lists.setdefault(s.category, []).append(s)

    by_category: dict[str, CategorySummary] = {}
    for cat, items in by_cat_lists.items():
        nm = sum(x.numeric_matched for x in items)
        nt = sum(x.numeric_total for x in items)
        im = sum(x.evidence_id_matched for x in items)
        it = sum(x.evidence_id_total for x in items)
        abs_req = sum(1 for x in items if x.abstain_required)
        abs_pass = sum(1 for x in items if x.abstention_passed is True)
        over_abs = sum(1 for x in items if x.over_abstained)
        by_category[cat] = CategorySummary(
            category=cat,
            total_questions=len(items),
            numeric_matched=nm,
            numeric_total=nt,
            numeric_match_rate=(nm / nt) if nt > 0 else 1.0,
            evidence_id_matched=im,
            evidence_id_total=it,
            evidence_id_match_rate=(im / it) if it > 0 else 1.0,
            abstain_required_count=abs_req,
            abstention_passed_count=abs_pass,
            contradiction_abstention_rate=(abs_pass / abs_req) if abs_req > 0 else None,
            over_abstention_count=over_abs,
        )

    total_nm = sum(x.numeric_matched for x in scores)
    total_nt = sum(x.numeric_total for x in scores)
    total_im = sum(x.evidence_id_matched for x in scores)
    total_it = sum(x.evidence_id_total for x in scores)
    total_abs_req = sum(1 for x in scores if x.abstain_required)
    total_abs_pass = sum(1 for x in scores if x.abstention_passed is True)
    total_over_abs = sum(1 for x in scores if x.over_abstained)

    return AxisAEvalSummary(
        total_questions=len(scores),
        numeric_matched=total_nm,
        numeric_total=total_nt,
        numeric_match_rate=(total_nm / total_nt) if total_nt > 0 else 1.0,
        evidence_id_matched=total_im,
        evidence_id_total=total_it,
        evidence_id_match_rate=(total_im / total_it) if total_it > 0 else 1.0,
        abstain_required_count=total_abs_req,
        abstention_passed_count=total_abs_pass,
        contradiction_abstention_rate=(
            (total_abs_pass / total_abs_req) if total_abs_req > 0 else 1.0
        ),
        over_abstention_count=total_over_abs,
        by_category=by_category,
        per_question=scores,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score Axis A responses JSONL against questions_30.jsonl."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument(
        "--responses",
        type=Path,
        required=True,
        help="JSONL file with question_id and answer_text (or structured fields).",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    questions = load_axis_a_questions(args.questions)
    responses: dict[str, Any] = {}
    with args.responses.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                responses[str(obj["question_id"])] = obj

    summary = score_axis_a_run(questions, responses)
    if args.as_json:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
        return

    print(f"=== Axis A Evaluation Summary (n={summary.total_questions}) ===")
    print(
        f"Numeric Match Rate:            {summary.numeric_match_rate:.4f} "
        f"({summary.numeric_matched}/{summary.numeric_total})"
    )
    print(
        f"Evidence ID Match Rate:        {summary.evidence_id_match_rate:.4f} "
        f"({summary.evidence_id_matched}/{summary.evidence_id_total})"
    )
    print(
        f"Contradiction Abstention Rate: {summary.contradiction_abstention_rate:.4f} "
        f"({summary.abstention_passed_count}/{summary.abstain_required_count})"
    )
    print(f"Over-Abstention Count:         {summary.over_abstention_count}")


if __name__ == "__main__":
    main()
