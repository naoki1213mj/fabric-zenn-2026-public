"""Lightweight stdlib Tier 1 Microsoft Foundry extractor for Contoso Coffee inquiries.

Uses Python standard library ``urllib.request`` and ``json`` with zero extra
third-party dependencies so external readers can run Tier 1 extraction out of
the box against Microsoft Foundry (Azure OpenAI Responses API or Chat
Completions compatibility mode).

Default model policy (2026-12-17):
- Default lightweight extractor: ``gpt-6.1-terra``
- Ultra-light alternative: ``gpt-6-luna``
- Primary agent reference: ``gpt-6.2-sol``
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

DEFAULT_MINI_MODEL = "gpt-6.1-terra"
ALT_NANO_MODEL = "gpt-6-luna"
PRIMARY_AGENT_MODEL = "gpt-6.2-sol"
DEFAULT_CHAT_API_VERSION = "2025-04-01-preview"

# Global Standard Short Context list prices (USD per 1M tokens),
# baseline 2026-12-17 against Azure OpenAI Service pricing page:
# https://azure.microsoft.com/en-us/pricing/details/azure-openai/
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gpt-6.1-terra": {"input": 1.00, "cached_input": 0.05, "output": 5.00},
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-6.2-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
}

OFFICIAL_INQUIRY_CATEGORIES: tuple[str, ...] = (
    "配送・お届け",
    "商品のお問い合わせ",
    "注文・決済",
    "定期便",
    "アプリ・会員",
    "ご意見・ご要望",
    "返品・交換",
    "商品品質",
    "店舗",
    "法人・大口",
    "その他",
)

EXTRACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "order_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Explicit order IDs in text (S##-YYMMDD-####, ECYYMMDD-#####, SBYYMMDD-#####)."
            ),
        },
        "lot_nos": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Explicit full lot numbers in text (LYYMMDD-{R1|R2|D|O|P}-##).",
        },
        "partial_lot_nos": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Partial lot prefixes without trailing sequence (YYMMDD-{R1|R2|D|O|P}).",
        },
        "store_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Store IDs (S01..S16) explicitly mentioned or unambiguously resolved from "
                "store names / colloquial store references / POS order prefixes using the catalog."
            ),
        },
        "product_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Unambiguous product IDs (P001..P103) resolved from the provided product catalog "
                "(including unambiguous abbreviations/variants). Omit ambiguous mentions."
            ),
        },
        "has_implicit_purchase_ref": {
            "type": "boolean",
            "description": (
                "True if text refers to a specific past order/purchase/delivery "
                "without an explicit order_id."
            ),
        },
        "predicted_category": {
            "type": ["string", "null"],
            "enum": [*OFFICIAL_INQUIRY_CATEGORIES, None],
            "description": "Best-matching official Contoso Coffee inquiry category.",
        },
    },
    "required": [
        "order_ids",
        "lot_nos",
        "partial_lot_nos",
        "store_ids",
        "product_ids",
        "has_implicit_purchase_ref",
        "predicted_category",
    ],
}

SYSTEM_EXTRACTION_PROMPT = (
    "You are an entity extraction engine for Contoso Coffee customer inquiries. "
    "Extract ONLY identifiers and unambiguous entities evidenced in the inquiry "
    "subject and body. Resolve explicit store names (including colloquial forms "
    "like '新宿のお店'), POS order store prefixes, and unambiguous product names "
    "or abbreviations to their canonical IDs using the authoritative catalog below. "
    "Never fabricate order IDs, lot numbers, store IDs, or product IDs when absent "
    "or ambiguous (for example, do not guess between 200g and 500g when only bare "
    "'ハウスブレンド' or 'ディープロースト' appears, or when a bean origin is paired "
    "with a non-existent drip-bag SKU). Return strict JSON matching the provided schema."
)


def build_system_prompt(
    *,
    store_names: dict[str, str] | None = None,
    product_names: dict[str, str] | None = None,
) -> str:
    """Build extraction system prompt enriched with authoritative store/product catalogs."""
    sections = [SYSTEM_EXTRACTION_PROMPT]
    if store_names:
        lines = [f"  - {sid}: {sname}" for sid, sname in sorted(store_names.items())]
        sections.append("Authoritative Store Catalog (store_id: store_name):\n" + "\n".join(lines))
    if product_names:
        lines = [f"  - {pid}: {pname}" for pid, pname in sorted(product_names.items())]
        sections.append(
            "Authoritative Product Catalog (product_id: product_name):\n" + "\n".join(lines)
        )
    return "\n\n".join(sections)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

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
class FoundryClientConfig:
    """Configuration for Tier 1 Microsoft Foundry extraction requests."""

    endpoint: str
    model: str = DEFAULT_MINI_MODEL
    bearer_token: str | None = None
    api_key: str | None = None
    api_mode: Literal["responses", "chat_completions"] = "responses"
    api_version: str = DEFAULT_CHAT_API_VERSION
    pricing_model: str | None = None
    allow_unknown_pricing: bool = False
    allow_insecure_http: bool = False
    timeout_seconds: float = 60.0
    max_retries: int = 3
    base_backoff_seconds: float = 1.0

    def __post_init__(self) -> None:
        ep = self.endpoint.strip().rstrip("/")
        parsed = urllib.parse.urlparse(ep)
        if parsed.scheme == "https":
            if not parsed.netloc:
                raise ValueError("FOUNDRY_ACCOUNT_ENDPOINT must include a valid hostname.")
        elif parsed.scheme == "http":
            host = (parsed.hostname or "").lower()
            if not (self.allow_insecure_http and host in {"localhost", "127.0.0.1", "::1"}):
                raise ValueError(
                    "HTTPS is required for FOUNDRY_ACCOUNT_ENDPOINT to protect credentials "
                    "(plain HTTP is only allowed for localhost with allow_insecure_http=True)."
                )
        else:
            raise ValueError(
                "FOUNDRY_ACCOUNT_ENDPOINT must be a valid https:// URL."
            )
        if not self.model.strip():
            raise ValueError("Model / deployment name must be non-empty.")
        if not self.bearer_token and not self.api_key:
            raise ValueError(
                "Authentication required: supply Entra bearer_token (FOUNDRY_ACCESS_TOKEN) "
                "or api_key (FOUNDRY_API_KEY)."
            )
        explicit_pricing = (self.pricing_model or "").strip() or None
        if explicit_pricing is not None:
            # Explicit pricing_model must always match a known list-price entry.
            _resolve_pricing_key(explicit_pricing)
            object.__setattr__(self, "pricing_model", explicit_pricing)
        elif not self.allow_unknown_pricing:
            # Validate pricing key eagerly BEFORE any paid HTTP request is dispatched.
            _resolve_pricing_key(self.model)
        object.__setattr__(self, "endpoint", ep)


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by Microsoft Foundry API responses."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class ExtractionRecord:
    """Structured extraction output for a single inquiry."""

    inquiry_id: str
    order_ids: list[str]
    lot_nos: list[str]
    partial_lot_nos: list[str]
    store_ids: list[str]
    product_ids: list[str]
    has_implicit_purchase_ref: bool
    predicted_category: str | None
    usage: TokenUsage
    estimated_cost_usd: float | None
    latency_ms: float

    def to_eval_dict(self) -> dict[str, Any]:
        """Convert to dictionary format consumed by ``scripts.nlp.eval_extraction``."""
        return {
            "inquiry_id": self.inquiry_id,
            "order_ids": self.order_ids,
            "lot_nos": self.lot_nos,
            "partial_lot_nos": self.partial_lot_nos,
            "store_ids": self.store_ids,
            "product_ids": self.product_ids,
            "has_implicit_purchase_ref": self.has_implicit_purchase_ref,
            "predicted_category": self.predicted_category,
        }


@dataclass
class BatchExtractionResult:
    """Aggregated outcome of batch Tier 1 extraction."""

    model: str
    records: list[ExtractionRecord] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    total_cost_usd: float | None = 0.0
    total_latency_ms: float = 0.0


def try_resolve_pricing_key(model: str | None) -> str | None:
    """Resolve an exact known pricing table model key, or return None for custom names."""
    if model is None:
        return None
    lower = model.strip().lower()
    if not lower:
        return None
    if lower in MODEL_PRICING_USD_PER_1M:
        return lower
    return None


def _resolve_pricing_key(model: str) -> str:
    resolved = try_resolve_pricing_key(model)
    if resolved is not None:
        return resolved
    raise ValueError(
        f"No 2026-12-17 pricing table entry for model {model!r}. "
        f"Known models: {sorted(MODEL_PRICING_USD_PER_1M)}"
    )


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    """Estimate request cost in USD using 2026-12-17 Global Standard list rates."""
    rates = MODEL_PRICING_USD_PER_1M[_resolve_pricing_key(model)]
    cached = min(max(usage.cached_input_tokens, 0), max(usage.input_tokens, 0))
    uncached = max(usage.input_tokens - cached, 0)
    output = max(usage.output_tokens, 0)
    return (
        uncached * rates["input"]
        + cached * rates["cached_input"]
        + output * rates["output"]
    ) / 1_000_000.0


def estimate_cost_usd_or_none(model: str | None, usage: TokenUsage) -> float | None:
    """Estimate request cost in USD, returning None when the model has no known list price."""
    key = try_resolve_pricing_key(model)
    if key is None:
        return None
    return estimate_cost_usd(key, usage)


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _canon_token(raw: str) -> str:
    return unicodedata.normalize("NFKC", str(raw)).translate(_HYPHEN_TRANS).strip().upper()


def _normalize_order_id(raw: str) -> str:
    tok = _canon_token(raw)
    if m := _STORE_ORDER_RE.match(tok):
        return f"S{m.group(1)}-{m.group(2)}-{m.group(3)}"
    if m := _EC_ORDER_RE.match(tok):
        return f"EC{m.group(1)}-{m.group(2)}"
    if m := _SB_ORDER_RE.match(tok):
        return f"SB{m.group(1)}-{m.group(2)}"
    return tok


def _normalize_full_lot(raw: str) -> str:
    tok = _canon_token(raw)
    if m := _FULL_LOT_RE.match(tok):
        return f"L{m.group(1)}-{m.group(2).upper()}-{m.group(3)}"
    return tok


def _normalize_partial_lot(raw: str) -> str:
    tok = _canon_token(raw)
    if m := _PARTIAL_LOT_RE.match(tok):
        return f"{m.group(1)}-{m.group(2).upper()}"
    return tok


def _extract_response_text(
    response_json: dict[str, Any],
    api_mode: Literal["responses", "chat_completions"],
) -> str:
    if api_mode == "responses":
        direct = response_json.get("output_text")
        if isinstance(direct, str) and direct.strip():
            return direct
        for item in response_json.get("output") or []:
            if not isinstance(item, dict):
                continue
            for block in item.get("content") or []:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    return block["text"]
        raise ValueError("Responses API payload contained no output_text content.")

    choices = response_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("Chat Completions payload contained no choices.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Chat Completions payload contained empty message content.")
    return content


def _extract_usage(
    response_json: dict[str, Any],
    api_mode: Literal["responses", "chat_completions"],
) -> TokenUsage:
    usage = response_json.get("usage")
    if not isinstance(usage, dict):
        return TokenUsage()
    if api_mode == "responses":
        details = usage.get("input_tokens_details") or {}
        return TokenUsage(
            input_tokens=int(usage.get("input_tokens") or 0),
            cached_input_tokens=int(details.get("cached_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
        )
    details = usage.get("prompt_tokens_details") or {}
    return TokenUsage(
        input_tokens=int(usage.get("prompt_tokens") or 0),
        cached_input_tokens=int(details.get("cached_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or 0),
    )


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    try:
        delay = float(str(raw).strip())
        return max(0.0, delay)
    except ValueError:
        return None


class Tier1FoundryExtractor:
    """Stdlib HTTP client for structured inquiry entity extraction on Microsoft Foundry."""

    def __init__(
        self,
        config: FoundryClientConfig,
        *,
        store_names: dict[str, str] | None = None,
        product_names: dict[str, str] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.store_names = dict(store_names) if store_names else None
        self.product_names = dict(product_names) if product_names else None
        self._system_prompt = build_system_prompt(
            store_names=self.store_names,
            product_names=self.product_names,
        )
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._sleep = sleep_fn

    @classmethod
    def from_env(
        cls,
        *,
        api_mode: Literal["responses", "chat_completions"] = "responses",
        allow_unknown_pricing: bool = False,
        store_names: dict[str, str] | None = None,
        product_names: dict[str, str] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> Tier1FoundryExtractor:
        """Build a client from standard Microsoft Foundry environment variables."""
        endpoint = os.environ.get("FOUNDRY_ACCOUNT_ENDPOINT", "").strip()
        if not endpoint:
            raise ValueError(
                "Environment variable FOUNDRY_ACCOUNT_ENDPOINT is required for Tier 1 extraction."
            )
        model = os.environ.get("FOUNDRY_MODEL_DEPLOYMENT_MINI", "").strip() or DEFAULT_MINI_MODEL
        pricing_model = os.environ.get("FOUNDRY_PRICING_MODEL", "").strip() or None
        bearer_token = os.environ.get("FOUNDRY_ACCESS_TOKEN", "").strip() or None
        api_key = os.environ.get("FOUNDRY_API_KEY", "").strip() or None
        cfg = FoundryClientConfig(
            endpoint=endpoint,
            model=model,
            bearer_token=bearer_token,
            api_key=api_key,
            api_mode=api_mode,
            pricing_model=pricing_model,
            allow_unknown_pricing=allow_unknown_pricing,
        )
        return cls(
            cfg,
            store_names=store_names,
            product_names=product_names,
            urlopen_fn=urlopen_fn,
            sleep_fn=sleep_fn,
        )

    def _build_url(self) -> str:
        if self.config.api_mode == "responses":
            return f"{self.config.endpoint}/openai/v1/responses"
        deployment = urllib.parse.quote(self.config.model, safe="")
        version = urllib.parse.quote(self.config.api_version, safe="")
        return (
            f"{self.config.endpoint}/openai/deployments/{deployment}"
            f"/chat/completions?api-version={version}"
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.bearer_token:
            headers["Authorization"] = f"Bearer {self.config.bearer_token}"
        elif self.config.api_key:
            headers["api-key"] = self.config.api_key
        return headers

    def _build_payload(self, subject: str, body: str) -> dict[str, Any]:
        user_content = f"件名: {subject}\n本文:\n{body}"
        if self.config.api_mode == "responses":
            return {
                "model": self.config.model,
                "store": False,
                "input": [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "inquiry_entity_extraction",
                        "strict": True,
                        "schema": EXTRACTION_JSON_SCHEMA,
                    }
                },
            }
        return {
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "inquiry_entity_extraction",
                    "strict": True,
                    "schema": EXTRACTION_JSON_SCHEMA,
                },
            },
        }

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._build_url()
        headers = self._build_headers()
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        attempt = 0
        while True:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with self._urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    raw = resp.read().decode("utf-8")
                return json.loads(raw)
            except urllib.error.HTTPError as exc:
                if exc.code not in _RETRYABLE_STATUS_CODES or attempt >= self.config.max_retries:
                    raise
                retry_after = _parse_retry_after(exc.headers)
                delay = (
                    retry_after
                    if retry_after is not None
                    else self.config.base_backoff_seconds * (2**attempt)
                )
                self._sleep(delay)
                attempt += 1
            except urllib.error.URLError:
                if attempt >= self.config.max_retries:
                    raise
                self._sleep(self.config.base_backoff_seconds * (2**attempt))
                attempt += 1

    def extract_one(self, inquiry_id: str, subject: str, body: str) -> ExtractionRecord:
        """Extract structured entities for a single inquiry via Microsoft Foundry."""
        start_ns = time.perf_counter_ns()
        response_json = self._post_with_retries(self._build_payload(subject, body))
        latency_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        text = _extract_response_text(response_json, self.config.api_mode)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Model returned malformed JSON for inquiry {inquiry_id}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for inquiry {inquiry_id}, got {type(parsed)}")

        order_ids = _dedup_preserve([_normalize_order_id(x) for x in parsed.get("order_ids") or []])
        lot_nos = _dedup_preserve([_normalize_full_lot(x) for x in parsed.get("lot_nos") or []])
        partial_lot_nos = _dedup_preserve(
            [_normalize_partial_lot(x) for x in parsed.get("partial_lot_nos") or []]
        )
        store_ids = _dedup_preserve([_canon_token(x) for x in parsed.get("store_ids") or []])
        product_ids = _dedup_preserve([_canon_token(x) for x in parsed.get("product_ids") or []])
        has_implicit = bool(parsed.get("has_implicit_purchase_ref", False))
        raw_cat = parsed.get("predicted_category")
        predicted_category = str(raw_cat).strip() if raw_cat else None

        usage = _extract_usage(response_json, self.config.api_mode)
        pricing_model = self.config.pricing_model or self.config.model
        cost = (
            estimate_cost_usd_or_none(pricing_model, usage)
            if self.config.allow_unknown_pricing
            else estimate_cost_usd(pricing_model, usage)
        )

        return ExtractionRecord(
            inquiry_id=inquiry_id,
            order_ids=order_ids,
            lot_nos=lot_nos,
            partial_lot_nos=partial_lot_nos,
            store_ids=store_ids,
            product_ids=product_ids,
            has_implicit_purchase_ref=has_implicit,
            predicted_category=predicted_category,
            usage=usage,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
        )

    def extract_batch(
        self,
        inquiries: list[dict[str, Any]],
        *,
        continue_on_error: bool = False,
    ) -> BatchExtractionResult:
        """Run extraction over a list of inquiry dicts with aggregated usage and cost."""
        result = BatchExtractionResult(model=self.config.model)
        for rec in inquiries:
            iid = str(rec["inquiry_id"])
            subj = str(rec.get("subject") or "")
            body = str(rec.get("body") or "")
            try:
                extracted = self.extract_one(iid, subj, body)
                result.records.append(extracted)
                result.total_usage = result.total_usage + extracted.usage
                if extracted.estimated_cost_usd is None:
                    result.total_cost_usd = None
                elif result.total_cost_usd is not None:
                    result.total_cost_usd += extracted.estimated_cost_usd
                result.total_latency_ms += extracted.latency_ms
            except Exception as exc:
                if not continue_on_error:
                    raise
                result.errors[iid] = f"{type(exc).__name__}: {exc}"
        return result
