"""Live Tier 1 Microsoft Foundry benchmark runner against the 300-item inquiry gold set.

Runs ``scripts.nlp.tier1_foundry_extractor.Tier1FoundryExtractor`` against Microsoft
Foundry (Entra ID keyless Bearer auth via Azure CLI, ``store=false`` enforced) for
configured ``gpt-6`` deployments (default: ``gpt-6.1-terra`` and ``gpt-6-luna``),
saves per-inquiry JSONL checkpoints under ``data/processed/eval_tier1/`` for safe
resume, evaluates each model plus regex baseline and regex+LLM hybrid combinations
via ``scripts.nlp.eval_extraction``, and outputs a comprehensive benchmark summary JSON.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from scripts.contoso.detectors import extract_inquiry_ids
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.nlp.eval_extraction import (
    CORE_ID_FIELDS,
    DEFAULT_GOLD_PATH,
    ENTITY_FIELD_MAP,
    _norm_set,
    evaluate_predictions,
    load_gold_300,
)
from scripts.nlp.sampling import assign_stratum
from scripts.nlp.text_entity_link import (
    extract_inquiry_entities,
    load_inquiries_jsonl,
    load_retail_store_names,
)
from scripts.nlp.tier1_foundry_extractor import (
    ALT_NANO_MODEL,
    DEFAULT_MINI_MODEL,
    EXTRACTION_JSON_SCHEMA,
    ExtractionRecord,
    FoundryClientConfig,
    Tier1FoundryExtractor,
    TokenUsage,
    _resolve_pricing_key,
    build_system_prompt,
    estimate_cost_usd,
    try_resolve_pricing_key,
)

COGNITIVE_SERVICES_RESOURCE = "https://cognitiveservices.azure.com"
DEFAULT_CHECKPOINT_DIR = Path("data/processed/eval_tier1")
DEFAULT_SUMMARY_OUT = DEFAULT_CHECKPOINT_DIR / "benchmark_summary.json"
DEFAULT_BENCHMARK_MODELS: tuple[str, ...] = (DEFAULT_MINI_MODEL, ALT_NANO_MODEL)
TOTAL_CONTOSO_INQUIRIES = 9523
_SAFE_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def resolve_git_main_root(start: Path | None = None) -> Path | None:
    """Resolve the main repository root when running inside a git worktree."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        git_marker = candidate / ".git"
        if git_marker.is_dir():
            return candidate
        if git_marker.is_file():
            text = git_marker.read_text(encoding="utf-8", errors="ignore").strip()
            if text.startswith("gitdir:"):
                raw_gitdir = text.split(":", 1)[1].strip()
                gitdir = Path(raw_gitdir)
                if not gitdir.is_absolute():
                    gitdir = (candidate / gitdir).resolve()
                # Worktree gitdir is <main_root>/.git/worktrees/<name>
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    main_root = gitdir.parent.parent.parent
                    if (main_root / ".git").is_dir():
                        return main_root
            return None
    return None


def resolve_env_file(explicit: Path | None = None, *, cwd: Path | None = None) -> Path | None:
    """Locate .env read-only in cwd or the main repository root (never copying)."""
    if explicit is not None:
        return Path(explicit)
    base = (cwd or Path.cwd()).resolve()
    local_env = base / ".env"
    if local_env.is_file():
        return local_env
    main_root = resolve_git_main_root(base)
    if main_root is not None:
        main_env = main_root / ".env"
        if main_env.is_file():
            return main_env
    return None


def resolve_data_root(explicit: Path | None = None, *, cwd: Path | None = None) -> Path:
    """Locate Contoso raw data directory read-only in cwd or the main repository root."""
    if explicit is not None:
        return Path(explicit)
    base = (cwd or Path.cwd()).resolve()
    local_data = base / DEFAULT_DATA_ROOT
    if (local_data / "06_customer_support/inquiries.jsonl").is_file():
        return local_data
    main_root = resolve_git_main_root(base)
    if main_root is not None:
        main_data = main_root / DEFAULT_DATA_ROOT
        if (main_data / "06_customer_support/inquiries.jsonl").is_file():
            return main_data
    return DEFAULT_DATA_ROOT


def load_dotenv_readonly(env_path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a .env file without mutating os.environ or printing values."""
    values: dict[str, str] = {}
    for raw_line in Path(env_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def resolve_foundry_endpoint(
    env_values: dict[str, str] | None = None,
    *,
    explicit_endpoint: str | None = None,
) -> str:
    """Resolve Microsoft Foundry OpenAI endpoint preferring FOUNDRY_OPENAI_ENDPOINT."""
    if explicit_endpoint and explicit_endpoint.strip():
        return explicit_endpoint.strip().rstrip("/")
    merged = dict(env_values or {})
    for key in ("FOUNDRY_OPENAI_ENDPOINT", "FOUNDRY_ACCOUNT_ENDPOINT"):
        val = os.environ.get(key, "").strip() or merged.get(key, "").strip()
        if val:
            return val.rstrip("/")
    raise ValueError(
        "Foundry endpoint not found. Set FOUNDRY_OPENAI_ENDPOINT in environment or .env."
    )


@dataclass(frozen=True)
class DeploymentSpec:
    """Separated Foundry API deployment name and optional list-price model key."""

    deployment: str
    pricing_model: str | None
    pricing_source: Literal["explicit", "auto", "unknown"] = "unknown"


def parse_model_spec(raw: str) -> tuple[str, str | None]:
    """Parse ``deployment`` or ``deployment:pricing_model`` CLI syntax."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Model deployment specification must be non-empty.")
    if ":" not in text:
        return text, None
    deployment, pricing = text.split(":", 1)
    deployment = deployment.strip()
    pricing = pricing.strip()
    if not deployment or not pricing:
        raise ValueError(
            f"Invalid model:pricing_model specification {raw!r}; "
            "expected 'deployment:pricing_model'."
        )
    return deployment, _resolve_pricing_key(pricing)


def parse_pricing_map_args(raw_pairs: list[str] | None) -> dict[str, str]:
    """Parse ``--pricing-map deployment=pricing_model`` arguments into a validated map."""
    mapping: dict[str, str] = {}
    for raw in raw_pairs or []:
        item = str(raw or "").strip()
        if "=" not in item:
            raise ValueError(
                f"Invalid --pricing-map entry {raw!r}; expected 'deployment=pricing_model'."
            )
        deployment, pricing = item.split("=", 1)
        deployment = deployment.strip()
        pricing = pricing.strip()
        if not deployment or not pricing:
            raise ValueError(
                f"Invalid --pricing-map entry {raw!r}; expected 'deployment=pricing_model'."
            )
        mapping[deployment] = _resolve_pricing_key(pricing)
    return mapping


def _lookup_env_value(key: str, env_values: dict[str, str] | None = None) -> str:
    return (
        os.environ.get(key, "").strip()
        or (env_values or {}).get(key, "").strip()
    )


def resolve_benchmark_deployments(
    cli_models: list[str] | None,
    *,
    env_values: dict[str, str] | None = None,
    pricing_map_args: list[str] | None = None,
) -> list[DeploymentSpec]:
    """Resolve target (deployment, pricing_model) specs from CLI, .env, or defaults.

    Resolution order:
    - Deployment list:
      1. Explicit ``--models`` (accepts ``deployment`` or ``deployment:pricing_model``)
      2. ``FOUNDRY_MODEL_DEPLOYMENT_MINI`` and/or ``FOUNDRY_MODEL_DEPLOYMENT_NANO``
         (falling back to ``FOUNDRY_MODEL_DEPLOYMENT_BATCH`` for the nano slot)
      3. ``DEFAULT_BENCHMARK_MODELS`` (``gpt-6.1-terra``, ``gpt-6-luna``)
    - Pricing model per deployment:
      1. Inline ``deployment:pricing_model``
      2. ``--pricing-map deployment=pricing_model``
      3. Optional env pricing hint (``FOUNDRY_PRICING_MODEL_MINI`` /
         ``FOUNDRY_PRICING_MODEL_NANO`` / ``FOUNDRY_PRICING_MODEL`` when from env)
      4. Automatic known-model match via ``try_resolve_pricing_key(deployment)``
      5. ``None`` for unknown custom deployments (runs cleanly with ``estimated_cost_usd=None``)
    """
    pricing_map = parse_pricing_map_args(pricing_map_args)
    specs: list[DeploymentSpec] = []
    seen_deployments: set[str] = set()

    if cli_models:
        for raw in cli_models:
            dep, inline_pricing = parse_model_spec(raw)
            if dep in seen_deployments:
                continue
            seen_deployments.add(dep)
            explicit_p = inline_pricing or pricing_map.get(dep)
            if explicit_p is not None:
                specs.append(
                    DeploymentSpec(
                        deployment=dep,
                        pricing_model=explicit_p,
                        pricing_source="explicit",
                    )
                )
            else:
                auto_p = try_resolve_pricing_key(dep)
                specs.append(
                    DeploymentSpec(
                        deployment=dep,
                        pricing_model=auto_p,
                        pricing_source="auto" if auto_p is not None else "unknown",
                    )
                )
        return specs

    # When --models is omitted, check .env / process env deployment variables safely.
    env_candidates: list[tuple[str, str | None]] = []
    mini_dep = _lookup_env_value("FOUNDRY_MODEL_DEPLOYMENT_MINI", env_values)
    if mini_dep:
        mini_pricing_hint = _lookup_env_value("FOUNDRY_PRICING_MODEL_MINI", env_values) or None
        env_candidates.append((mini_dep, mini_pricing_hint))

    nano_dep = _lookup_env_value("FOUNDRY_MODEL_DEPLOYMENT_NANO", env_values) or _lookup_env_value(
        "FOUNDRY_MODEL_DEPLOYMENT_BATCH", env_values
    )
    if nano_dep:
        nano_pricing_hint = (
            _lookup_env_value("FOUNDRY_PRICING_MODEL_NANO", env_values)
            or _lookup_env_value("FOUNDRY_PRICING_MODEL_BATCH", env_values)
            or None
        )
        env_candidates.append((nano_dep, nano_pricing_hint))

    if env_candidates:
        shared_pricing_hint = (
            (_lookup_env_value("FOUNDRY_PRICING_MODEL", env_values) or None)
            if len(env_candidates) == 1
            else None
        )
        for raw_dep, env_hint in env_candidates:
            dep, inline_pricing = parse_model_spec(raw_dep)
            if dep in seen_deployments:
                continue
            seen_deployments.add(dep)
            raw_hint = inline_pricing or pricing_map.get(dep) or env_hint or shared_pricing_hint
            if raw_hint is not None:
                specs.append(
                    DeploymentSpec(
                        deployment=dep,
                        pricing_model=_resolve_pricing_key(raw_hint),
                        pricing_source="explicit",
                    )
                )
            else:
                auto_p = try_resolve_pricing_key(dep)
                specs.append(
                    DeploymentSpec(
                        deployment=dep,
                        pricing_model=auto_p,
                        pricing_source="auto" if auto_p is not None else "unknown",
                    )
                )
        return specs

    for dep in DEFAULT_BENCHMARK_MODELS:
        explicit_p = pricing_map.get(dep)
        if explicit_p is not None:
            specs.append(
                DeploymentSpec(
                    deployment=dep,
                    pricing_model=explicit_p,
                    pricing_source="explicit",
                )
            )
        else:
            auto_p = try_resolve_pricing_key(dep)
            specs.append(
                DeploymentSpec(
                    deployment=dep,
                    pricing_model=auto_p,
                    pricing_source="auto" if auto_p is not None else "unknown",
                )
            )
    return specs


def _parse_az_expiry_epoch(raw_expiry: str | None) -> float | None:
    """Parse Azure CLI expiresOn / expires_on timestamp to Unix epoch seconds."""
    if not raw_expiry:
        return None
    text = str(raw_expiry).strip()
    if not text:
        return None
    try:
        return float(int(text))
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            # Azure CLI expiresOn without offset is reported in local system time.
            dt = dt.astimezone()
        return dt.timestamp()
    except ValueError:
        return None


def fetch_entra_token_via_az(
    resource: str = COGNITIVE_SERVICES_RESOURCE,
) -> tuple[str, float | None]:
    """Fetch an Entra ID access token via Azure CLI without writing or logging credentials."""
    az_bin = shutil.which("az") or "az"
    proc = subprocess.run(
        [
            az_bin,
            "account",
            "get-access-token",
            "--resource",
            resource,
            "--query",
            "{accessToken:accessToken,expiresOn:expiresOn,expires_on:expires_on}",
            "-o",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to acquire Entra ID access token via 'az account get-access-token'. "
            "Verify Azure CLI login status."
        )
    data = json.loads(proc.stdout)
    token = str(data.get("accessToken") or "").strip()
    if not token:
        raise RuntimeError("Azure CLI returned an empty accessToken.")
    exp = _parse_az_expiry_epoch(data.get("expires_on")) or _parse_az_expiry_epoch(
        data.get("expiresOn")
    )
    return token, exp


class EntraTokenProvider:
    """Thread-safe Entra ID Bearer token cache with proactive expiry and 401 refresh."""

    def __init__(
        self,
        fetch_fn: Callable[[], tuple[str, float | None]] = fetch_entra_token_via_az,
        *,
        refresh_margin_seconds: float = 300.0,
        default_ttl_seconds: float = 2400.0,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._fetch_fn = fetch_fn
        self._refresh_margin = float(refresh_margin_seconds)
        self._default_ttl = float(default_ttl_seconds)
        self._now_fn = now_fn
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at: float = 0.0
        self.refresh_count: int = 0

    def get_token(self, *, force_refresh: bool = False, failed_token: str | None = None) -> str:
        """Return a valid Bearer token, refreshing safely across concurrent workers."""
        now = self._now_fn()
        if (
            not force_refresh
            and self._token is not None
            and (self._expires_at - now) > self._refresh_margin
        ):
            return self._token

        with self._lock:
            now = self._now_fn()
            # If another thread already refreshed past failed_token, reuse the new token.
            if (
                force_refresh
                and failed_token is not None
                and self._token is not None
                and self._token != failed_token
                and (self._expires_at - now) > self._refresh_margin
            ):
                return self._token
            if (
                not force_refresh
                and self._token is not None
                and (self._expires_at - now) > self._refresh_margin
            ):
                return self._token

            token, exp = self._fetch_fn()
            self._token = token
            self._expires_at = exp if exp is not None else (now + self._default_ttl)
            self.refresh_count += 1
            return token


def _safe_model_slug(model: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in {"-", "_", "."}) else "_" for ch in model.strip())


def load_product_names(data_root: Path) -> dict[str, str]:
    """Load product_id -> product_name catalog from Contoso products.csv."""
    products_df = pd.read_csv(Path(data_root) / "01_retail_ec/products.csv")
    mapping: dict[str, str] = {}
    for _, row in products_df.iterrows():
        pid = str(row["product_id"]).strip()
        pname = row["product_name"]
        if pid and pd.notna(pname) and str(pname).strip():
            mapping[pid] = str(pname).strip()
    return mapping


def select_smoke_subset(gold_records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Select a stratified round-robin subset of gold records for smoke verification."""
    if count <= 0:
        return []
    if count >= len(gold_records):
        return list(gold_records)

    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for rec in gold_records:
        by_stratum.setdefault(str(rec["stratum"]), []).append(rec)

    selected: list[dict[str, Any]] = []
    strata_order = list(by_stratum.keys())
    idx = 0
    while len(selected) < count:
        added = False
        for stratum in strata_order:
            items = by_stratum[stratum]
            if idx < len(items):
                selected.append(items[idx])
                added = True
                if len(selected) >= count:
                    break
        if not added:
            break
        idx += 1
    return selected


def load_checkpoint_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Load existing per-inquiry JSONL checkpoint records keyed by inquiry_id."""
    if not Path(path).is_file():
        return {}
    loaded: dict[str, dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            iid = str(item.get("inquiry_id") or "").strip()
            if iid:
                loaded[iid] = item
    return loaded


def compute_run_provenance_hash(
    *,
    model: str,
    store_names: dict[str, str],
    product_names: dict[str, str],
) -> str:
    """Compute a deterministic fingerprint of model, prompt, catalogs, and schema."""
    payload = {
        "model": model,
        "api_mode": "responses",
        "store": False,
        "system_prompt": build_system_prompt(
            store_names=store_names, product_names=product_names
        ),
        "schema": EXTRACTION_JSON_SCHEMA,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def compute_inquiry_input_hash(subject: str, body: str) -> str:
    """Compute a deterministic fingerprint of a single inquiry's subject and body."""
    raw = f"{subject}\n{body}".encode()
    return hashlib.sha256(raw).hexdigest()[:24]


def _load_error_log(path: Path) -> list[dict[str, Any]]:
    if not Path(path).is_file():
        return []
    items: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def _record_to_checkpoint_dict(
    model: str,
    rec: ExtractionRecord,
    *,
    retries: int,
    http_429_count: int,
    provenance_hash: str,
    input_sha256: str,
    pricing_model: str | None = None,
) -> dict[str, Any]:
    return {
        "inquiry_id": rec.inquiry_id,
        "model": model,
        "pricing_model": pricing_model,
        "provenance_hash": provenance_hash,
        "input_sha256": input_sha256,
        "order_ids": rec.order_ids,
        "lot_nos": rec.lot_nos,
        "partial_lot_nos": rec.partial_lot_nos,
        "store_ids": rec.store_ids,
        "product_ids": rec.product_ids,
        "has_implicit_purchase_ref": rec.has_implicit_purchase_ref,
        "predicted_category": rec.predicted_category,
        "input_tokens": rec.usage.input_tokens,
        "cached_input_tokens": rec.usage.cached_input_tokens,
        "output_tokens": rec.usage.output_tokens,
        "estimated_cost_usd": rec.estimated_cost_usd,
        "latency_ms": round(rec.latency_ms, 2),
        "retries": int(retries),
        "http_429_count": int(http_429_count),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _sanitize_error(exc: Exception) -> str:
    """Return allowlisted error type/status/code only (never free-text messages or URLs)."""
    if isinstance(exc, urllib.error.HTTPError):
        code_part = ""
        try:
            raw = exc.read().decode("utf-8", errors="ignore")
            parsed = json.loads(raw)
            err = parsed.get("error") if isinstance(parsed, dict) else None
            if isinstance(err, dict):
                cand = str(err.get("code") or err.get("type") or "").strip()
                if _SAFE_ERROR_CODE_RE.match(cand):
                    code_part = f", code={cand}"
        except Exception:
            pass
        return f"HTTPError(status={int(exc.code)}{code_part})"
    if isinstance(exc, urllib.error.URLError):
        reason_type = type(exc.reason).__name__ if exc.reason is not None else "Unknown"
        return f"URLError(reason_type={reason_type})"
    return type(exc).__name__


def _verify_store_false(req: urllib.request.Request) -> None:
    """Enforce store=false on every Microsoft Foundry Responses API request payload."""
    if req.data is None:
        return
    try:
        payload = json.loads(req.data.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Request payload is not valid UTF-8 JSON.") from exc
    if isinstance(payload, dict) and payload.get("store") is not False:
        raise ValueError("Security policy violation: Responses API payload must set store=False.")


@dataclass
class ModelRunOutcome:
    """Outcome of running (or resuming) one model across target inquiries."""

    model: str
    checkpoint_path: Path
    predictions_by_id: dict[str, dict[str, Any]]
    errors_by_id: dict[str, str]
    newly_processed: int
    resumed_count: int
    wall_seconds: float
    token_refreshes: int
    pricing_model: str | None = None
    failed_attempts_total: int = 0
    failed_retries_total: int = 0
    failed_http_429_total: int = 0
    stale_invalidated_count: int = 0


def run_model_benchmark(
    *,
    model: str,
    endpoint: str,
    target_gold: list[dict[str, Any]],
    inquiries_by_id: dict[str, dict[str, Any]],
    store_names: dict[str, str],
    product_names: dict[str, str],
    token_provider: EntraTokenProvider,
    checkpoint_dir: Path,
    max_workers: int = 4,
    max_retries: int = 6,
    base_backoff_seconds: float = 2.0,
    timeout_seconds: float = 120.0,
    pricing_model: str | None = None,
    allow_insecure_http: bool = False,
    urlopen_fn: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[], float] | None = None,
    progress_every: int = 25,
) -> ModelRunOutcome:
    """Run Tier 1 extraction for one model with provenance-checked checkpoint/resume."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_model_slug(model)
    ckpt_path = ckpt_dir / f"{slug}_predictions.jsonl"
    err_path = ckpt_dir / f"{slug}_errors.jsonl"
    meta_path = ckpt_dir / f"{slug}_run_meta.json"

    explicit_pricing = (pricing_model or "").strip() or None
    if explicit_pricing is not None:
        explicit_pricing = _resolve_pricing_key(explicit_pricing)

    prior_meta: dict[str, Any] = {}
    prior_wall = 0.0
    prior_saved_pricing: str | None = None
    if meta_path.is_file():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                prior_meta = loaded_meta
                raw_sp = loaded_meta.get("pricing_model")
                if raw_sp and str(raw_sp).strip():
                    prior_saved_pricing = try_resolve_pricing_key(str(raw_sp))
        except Exception:
            prior_meta = {}

    # Priority: explicit argument > saved run metadata > exact known model name > None
    resolved_pricing: str | None = (
        explicit_pricing
        if explicit_pricing is not None
        else (prior_saved_pricing or try_resolve_pricing_key(model))
    )

    provenance_hash = compute_run_provenance_hash(
        model=model,
        store_names=store_names,
        product_names=product_names,
    )
    if prior_meta.get("provenance_hash") == provenance_hash:
        prior_wall = float(prior_meta.get("wall_seconds", 0.0))

    existing_raw = load_checkpoint_predictions(ckpt_path)
    target_ids = [str(g["inquiry_id"]) for g in target_gold]
    input_hashes: dict[str, str] = {}
    existing: dict[str, dict[str, Any]] = {}
    stale_invalidated = 0

    for iid in target_ids:
        inq = inquiries_by_id[iid]
        in_hash = compute_inquiry_input_hash(
            str(inq.get("subject") or ""),
            str(inq.get("body") or ""),
        )
        input_hashes[iid] = in_hash
        cached = existing_raw.get(iid)
        if cached is not None:
            if (
                cached.get("provenance_hash") == provenance_hash
                and cached.get("input_sha256") == in_hash
            ):
                existing[iid] = cached
            else:
                stale_invalidated += 1

    pending_ids = [iid for iid in target_ids if iid not in existing]
    resumed_count = len(target_ids) - len(pending_ids)

    prior_errors = _load_error_log(err_path)
    prior_failed_attempts = len(prior_errors)
    prior_failed_retries = sum(int(e.get("retries") or 0) for e in prior_errors)
    prior_failed_429 = sum(int(e.get("http_429_count") or 0) for e in prior_errors)

    def _refresh_record_cost(rec: dict[str, Any]) -> dict[str, Any]:
        updated = dict(rec)
        updated["pricing_model"] = resolved_pricing
        if resolved_pricing is None:
            updated["estimated_cost_usd"] = None
        else:
            u = TokenUsage(
                input_tokens=int(updated.get("input_tokens") or 0),
                cached_input_tokens=int(updated.get("cached_input_tokens") or 0),
                output_tokens=int(updated.get("output_tokens") or 0),
            )
            updated["estimated_cost_usd"] = estimate_cost_usd(resolved_pricing, u)
        return updated

    if not pending_ids:
        subset_preds = {
            iid: _refresh_record_cost(existing[iid]) for iid in target_ids if iid in existing
        }
        needs_ckpt_rewrite = any(
            existing[iid].get("pricing_model") != subset_preds[iid].get("pricing_model")
            or existing[iid].get("estimated_cost_usd")
            != subset_preds[iid].get("estimated_cost_usd")
            for iid in subset_preds
        )
        if needs_ckpt_rewrite:
            merged_all = dict(existing_raw)
            merged_all.update(subset_preds)
            tmp_ckpt = ckpt_path.with_suffix(".jsonl.tmp")
            tmp_ckpt.write_text(
                "".join(
                    json.dumps(r, ensure_ascii=False) + "\n" for r in merged_all.values()
                ),
                encoding="utf-8",
            )
            tmp_ckpt.replace(ckpt_path)

        if (not meta_path.is_file()) or (prior_meta.get("pricing_model") != resolved_pricing):
            updated_meta = dict(prior_meta)
            updated_meta.setdefault("model", model)
            updated_meta.setdefault("provenance_hash", provenance_hash)
            updated_meta.setdefault("n_target", len(target_ids))
            updated_meta.setdefault("n_completed", len(subset_preds))
            updated_meta.setdefault("n_errors_last_run", 0)
            updated_meta.setdefault("cumulative_failed_attempts", prior_failed_attempts)
            updated_meta.setdefault("cumulative_failed_retries", prior_failed_retries)
            updated_meta.setdefault("cumulative_failed_http_429", prior_failed_429)
            updated_meta.setdefault("stale_invalidated_count", stale_invalidated)
            updated_meta.setdefault("wall_seconds", round(prior_wall, 3))
            updated_meta["pricing_model"] = resolved_pricing
            updated_meta["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            meta_path.write_text(
                json.dumps(updated_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return ModelRunOutcome(
            model=model,
            checkpoint_path=ckpt_path,
            predictions_by_id=subset_preds,
            errors_by_id={},
            newly_processed=0,
            resumed_count=resumed_count,
            wall_seconds=prior_wall,
            token_refreshes=token_provider.refresh_count,
            pricing_model=resolved_pricing,
            failed_attempts_total=prior_failed_attempts,
            failed_retries_total=prior_failed_retries,
            failed_http_429_total=prior_failed_429,
            stale_invalidated_count=stale_invalidated,
        )

    base_urlopen = urlopen_fn or urllib.request.urlopen
    jitter = jitter_fn or (lambda: random.uniform(0.0, 0.5))
    thread_state = threading.local()
    extractor_lock = threading.Lock()
    file_lock = threading.Lock()
    cached_extractor: dict[str, Any] = {"token": None, "client": None}

    def tracked_urlopen(req: urllib.request.Request, timeout: float = timeout_seconds) -> Any:
        _verify_store_false(req)
        try:
            return base_urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                thread_state.http_429 = getattr(thread_state, "http_429", 0) + 1
            raise

    def tracked_sleep(delay: float) -> None:
        thread_state.retries = getattr(thread_state, "retries", 0) + 1
        sleep_fn(max(0.0, delay) + max(0.0, float(jitter())))

    def get_extractor(token: str) -> Tier1FoundryExtractor:
        with extractor_lock:
            if cached_extractor["token"] == token and cached_extractor["client"] is not None:
                return cached_extractor["client"]
            cfg = FoundryClientConfig(
                endpoint=endpoint,
                model=model,
                bearer_token=token,
                api_mode="responses",
                pricing_model=resolved_pricing,
                allow_unknown_pricing=(resolved_pricing is None),
                allow_insecure_http=allow_insecure_http,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                base_backoff_seconds=base_backoff_seconds,
            )
            client = Tier1FoundryExtractor(
                cfg,
                store_names=store_names,
                product_names=product_names,
                urlopen_fn=tracked_urlopen,
                sleep_fn=tracked_sleep,
            )
            cached_extractor["token"] = token
            cached_extractor["client"] = client
            return client

    def process_one(iid: str) -> tuple[str, dict[str, Any] | None, str | None, int, int]:
        inq = inquiries_by_id[iid]
        subj = str(inq.get("subject") or "")
        body = str(inq.get("body") or "")
        thread_state.retries = 0
        thread_state.http_429 = 0

        try:
            token = token_provider.get_token()
            rec = get_extractor(token).extract_one(iid, subj, body)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                thread_state.retries += 1
                try:
                    fresh_token = token_provider.get_token(force_refresh=True, failed_token=token)
                    rec = get_extractor(fresh_token).extract_one(iid, subj, body)
                except Exception as retry_exc:
                    return (
                        iid,
                        None,
                        _sanitize_error(retry_exc),
                        int(getattr(thread_state, "retries", 0)),
                        int(getattr(thread_state, "http_429", 0)),
                    )
            else:
                return (
                    iid,
                    None,
                    _sanitize_error(exc),
                    int(getattr(thread_state, "retries", 0)),
                    int(getattr(thread_state, "http_429", 0)),
                )
        except Exception as exc:
            return (
                iid,
                None,
                _sanitize_error(exc),
                int(getattr(thread_state, "retries", 0)),
                int(getattr(thread_state, "http_429", 0)),
            )

        row = _record_to_checkpoint_dict(
            model,
            rec,
            retries=int(getattr(thread_state, "retries", 0)),
            http_429_count=int(getattr(thread_state, "http_429", 0)),
            provenance_hash=provenance_hash,
            input_sha256=input_hashes[iid],
            pricing_model=resolved_pricing,
        )
        return iid, row, None, row["retries"], row["http_429_count"]

    start_wall = time.perf_counter()
    newly_processed = 0
    errors_by_id: dict[str, str] = {}
    run_failed_retries = 0
    run_failed_429 = 0
    workers = max(1, int(max_workers))

    with (
        ckpt_path.open("a", encoding="utf-8") as ckpt_fh,
        concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        future_to_iid = {pool.submit(process_one, iid): iid for iid in pending_ids}
        for done_idx, fut in enumerate(concurrent.futures.as_completed(future_to_iid), start=1):
            fallback_iid = future_to_iid[fut]
            try:
                iid, row, err, attempt_retries, attempt_429 = fut.result()
            except Exception as exc:
                iid = fallback_iid
                row = None
                err = _sanitize_error(exc)
                attempt_retries = 0
                attempt_429 = 0

            if row is not None:
                with file_lock:
                    existing[iid] = row
                    ckpt_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    ckpt_fh.flush()
                newly_processed += 1
            else:
                errors_by_id[iid] = err or "UnknownError"
                run_failed_retries += attempt_retries
                run_failed_429 += attempt_429
                with file_lock, err_path.open("a", encoding="utf-8") as efh:
                    efh.write(
                        json.dumps(
                            {
                                "inquiry_id": iid,
                                "model": model,
                                "provenance_hash": provenance_hash,
                                "error": errors_by_id[iid],
                                "retries": attempt_retries,
                                "http_429_count": attempt_429,
                                "timestamp_utc": datetime.now(UTC).isoformat(
                                    timespec="seconds"
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if progress_every > 0 and (
                done_idx % progress_every == 0 or done_idx == len(pending_ids)
            ):
                elapsed = time.perf_counter() - start_wall
                print(
                    f"[{model}] progress: {resumed_count + newly_processed}/{len(target_ids)} "
                    f"(new={newly_processed}, errors={len(errors_by_id)}, "
                    f"elapsed={elapsed:.1f}s)",
                    flush=True,
                )

    run_wall = time.perf_counter() - start_wall
    total_wall = prior_wall + run_wall
    total_failed_attempts = prior_failed_attempts + len(errors_by_id)
    total_failed_retries = prior_failed_retries + run_failed_retries
    total_failed_429 = prior_failed_429 + run_failed_429
    meta_path.write_text(
        json.dumps(
            {
                "model": model,
                "pricing_model": resolved_pricing,
                "provenance_hash": provenance_hash,
                "n_target": len(target_ids),
                "n_completed": sum(1 for iid in target_ids if iid in existing),
                "n_errors_last_run": len(errors_by_id),
                "cumulative_failed_attempts": total_failed_attempts,
                "cumulative_failed_retries": total_failed_retries,
                "cumulative_failed_http_429": total_failed_429,
                "stale_invalidated_count": stale_invalidated,
                "wall_seconds": round(total_wall, 3),
                "last_run_wall_seconds": round(run_wall, 3),
                "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    subset_preds = {
        iid: _refresh_record_cost(existing[iid]) for iid in target_ids if iid in existing
    }
    return ModelRunOutcome(
        model=model,
        checkpoint_path=ckpt_path,
        predictions_by_id=subset_preds,
        errors_by_id=errors_by_id,
        newly_processed=newly_processed,
        resumed_count=resumed_count,
        wall_seconds=total_wall,
        token_refreshes=token_provider.refresh_count,
        pricing_model=resolved_pricing,
        failed_attempts_total=total_failed_attempts,
        failed_retries_total=total_failed_retries,
        failed_http_429_total=total_failed_429,
        stale_invalidated_count=stale_invalidated,
    )


def build_regex_predictions(
    gold_records: list[dict[str, Any]],
    inquiries_by_id: dict[str, dict[str, Any]],
    *,
    store_names: dict[str, str],
    products_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Run deterministic regex + conservative product dictionary extraction on gold records."""
    preds: dict[str, dict[str, Any]] = {}
    for gold in gold_records:
        iid = str(gold["inquiry_id"])
        rec = inquiries_by_id[iid]
        combined = f"{rec.get('subject') or ''}\n{rec.get('body') or ''}"
        ent = extract_inquiry_entities(combined, store_names=store_names, products_df=products_df)
        merged_stores = list(ent["store_ids"])
        for extra_store in ent["standalone_store_ids"] + ent["pos_derived_store_ids"]:
            if extra_store not in merged_stores:
                merged_stores.append(extra_store)
        preds[iid] = {
            "inquiry_id": iid,
            "order_ids": list(ent["order_ids"]),
            "lot_nos": list(ent["lot_nos"]),
            "partial_lot_nos": list(ent["partial_lot_nos"]),
            "store_ids": merged_stores,
            "product_ids": [pid for pid, _, _ in ent["product_hits"]],
        }
    return preds


def build_hybrid_predictions(
    regex_preds: dict[str, dict[str, Any]],
    llm_preds: dict[str, dict[str, Any]],
    *,
    product_mode: str = "union",
) -> dict[str, dict[str, Any]]:
    """Combine regex deterministic core IDs with LLM product/category/implicit signals.

    - Core 4 IDs (order_ids, lot_nos, partial_lot_nos, store_ids): strictly from regex
      (guarantees 100% precision and 0% negative-control ID fabrication).
    - product_ids: ``"union"`` merges regex exact hits + LLM resolved products (default),
      or ``"llm_only"`` takes LLM product_ids alone.
    - predicted_category & has_implicit_purchase_ref: from LLM output.
    """
    if product_mode not in {"union", "llm_only"}:
        raise ValueError(f"Unsupported product_mode: {product_mode!r}")

    hybrid: dict[str, dict[str, Any]] = {}
    for iid, rpred in regex_preds.items():
        lpred = llm_preds.get(iid)
        if lpred is None:
            continue
        if product_mode == "union":
            merged_products: list[str] = []
            seen: set[str] = set()
            for pid in list(rpred.get("product_ids") or []) + list(lpred.get("product_ids") or []):
                if pid and pid not in seen:
                    seen.add(pid)
                    merged_products.append(pid)
        else:
            merged_products = list(lpred.get("product_ids") or [])

        hybrid[iid] = {
            "inquiry_id": iid,
            "order_ids": list(rpred.get("order_ids") or []),
            "lot_nos": list(rpred.get("lot_nos") or []),
            "partial_lot_nos": list(rpred.get("partial_lot_nos") or []),
            "store_ids": list(rpred.get("store_ids") or []),
            "product_ids": merged_products,
            "predicted_category": lpred.get("predicted_category"),
            "has_implicit_purchase_ref": lpred.get("has_implicit_purchase_ref"),
            # Carry through LLM usage/latency/retry telemetry for cost accounting.
            "input_tokens": lpred.get("input_tokens", 0),
            "cached_input_tokens": lpred.get("cached_input_tokens", 0),
            "output_tokens": lpred.get("output_tokens", 0),
            "estimated_cost_usd": lpred.get("estimated_cost_usd"),
            "latency_ms": lpred.get("latency_ms", 0.0),
            "retries": lpred.get("retries", 0),
            "http_429_count": lpred.get("http_429_count", 0),
        }
    return hybrid


def compute_implicit_purchase_metrics(
    gold_records: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute binary TP/FP/TN/FN and conservative + answered-only P/R/F1/Accuracy.

    Unanswered positive gold items are counted in ``fn_missing`` and included in
    conservative ``recall`` / ``f1`` so partial coverage never inflates F1.
    """
    tp = fp = tn = fn = answered = fn_missing = tn_missing = 0
    for gold in gold_records:
        iid = str(gold["inquiry_id"])
        pred = predictions_by_id.get(iid)
        g_val = bool(gold["has_implicit_purchase_ref"])
        if not pred or pred.get("has_implicit_purchase_ref") is None:
            if g_val:
                fn_missing += 1
            else:
                tn_missing += 1
            continue
        answered += 1
        p_val = bool(pred["has_implicit_purchase_ref"])
        if g_val and p_val:
            tp += 1
        elif not g_val and p_val:
            fp += 1
        elif not g_val and not p_val:
            tn += 1
        else:
            fn += 1

    n_total = len(gold_records)
    unanswered = n_total - answered
    if answered == 0:
        return {
            "n_answered": 0,
            "n_unanswered": unanswered,
            "n_total": n_total,
            "coverage": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": fn_missing,
            "fn_missing": fn_missing,
            "precision": None,
            "recall": None,
            "f1": None,
            "answered_only_recall": None,
            "answered_only_f1": None,
            "accuracy": None,
        }
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    total_fn = fn + fn_missing
    recall = tp / (tp + total_fn) if (tp + total_fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ans_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    ans_f1 = (
        (2.0 * precision * ans_recall / (precision + ans_recall))
        if (precision + ans_recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / n_total if n_total > 0 else 0.0
    return {
        "n_answered": answered,
        "n_unanswered": unanswered,
        "n_total": n_total,
        "coverage": answered / n_total if n_total > 0 else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": total_fn,
        "fn_missing": fn_missing,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "answered_only_recall": ans_recall,
        "answered_only_f1": ans_f1,
        "accuracy": accuracy,
    }


def compute_population_stratum_counts(
    inquiries_by_id: dict[str, dict[str, Any]],
    store_names: dict[str, str],
) -> dict[str, int]:
    """Compute exact 6-stratum population sizes across the full Contoso inquiry corpus."""
    counts: Counter[str] = Counter()
    for rec in inquiries_by_id.values():
        combined = f"{rec.get('subject') or ''}\n{rec.get('body') or ''}"
        ext = extract_inquiry_ids(combined, store_names=store_names)
        counts[assign_stratum(rec, ext)] += 1
    return dict(counts)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def compute_telemetry_summary(
    predictions_by_id: dict[str, dict[str, Any]],
    *,
    pricing_model: str | None,
    wall_seconds: float | None = None,
    error_count: int = 0,
    failed_attempts_total: int = 0,
    failed_retries_total: int = 0,
    failed_http_429_total: int = 0,
    total_corpus_size: int = TOTAL_CONTOSO_INQUIRIES,
    gold_records: list[dict[str, Any]] | None = None,
    population_stratum_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Aggregate token usage, sample/stratified corpus costs, latency, and retries."""
    n = len(predictions_by_id)
    has_llm_telemetry = any(
        ("input_tokens" in rec or "output_tokens" in rec or "latency_ms" in rec)
        for rec in predictions_by_id.values()
    )
    if n == 0 or (pricing_model is None and not has_llm_telemetry):
        return {
            "n_scored": n,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "uncached_input_tokens": 0,
            "output_tokens": 0,
            "cache_hit_rate": 0.0,
            "cost_sample_usd": 0.0,
            "cost_per_1k_usd": 0.0,
            "cost_full_9523_usd": 0.0,
            "cost_full_9523_stratified_usd": 0.0,
            "latency_median_ms": None,
            "latency_mean_ms": None,
            "latency_p95_ms": None,
            "latency_max_ms": None,
            "latency_sum_ms": 0.0,
            "wall_seconds": wall_seconds,
            "retry_count": failed_retries_total,
            "http_429_count": failed_http_429_total,
            "error_count": error_count,
            "cumulative_failed_attempts": failed_attempts_total,
        }

    resolved_pricing = try_resolve_pricing_key(pricing_model)
    total_usage = TokenUsage()
    latencies: list[float] = []
    retries = failed_retries_total
    http_429 = failed_http_429_total
    per_id_cost: dict[str, float] = {}
    for iid, rec in predictions_by_id.items():
        u = TokenUsage(
            input_tokens=int(rec.get("input_tokens") or 0),
            cached_input_tokens=int(rec.get("cached_input_tokens") or 0),
            output_tokens=int(rec.get("output_tokens") or 0),
        )
        total_usage = total_usage + u
        if resolved_pricing is not None:
            per_id_cost[iid] = estimate_cost_usd(resolved_pricing, u)
        lat = rec.get("latency_ms")
        if lat is not None:
            latencies.append(float(lat))
        retries += int(rec.get("retries") or 0)
        http_429 += int(rec.get("http_429_count") or 0)

    sample_cost: float | None = (
        estimate_cost_usd(resolved_pricing, total_usage) if resolved_pricing is not None else None
    )
    uncached = max(total_usage.input_tokens - total_usage.cached_input_tokens, 0)
    cache_rate = (
        total_usage.cached_input_tokens / total_usage.input_tokens
        if total_usage.input_tokens > 0
        else 0.0
    )

    stratified_cost: float | None = None
    if resolved_pricing is not None and gold_records and population_stratum_counts:
        costs_by_stratum: dict[str, list[float]] = {}
        for g in gold_records:
            iid = str(g["inquiry_id"])
            if iid in per_id_cost:
                costs_by_stratum.setdefault(str(g["stratum"]), []).append(per_id_cost[iid])
        if all(
            len(costs_by_stratum.get(st, [])) > 0
            for st, pop_n in population_stratum_counts.items()
            if pop_n > 0
        ):
            stratified_cost = round(
                sum(
                    (sum(costs_by_stratum[st]) / len(costs_by_stratum[st])) * pop_n
                    for st, pop_n in population_stratum_counts.items()
                    if pop_n > 0
                ),
                4,
            )

    latencies.sort()
    return {
        "n_scored": n,
        "input_tokens": total_usage.input_tokens,
        "cached_input_tokens": total_usage.cached_input_tokens,
        "uncached_input_tokens": uncached,
        "output_tokens": total_usage.output_tokens,
        "cache_hit_rate": round(cache_rate, 6),
        "cost_sample_usd": round(sample_cost, 6) if sample_cost is not None else None,
        "cost_per_1k_usd": (
            round(sample_cost * (1000.0 / n), 6) if sample_cost is not None else None
        ),
        "cost_full_9523_usd": (
            round(sample_cost * (total_corpus_size / n), 4) if sample_cost is not None else None
        ),
        "cost_full_9523_stratified_usd": stratified_cost,
        "latency_median_ms": round(_percentile(latencies, 50.0), 2) if latencies else None,
        "latency_mean_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "latency_p95_ms": round(_percentile(latencies, 95.0), 2) if latencies else None,
        "latency_max_ms": round(latencies[-1], 2) if latencies else None,
        "latency_sum_ms": round(sum(latencies), 2),
        "wall_seconds": round(wall_seconds, 3) if wall_seconds is not None else None,
        "retry_count": retries,
        "http_429_count": http_429,
        "error_count": error_count,
        "cumulative_failed_attempts": failed_attempts_total,
    }


def analyze_model_errors(
    gold_records: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
    *,
    regex_preds: dict[str, dict[str, Any]],
    inquiries_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build structured error analysis comparing a model against gold and regex baseline."""
    entity_fp_examples: dict[str, list[dict[str, Any]]] = {k: [] for k in ENTITY_FIELD_MAP}
    entity_fn_examples: dict[str, list[dict[str, Any]]] = {k: [] for k in ENTITY_FIELD_MAP}
    stratum6_fp_records: list[dict[str, Any]] = []
    stratum4_cat_confusions: Counter[str] = Counter()
    stratum4_cat_errors: list[dict[str, Any]] = []
    implicit_fp_ids: list[str] = []
    implicit_fn_ids: list[str] = []
    regex_wins_core: list[dict[str, Any]] = []
    model_wins_product: list[dict[str, Any]] = []
    regex_wins_product: list[dict[str, Any]] = []

    for gold in gold_records:
        iid = str(gold["inquiry_id"])
        pred = predictions_by_id.get(iid)
        if not pred:
            continue
        rpred = regex_preds.get(iid, {})
        inq = inquiries_by_id.get(iid, {})
        subj = str(inq.get("subject") or "")
        stratum = str(gold["stratum"])

        rec_s6_fps: dict[str, list[str]] = {}
        for pred_key, gold_key in ENTITY_FIELD_MAP.items():
            g_set = _norm_set(pred_key, gold.get(gold_key))
            p_set = _norm_set(pred_key, pred.get(pred_key))
            r_set = _norm_set(pred_key, rpred.get(pred_key))

            fps = sorted(p_set - g_set)
            fns = sorted(g_set - p_set)
            if fps:
                rec_s6_fps[pred_key] = fps
                if len(entity_fp_examples[pred_key]) < 15:
                    entity_fp_examples[pred_key].append(
                        {
                            "inquiry_id": iid,
                            "stratum": stratum,
                            "subject": subj[:60],
                            "gold": sorted(g_set),
                            "pred": sorted(p_set),
                            "fp": fps,
                            "evidence_note": gold.get("evidence_note", ""),
                        }
                    )
            if fns and len(entity_fn_examples[pred_key]) < 15:
                entity_fn_examples[pred_key].append(
                    {
                        "inquiry_id": iid,
                        "stratum": stratum,
                        "subject": subj[:60],
                        "gold": sorted(g_set),
                        "pred": sorted(p_set),
                        "fn": fns,
                        "evidence_note": gold.get("evidence_note", ""),
                    }
                )

            # Regex vs Model comparison
            if pred_key in CORE_ID_FIELDS and (r_set == g_set) and (p_set != g_set):
                regex_wins_core.append(
                    {
                        "inquiry_id": iid,
                        "field": pred_key,
                        "stratum": stratum,
                        "gold": sorted(g_set),
                        "model_pred": sorted(p_set),
                    }
                )
            if pred_key == "product_ids":
                model_tp = len(p_set & g_set)
                regex_tp = len(r_set & g_set)
                if model_tp > regex_tp and len(p_set - g_set) == 0:
                    model_wins_product.append(
                        {
                            "inquiry_id": iid,
                            "stratum": stratum,
                            "gold": sorted(g_set),
                            "regex_pred": sorted(r_set),
                            "model_pred": sorted(p_set),
                        }
                    )
                elif regex_tp > model_tp:
                    regex_wins_product.append(
                        {
                            "inquiry_id": iid,
                            "stratum": stratum,
                            "gold": sorted(g_set),
                            "regex_pred": sorted(r_set),
                            "model_pred": sorted(p_set),
                        }
                    )

        if stratum == "stratum_6_negative_control" and rec_s6_fps:
            stratum6_fp_records.append(
                {
                    "inquiry_id": iid,
                    "subject": subj[:60],
                    "fp_by_field": rec_s6_fps,
                    "evidence_note": gold.get("evidence_note", ""),
                }
            )

        if stratum == "stratum_4_uncategorized" and pred.get("predicted_category") is not None:
            exp_cat = str(gold["expected_category"])
            got_cat = str(pred["predicted_category"]).strip()
            if got_cat != exp_cat:
                stratum4_cat_confusions[f"{exp_cat} -> {got_cat}"] += 1
                stratum4_cat_errors.append(
                    {
                        "inquiry_id": iid,
                        "subject": subj[:60],
                        "expected": exp_cat,
                        "predicted": got_cat,
                    }
                )

        if pred.get("has_implicit_purchase_ref") is not None:
            g_imp = bool(gold["has_implicit_purchase_ref"])
            p_imp = bool(pred["has_implicit_purchase_ref"])
            if not g_imp and p_imp:
                implicit_fp_ids.append(iid)
            elif g_imp and not p_imp:
                implicit_fn_ids.append(iid)

    return {
        "entity_fp_examples": entity_fp_examples,
        "entity_fn_examples": entity_fn_examples,
        "stratum6_fp_records": stratum6_fp_records,
        "stratum4_category_confusion_top": stratum4_cat_confusions.most_common(15),
        "stratum4_category_error_count": len(stratum4_cat_errors),
        "stratum4_category_errors_sample": stratum4_cat_errors[:15],
        "implicit_fp_count": len(implicit_fp_ids),
        "implicit_fn_count": len(implicit_fn_ids),
        "implicit_fp_sample_ids": implicit_fp_ids[:15],
        "implicit_fn_sample_ids": implicit_fn_ids[:15],
        "regex_wins_core_count": len(regex_wins_core),
        "regex_wins_core_sample": regex_wins_core[:15],
        "model_wins_product_clean_count": len(model_wins_product),
        "model_wins_product_clean_sample": model_wins_product[:10],
        "regex_wins_product_count": len(regex_wins_product),
        "regex_wins_product_sample": regex_wins_product[:10],
    }


def evaluate_method_entry(
    *,
    method_id: str,
    label: str,
    gold_records: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
    regex_preds: dict[str, dict[str, Any]],
    inquiries_by_id: dict[str, dict[str, Any]],
    pricing_model: str | None,
    wall_seconds: float | None = None,
    error_count: int = 0,
    failed_attempts_total: int = 0,
    failed_retries_total: int = 0,
    failed_http_429_total: int = 0,
    population_stratum_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate one method (regex, single model, or hybrid) into a uniform JSON entry."""
    report = evaluate_predictions(gold_records, predictions_by_id, strict_coverage=False)
    imp = compute_implicit_purchase_metrics(gold_records, predictions_by_id)
    telemetry = compute_telemetry_summary(
        predictions_by_id,
        pricing_model=pricing_model,
        wall_seconds=wall_seconds,
        error_count=error_count,
        failed_attempts_total=failed_attempts_total,
        failed_retries_total=failed_retries_total,
        failed_http_429_total=failed_http_429_total,
        gold_records=gold_records,
        population_stratum_counts=population_stratum_counts,
    )
    s6 = report.by_stratum.get("stratum_6_negative_control")
    s4_total = sum(1 for g in gold_records if g["stratum"] == "stratum_4_uncategorized")
    s4_correct = sum(
        1
        for g in gold_records
        if g["stratum"] == "stratum_4_uncategorized"
        and g["inquiry_id"] in predictions_by_id
        and predictions_by_id[g["inquiry_id"]].get("predicted_category") is not None
        and str(predictions_by_id[g["inquiry_id"]]["predicted_category"]).strip()
        == str(g["expected_category"])
    )
    errors = analyze_model_errors(
        gold_records,
        predictions_by_id,
        regex_preds=regex_preds,
        inquiries_by_id=inquiries_by_id,
    )
    return {
        "method_id": method_id,
        "label": label,
        "pricing_model": pricing_model,
        "evaluation": report.to_dict(),
        "stratum4_category": {
            "correct": s4_correct if report.stratum4_category_accuracy is not None else None,
            "total": s4_total,
            "accuracy": report.stratum4_category_accuracy,
        },
        "implicit_purchase_ref": imp,
        "stratum6_negative_control": {
            "n_records": s6.n_records if s6 else 0,
            "n_evaluated": s6.n_evaluated if s6 else 0,
            "core_id_fp_records": s6.core_id_fp_records if s6 else 0,
            "core_id_fabrication_rate": s6.core_id_fabrication_rate if s6 else None,
            "any_entity_fp_records": s6.any_entity_fp_records if s6 else 0,
            "any_entity_fp_rate": s6.any_entity_fp_rate if s6 else None,
        },
        "telemetry": telemetry,
        "error_analysis": errors,
    }


def compile_benchmark_summary(
    *,
    gold_records: list[dict[str, Any]],
    inquiries_by_id: dict[str, dict[str, Any]],
    store_names: dict[str, str],
    products_df: pd.DataFrame,
    model_outcomes: dict[str, ModelRunOutcome],
    population_stratum_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble full benchmark comparison across regex, Tier 1 models, and hybrids."""
    regex_preds = build_regex_predictions(
        gold_records,
        inquiries_by_id,
        store_names=store_names,
        products_df=products_df,
    )

    methods: dict[str, dict[str, Any]] = {}
    methods["regex_baseline"] = evaluate_method_entry(
        method_id="regex_baseline",
        label="正規表現ベースライン",
        gold_records=gold_records,
        predictions_by_id=regex_preds,
        regex_preds=regex_preds,
        inquiries_by_id=inquiries_by_id,
        pricing_model=None,
        wall_seconds=0.0,
        error_count=0,
        population_stratum_counts=population_stratum_counts,
    )

    for model, outcome in model_outcomes.items():
        slug = _safe_model_slug(model)
        eff_pricing = (
            outcome.pricing_model
            if outcome.pricing_model is not None
            else try_resolve_pricing_key(model)
        )
        methods[model] = evaluate_method_entry(
            method_id=model,
            label=f"Tier 1 {model}",
            gold_records=gold_records,
            predictions_by_id=outcome.predictions_by_id,
            regex_preds=regex_preds,
            inquiries_by_id=inquiries_by_id,
            pricing_model=eff_pricing,
            wall_seconds=outcome.wall_seconds,
            error_count=len(outcome.errors_by_id),
            failed_attempts_total=outcome.failed_attempts_total,
            failed_retries_total=outcome.failed_retries_total,
            failed_http_429_total=outcome.failed_http_429_total,
            population_stratum_counts=population_stratum_counts,
        )

        # Hybrid (Regex core 4 IDs + Union regex/LLM products + LLM category & implicit ref)
        hybrid_union = build_hybrid_predictions(
            regex_preds, outcome.predictions_by_id, product_mode="union"
        )
        methods[f"hybrid_{slug}"] = evaluate_method_entry(
            method_id=f"hybrid_{slug}",
            label=f"ハイブリッド (正規表現 + {model})",
            gold_records=gold_records,
            predictions_by_id=hybrid_union,
            regex_preds=regex_preds,
            inquiries_by_id=inquiries_by_id,
            pricing_model=eff_pricing,
            wall_seconds=outcome.wall_seconds,
            error_count=len(outcome.errors_by_id),
            failed_attempts_total=outcome.failed_attempts_total,
            failed_retries_total=outcome.failed_retries_total,
            failed_http_429_total=outcome.failed_http_429_total,
            population_stratum_counts=population_stratum_counts,
        )

    return {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_gold_records": len(gold_records),
        "total_corpus_inquiries": TOTAL_CONTOSO_INQUIRIES,
        "population_stratum_counts": population_stratum_counts,
        "api_mode": "responses",
        "store_flag": False,
        "auth_mode": "entra_id_keyless_bearer",
        "methods": methods,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _fmt_f1(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def print_summary_table(summary: dict[str, Any]) -> None:
    """Print a compact console comparison table of all evaluated methods."""
    print(f"\n=== Tier 1 Benchmark Summary (n={summary['n_gold_records']}) ===")
    header = (
        f"{'Method':28s} | {'Core4 F1':8s} | {'All5 F1':7s} | {'Prod F1':7s} | "
        f"{'S4 Cat':6s} | {'Imp F1':6s} | {'S6 CoreFP':9s} | {'S6 AnyFP':8s} | {'9523 USD':8s}"
    )
    print(header)
    print("-" * len(header))
    for mid, m in summary["methods"].items():
        ev = m["evaluation"]
        core_f1 = ev["core_ids_micro"]["f1"]
        all_f1 = ev["overall_micro"]["f1"]
        prod_f1 = ev["by_entity"]["product_ids"]["f1"]
        s4_acc = m["stratum4_category"]["accuracy"]
        imp_f1 = m["implicit_purchase_ref"]["f1"]
        s6 = m["stratum6_negative_control"]
        cost_9523 = m["telemetry"]["cost_full_9523_usd"]
        cost_str = f"${cost_9523:7.2f}" if cost_9523 is not None else f"{'N/A':>8s}"
        s6_core = f"{s6['core_id_fp_records']}/{s6['n_evaluated']}"
        s6_any = f"{s6['any_entity_fp_records']}/{s6['n_evaluated']}"
        print(
            f"{mid:28s} | {_fmt_f1(core_f1):8s} | {_fmt_f1(all_f1):7s} | "
            f"{_fmt_f1(prod_f1):7s} | {_fmt_pct(s4_acc):6s} | {_fmt_f1(imp_f1):6s} | "
            f"{s6_core:9s} | {s6_any:8s} | {cost_str}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Tier 1 Microsoft Foundry benchmark runner."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Tier 1 Microsoft Foundry gpt-6 benchmark against inquiry_gold_300.jsonl."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Model deployment names to evaluate (accepts 'deployment' or "
            "'deployment:pricing_model'). When omitted, uses FOUNDRY_MODEL_DEPLOYMENT_MINI / "
            "FOUNDRY_MODEL_DEPLOYMENT_NANO from env/.env if set, otherwise defaults to "
            "'gpt-6.1-terra gpt-6-luna'."
        ),
    )
    parser.add_argument(
        "--pricing-map",
        nargs="*",
        default=None,
        help=(
            "Optional explicit deployment=pricing_model overrides for cost estimation "
            "(e.g. --pricing-map my-luna-prod=gpt-6-luna)."
        ),
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY_OUT)
    parser.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="If > 0, run only N stratified items as a smoke test.",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--base-backoff", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip API calls and aggregate existing checkpoint JSONLs only.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    env_path = resolve_env_file(args.env_file)
    env_values = load_dotenv_readonly(env_path) if env_path else {}
    deployment_specs = resolve_benchmark_deployments(
        args.models,
        env_values=env_values,
        pricing_map_args=args.pricing_map,
    )

    data_root = resolve_data_root(args.data_root)
    gold_all = load_gold_300(args.gold)
    target_gold = select_smoke_subset(gold_all, args.smoke) if args.smoke > 0 else gold_all

    inquiries = load_inquiries_jsonl(data_root / "06_customer_support/inquiries.jsonl")
    inquiries_by_id = {str(r["inquiry_id"]): r for r in inquiries}
    store_names = load_retail_store_names(data_root)
    products_df = pd.read_csv(data_root / "01_retail_ec/products.csv")
    product_names = load_product_names(data_root)

    model_outcomes: dict[str, ModelRunOutcome] = {}
    if args.evaluate_only:
        target_ids = [str(g["inquiry_id"]) for g in target_gold]
        for spec in deployment_specs:
            model = spec.deployment
            slug = _safe_model_slug(model)
            ckpt_path = Path(args.checkpoint_dir) / f"{slug}_predictions.jsonl"
            err_path = Path(args.checkpoint_dir) / f"{slug}_errors.jsonl"
            meta_path = Path(args.checkpoint_dir) / f"{slug}_run_meta.json"
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint file not found for deployment {model!r}: {ckpt_path}. "
                    f"Specify --models matching existing checkpoints in {args.checkpoint_dir}."
                )
            existing = load_checkpoint_predictions(ckpt_path)
            err_rows = _load_error_log(err_path)
            wall = 0.0
            meta_pricing: str | None = None
            if meta_path.is_file():
                meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                wall = float(meta_obj.get("wall_seconds", 0.0))
                raw_mp = meta_obj.get("pricing_model")
                if raw_mp and str(raw_mp).strip():
                    meta_pricing = try_resolve_pricing_key(str(raw_mp))
            # Priority: explicit CLI/env pricing > saved meta pricing > auto exact match > None
            if spec.pricing_source == "explicit":
                eff_pricing = spec.pricing_model
            elif meta_pricing is not None:
                eff_pricing = meta_pricing
            else:
                eff_pricing = spec.pricing_model
            unresolved_errs = {
                str(e["inquiry_id"]): str(e.get("error") or "Error")
                for e in err_rows
                if str(e.get("inquiry_id") or "") not in existing
            }
            model_outcomes[model] = ModelRunOutcome(
                model=model,
                checkpoint_path=ckpt_path,
                predictions_by_id={iid: existing[iid] for iid in target_ids if iid in existing},
                errors_by_id=unresolved_errs,
                newly_processed=0,
                resumed_count=sum(1 for iid in target_ids if iid in existing),
                wall_seconds=wall,
                token_refreshes=0,
                pricing_model=eff_pricing,
                failed_attempts_total=len(err_rows),
                failed_retries_total=sum(int(e.get("retries") or 0) for e in err_rows),
                failed_http_429_total=sum(int(e.get("http_429_count") or 0) for e in err_rows),
            )
    else:
        endpoint = resolve_foundry_endpoint(env_values)
        token_provider = EntraTokenProvider()
        # Verify token acquisition once upfront before dispatching parallel workers.
        token_provider.get_token()

        for spec in deployment_specs:
            model = spec.deployment
            pricing_label = spec.pricing_model or "unknown(cost=N/A)"
            print(
                f"Starting Tier 1 benchmark for deployment={model} "
                f"(pricing_model={pricing_label}, target={len(target_gold)} items, "
                f"workers={args.max_workers}, store=False)...",
                flush=True,
            )
            outcome = run_model_benchmark(
                model=model,
                endpoint=endpoint,
                target_gold=target_gold,
                inquiries_by_id=inquiries_by_id,
                store_names=store_names,
                product_names=product_names,
                token_provider=token_provider,
                checkpoint_dir=args.checkpoint_dir,
                max_workers=args.max_workers,
                max_retries=args.max_retries,
                base_backoff_seconds=args.base_backoff,
                timeout_seconds=args.timeout,
                pricing_model=(
                    spec.pricing_model if spec.pricing_source == "explicit" else None
                ),
            )
            model_outcomes[model] = outcome
            print(
                f"Completed deployment={model}: "
                f"scored={len(outcome.predictions_by_id)}/{len(target_gold)}, "
                f"new={outcome.newly_processed}, resumed={outcome.resumed_count}, "
                f"errors={len(outcome.errors_by_id)}, wall={outcome.wall_seconds:.1f}s",
                flush=True,
            )

    pop_strata = compute_population_stratum_counts(inquiries_by_id, store_names)
    summary = compile_benchmark_summary(
        gold_records=target_gold,
        inquiries_by_id=inquiries_by_id,
        store_names=store_names,
        products_df=products_df,
        model_outcomes=model_outcomes,
        population_stratum_counts=pop_strata,
    )
    summary_out = Path(args.summary_out)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_summary_table(summary)
    print(f"\nSaved summary JSON to: {summary_out}")


if __name__ == "__main__":
    main()
