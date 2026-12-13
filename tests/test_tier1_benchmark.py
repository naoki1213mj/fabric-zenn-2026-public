"""Unit tests for scripts.nlp.run_tier1_benchmark (offline, zero network calls)."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts.nlp.run_tier1_benchmark import (
    EntraTokenProvider,
    ModelRunOutcome,
    _sanitize_error,
    build_hybrid_predictions,
    compile_benchmark_summary,
    compute_implicit_purchase_metrics,
    compute_telemetry_summary,
    load_dotenv_readonly,
    resolve_foundry_endpoint,
    run_model_benchmark,
    select_smoke_subset,
)


class _DummyHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _DummyHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _sample_gold_and_inquiries() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    gold = [
        {
            "inquiry_id": "INQ-1",
            "stratum": "stratum_1_lot_quality",
            "expected_order_ids": ["S03-260710-0001"],
            "expected_lot_nos": ["L260708-R2-01"],
            "expected_partial_lots": [],
            "expected_store_ids": ["S03"],
            "expected_product_mentions": ["P008"],
            "has_implicit_purchase_ref": True,
            "expected_category": "商品品質",
            "evidence_note": "test1",
        },
        {
            "inquiry_id": "INQ-2",
            "stratum": "stratum_4_uncategorized",
            "expected_order_ids": [],
            "expected_lot_nos": [],
            "expected_partial_lots": [],
            "expected_store_ids": [],
            "expected_product_mentions": ["P060"],
            "has_implicit_purchase_ref": True,
            "expected_category": "配送・お届け",
            "evidence_note": "test2",
        },
        {
            "inquiry_id": "INQ-3",
            "stratum": "stratum_6_negative_control",
            "expected_order_ids": [],
            "expected_lot_nos": [],
            "expected_partial_lots": [],
            "expected_store_ids": [],
            "expected_product_mentions": [],
            "has_implicit_purchase_ref": False,
            "expected_category": "ご意見・ご要望",
            "evidence_note": "test3",
        },
    ]
    inquiries = {
        "INQ-1": {
            "inquiry_id": "INQ-1",
            "subject": "苦い豆について",
            "body": "渋谷店の注文 S03-260710-0001 ロット L260708-R2-01 のコロンビアが焦げ臭い。",
        },
        "INQ-2": {
            "inquiry_id": "INQ-2",
            "subject": "届きません",
            "body": "先日注文したバウムクーヘンがまだ届いていません。",
        },
        "INQ-3": {
            "inquiry_id": "INQ-3",
            "subject": "要望",
            "body": "いつも美味しいコーヒーをありがとうございます。新メニューに期待しています。",
        },
    }
    return gold, inquiries


def test_entra_token_provider_caches_and_refreshes_on_expiry_or_401() -> None:
    clock = [1000.0]
    issued: list[tuple[str, float]] = [
        ("tok-1", 1600.0),
        ("tok-2", 2600.0),
        ("tok-3", 3600.0),
    ]
    idx = [0]

    def fake_fetch() -> tuple[str, float]:
        val = issued[idx[0]]
        idx[0] += 1
        return val

    provider = EntraTokenProvider(
        fake_fetch,
        refresh_margin_seconds=300.0,
        now_fn=lambda: clock[0],
    )
    assert provider.get_token() == "tok-1"
    assert provider.get_token() == "tok-1"
    assert provider.refresh_count == 1

    # Advance within 300s of 1600 -> triggers proactive refresh
    clock[0] = 1350.0
    assert provider.get_token() == "tok-2"
    assert provider.refresh_count == 2

    # Force refresh on 401 with current token
    assert provider.get_token(force_refresh=True, failed_token="tok-2") == "tok-3"
    assert provider.refresh_count == 3

    # Stale 401 from another worker carrying old tok-2 should NOT trigger a duplicate fetch
    assert provider.get_token(force_refresh=True, failed_token="tok-2") == "tok-3"
    assert provider.refresh_count == 3


def test_load_dotenv_readonly_and_endpoint_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FOUNDRY_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("FOUNDRY_ACCOUNT_ENDPOINT", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        'FOUNDRY_ACCOUNT_ENDPOINT="https://example-acct.example.invalid/"\n'
        "FOUNDRY_OPENAI_ENDPOINT=https://example-oai.example.invalid/\n",
        encoding="utf-8",
    )
    parsed = load_dotenv_readonly(env_file)
    assert resolve_foundry_endpoint(parsed) == "https://example-oai.example.invalid"


def test_select_smoke_subset_round_robin_across_strata() -> None:
    gold = [
        {"inquiry_id": f"A{i}", "stratum": "s1"} for i in range(3)
    ] + [
        {"inquiry_id": f"B{i}", "stratum": "s2"} for i in range(3)
    ] + [
        {"inquiry_id": f"C{i}", "stratum": "s3"} for i in range(3)
    ]
    sub = select_smoke_subset(gold, 5)
    assert [r["inquiry_id"] for r in sub] == ["A0", "B0", "C0", "A1", "B1"]


def test_run_model_benchmark_enforces_store_false_handles_429_401_and_resumes(
    tmp_path: Path,
) -> None:
    gold, inquiries = _sample_gold_and_inquiries()
    calls: list[dict[str, Any]] = []
    attempt_counter = {"INQ-1": 0, "INQ-2": 0, "INQ-3": 0}
    token_calls = [0]

    def fake_fetch_token() -> tuple[str, float]:
        token_calls[0] += 1
        return f"bearer-{token_calls[0]}", 9_999_999_999.0

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _DummyHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        assert body["store"] is False
        user_msg = body["input"][1]["content"]
        if "焦げ臭い" in user_msg:
            iid = "INQ-1"
            out_obj = {
                "order_ids": ["S03-260710-0001"],
                "lot_nos": ["L260708-R2-01"],
                "partial_lot_nos": [],
                "store_ids": ["S03"],
                "product_ids": ["P008"],
                "has_implicit_purchase_ref": True,
                "predicted_category": "商品品質",
            }
        elif "バウムクーヘン" in user_msg:
            iid = "INQ-2"
            out_obj = {
                "order_ids": [],
                "lot_nos": [],
                "partial_lot_nos": [],
                "store_ids": [],
                "product_ids": ["P060"],
                "has_implicit_purchase_ref": True,
                "predicted_category": "配送・お届け",
            }
        else:
            iid = "INQ-3"
            out_obj = {
                "order_ids": [],
                "lot_nos": [],
                "partial_lot_nos": [],
                "store_ids": ["S99"],  # intentional negative-control fabrication
                "product_ids": [],
                "has_implicit_purchase_ref": False,
                "predicted_category": "ご意見・ご要望",
            }

        attempt_counter[iid] += 1
        calls.append({"iid": iid, "auth": req.get_header("Authorization")})
        # Simulate one 429 on INQ-1 and one 401 on INQ-2
        if iid == "INQ-1" and attempt_counter[iid] == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                hdrs={"Retry-After": "0"},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":{"code":"429","message":"rate limit"}}'),
            )
        if iid == "INQ-2" and attempt_counter[iid] == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":{"code":"401","message":"expired"}}'),
            )
        return _DummyHTTPResponse(
            {
                "output_text": json.dumps(out_obj, ensure_ascii=False),
                "usage": {
                    "input_tokens": 1000,
                    "input_tokens_details": {"cached_tokens": 800},
                    "output_tokens": 100,
                },
            }
        )

    provider = EntraTokenProvider(fake_fetch_token)
    outcome1 = run_model_benchmark(
        model="gpt-6-luna",
        endpoint="http://localhost:8080",
        allow_insecure_http=True,
        target_gold=gold,
        inquiries_by_id=inquiries,
        store_names={"S03": "渋谷店"},
        product_names={"P008": "コロンビア 200g", "P060": "バウムクーヘン"},
        token_provider=provider,
        checkpoint_dir=tmp_path,
        max_workers=1,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _d: None,
        jitter_fn=lambda: 0.0,
        progress_every=0,
    )
    assert outcome1.newly_processed == 3
    assert outcome1.resumed_count == 0
    assert outcome1.errors_by_id == {}
    assert outcome1.predictions_by_id["INQ-1"]["http_429_count"] == 1
    assert outcome1.predictions_by_id["INQ-1"]["retries"] == 1
    assert outcome1.predictions_by_id["INQ-2"]["retries"] == 1
    assert token_calls[0] == 2  # initial + 401 refresh

    # Second run resumes all 3 items with zero new HTTP requests
    calls_before = len(calls)
    outcome2 = run_model_benchmark(
        model="gpt-6-luna",
        endpoint="http://localhost:8080",
        allow_insecure_http=True,
        target_gold=gold,
        inquiries_by_id=inquiries,
        store_names={"S03": "渋谷店"},
        product_names={"P008": "コロンビア 200g", "P060": "バウムクーヘン"},
        token_provider=provider,
        checkpoint_dir=tmp_path,
        max_workers=1,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _d: None,
        jitter_fn=lambda: 0.0,
        progress_every=0,
    )
    assert outcome2.newly_processed == 0
    assert outcome2.resumed_count == 3
    assert len(calls) == calls_before


def test_hybrid_removes_llm_negative_control_core_id_fabrication_and_keeps_product_gain() -> None:
    gold, inquiries = _sample_gold_and_inquiries()
    products_df = pd.DataFrame(
        [
            {"product_id": "P008", "product_name": "コロンビア スプレモ 200g"},
            {"product_id": "P060", "product_name": "バウムクーヘン"},
        ]
    )
    llm_preds = {
        "INQ-1": {
            "inquiry_id": "INQ-1",
            "order_ids": ["S03-260710-0001"],
            "lot_nos": ["L260708-R2-01"],
            "partial_lot_nos": [],
            "store_ids": ["S03"],
            "product_ids": ["P008"],
            "has_implicit_purchase_ref": True,
            "predicted_category": "商品品質",
            "input_tokens": 1000,
            "cached_input_tokens": 800,
            "output_tokens": 100,
            "latency_ms": 500.0,
            "retries": 0,
            "http_429_count": 0,
        },
        "INQ-2": {
            "inquiry_id": "INQ-2",
            "order_ids": [],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],  # missed P060 which regex catches
            "has_implicit_purchase_ref": True,
            "predicted_category": "配送・お届け",
            "input_tokens": 1000,
            "cached_input_tokens": 800,
            "output_tokens": 100,
            "latency_ms": 600.0,
            "retries": 0,
            "http_429_count": 0,
        },
        "INQ-3": {
            "inquiry_id": "INQ-3",
            "order_ids": [],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": ["S99"],  # hallucinated store_id in Stratum 6
            "product_ids": [],
            "has_implicit_purchase_ref": False,
            "predicted_category": "ご意見・ご要望",
            "input_tokens": 1000,
            "cached_input_tokens": 800,
            "output_tokens": 100,
            "latency_ms": 700.0,
            "retries": 0,
            "http_429_count": 0,
        },
    }
    outcome = ModelRunOutcome(
        model="gpt-6-luna",
        checkpoint_path=Path("dummy.jsonl"),
        predictions_by_id=llm_preds,
        errors_by_id={},
        newly_processed=3,
        resumed_count=0,
        wall_seconds=1.8,
        token_refreshes=1,
    )
    summary = compile_benchmark_summary(
        gold_records=gold,
        inquiries_by_id=inquiries,
        store_names={"S03": "渋谷店"},
        products_df=products_df,
        model_outcomes={"gpt-6-luna": outcome},
    )

    # Pure LLM had 1 Stratum-6 core ID fabrication and missed P060 on INQ-2
    luna = summary["methods"]["gpt-6-luna"]
    assert luna["stratum6_negative_control"]["core_id_fp_records"] == 1
    assert luna["evaluation"]["by_entity"]["product_ids"]["tp"] == 1

    # Hybrid removes the S99 fabrication AND merges regex's P060 hit -> perfect 1.0 F1
    hyb = summary["methods"]["hybrid_gpt-6-luna"]
    assert hyb["stratum6_negative_control"]["core_id_fp_records"] == 0
    assert hyb["evaluation"]["core_ids_micro"]["f1"] == pytest.approx(1.0)
    assert hyb["evaluation"]["overall_micro"]["f1"] == pytest.approx(1.0)
    assert hyb["stratum4_category"]["accuracy"] == pytest.approx(1.0)
    assert hyb["implicit_purchase_ref"]["f1"] == pytest.approx(1.0)

    # Check telemetry cost & percentiles
    tel = compute_telemetry_summary(llm_preds, pricing_model="gpt-6-luna", wall_seconds=1.8)
    assert tel["latency_median_ms"] == pytest.approx(600.0)
    assert tel["input_tokens"] == 3000
    assert tel["cached_input_tokens"] == 2400
    assert tel["cost_sample_usd"] > 0.0
    assert tel["cost_full_9523_usd"] > tel["cost_sample_usd"]

    # Check implicit purchase ref binary metrics directly
    imp = compute_implicit_purchase_metrics(gold, llm_preds)
    assert (imp["tp"], imp["fp"], imp["tn"], imp["fn"]) == (2, 0, 1, 0)
    assert imp["f1"] == pytest.approx(1.0)

    # Check llm_only hybrid mode
    hyb_llm_only = build_hybrid_predictions(
        {
            "INQ-2": {
                "order_ids": [],
                "lot_nos": [],
                "partial_lot_nos": [],
                "store_ids": [],
                "product_ids": ["P060"],
            }
        },
        {"INQ-2": llm_preds["INQ-2"]},
        product_mode="llm_only",
    )
    assert hyb_llm_only["INQ-2"]["product_ids"] == []


def test_sanitize_error_redacts_urls_tokens_and_server_messages() -> None:
    http_exc = urllib.error.HTTPError(
        "https://secret-resource.openai.azure.com/openai/v1/responses",
        429,
        "Too Many Requests",
        hdrs={},  # type: ignore[arg-type]
        fp=io.BytesIO(
            b'{"error":{"code":"rate_limit_exceeded",'
            b'"message":"Bearer sk-secret-token at https://secret-resource.openai.azure.com"}}'
        ),
    )
    sanitized_http = _sanitize_error(http_exc)
    assert sanitized_http == "HTTPError(status=429, code=rate_limit_exceeded)"
    assert "secret" not in sanitized_http
    assert "openai.azure.com" not in sanitized_http

    url_exc = urllib.error.URLError("https://secret.example.invalid/token=abc")
    sanitized_url = _sanitize_error(url_exc)
    assert sanitized_url == "URLError(reason_type=str)"
    assert "secret" not in sanitized_url

    rt_exc = RuntimeError("Bearer eyJsecret.jwt.token leaked")
    assert _sanitize_error(rt_exc) == "RuntimeError"


def test_checkpoint_provenance_invalidates_stale_entries_and_worker_error_preserves_paid_items(
    tmp_path: Path,
) -> None:
    gold, inquiries = _sample_gold_and_inquiries()
    calls: list[str] = []

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _DummyHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        user_msg = body["input"][1]["content"]
        calls.append(user_msg[:12])
        out_obj = {
            "order_ids": [],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
            "has_implicit_purchase_ref": False,
            "predicted_category": "その他",
        }
        return _DummyHTTPResponse(
            {
                "output_text": json.dumps(out_obj, ensure_ascii=False),
                "usage": {
                    "input_tokens": 500,
                    "input_tokens_details": {"cached_tokens": 400},
                    "output_tokens": 50,
                },
            }
        )

    provider = EntraTokenProvider(lambda: ("tok", 9_999_999_999.0))
    run_model_benchmark(
        model="gpt-6-luna",
        endpoint="http://localhost:8080",
        allow_insecure_http=True,
        target_gold=gold[:2],
        inquiries_by_id=inquiries,
        store_names={"S03": "渋谷店"},
        product_names={"P008": "コロンビア 200g"},
        token_provider=provider,
        checkpoint_dir=tmp_path,
        max_workers=1,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _d: None,
        jitter_fn=lambda: 0.0,
        progress_every=0,
    )
    assert len(calls) == 2

    # Changing product catalog must invalidate prior checkpoints instead of reusing stale data
    out_changed = run_model_benchmark(
        model="gpt-6-luna",
        endpoint="http://localhost:8080",
        allow_insecure_http=True,
        target_gold=gold[:2],
        inquiries_by_id=inquiries,
        store_names={"S03": "渋谷店"},
        product_names={"P008": "コロンビア 200g", "P060": "バウムクーヘン"},
        token_provider=provider,
        checkpoint_dir=tmp_path,
        max_workers=1,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _d: None,
        jitter_fn=lambda: 0.0,
        progress_every=0,
    )
    assert out_changed.stale_invalidated_count == 2
    assert out_changed.newly_processed == 2
    assert len(calls) == 4

    # Token failure on first call must not abort collection of remaining items
    tok_attempt = [0]

    def flaky_token_fetch() -> tuple[str, float]:
        tok_attempt[0] += 1
        if tok_attempt[0] == 1:
            raise RuntimeError("transient az failure with secret-token-xyz")
        return "good-tok", 9_999_999_999.0

    flaky_provider = EntraTokenProvider(flaky_token_fetch)
    ckpt_dir2 = tmp_path / "flaky"
    out_flaky = run_model_benchmark(
        model="gpt-6-luna",
        endpoint="http://localhost:8080",
        allow_insecure_http=True,
        target_gold=gold[:2],
        inquiries_by_id=inquiries,
        store_names={"S03": "渋谷店"},
        product_names={"P008": "コロンビア 200g"},
        token_provider=flaky_provider,
        checkpoint_dir=ckpt_dir2,
        max_workers=1,
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _d: None,
        jitter_fn=lambda: 0.0,
        progress_every=0,
    )
    assert len(out_flaky.errors_by_id) == 1
    assert out_flaky.newly_processed == 1
    assert out_flaky.failed_attempts_total == 1
    # Ensure secret text never leaked into error log
    err_text = (ckpt_dir2 / "gpt-6-luna_errors.jsonl").read_text(encoding="utf-8")
    assert "secret-token-xyz" not in err_text
    assert '"error": "RuntimeError"' in err_text


def test_partial_coverage_implicit_f1_and_stratified_cost_projection() -> None:
    gold, _ = _sample_gold_and_inquiries()
    # Only answer INQ-1 (gold positive); leave INQ-2 (gold positive) unanswered
    partial_preds = {
        "INQ-1": {
            "has_implicit_purchase_ref": True,
            "input_tokens": 1000,
            "cached_input_tokens": 900,
            "output_tokens": 100,
        }
    }
    imp = compute_implicit_purchase_metrics(gold, partial_preds)
    assert imp["n_answered"] == 1
    assert imp["n_unanswered"] == 2
    assert imp["fn_missing"] == 1
    # Conservative recall penalizes missing positive (1 / 2 = 0.5), NOT inflated 1.0
    assert imp["recall"] == pytest.approx(0.5)
    assert imp["f1"] == pytest.approx(2.0 * 1.0 * 0.5 / 1.5)
    assert imp["answered_only_f1"] == pytest.approx(1.0)

    # Stratified corpus cost differs cleanly when strata have different token costs
    full_preds = {
        "INQ-1": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 200},
        "INQ-2": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 100},
        "INQ-3": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 20},
    }
    pop = {
        "stratum_1_lot_quality": 100,
        "stratum_4_uncategorized": 100,
        "stratum_6_negative_control": 800,
    }
    tel = compute_telemetry_summary(
        full_preds,
        pricing_model="gpt-6-luna",
        total_corpus_size=1000,
        gold_records=gold,
        population_stratum_counts=pop,
    )
    assert tel["cost_full_9523_stratified_usd"] is not None
    # Negative control (cheaper output) dominates population -> stratified < unweighted
    assert tel["cost_full_9523_stratified_usd"] < tel["cost_full_9523_usd"]
