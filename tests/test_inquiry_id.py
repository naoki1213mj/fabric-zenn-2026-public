"""Tests for text_entity_link, 6-stratum sampling, Tier 1 gpt-6 extractor, and extraction eval."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pandas as pd
import pytest

from scripts.nlp.eval_extraction import (
    DEFAULT_GOLD_PATH,
    evaluate_predictions,
    evaluate_regex_baseline,
    load_gold_300,
)
from scripts.nlp.sampling import (
    DEFAULT_SEED,
    STRATUM_TARGETS,
    assign_stratum,
    sample_stratified_inquiries,
)
from scripts.nlp.text_entity_link import (
    ONTOLOGY_GOLD_COLUMNS,
    build_text_entity_links,
    extract_inquiry_entities,
    extract_product_ids,
    load_inquiries_jsonl,
    validate_ontology_gold_schema,
)
from scripts.nlp.tier1_foundry_extractor import (
    ALT_NANO_MODEL,
    DEFAULT_MINI_MODEL,
    PRIMARY_AGENT_MODEL,
    FoundryClientConfig,
    Tier1FoundryExtractor,
    TokenUsage,
    estimate_cost_usd,
)


def _sample_products_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"product_id": "P001", "product_name": "ハウスブレンド 200g"},
            {"product_id": "P002", "product_name": "ハウスブレンド 500g"},
            {"product_id": "P006", "product_name": "カフェインレスブレンド 200g"},
            {"product_id": "P031", "product_name": "アイスコーヒー"},
            {"product_id": "P037", "product_name": "コールドブリュー"},
            {"product_id": "P060", "product_name": "バウムクーヘン"},
            {"product_id": "P073", "product_name": "アイスコーヒーリキッド 1L"},
            {"product_id": "P074", "product_name": "コールドブリュー ボトル 500ml"},
            {"product_id": "P085", "product_name": "お中元ギフト アイスコーヒーリキッド3本"},
        ]
    )


def test_load_inquiries_jsonl_preserves_multiline_body(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "inquiries.jsonl"
    records = [
        {"inquiry_id": "INQ1", "subject": "件名1", "body": "1行目\n2行目\n3行目"},
        {"inquiry_id": "INQ2", "subject": "件名2", "body": "単一行"},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    loaded = load_inquiries_jsonl(jsonl_path)
    assert len(loaded) == 2
    assert loaded[0]["body"] == "1行目\n2行目\n3行目"


def test_extract_product_ids_prevents_substring_collision_and_ambiguous_guess() -> None:
    products = _sample_products_df()

    # Exact full product name
    assert extract_product_ids("バウムクーヘンを注文しました", products) == [
        ("P060", "product_exact", 0.95)
    ]

    # Ambiguous bare stem "ハウスブレンド" must NOT guess P001 or P002
    assert extract_product_ids("いつものハウスブレンドが届きません", products) == []

    # Must NOT collide P031 ("アイスコーヒー") on P073 or P085
    hits_1l = extract_product_ids("1月14日に注文したアイスコーヒーの1Lが未着です", products)
    assert [pid for pid, _, _ in hits_1l] == ["P073"]

    hits_gift = extract_product_ids("お中元のアイスコーヒーセットを注文しました", products)
    assert [pid for pid, _, _ in hits_gift] == ["P085"]

    # Must NOT collide P037 ("コールドブリュー") on P074 bottle phrases
    hits_cb = extract_product_ids("コールドブリューのボトルは販売終了ですか", products)
    assert [pid for pid, _, _ in hits_cb] == ["P074"]

    hits_cb2 = extract_product_ids("ボトルのコールドブリューを注文しました", products)
    assert [pid for pid, _, _ in hits_cb2] == ["P074"]

    hits_liq = extract_product_ids("アイスコーヒーリキッドが発送されません", products)
    assert [pid for pid, _, _ in hits_liq] == ["P073"]

    # Reject flavor/style compounds and 3-bottle gift vs single-bottle collision (Finding #13)
    assert extract_product_ids("アイスコーヒー味のお菓子を探しています", products) == []
    hits_3pack = extract_product_ids("アイスコーヒーリキッド3本を注文しました", products)
    assert [pid for pid, _, _ in hits_3pack] == ["P085"]


def test_extract_inquiry_entities_handles_standalone_store_id_token() -> None:
    store_names = {"S03": "渋谷店", "S11": "梅田店"}
    ext = extract_inquiry_entities(
        "店舗番号 S03 の営業時間を教えてください。", store_names=store_names
    )
    assert ext["store_ids"] == []
    assert ext["standalone_store_ids"] == ["S03"]
    assert ext["pos_derived_store_ids"] == []

    # POS order ID S11-260712-0032 must NOT duplicate S11 into standalone_store_ids
    ext_pos = extract_inquiry_entities("注文 S11-260712-0032 の件です。", store_names=store_names)
    assert ext_pos["standalone_store_ids"] == []
    assert ext_pos["pos_derived_store_ids"] == ["S11"]


def test_build_text_entity_links_schema_and_recovery_flags() -> None:
    store_names = {"S03": "渋谷店", "S11": "梅田店"}
    products = _sample_products_df()
    inquiries = [
        {
            "inquiry_id": "INQ-001",
            "subject": "品質について",
            "body": (
                "渋谷店で購入。注文 Ｓ０３－２６０９２０－００１０。"
                "袋は l260708-r2-03 と一部印字 260709-R2。バウムクーヘンも買いました。"
            ),
            "order_id": "S03-260920-0010",
            "lot_no": None,
            "store_id": None,
            "product_id": "P060",
        },
        {
            "inquiry_id": "INQ-002",
            "subject": "POS注文から店舗推定",
            "body": "注文番号 S11-260712-0032 の件です。",
            "order_id": "S11-260712-0032",
            "lot_no": None,
            "store_id": "S11",
            "product_id": None,
        },
        {
            "inquiry_id": "INQ-003",
            "subject": "IDなし",
            "body": "いつも美味しいコーヒーをありがとうございます。",
            "order_id": None,
            "lot_no": None,
            "store_id": None,
            "product_id": None,
        },
    ]

    df = build_text_entity_links(
        inquiries,
        store_names=store_names,
        products_df=products,
    )
    validate_ontology_gold_schema(df)
    assert list(df.columns) == list(ONTOLOGY_GOLD_COLUMNS)

    # INQ-001 assertions
    inq1 = df[df["inquiry_id"] == "INQ-001"].set_index(["entity_type", "entity_id"])
    assert inq1.loc[("order", "S03-260920-0010"), "was_missing_in_structured"] == False  # noqa: E712
    assert inq1.loc[("lot", "L260708-R2-03"), "match_type"] == "full_id"
    assert inq1.loc[("lot", "L260708-R2-03"), "was_missing_in_structured"] == True  # noqa: E712
    assert inq1.loc[("lot", "260709-R2"), "match_type"] == "partial_prefix"
    assert inq1.loc[("lot", "260709-R2"), "match_confidence"] < 1.0
    assert inq1.loc[("store", "S03"), "was_missing_in_structured"] == True  # noqa: E712
    assert inq1.loc[("product", "P060"), "was_missing_in_structured"] == False  # noqa: E712

    # INQ-002 POS-order-derived store link
    inq2_store = df[(df["inquiry_id"] == "INQ-002") & (df["entity_type"] == "store")]
    assert len(inq2_store) == 1
    assert inq2_store.iloc[0]["entity_id"] == "S11"
    assert inq2_store.iloc[0]["match_type"] == "pos_order_store"
    assert inq2_store.iloc[0]["was_missing_in_structured"] == False  # noqa: E712

    # INQ-003 produces zero rows
    assert df[df["inquiry_id"] == "INQ-003"].empty


def test_extract_inquiry_entities_handles_partial_vs_full_lot_without_double_count() -> None:
    ext = extract_inquiry_entities(
        "ロットは L260708-R2-01 です。別袋は 260709-R2 と書いてあります。",
        store_names={"S03": "渋谷店"},
    )
    assert ext["lot_nos"] == ["L260708-R2-01"]
    assert ext["partial_lot_nos"] == ["260709-R2"]


def test_validate_ontology_gold_schema_rejects_invalid_columns_and_duplicates() -> None:
    bad_col_df = pd.DataFrame({"LinkId": ["1"]})
    with pytest.raises(ValueError, match="snake_case|missing required"):
        validate_ontology_gold_schema(bad_col_df)

    dup_pk_df = pd.DataFrame(
        [
            {
                "link_id": "DUP",
                "inquiry_id": "INQ1",
                "entity_type": "order",
                "entity_id": "EC240101-00001",
                "extraction_method": "regex",
                "match_type": "full_id",
                "match_confidence": 1.0,
                "was_missing_in_structured": False,
            },
            {
                "link_id": "DUP",
                "inquiry_id": "INQ1",
                "entity_type": "order",
                "entity_id": "EC240101-00001",
                "extraction_method": "regex",
                "match_type": "full_id",
                "match_confidence": 1.0,
                "was_missing_in_structured": False,
            },
        ]
    )
    with pytest.raises(ValueError, match="unique"):
        validate_ontology_gold_schema(dup_pk_df)

    # Reject non-string value inside object-dtype primary key (Finding #15)
    int_pk_df = pd.DataFrame(
        [
            {
                "link_id": 123,
                "inquiry_id": "INQ1",
                "entity_type": "order",
                "entity_id": "EC240101-00001",
                "extraction_method": "regex",
                "match_type": "full_id",
                "match_confidence": 1.0,
                "was_missing_in_structured": False,
            }
        ],
        dtype=object,
    )
    int_pk_df["match_confidence"] = int_pk_df["match_confidence"].astype(float)
    int_pk_df["was_missing_in_structured"] = int_pk_df["was_missing_in_structured"].astype(bool)
    with pytest.raises(ValueError, match="only str values"):
        validate_ontology_gold_schema(int_pk_df)


def test_assign_stratum_respects_exclusive_priority_order() -> None:
    # Lot + store + uncategorized simultaneously -> must land in stratum 1 (highest priority)
    row_both = {
        "inquiry_id": "INQ-1",
        "lot_no": "L260708-R2-01",
        "store_id": "S03",
        "order_id": "S03-260708-0001",
        "category": None,
    }
    ext_empty = {"order_ids": [], "lot_nos": [], "partial_lot_nos": [], "store_ids": []}
    assert assign_stratum(row_both, ext_empty) == "stratum_1_lot_quality"

    # Store mention in text + uncategorized -> stratum 2
    row_store = {
        "inquiry_id": "INQ-2",
        "lot_no": None,
        "store_id": None,
        "order_id": None,
        "category": None,
    }
    assert (
        assign_stratum(row_store, {**ext_empty, "store_ids": ["S03"]}) == "stratum_2_store_ops"
    )

    # Structured order_id present, text has no order_id -> stratum 3 (even if category is None)
    row_imp = {
        "inquiry_id": "INQ-3",
        "lot_no": None,
        "store_id": None,
        "order_id": "EC240101-00001",
        "category": None,
    }
    assert assign_stratum(row_imp, ext_empty) == "stratum_3_implicit_purchase"

    # Uncategorized with explicit order_id in text -> stratum 4 (priority over stratum 5)
    row_uncat = {
        "inquiry_id": "INQ-4",
        "lot_no": None,
        "store_id": None,
        "order_id": "EC240101-00002",
        "category": None,
    }
    assert (
        assign_stratum(row_uncat, {**ext_empty, "order_ids": ["EC240101-00002"]})
        == "stratum_4_uncategorized"
    )

    # Categorized with explicit order_id in text -> stratum 5
    row_exp = {**row_uncat, "category": "配送・お届け"}
    assert (
        assign_stratum(row_exp, {**ext_empty, "order_ids": ["EC240101-00002"]})
        == "stratum_5_explicit_order"
    )

    # Categorized with no IDs -> stratum 6
    row_neg = {
        "inquiry_id": "INQ-6",
        "lot_no": None,
        "store_id": None,
        "order_id": None,
        "category": "ご意見・ご要望",
    }
    assert assign_stratum(row_neg, ext_empty) == "stratum_6_negative_control"


def test_sample_stratified_inquiries_reproducible_and_channel_balanced() -> None:
    store_names = {"S03": "渋谷店"}
    synthetic: list[dict[str, object]] = []
    idx = 0
    # 10 items per stratum, with 5 channels for stratum 5
    for _ in range(10):
        idx += 1
        synthetic.append(
            {
                "inquiry_id": f"INQ-S1-{idx:03d}",
                "channel": "メール",
                "category": "商品品質",
                "order_id": None,
                "lot_no": "L260708-R2-01",
                "store_id": None,
                "subject": "品質",
                "body": "ロット L260708-R2-01 です。",
            }
        )
    for _ in range(10):
        idx += 1
        synthetic.append(
            {
                "inquiry_id": f"INQ-S2-{idx:03d}",
                "channel": "電話",
                "category": "店舗",
                "order_id": None,
                "lot_no": None,
                "store_id": "S03",
                "subject": "営業",
                "body": "渋谷店の営業時間",
            }
        )
    for _ in range(10):
        idx += 1
        synthetic.append(
            {
                "inquiry_id": f"INQ-S3-{idx:03d}",
                "channel": "電話",
                "category": "配送・お届け",
                "order_id": f"EC240101-{idx:05d}",
                "lot_no": None,
                "store_id": None,
                "subject": "未着",
                "body": "昨日注文した商品が届きません。",
            }
        )
    for _ in range(10):
        idx += 1
        synthetic.append(
            {
                "inquiry_id": f"INQ-S4-{idx:03d}",
                "channel": "Webフォーム",
                "category": None,
                "order_id": None,
                "lot_no": None,
                "store_id": None,
                "subject": "質問",
                "body": "販売終了でしょうか。",
            }
        )
    channels = ["Webフォーム", "チャット", "メール", "電話", "アプリ内"]
    for ch in channels:
        for _ in range(4):
            idx += 1
            oid = f"EC240102-{idx:05d}"
            synthetic.append(
                {
                    "inquiry_id": f"INQ-S5-{idx:03d}",
                    "channel": ch,
                    "category": "配送・お届け",
                    "order_id": oid,
                    "lot_no": None,
                    "store_id": None,
                    "subject": "配送",
                    "body": f"注文番号 {oid} の配送確認です。",
                }
            )
    for _ in range(10):
        idx += 1
        synthetic.append(
            {
                "inquiry_id": f"INQ-S6-{idx:03d}",
                "channel": "メール",
                "category": "ご意見・ご要望",
                "order_id": None,
                "lot_no": None,
                "store_id": None,
                "subject": "感想",
                "body": "美味しかったです。",
            }
        )

    small_targets = {
        "stratum_1_lot_quality": 4,
        "stratum_2_store_ops": 4,
        "stratum_3_implicit_purchase": 4,
        "stratum_4_uncategorized": 4,
        "stratum_5_explicit_order": 10,
        "stratum_6_negative_control": 4,
    }
    run1 = sample_stratified_inquiries(
        synthetic, store_names=store_names, seed=DEFAULT_SEED, targets=small_targets
    )
    run2 = sample_stratified_inquiries(
        list(reversed(synthetic)),
        store_names=store_names,
        seed=DEFAULT_SEED,
        targets=small_targets,
    )
    assert [r["inquiry_id"] for r in run1] == [r["inquiry_id"] for r in run2]
    assert len(run1) == sum(small_targets.values())
    assert sum(STRATUM_TARGETS.values()) == 300

    s5_channels = [r["channel"] for r in run1 if r["stratum"] == "stratum_5_explicit_order"]
    assert all(s5_channels.count(ch) == 2 for ch in channels)


def test_inquiry_gold_300_jsonl_integrity() -> None:
    gold_path = Path("foundry/eval/axis_a/inquiry_gold_300.jsonl")
    assert gold_path.exists()
    rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 300

    ids = [r["inquiry_id"] for r in rows]
    assert len(set(ids)) == 300

    required_keys = {
        "inquiry_id",
        "stratum",
        "channel",
        "expected_order_ids",
        "expected_lot_nos",
        "expected_partial_lots",
        "expected_store_ids",
        "expected_product_mentions",
        "has_implicit_purchase_ref",
        "expected_category",
        "evidence_note",
    }
    counts: dict[str, int] = {}
    for row in rows:
        assert required_keys.issubset(row.keys())
        # Compact annotation only: never embed full raw inquiry body
        assert "body" not in row
        assert "subject" not in row
        assert len(row["evidence_note"]) <= 120
        assert isinstance(row["has_implicit_purchase_ref"], bool)
        assert row["expected_category"] is not None
        counts[row["stratum"]] = counts.get(row["stratum"], 0) + 1

        if row["stratum"] == "stratum_6_negative_control":
            assert row["expected_order_ids"] == []
            assert row["expected_lot_nos"] == []
            assert row["expected_partial_lots"] == []
            assert row["expected_store_ids"] == []

    assert counts == STRATUM_TARGETS

    # Verify audited edge cases (Finding #7: Ethiopia drip bag != bean P007; S2 store order ref)
    by_id = {r["inquiry_id"]: r for r in rows}
    assert by_id["INQ20240606-004"]["expected_product_mentions"] == []
    assert by_id["INQ20240216-010"]["has_implicit_purchase_ref"] is True

    # When local dataset exists, confirm inquiry_ids match deterministic seed=20261130 sampler
    data_root = Path("data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data")
    inquiries_path = data_root / "06_customer_support/inquiries.jsonl"
    if inquiries_path.exists():
        from scripts.nlp.text_entity_link import load_retail_store_names

        inqs = load_inquiries_jsonl(inquiries_path)
        sampled = sample_stratified_inquiries(
            inqs, store_names=load_retail_store_names(data_root), seed=DEFAULT_SEED
        )
        assert [r["inquiry_id"] for r in sampled] == ids
        assert [r["stratum"] for r in sampled] == [r["stratum"] for r in rows]


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object], status: int = 200) -> None:
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_tier1_model_defaults_and_gpt6_cost_estimation() -> None:
    assert DEFAULT_MINI_MODEL == "gpt-6.1-terra"
    assert ALT_NANO_MODEL == "gpt-6-luna"
    assert PRIMARY_AGENT_MODEL == "gpt-6.2-sol"

    # 1M uncached input ($1.00) + 1M cached input ($0.05) + 1M output ($5.00) = $6.05
    usage = TokenUsage(
        input_tokens=2_000_000, cached_input_tokens=1_000_000, output_tokens=1_000_000
    )
    assert estimate_cost_usd("gpt-6.1-terra", usage) == pytest.approx(6.05)

    # gpt-6-luna: 1M uncached ($0.10) + 0 cached + 1M output ($0.50) = $0.60
    usage_luna = TokenUsage(input_tokens=1_000_000, cached_input_tokens=0, output_tokens=1_000_000)
    assert estimate_cost_usd("gpt-6-luna", usage_luna) == pytest.approx(0.60)

    # gpt-6.2-sol: 500k uncached ($1.00) + 500k cached ($0.05) + 100k output ($1.00) = $2.05
    usage_sol = TokenUsage(
        input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=100_000
    )
    assert estimate_cost_usd("gpt-6.2-sol", usage_sol) == pytest.approx(2.05)


def test_tier1_responses_api_happy_path_and_normalization() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def fake_urlopen(req, timeout=60.0):  # noqa: ANN001, ANN202
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.full_url, dict(req.header_items()), body))
        return _FakeHTTPResponse(
            {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {
                                        "order_ids": ["Ｓ０３－２６０９２０－００１０"],
                                        "lot_nos": ["l260708-r2-03"],
                                        "partial_lot_nos": ["260709-r2"],
                                        "store_ids": ["s03"],
                                        "product_ids": ["p008"],
                                        "has_implicit_purchase_ref": False,
                                        "predicted_category": "商品品質",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 500,
                    "input_tokens_details": {"cached_tokens": 100},
                    "output_tokens": 120,
                },
            }
        )

    cfg = FoundryClientConfig(
        endpoint="https://example-foundry.services.ai.azure.com/",
        model=DEFAULT_MINI_MODEL,
        bearer_token="test-entra-token",
        api_mode="responses",
    )
    client = Tier1FoundryExtractor(
        cfg,
        store_names={"S03": "渋谷店", "S08": "名古屋栄店"},
        product_names={"P008": "ケニア ニエリ 200g"},
        urlopen_fn=fake_urlopen,
        sleep_fn=lambda _: None,
    )
    rec = client.extract_one("INQ-1", "件名", "テスト本文")

    assert len(captured) == 1
    url, headers, payload = captured[0]
    assert url == "https://example-foundry.services.ai.azure.com/openai/v1/responses"
    assert headers.get("Authorization") == "Bearer test-entra-token"
    assert payload["model"] == "gpt-6.1-terra"
    assert payload["store"] is False
    # Authoritative store & product catalogs are embedded in the system prompt (Finding #8)
    sys_prompt = payload["input"][0]["content"]  # type: ignore[index]
    assert "S08: 名古屋栄店" in sys_prompt
    assert "P008: ケニア ニエリ 200g" in sys_prompt

    assert rec.order_ids == ["S03-260920-0010"]
    assert rec.lot_nos == ["L260708-R2-03"]
    assert rec.partial_lot_nos == ["260709-R2"]
    assert rec.store_ids == ["S03"]
    assert rec.product_ids == ["P008"]
    assert rec.predicted_category == "商品品質"
    assert rec.usage.input_tokens == 500
    assert rec.usage.cached_input_tokens == 100
    assert rec.usage.output_tokens == 120
    assert rec.estimated_cost_usd > 0.0


def test_tier1_chat_completions_mode_and_retries_on_429_503() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_urlopen(req, timeout=60.0):  # noqa: ANN001, ANN202
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "0.25"},  # type: ignore[arg-type]
                io.BytesIO(b'{"error":"rate_limit"}'),
            )
        if attempts == 2:
            raise urllib.error.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                {},  # type: ignore[arg-type]
                io.BytesIO(b'{"error":"transient"}'),
            )
        assert req.get_header("Api-key") == "test-api-key"
        assert "/openai/deployments/gpt-6-luna/chat/completions" in req.full_url
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "order_ids": [],
                                    "lot_nos": [],
                                    "partial_lot_nos": [],
                                    "store_ids": [],
                                    "product_ids": [],
                                    "has_implicit_purchase_ref": False,
                                    "predicted_category": "ご意見・ご要望",
                                },
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens": 60,
                },
            }
        )

    cfg = FoundryClientConfig(
        endpoint="https://example-foundry.openai.azure.com",
        model="gpt-6-luna",
        api_key="test-api-key",
        api_mode="chat_completions",
        max_retries=3,
    )
    client = Tier1FoundryExtractor(cfg, urlopen_fn=flaky_urlopen, sleep_fn=sleeps.append)
    batch = client.extract_batch(
        [{"inquiry_id": "INQ-RETRY", "subject": "お褒め", "body": "美味しかったです"}]
    )

    assert attempts == 3
    assert sleeps[0] == pytest.approx(0.25)
    assert len(sleeps) == 2
    assert len(batch.records) == 1
    assert batch.errors == {}
    assert batch.total_usage.input_tokens == 300
    assert batch.total_usage.output_tokens == 60
    assert batch.total_cost_usd == pytest.approx(
        (300 * 0.10 + 60 * 0.50) / 1_000_000
    )


def test_tier1_non_retryable_400_malformed_json_and_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bad_400(req, timeout=60.0):  # noqa: ANN001, ANN202
        raise urllib.error.HTTPError(
            req.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad")  # type: ignore[arg-type]
        )

    cfg = FoundryClientConfig(
        endpoint="https://example-foundry.services.ai.azure.com",
        model="gpt-6.1-terra",
        bearer_token="tok",
    )
    client_400 = Tier1FoundryExtractor(cfg, urlopen_fn=bad_400, sleep_fn=lambda _: None)
    with pytest.raises(urllib.error.HTTPError):
        client_400.extract_one("INQ-400", "s", "b")

    def bad_json(req, timeout=60.0):  # noqa: ANN001, ANN202
        return _FakeHTTPResponse({"output_text": "{not valid json"})

    client_bad_json = Tier1FoundryExtractor(cfg, urlopen_fn=bad_json, sleep_fn=lambda _: None)
    with pytest.raises(ValueError, match="JSON"):
        client_bad_json.extract_one("INQ-JSON", "s", "b")

    monkeypatch.setenv("FOUNDRY_ACCOUNT_ENDPOINT", "https://demo.services.ai.azure.com")
    monkeypatch.delenv("FOUNDRY_MODEL_DEPLOYMENT_MINI", raising=False)
    monkeypatch.setenv("FOUNDRY_ACCESS_TOKEN", "entra-tok")
    monkeypatch.delenv("FOUNDRY_API_KEY", raising=False)
    env_client = Tier1FoundryExtractor.from_env(urlopen_fn=bad_json)
    assert env_client.config.model == "gpt-6.1-terra"
    assert env_client.config.bearer_token == "entra-tok"

    monkeypatch.delenv("FOUNDRY_ACCOUNT_ENDPOINT", raising=False)
    with pytest.raises(ValueError, match="FOUNDRY_ACCOUNT_ENDPOINT"):
        Tier1FoundryExtractor.from_env()

    # Reject plaintext HTTP endpoints by default (Finding #11)
    with pytest.raises(ValueError, match="HTTPS is required"):
        FoundryClientConfig(
            endpoint="http://remote-foundry.example.com",
            model="gpt-6.1-terra",
            api_key="secret",
        )
    # Localhost HTTP only allowed when explicitly opted in
    local_cfg = FoundryClientConfig(
        endpoint="http://127.0.0.1:8080",
        model="gpt-6.1-terra",
        api_key="local-test",
        allow_insecure_http=True,
    )
    assert local_cfg.endpoint == "http://127.0.0.1:8080"

    # Eagerly validate custom deployment pricing BEFORE any HTTP request (Finding #14)
    with pytest.raises(ValueError, match="pricing table"):
        FoundryClientConfig(
            endpoint="https://example-foundry.services.ai.azure.com",
            model="prod-extract",
            bearer_token="tok",
        )
    monkeypatch.setenv("FOUNDRY_ACCOUNT_ENDPOINT", "https://demo.services.ai.azure.com")
    monkeypatch.setenv("FOUNDRY_MODEL_DEPLOYMENT_MINI", "prod-extract")
    monkeypatch.setenv("FOUNDRY_PRICING_MODEL", "gpt-6.1-terra")
    monkeypatch.setenv("FOUNDRY_ACCESS_TOKEN", "entra-tok")
    custom_client = Tier1FoundryExtractor.from_env(urlopen_fn=bad_json)
    assert custom_client.config.model == "prod-extract"
    assert custom_client.config.pricing_model == "gpt-6.1-terra"


def test_eval_extraction_metrics_normalization_and_stratum6_fabrication() -> None:
    gold = [
        {
            "inquiry_id": "G1",
            "stratum": "stratum_1_lot_quality",
            "channel": "メール",
            "expected_order_ids": [],
            "expected_lot_nos": ["L260708-R2-01"],
            "expected_partial_lots": ["260709-R2"],
            "expected_store_ids": [],
            "expected_product_mentions": ["P008"],
            "has_implicit_purchase_ref": True,
            "expected_category": "商品品質",
            "evidence_note": "test1",
        },
        {
            "inquiry_id": "G2",
            "stratum": "stratum_5_explicit_order",
            "channel": "Webフォーム",
            "expected_order_ids": ["EC240105-00012"],
            "expected_lot_nos": [],
            "expected_partial_lots": [],
            "expected_store_ids": [],
            "expected_product_mentions": [],
            "has_implicit_purchase_ref": False,
            "expected_category": "配送・お届け",
            "evidence_note": "test2",
        },
        {
            "inquiry_id": "G3",
            "stratum": "stratum_6_negative_control",
            "channel": "メール",
            "expected_order_ids": [],
            "expected_lot_nos": [],
            "expected_partial_lots": [],
            "expected_store_ids": [],
            "expected_product_mentions": [],
            "has_implicit_purchase_ref": False,
            "expected_category": "ご意見・ご要望",
            "evidence_note": "neg1",
        },
        {
            "inquiry_id": "G4",
            "stratum": "stratum_6_negative_control",
            "channel": "電話",
            "expected_order_ids": [],
            "expected_lot_nos": [],
            "expected_partial_lots": [],
            "expected_store_ids": [],
            "expected_product_mentions": [],
            "has_implicit_purchase_ref": False,
            "expected_category": "アプリ・会員",
            "evidence_note": "neg2",
        },
    ]

    # Case 1: Perfect predictions with variant formatting (lowercase / fullwidth / hyphen)
    perfect_preds = {
        "G1": {
            "order_ids": [],
            "lot_nos": ["l260708-r2-01"],
            "partial_lot_nos": ["260709－r2"],
            "store_ids": [],
            "product_ids": ["p008"],
            "has_implicit_purchase_ref": True,
            "predicted_category": "商品品質",
        },
        "G2": {
            "order_ids": ["ｅｃ２４０１０５ー０００１２"],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
            "has_implicit_purchase_ref": False,
            "predicted_category": "配送・お届け",
        },
        "G3": {
            "order_ids": [],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
            "has_implicit_purchase_ref": False,
            "predicted_category": "ご意見・ご要望",
        },
        "G4": {
            "order_ids": [],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
            "has_implicit_purchase_ref": False,
            "predicted_category": "アプリ・会員",
        },
    }
    rep_perfect = evaluate_predictions(gold, perfect_preds)
    assert rep_perfect.overall_micro.precision == pytest.approx(1.0)
    assert rep_perfect.overall_micro.recall == pytest.approx(1.0)
    assert rep_perfect.overall_micro.f1 == pytest.approx(1.0)
    assert rep_perfect.stratum6_core_id_fabrication_rate == pytest.approx(0.0)
    assert rep_perfect.category_accuracy == pytest.approx(1.0)

    # Case 2: Missed P008 (FN) + fabricated order ID on G3 (FP in stratum 6)
    imperfect_preds = {
        "G1": {
            "order_ids": [],
            "lot_nos": ["L260708-R2-01"],
            "partial_lot_nos": ["260709-R2"],
            "store_ids": [],
            "product_ids": [],  # FN
        },
        "G2": {
            "order_ids": ["EC240105-00012"],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
        },
        "G3": {
            "order_ids": ["EC999999-99999"],  # Fabricated ID in negative control!
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
        },
        "G4": {
            "order_ids": [],
            "lot_nos": [],
            "partial_lot_nos": [],
            "store_ids": [],
            "product_ids": [],
        },
    }
    rep = evaluate_predictions(gold, imperfect_preds)
    # TP=3 (L260708-R2-01, 260709-R2, EC240105-00012), FP=1 (EC999999-99999), FN=1 (P008)
    assert rep.overall_micro.tp == 3
    assert rep.overall_micro.fp == 1
    assert rep.overall_micro.fn == 1
    assert rep.overall_micro.precision == pytest.approx(0.75)
    assert rep.overall_micro.recall == pytest.approx(0.75)
    assert rep.by_entity["product_ids"].recall == pytest.approx(0.0)
    assert rep.by_entity["order_ids"].precision == pytest.approx(0.5)
    assert rep.stratum6_core_id_fabrication_rate == pytest.approx(0.5)

    # Case 3: Missing predictions MUST NOT look like clean negative controls or 100% category acc
    partial_preds = {
        "G1": {
            "order_ids": [],
            "lot_nos": ["L260708-R2-01"],
            "partial_lot_nos": ["260709-R2"],
            "store_ids": [],
            "product_ids": ["P008"],
            "predicted_category": "商品品質",
        }
    }
    rep_partial = evaluate_predictions(gold, partial_preds)
    assert rep_partial.n_evaluated == 1
    assert rep_partial.n_missing == 3
    assert rep_partial.coverage_rate == pytest.approx(0.25)
    assert rep_partial.stratum6_core_id_fabrication_rate is None
    assert rep_partial.by_stratum["stratum_6_negative_control"].f1 == pytest.approx(0.0)
    # 1 answered & correct out of 4 total gold records -> 0.25 (NOT 1.0)
    assert rep_partial.category_accuracy == pytest.approx(0.25)
    assert rep_partial.category_coverage == pytest.approx(0.25)

    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate_predictions(gold, partial_preds, strict_coverage=True)


def test_eval_extraction_regex_baseline_on_gold_300() -> None:
    gold = load_gold_300(DEFAULT_GOLD_PATH)
    assert len(gold) == 300

    data_root = Path("data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data")
    if not (data_root / "06_customer_support/inquiries.jsonl").exists():
        pytest.skip("Contoso raw dataset not downloaded locally")

    report = evaluate_regex_baseline(gold_path=DEFAULT_GOLD_PATH, data_root=data_root)
    assert report.n_records == 300
    # Regex baseline achieves perfect precision & zero fabrication on negative control
    assert report.stratum6_core_id_fabrication_rate == pytest.approx(0.0)
    assert report.core_ids_micro.precision == pytest.approx(1.0)
    assert report.core_ids_micro.recall == pytest.approx(1.0)
    # Product mentions have natural-language abbreviations -> regex precision high, recall partial
    assert report.by_entity["product_ids"].precision == pytest.approx(1.0)
    assert 0.0 < report.by_entity["product_ids"].recall < 0.5
