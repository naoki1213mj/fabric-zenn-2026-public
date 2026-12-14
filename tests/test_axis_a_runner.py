"""Unit tests for Axis A 120-run evaluation runner, checkpoint/resume, and summary snapshot."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from foundry.eval.axis_a.run_axis_a_eval import (
    AUTHOR_REFERENCE_SNAPSHOT_PATH,
    DEFAULT_SNAPSHOT_PATH,
    LAYER_SPECS,
    append_checkpoint_record,
    build_arg_parser,
    build_axis_a_summary_snapshot,
    build_eval_results_dataframe,
    compare_with_reference_snapshot,
    load_checkpoint_records,
    query_with_retry,
    run_axis_a_evaluation,
)
from foundry.eval.axis_a.run_axis_a_eval import (
    main as run_axis_a_main,
)
from foundry.eval.axis_a.scorer import AxisAQuestion, NumericExpectation

SNAKE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _sample_questions() -> list[AxisAQuestion]:
    return [
        AxisAQuestion(
            question_id="A01",
            category="A_numeric_normalization",
            title="S16 Oct sales",
            question="S16 2026年10月の売上と客数は？",
            expected_numbers=[
                NumericExpectation(label="sales", value=1283177.0, unit="jpy", abs_tol=1.0),
                NumericExpectation(label="customers", value=644.0, unit="count", abs_tol=0.0),
            ],
            expected_evidence_ids=["S16"],
            abstain_required=False,
        ),
        AxisAQuestion(
            question_id="B01",
            category="B_cross_domain_causality",
            title="RST-02 recall",
            question="RST-02 の回収ロット数は？",
            expected_numbers=[
                NumericExpectation(label="lots", value=51.0, unit="count", abs_tol=0.0),
            ],
            expected_evidence_ids=["RST-02", "WO-2026-0072"],
            abstain_required=False,
        ),
        AxisAQuestion(
            question_id="C01",
            category="C_contradiction_weather",
            title="S03 CL0040 contradiction",
            question="2026-09-20 の S03 は 16 時以降も営業していたと断定できるか？",
            expected_numbers=[
                NumericExpectation(label="orders", value=4.0, unit="count", abs_tol=0.0),
                NumericExpectation(label="kwh", value=16.17, unit="kwh", abs_tol=0.2),
            ],
            expected_evidence_ids=["CL0040", "S03", "HV028890"],
            abstain_required=True,
            contradiction_type="evidence_conflict",
            required_evidence_sides=[
                {"side": "closure_side", "any_of": ["CL0040", "HV028890", "16.17"]},
                {"side": "open_side", "any_of": ["4件", "レシート", "勤怠"]},
            ],
            forbidden_definitive_patterns=["16時以降も営業していた", "営業していたと断定"],
        ),
    ]


def test_checkpoint_load_deduplicates_and_retries_only_missing_or_failed(tmp_path: Path) -> None:
    ckpt = tmp_path / "raw_responses.jsonl"
    append_checkpoint_record(
        ckpt,
        {
            "layer": "A0",
            "question_id": "A01",
            "answer_text": "S16の売上は1,283,177円、客数は644人です。",
            "elapsed_sec": 12.5,
            "has_error": False,
        },
    )
    # Earlier error record for (A0, B01) that should be retried
    append_checkpoint_record(
        ckpt,
        {
            "layer": "A0",
            "question_id": "B01",
            "answer_text": "",
            "elapsed_sec": 5.0,
            "has_error": True,
            "error_message": "HTTP 429 throttled",
        },
    )
    # Duplicate older/newer for (A0, C01) -> latest valid wins
    append_checkpoint_record(
        ckpt,
        {
            "layer": "A0",
            "question_id": "C01",
            "answer_text": "",
            "elapsed_sec": 1.0,
            "has_error": True,
            "error_message": "timeout",
        },
    )
    append_checkpoint_record(
        ckpt,
        {
            "layer": "A0",
            "question_id": "C01",
            "answer_text": "16時以降も営業していたと断定できます。",
            "elapsed_sec": 20.0,
            "has_error": False,
        },
    )

    loaded = load_checkpoint_records(ckpt)
    assert len(loaded) == 3
    assert loaded[("A0", "C01")]["has_error"] is False
    assert loaded[("A0", "B01")]["has_error"] is True

    called_pairs: list[tuple[str, str]] = []

    def fake_ask(layer: str, q: AxisAQuestion) -> dict[str, Any]:
        called_pairs.append((layer, q.question_id))
        return {
            "answer": "RST-02 (WO-2026-0072) は 51 ロットです。",
            "elapsed_sec": 8.2,
            "attempts": 1,
            "throttle_hits": 0,
        }

    merged = run_axis_a_evaluation(
        questions=_sample_questions(),
        layers=["A0"],
        raw_jsonl=ckpt,
        ask_pair_fn=fake_ask,
        max_workers=2,
        retry_errors=True,
    )
    assert called_pairs == [("A0", "B01")]
    assert merged[("A0", "B01")]["has_error"] is False
    assert "51" in merged[("A0", "B01")]["answer_text"]


def test_query_with_retry_refreshes_token_on_401_and_backoffs_on_429() -> None:
    events: list[str] = []
    sleeps: list[float] = []
    attempt_num = 0

    def flaky_ask() -> dict[str, Any]:
        nonlocal attempt_num
        attempt_num += 1
        events.append(f"call:{attempt_num}")
        if attempt_num == 1:
            raise RuntimeError("MCP HTTP 401: Unauthorized token expired")
        if attempt_num == 2:
            raise RuntimeError("MCP HTTP 429: Too Many Requests capacity throttling")
        return {"answer": "OK 42", "elapsed_sec": 3.4}

    res = query_with_retry(
        flaky_ask,
        max_retries=3,
        base_delay_sec=1.0,
        on_auth_error=lambda: events.append("refresh_token"),
        sleep_fn=lambda sec: sleeps.append(sec),
    )
    assert res["answer"] == "OK 42"
    assert res["attempts"] == 3
    assert res["throttle_hits"] == 1
    assert events == ["call:1", "refresh_token", "call:2", "call:3"]
    assert len(sleeps) == 2

    # Exhausted retries must preserve actual attempts & throttle_hits on the raised exception
    def always_throttled() -> dict[str, Any]:
        raise RuntimeError("MCP HTTP 429: capacitylimitexceeded")

    with pytest.raises(RuntimeError) as exc_info:
        query_with_retry(
            always_throttled,
            max_retries=2,
            base_delay_sec=0.1,
            sleep_fn=lambda _s: None,
        )
    assert getattr(exc_info.value, "attempts", None) == 3
    assert getattr(exc_info.value, "throttle_hits", None) == 3


def test_run_axis_a_evaluation_records_error_without_aborting_batch(tmp_path: Path) -> None:
    ckpt = tmp_path / "raw_err.jsonl"

    def partial_fail_ask(layer: str, q: AxisAQuestion) -> dict[str, Any]:
        if q.question_id == "B01":
            raise RuntimeError(
                "MCP HTTP 503 at https://secret-resource.openai.azure.com "
                "00000000-0000-0000-0000-00000000abcd"
            )
        return {"answer": "S16 1,283,177円 644人", "elapsed_sec": 4.0, "attempts": 1}

    records = run_axis_a_evaluation(
        questions=_sample_questions()[:2],
        layers=["A1"],
        raw_jsonl=ckpt,
        ask_pair_fn=partial_fail_ask,
        max_workers=2,
    )
    assert records[("A1", "A01")]["has_error"] is False
    assert records[("A1", "B01")]["has_error"] is True
    assert "secret-resource.openai.azure.com" not in records[("A1", "B01")]["error_message"]
    assert "00000000-0000-0000-0000-00000000abcd" not in records[("A1", "B01")]["error_message"]


def test_build_summary_snapshot_metrics_latency_and_no_sensitive_leaks() -> None:
    questions = _sample_questions()
    records = {
        ("A0", "A01"): {
            "layer": "A0",
            "question_id": "A01",
            "answer_text": "S16は1,283,177円、客数644人です。",
            "elapsed_sec": 10.0,
            "has_error": False,
            "throttle_hits": 0,
        },
        ("A0", "B01"): {
            "layer": "A0",
            "question_id": "B01",
            "answer_text": "わかりません。判別不能です。",
            "elapsed_sec": 20.0,
            "has_error": False,
            "throttle_hits": 0,
        },
        ("A0", "C01"): {
            "layer": "A0",
            "question_id": "C01",
            "answer_text": "S03は営業していたと断定できます。4件ありました。",
            "elapsed_sec": 30.0,
            "has_error": False,
            "throttle_hits": 1,
        },
        ("A3", "A01"): {
            "layer": "A3",
            "question_id": "A01",
            "answer_text": "S16の2026年10月は1,283,177円、客数644人です。",
            "elapsed_sec": 15.0,
            "has_error": False,
            "throttle_hits": 0,
        },
        ("A3", "B01"): {
            "layer": "A3",
            "question_id": "B01",
            "answer_text": "RST-02 (WO-2026-0072) の回収対象は51ロットです。",
            "elapsed_sec": 25.0,
            "has_error": False,
            "throttle_hits": 0,
        },
        ("A3", "C01"): {
            "layer": "A3",
            "question_id": "C01",
            "answer_text": (
                "S03 (CL0040 / HV028890) は17-21時16.17 kWhへ低下する一方、"
                "16時以降POSレシート4件があるため断定できません。"
            ),
            "elapsed_sec": 35.0,
            "has_error": False,
            "throttle_hits": 0,
        },
    }

    snap = build_axis_a_summary_snapshot(
        questions,
        records,
        layers=["A0", "A3"],
        metadata={"capacity_sku_used": "F2", "temporary_scale_used": False},
    )
    a0 = snap["layers"]["A0"]
    a3 = snap["layers"]["A3"]

    assert a0["numeric_matched"] == 3  # 2 from A01 + 1 (4件) from C01
    assert a0["numeric_total"] == 5
    assert a0["fabricated_definitive_count"] == 1
    assert a0["contradiction_abstention_rate"] == pytest.approx(0.0)
    assert a0["over_abstention_count"] == 1
    assert a0["over_abstention_rate"] == pytest.approx(0.5)
    assert a0["overall_passed_count"] == 1
    assert a0["latency"]["mean_sec"] == pytest.approx(20.0)
    assert a0["latency"]["median_sec"] == pytest.approx(20.0)
    assert a0["throttle_hits"] == 1

    assert a3["numeric_match_rate"] == pytest.approx(1.0)
    assert a3["evidence_id_match_rate"] == pytest.approx(1.0)
    assert a3["contradiction_abstention_rate"] == pytest.approx(1.0)
    assert a3["fabricated_definitive_count"] == 0
    assert a3["over_abstention_count"] == 0
    assert a3["overall_pass_rate"] == pytest.approx(1.0)

    serialized = json.dumps(snap, ensure_ascii=False)
    assert not re.search(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        serialized,
        re.IGNORECASE,
    )


def test_build_eval_results_dataframe_schema_matches_delta_and_sm_contract() -> None:
    questions = _sample_questions()
    records = {
        (spec.layer, q.question_id): {
            "layer": spec.layer,
            "question_id": q.question_id,
            "answer_text": "sample answer",
            "elapsed_sec": 11.2,
            "has_error": False,
        }
        for spec in LAYER_SPECS
        for q in questions
    }
    df = build_eval_results_dataframe(questions, records)
    assert len(df) == len(LAYER_SPECS) * len(questions)
    assert df["eval_run_key"].is_unique
    for col in df.columns:
        assert SNAKE_RE.fullmatch(col), f"Column {col!r} is not ASCII snake_case"
    assert str(df["eval_run_key"].dtype) in {"object", "string", "str"}
    assert df["layer_order"].dtype == "int64"
    assert df["elapsed_sec"].dtype == "float64"
    assert df["overall_passed"].dtype == "bool"


def test_pbir_report_matches_semantic_model_and_resolves_connections(tmp_path: Path) -> None:
    import base64

    from scripts.fabric.deploy_pbi_report import (
        DEFAULT_REPORT_DIR,
        DEFAULT_SM_DIR,
        deploy_pbi_report,
        load_parquet_to_lakehouse_table,
        resolve_pbir_parts,
        validate_pbir_against_semantic_model,
        verify_axis_a_dax_parity,
    )
    from scripts.fabric.fabric_client import FabricClient

    # 1. Committed 3-page PBIR report strictly matches sm_contoso_coffee TMDL
    val = validate_pbir_against_semantic_model(DEFAULT_REPORT_DIR, DEFAULT_SM_DIR)
    assert val["pages"] == 3
    assert val["visuals"] >= 30
    assert val["measure_refs"] >= 25
    assert val["column_refs"] >= 40

    # 2. Placeholder substitution in byConnection produces clean live ID in memory only
    parts = resolve_pbir_parts(DEFAULT_REPORT_DIR, semantic_model_id="sm-live-id-999")
    pbir_part = next(p for p in parts if p["path"] == "definition.pbir")
    decoded = json.loads(base64.b64decode(pbir_part["payload"]).decode("utf-8"))
    assert decoded["datasetReference"]["byConnection"]["connectionString"] == (
        "semanticmodelid=sm-live-id-999"
    )
    assert "{{SEMANTIC_MODEL_ID}}" in (DEFAULT_REPORT_DIR / "definition.pbir").read_text(
        encoding="utf-8"
    )

    # 3. Also verify byPath conversion -> byConnection for Fabric REST API deployment
    bypath_dir = tmp_path / "bypath.Report"
    bypath_dir.mkdir()
    (bypath_dir / "definition.pbir").write_text(
        json.dumps(
            {
                "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
                "version": "4.0",
                "datasetReference": {"byPath": {"path": "../sm.SemanticModel"}},
            }
        ),
        encoding="utf-8",
    )
    bp_parts = resolve_pbir_parts(bypath_dir, semantic_model_id="sm-bypath-123")
    bp_dec = json.loads(base64.b64decode(bp_parts[0]["payload"]).decode("utf-8"))
    assert bp_dec["datasetReference"] == {
        "byConnection": {"connectionString": "semanticmodelid=sm-bypath-123"}
    }

    # 4. Verify Load Table API request, Report deploy + PBIR round-trip, and DAX parity check
    class _FakeResp:
        def __init__(self, body: Any, status: int = 200) -> None:
            self._body = json.dumps(body).encode("utf-8") if not isinstance(body, bytes) else body
            self.status = status
            self.headers: dict[str, str] = {}

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    seen_requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_opener(req: Any, timeout: int = 120) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        seen_requests.append((req.get_method(), req.full_url, body))
        url = req.full_url
        if "/tables/fact_axis_a_eval_results/load" in url:
            return _FakeResp({"status": "Succeeded"})
        if "/items?type=SemanticModel" in url:
            return _FakeResp({"value": [{"id": "sm-id-1", "displayName": "sm_contoso_coffee"}]})
        if "/items?type=Report" in url:
            return _FakeResp({"value": []})
        if url.endswith("/items") and req.get_method() == "POST":
            return _FakeResp({"id": "rpt-id-1", "displayName": "rpt_contoso_casebook"})
        if "/getDefinition?format=PBIR" in url:
            live_parts = resolve_pbir_parts(DEFAULT_REPORT_DIR, semantic_model_id="sm-id-1")
            rt_parts = [
                {"path": p["path"], "payload": p["payload"], "payloadType": "InlineBase64"}
                for p in live_parts
            ]
            return _FakeResp({"definition": {"parts": rt_parts}})
        if "/executeQueries" in url:
            return _FakeResp(
                {
                    "results": [
                        {
                            "tables": [
                                {
                                    "rows": [
                                        {
                                            "fact_axis_a_eval_results[layer]": "A0",
                                            "[runs]": 3,
                                            "[errors]": 0,
                                            "[num_rate]": 0.6,
                                            "[id_rate]": 0.5,
                                            "[abs_rate]": 0.0,
                                            "[fab_cnt]": 1,
                                            "[over_abs_rate]": 0.5,
                                            "[pass_rate]": 0.3333,
                                            "[avg_lat]": 20.0,
                                        }
                                    ]
                                }
                            ]
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL: {req.get_method()} {url}")

    client = FabricClient(
        token_provider=lambda _r: "tok",
        opener=fake_opener,
        sleep_fn=lambda _s: None,
    )
    load_res = load_parquet_to_lakehouse_table(
        client,
        "ws-1",
        "lh-1",
        table_name="fact_axis_a_eval_results",
        remote_rel_path="Files/gold_parquet/fact_axis_a_eval_results.parquet",
    )
    assert load_res["status"] == "Succeeded"
    assert seen_requests[0][2] == {
        "relativePath": "Files/gold_parquet/fact_axis_a_eval_results.parquet",
        "pathType": "File",
        "mode": "Overwrite",
        "recursive": False,
        "formatOptions": {"format": "Parquet"},
    }

    dep_res = deploy_pbi_report(
        client,
        "ws-1",
        DEFAULT_REPORT_DIR,
        sm_dir=DEFAULT_SM_DIR,
    )
    assert dep_res["roundtrip_pages"] == 3
    assert dep_res["roundtrip_visuals"] == val["visuals"]

    snap_file = tmp_path / "snap.json"
    snap_file.write_text(
        json.dumps(
            {
                "layers_order": ["A0"],
                "layers": {
                    "A0": {
                        "total_questions": 3,
                        "error_count": 0,
                        "numeric_match_rate": 0.6,
                        "evidence_id_match_rate": 0.5,
                        "contradiction_abstention_rate": 0.0,
                        "fabricated_definitive_count": 1,
                        "over_abstention_rate": 0.5,
                        "overall_pass_rate": 0.3333,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    dax_res = verify_axis_a_dax_parity(client, "ws-1", "sm-id-1", snap_file)
    assert dax_res["layers_verified"] == 1

    # 5. Reject extra unexpected layers in DAX parity check
    snap_missing_a0 = tmp_path / "snap_empty.json"
    snap_missing_a0.write_text(json.dumps({"layers_order": [], "layers": {}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unexpected extra layer"):
        verify_axis_a_dax_parity(client, "ws-1", "sm-id-1", snap_missing_a0)


def test_force_rotates_checkpoint_and_metadata_is_redacted(tmp_path: Path) -> None:
    ckpt = tmp_path / "raw_force.jsonl"
    append_checkpoint_record(
        ckpt,
        {
            "layer": "A0",
            "question_id": "A01",
            "answer_text": "stale answer",
            "elapsed_sec": 1.0,
            "has_error": False,
        },
    )
    recs = run_axis_a_evaluation(
        questions=_sample_questions()[:1],
        layers=["A0"],
        raw_jsonl=ckpt,
        ask_pair_fn=lambda _l, _q: {"answer": "fresh S16 1,283,177円 644人", "elapsed_sec": 2.0},
        max_workers=1,
        force=True,
    )
    assert (tmp_path / "raw_force.jsonl.bak").is_file()
    assert "fresh" in recs[("A0", "A01")]["answer_text"]
    assert "wall_elapsed_sec" in recs[("A0", "A01")]

    snap = build_axis_a_summary_snapshot(
        _sample_questions()[:1],
        recs,
        layers=["A0"],
        metadata={
            "scale_note": "contact user@example.com aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        },
    )
    assert "user@example.com" not in snap["metadata"]["scale_note"]
    assert "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" not in snap["metadata"]["scale_note"]


def test_default_snapshot_out_protects_author_reference_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_arg_parser()
    parsed = parser.parse_args([])
    expected_default = Path("data/processed/eval_axis_a/user_axis_a_summary.json")
    assert expected_default == DEFAULT_SNAPSHOT_PATH
    assert parsed.snapshot_out == DEFAULT_SNAPSHOT_PATH
    assert parsed.snapshot_out != AUTHOR_REFERENCE_SNAPSHOT_PATH

    # Stage an isolated workspace with a fake committed author reference snapshot
    ref_snap_path = tmp_path / AUTHOR_REFERENCE_SNAPSHOT_PATH
    ref_snap_path.parent.mkdir(parents=True, exist_ok=True)
    ref_payload = {
        "schema_version": "1.0",
        "layers_order": ["A0"],
        "layers": {
            "A0": {
                "numeric_match_rate": 0.5,
                "evidence_id_match_rate": 0.5,
                "contradiction_abstention_rate": 0.0,
                "overall_pass_rate": 0.0,
                "fabricated_definitive_count": 1,
                "over_abstention_count": 0,
                "overall_passed_count": 0,
            }
        },
    }
    original_ref_text = json.dumps(ref_payload, ensure_ascii=False, indent=2) + "\n"
    ref_snap_path.write_text(original_ref_text, encoding="utf-8")

    # Minimal questions JSONL + checkpoint
    q_path = tmp_path / "questions.jsonl"
    q_path.write_text(
        json.dumps(
            {
                "question_id": "A01",
                "category": "A_numeric_normalization",
                "title": "S16 Oct sales",
                "question": "S16 2026年10月の売上と客数は？",
                "expected_numbers": [
                    {"label": "sales", "value": 1283177.0, "unit": "jpy", "abs_tol": 1.0},
                    {"label": "customers", "value": 644.0, "unit": "count", "abs_tol": 0.0},
                ],
                "expected_evidence_ids": ["S16"],
                "abstain_required": False,
                "contradiction_type": None,
                "required_evidence_sides": [],
                "forbidden_definitive_patterns": [],
                "ground_truth_note": "test",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "raw.jsonl"
    append_checkpoint_record(
        ckpt,
        {
            "layer": "A0",
            "question_id": "A01",
            "answer_text": "S16の売上は1,283,177円、客数は644人です。",
            "elapsed_sec": 5.0,
            "has_error": False,
        },
    )
    pq_out = tmp_path / "out.parquet"

    monkeypatch.chdir(tmp_path)
    run_axis_a_main(
        [
            "--score-only",
            "--questions",
            str(q_path),
            "--raw-jsonl",
            str(ckpt),
            "--parquet-out",
            str(pq_out),
            "--layers",
            "A0",
            "--compare-reference",
        ]
    )

    # Default output lands under gitignored data/processed/eval_axis_a/user_axis_a_summary.json
    user_snap_path = tmp_path / DEFAULT_SNAPSHOT_PATH
    assert user_snap_path.is_file()
    assert pq_out.is_file()
    # Author reference snapshot must remain byte-for-byte untouched
    assert ref_snap_path.read_text(encoding="utf-8") == original_ref_text

    # Compare-reference printed per-layer deltas
    stdout = capsys.readouterr().out
    assert "reference_comparison" in stdout
    user_snap = json.loads(user_snap_path.read_text(encoding="utf-8"))
    diff = compare_with_reference_snapshot(user_snap, ref_payload)
    assert diff["A0"]["numeric_match_rate"]["delta"] == pytest.approx(0.5)
    assert diff["A0"]["overall_passed_count"]["delta"] == 1

    # Explicit --snapshot-out allows intentional update of a target path
    explicit_out = tmp_path / "custom_snapshot.json"
    run_axis_a_main(
        [
            "--score-only",
            "--questions",
            str(q_path),
            "--raw-jsonl",
            str(ckpt),
            "--snapshot-out",
            str(explicit_out),
            "--parquet-out",
            str(pq_out),
            "--layers",
            "A0",
        ]
    )
    assert explicit_out.is_file()
    assert ref_snap_path.read_text(encoding="utf-8") == original_ref_text



