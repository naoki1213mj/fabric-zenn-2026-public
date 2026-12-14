"""Unit tests for Phase 1B Fabric deployment, OneLake upload, capacity safety, and definitions."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from scripts.fabric import load_fabric_env
from scripts.fabric.capacity_ops import (
    ALLOWED_SKUS,
    build_capacity_arm_url,
    scale_capacity,
)
from scripts.fabric.fabric_client import (
    FabricClient,
    encode_definition_parts,
    inject_placeholders,
)
from scripts.fabric.query_data_agent import (
    DataAgentMCPClient,
    build_data_agent_mcp_url,
    extract_tool_text,
    parse_mcp_http_response,
)
from scripts.fabric.upload_to_onelake import (
    build_onelake_dfs_url,
    upload_file_to_onelake,
)


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes = b"",
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body
        self.status = status
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_load_fabric_env_reads_file_without_mutating_os(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nFABRIC_WORKSPACE_ID=ws-123\nFABRIC_LAKEHOUSE_ID="lh-456"\n',
        encoding="utf-8",
    )
    loaded = load_fabric_env(env_file)
    assert loaded["FABRIC_WORKSPACE_ID"] == "ws-123"
    assert loaded["FABRIC_LAKEHOUSE_ID"] == "lh-456"


def test_build_onelake_dfs_url_normalizes_slashes() -> None:
    url = build_onelake_dfs_url("ws-id", "lh-id", "/Files/gold_parquet/dim_store.parquet")
    assert (
        url
        == "https://onelake.dfs.fabric.microsoft.com/ws-id/lh-id/Files/gold_parquet/dim_store.parquet"
    )


def test_upload_file_multichunk_append_and_flush_order(tmp_path: Path) -> None:
    payload = b"A" * 10 + b"B" * 10 + b"C" * 5
    local_file = tmp_path / "sample.bin"
    local_file.write_bytes(payload)

    recorded: list[tuple[str, str, bytes | None]] = []

    def fake_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        method = req.get_method()
        url = req.full_url
        data = req.data
        recorded.append((method, url, data))
        if method == "HEAD":
            raise HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
        return _FakeHTTPResponse(b"", status=200)

    result = upload_file_to_onelake(
        local_file,
        workspace_id="ws-1",
        lakehouse_id="lh-1",
        remote_rel_path="Files/raw/sample.bin",
        token="fake-token",
        chunk_size=10,
        skip_if_same_size=True,
        opener=fake_opener,
    )

    assert result["status"] == "uploaded"
    assert result["bytes"] == 25
    assert result["chunks"] == 3
    methods = [m for m, _, _ in recorded]
    assert methods == ["HEAD", "PUT", "PATCH", "PATCH", "PATCH", "PATCH"]
    assert "resource=file" in recorded[1][1]
    assert "action=append&position=0" in recorded[2][1]
    assert recorded[2][2] == b"A" * 10
    assert "action=append&position=10" in recorded[3][1]
    assert recorded[3][2] == b"B" * 10
    assert "action=append&position=20" in recorded[4][1]
    assert recorded[4][2] == b"C" * 5
    assert "action=flush&position=25" in recorded[5][1]


def test_upload_file_skips_when_remote_size_matches(tmp_path: Path) -> None:
    local_file = tmp_path / "same.parquet"
    local_file.write_bytes(b"0123456789")
    calls: list[str] = []

    def fake_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        calls.append(req.get_method())
        return _FakeHTTPResponse(b"", status=200, headers={"Content-Length": "10"})

    result = upload_file_to_onelake(
        local_file,
        workspace_id="ws-1",
        lakehouse_id="lh-1",
        remote_rel_path="Files/gold_parquet/same.parquet",
        token="fake-token",
        skip_if_same_size=True,
        opener=fake_opener,
    )

    assert result["status"] == "skipped"
    assert calls == ["HEAD"]


def test_fabric_client_encodes_definition_parts_and_polls_lro() -> None:
    parts = encode_definition_parts({"database.tmdl": "database\n\tcompatibilityLevel: 1000000\n"})
    assert len(parts) == 1
    assert parts[0]["path"] == "database.tmdl"
    assert parts[0]["payloadType"] == "InlineBase64"
    assert base64.b64decode(parts[0]["payload"]).decode("utf-8").startswith("database")

    call_idx = 0

    def fake_opener(req: Any, timeout: int = 60) -> _FakeHTTPResponse:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _FakeHTTPResponse(
                b"",
                status=202,
                headers={
                    "Location": "https://api.fabric.microsoft.com/v1/operations/op-1",
                    "Retry-After": "0",
                },
            )
        if call_idx == 2:
            return _FakeHTTPResponse(
                json.dumps({"status": "Succeeded"}).encode("utf-8"),
                status=200,
            )
        return _FakeHTTPResponse(
            json.dumps({"id": "item-99", "displayName": "nb_test"}).encode("utf-8"),
            status=200,
        )

    client = FabricClient(
        token_provider=lambda _res: "tok",
        opener=fake_opener,
        sleep_fn=lambda _s: None,
    )
    res = client.request_json(
        "POST",
        "/workspaces/ws-1/items",
        payload={"displayName": "nb_test", "type": "Notebook"},
    )
    assert res["id"] == "item-99"


def test_inject_placeholders_replaces_tokens_in_memory_only() -> None:
    text = 'WorkspaceId = "{{WORKSPACE_ID}}" and LakehouseId = "{{LAKEHOUSE_ID}}"'
    rendered = inject_placeholders(text, {"WORKSPACE_ID": "ws-abc", "LAKEHOUSE_ID": "lh-def"})
    assert rendered == 'WorkspaceId = "ws-abc" and LakehouseId = "lh-def"'
    assert "{{WORKSPACE_ID}}" in text


def test_capacity_ops_has_no_delete_and_validates_sku() -> None:
    import scripts.fabric.capacity_ops as cap_mod

    assert not hasattr(cap_mod, "delete_capacity")
    assert set(ALLOWED_SKUS) == {"F2", "F4", "F8"}

    url = build_capacity_arm_url("sub-1", "rg-1", "cap-1")
    assert (
        url == "https://management.azure.com/subscriptions/sub-1/resourceGroups/rg-1"
        "/providers/Microsoft.Fabric/capacities/cap-1?api-version=2023-11-01"
    )

    with pytest.raises(ValueError, match="Unsupported SKU"):
        scale_capacity(
            {
                "AZURE_SUBSCRIPTION_ID": "sub-1",
                "AZURE_RESOURCE_GROUP": "rg-1",
                "FABRIC_CAPACITY_NAME": "cap-1",
            },
            sku="F64",
        )


def test_parse_mcp_http_response_handles_json_and_sse() -> None:
    json_msgs = parse_mcp_http_response(
        "application/json",
        json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode("utf-8"),
    )
    assert len(json_msgs) == 1
    assert json_msgs[0]["result"]["ok"] is True

    sse_body = (
        b"event: message\n"
        b'data: {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"42"}]}}\n\n'
    )
    sse_msgs = parse_mcp_http_response("text/event-stream; charset=utf-8", sse_body)
    assert len(sse_msgs) == 1
    assert extract_tool_text(sse_msgs[0]) == "42"


def test_data_agent_mcp_client_handshake_and_session_header() -> None:
    assert (
        build_data_agent_mcp_url("ws-1", "da-1")
        == "https://api.fabric.microsoft.com/v1/mcp/workspaces/ws-1/dataagents/da-1/agent"
    )
    seen_session_headers: list[str | None] = []

    def fake_opener(req: Any, timeout: int = 180) -> _FakeHTTPResponse:
        seen_session_headers.append(req.get_header("Mcp-session-id"))
        body = json.loads(req.data.decode("utf-8"))
        method = body["method"]
        if method == "initialize":
            return _FakeHTTPResponse(
                json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {}}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-xyz"},
            )
        if method == "notifications/initialized":
            return _FakeHTTPResponse(b"", status=202, headers={"Content-Type": "application/json"})
        if method == "tools/list":
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {
                            "tools": [
                                {
                                    "name": "query_da",
                                    "inputSchema": {"properties": {"question": {"type": "string"}}},
                                }
                            ]
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
        return _FakeHTTPResponse(
            (
                b"event: message\n"
                b'data: {"jsonrpc":"2.0","id":'
                + str(body["id"]).encode("ascii")
                + b',"result":{"content":[{"type":"text","text":"S03: 4 orders"}]}}\n\n'
            ),
            headers={"Content-Type": "text/event-stream"},
        )

    mcp = DataAgentMCPClient(
        "ws-1",
        "da-1",
        token_provider=lambda _res: "tok",
        opener=fake_opener,
    )
    res = mcp.ask("CL0040?")
    assert res["tool_name"] == "query_da"
    assert res["arg_name"] == "question"
    assert res["answer"] == "S03: 4 orders"
    assert seen_session_headers[0] is None
    assert seen_session_headers[-1] == "sess-xyz"


def test_fabric_artifacts_valid_structure_and_no_secrets() -> None:
    import re

    repo_root = Path(__file__).resolve().parents[1]
    fabric_root = repo_root / "fabric"
    param_file = fabric_root / "parameter.yml"
    assert param_file.is_file()
    param_yml = param_file.read_text(encoding="utf-8")
    assert "$ENV:" in param_yml
    assert "$workspace.$id" in param_yml

    # Verify all .platform files are valid JSON with required keys
    platform_files = list(fabric_root.rglob(".platform"))
    assert len(platform_files) >= 11
    for pf in platform_files:
        meta = json.loads(pf.read_text(encoding="utf-8"))
        assert meta["config"]["version"] == "2.0"
        assert meta["metadata"]["type"] in {"Notebook", "SemanticModel", "Ontology", "DataAgent"}
        assert meta["metadata"]["displayName"]

    # Verify all notebooks start with Fabric notebook source header
    nb_files = list((fabric_root / "notebooks").rglob("notebook-content.py"))
    assert len(nb_files) == 3
    for nf in nb_files:
        txt = nf.read_text(encoding="utf-8")
        assert txt.startswith("# Fabric notebook source")

    # Verify all 5 Data Agent definitions (draft + published)
    da_dirs = sorted((fabric_root / "data_agents").glob("*.DataAgent"))
    assert len(da_dirs) == 5
    for da_dir in da_dirs:
        assert (da_dir / "Files" / "Config" / "data_agent.json").is_file()
        assert (da_dir / "Files" / "Config" / "publish_info.json").is_file()
        assert (da_dir / "Files" / "Config" / "draft" / "stage_config.json").is_file()
        assert (da_dir / "Files" / "Config" / "published" / "stage_config.json").is_file()

    # Verify Semantic Model and Ontologies exist with required TMDL roots
    sm_root = fabric_root / "semantic_models" / "sm_contoso_coffee.SemanticModel"
    assert (sm_root / "definition.pbism").is_file()
    assert (sm_root / "definition" / "database.tmdl").is_file()
    assert (sm_root / "definition" / "model.tmdl").is_file()
    assert (sm_root / "definition" / "expressions.tmdl").is_file()
    assert (sm_root / "definition" / "relationships.tmdl").is_file()
    assert len(list((sm_root / "definition" / "tables").glob("*.tmdl"))) >= 15

    for ont_name in ("ont_spike_g0.Ontology", "ont_contoso_coffee.Ontology"):
        ont_root = fabric_root / "ontologies" / ont_name
        assert (ont_root / "database.tmdl").is_file()
        assert (ont_root / "model.tmdl").is_file()
        assert (ont_root / "namespaces" / "default.tmdl").is_file()
        assert (ont_root / "entityRelationships.tmdl").is_file()
        assert "compatibilityLevel: 1000000" in (ont_root / "database.tmdl").read_text(
            encoding="utf-8"
        )

    # Verify every {{PLACEHOLDER}} in fabric/ is declared in parameter.yml
    placeholders_used: set[str] = set()
    forbidden_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("arm_subscription_path", re.compile(r"/subscriptions/[0-9a-f-]{36}", re.IGNORECASE)),
        ("internal_feed_url", re.compile(r"https?://[^\s\"']+\.microsoft\.io", re.IGNORECASE)),
        ("azure_openai_host", re.compile(r"\.openai\.azure\.com", re.IGNORECASE)),
        ("foundry_services_host", re.compile(r"\.services\.ai\.azure\.com", re.IGNORECASE)),
        ("fabric_dw_host", re.compile(r"\.datawarehouse\.fabric\.microsoft\.com", re.IGNORECASE)),
        (
            "tenant_upn",
            re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.onmicrosoft\.com", re.IGNORECASE),
        ),
    ]
    # Dynamically guard against any real IDs/names from local .env without printing values on fail
    local_env = load_fabric_env()
    for secret_key in (
        "AZURE_TENANT_ID",
        "AZURE_SUBSCRIPTION_ID",
        "FABRIC_CAPACITY_NAME",
        "FABRIC_WORKSPACE_ID",
        "FABRIC_LAKEHOUSE_ID",
        "FOUNDRY_ACCOUNT_ENDPOINT",
        "FOUNDRY_OPENAI_ENDPOINT",
    ):
        val = local_env.get(secret_key, "").strip()
        if len(val) >= 8:
            forbidden_patterns.append(
                (f"env_secret:{secret_key}", re.compile(re.escape(val), re.I))
            )

    scan_paths = (
        list(fabric_root.rglob("*"))
        + list((repo_root / "scripts" / "fabric").rglob("*.py"))
        + list((repo_root / "scripts" / "spikes").rglob("*.py"))
        + [
            repo_root / "tests" / "test_fabric_deploy.py",
            repo_root / "docs" / "reports" / "2026-12-12-g0-cloud-spike1.md",
            repo_root / "docs" / "reports" / "2026-12-12-p1b-fabric-build.md",
            repo_root
            / "docs"
            / "superpowers"
            / "plans"
            / "2026-12-12-p1b-fabric-port-ontology-eval.md",
        ]
    )
    for path in scan_paths:
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        content = path.read_text(encoding="utf-8")
        if fabric_root in path.parents:
            placeholders_used.update(re.findall(r"\{\{([A-Z0-9_]+)\}\}", content))
        for label, pat in forbidden_patterns:
            # Allow generic regex patterns themselves inside tests/test_fabric_deploy.py
            if path.name == "test_fabric_deploy.py" and not label.startswith("env_secret:"):
                continue
            assert not pat.search(content), f"Forbidden leak rule {label!r} triggered in {path}"

    for ph in placeholders_used:
        assert f"{{{{{ph}}}}}" in param_yml, f"Placeholder {{{{{ph}}}}} missing from parameter.yml"


def test_upload_reuploads_on_md5_mismatch_and_rejects_missing_manifest(tmp_path: Path) -> None:
    from scripts.fabric.upload_to_onelake import collect_stage1_upload_manifest

    local_file = tmp_path / "same_len.parquet"
    local_file.write_bytes(b"0123456789")
    methods: list[str] = []

    def fake_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        methods.append(req.get_method())
        if req.get_method() == "HEAD":
            return _FakeHTTPResponse(
                b"",
                status=200,
                headers={"Content-Length": "10", "Content-MD5": "AAAAAAAAAAAAAAAAAAAAAA=="},
            )
        return _FakeHTTPResponse(b"", status=200)

    res = upload_file_to_onelake(
        local_file,
        workspace_id="ws-1",
        lakehouse_id="lh-1",
        remote_rel_path="Files/gold_parquet/same_len.parquet",
        token="tok",
        skip_if_same_size=True,
        opener=fake_opener,
    )
    assert res["status"] == "uploaded"
    assert methods == ["HEAD", "PUT", "PATCH", "PATCH"]

    with pytest.raises(FileNotFoundError, match="Missing"):
        collect_stage1_upload_manifest(
            raw_data_root=tmp_path / "empty_raw",
            gold_dir=tmp_path / "empty_gold",
            gold_300_path=tmp_path / "missing.jsonl",
        )


def test_fabric_client_correlates_refresh_id_and_rejects_sync_or_dax_errors() -> None:
    calls: list[str] = []

    def fake_refresh_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        calls.append(f"{req.get_method()} {req.full_url}")
        if req.get_method() == "POST":
            return _FakeHTTPResponse(b"", status=202, headers={"x-ms-request-id": "req-new-2"})
        if req.full_url.endswith("/req-new-2"):
            return _FakeHTTPResponse(
                json.dumps({"requestId": "req-new-2", "status": "Completed"}).encode("utf-8")
            )
        return _FakeHTTPResponse(
            json.dumps({"value": [{"requestId": "req-old-1", "status": "Completed"}]}).encode(
                "utf-8"
            )
        )

    client = FabricClient(
        token_provider=lambda _r: "tok",
        opener=fake_refresh_opener,
        sleep_fn=lambda _s: None,
    )
    ref = client.refresh_semantic_model("ws-1", "ds-1")
    assert ref["requestId"] == "req-new-2"
    assert any(c.endswith("/req-new-2") for c in calls)

    # SQL endpoint sync must raise when any table reports Failure
    def fake_sync_fail_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        if req.get_method() == "GET":
            return _FakeHTTPResponse(
                json.dumps({"properties": {"sqlEndpointProperties": {"id": "sqlep-1"}}}).encode()
            )
        return _FakeHTTPResponse(
            json.dumps(
                {"value": [{"tableName": "dim_store", "status": "Failure", "error": "boom"}]}
            ).encode()
        )

    client_sync = FabricClient(token_provider=lambda _r: "tok", opener=fake_sync_fail_opener)
    with pytest.raises(RuntimeError, match="SQL endpoint metadata sync failed"):
        client_sync.sync_sql_endpoint_metadata("ws-1", "lh-1")

    # DAX executeQueries must raise when results contain error
    def fake_dax_err_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            json.dumps({"results": [{"error": {"code": "DaxError"}}]}).encode()
        )

    client_dax = FabricClient(token_provider=lambda _r: "tok", opener=fake_dax_err_opener)
    with pytest.raises(RuntimeError, match="DAX query result error"):
        client_dax.execute_dax("ws-1", "ds-1", 'EVALUATE ROW("x", 1)')


def test_mcp_client_rejects_mismatched_id_and_is_error_and_recovers_expired_session() -> None:
    # 1. isError=True must raise RuntimeError
    with pytest.raises(RuntimeError, match="isError=true"):
        extract_tool_text(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": "SQL syntax error"}],
                },
            }
        )

    # 2. Mismatched JSON-RPC ID must raise RuntimeError
    mcp_bad = DataAgentMCPClient(
        "ws-1",
        "da-1",
        token_provider=lambda _r: "tok",
        opener=lambda _req, timeout=180: _FakeHTTPResponse(
            json.dumps({"jsonrpc": "2.0", "id": 999, "result": {}}).encode(),
            headers={"Content-Type": "application/json"},
        ),
    )
    with pytest.raises(RuntimeError, match="missing expected JSON-RPC id"):
        mcp_bad.initialize()

    # 3. Expired session (HTTP 404) triggers one clean re-initialize and succeeds
    call_count = {"tools/list": 0, "initialize": 0}

    def fake_session_opener(req: Any, timeout: int = 180) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        m = body["method"]
        if m == "initialize":
            call_count["initialize"] += 1
            return _FakeHTTPResponse(
                json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {}}).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": f"s-{call_count['initialize']}",
                },
            )
        if m == "notifications/initialized":
            return _FakeHTTPResponse(b"", status=202, headers={"Content-Type": "application/json"})
        if m == "tools/list":
            call_count["tools/list"] += 1
            if call_count["tools/list"] == 1:
                raise HTTPError(req.full_url, 404, "Session expired", {}, io.BytesIO(b"expired"))
            return _FakeHTTPResponse(
                json.dumps(
                    {"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "t"}]}}
                ).encode(),
                headers={"Content-Type": "application/json"},
            )
        return _FakeHTTPResponse(b"{}", headers={"Content-Type": "application/json"})

    mcp_rec = DataAgentMCPClient(
        "ws-1", "da-1", token_provider=lambda _r: "tok", opener=fake_session_opener
    )
    mcp_rec.initialize()
    tools = mcp_rec.list_tools()
    assert len(tools) == 1
    assert call_count["initialize"] == 2


def test_data_agent_instructions_contain_no_hardcoded_eval_answers() -> None:
    from scripts.fabric.deploy_data_agents import AGENT_SPECS

    forbidden_literals = (
        "16.17",
        "103.5",
        "HV028890",
        "S03-260920-0010",
        "CL0040",
        "74 orders",
        "97 orders",
    )
    for spec in AGENT_SPECS:
        if spec["name"] == "da_spike_g0":
            continue
        blob = f"{spec['ai_instructions']}\n{spec['ds_instructions']}"
        for lit in forbidden_literals:
            assert lit not in blob, f"Hardcoded answer literal {lit!r} leaked into {spec['name']}"


def test_get_az_access_token_rejects_unsafe_resource_and_disables_shell() -> None:
    from unittest import mock

    from scripts.fabric import _TOKEN_CACHE, FABRIC_API_RESOURCE, get_az_access_token

    for bad in (
        "http://api.fabric.microsoft.com",
        "https://api.fabric.microsoft.com & calc",
        "https://api.fabric.microsoft.com|whoami",
        "https://api.fabric.microsoft.com%OS%",
        "",
    ):
        with pytest.raises(ValueError, match="Invalid Azure resource URI"):
            get_az_access_token(bad, force_refresh=True)

    _TOKEN_CACHE.pop(FABRIC_API_RESOURCE, None)
    with (
        mock.patch("scripts.fabric.shutil.which", return_value="C:\\Program Files\\az.cmd"),
        mock.patch("scripts.fabric.subprocess.check_output", return_value="fake-tok\n") as mocked,
    ):
        tok = get_az_access_token(FABRIC_API_RESOURCE, force_refresh=True)
    assert tok == "fake-tok"
    args, kwargs = mocked.call_args
    assert args[0][0] == "C:\\Program Files\\az.cmd"
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 30
    _TOKEN_CACHE.pop(FABRIC_API_RESOURCE, None)


def test_eval_and_report_semantic_models_separation_and_structure() -> None:
    import re

    from scripts.fabric.deploy_pbi_report import (
        DEFAULT_REPORT_DIR,
        validate_pbir_against_semantic_model,
    )

    repo_root = Path(__file__).resolve().parents[1]
    sm_eval = repo_root / "fabric" / "semantic_models" / "sm_contoso_coffee_eval.SemanticModel"
    sm_report = repo_root / "fabric" / "semantic_models" / "sm_contoso_coffee.SemanticModel"

    # 1. Evaluation variant: 16 tables, 18 relationships, 27 measures, zero eval-results dependency
    eval_platform = json.loads((sm_eval / ".platform").read_text(encoding="utf-8"))
    report_platform = json.loads((sm_report / ".platform").read_text(encoding="utf-8"))
    assert eval_platform["metadata"]["type"] == "SemanticModel"
    assert eval_platform["metadata"]["displayName"] == "sm_contoso_coffee_eval"
    assert eval_platform["config"]["logicalId"] != report_platform["config"]["logicalId"]

    eval_tables = sorted((sm_eval / "definition" / "tables").glob("*.tmdl"))
    report_tables = sorted((sm_report / "definition" / "tables").glob("*.tmdl"))
    assert len(eval_tables) == 16
    assert len(report_tables) == 17
    assert not (sm_eval / "definition" / "tables" / "fact_axis_a_eval_results.tmdl").exists()
    assert (sm_report / "definition" / "tables" / "fact_axis_a_eval_results.tmdl").is_file()

    eval_model_txt = (sm_eval / "definition" / "model.tmdl").read_text(encoding="utf-8")
    report_model_txt = (sm_report / "definition" / "model.tmdl").read_text(encoding="utf-8")
    assert "fact_axis_a_eval_results" not in eval_model_txt
    assert "fact_axis_a_eval_results" in report_model_txt
    assert len(re.findall(r"^ref table ", eval_model_txt, re.MULTILINE)) == 16
    assert len(re.findall(r"^ref table ", report_model_txt, re.MULTILINE)) == 17

    eval_rels = (sm_eval / "definition" / "relationships.tmdl").read_text(encoding="utf-8")
    assert len(re.findall(r"^relationship ", eval_rels, re.MULTILINE)) == 18

    eval_measures = sum(
        len(re.findall(r"^\tmeasure\s+", p.read_text(encoding="utf-8"), re.MULTILINE))
        for p in eval_tables
    )
    report_measures = sum(
        len(re.findall(r"^\tmeasure\s+", p.read_text(encoding="utf-8"), re.MULTILINE))
        for p in report_tables
    )
    assert eval_measures == 27
    assert report_measures == 40

    # A2's original condition: daily report KPI measures are absent in eval variant
    eval_daily_path = sm_eval / "definition" / "tables" / "fact_daily_store_reports.tmdl"
    eval_daily_txt = eval_daily_path.read_text(encoding="utf-8")
    report_daily_txt = (
        sm_report / "definition" / "tables" / "fact_daily_store_reports.tmdl"
    ).read_text(encoding="utf-8")
    assert "Missing Daily Reports" not in eval_daily_txt
    assert "Daily Report Rows" not in eval_daily_txt
    assert "Missing Daily Reports" in report_daily_txt

    # Parameterized SQL endpoint placeholders only
    eval_expr = (sm_eval / "definition" / "expressions.tmdl").read_text(encoding="utf-8")
    assert "{{SQL_ENDPOINT_SERVER}}" in eval_expr
    assert "{{SQL_ENDPOINT_ID}}" in eval_expr

    # PBIR validation succeeds on 17-table report model and rejects 16-table eval model
    val = validate_pbir_against_semantic_model(repo_root / DEFAULT_REPORT_DIR, sm_report)
    assert val["pages"] == 3
    with pytest.raises(ValueError, match="fact_axis_a_eval_results"):
        validate_pbir_against_semantic_model(repo_root / DEFAULT_REPORT_DIR, sm_eval)


def test_deploy_sm_variant_resolution_and_in_memory_display_name_override() -> None:
    from scripts.fabric.deploy_fabric_items import (
        EVAL_SEMANTIC_MODEL_DIR,
        REPORT_SEMANTIC_MODEL_DIR,
        deploy_semantic_model,
        resolve_semantic_model_target,
    )

    repo_root = Path(__file__).resolve().parents[1]
    assert resolve_semantic_model_target(variant="eval") == (
        EVAL_SEMANTIC_MODEL_DIR,
        "sm_contoso_coffee",
    )
    assert resolve_semantic_model_target(variant="report") == (
        REPORT_SEMANTIC_MODEL_DIR,
        "sm_contoso_coffee",
    )
    assert resolve_semantic_model_target(
        variant="eval", display_name="sm_contoso_coffee_eval"
    ) == (EVAL_SEMANTIC_MODEL_DIR, "sm_contoso_coffee_eval")
    assert resolve_semantic_model_target(model_dir=repo_root / EVAL_SEMANTIC_MODEL_DIR) == (
        repo_root / EVAL_SEMANTIC_MODEL_DIR,
        "sm_contoso_coffee_eval",
    )

    captured: dict[str, Any] = {}

    class _DummyClient:
        def create_or_update_item(
            self,
            workspace_id: str,
            display_name: str,
            item_type: str,
            *,
            parts: list[dict[str, str]] | None = None,
            description: str | None = None,
            definition_format: str | None = None,
            update_metadata: bool = False,
        ) -> dict[str, Any]:
            captured["display_name"] = display_name
            captured["parts"] = parts or []
            return {"id": "sm-1", "displayName": display_name}

    sm_eval_abs = repo_root / EVAL_SEMANTIC_MODEL_DIR
    deploy_semantic_model(
        _DummyClient(),  # type: ignore[arg-type]
        "ws-1",
        sm_eval_abs,
        placeholders={"SQL_ENDPOINT_SERVER": "srv", "SQL_ENDPOINT_ID": "id1"},
        display_name_override="sm_contoso_coffee",
    )
    assert captured["display_name"] == "sm_contoso_coffee"
    plat_part = next(p for p in captured["parts"] if p["path"] == ".platform")
    in_mem_plat = json.loads(base64.b64decode(plat_part["payload"]).decode("utf-8"))
    assert in_mem_plat["metadata"]["displayName"] == "sm_contoso_coffee"
    # On-disk .platform remains untouched
    disk_plat = json.loads((sm_eval_abs / ".platform").read_text(encoding="utf-8"))
    assert disk_plat["metadata"]["displayName"] == "sm_contoso_coffee_eval"


def test_build_local_parity_baseline_and_preflight_checks(tmp_path: Path) -> None:
    import ast

    import pandas as pd

    from scripts.fabric.upload_to_onelake import (
        REQUIRED_BASELINE_KEYS,
        build_local_parity_baseline,
        collect_stage1_upload_manifest,
        validate_stage1_gold_parquets,
    )

    raw_root = tmp_path / "raw"
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir(parents=True)
    gold_300 = tmp_path / "inquiry_gold_300.jsonl"
    gold_300.write_text('{"inquiry_id": "INQ-1"}\n', encoding="utf-8")

    # Populate all required raw CSV/JSONL files
    raw_files = [
        "00_common/calendar.csv",
        "01_retail_ec/stores.csv",
        "01_retail_ec/products.csv",
        "01_retail_ec/product_price_history.csv",
        "01_retail_ec/customers.csv",
        "01_retail_ec/subscriptions.csv",
        "01_retail_ec/store_closures.csv",
        "01_retail_ec/promotions.csv",
        "01_retail_ec/order_lines/order_lines_2024.csv",
        "01_retail_ec/order_lines/order_lines_2025.csv",
        "01_retail_ec/order_lines/order_lines_2026.csv",
        "02_manufacturing_iot/equipment.csv",
        "02_manufacturing_iot/failure_history.csv",
        "02_manufacturing_iot/sensor_definitions.csv",
        "02_manufacturing_iot/sensor_readings/sensor_readings_2026-06.csv",
        "04_hr_attendance/departments.csv",
        "04_hr_attendance/employees.csv",
        "04_hr_attendance/attendance.csv",
        "04_hr_attendance/overtime_requests.csv",
        "04_hr_attendance/resignations.csv",
        "05_facility_energy/sites.csv",
        "05_facility_energy/hvac_settings_log.csv",
        "05_facility_energy/energy_usage_30min/energy_usage_30min_2024.csv",
        "05_facility_energy/energy_usage_30min/energy_usage_30min_2025.csv",
        "05_facility_energy/energy_usage_30min/energy_usage_30min_2026.csv",
        "06_customer_support/inquiries.csv",
        "06_customer_support/inquiries.jsonl",
        "08_app_logs/app_releases.csv",
    ]
    for rel in raw_files:
        p = raw_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("col\n1\n", encoding="utf-8")

    # Orders CSVs (3 years) + production_lots CSV with realistic parity values
    for yr, rows in (
        (
            "2024",
            "order_status,total_incl_tax,subtotal_excl_tax\n完了,1100,1000\nキャンセル,550,500\n",
        ),
        ("2025", "order_status,total_incl_tax,subtotal_excl_tax\n完了,2200,2000\n"),
        ("2026", "order_status,total_incl_tax,subtotal_excl_tax\n完了,3300,3000\n"),
    ):
        p = raw_root / f"01_retail_ec/orders/orders_{yr}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rows, encoding="utf-8")

    lots_p = raw_root / "02_manufacturing_iot/production_lots.csv"
    lots_p.parent.mkdir(parents=True, exist_ok=True)
    lots_p.write_text(
        "hold_status,produced_qty\n回収・交換対象,200\n回収・交換対象,300\n通常,500\n",
        encoding="utf-8",
    )

    # Create 9 of 10 Gold Parquets first (with full downstream-required schemas)
    # -> preflight must report exact missing file + regeneration command
    pd.DataFrame(
        {
            "store_date_key": ["S01_2026-01-01"],
            "store_id": ["S01"],
            "store_name": ["Shibuya"],
            "date": ["2026-01-01"],
            "year_month": ["2026-01"],
            "sales_day_status": ["open"],
        }
    ).to_parquet(gold_dir / "dim_store_date.parquet", index=False)
    pd.DataFrame(
        {
            "store_date_key": ["S03_2026-09-20", "S01_2025-12-31", "S02_2026-09-20"],
            "store_id": ["S03", "S01", "S02"],
            "date": ["2026-09-20", "2025-12-31", "2026-09-20"],
            "sales_day_status": ["shortened", "shortened", "shortened"],
            "closure_id": ["CL0040", "CL0010", "CL0041"],
            "closure_type": ["短縮営業", "短縮営業", "短縮営業"],
            "closure_reason": ["大雨のため16時閉店", "大晦日17時閉店", "大雨のため16時閉店"],
            "expected_close_time": ["16:00", "17:00", "16:00"],
            "total_completed_orders": [10, 12, 8],
            "post_close_order_count": [4, 7, 0],
            "evening_energy_kwh": [10.0, 12.0, 9.0],
            "evening_energy_ratio": [0.2, 0.25, 0.18],
            "attendance_staff_count": [4, 5, 3],
            "late_shift_count": [2, 2, 0],
            "evidence_status": ["conflict_2v2", "conflict_2v2", "consistent"],
            "conflict_flag": [True, True, False],
        }
    ).to_parquet(gold_dir / "fact_store_daily_reconciliation.parquet", index=False)
    pd.DataFrame(
        {
            "daily_report_key": ["k1"],
            "store_id": ["S01"],
            "report_date": ["2026-01-01"],
            "report_status": ["submitted"],
            "audit_status": ["exact_match"],
            "breakdown_audit_status": ["exact_match"],
            "format_id": ["F1"],
            "sales_unit": ["JPY"],
            "tax_basis": ["incl"],
            "sales_jpy_normalized": [100000.0],
            "pos_order_count": [100],
            "pos_sales_incl_tax": [100000.0],
            "pos_sales_excl_tax": [90909.0],
            "pos_diff_jpy": [0.0],
            "sales_recommended_jpy": [100000.0],
            "customer_count": [95],
            "is_revision": [False],
            "is_duplicate_detected": [False],
        }
    ).to_parquet(gold_dir / "gold_daily_store_reports.parquet", index=False)
    pd.DataFrame(
        {
            "revision_key": ["r1"],
            "store_id": ["S01"],
            "report_date": ["2026-01-01"],
            "source_file": ["f1.xlsx"],
            "selected_flag": [True],
            "report_status": ["submitted"],
            "audit_status": ["exact_match"],
        }
    ).to_parquet(gold_dir / "gold_daily_report_revisions.parquet", index=False)
    pd.DataFrame(
        {
            "po_line_id": ["po1"],
            "po_number": ["PO-1"],
            "store_id": ["S01"],
            "order_date": ["2026-01-01"],
            "po_format_id": ["P1"],
            "quantity": [10.0],
            "unit_normalized": ["kg"],
        }
    ).to_parquet(gold_dir / "gold_purchase_order_lines.parquet", index=False)
    pd.DataFrame(
        {
            "event_id": ["e1"],
            "event_date": ["2026-01-01"],
            "event_name": ["purchase"],
            "session_id": ["s1"],
            "os_family": ["Android"],
            "app_version": ["5.4.0"],
        }
    ).to_parquet(gold_dir / "gold_app_events.parquet", index=False)
    pd.DataFrame(
        {
            "funnel_key": ["f1"],
            "event_date": ["2026-01-01"],
            "os_family": ["Android"],
            "app_version": ["5.4.0"],
            "payment_info_sessions": [10],
            "error_sessions": [2],
            "purchase_sessions": [8],
            "completed_payment_sessions": [8],
            "payment_completion_rate": [0.8],
            "add_payment_events": [10],
            "error_events": [2],
            "timeout_error_events": [1],
            "purchase_events": [8],
        }
    ).to_parquet(gold_dir / "gold_app_payment_funnel.parquet", index=False)
    pd.DataFrame(
        {
            "weather_obs_id": ["w1", "w2"],
            "jma_prec_no": [44, 44],
            "jma_block_no": [47662, 47662],
            "station_name": ["東京", "東京"],
            "obs_date": ["2026-01-01", "2026-01-02"],
            "precipitation_mm": [0.0, 5.0],
            "temp_mean_c": [10.0, 11.0],
            "temp_max_c": [15.0, 14.0],
            "temp_min_c": [5.0, 6.0],
            "sunshine_hours": [8.0, 2.0],
            "source_attribution": ["JMA", "JMA"],
        }
    ).to_parquet(gold_dir / "jma_daily_observations.parquet", index=False)
    pd.DataFrame(
        {
            "link_id": ["l1", "l2", "l3"],
            "inquiry_id": ["I1", "I2", "I3"],
            "entity_type": ["order", "lot", "store"],
            "entity_id": ["O1", "L1", "S01"],
            "extraction_method": ["regex", "regex", "regex"],
            "match_type": ["exact", "exact", "exact"],
            "match_confidence": [1.0, 1.0, 1.0],
            "was_missing_in_structured": [True, False, True],
        }
    ).to_parquet(gold_dir / "text_entity_link.parquet", index=False)

    with pytest.raises(FileNotFoundError, match="fact_weather_sales_residual.parquet"):
        validate_stage1_gold_parquets(gold_dir)

    # Add 10th Gold Parquet (weather residual) including NULL & tied residual_z edge cases
    pd.DataFrame(
        {
            "store_sales_date_id": ["a", "b", "c", "d", "e", "f"],
            "store_id": ["S02", "S01", "S03", "S04", "S05", "S06"],
            "store_name": ["n2", "n1", "n3", "n4", "n5", "n6"],
            "sales_date": [
                "2026-05-03",
                "2026-05-03",
                "2026-10-31",
                "2024-05-04",
                "2026-01-01",
                "2026-01-02",
            ],
            "area_type": ["urban"] * 6,
            "operating_status": ["open", "open", "open", "open", "closed", "open"],
            "is_holiday": [False] * 6,
            "is_weekend": [False] * 6,
            "actual_sales_jpy": [100000] * 6,
            "baseline_no_weather_jpy": [90000.0] * 6,
            "baseline_residual_jpy": [10000.0] * 6,
            "baseline_residual_z": [1.0] * 6,
            "predicted_sales_jpy": [90000.0] * 6,
            "residual_jpy": [80000.123, 50000.456, 10000.0, -60000.789, 999999.0, None],
            "residual_z": [6.5, 6.5, 1.1, -3.4, 99.0, None],
            "weather_effect_jpy": [0.0] * 6,
            "holiday_location_effect_jpy": [0.0] * 6,
            "precipitation_mm": [0.0] * 6,
            "is_heavy_rain": [False] * 6,
            "weather_missing_flag": [False] * 6,
        }
    ).to_parquet(gold_dir / "fact_weather_sales_residual.parquet", index=False)

    baseline = build_local_parity_baseline(gold_dir, raw_data_root=raw_root)
    for key in REQUIRED_BASELINE_KEYS:
        assert key in baseline
    assert baseline["orders_total_rows"] == 4
    assert baseline["orders_completed_rows"] == 3
    assert baseline["orders_completed_total_incl_tax_jpy"] == 6600.0
    assert baseline["orders_completed_total_excl_tax_jpy"] == 6000.0
    assert baseline["rain16_store_days"] == 2
    assert baseline["rain16_days_with_post_close_orders"] == 1
    assert baseline["rain16_post_close_order_sum"] == 4
    assert baseline["nye17_store_days"] == 1
    assert baseline["nye17_post_close_order_sum"] == 7
    assert baseline["cl0040_post_close_orders"] == 4
    assert baseline["rst02_recall_lots"] == 2
    assert baseline["rst02_recall_qty"] == 500
    assert baseline["text_entity_link_rows"] == 3
    assert baseline["jma_daily_observations_rows"] == 2
    assert baseline["weather_residual_rows"] == 6
    assert baseline["weather_residual_open_rows"] == 5
    # Tie-breaker: S01 before S02 when residual_z == 6.5; NULL residual_z excluded
    assert baseline["weather_residual_top_pos"][0]["store_id"] == "S01"
    assert baseline["weather_residual_top_pos"][1]["store_id"] == "S02"
    assert baseline["weather_residual_top_pos"][1]["residual_jpy"] == 80000.12
    assert baseline["weather_residual_top_neg"][0]["store_id"] == "S04"

    # Incomplete downstream schema must be rejected by preflight
    bad_daily = gold_dir / "gold_daily_store_reports.parquet"
    orig_daily_bytes = bad_daily.read_bytes()
    pd.DataFrame(
        {"daily_report_key": ["k1"], "store_id": ["S01"], "report_date": ["2026-01-01"]}
    ).to_parquet(bad_daily, index=False)
    with pytest.raises(ValueError, match="report_status"):
        validate_stage1_gold_parquets(gold_dir)
    bad_daily.write_bytes(orig_daily_bytes)

    # Without baseline JSON and auto_generate_baseline=False -> actionable error
    with pytest.raises(FileNotFoundError, match="--generate-baseline"):
        collect_stage1_upload_manifest(
            raw_data_root=raw_root,
            gold_dir=gold_dir,
            gold_300_path=gold_300,
            require_baseline=True,
            auto_generate_baseline=False,
        )

    # With auto_generate_baseline=True -> writes JSON & includes all 10 Parquets + JSON
    pairs = collect_stage1_upload_manifest(
        raw_data_root=raw_root,
        gold_dir=gold_dir,
        gold_300_path=gold_300,
        require_baseline=True,
        auto_generate_baseline=True,
    )
    remote_paths = {remote for _, remote in pairs}
    assert "Files/gold_parquet/local_parity_baseline.json" in remote_paths
    assert "Files/gold_parquet/jma_daily_observations.parquet" in remote_paths
    assert "Files/gold_parquet/fact_weather_sales_residual.parquet" in remote_paths
    assert (gold_dir / "local_parity_baseline.json").is_file()

    # Verify nb_01 notebook parses cleanly, guards missing baseline, rejects JSON null,
    # and matches local NULL/tie-breaking SQL semantics
    repo_root = Path(__file__).resolve().parents[1]
    nb01_src = (
        repo_root / "fabric" / "notebooks" / "nb_01_build_gold_a1.Notebook" / "notebook-content.py"
    ).read_text(encoding="utf-8")
    ast.parse(nb01_src)
    assert "baseline_path.is_file()" in nb01_src
    assert "isinstance(parsed_baseline, dict)" in nb01_src
    assert "skipped_missing_baseline" in nb01_src
    assert "residual_z IS NOT NULL" in nb01_src
    assert "ORDER BY residual_z DESC, store_id ASC, sales_date ASC" in nb01_src


def test_repro_workspace_switch_and_cicd_rest_uses_eval_model_by_default() -> None:
    import os
    from unittest import mock

    from fabric.cicd.deploy_with_fabric_cicd import deploy_via_rest
    from scripts.fabric.deploy_fabric_items import resolve_target_workspace_id

    assert (
        resolve_target_workspace_id({"FABRIC_WORKSPACE_ID": "ws-main"}, use_repro_workspace=False)
        == "ws-main"
    )
    assert (
        resolve_target_workspace_id(
            {"FABRIC_WORKSPACE_ID": "ws-main", "FABRIC_REPRO_WORKSPACE_ID": "ws-repro"},
            use_repro_workspace=True,
        )
        == "ws-repro"
    )
    with pytest.raises(ValueError, match="FABRIC_REPRO_WORKSPACE_ID"):
        resolve_target_workspace_id({"FABRIC_WORKSPACE_ID": "ws-main"}, use_repro_workspace=True)

    repo_root = Path(__file__).resolve().parents[1]
    seen_sm_dirs: list[tuple[str, str, str | None]] = []
    seen_da_env_ws: list[str | None] = []

    def fake_deploy_sm(
        _client: Any,
        ws_id: str,
        sm_dir: Path,
        *,
        placeholders: dict[str, str],
        display_name_override: str | None = None,
        allow_downgrade: bool = False,
    ) -> dict[str, Any]:
        seen_sm_dirs.append((ws_id, sm_dir.name, display_name_override))
        return {"displayName": display_name_override or sm_dir.name}

    def fake_deploy_da(_da_dir: Path) -> dict[str, Any]:
        seen_da_env_ws.append(os.environ.get("FABRIC_WORKSPACE_ID"))
        return {"da_contoso_a0": {"status": "PUBLISHED"}}

    prev_env = os.environ.get("FABRIC_WORKSPACE_ID")
    with (
        mock.patch(
            "fabric.cicd.deploy_with_fabric_cicd.load_fabric_env",
            return_value={
                "FABRIC_WORKSPACE_ID": "ws-main",
                "FABRIC_REPRO_WORKSPACE_ID": "ws-repro",
                "FABRIC_LAKEHOUSE_ID": "lh-repro",
            },
        ),
        mock.patch("fabric.cicd.deploy_with_fabric_cicd.FabricClient"),
        mock.patch(
            "fabric.cicd.deploy_with_fabric_cicd.build_runtime_placeholders",
            return_value={"WORKSPACE_ID": "ws-repro"},
        ),
        mock.patch(
            "fabric.cicd.deploy_with_fabric_cicd.deploy_notebook",
            side_effect=lambda _c, _w, d, placeholders: {"displayName": d.stem},
        ),
        mock.patch(
            "fabric.cicd.deploy_with_fabric_cicd.deploy_semantic_model",
            side_effect=fake_deploy_sm,
        ),
        mock.patch(
            "fabric.cicd.deploy_with_fabric_cicd.deploy_ontology",
            side_effect=lambda _c, _w, d, placeholders: {"displayName": d.stem},
        ),
        mock.patch(
            "fabric.cicd.deploy_with_fabric_cicd.deploy_all_data_agents",
            side_effect=fake_deploy_da,
        ),
    ):
        res = deploy_via_rest(repo_root / "fabric", use_repro_workspace=True, sm_variant="eval")

    assert seen_sm_dirs == [
        ("ws-repro", "sm_contoso_coffee_eval.SemanticModel", "sm_contoso_coffee")
    ]
    assert seen_da_env_ws == ["ws-repro"]
    assert res["SemanticModel"] == ["sm_contoso_coffee"]
    assert os.environ.get("FABRIC_WORKSPACE_ID") == prev_env


def test_downgrade_guard_live_report_check_cicd_staging_and_baseline_upload(
    tmp_path: Path,
) -> None:
    from fabric.cicd.deploy_with_fabric_cicd import stage_fabric_cicd_directory
    from scripts.fabric.deploy_fabric_items import EVAL_SEMANTIC_MODEL_DIR, deploy_semantic_model
    from scripts.fabric.deploy_pbi_report import verify_live_report_semantic_model
    from scripts.fabric.upload_to_onelake import upload_file_list

    repo_root = Path(__file__).resolve().parents[1]
    sm_eval_abs = repo_root / EVAL_SEMANTIC_MODEL_DIR

    # 1. Downgrade guard blocks overwriting live 17-table report SM unless allow_downgrade=True
    class _ReportLiveClient:
        def __init__(self) -> None:
            self.created_or_updated = 0

        def find_item(self, ws_id: str, name: str, item_type: str) -> dict[str, Any] | None:
            return {"id": "sm-live-1", "displayName": name}

        def get_item_definition(self, ws_id: str, item_id: str) -> dict[str, Any]:
            return {
                "definition": {
                    "parts": [
                        {"path": "definition/tables/fact_axis_a_eval_results.tmdl"},
                    ]
                }
            }

        def create_or_update_item(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            self.created_or_updated += 1
            return {"id": "sm-live-1", "displayName": "sm_contoso_coffee"}

    live_client = _ReportLiveClient()
    with pytest.raises(RuntimeError, match="Refusing to downgrade"):
        deploy_semantic_model(
            live_client,  # type: ignore[arg-type]
            "ws-1",
            sm_eval_abs,
            placeholders={"SQL_ENDPOINT_SERVER": "s", "SQL_ENDPOINT_ID": "i"},
            display_name_override="sm_contoso_coffee",
            allow_downgrade=False,
        )
    assert live_client.created_or_updated == 0

    deploy_semantic_model(
        live_client,  # type: ignore[arg-type]
        "ws-1",
        sm_eval_abs,
        placeholders={"SQL_ENDPOINT_SERVER": "s", "SQL_ENDPOINT_ID": "i"},
        display_name_override="sm_contoso_coffee",
        allow_downgrade=True,
    )
    assert live_client.created_or_updated == 1

    # 2. Live report SM guard rejects deployed 16-table eval model before PBIR bind
    class _EvalOnlyLiveClient:
        def get_item_definition(self, ws_id: str, item_id: str) -> dict[str, Any]:
            return {"definition": {"parts": [{"path": "definition/tables/dim_store.tmdl"}]}}

    with pytest.raises(RuntimeError, match="fact_axis_a_eval_results"):
        verify_live_report_semantic_model(
            _EvalOnlyLiveClient(),  # type: ignore[arg-type]
            "ws-1",
            "sm-eval-id",
        )

    # 3. fabric-cicd staging isolates exactly one SM variant under sm_contoso_coffee
    with stage_fabric_cicd_directory(repo_root / "fabric", sm_variant="eval") as staged_eval:
        sm_dirs = list((staged_eval / "semantic_models").glob("*.SemanticModel"))
        assert [d.name for d in sm_dirs] == ["sm_contoso_coffee.SemanticModel"]
        staged_plat = json.loads((sm_dirs[0] / ".platform").read_text(encoding="utf-8"))
        assert staged_plat["metadata"]["displayName"] == "sm_contoso_coffee"
        assert not (
            sm_dirs[0] / "definition" / "tables" / "fact_axis_a_eval_results.tmdl"
        ).exists()
        assert not (staged_eval / "reports").exists()

    with stage_fabric_cicd_directory(
        repo_root / "fabric", sm_variant="report", include_report=True
    ) as staged_rep:
        sm_dirs = list((staged_rep / "semantic_models").glob("*.SemanticModel"))
        assert [d.name for d in sm_dirs] == ["sm_contoso_coffee.SemanticModel"]
        assert (sm_dirs[0] / "definition" / "tables" / "fact_axis_a_eval_results.tmdl").is_file()
        assert (staged_rep / "reports").is_dir()

    # 4. upload_file_list always re-uploads local_parity_baseline.json even on same size,
    #    and require_md5_for_skip=True re-uploads when remote lacks Content-MD5
    f_base = tmp_path / "local_parity_baseline.json"
    f_base.write_bytes(b"0123456789")
    f_static = tmp_path / "static.csv"
    f_static.write_bytes(b"0123456789")

    def same_size_no_md5_opener(req: Any, timeout: int = 120) -> _FakeHTTPResponse:
        if req.get_method() == "HEAD":
            return _FakeHTTPResponse(b"", status=200, headers={"Content-Length": "10"})
        return _FakeHTTPResponse(b"", status=200)

    strict_res = upload_file_to_onelake(
        f_static,
        workspace_id="ws-1",
        lakehouse_id="lh-1",
        remote_rel_path="Files/raw/static.csv",
        token="tok",
        skip_if_same_size=True,
        require_md5_for_skip=True,
        opener=same_size_no_md5_opener,
    )
    assert strict_res["status"] == "uploaded"

    batch = upload_file_list(
        [
            (f_base, "Files/gold_parquet/local_parity_baseline.json"),
            (f_static, "Files/raw/static.csv"),
        ],
        workspace_id="ws-1",
        lakehouse_id="lh-1",
        token_provider=lambda _r: "tok",
        skip_if_same_size=True,
        max_workers=1,
        opener=same_size_no_md5_opener,
    )
    by_path = {d["remote_path"]: d["status"] for d in batch["details"]}
    assert by_path["Files/gold_parquet/local_parity_baseline.json"] == "uploaded"
    assert by_path["Files/raw/static.csv"] == "skipped"
