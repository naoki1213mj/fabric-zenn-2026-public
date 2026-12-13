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
