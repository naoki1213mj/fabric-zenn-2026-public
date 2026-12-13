"""Zero-dependency MCP Streamable HTTP client for published Microsoft Fabric Data Agents.

Implements the official MCP protocol flow documented in Microsoft Learn:
  https://learn.microsoft.com/en-us/fabric/data-science/data-agent-mcp-server
  Endpoint: https://api.fabric.microsoft.com/v1/mcp/workspaces/{workspaceId}/dataagents/{dataAgentId}/agent
  Auth: Bearer token for https://api.fabric.microsoft.com
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from scripts.fabric import FABRIC_API_RESOURCE, get_az_access_token, load_fabric_env

MCP_PROTOCOL_VERSION = "2025-03-26"


def build_data_agent_mcp_url(workspace_id: str, data_agent_id: str) -> str:
    """Build the official Fabric Data Agent MCP server URL."""
    return (
        f"https://api.fabric.microsoft.com/v1/mcp/workspaces/{workspace_id}"
        f"/dataagents/{data_agent_id}/agent"
    )


def parse_mcp_http_response(content_type: str, body: bytes) -> list[dict[str, Any]]:
    """Parse either JSON or SSE (`text/event-stream`) MCP Streamable HTTP responses."""
    text = body.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    if "text/event-stream" in content_type.lower() or text.startswith(("event:", "data:")):
        messages: list[dict[str, Any]] = []
        data_lines: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.rstrip("\r")
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            elif line == "" and data_lines:
                payload_str = "\n".join(data_lines).strip()
                data_lines = []
                if payload_str and payload_str != "[DONE]":
                    messages.append(json.loads(payload_str))
        if data_lines:
            payload_str = "\n".join(data_lines).strip()
            if payload_str and payload_str != "[DONE]":
                messages.append(json.loads(payload_str))
        return messages
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def extract_tool_text(call_result: dict[str, Any]) -> str:
    """Extract concatenated text content from an MCP tools/call JSON-RPC result."""
    result = call_result.get("result", call_result)
    if isinstance(result, dict):
        content = result.get("content")
        text_out = ""
        if isinstance(content, list):
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            text_out = "\n".join(parts).strip()
        elif "text" in result:
            text_out = str(result["text"]).strip()
        if result.get("isError") is True:
            raise RuntimeError(f"MCP tool returned isError=true: {text_out or result}")
        if text_out:
            return text_out
    return json.dumps(call_result, ensure_ascii=False)


class DataAgentMCPClient:
    """Minimal JSON-RPC 2.0 client over Streamable HTTP for Fabric Data Agent MCP."""

    def __init__(
        self,
        workspace_id: str,
        data_agent_id: str,
        *,
        token_provider: Callable[[str], str] = get_az_access_token,
        opener: Callable[..., Any] = urllib.request.urlopen,
        timeout: int = 180,
    ) -> None:
        self.mcp_url = build_data_agent_mcp_url(workspace_id, data_agent_id)
        self._token_provider = token_provider
        self._opener = opener
        self._timeout = timeout
        self._session_id: str | None = None
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _post_rpc(
        self, payload: dict[str, Any], *, allow_session_reset: bool = True
    ) -> list[dict[str, Any]]:
        headers = {
            "Authorization": f"Bearer {self._token_provider(FABRIC_API_RESOURCE)}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.mcp_url, data=data, headers=headers, method="POST")
        try:
            with self._opener(req, timeout=self._timeout) as resp:
                raw_headers = getattr(resp, "headers", {}) or {}
                for k, v in raw_headers.items():
                    if str(k).lower() == "mcp-session-id":
                        self._session_id = str(v)
                content_type = ""
                for k, v in raw_headers.items():
                    if str(k).lower() == "content-type":
                        content_type = str(v)
                body = resp.read()
                return parse_mcp_http_response(content_type, body)
        except urllib.error.HTTPError as exc:
            if (
                exc.code in {404, 410}
                and self._session_id is not None
                and allow_session_reset
                and payload.get("method") != "initialize"
            ):
                self._session_id = None
                self.initialize()
                return self._post_rpc(payload, allow_session_reset=False)
            err = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            raise RuntimeError(f"MCP HTTP {exc.code}: {err[:600]}") from exc

    def _find_rpc_response(
        self, messages: list[dict[str, Any]], expected_id: int
    ) -> dict[str, Any]:
        for msg in messages:
            if msg.get("id") == expected_id:
                if "error" in msg:
                    raise RuntimeError(f"MCP JSON-RPC error: {msg['error']}")
                return msg
        raise RuntimeError(
            f"MCP response missing expected JSON-RPC id={expected_id} "
            f"(received ids={[m.get('id') for m in messages]})"
        )

    def initialize(self) -> dict[str, Any]:
        req_id = self._next_id()
        msgs = self._post_rpc(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "fabric-zenn-2026-eval", "version": "0.1.0"},
                },
            }
        )
        init_res = self._find_rpc_response(msgs, req_id)
        # Send initialized notification (best-effort; 202/empty response expected)
        with contextlib.suppress(RuntimeError):
            self._post_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return init_res

    def list_tools(self) -> list[dict[str, Any]]:
        req_id = self._next_id()
        msgs = self._post_rpc({"jsonrpc": "2.0", "id": req_id, "method": "tools/list"})
        res = self._find_rpc_response(msgs, req_id)
        return list(res.get("result", {}).get("tools", []))

    def ask(self, question: str) -> dict[str, Any]:
        """Run initialize -> tools/list -> tools/call and return answer text and latency."""
        t0 = time.monotonic()
        self.initialize()
        tools = self.list_tools()
        if not tools:
            raise RuntimeError("Data Agent MCP server returned 0 tools.")
        tool = tools[0]
        tool_name = str(tool["name"])
        props = tool.get("inputSchema", {}).get("properties", {})
        arg_name = next(iter(props.keys()), "userQuestion")

        req_id = self._next_id()
        msgs = self._post_rpc(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": {arg_name: question}},
            }
        )
        call_res = self._find_rpc_response(msgs, req_id)
        return {
            "tool_name": tool_name,
            "arg_name": arg_name,
            "answer": extract_tool_text(call_res),
            "elapsed_sec": round(time.monotonic() - t0, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Query a published Fabric Data Agent via MCP.")
    parser.add_argument("--data-agent-id", required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()

    env = load_fabric_env()
    client = DataAgentMCPClient(env["FABRIC_WORKSPACE_ID"], args.data_agent_id)
    res = client.ask(args.question)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
