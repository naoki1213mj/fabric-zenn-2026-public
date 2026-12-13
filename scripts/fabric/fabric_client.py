"""Zero-dependency Microsoft Fabric & Power BI REST API client.

Supports:
- Fabric Items CRUD, getDefinition / updateDefinition (InlineBase64), LRO polling
- Fabric Notebook on-demand job execution and exitValue retrieval
- Power BI Semantic Model refresh and Execute Queries (DAX) verification
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from scripts.fabric import (
    FABRIC_API_RESOURCE,
    POWERBI_API_RESOURCE,
    get_az_access_token,
)

FABRIC_API_BASE = "https://api.fabric.microsoft.com/v1"
POWERBI_API_BASE = "https://api.powerbi.com/v1.0/myorg"

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def inject_placeholders(content: str, mapping: Mapping[str, str]) -> str:
    """Replace ``{{KEY}}`` placeholders in memory without modifying source files."""
    rendered = content
    for key, value in mapping.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def encode_definition_parts(files: Mapping[str, str | bytes]) -> list[dict[str, str]]:
    """Convert path -> text/bytes mapping into Fabric InlineBase64 definition parts."""
    parts: list[dict[str, str]] = []
    for rel_path, content in sorted(files.items()):
        raw = content.encode("utf-8") if isinstance(content, str) else content
        parts.append(
            {
                "path": rel_path.replace("\\", "/"),
                "payload": base64.b64encode(raw).decode("ascii"),
                "payloadType": "InlineBase64",
            }
        )
    return parts


def load_directory_parts(
    directory: Path,
    *,
    placeholders: Mapping[str, str] | None = None,
    include_platform: bool = True,
) -> list[dict[str, str]]:
    """Read an item definition directory into InlineBase64 parts with optional substitution."""
    files: dict[str, str | bytes] = {}
    root = Path(directory)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if not include_platform and rel == ".platform":
            continue
        text = path.read_text(encoding="utf-8")
        if placeholders:
            text = inject_placeholders(text, placeholders)
        files[rel] = text
    return encode_definition_parts(files)


def _redact_text(text: str) -> str:
    """Redact GUIDs and Azure/Fabric hostnames from exception text before logging."""
    import re

    redacted = re.sub(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "<REDACTED_GUID>",
        text,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(
        r"https://[a-z0-9.-]+\.(?:openai\.azure\.com|services\.ai\.azure\.com|"
        r"datawarehouse\.fabric\.microsoft\.com)",
        "https://<REDACTED_HOST>",
        redacted,
        flags=re.IGNORECASE,
    )
    return redacted


def _header_get(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val)
        lower_target = name.lower()
        for k, v in headers.items():
            if str(k).lower() == lower_target:
                return str(v)
    return None


class FabricClient:
    """Lightweight REST client for Microsoft Fabric and Power BI APIs."""

    def __init__(
        self,
        *,
        token_provider: Callable[[str], str] = get_az_access_token,
        opener: Callable[..., Any] = urllib.request.urlopen,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._token_provider = token_provider
        self._opener = opener
        self._sleep = sleep_fn

    def _raw_request(
        self,
        method: str,
        url: str,
        *,
        payload: Any | None = None,
        resource: str = FABRIC_API_RESOURCE,
        timeout: int = 120,
        max_retries: int = 4,
    ) -> tuple[int, dict[str, str], bytes]:
        data: bytes | None = None
        headers = {"Authorization": f"Bearer {self._token_provider(resource)}"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with self._opener(req, timeout=timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    raw_headers = getattr(resp, "headers", {}) or {}
                    hdrs = {str(k): str(v) for k, v in raw_headers.items()}
                    return status, hdrs, resp.read()
            except urllib.error.HTTPError as exc:
                last_exc = exc
                err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
                if exc.code in _RETRYABLE_STATUS and attempt < max_retries - 1:
                    retry_after_raw = _header_get(exc.headers, "Retry-After")
                    delay = float(retry_after_raw) if retry_after_raw else float(2**attempt)
                    self._sleep(min(delay, 30.0))
                    continue
                raise RuntimeError(
                    f"HTTP {exc.code} {method} {_redact_text(url)}: {_redact_text(err_body[:600])}"
                ) from exc
            except urllib.error.URLError as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    self._sleep(float(2**attempt))
                    continue
                raise RuntimeError(
                    f"URL error {method} {_redact_text(url)}: {_redact_text(str(exc))}"
                ) from exc
        raise RuntimeError(f"Request failed after retries: {last_exc}")

    def poll_operation(
        self,
        operation_url: str,
        *,
        resource: str = FABRIC_API_RESOURCE,
        timeout_sec: int = 600,
    ) -> dict[str, Any]:
        """Poll a Fabric 202 Long-Running Operation URL until terminal status."""
        deadline = time.monotonic() + timeout_sec
        while True:
            status, headers, body = self._raw_request("GET", operation_url, resource=resource)
            parsed = json.loads(body.decode("utf-8")) if body else {}
            op_status = str(parsed.get("status", "")).lower()
            if status == 200 and op_status in {"succeeded", "completed"}:
                result_url = operation_url.rstrip("/") + "/result"
                try:
                    _, _, res_body = self._raw_request(
                        "GET", result_url, resource=resource, max_retries=1
                    )
                    if res_body:
                        return json.loads(res_body.decode("utf-8"))
                except RuntimeError:
                    pass
                return parsed
            if op_status in {"failed", "cancelled", "canceled"}:
                raise RuntimeError(f"Fabric operation failed ({operation_url}): {parsed}")
            if status == 200 and not op_status:
                return parsed
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out polling Fabric operation: {operation_url}")
            retry_after_raw = _header_get(headers, "Retry-After")
            delay = float(retry_after_raw) if retry_after_raw else 3.0
            self._sleep(max(0.0, min(delay, 15.0)))

    def request_json(
        self,
        method: str,
        path_or_url: str,
        *,
        payload: Any | None = None,
        base_url: str = FABRIC_API_BASE,
        resource: str = FABRIC_API_RESOURCE,
        poll_lro: bool = True,
        timeout: int = 120,
    ) -> dict[str, Any]:
        """Send an authenticated JSON request and optionally poll Fabric 202 LROs."""
        url = (
            path_or_url
            if path_or_url.startswith("https://")
            else f"{base_url.rstrip('/')}/{path_or_url.lstrip('/')}"
        )
        status, headers, body = self._raw_request(
            method, url, payload=payload, resource=resource, timeout=timeout
        )
        if status == 202 and poll_lro:
            location = _header_get(headers, "Location")
            if location:
                retry_raw = _header_get(headers, "Retry-After")
                if retry_raw:
                    self._sleep(max(0.0, min(float(retry_raw), 10.0)))
                return self.poll_operation(location, resource=resource)
            op_id = _header_get(headers, "x-ms-operation-id")
            if op_id:
                return self.poll_operation(
                    f"{FABRIC_API_BASE}/operations/{op_id}", resource=resource
                )
        if not body:
            return {"status_code": status, "headers": headers}
        return json.loads(body.decode("utf-8"))

    def list_items(self, workspace_id: str, item_type: str | None = None) -> list[dict[str, Any]]:
        query = f"?type={urllib.parse.quote(item_type)}" if item_type else ""
        items: list[dict[str, Any]] = []
        url = f"/workspaces/{workspace_id}/items{query}"
        while True:
            resp = self.request_json("GET", url)
            items.extend(resp.get("value", []))
            cont = resp.get("continuationUri")
            if not cont:
                break
            url = cont
        return items

    def find_item(
        self, workspace_id: str, display_name: str, item_type: str
    ) -> dict[str, Any] | None:
        for item in self.list_items(workspace_id, item_type=item_type):
            if item.get("displayName") == display_name:
                return item
        return None

    def get_lakehouse(self, workspace_id: str, lakehouse_id: str) -> dict[str, Any]:
        return self.request_json("GET", f"/workspaces/{workspace_id}/lakehouses/{lakehouse_id}")

    def sync_sql_endpoint_metadata(
        self,
        workspace_id: str,
        lakehouse_id: str,
        *,
        timeout_minutes: int = 5,
    ) -> dict[str, Any]:
        """Refresh the Lakehouse SQL analytics endpoint metadata and verify all tables succeed."""
        lh = self.get_lakehouse(workspace_id, lakehouse_id)
        sql_ep_id = str(lh.get("properties", {}).get("sqlEndpointProperties", {}).get("id", ""))
        if not sql_ep_id:
            raise RuntimeError("Lakehouse has no sqlEndpointProperties.id")
        res = self.request_json(
            "POST",
            f"/workspaces/{workspace_id}/sqlEndpoints/{sql_ep_id}/refreshMetadata",
            payload={
                "recreateTables": False,
                "timeout": {"timeUnit": "Minutes", "value": timeout_minutes},
            },
        )
        failed_tables = [
            f"{t.get('tableName')}: {t.get('error') or t.get('status')}"
            for t in res.get("value", [])
            if str(t.get("status", "")).lower() in {"failure", "failed"} or t.get("error")
        ]
        if failed_tables:
            raise RuntimeError(
                f"SQL endpoint metadata sync failed for {len(failed_tables)} table(s): "
                + "; ".join(failed_tables[:5])
            )
        return res

    def get_item_definition(
        self, workspace_id: str, item_id: str, *, format_param: str | None = None
    ) -> dict[str, Any]:
        q = f"?format={urllib.parse.quote(format_param)}" if format_param else ""
        return self.request_json(
            "POST", f"/workspaces/{workspace_id}/items/{item_id}/getDefinition{q}"
        )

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
        """Idempotently create or update a Fabric item and its definition parts."""
        definition: dict[str, Any] | None = None
        if parts is not None:
            definition = {"parts": parts}
            if definition_format:
                definition["format"] = definition_format

        existing = self.find_item(workspace_id, display_name, item_type)
        if existing is None:
            body: dict[str, Any] = {"displayName": display_name, "type": item_type}
            if description:
                body["description"] = description
            if definition is not None:
                body["definition"] = definition
            created = self.request_json("POST", f"/workspaces/{workspace_id}/items", payload=body)
            item_id = created.get("id")
            if not item_id:
                refreshed = self.find_item(workspace_id, display_name, item_type)
                if refreshed is None:
                    raise RuntimeError(
                        f"Item {display_name!r} ({item_type}) not found after create: {created}"
                    )
                return refreshed
            return created

        item_id = str(existing["id"])
        if definition is not None:
            meta_q = "?updateMetadata=True" if update_metadata else ""
            self.request_json(
                "POST",
                f"/workspaces/{workspace_id}/items/{item_id}/updateDefinition{meta_q}",
                payload={"definition": definition},
            )
        return existing

    def run_notebook(
        self,
        workspace_id: str,
        notebook_id: str,
        *,
        parameters: Mapping[str, Mapping[str, Any]] | None = None,
        default_lakehouse_id: str | None = None,
        default_lakehouse_name: str | None = None,
        timeout_sec: int = 1800,
        poll_interval_sec: float = 10.0,
    ) -> dict[str, Any]:
        """Run a Fabric Notebook on demand and poll until Completed/Failed."""
        exec_data: dict[str, Any] = {}
        if parameters:
            exec_data["parameters"] = dict(parameters)
        if default_lakehouse_id and default_lakehouse_name:
            exec_data["configuration"] = {
                "defaultLakehouse": {
                    "id": default_lakehouse_id,
                    "name": default_lakehouse_name,
                    "workspaceId": workspace_id,
                }
            }
        payload = {"executionData": exec_data} if exec_data else {}
        url = (
            f"{FABRIC_API_BASE}/workspaces/{workspace_id}/items/{notebook_id}"
            "/jobs/instances?jobType=RunNotebook"
        )
        status, headers, body = self._raw_request("POST", url, payload=payload)
        if status not in {200, 202}:
            raise RuntimeError(f"Unexpected status {status} starting notebook: {body!r}")
        location = _header_get(headers, "Location")
        if not location:
            raise RuntimeError(f"Notebook run did not return Location header: {headers}")

        poll_url = (
            location
            if "beta=" in location
            else (f"{location}&beta=true" if "?" in location else f"{location}?beta=true")
        )
        deadline = time.monotonic() + timeout_sec
        while True:
            _, _, poll_body = self._raw_request("GET", poll_url)
            job = json.loads(poll_body.decode("utf-8")) if poll_body else {}
            job_status = str(job.get("status", ""))
            if job_status in {"Completed", "Failed", "Cancelled", "Deduped"}:
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Notebook {notebook_id} timed out after {timeout_sec}s; last={job}"
                )
            self._sleep(poll_interval_sec)

    def refresh_semantic_model(
        self,
        workspace_id: str,
        dataset_id: str,
        *,
        timeout_sec: int = 600,
        poll_interval_sec: float = 5.0,
    ) -> dict[str, Any]:
        """Trigger a Direct Lake semantic model refresh and correlate its exact requestId."""
        url = f"{POWERBI_API_BASE}/groups/{workspace_id}/datasets/{dataset_id}/refreshes"
        post_res = self.request_json(
            "POST",
            url,
            payload={"type": "Full"},
            resource=POWERBI_API_RESOURCE,
            poll_lro=False,
        )
        post_headers = post_res.get("headers", {}) if isinstance(post_res, dict) else {}
        request_id = _header_get(post_headers, "x-ms-request-id") or _header_get(
            post_headers, "RequestId"
        )
        deadline = time.monotonic() + timeout_sec
        while True:
            if request_id:
                try:
                    entry = self.request_json(
                        "GET",
                        f"{url}/{request_id}",
                        resource=POWERBI_API_RESOURCE,
                        poll_lro=False,
                    )
                    st = str(entry.get("status", ""))
                    if st in {"Completed", "Failed", "Disabled", "Cancelled"}:
                        return entry
                except RuntimeError:
                    # Fallback to matching requestId inside history list
                    hist = self.request_json(
                        "GET",
                        f"{url}?$top=10",
                        resource=POWERBI_API_RESOURCE,
                        poll_lro=False,
                    )
                    for item in hist.get("value", []):
                        if str(item.get("requestId", "")).lower() == request_id.lower():
                            st = str(item.get("status", ""))
                            if st in {"Completed", "Failed", "Disabled", "Cancelled"}:
                                return item
            else:
                hist = self.request_json(
                    "GET",
                    f"{url}?$top=1",
                    resource=POWERBI_API_RESOURCE,
                    poll_lro=False,
                )
                entries = hist.get("value", [])
                if entries:
                    latest = entries[0]
                    st = str(latest.get("status", ""))
                    if st in {"Completed", "Failed", "Disabled", "Cancelled"}:
                        return latest
            if time.monotonic() >= deadline:
                raise TimeoutError("Semantic model refresh timed out")
            self._sleep(poll_interval_sec)

    def execute_dax(
        self,
        workspace_id: str,
        dataset_id: str,
        dax_query: str,
    ) -> list[dict[str, Any]]:
        """Run a DAX query via Power BI Execute Queries REST API and reject any query errors."""
        url = f"{POWERBI_API_BASE}/groups/{workspace_id}/datasets/{dataset_id}/executeQueries"
        resp = self.request_json(
            "POST",
            url,
            payload={
                "queries": [{"query": dax_query}],
                "serializerSettings": {"includeNulls": True},
            },
            resource=POWERBI_API_RESOURCE,
            poll_lro=False,
        )
        if resp.get("error"):
            raise RuntimeError(f"DAX executeQueries failed: {_redact_text(str(resp['error']))}")
        results = resp.get("results", [])
        if not results:
            return []
        for res_entry in results:
            if res_entry.get("error"):
                raise RuntimeError(
                    f"DAX query result error: {_redact_text(str(res_entry['error']))}"
                )
        tables = results[0].get("tables", [])
        if not tables:
            return []
        return list(tables[0].get("rows", []))
