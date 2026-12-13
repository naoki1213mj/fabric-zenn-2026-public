"""Safe Microsoft Fabric Capacity lifecycle controls (status, temporary scale, pause, resume).

By policy, resource deletion is intentionally NOT implemented.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from scripts.fabric import ARM_API_RESOURCE, get_az_access_token, load_fabric_env

ARM_API_VERSION = "2023-11-01"
ALLOWED_SKUS = frozenset({"F2", "F4", "F8"})


def build_capacity_arm_url(
    subscription_id: str,
    resource_group: str,
    capacity_name: str,
    *,
    action: str | None = None,
) -> str:
    """Build the Azure Resource Manager URL for a Microsoft Fabric capacity."""
    base = (
        f"https://management.azure.com/subscriptions/{subscription_id}"
        f"/resourceGroups/{resource_group}"
        f"/providers/Microsoft.Fabric/capacities/{capacity_name}"
    )
    if action:
        return f"{base}/{action}?api-version={ARM_API_VERSION}"
    return f"{base}?api-version={ARM_API_VERSION}"


def _arm_request(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    token_provider: Callable[[str], str] = get_az_access_token,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token_provider(ARM_API_RESOURCE)}"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with opener(req, timeout=60) as resp:
        body = resp.read()
        if not body:
            return {"status_code": int(getattr(resp, "status", 200))}
        return json.loads(body.decode("utf-8"))


def _extract_coords(env: Mapping[str, str]) -> tuple[str, str, str]:
    try:
        return (
            env["AZURE_SUBSCRIPTION_ID"],
            env["AZURE_RESOURCE_GROUP"],
            env["FABRIC_CAPACITY_NAME"],
        )
    except KeyError as exc:
        raise KeyError(
            "Missing required capacity env vars: AZURE_SUBSCRIPTION_ID, "
            "AZURE_RESOURCE_GROUP, FABRIC_CAPACITY_NAME"
        ) from exc


def get_capacity_status(
    env: Mapping[str, str],
    *,
    token_provider: Callable[[str], str] = get_az_access_token,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Return redacted Fabric capacity state (SKU, state, provisioningState, location)."""
    sub, rg, cap = _extract_coords(env)
    url = build_capacity_arm_url(sub, rg, cap)
    data = _arm_request("GET", url, token_provider=token_provider, opener=opener)
    props = data.get("properties", {})
    return {
        "sku": data.get("sku", {}).get("name"),
        "state": props.get("state"),
        "provisioningState": props.get("provisioningState"),
        "location": data.get("location"),
    }


def _wait_for_state(
    env: Mapping[str, str],
    *,
    target_state: str | None = None,
    target_sku: str | None = None,
    timeout_sec: int = 300,
    token_provider: Callable[[str], str] = get_az_access_token,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    while True:
        status = get_capacity_status(env, token_provider=token_provider, opener=opener)
        state_ok = target_state is None or status.get("state") == target_state
        sku_ok = target_sku is None or status.get("sku") == target_sku
        prov_ok = status.get("provisioningState") in {None, "Succeeded"}
        if state_ok and sku_ok and prov_ok:
            return status
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Capacity did not reach target state/sku; last={status}")
        sleep_fn(5.0)


def scale_capacity(
    env: Mapping[str, str],
    *,
    sku: str,
    token_provider: Callable[[str], str] = get_az_access_token,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Temporarily scale Fabric capacity within approved safe ceiling (F2/F4/F8)."""
    if sku not in ALLOWED_SKUS:
        raise ValueError(f"Unsupported SKU {sku!r}; allowed: {sorted(ALLOWED_SKUS)}")
    sub, rg, cap = _extract_coords(env)
    url = build_capacity_arm_url(sub, rg, cap)
    _arm_request(
        "PATCH",
        url,
        payload={"sku": {"name": sku, "tier": "Fabric"}},
        token_provider=token_provider,
        opener=opener,
    )
    return _wait_for_state(
        env,
        target_sku=sku,
        token_provider=token_provider,
        opener=opener,
        sleep_fn=sleep_fn,
    )


def pause_capacity(
    env: Mapping[str, str],
    *,
    token_provider: Callable[[str], str] = get_az_access_token,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Pause (suspend) the Fabric capacity to stop compute billing without deletion."""
    current = get_capacity_status(env, token_provider=token_provider, opener=opener)
    if current.get("state") == "Paused":
        return current
    sub, rg, cap = _extract_coords(env)
    url = build_capacity_arm_url(sub, rg, cap, action="suspend")
    _arm_request("POST", url, token_provider=token_provider, opener=opener)
    return _wait_for_state(
        env,
        target_state="Paused",
        token_provider=token_provider,
        opener=opener,
        sleep_fn=sleep_fn,
    )


def resume_capacity(
    env: Mapping[str, str],
    *,
    token_provider: Callable[[str], str] = get_az_access_token,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Resume a paused Fabric capacity."""
    current = get_capacity_status(env, token_provider=token_provider, opener=opener)
    if current.get("state") == "Active":
        return current
    sub, rg, cap = _extract_coords(env)
    url = build_capacity_arm_url(sub, rg, cap, action="resume")
    _arm_request("POST", url, token_provider=token_provider, opener=opener)
    return _wait_for_state(
        env,
        target_state="Active",
        token_provider=token_provider,
        opener=opener,
        sleep_fn=sleep_fn,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe Fabric Capacity operations (no delete).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("pause")
    sub.add_parser("resume")
    p_scale = sub.add_parser("scale")
    p_scale.add_argument("--sku", required=True, choices=sorted(ALLOWED_SKUS))
    args = parser.parse_args()

    env = load_fabric_env()
    if args.cmd == "status":
        res = get_capacity_status(env)
    elif args.cmd == "pause":
        res = pause_capacity(env)
    elif args.cmd == "resume":
        res = resume_capacity(env)
    else:
        res = scale_capacity(env, sku=args.sku)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
