"""Shared helpers for Phase 1B Microsoft Fabric deployment and verification scripts.

Reads local environment configuration from `.env` (including read-only lookup of
the main repository `.env` when running inside a git worktree) without copying
or logging secret values.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

FABRIC_API_RESOURCE = "https://api.fabric.microsoft.com"
POWERBI_API_RESOURCE = "https://analysis.windows.net/powerbi/api"
STORAGE_API_RESOURCE = "https://storage.azure.com"
ARM_API_RESOURCE = "https://management.azure.com"

_TOKEN_CACHE: dict[str, tuple[float, str]] = {}
_TOKEN_TTL_SEC = 600.0
_SAFE_RESOURCE_URI_RE = re.compile(r"^https://[A-Za-z0-9.-]+(?:/[A-Za-z0-9._~/-]*)?$")


def _discover_default_env_path(cwd: Path | None = None) -> Path | None:
    """Locate `.env` in cwd or the enclosing repo root (when inside `.worktrees/`)."""
    base = (cwd or Path.cwd()).resolve()
    direct = base / ".env"
    if direct.is_file():
        return direct
    if ".worktrees" not in base.parts:
        return None
    for parent in base.parents:
        if parent.name == ".worktrees":
            repo_root = parent.parent
            candidate = repo_root / ".env"
            return candidate if candidate.is_file() else None
    return None


def load_fabric_env(env_path: Path | None = None) -> dict[str, str]:
    """Load key/value pairs from `.env` overlaid with current process env vars.

    Never mutates ``os.environ`` and never prints or logs secret values.
    """
    loaded: dict[str, str] = {}
    resolved_path = env_path if env_path is not None else _discover_default_env_path()
    if resolved_path is not None and resolved_path.is_file():
        for raw_line in resolved_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            loaded[key.strip()] = val.strip().strip('"').strip("'")

    for key, val in os.environ.items():
        if key in loaded or key.startswith(("AZURE_", "FABRIC_", "FOUNDRY_")):
            loaded[key] = val
    return loaded


def get_az_access_token(resource: str, *, force_refresh: bool = False) -> str:
    """Acquire an Entra ID access token via Azure CLI with short in-memory cache."""
    if not isinstance(resource, str) or not _SAFE_RESOURCE_URI_RE.fullmatch(resource):
        raise ValueError(f"Invalid Azure resource URI for token acquisition: {resource!r}")

    now = time.monotonic()
    cached = _TOKEN_CACHE.get(resource)
    if not force_refresh and cached is not None and (now - cached[0]) < _TOKEN_TTL_SEC:
        return cached[1]

    az_exe = shutil.which("az") or "az"
    cmd = [
        az_exe,
        "account",
        "get-access-token",
        "--resource",
        resource,
        "--query",
        "accessToken",
        "-o",
        "tsv",
    ]
    token = subprocess.check_output(cmd, text=True, shell=False, timeout=30).strip()
    if not token:
        raise RuntimeError(f"Azure CLI returned empty access token for resource {resource!r}")
    _TOKEN_CACHE[resource] = (now, token)
    return token


__all__ = [
    "ARM_API_RESOURCE",
    "FABRIC_API_RESOURCE",
    "POWERBI_API_RESOURCE",
    "STORAGE_API_RESOURCE",
    "get_az_access_token",
    "load_fabric_env",
]
