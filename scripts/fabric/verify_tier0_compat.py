"""Static compatibility verifier for Fabric Trial (Tier 0), Tier 1, and Tier 2.

Verifies against Microsoft Learn (English official documentation, baseline
2026-12-20) that:
1. All Tier 0 local Python modules and Fabric Notebooks
   (``nb_00_load_bronze_a0``, ``nb_01_build_gold_a1``) have ZERO AST-level
   dependencies on paid-capacity-only APIs (Fabric AI Functions
   ``synapse.ml.aifunc``, Fabric Data Agent SDK/endpoints, Ontology endpoints).
2. The Tier 0 Direct Lake Semantic Model (``sm_contoso_coffee``) uses
   parameterized SQL endpoint bindings with no Ontology/DataAgent dependencies.
3. Tier 1 Microsoft Foundry scripts (``tier1_foundry_extractor.py``,
   ``run_tier1_benchmark.py``) run purely on local Python + Microsoft Foundry
   without requiring paid Fabric capacity APIs.
4. ``fabric/parameter.yml``, ``fabric/cicd/deploy_with_fabric_cicd.py``, and
   all ``fabric/`` item definitions contain ZERO hardcoded sensitive GUIDs and
   declare every ``{{PLACEHOLDER}}`` for 1-command empty-workspace deployment.

Exit code: 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DOCS_VERIFIED_DATE = "2026-12-20"

TIER_DOC_REFERENCES: dict[str, dict[str, str]] = {
    "fabric_trial": {
        "title": "Try Microsoft Fabric for free (Fabric trial capacity)",
        "url": "https://learn.microsoft.com/en-us/fabric/fundamentals/fabric-trial",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": (
            "60-day free trial (F4 or F64, up to 1 TB OneLake). Supports Data Engineering, "
            "Notebooks, Lakehouse, Pipelines, and Power BI. Does NOT support Copilot, "
            "Data agent, AI functions, AI services, Trusted Workspace Access, or Private Link."
        ),
    },
    "fabric_features": {
        "title": "Microsoft Fabric features by SKU and capacity type",
        "url": "https://learn.microsoft.com/en-us/fabric/enterprise/fabric-features",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": (
            "Fabric data agent, Copilot, ARM APIs, Pause/Resume, and On-demand resizing "
            "require paid F SKUs (or P SKUs where applicable), not Trial capacity."
        ),
    },
    "ai_functions": {
        "title": "AI Functions: Transform data at scale with LLMs",
        "url": "https://learn.microsoft.com/en-us/fabric/data-science/ai-functions/overview",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": "Built-in AI Functions require a paid Fabric capacity (F2 or higher, or P SKU).",
    },
    "data_agent": {
        "title": "Fabric data agent concepts",
        "url": "https://learn.microsoft.com/en-us/fabric/data-science/concept-data-agent",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": (
            "Requires paid F2 or higher Fabric capacity (or P1+) and cross-geo AI tenant settings."
        ),
    },
    "ontology_overview": {
        "title": "What is ontology (preview)?",
        "url": "https://learn.microsoft.com/en-us/fabric/iq/ontology/overview",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": (
            "New ontology experience (TMDL). Consuming Ontology via MCP server or "
            "Fabric Data Agent requires paid F2+ capacity."
        ),
    },
    "ontology_mcp": {
        "title": "Consume ontology (preview) as an MCP server",
        "url": "https://learn.microsoft.com/en-us/fabric/iq/ontology/how-to-use-ontology-mcp-server",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": "Ontology MCP server requires a paid F2 or higher Fabric capacity (or P1+).",
    },
    "fabric_cicd": {
        "title": "fabric-cicd parameterization",
        "url": "https://microsoft.github.io/fabric-cicd/latest/how_to/parameterization/",
        "verified_date": DOCS_VERIFIED_DATE,
        "summary": (
            "Uses parameter.yml at repository_directory root with $workspace.$id and "
            "$ENV:<VAR> replacements for empty-workspace CI/CD promotion."
        ),
    },
}

TIER0_PYTHON_DIRS: tuple[str, ...] = (
    "scripts/contoso",
    "scripts/pipeline",
    "scripts/external",
    "scripts/charts",
)
TIER0_PYTHON_FILES: tuple[str, ...] = (
    "scripts/nlp/text_entity_link.py",
    "scripts/nlp/sampling.py",
    "scripts/nlp/eval_extraction.py",
)
TIER0_NOTEBOOKS: tuple[str, ...] = (
    "fabric/notebooks/nb_00_load_bronze_a0.Notebook",
    "fabric/notebooks/nb_01_build_gold_a1.Notebook",
)
TIER0_SEMANTIC_MODELS: tuple[str, ...] = (
    "fabric/semantic_models/sm_contoso_coffee.SemanticModel",
)
TIER1_PYTHON_FILES: tuple[str, ...] = (
    "scripts/nlp/tier1_foundry_extractor.py",
    "scripts/nlp/run_tier1_benchmark.py",
)
TIER2_NOTEBOOKS: tuple[str, ...] = (
    "fabric/notebooks/nb_02_ai_functions_300.Notebook",
)

_AI_ACCESSOR_METHODS = frozenset(
    {
        "analyze_sentiment",
        "classify",
        "embed",
        "extract",
        "fix_grammar",
        "generate_response",
        "infer_schema",
        "similarity",
        "summarize",
        "translate",
    }
)
_PAID_ENDPOINT_MARKERS: tuple[str, ...] = (
    "/dataagents/",
    "ontologyEndpoint",
    "/ontologies/",
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_DUMMY_UUID_RE = re.compile(
    r"^(?:00000000-0000-0000-0000-00000000[0-9a-f]{4}"
    r"|44444444-0001-4000-8000-000000000001"
    r"|6ba7b81[0-4]-9dad-11d1-80b4-00c04fd430c8"
    r"|([0-9a-f])\1{7}-\1{4}-\1{4}-\1{4}-\1{12})$",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
_FIND_VALUE_RE = re.compile(r'find_value\s*:\s*["\']?\{\{([A-Z0-9_]+)\}\}["\']?')
_SENSITIVE_BINDING_KEYS = frozenset(
    {
        "workspaceId",
        "artifactId",
        "default_lakehouse",
        "default_lakehouse_workspace_id",
        "tenantId",
        "subscriptionId",
    }
)


@dataclass(frozen=True)
class Tier0CheckReport:
    """Structured result of Tier 0 / Tier 1 / Tier 2 static compatibility verification."""

    passed: bool
    repo_root: str
    docs_verified_date: str
    doc_references: dict[str, dict[str, str]]
    tier_inventory: dict[str, list[dict[str, Any]]]
    checks: dict[str, dict[str, Any]]
    violations: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_real_guid(uid: str) -> bool:
    return not bool(_DUMMY_UUID_RE.match(uid.lower()))


_PAID_DYNAMIC_MODULE_PREFIXES: tuple[str, ...] = (
    "synapse.ml",
    "synapse",
    "fabric_data_agent_sdk",
    "fabric.dataagent",
    "scripts.fabric.deploy_data_agents",
    "scripts.fabric.query_data_agent",
)


def _is_paid_module_name(mod_name: str) -> str | None:
    if mod_name == "synapse" or mod_name.startswith(("synapse.ml", "synapse.")):
        return "paid_import_aifunc"
    if mod_name.startswith(
        (
            "fabric_data_agent_sdk",
            "fabric.dataagent",
            "scripts.fabric.deploy_data_agents",
            "scripts.fabric.query_data_agent",
        )
    ):
        return "paid_import_data_agent"
    return None


def inspect_python_ast_for_paid_apis(path: Path) -> list[dict[str, Any]]:
    """Inspect a Python/Notebook file AST for paid-only Fabric AI/Agent/Ontology APIs."""
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [
            {
                "rule": "syntax_error",
                "path": str(path),
                "line": exc.lineno,
                "detail": f"Python AST parse failed: {exc.msg}",
            }
        ]

    hits: list[dict[str, Any]] = []
    importlib_aliases: set[str] = set()
    import_module_aliases: set[str] = set()
    ai_accessor_aliases: set[str] = set()
    paid_module_aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                bound = alias.asname or name.split(".")[0]
                if name == "importlib":
                    importlib_aliases.add(bound)
                rule = _is_paid_module_name(name)
                if rule is not None:
                    paid_module_aliases[bound] = name
                    hits.append(
                        {
                            "rule": rule,
                            "path": str(path),
                            "line": node.lineno,
                            "detail": f"Paid-capacity Fabric import: {name}",
                        }
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                bound = alias.asname or alias.name
                if mod == "importlib" and alias.name == "import_module":
                    import_module_aliases.add(bound)
                full_target = f"{mod}.{alias.name}" if mod else alias.name
                rule = _is_paid_module_name(mod) or _is_paid_module_name(full_target)
                if rule is None and alias.name in {"DataAgent", "FabricDataAgentClient"}:
                    rule = "paid_import_data_agent"
                if rule is not None:
                    paid_module_aliases[bound] = full_target
                    hits.append(
                        {
                            "rule": rule,
                            "path": str(path),
                            "line": node.lineno,
                            "detail": f"Paid-capacity Fabric import from {mod}: {alias.name}",
                        }
                    )
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "ai"
        ):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    ai_accessor_aliases.add(target.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Dynamic imports: __import__("synapse...") / importlib.import_module("synapse...")
            is_dyn_import = (
                isinstance(node.func, ast.Name)
                and node.func.id in ({"__import__"} | import_module_aliases)
            ) or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in importlib_aliases
            )

            if (
                is_dyn_import
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                target_mod = node.args[0].value.strip()
                if any(
                    target_mod == pref or target_mod.startswith(f"{pref}.")
                    for pref in _PAID_DYNAMIC_MODULE_PREFIXES
                ):
                    hits.append(
                        {
                            "rule": "paid_dynamic_import",
                            "path": str(path),
                            "line": node.lineno,
                            "detail": f"Dynamic import of paid-capacity module: {target_mod!r}",
                        }
                    )

            # Direct .ai.<method>() or aliased ai_ns.<method>() calls
            if isinstance(node.func, ast.Attribute) and node.func.attr in _AI_ACCESSOR_METHODS:
                is_direct_ai = (
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "ai"
                )
                is_aliased_ai = (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ai_accessor_aliases
                )
                if is_direct_ai or is_aliased_ai:
                    hits.append(
                        {
                            "rule": "paid_ai_accessor_call",
                            "path": str(path),
                            "line": node.lineno,
                            "detail": (
                                f"Paid-capacity Fabric AI Functions call: .ai.{node.func.attr}()"
                            ),
                        }
                    )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for marker in _PAID_ENDPOINT_MARKERS:
                if marker in node.value:
                    hits.append(
                        {
                            "rule": "paid_endpoint_reference",
                            "path": str(path),
                            "line": node.lineno,
                            "detail": f"Paid-capacity Fabric REST/MCP endpoint marker: {marker!r}",
                        }
                    )
    return hits


def _inspect_tier1_foundry_ast(path: Path) -> list[dict[str, Any]]:
    """Verify Tier 1 Foundry scripts require neither PySpark nor paid Fabric SDKs."""
    hits = inspect_python_ast_for_paid_apis(path)
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return hits

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("pyspark"):
                    hits.append(
                        {
                            "rule": "tier1_unexpected_pyspark",
                            "path": str(path),
                            "line": node.lineno,
                            "detail": f"Tier 1 local Foundry script imports {alias.name}",
                        }
                    )
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("pyspark"):
            hits.append(
                {
                    "rule": "tier1_unexpected_pyspark",
                    "path": str(path),
                    "line": node.lineno,
                    "detail": f"Tier 1 local Foundry script imports from {node.module}",
                }
            )
    return hits


def _strip_yaml_comment(line: str) -> str:
    """Strip inline YAML comments outside single/double quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def parse_parameter_yml_find_values(param_yml_path: Path) -> dict[str, Any]:
    """Structurally parse active (uncommented) find_replace entries in fabric/parameter.yml."""
    raw_text = param_yml_path.read_text(encoding="utf-8")
    active_lines = [_strip_yaml_comment(line) for line in raw_text.splitlines()]
    active_text = "\n".join(line for line in active_lines if line.strip())

    has_find_replace = bool(re.search(r"^find_replace\s*:", active_text, re.MULTILINE))
    in_find_replace = False
    current_ph: str | None = None
    in_replace_value = False
    placeholder_replacements: dict[str, list[str]] = {}

    for line in active_lines:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            in_find_replace = stripped.startswith("find_replace:")
            current_ph = None
            in_replace_value = False
            continue
        if not in_find_replace:
            continue
        m_find = _FIND_VALUE_RE.search(stripped)
        if m_find:
            current_ph = m_find.group(1)
            placeholder_replacements.setdefault(current_ph, [])
            in_replace_value = False
            continue
        if stripped.startswith("replace_value:"):
            in_replace_value = True
            continue
        if in_replace_value and current_ph is not None:
            if stripped.startswith("item_type:"):
                in_replace_value = False
                continue
            m_val = re.search(r':\s*["\']?([^"\'\r\n]+)["\']?\s*$', stripped)
            if m_val:
                placeholder_replacements[current_ph].append(m_val.group(1).strip())

    valid_placeholders = sorted(
        ph for ph, repls in placeholder_replacements.items() if len(repls) > 0
    )
    all_replacements = [r for repls in placeholder_replacements.values() for r in repls]
    real_guids = [
        m.group(0) for m in _UUID_RE.finditer(raw_text) if _is_real_guid(m.group(0))
    ]
    return {
        "has_find_replace": has_find_replace,
        "has_workspace_var": any("$workspace.$id" in r for r in all_replacements),
        "has_env_vars": any("$ENV:" in r for r in all_replacements),
        "placeholders": valid_placeholders,
        "real_guids": real_guids,
    }


def _check_semantic_model_tier0(sm_dir: Path, repo_root: Path) -> list[dict[str, Any]]:
    rel_sm = sm_dir.relative_to(repo_root).as_posix()
    violations: list[dict[str, Any]] = []
    if not sm_dir.is_dir():
        return [{"rule": "missing_tier0_semantic_model", "path": rel_sm, "detail": "Not found"}]

    required = (
        sm_dir / ".platform",
        sm_dir / "definition.pbism",
        sm_dir / "definition" / "database.tmdl",
        sm_dir / "definition" / "model.tmdl",
        sm_dir / "definition" / "expressions.tmdl",
        sm_dir / "definition" / "relationships.tmdl",
    )
    for req in required:
        if not req.is_file():
            violations.append(
                {
                    "rule": "incomplete_semantic_model",
                    "path": req.relative_to(repo_root).as_posix(),
                    "detail": "Required Semantic Model definition file missing.",
                }
            )

    platform_path = sm_dir / ".platform"
    if platform_path.is_file():
        meta = json.loads(platform_path.read_text(encoding="utf-8"))
        if meta.get("metadata", {}).get("type") != "SemanticModel":
            violations.append(
                {
                    "rule": "invalid_platform_type",
                    "path": platform_path.relative_to(repo_root).as_posix(),
                    "detail": "Expected metadata.type == 'SemanticModel'.",
                }
            )

    pbism_path = sm_dir / "definition.pbism"
    if pbism_path.is_file():
        try:
            pbism = json.loads(pbism_path.read_text(encoding="utf-8"))
            if not isinstance(pbism, dict) or not pbism.get("version"):
                violations.append(
                    {
                        "rule": "invalid_pbism",
                        "path": pbism_path.relative_to(repo_root).as_posix(),
                        "detail": "definition.pbism must be a JSON object with a version key.",
                    }
                )
        except ValueError:
            violations.append(
                {
                    "rule": "invalid_pbism",
                    "path": pbism_path.relative_to(repo_root).as_posix(),
                    "detail": "definition.pbism is not valid JSON.",
                }
            )

    expr_path = sm_dir / "definition" / "expressions.tmdl"
    if expr_path.is_file():
        expr_text = expr_path.read_text(encoding="utf-8")
        has_sql_db_binding = bool(
            re.search(
                r'Sql\.Database\(\s*"\{\{SQL_ENDPOINT_SERVER\}\}"\s*,'
                r'\s*"\{\{SQL_ENDPOINT_ID\}\}"\s*\)',
                expr_text,
            )
        )
        if not has_sql_db_binding:
            violations.append(
                {
                    "rule": "unparameterized_sql_endpoint",
                    "path": expr_path.relative_to(repo_root).as_posix(),
                    "detail": (
                        'expressions.tmdl must bind Sql.Database("{{SQL_ENDPOINT_SERVER}}", '
                        '"{{SQL_ENDPOINT_ID}}").'
                    ),
                }
            )

    tables_dir = sm_dir / "definition" / "tables"
    existing_tables = (
        {p.stem for p in tables_dir.glob("*.tmdl")} if tables_dir.is_dir() else set()
    )
    if not existing_tables:
        violations.append(
            {
                "rule": "missing_semantic_model_tables",
                "path": f"{rel_sm}/definition/tables",
                "detail": "Semantic Model has no table TMDL definitions.",
            }
        )

    model_path = sm_dir / "definition" / "model.tmdl"
    if model_path.is_file() and existing_tables:
        model_text = model_path.read_text(encoding="utf-8")
        ref_tables = re.findall(r"^\s*ref\s+table\s+([A-Za-z0-9_]+)\s*$", model_text, re.MULTILINE)
        for tbl in ref_tables:
            if tbl not in existing_tables:
                violations.append(
                    {
                        "rule": "missing_referenced_table_tmdl",
                        "path": model_path.relative_to(repo_root).as_posix(),
                        "detail": f"model.tmdl references missing table TMDL: {tbl}",
                    }
                )

    # Ensure zero TMDL files in the Tier 0 Semantic Model reference Ontology or DataAgent
    def_dir = sm_dir / "definition"
    tmdl_files = sorted(def_dir.rglob("*.tmdl")) if def_dir.is_dir() else []
    for tmdl_file in tmdl_files:
        tmdl_text = tmdl_file.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\b(?:Ontology|DataAgent)\b", tmdl_text):
            violations.append(
                {
                    "rule": "paid_dependency_in_semantic_model",
                    "path": tmdl_file.relative_to(repo_root).as_posix(),
                    "detail": "Tier 0 Semantic Model TMDL references Ontology or DataAgent.",
                }
            )
    return violations


def _check_cicd_and_placeholders(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fabric_root = repo_root / "fabric"
    param_path = fabric_root / "parameter.yml"
    cicd_script = fabric_root / "cicd" / "deploy_with_fabric_cicd.py"
    violations: list[dict[str, Any]] = []

    declared_placeholders: set[str] = set()
    param_info: dict[str, Any] = {}
    if not param_path.is_file():
        violations.append(
            {
                "rule": "missing_parameter_yml",
                "path": "fabric/parameter.yml",
                "detail": "fabric/parameter.yml is required for empty-workspace deployment.",
            }
        )
    else:
        param_info = parse_parameter_yml_find_values(param_path)
        declared_placeholders = set(param_info["placeholders"])
        if not param_info["has_find_replace"]:
            violations.append(
                {
                    "rule": "invalid_parameter_yml",
                    "path": "fabric/parameter.yml",
                    "detail": "Missing find_replace section in fabric/parameter.yml.",
                }
            )
        if not param_info["has_workspace_var"] or not param_info["has_env_vars"]:
            violations.append(
                {
                    "rule": "missing_dynamic_replacement_vars",
                    "path": "fabric/parameter.yml",
                    "detail": "parameter.yml must use both $workspace.$id and $ENV: variables.",
                }
            )
        if param_info["real_guids"]:
            violations.append(
                {
                    "rule": "hardcoded_guid_in_parameter_yml",
                    "path": "fabric/parameter.yml",
                    "detail": (
                        f"Found {len(param_info['real_guids'])} hardcoded GUID(s) "
                        "in fabric/parameter.yml."
                    ),
                }
            )

    cicd_ok = False
    if not cicd_script.is_file():
        violations.append(
            {
                "rule": "missing_cicd_script",
                "path": "fabric/cicd/deploy_with_fabric_cicd.py",
                "detail": "Reproducible deployment script is missing.",
            }
        )
    else:
        cicd_text = cicd_script.read_text(encoding="utf-8")
        try:
            cicd_tree = ast.parse(cicd_text, filename=str(cicd_script))
            func_names = {
                n.name for n in ast.walk(cicd_tree) if isinstance(n, ast.FunctionDef)
            }
            cicd_guids: list[str] = []
            for node in ast.walk(cicd_tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for m in _UUID_RE.finditer(node.value):
                        if _is_real_guid(m.group(0)):
                            cicd_guids.append(m.group(0))
            if cicd_guids:
                violations.append(
                    {
                        "rule": "hardcoded_guid_in_cicd_script",
                        "path": "fabric/cicd/deploy_with_fabric_cicd.py",
                        "detail": (
                            f"Found {len(cicd_guids)} hardcoded GUID(s) in CI/CD script."
                        ),
                    }
                )
            missing_funcs = {"deploy_via_rest", "deploy_via_fabric_cicd"} - func_names
            if missing_funcs:
                violations.append(
                    {
                        "rule": "incomplete_cicd_script",
                        "path": "fabric/cicd/deploy_with_fabric_cicd.py",
                        "detail": (
                            f"Missing required deployment function(s): {sorted(missing_funcs)}"
                        ),
                    }
                )
            if "enable_environment_variable_replacement" not in cicd_text:
                violations.append(
                    {
                        "rule": "missing_env_replacement_flag",
                        "path": "fabric/cicd/deploy_with_fabric_cicd.py",
                        "detail": (
                            "Missing fabric-cicd enable_environment_variable_replacement flag."
                        ),
                    }
                )
            cicd_ok = not cicd_guids and not missing_funcs
        except SyntaxError as exc:
            violations.append(
                {
                    "rule": "syntax_error",
                    "path": "fabric/cicd/deploy_with_fabric_cicd.py",
                    "detail": f"SyntaxError in CI/CD script: {exc.msg}",
                }
            )

    # Scan all fabric definitions for {{PLACEHOLDER}} coverage & sensitive binding GUIDs
    used_placeholders: set[str] = set()
    item_dirs_scanned = 0
    for sub in ("notebooks", "semantic_models", "ontologies", "data_agents", "reports"):
        sub_dir = fabric_root / sub
        if not sub_dir.is_dir():
            continue
        for item_dir in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            item_dirs_scanned += 1
            for fpath in sorted(item_dir.rglob("*")):
                if not fpath.is_file() or "__pycache__" in fpath.parts:
                    continue
                rel = fpath.relative_to(repo_root).as_posix()
                txt = fpath.read_text(encoding="utf-8", errors="replace")
                found_phs = set(_PLACEHOLDER_RE.findall(txt))
                used_placeholders.update(found_phs)
                for ph in sorted(found_phs - declared_placeholders):
                    violations.append(
                        {
                            "rule": "undeclared_placeholder",
                            "path": rel,
                            "detail": (
                                f"Placeholder {{{{{ph}}}}} is not declared in fabric/parameter.yml."
                            ),
                        }
                    )
                for lineno, line in enumerate(txt.splitlines(), start=1):
                    if any(key in line for key in _SENSITIVE_BINDING_KEYS):
                        for m in _UUID_RE.finditer(line):
                            if _is_real_guid(m.group(0)):
                                violations.append(
                                    {
                                        "rule": "hardcoded_binding_guid",
                                        "path": rel,
                                        "line": lineno,
                                        "detail": (
                                            "Hardcoded GUID found on workspace/lakehouse/"
                                            "artifact binding."
                                        ),
                                    }
                                )

    summary = {
        "parameter_yml_placeholders": sorted(declared_placeholders),
        "used_placeholders": sorted(used_placeholders),
        "fabric_item_dirs_scanned": item_dirs_scanned,
        "cicd_script_ok": cicd_ok,
        "parameter_yml_ok": bool(
            param_info.get("has_find_replace")
            and param_info.get("has_workspace_var")
            and param_info.get("has_env_vars")
            and not param_info.get("real_guids")
        ),
    }
    return summary, violations


def _build_tier_inventory(repo_root: Path) -> dict[str, list[dict[str, Any]]]:
    tier0: list[dict[str, Any]] = []
    tier1: list[dict[str, Any]] = []
    tier2: list[dict[str, Any]] = []

    for d_rel in TIER0_PYTHON_DIRS:
        d_path = repo_root / d_rel
        if d_path.is_dir():
            py_files = sorted(
                p.relative_to(repo_root).as_posix()
                for p in d_path.rglob("*.py")
                if "__pycache__" not in p.parts
            )
            tier0.append(
                {
                    "path": f"{d_rel}/",
                    "kind": "python_package",
                    "files": len(py_files),
                    "note": "Local Python / Fabric Trial compatible (zero paid Fabric APIs).",
                }
            )

    for f_rel in TIER0_PYTHON_FILES:
        if (repo_root / f_rel).is_file():
            tier0.append(
                {
                    "path": f_rel,
                    "kind": "python_module",
                    "note": "Deterministic local NLP / evaluation (zero paid Fabric APIs).",
                }
            )

    for nb_rel in TIER0_NOTEBOOKS:
        if (repo_root / nb_rel).is_dir():
            tier0.append(
                {
                    "path": nb_rel,
                    "kind": "Notebook",
                    "note": "Spark Bronze/Gold Lakehouse Notebook (Fabric Trial compatible).",
                }
            )

    for sm_rel in TIER0_SEMANTIC_MODELS:
        if (repo_root / sm_rel).is_dir():
            tier0.append(
                {
                    "path": sm_rel,
                    "kind": "SemanticModel",
                    "note": "Direct Lake Semantic Model (Fabric Trial compatible).",
                }
            )

    reports_dir = repo_root / "fabric" / "reports"
    if reports_dir.is_dir():
        for rep_dir in sorted(reports_dir.glob("*.Report")):
            tier0.append(
                {
                    "path": rep_dir.relative_to(repo_root).as_posix(),
                    "kind": "Report",
                    "note": "Power BI Report over Semantic Model (Fabric Trial compatible).",
                }
            )

    if (repo_root / "scripts/fabric/upload_to_onelake.py").is_file():
        tier0.append(
            {
                "path": "scripts/fabric/upload_to_onelake.py",
                "kind": "fabric_helper",
                "note": "OneLake DFS uploader (works on Fabric Trial up to 1 TB OneLake).",
            }
        )

    for f_rel in TIER1_PYTHON_FILES:
        if (repo_root / f_rel).is_file():
            tier1.append(
                {
                    "path": f_rel,
                    "kind": "python_module",
                    "note": (
                        "Calls Microsoft Foundry directly via stdlib HTTPS + Entra keyless auth "
                        "(no paid Fabric capacity required)."
                    ),
                }
            )

    for nb_rel in TIER2_NOTEBOOKS:
        if (repo_root / nb_rel).is_dir():
            tier2.append(
                {
                    "path": nb_rel,
                    "kind": "Notebook",
                    "note": "Uses Fabric AI Functions (synapse.ml.aifunc); requires paid F2+ SKU.",
                }
            )

    ont_root = repo_root / "fabric" / "ontologies"
    if ont_root.is_dir():
        for ont_dir in sorted(ont_root.glob("*.Ontology")):
            tier2.append(
                {
                    "path": ont_dir.relative_to(repo_root).as_posix(),
                    "kind": "Ontology",
                    "note": (
                        "Fabric IQ Ontology (new experience TMDL); Ontology MCP & Data Agent "
                        "consumption require paid F2+ SKU."
                    ),
                }
            )

    da_root = repo_root / "fabric" / "data_agents"
    if da_root.is_dir():
        for da_dir in sorted(da_root.glob("*.DataAgent")):
            tier2.append(
                {
                    "path": da_dir.relative_to(repo_root).as_posix(),
                    "kind": "DataAgent",
                    "note": "Fabric Data Agent requires paid F2+ (or P1+) capacity.",
                }
            )

    for helper_rel, note in (
        (
            "scripts/fabric/deploy_data_agents.py",
            "Fabric Data Agent REST publisher (requires paid F2+ capacity).",
        ),
        (
            "scripts/fabric/query_data_agent.py",
            "Fabric Data Agent MCP client (requires paid F2+ capacity).",
        ),
        (
            "scripts/fabric/capacity_ops.py",
            "Azure ARM F-SKU Pause/Resume/Scale helper (requires paid F-SKU capacity).",
        ),
    ):
        if (repo_root / helper_rel).is_file():
            tier2.append({"path": helper_rel, "kind": "fabric_helper", "note": note})

    return {"tier0": tier0, "tier1": tier1, "tier2": tier2}


def verify_tier0_compatibility(repo_root: Path) -> Tier0CheckReport:
    """Run all static Tier 0/1/2 compatibility and empty-workspace readiness checks."""
    root = Path(repo_root).resolve()
    violations: list[dict[str, Any]] = []

    # 1. Tier 0 Python modules AST verification (fail on missing required inputs)
    required_tier0_dirs = frozenset({"scripts/contoso", "scripts/pipeline", "scripts/external"})
    required_tier0_files = frozenset({"scripts/nlp/text_entity_link.py"})
    tier0_py_files: list[Path] = []
    tier0_py_violations: list[dict[str, Any]] = []
    for d_rel in TIER0_PYTHON_DIRS:
        d_path = root / d_rel
        if d_path.is_dir():
            found_py = sorted(p for p in d_path.rglob("*.py") if "__pycache__" not in p.parts)
            tier0_py_files.extend(found_py)
            if d_rel in required_tier0_dirs and not found_py:
                tier0_py_violations.append(
                    {
                        "rule": "missing_tier0_module",
                        "path": d_rel,
                        "detail": f"Required Tier 0 package directory has no Python files: {d_rel}",
                    }
                )
        elif d_rel in required_tier0_dirs:
            tier0_py_violations.append(
                {
                    "rule": "missing_tier0_module",
                    "path": d_rel,
                    "detail": f"Required Tier 0 package directory is missing: {d_rel}",
                }
            )
    for f_rel in TIER0_PYTHON_FILES:
        f_path = root / f_rel
        if f_path.is_file():
            tier0_py_files.append(f_path)
        elif f_rel in required_tier0_files:
            tier0_py_violations.append(
                {
                    "rule": "missing_tier0_module",
                    "path": f_rel,
                    "detail": f"Required Tier 0 Python module is missing: {f_rel}",
                }
            )

    for py_path in tier0_py_files:
        for hit in inspect_python_ast_for_paid_apis(py_path):
            hit["path"] = py_path.relative_to(root).as_posix()
            tier0_py_violations.append(hit)
    violations.extend(tier0_py_violations)

    # 2. Tier 0 Fabric Notebooks AST verification
    tier0_nb_violations: list[dict[str, Any]] = []
    nb_files_checked = 0
    for nb_rel in TIER0_NOTEBOOKS:
        nb_py = root / nb_rel / "notebook-content.py"
        if not nb_py.is_file():
            tier0_nb_violations.append(
                {
                    "rule": "missing_tier0_notebook",
                    "path": f"{nb_rel}/notebook-content.py",
                    "detail": "Expected Tier 0 notebook-content.py not found.",
                }
            )
            continue
        nb_files_checked += 1
        for hit in inspect_python_ast_for_paid_apis(nb_py):
            hit["path"] = nb_py.relative_to(root).as_posix()
            tier0_nb_violations.append(hit)
    violations.extend(tier0_nb_violations)

    # 3. Tier 0 Direct Lake Semantic Model definition verification
    sm_violations: list[dict[str, Any]] = []
    for sm_rel in TIER0_SEMANTIC_MODELS:
        sm_violations.extend(_check_semantic_model_tier0(root / sm_rel, root))
    violations.extend(sm_violations)

    # 4. Tier 1 Microsoft Foundry scripts AST verification
    required_tier1_files = frozenset({"scripts/nlp/tier1_foundry_extractor.py"})
    tier1_violations: list[dict[str, Any]] = []
    tier1_checked = 0
    for f_rel in TIER1_PYTHON_FILES:
        f_path = root / f_rel
        if not f_path.is_file():
            if f_rel in required_tier1_files:
                tier1_violations.append(
                    {
                        "rule": "missing_tier1_module",
                        "path": f_rel,
                        "detail": f"Required Tier 1 Foundry module is missing: {f_rel}",
                    }
                )
            continue
        tier1_checked += 1
        for hit in _inspect_tier1_foundry_ast(f_path):
            hit["path"] = f_path.relative_to(root).as_posix()
            tier1_violations.append(hit)
    violations.extend(tier1_violations)

    # 5 & 6. fabric-cicd & empty-workspace placeholder / zero-GUID verification
    cicd_summary, cicd_violations = _check_cicd_and_placeholders(root)
    violations.extend(cicd_violations)

    cicd_rule_set = {
        "missing_parameter_yml",
        "invalid_parameter_yml",
        "missing_dynamic_replacement_vars",
        "hardcoded_guid_in_parameter_yml",
        "missing_cicd_script",
        "hardcoded_guid_in_cicd_script",
        "incomplete_cicd_script",
        "missing_env_replacement_flag",
        "syntax_error",
    }
    placeholder_rule_set = {"undeclared_placeholder", "hardcoded_binding_guid"}

    checks = {
        "tier0_python_ast": {
            "passed": len(tier0_py_violations) == 0,
            "files_checked": len(tier0_py_files),
            "violation_count": len(tier0_py_violations),
        },
        "tier0_notebooks_ast": {
            "passed": len(tier0_nb_violations) == 0,
            "notebooks_checked": nb_files_checked,
            "violation_count": len(tier0_nb_violations),
        },
        "tier0_semantic_model": {
            "passed": len(sm_violations) == 0,
            "models_checked": len(TIER0_SEMANTIC_MODELS),
            "violation_count": len(sm_violations),
        },
        "tier1_foundry_ast": {
            "passed": len(tier1_violations) == 0,
            "files_checked": tier1_checked,
            "violation_count": len(tier1_violations),
        },
        "fabric_cicd_repro_readiness": {
            "passed": not any(v["rule"] in cicd_rule_set for v in cicd_violations),
            "parameter_yml_ok": cicd_summary["parameter_yml_ok"],
            "cicd_script_ok": cicd_summary["cicd_script_ok"],
            "declared_placeholders": cicd_summary["parameter_yml_placeholders"],
        },
        "empty_workspace_placeholders": {
            "passed": not any(v["rule"] in placeholder_rule_set for v in cicd_violations),
            "fabric_item_dirs_scanned": cicd_summary["fabric_item_dirs_scanned"],
            "used_placeholders": cicd_summary["used_placeholders"],
        },
    }

    return Tier0CheckReport(
        passed=(len(violations) == 0),
        repo_root=str(root),
        docs_verified_date=DOCS_VERIFIED_DATE,
        doc_references=TIER_DOC_REFERENCES,
        tier_inventory=_build_tier_inventory(root),
        checks=checks,
        violations=violations,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Tier 0 Fabric Trial compatibility and empty-workspace readiness."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report = verify_tier0_compatibility(args.root)
    payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
    print(payload)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
