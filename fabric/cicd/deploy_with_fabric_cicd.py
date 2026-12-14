"""Reproducible workspace deployment script for REST and `fabric-cicd` engines.

Supports two distinct deployment paths:

1. ``--engine rest`` (default, zero extra dependencies):
   - Reads ``.env`` at runtime and queries the Lakehouse SQL analytics endpoint
     to substitute placeholder tokens purely in memory (does NOT read
     ``fabric/parameter.yml``).
   - Deploys Notebooks, Direct Lake Semantic Model (default ``--sm-variant eval``
     deploys the 16-table ``sm_contoso_coffee_eval.SemanticModel`` as
     ``sm_contoso_coffee`` so fresh workspaces have zero dependency on
     ``fact_axis_a_eval_results``), Ontologies, and Data Agents.
   - **Important**: deploys Notebook definitions only; executing Notebooks
     (``scripts.fabric.deploy_fabric_items deploy-run-a0`` / ``deploy-run-a1`` /
     optional ``deploy-run-ai``) and deploying the Power BI PBIR Report
     (``scripts.fabric.deploy_pbi_report --all``) are separate steps.

2. ``--engine fabric-cicd`` (optional CI/CD runner path):
   - Requires installing the optional ``fabric-cicd`` package separately
     (not listed in ``pyproject.toml`` core dependencies).
   - Delegates workspace promotion to ``FabricWorkspace.publish_all_items``
     using ``fabric/parameter.yml`` (``$workspace.$id`` and ``$ENV:<VAR>``;
     export environment variables before invoking).
   - Respects ``--sm-variant {eval,report,all}`` (default ``eval``) by staging
     only the selected Semantic Model under ``sm_contoso_coffee`` in a temporary
     directory (leaving repository files untouched) so ``fabric-cicd`` does not
     publish the 17-table report model over ``sm_contoso_coffee`` on initial
     deployment.
   - Default ``DEFAULT_ITEM_TYPES_IN_SCOPE`` covers ``Notebook``,
     ``SemanticModel``, ``Ontology``, and ``DataAgent`` only (``Report`` is
     excluded by default because PBIR deployment depends on post-evaluation
     ``fact_axis_a_eval_results``; pass ``--include-report`` only after loading
     the evaluation table, or run ``scripts.fabric.deploy_pbi_report --all``).

Pass ``--use-repro-workspace`` to safely target ``FABRIC_REPRO_WORKSPACE_ID``
instead of ``FABRIC_WORKSPACE_ID`` (fails closed if unset).
Never commits or logs real workspace IDs, tenant IDs, or endpoints.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from scripts.fabric import load_fabric_env
from scripts.fabric.deploy_data_agents import deploy_all_data_agents
from scripts.fabric.deploy_fabric_items import (
    DEFAULT_SEMANTIC_MODEL_NAME,
    EVAL_SEMANTIC_MODEL_DIR,
    REPORT_SEMANTIC_MODEL_DIR,
    build_runtime_placeholders,
    deploy_notebook,
    deploy_ontology,
    deploy_semantic_model,
    resolve_target_workspace_id,
)
from scripts.fabric.fabric_client import FabricClient

DEFAULT_ITEM_TYPES_IN_SCOPE: tuple[str, ...] = (
    "Notebook",
    "SemanticModel",
    "Ontology",
    "DataAgent",
)


@contextlib.contextmanager
def stage_fabric_cicd_directory(
    repository_directory: Path,
    *,
    sm_variant: str = "eval",
    include_report: bool = False,
) -> Iterator[Path]:
    """Yield a clean repository directory containing only the requested Semantic Model variant.

    - ``sm_variant == "all"``: yields ``repository_directory`` directly.
    - ``sm_variant in {"eval", "report"}``: copies ``parameter.yml`` and active item
      directories into a temporary directory with ONLY the selected Semantic Model
      staged as ``sm_contoso_coffee.SemanticModel`` (``.platform`` displayName set
      to ``sm_contoso_coffee`` and logicalId aligned with the canonical model).
    """
    src_root = Path(repository_directory).resolve()
    if sm_variant == "all":
        yield src_root
        return
    if sm_variant not in {"eval", "report"}:
        raise ValueError(
            f"Unsupported sm_variant {sm_variant!r}; expected 'eval', 'report', or 'all'."
        )

    with tempfile.TemporaryDirectory(prefix="fabric_cicd_stage_") as tmp_dir:
        stage_root = Path(tmp_dir)
        param_src = src_root / "parameter.yml"
        if param_src.is_file():
            shutil.copy2(param_src, stage_root / "parameter.yml")

        subdirs = ["notebooks", "ontologies", "data_agents"]
        if include_report:
            subdirs.append("reports")
        for sub in subdirs:
            src_sub = src_root / sub
            if src_sub.is_dir():
                shutil.copytree(src_sub, stage_root / sub)

        sm_src_root = src_root / "semantic_models"
        chosen_name = (
            EVAL_SEMANTIC_MODEL_DIR.name
            if sm_variant == "eval"
            else REPORT_SEMANTIC_MODEL_DIR.name
        )
        chosen_src = sm_src_root / chosen_name
        if not chosen_src.is_dir():
            raise FileNotFoundError(f"Semantic Model directory not found: {chosen_src}")

        staged_sm_dir = stage_root / "semantic_models" / REPORT_SEMANTIC_MODEL_DIR.name
        shutil.copytree(chosen_src, staged_sm_dir)

        plat_path = staged_sm_dir / ".platform"
        if plat_path.is_file():
            plat = json.loads(plat_path.read_text(encoding="utf-8"))
            plat["metadata"]["displayName"] = DEFAULT_SEMANTIC_MODEL_NAME
            canonical_plat_path = sm_src_root / REPORT_SEMANTIC_MODEL_DIR.name / ".platform"
            if canonical_plat_path.is_file():
                canonical_plat = json.loads(canonical_plat_path.read_text(encoding="utf-8"))
                canonical_lid = canonical_plat.get("config", {}).get("logicalId")
                if canonical_lid:
                    plat.setdefault("config", {})["logicalId"] = canonical_lid
            plat_path.write_text(
                json.dumps(plat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        yield stage_root


def deploy_via_fabric_cicd(
    *,
    workspace_id: str,
    repository_directory: Path,
    environment: str = "dev",
    item_types: tuple[str, ...] = DEFAULT_ITEM_TYPES_IN_SCOPE,
    sm_variant: str = "eval",
) -> None:
    """Invoke the official `fabric-cicd` Python package when installed."""
    try:
        from fabric_cicd import FabricWorkspace, append_feature_flag, publish_all_items
    except ImportError as exc:
        raise RuntimeError(
            "The optional `fabric-cicd` package is not installed in this venv. "
            "Install it separately (`pip install fabric-cicd` / CI runner) or use `--engine rest`."
        ) from exc

    append_feature_flag("enable_environment_variable_replacement")
    include_report = "Report" in item_types
    with stage_fabric_cicd_directory(
        repository_directory,
        sm_variant=sm_variant,
        include_report=include_report,
    ) as staged_dir:
        target_ws = FabricWorkspace(
            workspace_id=workspace_id,
            environment=environment,
            repository_directory=str(staged_dir),
            item_type_in_scope=list(item_types),
        )
        publish_all_items(target_ws)


def deploy_via_rest(
    fabric_root: Path,
    *,
    use_repro_workspace: bool = False,
    sm_variant: str = "eval",
    allow_downgrade: bool = False,
) -> dict[str, list[str]]:
    """Deploy Fabric item definitions via the zero-dependency REST client.

    Note: deploys Notebook definitions without executing them, and does not
    deploy Power BI Reports (run ``scripts.fabric.deploy_pbi_report --all``
    after Axis A evaluation completes).
    """
    env = load_fabric_env()
    ws_id = resolve_target_workspace_id(env, use_repro_workspace=use_repro_workspace)
    client = FabricClient()
    placeholders = build_runtime_placeholders(client, env, workspace_id=ws_id)

    deployed: dict[str, list[str]] = {
        "Notebook": [],
        "SemanticModel": [],
        "Ontology": [],
        "DataAgent": [],
    }
    for nb_dir in sorted((fabric_root / "notebooks").glob("*.Notebook")):
        item = deploy_notebook(client, ws_id, nb_dir, placeholders=placeholders)
        deployed["Notebook"].append(str(item.get("displayName")))

    sm_root = fabric_root / "semantic_models"
    if sm_variant == "eval":
        eval_dir = sm_root / EVAL_SEMANTIC_MODEL_DIR.name
        item = deploy_semantic_model(
            client,
            ws_id,
            eval_dir,
            placeholders=placeholders,
            display_name_override=DEFAULT_SEMANTIC_MODEL_NAME,
            allow_downgrade=allow_downgrade,
        )
        sm_name = str(item.get("displayName") or DEFAULT_SEMANTIC_MODEL_NAME)
        deployed["SemanticModel"].append(sm_name)
    elif sm_variant == "report":
        report_dir = sm_root / REPORT_SEMANTIC_MODEL_DIR.name
        item = deploy_semantic_model(
            client,
            ws_id,
            report_dir,
            placeholders=placeholders,
            display_name_override=DEFAULT_SEMANTIC_MODEL_NAME,
            allow_downgrade=allow_downgrade,
        )
        sm_name = str(item.get("displayName") or DEFAULT_SEMANTIC_MODEL_NAME)
        deployed["SemanticModel"].append(sm_name)
    elif sm_variant == "all":
        for sm_dir in sorted(sm_root.glob("*.SemanticModel")):
            item = deploy_semantic_model(
                client,
                ws_id,
                sm_dir,
                placeholders=placeholders,
                allow_downgrade=allow_downgrade,
            )
            deployed["SemanticModel"].append(str(item.get("displayName")))
    else:
        raise ValueError(
            f"Unsupported sm_variant {sm_variant!r}; expected 'eval', 'report', or 'all'."
        )

    for ont_dir in sorted((fabric_root / "ontologies").glob("*.Ontology")):
        item = deploy_ontology(client, ws_id, ont_dir, placeholders=placeholders)
        deployed["Ontology"].append(str(item.get("displayName")))

    da_dir = fabric_root / "data_agents"
    if da_dir.is_dir():
        prev_ws = os.environ.get("FABRIC_WORKSPACE_ID")
        try:
            if use_repro_workspace:
                os.environ["FABRIC_WORKSPACE_ID"] = ws_id
            da_res = deploy_all_data_agents(da_dir)
        finally:
            if use_repro_workspace:
                if prev_ws is None:
                    os.environ.pop("FABRIC_WORKSPACE_ID", None)
                else:
                    os.environ["FABRIC_WORKSPACE_ID"] = prev_ws
        deployed["DataAgent"].extend(sorted(da_res.keys()))

    return deployed


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Fabric workspace items reproducibly.")
    parser.add_argument("--engine", choices=["rest", "fabric-cicd"], default="rest")
    parser.add_argument("--fabric-root", type=Path, default=Path("fabric"))
    parser.add_argument("--environment", default="dev")
    parser.add_argument(
        "--sm-variant",
        choices=["eval", "report", "all"],
        default="eval",
        help=(
            "Semantic Model variant for both engines: 'eval' (default, 16-table eval model "
            "deployed as sm_contoso_coffee), 'report' (17-table report model), or 'all'."
        ),
    )
    parser.add_argument(
        "--allow-downgrade",
        action="store_true",
        help=(
            "For --engine rest, allow overwriting an existing 17-table report SemanticModel "
            "with the 16-table eval variant."
        ),
    )
    parser.add_argument(
        "--include-report",
        action="store_true",
        help=(
            "For --engine fabric-cicd, include Report items in scope (use only after "
            "fact_axis_a_eval_results is loaded into the Lakehouse)."
        ),
    )
    parser.add_argument(
        "--use-repro-workspace",
        action="store_true",
        help="Target FABRIC_REPRO_WORKSPACE_ID instead of FABRIC_WORKSPACE_ID.",
    )
    args = parser.parse_args()

    if args.engine == "fabric-cicd":
        env = load_fabric_env()
        ws_id = resolve_target_workspace_id(env, use_repro_workspace=args.use_repro_workspace)
        scope = (
            (*DEFAULT_ITEM_TYPES_IN_SCOPE, "Report")
            if args.include_report
            else DEFAULT_ITEM_TYPES_IN_SCOPE
        )
        deploy_via_fabric_cicd(
            workspace_id=ws_id,
            repository_directory=args.fabric_root,
            environment=args.environment,
            item_types=scope,
            sm_variant=args.sm_variant,
        )
        print(
            json.dumps(
                {
                    "engine": "fabric-cicd",
                    "target_workspace_env": (
                        "FABRIC_REPRO_WORKSPACE_ID"
                        if args.use_repro_workspace
                        else "FABRIC_WORKSPACE_ID"
                    ),
                    "sm_variant": args.sm_variant,
                    "item_types": list(scope),
                    "status": "published",
                },
                indent=2,
            )
        )
    else:
        summary = deploy_via_rest(
            args.fabric_root,
            use_repro_workspace=args.use_repro_workspace,
            sm_variant=args.sm_variant,
            allow_downgrade=args.allow_downgrade,
        )
        print(
            json.dumps(
                {
                    "engine": "rest",
                    "target_workspace_env": (
                        "FABRIC_REPRO_WORKSPACE_ID"
                        if args.use_repro_workspace
                        else "FABRIC_WORKSPACE_ID"
                    ),
                    "sm_variant": args.sm_variant,
                    "deployed": summary,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
