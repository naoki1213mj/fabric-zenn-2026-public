"""Reproducible workspace deployment script compatible with `fabric-cicd`.

Supports two modes:
1. `--engine rest` (default, zero extra local dependencies): deploys Notebooks,
   Direct Lake Semantic Model (TMDL), and new-experience Ontologies (TMDL) via
   the Microsoft Fabric Public REST API using `scripts.fabric.deploy_fabric_items`.
2. `--engine fabric-cicd` (when `fabric-cicd` is installed in an isolated env /
   CI runner): delegates workspace promotion to `FabricWorkspace.publish_all_items`
   using `fabric/cicd/parameter.yml`.

Never commits or logs real workspace IDs, tenant IDs, or endpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.fabric import load_fabric_env
from scripts.fabric.deploy_data_agents import deploy_all_data_agents
from scripts.fabric.deploy_fabric_items import (
    build_runtime_placeholders,
    deploy_notebook,
    deploy_ontology,
    deploy_semantic_model,
)
from scripts.fabric.fabric_client import FabricClient

DEFAULT_ITEM_TYPES_IN_SCOPE: tuple[str, ...] = (
    "Notebook",
    "SemanticModel",
    "Ontology",
    "DataAgent",
)


def deploy_via_fabric_cicd(
    *,
    workspace_id: str,
    repository_directory: Path,
    environment: str = "dev",
    item_types: tuple[str, ...] = DEFAULT_ITEM_TYPES_IN_SCOPE,
) -> None:
    """Invoke the official `fabric-cicd` Python package when installed."""
    try:
        from fabric_cicd import FabricWorkspace, append_feature_flag, publish_all_items
    except ImportError as exc:
        raise RuntimeError(
            "The optional `fabric-cicd` package is not installed in this venv. "
            "Install it in a CI runner or use `--engine rest`."
        ) from exc

    append_feature_flag("enable_environment_variable_replacement")
    target_ws = FabricWorkspace(
        workspace_id=workspace_id,
        environment=environment,
        repository_directory=str(repository_directory),
        item_type_in_scope=list(item_types),
    )
    publish_all_items(target_ws)


def deploy_via_rest(fabric_root: Path) -> dict[str, list[str]]:
    """Deploy all Stage 1 Fabric items using the zero-dependency REST client."""
    env = load_fabric_env()
    ws_id = env["FABRIC_WORKSPACE_ID"]
    client = FabricClient()
    placeholders = build_runtime_placeholders(client, env)

    deployed: dict[str, list[str]] = {
        "Notebook": [],
        "SemanticModel": [],
        "Ontology": [],
        "DataAgent": [],
    }
    for nb_dir in sorted((fabric_root / "notebooks").glob("*.Notebook")):
        item = deploy_notebook(client, ws_id, nb_dir, placeholders=placeholders)
        deployed["Notebook"].append(str(item.get("displayName")))

    for sm_dir in sorted((fabric_root / "semantic_models").glob("*.SemanticModel")):
        item = deploy_semantic_model(client, ws_id, sm_dir, placeholders=placeholders)
        deployed["SemanticModel"].append(str(item.get("displayName")))

    for ont_dir in sorted((fabric_root / "ontologies").glob("*.Ontology")):
        item = deploy_ontology(client, ws_id, ont_dir, placeholders=placeholders)
        deployed["Ontology"].append(str(item.get("displayName")))

    da_dir = fabric_root / "data_agents"
    if da_dir.is_dir():
        da_res = deploy_all_data_agents(da_dir)
        deployed["DataAgent"].extend(sorted(da_res.keys()))

    return deployed


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy Fabric workspace items reproducibly.")
    parser.add_argument("--engine", choices=["rest", "fabric-cicd"], default="rest")
    parser.add_argument("--fabric-root", type=Path, default=Path("fabric"))
    parser.add_argument("--environment", default="dev")
    args = parser.parse_args()

    if args.engine == "fabric-cicd":
        env = load_fabric_env()
        deploy_via_fabric_cicd(
            workspace_id=env["FABRIC_WORKSPACE_ID"],
            repository_directory=args.fabric_root,
            environment=args.environment,
        )
        print(json.dumps({"engine": "fabric-cicd", "status": "published"}, indent=2))
    else:
        summary = deploy_via_rest(args.fabric_root)
        print(json.dumps({"engine": "rest", "deployed": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
