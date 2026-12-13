"""Orchestrator to deploy and run Fabric Notebooks, Semantic Model, and Ontologies.

Injects workspace/lakehouse/SQL-endpoint placeholders purely in memory from `.env`
so no sensitive IDs or endpoints ever touch tracked files in `fabric/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.fabric import STORAGE_API_RESOURCE, get_az_access_token, load_fabric_env
from scripts.fabric.fabric_client import FabricClient, load_directory_parts
from scripts.fabric.upload_to_onelake import download_file_from_onelake


def build_runtime_placeholders(client: FabricClient, env: dict[str, str]) -> dict[str, str]:
    """Fetch Lakehouse SQL analytics endpoint properties and build placeholder map."""
    ws_id = env["FABRIC_WORKSPACE_ID"]
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    lh = client.get_lakehouse(ws_id, lh_id)
    props = lh.get("properties", {})
    sql_ep = props.get("sqlEndpointProperties", {})
    sql_conn = str(sql_ep.get("connectionString", ""))
    sql_id = str(sql_ep.get("id", ""))
    lh_name = str(lh.get("displayName", "lh_contoso_coffee"))
    return {
        "WORKSPACE_ID": ws_id,
        "LAKEHOUSE_ID": lh_id,
        "LAKEHOUSE_NAME": lh_name,
        "SQL_ENDPOINT_SERVER": sql_conn,
        "SQL_ENDPOINT_ID": sql_id,
        "SQL_ENDPOINT_DATABASE": lh_name,
        "ONELAKE_URL": f"https://onelake.dfs.fabric.microsoft.com/{ws_id}/{lh_id}",
        "FOUNDRY_OPENAI_ENDPOINT": env.get("FOUNDRY_OPENAI_ENDPOINT", ""),
        "FOUNDRY_MODEL_MINI": env.get("FOUNDRY_MODEL_DEPLOYMENT_MINI", "gpt-6.1-terra"),
        "FOUNDRY_MODEL_NANO": env.get("FOUNDRY_MODEL_DEPLOYMENT_NANO", "gpt-6-luna"),
    }


def deploy_notebook(
    client: FabricClient,
    workspace_id: str,
    notebook_dir: Path,
    *,
    placeholders: dict[str, str],
) -> dict[str, Any]:
    """Create or update a Fabric Notebook from a `.Notebook` directory."""
    platform = json.loads((notebook_dir / ".platform").read_text(encoding="utf-8"))
    display_name = str(platform["metadata"]["displayName"])
    description = str(platform["metadata"].get("description", ""))
    parts = load_directory_parts(notebook_dir, placeholders=placeholders, include_platform=True)
    return client.create_or_update_item(
        workspace_id,
        display_name,
        "Notebook",
        parts=parts,
        description=description,
        definition_format="fabricGitSource",
        update_metadata=True,
    )


def deploy_semantic_model(
    client: FabricClient,
    workspace_id: str,
    sm_dir: Path,
    *,
    placeholders: dict[str, str],
) -> dict[str, Any]:
    """Create or update a Direct Lake Semantic Model from a `.SemanticModel` directory."""
    platform = json.loads((sm_dir / ".platform").read_text(encoding="utf-8"))
    display_name = str(platform["metadata"]["displayName"])
    description = str(platform["metadata"].get("description", ""))
    parts = load_directory_parts(sm_dir, placeholders=placeholders, include_platform=True)
    return client.create_or_update_item(
        workspace_id,
        display_name,
        "SemanticModel",
        parts=parts,
        description=description,
        update_metadata=True,
    )


def deploy_ontology(
    client: FabricClient,
    workspace_id: str,
    ont_dir: Path,
    *,
    placeholders: dict[str, str],
) -> dict[str, Any]:
    """Create or update a new-experience TMDL Ontology from a `.Ontology` directory."""
    platform = json.loads((ont_dir / ".platform").read_text(encoding="utf-8"))
    display_name = str(platform["metadata"]["displayName"])
    description = str(platform["metadata"].get("description", ""))
    parts = load_directory_parts(ont_dir, placeholders=placeholders, include_platform=True)
    return client.create_or_update_item(
        workspace_id,
        display_name,
        "Ontology",
        parts=parts,
        description=description,
        update_metadata=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy and execute Fabric items.")
    parser.add_argument(
        "action",
        choices=["deploy-run-a0", "deploy-run-a1", "deploy-run-ai", "deploy-sm", "deploy-ont"],
    )
    parser.add_argument("--path", type=Path, default=None)
    parser.add_argument("--download-out", type=Path, default=None)
    args = parser.parse_args()

    env = load_fabric_env()
    ws_id = env["FABRIC_WORKSPACE_ID"]
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    client = FabricClient()
    placeholders = build_runtime_placeholders(client, env)

    if args.action == "deploy-run-a0":
        nb_dir = args.path or Path("fabric/notebooks/nb_00_load_bronze_a0.Notebook")
        item = deploy_notebook(client, ws_id, nb_dir, placeholders=placeholders)
        job = client.run_notebook(
            ws_id,
            str(item["id"]),
            default_lakehouse_id=lh_id,
            default_lakehouse_name=placeholders["LAKEHOUSE_NAME"],
        )
        print(
            json.dumps(
                {"item_name": item.get("displayName"), "job": job},
                ensure_ascii=False,
                indent=2,
            )
        )
        if job.get("status") != "Completed":
            raise SystemExit(1)
        if args.download_out:
            download_file_from_onelake(
                workspace_id=ws_id,
                lakehouse_id=lh_id,
                remote_rel_path="Files/eval_outputs/a0_load_summary.json",
                local_path=args.download_out,
                token=get_az_access_token(STORAGE_API_RESOURCE),
            )
    elif args.action == "deploy-run-a1":
        nb_dir = args.path or Path("fabric/notebooks/nb_01_build_gold_a1.Notebook")
        item = deploy_notebook(client, ws_id, nb_dir, placeholders=placeholders)
        job = client.run_notebook(
            ws_id,
            str(item["id"]),
            default_lakehouse_id=lh_id,
            default_lakehouse_name=placeholders["LAKEHOUSE_NAME"],
        )
        print(
            json.dumps(
                {"item_name": item.get("displayName"), "job": job},
                ensure_ascii=False,
                indent=2,
            )
        )
        if job.get("status") != "Completed":
            raise SystemExit(1)
        if args.download_out:
            download_file_from_onelake(
                workspace_id=ws_id,
                lakehouse_id=lh_id,
                remote_rel_path="Files/eval_outputs/a1_parity_report.json",
                local_path=args.download_out,
                token=get_az_access_token(STORAGE_API_RESOURCE),
            )
    elif args.action == "deploy-run-ai":
        nb_dir = args.path or Path("fabric/notebooks/nb_02_ai_functions_300.Notebook")
        item = deploy_notebook(client, ws_id, nb_dir, placeholders=placeholders)
        job = client.run_notebook(
            ws_id,
            str(item["id"]),
            default_lakehouse_id=lh_id,
            default_lakehouse_name=placeholders["LAKEHOUSE_NAME"],
        )
        print(
            json.dumps(
                {"item_name": item.get("displayName"), "job": job},
                ensure_ascii=False,
                indent=2,
            )
        )
        if job.get("status") != "Completed":
            raise SystemExit(1)
    elif args.action == "deploy-sm":
        sm_dir = args.path or Path("fabric/semantic_models/sm_contoso_coffee.SemanticModel")
        client.sync_sql_endpoint_metadata(ws_id, lh_id)
        item = deploy_semantic_model(client, ws_id, sm_dir, placeholders=placeholders)
        refresh = client.refresh_semantic_model(ws_id, str(item["id"]))
        print(
            json.dumps(
                {"item_name": item.get("displayName"), "refresh": refresh},
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.action == "deploy-ont":
        ont_dir = args.path or Path("fabric/ontologies/ont_spike_g0.Ontology")
        item = deploy_ontology(client, ws_id, ont_dir, placeholders=placeholders)
        defn = client.get_item_definition(ws_id, str(item["id"]))
        parts_paths = [p.get("path") for p in defn.get("definition", {}).get("parts", [])]
        print(
            json.dumps(
                {
                    "item_name": item.get("displayName"),
                    "part_count": len(parts_paths),
                    "parts": parts_paths,
                },
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
