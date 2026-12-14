"""Orchestrator to deploy and run Fabric Notebooks, Semantic Model, and Ontologies.

Injects workspace/lakehouse/SQL-endpoint placeholders purely in memory from `.env`
so no sensitive IDs or endpoints ever touch tracked files in `fabric/`.
"""

from __future__ import annotations

import argparse
import base64
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.fabric import STORAGE_API_RESOURCE, get_az_access_token, load_fabric_env
from scripts.fabric.fabric_client import FabricClient, load_directory_parts
from scripts.fabric.upload_to_onelake import download_file_from_onelake

EVAL_SEMANTIC_MODEL_DIR = Path("fabric/semantic_models/sm_contoso_coffee_eval.SemanticModel")
REPORT_SEMANTIC_MODEL_DIR = Path("fabric/semantic_models/sm_contoso_coffee.SemanticModel")
DEFAULT_SEMANTIC_MODEL_NAME = "sm_contoso_coffee"
SEMANTIC_MODEL_VARIANTS: dict[str, Path] = {
    "eval": EVAL_SEMANTIC_MODEL_DIR,
    "report": REPORT_SEMANTIC_MODEL_DIR,
}


def resolve_target_workspace_id(
    env: Mapping[str, str], *, use_repro_workspace: bool = False
) -> str:
    """Resolve target Fabric workspace GUID with fail-closed repro switching."""
    key = "FABRIC_REPRO_WORKSPACE_ID" if use_repro_workspace else "FABRIC_WORKSPACE_ID"
    ws_id = env.get(key, "").strip()
    if not ws_id:
        raise ValueError(
            f"{key} is not set in .env or environment. "
            f"Set {key} before running deployment."
        )
    return ws_id


def resolve_semantic_model_target(
    *,
    variant: str = "eval",
    model_dir: Path | None = None,
    display_name: str | None = None,
) -> tuple[Path, str]:
    """Resolve Semantic Model directory and target workspace displayName.

    - ``variant="eval"`` (default): 16-table evaluation model without
      ``fact_axis_a_eval_results``, deployed as ``sm_contoso_coffee`` unless
      ``display_name`` is explicitly overridden.
    - ``variant="report"``: 17-table Power BI report model including
      ``fact_axis_a_eval_results`` and daily report KPI measures.
    - Explicit ``model_dir`` (``--path`` / ``--model-dir``): uses that directory
      and defaults to its ``.platform`` displayName for backward compatibility.
    """
    if model_dir is not None:
        sm_dir = Path(model_dir)
        if display_name:
            return sm_dir, display_name
        platform = json.loads((sm_dir / ".platform").read_text(encoding="utf-8"))
        return sm_dir, str(platform["metadata"]["displayName"])

    if variant not in SEMANTIC_MODEL_VARIANTS:
        raise ValueError(
            f"Unknown Semantic Model variant {variant!r}; expected one of "
            f"{sorted(SEMANTIC_MODEL_VARIANTS)}."
        )
    return SEMANTIC_MODEL_VARIANTS[variant], display_name or DEFAULT_SEMANTIC_MODEL_NAME


def build_runtime_placeholders(
    client: FabricClient,
    env: Mapping[str, str],
    *,
    workspace_id: str | None = None,
) -> dict[str, str]:
    """Fetch Lakehouse SQL analytics endpoint properties and build placeholder map."""
    ws_id = workspace_id or env["FABRIC_WORKSPACE_ID"]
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


_REPORT_ONLY_TABLE_PART = "definition/tables/fact_axis_a_eval_results.tmdl"


def deploy_semantic_model(
    client: FabricClient,
    workspace_id: str,
    sm_dir: Path,
    *,
    placeholders: dict[str, str],
    display_name_override: str | None = None,
    allow_downgrade: bool = False,
) -> dict[str, Any]:
    """Create or update a Direct Lake Semantic Model from a `.SemanticModel` directory.

    When ``display_name_override`` is provided, updates the in-memory ``.platform``
    payload so ``updateMetadata=True`` targets the requested item name without
    modifying files on disk.

    Refuses to silently downgrade an existing 17-table report model (containing
    ``fact_axis_a_eval_results``) to the 16-table evaluation model unless
    ``allow_downgrade=True``.
    """
    platform = json.loads((sm_dir / ".platform").read_text(encoding="utf-8"))
    source_display_name = str(platform["metadata"]["displayName"])
    display_name = display_name_override or source_display_name
    description = str(platform["metadata"].get("description", ""))
    parts = load_directory_parts(sm_dir, placeholders=placeholders, include_platform=True)

    incoming_has_eval_table = any(p.get("path") == _REPORT_ONLY_TABLE_PART for p in parts)
    if (
        not allow_downgrade
        and not incoming_has_eval_table
        and hasattr(client, "find_item")
        and hasattr(client, "get_item_definition")
    ):
        existing = client.find_item(workspace_id, display_name, "SemanticModel")
        if existing is not None and existing.get("id"):
            live_defn = client.get_item_definition(workspace_id, str(existing["id"]))
            live_paths = {
                str(p.get("path", "")) for p in live_defn.get("definition", {}).get("parts", [])
            }
            if _REPORT_ONLY_TABLE_PART in live_paths:
                raise RuntimeError(
                    f"Refusing to downgrade existing SemanticModel {display_name!r} from the "
                    "17-table report variant (contains fact_axis_a_eval_results) to the 16-table "
                    "evaluation variant. Pass `--allow-downgrade` to overwrite intentionally, or "
                    "`--display-name sm_contoso_coffee_eval` to deploy side-by-side."
                )

    if display_name != source_display_name:
        platform_copy = json.loads(json.dumps(platform))
        platform_copy["metadata"]["displayName"] = display_name
        updated_payload = base64.b64encode(
            (json.dumps(platform_copy, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        ).decode("ascii")
        for part in parts:
            if part.get("path") == ".platform":
                part["payload"] = updated_payload
                break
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
    parser.add_argument("--path", "--model-dir", dest="path", type=Path, default=None)
    parser.add_argument(
        "--variant",
        choices=["eval", "report"],
        default="eval",
        help=(
            "Semantic Model variant for deploy-sm: 'eval' (default, 16-table A2/A3 evaluation "
            "model without fact_axis_a_eval_results) or 'report' (17-table Power BI report model). "
            "Ignored when --path / --model-dir is explicitly supplied."
        ),
    )
    parser.add_argument(
        "--display-name",
        default=None,
        help="Optional target Fabric item displayName override for deploy-sm.",
    )
    parser.add_argument(
        "--allow-downgrade",
        action="store_true",
        help=(
            "Allow deploy-sm --variant eval to overwrite an existing 17-table report "
            "SemanticModel in the workspace."
        ),
    )
    parser.add_argument(
        "--use-repro-workspace",
        action="store_true",
        help="Target FABRIC_REPRO_WORKSPACE_ID instead of FABRIC_WORKSPACE_ID.",
    )
    parser.add_argument("--download-out", type=Path, default=None)
    args = parser.parse_args()

    env = load_fabric_env()
    ws_id = resolve_target_workspace_id(env, use_repro_workspace=args.use_repro_workspace)
    lh_id = env["FABRIC_LAKEHOUSE_ID"]
    client = FabricClient()
    placeholders = build_runtime_placeholders(client, env, workspace_id=ws_id)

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
        sm_dir, target_display_name = resolve_semantic_model_target(
            variant=args.variant,
            model_dir=args.path,
            display_name=args.display_name,
        )
        client.sync_sql_endpoint_metadata(ws_id, lh_id)
        item = deploy_semantic_model(
            client,
            ws_id,
            sm_dir,
            placeholders=placeholders,
            display_name_override=target_display_name,
            allow_downgrade=args.allow_downgrade,
        )
        refresh = client.refresh_semantic_model(ws_id, str(item["id"]))
        print(
            json.dumps(
                {
                    "variant": "custom" if args.path is not None else args.variant,
                    "source_dir": sm_dir.as_posix(),
                    "item_name": target_display_name,
                    "refresh": refresh,
                },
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
