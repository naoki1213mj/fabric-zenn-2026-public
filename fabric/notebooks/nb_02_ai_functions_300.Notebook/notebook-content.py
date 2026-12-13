# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse": "{{LAKEHOUSE_ID}}",
# META       "default_lakehouse_name": "lh_contoso_coffee",
# META       "default_lakehouse_workspace_id": "{{WORKSPACE_ID}}"
# META     }
# META   }
# META }

# CELL ********************

"""Evaluate Fabric AI Functions on the 300-item audited inquiry gold set.

Runs up to 3 configurations sequentially, capturing exact status, timing,
token/CU stats, and JSONL predictions to Files/eval_outputs/:
  1. Built-in Fabric AI Functions endpoint (default gpt-5-mini)
     - Uses pandas AI Functions (`synapse.ml.aifunc`) when `nest_asyncio` is
       available, with PySpark AI Functions (`synapse.ml.spark.aifunc`) fallback.
  2. Custom Microsoft Foundry endpoint (gpt-6.1-terra, Entra keyless token)
  3. Custom Microsoft Foundry endpoint (gpt-6-luna, Entra keyless token)

If built-in AI Functions fails due to tenant settings (e.g., cross-geo AI
processing switch), records the exact error cleanly without altering tenant
settings and proceeds with custom Microsoft Foundry runs.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

spark: Any = globals()["spark"]
notebookutils: Any = globals()["notebookutils"]

FOUNDRY_OPENAI_ENDPOINT = "{{FOUNDRY_OPENAI_ENDPOINT}}"
FOUNDRY_MODEL_MINI = "{{FOUNDRY_MODEL_MINI}}"
FOUNDRY_MODEL_NANO = "{{FOUNDRY_MODEL_NANO}}"

OFFICIAL_CATEGORIES = [
    "配送・お届け",
    "商品のお問い合わせ",
    "注文・決済",
    "定期便",
    "アプリ・会員",
    "ご意見・ご要望",
    "返品・交換",
    "商品品質",
    "店舗",
    "法人・大口",
    "その他",
]

OUT_DIR = Path("/lakehouse/default/Files/eval_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load 300 gold IDs, inquiry texts, and authoritative store/product catalogs
# ---------------------------------------------------------------------------
gold_path = Path("/lakehouse/default/Files/gold_parquet/inquiry_gold_300.jsonl")
gold_rows = [
    json.loads(line)
    for line in gold_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
gold_ids = [str(r["inquiry_id"]) for r in gold_rows]
gold_id_set = set(gold_ids)

inq_path = Path("/lakehouse/default/Files/raw/contoso/06_customer_support/inquiries.jsonl")
inq_map: dict[str, dict[str, Any]] = {}
for line in inq_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    iid = str(rec["inquiry_id"])
    if iid in gold_id_set:
        inq_map[iid] = rec

stores_df = pd.read_csv("/lakehouse/default/Files/raw/contoso/01_retail_ec/stores.csv")
retail_stores = stores_df[stores_df["store_type"] == "直営店"]
store_catalog = "\n".join(
    f"  - {r['store_id']}: {r['store_name']}"
    for _, r in retail_stores.sort_values("store_id").iterrows()
)

products_df = pd.read_csv("/lakehouse/default/Files/raw/contoso/01_retail_ec/products.csv")
product_catalog = "\n".join(
    f"  - {r['product_id']}: {r['product_name']}"
    for _, r in products_df.sort_values("product_id").iterrows()
)

base_df = pd.DataFrame(
    [
        {
            "inquiry_id": iid,
            "inquiry_text": (
                f"Subject: {inq_map[iid].get('subject') or ''}\n"
                f"Body: {inq_map[iid].get('body') or ''}"
            ),
        }
        for iid in gold_ids
    ]
)
print(f"Loaded {len(base_df)} gold inquiries for Fabric AI Functions benchmark.")

PROMPT_TEMPLATE = (
    "You are an entity extraction engine for Contoso Coffee customer inquiries. "
    "Extract ONLY identifiers and unambiguous entities evidenced in the inquiry "
    "below. Resolve explicit store names (including colloquial forms like '新宿のお店'), "
    "POS order store prefixes (S##-...), and unambiguous product names or abbreviations "
    "to their canonical IDs using the authoritative catalogs below. "
    "Never fabricate order_ids, lot_nos, partial_lot_nos, store_ids, or product_ids "
    "when absent or ambiguous (do not guess between 200g and 500g when only bare "
    "'ハウスブレンド' or 'ディープロースト' appears).\n\n"
    "Return a single strict JSON object with keys:\n"
    '  - "order_ids": array of strings (S##-YYMMDD-####, ECYYMMDD-#####, SBYYMMDD-#####)\n'
    '  - "lot_nos": array of strings (LYYMMDD-{R1|R2|D|O|P}-##)\n'
    '  - "partial_lot_nos": array of strings (YYMMDD-{R1|R2|D|O|P})\n'
    '  - "store_ids": array of strings (S01..S16)\n'
    '  - "product_ids": array of strings (P001..P103)\n'
    '  - "has_implicit_purchase_ref": boolean (true if referring to a specific past order/'
    'delivery without explicit order_id)\n'
    '  - "predicted_category": one of '
    + json.dumps(OFFICIAL_CATEGORIES, ensure_ascii=False)
    + "\n\n"
    "Authoritative Store Catalog:\n" + store_catalog + "\n\n"
    "Authoritative Product Catalog:\n" + product_catalog + "\n\n"
    "Inquiry:\n{inquiry_text}"
)


def _parse_json_response(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    txt = str(raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return {
        "order_ids": [],
        "lot_nos": [],
        "partial_lot_nos": [],
        "store_ids": [],
        "product_ids": [],
        "has_implicit_purchase_ref": None,
        "predicted_category": None,
        "_parse_error": txt[:200],
    }


def _save_predictions(
    run_name: str,
    df_ids: list[str],
    raw_responses: list[Any],
    classify_preds: list[Any] | None = None,
) -> dict[str, Any]:
    out_path = OUT_DIR / f"ai_functions_{run_name}.jsonl"
    parse_errors = 0
    lines: list[str] = []
    for idx, (iid, raw) in enumerate(zip(df_ids, raw_responses, strict=True)):
        parsed = _parse_json_response(raw)
        if "_parse_error" in parsed:
            parse_errors += 1
        rec = {
            "inquiry_id": iid,
            "order_ids": parsed.get("order_ids") or [],
            "lot_nos": parsed.get("lot_nos") or [],
            "partial_lot_nos": parsed.get("partial_lot_nos") or [],
            "store_ids": parsed.get("store_ids") or [],
            "product_ids": parsed.get("product_ids") or [],
            "has_implicit_purchase_ref": parsed.get("has_implicit_purchase_ref"),
            "predicted_category": parsed.get("predicted_category"),
        }
        if classify_preds is not None:
            rec["ai_classify_category"] = (
                str(classify_preds[idx]) if classify_preds[idx] is not None else None
            )
            if not rec["predicted_category"]:
                rec["predicted_category"] = rec["ai_classify_category"]
        lines.append(json.dumps(rec, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"output_file": out_path.name, "rows": len(lines), "parse_errors": parse_errors}


def _ensure_package(import_name: str, pip_spec: str) -> str:
    try:
        mod = __import__(import_name)
        if import_name == "nest_asyncio":
            mod.apply()
        return "already_installed"
    except ImportError:
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", pip_spec],
                timeout=180,
            )
            mod = __import__(import_name)
            if import_name == "nest_asyncio":
                mod.apply()
            return "installed"
        except Exception as exc:
            return f"failed:{exc}"


def run_builtin_pyspark_fallback(run_name: str, model_name: str) -> dict[str, Any]:
    """Zero-extra-package PySpark AI Functions path for Fabric Runtime 2.0."""
    import synapse.ml.spark.aifunc as spark_aifunc

    t0 = time.time()
    try:
        spark_aifunc.default_conf.set_deployment_name(model_name)
        spark_aifunc.default_conf.set_reasoning_effort("low")
        if hasattr(spark_aifunc.default_conf, "reset_temperature"):
            spark_aifunc.default_conf.reset_temperature()
        sdf = spark.createDataFrame(base_df).repartition(8)
        sdf_out = sdf.ai.generate_response(
            prompt=PROMPT_TEMPLATE,
            response_format="json_object",
            output_col="extracted_json",
        )
        rows = sdf_out.select("inquiry_id", "extracted_json").collect()
        ids = [str(r["inquiry_id"]) for r in rows]
        resps = [r["extracted_json"] for r in rows]
        saved = _save_predictions(run_name, ids, resps)
        return {
            "run_name": run_name,
            "model": model_name,
            "mode": "builtin_fabric_pyspark",
            "status": "SUCCEEDED",
            "elapsed_sec": round(time.time() - t0, 2),
            **saved,
        }
    except Exception as exc:
        return {
            "run_name": run_name,
            "model": model_name,
            "mode": "builtin_fabric_pyspark",
            "status": "FAILED",
            "elapsed_sec": round(time.time() - t0, 2),
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:1500],
            "traceback_tail": traceback.format_exc()[-1500:],
        }


def run_aifunc_benchmark(
    run_name: str,
    *,
    model_name: str,
    use_custom_foundry: bool,
    concurrency: int = 30,
    run_classify_check: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    try:
        import synapse.ml.aifunc as aifunc
        if use_custom_foundry:
            import httpx
            from openai import OpenAI

            bearer = notebookutils.credentials.getToken("https://cognitiveservices.azure.com")
            base_url = FOUNDRY_OPENAI_ENDPOINT.rstrip("/") + "/openai/v1"
            client = OpenAI(
                base_url=base_url,
                api_key=bearer,
                http_client=httpx.Client(),
                max_retries=getattr(aifunc, "DEFAULT_MAX_RETRIES", 3),
            )
            aifunc.setup(client)
            aifunc.default_conf.model_deployment_name = model_name
            aifunc.default_conf.api_type = "responses"
            aifunc.default_conf.reasoning_effort = "low"
            aifunc.default_conf.temperature = None
        else:
            # Built-in Fabric endpoint (default gpt-5-mini)
            aifunc.default_conf.model_deployment_name = model_name
            aifunc.default_conf.api_type = "responses"
            aifunc.default_conf.reasoning_effort = "low"
            aifunc.default_conf.temperature = None

        aifunc.default_conf.concurrency = concurrency
        aifunc.default_conf.progress_bar_mode = "stats"

        df_work = base_df.copy()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            df_work["extracted_json"] = df_work.ai.generate_response(
                prompt=PROMPT_TEMPLATE,
                response_format="json_object",
            )
        gen_stats_tail = (buf_err.getvalue() + "\n" + buf_out.getvalue()).strip()[-600:]
        classify_vals: list[Any] | None = None
        classify_stats_tail = ""
        if run_classify_check:
            buf_out2 = io.StringIO()
            buf_err2 = io.StringIO()
            with contextlib.redirect_stdout(buf_out2), contextlib.redirect_stderr(buf_err2):
                df_work["ai_classify_cat"] = df_work["inquiry_text"].ai.classify(
                    *OFFICIAL_CATEGORIES
                )
                classify_vals = df_work["ai_classify_cat"].tolist()
            classify_stats_tail = (buf_err2.getvalue() + "\n" + buf_out2.getvalue()).strip()[-600:]

        saved = _save_predictions(
            run_name,
            df_work["inquiry_id"].tolist(),
            df_work["extracted_json"].tolist(),
            classify_preds=classify_vals,
        )
        elapsed = round(time.time() - t0, 2)
        return {
            "run_name": run_name,
            "model": model_name,
            "mode": "custom_foundry" if use_custom_foundry else "builtin_fabric",
            "status": "SUCCEEDED",
            "elapsed_sec": elapsed,
            **saved,
            "generate_response_stats_tail": gen_stats_tail,
            "classify_stats_tail": classify_stats_tail,
        }
    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        err_msg = re.sub(
            r"https://[a-z0-9.-]+\.(?:openai\.azure\.com|services\.ai\.azure\.com)",
            "https://<REDACTED_HOST>",
            str(exc),
            flags=re.IGNORECASE,
        )
        tb_tail = re.sub(
            r"https://[a-z0-9.-]+\.(?:openai\.azure\.com|services\.ai\.azure\.com)",
            "https://<REDACTED_HOST>",
            traceback.format_exc(),
            flags=re.IGNORECASE,
        )
        return {
            "run_name": run_name,
            "model": model_name,
            "mode": "custom_foundry" if use_custom_foundry else "builtin_fabric",
            "status": "FAILED",
            "elapsed_sec": elapsed,
            "error_type": type(exc).__name__,
            "error_message": err_msg[:1200],
            "traceback_tail": tb_tail[-1200:],
            "progress_stats_tail": (buf_err.getvalue() + "\n" + buf_out.getvalue()).strip()[-800:],
        }


nest_status = _ensure_package("nest_asyncio", "nest_asyncio")
openai_status = _ensure_package("openai", "openai>=1.99.5,<2.0.0")
print("Package setup:", {"nest_asyncio": nest_status, "openai": openai_status})

results: list[dict[str, Any]] = []

# Run 1: Built-in Fabric AI Functions (default gpt-5-mini) + ai.classify check
print("=== Starting Run 1: Built-in Fabric AI Functions (gpt-5-mini) ===")
if nest_status in {"already_installed", "installed"}:
    r_builtin = run_aifunc_benchmark(
        "builtin_gpt5_mini",
        model_name="gpt-5-mini",
        use_custom_foundry=False,
        concurrency=30,
        run_classify_check=True,
    )
    if r_builtin["status"] != "SUCCEEDED" and "nest_asyncio" in r_builtin.get("error_message", ""):
        r_builtin = run_builtin_pyspark_fallback("builtin_gpt5_mini", "gpt-5-mini")
else:
    r_builtin = run_builtin_pyspark_fallback("builtin_gpt5_mini", "gpt-5-mini")
results.append(r_builtin)
print("Run 1 status:", r_builtin["status"], "elapsed:", r_builtin["elapsed_sec"])

# Run 2: Custom Microsoft Foundry (gpt-6.1-terra via Entra keyless)
if FOUNDRY_OPENAI_ENDPOINT and not FOUNDRY_OPENAI_ENDPOINT.startswith("{{"):
    print(f"=== Starting Run 2: Custom Foundry ({FOUNDRY_MODEL_MINI}) ===")
    r_terra = run_aifunc_benchmark(
        "custom_gpt61_terra",
        model_name=FOUNDRY_MODEL_MINI,
        use_custom_foundry=True,
        concurrency=20,
        run_classify_check=False,
    )
    results.append(r_terra)
    print("Run 2 status:", r_terra["status"], "elapsed:", r_terra["elapsed_sec"])

    print(f"=== Starting Run 3: Custom Foundry ({FOUNDRY_MODEL_NANO}) ===")
    r_luna = run_aifunc_benchmark(
        "custom_gpt6_luna",
        model_name=FOUNDRY_MODEL_NANO,
        use_custom_foundry=True,
        concurrency=20,
        run_classify_check=False,
    )
    results.append(r_luna)
    print("Run 3 status:", r_luna["status"], "elapsed:", r_luna["elapsed_sec"])

summary = {
    "notebook": "nb_02_ai_functions_300",
    "runs": results,
}
(OUT_DIR / "ai_functions_benchmark_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print("Saved ai_functions_benchmark_summary.json")
failed_runs = [r["run_name"] for r in results if r.get("status") != "SUCCEEDED"]
if failed_runs:
    raise RuntimeError(
        f"Fabric AI Functions benchmark had failed run(s): {failed_runs}; "
        "see Files/eval_outputs/ai_functions_benchmark_summary.json"
    )
notebookutils.notebook.exit(
    json.dumps(
        {
            "runs": [
                {"run_name": r["run_name"], "status": r["status"], "elapsed_sec": r["elapsed_sec"]}
                for r in results
            ]
        },
        ensure_ascii=False,
    )
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
