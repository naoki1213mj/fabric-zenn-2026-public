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

"""Axis A baseline (A0): intentionally raw Bronze Delta ingestion.

Reads raw Contoso Coffee CSV files from Files/raw/contoso/ without type casting,
deduplication, Excel multi-format normalization, weather residual modeling, or
4-source contradiction reconciliation, and persists them as a0_* Managed Delta
tables with column mapping disabled.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

spark: Any = globals()["spark"]
notebookutils: Any = globals()["notebookutils"]

t0 = time.time()

RAW_BASE = "Files/raw/contoso"

A0_SOURCES: dict[str, list[str]] = {
    "a0_calendar": [f"{RAW_BASE}/00_common/calendar.csv"],
    "a0_stores": [f"{RAW_BASE}/01_retail_ec/stores.csv"],
    "a0_products": [f"{RAW_BASE}/01_retail_ec/products.csv"],
    "a0_product_price_history": [f"{RAW_BASE}/01_retail_ec/product_price_history.csv"],
    "a0_customers": [f"{RAW_BASE}/01_retail_ec/customers.csv"],
    "a0_subscriptions": [f"{RAW_BASE}/01_retail_ec/subscriptions.csv"],
    "a0_store_closures": [f"{RAW_BASE}/01_retail_ec/store_closures.csv"],
    "a0_promotions": [f"{RAW_BASE}/01_retail_ec/promotions.csv"],
    "a0_orders": [
        f"{RAW_BASE}/01_retail_ec/orders/orders_2024.csv",
        f"{RAW_BASE}/01_retail_ec/orders/orders_2025.csv",
        f"{RAW_BASE}/01_retail_ec/orders/orders_2026.csv",
    ],
    "a0_order_lines": [
        f"{RAW_BASE}/01_retail_ec/order_lines/order_lines_2024.csv",
        f"{RAW_BASE}/01_retail_ec/order_lines/order_lines_2025.csv",
        f"{RAW_BASE}/01_retail_ec/order_lines/order_lines_2026.csv",
    ],
    "a0_equipment": [f"{RAW_BASE}/02_manufacturing_iot/equipment.csv"],
    "a0_failure_history": [f"{RAW_BASE}/02_manufacturing_iot/failure_history.csv"],
    "a0_production_lots": [f"{RAW_BASE}/02_manufacturing_iot/production_lots.csv"],
    "a0_departments": [f"{RAW_BASE}/04_hr_attendance/departments.csv"],
    "a0_employees": [f"{RAW_BASE}/04_hr_attendance/employees.csv"],
    "a0_attendance": [f"{RAW_BASE}/04_hr_attendance/attendance.csv"],
    "a0_overtime_requests": [f"{RAW_BASE}/04_hr_attendance/overtime_requests.csv"],
    "a0_resignations": [f"{RAW_BASE}/04_hr_attendance/resignations.csv"],
    "a0_sites": [f"{RAW_BASE}/05_facility_energy/sites.csv"],
    "a0_hvac_settings_log": [f"{RAW_BASE}/05_facility_energy/hvac_settings_log.csv"],
    "a0_energy_usage_30min": [
        f"{RAW_BASE}/05_facility_energy/energy_usage_30min/energy_usage_30min_2024.csv",
        f"{RAW_BASE}/05_facility_energy/energy_usage_30min/energy_usage_30min_2025.csv",
        f"{RAW_BASE}/05_facility_energy/energy_usage_30min/energy_usage_30min_2026.csv",
    ],
    "a0_inquiries": [f"{RAW_BASE}/06_customer_support/inquiries.csv"],
    "a0_app_releases": [f"{RAW_BASE}/08_app_logs/app_releases.csv"],
}

table_counts: dict[str, int] = {}
for table_name, paths in A0_SOURCES.items():
    # Intentionally inferSchema=false (all raw strings, no cleansing/dedup)
    df = (
        spark.read.option("header", "true")
        .option("multiLine", "true")
        .option("escape", '"')
        .option("inferSchema", "false")
        .csv(paths)
    )
    (
        df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(table_name)
    )
    cnt = spark.table(table_name).count()
    table_counts[table_name] = int(cnt)
    print(f"[A0] {table_name}: {cnt:,} rows")

summary = {
    "notebook": "nb_00_load_bronze_a0",
    "tables_written": len(table_counts),
    "table_counts": table_counts,
    "elapsed_sec": round(time.time() - t0, 2),
}

out_dir = Path("/lakehouse/default/Files/eval_outputs")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "a0_load_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print("A0 summary saved:", json.dumps(summary, ensure_ascii=False))
notebookutils.notebook.exit(json.dumps(summary, ensure_ascii=False))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
