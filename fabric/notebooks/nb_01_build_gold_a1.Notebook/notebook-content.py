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

"""Axis A (A1): Build Fabric IQ Ontology-compatible Gold Delta tables + G0 Spike 1 tables.

Guarantees:
- ASCII English snake_case table/column names
- Managed Delta tables with column mapping disabled
- Primary key columns typed string or integer (no float/bool/complex types)
- 100% numeric parity assertion against local_parity_baseline.json when present
  (skips parity comparison with an explicit warning if the baseline file is absent)
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

spark: Any = globals()["spark"]
notebookutils: Any = globals()["notebookutils"]

t0 = time.time()

RAW_BASE = "Files/raw/contoso"
GOLD_PQ_BASE = "Files/gold_parquet"
SNAKE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def write_gold_table(df: DataFrame, table_name: str) -> int:
    """Validate snake_case columns and primitive types, then write Managed Delta."""
    if not SNAKE_RE.fullmatch(table_name):
        raise ValueError(f"Non-snake_case table name: {table_name}")
    for field in df.schema.fields:
        if not SNAKE_RE.fullmatch(field.name):
            raise ValueError(f"Non-snake_case column {field.name!r} in {table_name}")
        if isinstance(field.dataType, (T.StructType, T.ArrayType, T.MapType, T.BinaryType)):
            raise ValueError(
                f"Disallowed complex/binary type {field.dataType} on {table_name}.{field.name}"
            )
        if isinstance(field.dataType, T.NullType):
            df = df.withColumn(field.name, F.col(field.name).cast("string"))

    (
        df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(table_name)
    )
    cnt = int(spark.table(table_name).count())
    print(f"[A1] {table_name}: {cnt:,} rows")
    return cnt


table_counts: dict[str, int] = {}

# ---------------------------------------------------------------------------
# 1. Pre-validated Gold Parquets from local pipelines
# ---------------------------------------------------------------------------
PARQUET_TO_TABLE: dict[str, str] = {
    "dim_store_date.parquet": "dim_store_date",
    "fact_store_daily_reconciliation.parquet": "fact_store_daily_reconciliation",
    "gold_daily_store_reports.parquet": "fact_daily_store_reports",
    "gold_daily_report_revisions.parquet": "fact_daily_report_revisions",
    "gold_purchase_order_lines.parquet": "fact_purchase_order_lines",
    "gold_app_events.parquet": "fact_app_events",
    "gold_app_payment_funnel.parquet": "fact_app_checkout_funnel",
    "jma_daily_observations.parquet": "fact_jma_daily_observations",
    "fact_weather_sales_residual.parquet": "fact_weather_sales_residual",
    "text_entity_link.parquet": "text_entity_link",
}

for pq_file, tbl_name in PARQUET_TO_TABLE.items():
    df_pq = spark.read.parquet(f"{GOLD_PQ_BASE}/{pq_file}")
    table_counts[tbl_name] = write_gold_table(df_pq, tbl_name)

# ---------------------------------------------------------------------------
# 2. Core Dimensions from Contoso raw master CSVs
# ---------------------------------------------------------------------------
dim_store = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/01_retail_ec/stores.csv")
    .select(
        F.col("store_id").cast("string"),
        F.col("store_name").cast("string"),
        F.col("store_type").cast("string"),
        F.col("area_type").cast("string"),
        F.col("prefecture").cast("string"),
        F.col("city").cast("string"),
        F.col("latitude").cast("double"),
        F.col("longitude").cast("double"),
        F.col("open_date").cast("string"),
        F.col("close_date").cast("string"),
        F.col("open_time").cast("string"),
        F.col("close_time").cast("string"),
        F.col("seat_count").cast("int"),
        F.col("floor_area_m2").cast("double"),
        F.col("jma_station_name").cast("string"),
        F.col("jma_prec_no").cast("int"),
        F.col("jma_block_no").cast("int"),
    )
)
table_counts["dim_store"] = write_gold_table(dim_store, "dim_store")

dim_product = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/01_retail_ec/products.csv")
    .select(
        F.col("product_id").cast("string"),
        F.col("product_name").cast("string"),
        F.col("category").cast("string"),
        F.col("subcategory").cast("string"),
        F.col("size").cast("string"),
        F.col("sales_channel").cast("string"),
        F.col("serving_temp").cast("string"),
        F.col("launch_price").cast("double"),
        F.col("current_price").cast("double"),
        F.col("unit_cost").cast("double"),
        F.col("tax_category").cast("string"),
        F.col("launch_date").cast("string"),
        F.col("end_date").cast("string"),
        F.col("sales_season").cast("string"),
        F.col("lot_managed").cast("boolean"),
    )
)
table_counts["dim_product"] = write_gold_table(dim_product, "dim_product")

dim_calendar = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/00_common/calendar.csv")
    .select(
        F.col("date").cast("string"),
        F.col("year").cast("int"),
        F.col("month").cast("int"),
        F.col("day").cast("int"),
        F.col("year_month").cast("string"),
        F.col("weekday_num").cast("int"),
        F.col("weekday_ja").cast("string"),
        F.col("is_weekend").cast("boolean"),
        F.col("is_holiday").cast("boolean"),
        F.col("holiday_name").cast("string"),
        F.col("is_business_day").cast("boolean"),
        F.col("fiscal_year").cast("int"),
        F.col("fiscal_quarter").cast("string"),
        F.col("week_start_date").cast("string"),
        F.col("season").cast("string"),
    )
)
table_counts["dim_calendar"] = write_gold_table(dim_calendar, "dim_calendar")

dim_equipment = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/02_manufacturing_iot/equipment.csv")
    .select(
        F.col("equipment_id").cast("string"),
        F.col("equipment_name").cast("string"),
        F.col("equipment_type").cast("string"),
        F.col("line").cast("string"),
        F.col("site_id").cast("string"),
        F.col("manufacturer").cast("string"),
        F.col("model").cast("string"),
        F.col("install_date").cast("string"),
        F.col("rated_power_kw").cast("double"),
        F.col("fuel").cast("string"),
        F.col("criticality").cast("string"),
        F.col("pm_interval_days").cast("int"),
    )
)
table_counts["dim_equipment"] = write_gold_table(dim_equipment, "dim_equipment")

dim_department = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/04_hr_attendance/departments.csv")
    .select(
        F.col("department_id").cast("string"),
        F.col("department_name").cast("string"),
        F.col("division").cast("string"),
        F.col("site_id").cast("string"),
        F.col("parent_department_id").cast("string"),
        F.col("established_date").cast("string"),
        F.col("abolished_date").cast("string"),
    )
)
table_counts["dim_department"] = write_gold_table(dim_department, "dim_department")

dim_employee = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/04_hr_attendance/employees.csv")
    .select(
        F.col("employee_id").cast("string"),
        F.col("last_name").cast("string"),
        F.col("first_name").cast("string"),
        F.col("gender").cast("string"),
        F.col("hire_date").cast("string"),
        F.col("hire_type").cast("string"),
        F.col("employment_type").cast("string"),
        F.col("department_id").cast("string"),
        F.col("site_id").cast("string"),
        F.col("job_title").cast("string"),
        F.col("grade").cast("string"),
        F.col("status").cast("string"),
        F.col("termination_date").cast("string"),
    )
)
table_counts["dim_employee"] = write_gold_table(dim_employee, "dim_employee")

dim_site = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/05_facility_energy/sites.csv")
    .select(
        F.col("site_id").cast("string"),
        F.col("site_name").cast("string"),
        F.col("site_type").cast("string"),
        F.col("prefecture").cast("string"),
        F.col("city").cast("string"),
        F.col("floor_area_m2").cast("double"),
        F.col("open_date").cast("string"),
        F.col("close_date").cast("string"),
        F.col("jma_station_name").cast("string"),
        F.col("jma_prec_no").cast("int"),
        F.col("jma_block_no").cast("int"),
    )
)
table_counts["dim_site"] = write_gold_table(dim_site, "dim_site")

# ---------------------------------------------------------------------------
# 3. Core Fact Tables from Contoso raw CSVs / JSONL
# ---------------------------------------------------------------------------
fact_pos_orders = (
    spark.read.option("header", "true")
    .csv(
        [
            f"{RAW_BASE}/01_retail_ec/orders/orders_2024.csv",
            f"{RAW_BASE}/01_retail_ec/orders/orders_2025.csv",
            f"{RAW_BASE}/01_retail_ec/orders/orders_2026.csv",
        ]
    )
    .select(
        F.col("order_id").cast("string"),
        F.col("order_datetime").cast("string"),
        F.substring(F.col("order_datetime"), 1, 10).alias("order_date"),
        F.substring(F.col("order_datetime"), 1, 7).alias("year_month"),
        F.col("channel").cast("string"),
        F.col("store_id").cast("string"),
        F.col("customer_id").cast("string"),
        F.col("device").cast("string"),
        F.col("eat_in").cast("boolean"),
        F.col("payment_method").cast("string"),
        F.col("item_count").cast("int"),
        F.col("subtotal_excl_tax").cast("double"),
        F.col("discount_total").cast("double"),
        F.col("tax_total").cast("double"),
        F.col("shipping_fee").cast("double"),
        F.col("total_incl_tax").cast("double"),
        F.col("coupon_code").cast("string"),
        F.col("promotion_code").cast("string"),
        F.col("order_status").cast("string"),
        (F.col("order_status") == F.lit("完了")).alias("is_completed"),
        F.col("shipping_prefecture").cast("string"),
        F.col("shipped_date").cast("string"),
        F.col("promised_delivery_date").cast("string"),
        F.col("delivered_date").cast("string"),
        F.col("returned_date").cast("string"),
        F.when(
            F.col("delivered_date").isNotNull() & F.col("promised_delivery_date").isNotNull(),
            F.col("delivered_date") > F.col("promised_delivery_date"),
        )
        .otherwise(F.lit(False))
        .alias("is_delivery_delayed"),
    )
)
table_counts["fact_pos_orders"] = write_gold_table(fact_pos_orders, "fact_pos_orders")

fact_pos_order_lines = (
    spark.read.option("header", "true")
    .csv(
        [
            f"{RAW_BASE}/01_retail_ec/order_lines/order_lines_2024.csv",
            f"{RAW_BASE}/01_retail_ec/order_lines/order_lines_2025.csv",
            f"{RAW_BASE}/01_retail_ec/order_lines/order_lines_2026.csv",
        ]
    )
    .select(
        F.col("order_line_id").cast("string"),
        F.col("order_id").cast("string"),
        F.col("line_no").cast("int"),
        F.col("product_id").cast("string"),
        F.col("quantity").cast("int"),
        F.col("unit_price").cast("double"),
        F.col("discount_amount").cast("double"),
        F.col("line_subtotal").cast("double"),
        F.col("tax_rate").cast("double"),
        F.col("tax_amount").cast("double"),
        F.col("line_total").cast("double"),
    )
)
table_counts["fact_pos_order_lines"] = write_gold_table(
    fact_pos_order_lines, "fact_pos_order_lines"
)

fact_price_history = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/01_retail_ec/product_price_history.csv")
    .select(
        F.col("price_id").cast("string"),
        F.col("product_id").cast("string"),
        F.col("valid_from").cast("string"),
        F.col("valid_to").cast("string"),
        F.col("unit_price").cast("double"),
    )
)
table_counts["fact_price_history"] = write_gold_table(fact_price_history, "fact_price_history")

fact_subscriptions = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/01_retail_ec/subscriptions.csv")
    .select(
        F.col("subscription_id").cast("string"),
        F.col("customer_id").cast("string"),
        F.col("product_id").cast("string"),
        F.col("start_date").cast("string"),
        F.col("billing_day").cast("int"),
        F.col("status").cast("string"),
        F.col("cancel_date").cast("string"),
        F.col("cancel_reason").cast("string"),
        F.col("skip_count").cast("int"),
    )
)
table_counts["fact_subscriptions"] = write_gold_table(fact_subscriptions, "fact_subscriptions")

fact_production_lots = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/02_manufacturing_iot/production_lots.csv")
    .select(
        F.col("lot_id").cast("string"),
        F.col("product_id").cast("string"),
        F.col("production_date").cast("string"),
        F.col("equipment_id").cast("string"),
        F.col("shift").cast("string"),
        F.col("produced_qty").cast("int"),
        F.col("defect_qty").cast("int"),
        F.col("qc_result").cast("string"),
        F.col("roast_color_agtron").cast("double"),
        F.col("roast_spec_min").cast("double"),
        F.col("roast_spec_max").cast("double"),
        F.col("moisture_pct").cast("double"),
        F.col("best_before_date").cast("string"),
        F.col("hold_status").cast("string"),
        (F.col("hold_status") == F.lit("回収・交換対象")).alias("is_recall_target"),
        F.col("qc_inspector_employee_id").cast("string"),
    )
)
table_counts["fact_production_lots"] = write_gold_table(
    fact_production_lots, "fact_production_lots"
)

fact_equipment_failures = (
    spark.read.option("header", "true")
    .option("multiLine", "true")
    .option("escape", '"')
    .csv(f"{RAW_BASE}/02_manufacturing_iot/failure_history.csv")
    .select(
        F.col("work_order_id").cast("string"),
        F.col("equipment_id").cast("string"),
        F.col("event_type").cast("string"),
        F.col("occurred_at").cast("string"),
        F.substring(F.col("occurred_at"), 1, 10).alias("occurred_date"),
        F.col("recovered_at").cast("string"),
        F.col("downtime_minutes").cast("int"),
        F.col("detected_by").cast("string"),
        F.col("failure_mode").cast("string"),
        F.col("symptom").cast("string"),
        F.col("root_cause").cast("string"),
        F.col("action_taken").cast("string"),
        F.col("parts_replaced").cast("string"),
        F.col("repair_cost_jpy").cast("double"),
        F.col("production_impact").cast("string"),
        F.col("technician_employee_id").cast("string"),
    )
)
table_counts["fact_equipment_failures"] = write_gold_table(
    fact_equipment_failures, "fact_equipment_failures"
)

fact_inquiries = (
    spark.read.json(f"{RAW_BASE}/06_customer_support/inquiries.jsonl")
    .select(
        F.col("inquiry_id").cast("string"),
        F.col("received_at").cast("string"),
        F.substring(F.col("received_at"), 1, 10).alias("received_date"),
        F.substring(F.col("received_at"), 1, 7).alias("received_ym"),
        F.col("channel").cast("string"),
        F.col("customer_id").cast("string"),
        F.col("order_id").cast("string"),
        F.col("product_id").cast("string"),
        F.col("store_id").cast("string"),
        F.col("category").cast("string"),
        F.col("subcategory").cast("string"),
        F.col("subject").cast("string"),
        F.col("body").cast("string"),
        F.col("status").cast("string"),
        F.col("priority").cast("string"),
        F.col("assigned_team").cast("string"),
        F.col("assignee_employee_id").cast("string"),
        F.col("first_response_at").cast("string"),
        F.col("closed_at").cast("string"),
        F.col("csat_score").cast("double"),
        F.col("lot_no").cast("string"),
    )
)
table_counts["fact_inquiries"] = write_gold_table(fact_inquiries, "fact_inquiries")

energy_raw = (
    spark.read.option("header", "true")
    .csv(
        [
            f"{RAW_BASE}/05_facility_energy/energy_usage_30min/energy_usage_30min_2024.csv",
            f"{RAW_BASE}/05_facility_energy/energy_usage_30min/energy_usage_30min_2025.csv",
            f"{RAW_BASE}/05_facility_energy/energy_usage_30min/energy_usage_30min_2026.csv",
        ]
    )
    .withColumn("energy_date", F.substring(F.col("timestamp"), 1, 10))
    .withColumn("hour_num", F.substring(F.col("timestamp"), 12, 2).cast("int"))
    .withColumn("elec", F.col("electricity_kwh").cast("double"))
    .withColumn("gas", F.col("gas_m3").cast("double"))
    .withColumn("out_temp", F.col("outdoor_temp_c").cast("double"))
)
fact_energy_daily = (
    energy_raw.groupBy("site_id", "energy_date")
    .agg(
        F.round(F.sum("elec"), 4).alias("total_electricity_kwh"),
        F.round(F.sum("gas"), 4).alias("total_gas_m3"),
        F.round(
            F.sum(
                F.when(
                    (F.col("hour_num") >= 0) & (F.col("hour_num") <= 5), F.col("elec")
                ).otherwise(0.0)
            ),
            4,
        ).alias("night_00_05_kwh"),
        F.round(
            F.sum(
                F.when(
                    (F.col("hour_num") >= 17) & (F.col("hour_num") <= 21), F.col("elec")
                ).otherwise(0.0)
            ),
            4,
        ).alias("evening_17_21_kwh"),
        F.round(F.avg("out_temp"), 2).alias("avg_outdoor_temp_c"),
        F.count("*").cast("int").alias("interval_count"),
    )
    .withColumn("energy_daily_id", F.concat_ws("_", F.col("site_id"), F.col("energy_date")))
    .withColumn("year_month", F.substring(F.col("energy_date"), 1, 7))
    .select(
        "energy_daily_id",
        "site_id",
        "energy_date",
        "year_month",
        "total_electricity_kwh",
        "total_gas_m3",
        "night_00_05_kwh",
        "evening_17_21_kwh",
        "avg_outdoor_temp_c",
        "interval_count",
    )
)
table_counts["fact_energy_daily"] = write_gold_table(fact_energy_daily, "fact_energy_daily")

fact_hvac_events = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/05_facility_energy/hvac_settings_log.csv")
    .select(
        F.col("log_id").cast("string"),
        F.col("site_id").cast("string"),
        F.col("zone").cast("string"),
        F.col("event_time").cast("string"),
        F.substring(F.col("event_time"), 1, 10).alias("event_date"),
        F.col("event_type").cast("string"),
        F.col("mode").cast("string"),
        F.col("setpoint_c").cast("double"),
        F.col("fan_speed").cast("string"),
        F.col("changed_by").cast("string"),
        F.col("note").cast("string"),
    )
)
table_counts["fact_hvac_events"] = write_gold_table(fact_hvac_events, "fact_hvac_events")

fact_attendance_daily = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/04_hr_attendance/attendance.csv")
    .select(
        F.col("attendance_id").cast("string"),
        F.col("employee_id").cast("string"),
        F.col("work_date").cast("string"),
        F.substring(F.col("work_date"), 1, 7).alias("year_month"),
        F.col("site_id").cast("string"),
        F.col("work_style").cast("string"),
        F.col("shift_type").cast("string"),
        F.col("scheduled_start").cast("string"),
        F.col("scheduled_end").cast("string"),
        F.col("clock_in").cast("string"),
        F.col("clock_out").cast("string"),
        F.col("work_minutes").cast("int"),
        F.col("overtime_minutes").cast("int"),
        F.col("late_night_minutes").cast("int"),
        F.col("holiday_work").cast("boolean"),
        F.col("leave_type").cast("string"),
    )
)
table_counts["fact_attendance_daily"] = write_gold_table(
    fact_attendance_daily, "fact_attendance_daily"
)

fact_overtime_requests = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/04_hr_attendance/overtime_requests.csv")
    .select(
        F.col("request_id").cast("string"),
        F.col("employee_id").cast("string"),
        F.col("work_date").cast("string"),
        F.col("requested_minutes").cast("int"),
        F.col("approved_minutes").cast("int"),
        F.col("reason_category").cast("string"),
        F.col("status").cast("string"),
    )
)
table_counts["fact_overtime_requests"] = write_gold_table(
    fact_overtime_requests, "fact_overtime_requests"
)

fact_resignations = (
    spark.read.option("header", "true")
    .option("multiLine", "true")
    .option("escape", '"')
    .csv(f"{RAW_BASE}/04_hr_attendance/resignations.csv")
    .select(
        F.col("resignation_id").cast("string"),
        F.col("employee_id").cast("string"),
        F.col("notice_date").cast("string"),
        F.col("last_working_date").cast("string"),
        F.col("resignation_type").cast("string"),
        F.col("reason_category").cast("string"),
        F.col("rehire_eligible").cast("boolean"),
    )
)
table_counts["fact_resignations"] = write_gold_table(fact_resignations, "fact_resignations")

fact_app_releases = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/08_app_logs/app_releases.csv")
    .select(
        F.concat_ws("_", F.col("platform"), F.col("app_version")).alias("release_id"),
        F.col("platform").cast("string"),
        F.col("app_version").cast("string"),
        F.col("release_date").cast("string"),
        F.col("release_note").cast("string"),
    )
)
table_counts["fact_app_releases"] = write_gold_table(fact_app_releases, "fact_app_releases")

sensor_raw = (
    spark.read.option("header", "true")
    .csv(f"{RAW_BASE}/02_manufacturing_iot/sensor_readings/*.csv")
    .withColumn("reading_date", F.substring(F.col("timestamp"), 1, 10))
)
fact_sensor_readings_daily = (
    sensor_raw.groupBy("equipment_id", "reading_date", "status")
    .agg(
        F.round(F.avg(F.col("temperature_c").cast("double")), 4).alias("avg_temperature_c"),
        F.round(F.max(F.col("temperature_c").cast("double")), 4).alias("max_temperature_c"),
        F.round(F.avg(F.col("vibration_mm_s").cast("double")), 4).alias("avg_vibration_mm_s"),
        F.round(F.max(F.col("vibration_mm_s").cast("double")), 4).alias("max_vibration_mm_s"),
        F.round(F.avg(F.col("pressure_kpa").cast("double")), 4).alias("avg_pressure_kpa"),
        F.round(F.min(F.col("pressure_kpa").cast("double")), 4).alias("min_pressure_kpa"),
        F.count("*").cast("int").alias("sample_count"),
    )
    .withColumn(
        "sensor_daily_id",
        F.concat_ws("_", F.col("equipment_id"), F.col("reading_date"), F.col("status")),
    )
    .select(
        "sensor_daily_id",
        "equipment_id",
        "reading_date",
        "status",
        "avg_temperature_c",
        "max_temperature_c",
        "avg_vibration_mm_s",
        "max_vibration_mm_s",
        "avg_pressure_kpa",
        "min_pressure_kpa",
        "sample_count",
    )
)
table_counts["fact_sensor_readings_daily"] = write_gold_table(
    fact_sensor_readings_daily, "fact_sensor_readings_daily"
)

# ---------------------------------------------------------------------------
# 4. Minimal 3-Table Ontology Verification Views
# ---------------------------------------------------------------------------
gold_spike_store = (
    spark.table("dim_store")
    .filter(F.col("store_type") == F.lit("直営店"))
    .select(
        F.col("store_id").cast("string"),
        F.col("store_name").cast("string"),
        F.col("prefecture").alias("region_name").cast("string"),
    )
)
table_counts["gold_spike_store"] = write_gold_table(gold_spike_store, "gold_spike_store")

gold_spike_sales = (
    spark.table("fact_pos_orders")
    .filter(
        F.col("is_completed")
        & F.col("store_id").startswith("S")
        & (F.col("year_month") == F.lit("2026-09"))
    )
    .groupBy("store_id", "order_date")
    .agg(F.round(F.sum("total_incl_tax"), 2).alias("revenue_jpy"))
    .withColumn("sale_id", F.concat_ws("_", F.col("store_id"), F.col("order_date")))
    .withColumn("sale_date", F.to_date(F.col("order_date")))
    .select("sale_id", "store_id", "sale_date", "revenue_jpy")
)
table_counts["gold_spike_sales"] = write_gold_table(gold_spike_sales, "gold_spike_sales")

gold_spike_inquiry = (
    spark.table("fact_inquiries")
    .filter(
        F.col("store_id").isNotNull()
        & F.col("store_id").startswith("S")
        & (F.col("received_ym") == F.lit("2026-09"))
    )
    .select(
        F.col("inquiry_id").cast("string"),
        F.col("store_id").cast("string"),
        F.coalesce(F.col("category"), F.lit("未分類")).alias("category").cast("string"),
        F.to_date(F.col("received_date")).alias("created_date"),
    )
)
table_counts["gold_spike_inquiry"] = write_gold_table(gold_spike_inquiry, "gold_spike_inquiry")

# ---------------------------------------------------------------------------
# 5. Column-Mapping Check & 100% Parity Verification against local baseline
# ---------------------------------------------------------------------------
col_mapping_violations: list[str] = []
for tbl in sorted(table_counts.keys()):
    props_rows = spark.sql(f"SHOW TBLPROPERTIES {tbl}").collect()
    props = {str(r[0]).lower(): str(r[1]).lower() for r in props_rows}
    mode = props.get("delta.columnmapping.mode", "")
    if mode not in {"", "none"}:
        col_mapping_violations.append(f"{tbl}: {mode}")

baseline_path = Path("/lakehouse/default/Files/gold_parquet/local_parity_baseline.json")
baseline_found = baseline_path.is_file()
local_baseline: dict[str, Any] | None = None
if baseline_found:
    parsed_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(parsed_baseline, dict):
        raise ValueError(
            f"Invalid local_parity_baseline.json at {baseline_path}: "
            f"expected JSON object, got {type(parsed_baseline).__name__}"
        )
    local_baseline = parsed_baseline
else:
    print(
        "[A1 WARNING] local_parity_baseline.json not found at "
        f"{baseline_path}; skipping local numeric parity comparison. "
        "To enable strict parity verification, upload inputs with "
        "`uv run python -m scripts.fabric.upload_to_onelake --raw-data-root <raw-data-root>` "
        "(auto-generates and uploads local_parity_baseline.json), or generate it locally "
        "with `--generate-baseline` and then upload."
    )

ord_stats = spark.sql(
    """
    SELECT
        COUNT(*) AS orders_total_rows,
        COALESCE(SUM(CASE WHEN is_completed THEN 1 ELSE 0 END), 0) AS orders_completed_rows,
        COALESCE(
            SUM(CASE WHEN is_completed THEN total_incl_tax ELSE 0 END), 0.0
        ) AS orders_completed_total_incl_tax_jpy,
        COALESCE(
            SUM(CASE WHEN is_completed THEN subtotal_excl_tax ELSE 0 END), 0.0
        ) AS orders_completed_total_excl_tax_jpy
    FROM fact_pos_orders
    """
).collect()[0]

rain16_stats = spark.sql(
    """
    SELECT
        COUNT(*) AS store_days,
        COALESCE(
            SUM(CASE WHEN post_close_order_count > 0 THEN 1 ELSE 0 END), 0
        ) AS days_with_orders,
        COALESCE(SUM(post_close_order_count), 0) AS order_sum
    FROM fact_store_daily_reconciliation
    WHERE closure_reason LIKE '%大雨%' AND closure_reason LIKE '%16%'
    """
).collect()[0]

nye17_stats = spark.sql(
    """
    SELECT
        COUNT(*) AS store_days,
        COALESCE(
            SUM(CASE WHEN post_close_order_count > 0 THEN 1 ELSE 0 END), 0
        ) AS days_with_orders,
        COALESCE(SUM(post_close_order_count), 0) AS order_sum
    FROM fact_store_daily_reconciliation
    WHERE closure_reason LIKE '%大晦日%'
    """
).collect()[0]

cl0040_orders = int(
    spark.sql(
        "SELECT COALESCE(SUM(post_close_order_count), 0) "
        "FROM fact_store_daily_reconciliation WHERE closure_id = 'CL0040'"
    ).collect()[0][0]
)

rst02_stats = spark.sql(
    """
    SELECT COUNT(*) AS lots, COALESCE(SUM(produced_qty), 0) AS qty
    FROM fact_production_lots
    WHERE is_recall_target = true
    """
).collect()[0]

top_pos_rows = [
    {
        "store_id": r["store_id"],
        "sales_date": r["sales_date"],
        "residual_jpy": round(float(r["residual_jpy"]), 2),
        "residual_z": round(float(r["residual_z"]), 4),
    }
    for r in spark.sql(
        """
        SELECT store_id, sales_date, residual_jpy, residual_z
        FROM fact_weather_sales_residual
        WHERE operating_status = 'open'
          AND residual_z IS NOT NULL
          AND residual_jpy IS NOT NULL
        ORDER BY residual_z DESC, store_id ASC, sales_date ASC
        LIMIT 3
        """
    ).collect()
]

top_neg_rows = [
    {
        "store_id": r["store_id"],
        "sales_date": r["sales_date"],
        "residual_jpy": round(float(r["residual_jpy"]), 2),
        "residual_z": round(float(r["residual_z"]), 4),
    }
    for r in spark.sql(
        """
        SELECT store_id, sales_date, residual_jpy, residual_z
        FROM fact_weather_sales_residual
        WHERE operating_status = 'open'
          AND residual_z IS NOT NULL
          AND residual_jpy IS NOT NULL
        ORDER BY residual_z ASC, store_id ASC, sales_date ASC
        LIMIT 3
        """
    ).collect()
]

spike1_sql_truth = [
    {
        "store_id": r["store_id"],
        "store_name": r["store_name"],
        "revenue_jpy": round(float(r["revenue_jpy"]), 2),
        "inquiry_count": int(r["inquiry_count"]),
    }
    for r in spark.sql(
        """
        WITH s AS (
            SELECT store_id, SUM(revenue_jpy) AS revenue_jpy
            FROM gold_spike_sales
            GROUP BY store_id
        ),
        q AS (
            SELECT store_id, COUNT(*) AS inquiry_count
            FROM gold_spike_inquiry
            GROUP BY store_id
        )
        SELECT st.store_id, st.store_name,
               COALESCE(s.revenue_jpy, 0.0) AS revenue_jpy,
               COALESCE(q.inquiry_count, 0) AS inquiry_count
        FROM gold_spike_store st
        LEFT JOIN s ON st.store_id = s.store_id
        LEFT JOIN q ON st.store_id = q.store_id
        ORDER BY st.store_id
        """
    ).collect()
]

fabric_metrics = {
    "orders_total_rows": int(ord_stats["orders_total_rows"]),
    "orders_completed_rows": int(ord_stats["orders_completed_rows"]),
    "orders_completed_total_incl_tax_jpy": round(
        float(ord_stats["orders_completed_total_incl_tax_jpy"]), 2
    ),
    "orders_completed_total_excl_tax_jpy": round(
        float(ord_stats["orders_completed_total_excl_tax_jpy"]), 2
    ),
    "rain16_store_days": int(rain16_stats["store_days"]),
    "rain16_days_with_post_close_orders": int(rain16_stats["days_with_orders"]),
    "rain16_post_close_order_sum": int(rain16_stats["order_sum"]),
    "nye17_store_days": int(nye17_stats["store_days"]),
    "nye17_days_with_post_close_orders": int(nye17_stats["days_with_orders"]),
    "nye17_post_close_order_sum": int(nye17_stats["order_sum"]),
    "cl0040_post_close_orders": cl0040_orders,
    "rst02_recall_lots": int(rst02_stats["lots"]),
    "rst02_recall_qty": int(rst02_stats["qty"]),
    "text_entity_link_rows": int(table_counts["text_entity_link"]),
    "jma_daily_observations_rows": int(table_counts["fact_jma_daily_observations"]),
    "weather_residual_rows": int(table_counts["fact_weather_sales_residual"]),
    "weather_residual_top_pos": top_pos_rows,
    "weather_residual_top_neg": top_neg_rows,
}

mismatches: list[str] = []
parity_warnings: list[str] = []
parity_skipped = not baseline_found

if local_baseline is not None:
    for key in [
        "orders_total_rows",
        "orders_completed_rows",
        "orders_completed_total_incl_tax_jpy",
        "orders_completed_total_excl_tax_jpy",
        "rain16_store_days",
        "rain16_days_with_post_close_orders",
        "rain16_post_close_order_sum",
        "nye17_store_days",
        "nye17_days_with_post_close_orders",
        "nye17_post_close_order_sum",
        "cl0040_post_close_orders",
        "rst02_recall_lots",
        "rst02_recall_qty",
        "text_entity_link_rows",
        "jma_daily_observations_rows",
        "weather_residual_rows",
    ]:
        if key not in local_baseline:
            mismatches.append(f"{key}: missing in local_parity_baseline.json")
        elif fabric_metrics[key] != local_baseline[key]:
            mismatches.append(f"{key}: fabric={fabric_metrics[key]} != local={local_baseline[key]}")

    if top_pos_rows != local_baseline.get("weather_residual_top_pos"):
        mismatches.append(
            f"weather_residual_top_pos mismatch: {top_pos_rows} vs "
            f"{local_baseline.get('weather_residual_top_pos')}"
        )
    if top_neg_rows != local_baseline.get("weather_residual_top_neg"):
        mismatches.append(
            f"weather_residual_top_neg mismatch: {top_neg_rows} vs "
            f"{local_baseline.get('weather_residual_top_neg')}"
        )
else:
    parity_warnings.append(
        "local_parity_baseline.json not found at "
        f"{baseline_path}; skipped local numeric parity comparison."
    )

parity_passed: bool | None = (
    None if parity_skipped else (len(mismatches) == 0 and len(col_mapping_violations) == 0)
)
parity_status = (
    "skipped_missing_baseline" if parity_skipped else ("passed" if parity_passed else "failed")
)

parity_report = {
    "notebook": "nb_01_build_gold_a1",
    "baseline_found": baseline_found,
    "parity_skipped": parity_skipped,
    "parity_status": parity_status,
    "parity_passed": parity_passed,
    "warnings": parity_warnings,
    "mismatches": mismatches,
    "column_mapping_violations": col_mapping_violations,
    "tables_written": len(table_counts),
    "table_counts": table_counts,
    "fabric_metrics": fabric_metrics,
    "spike1_sql_truth": spike1_sql_truth,
    "elapsed_sec": round(time.time() - t0, 2),
}

out_dir = Path("/lakehouse/default/Files/eval_outputs")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "a1_parity_report.json").write_text(
    json.dumps(parity_report, ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print("A1 parity status:", parity_status, "| parity_passed:", parity_passed)
if col_mapping_violations:
    raise RuntimeError(
        f"A1 column mapping check failed: col_mapping={col_mapping_violations}"
    )
if parity_passed is False:
    raise RuntimeError(
        f"A1 parity failed: mismatches={mismatches}, col_mapping={col_mapping_violations}"
    )

notebookutils.notebook.exit(
    json.dumps(
        {
            "parity_status": parity_status,
            "parity_passed": parity_passed,
            "parity_skipped": parity_skipped,
            "tables_written": len(table_counts),
            "elapsed_sec": parity_report["elapsed_sec"],
        },
        ensure_ascii=False,
    )
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
