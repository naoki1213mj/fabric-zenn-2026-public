"""Unit tests for Gold Delta / Fabric IQ Ontology schema contract validator (RF-5)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.pipeline.gold_schema import (
    GoldSchemaError,
    validate_gold_dataframe,
    validate_gold_parquet,
    write_gold_parquet,
)


def test_validate_gold_dataframe_accepts_valid_string_and_integer_pk() -> None:
    df_str = pd.DataFrame(
        {
            "store_date_key": pd.Series(["S03_2026-09-20", "S03_2026-09-21"], dtype="string"),
            "store_id": pd.Series(["S03", "S03"], dtype="string"),
            "report_date": [date(2026, 9, 20), date(2026, 9, 21)],
            "order_count": pd.Series([10, pd.NA], dtype="Int64"),
            "sales_jpy": pd.Series([12345.0, pd.NA], dtype="Float64"),
            "conflict_flag": pd.Series([True, False], dtype="boolean"),
        }
    )
    schema = validate_gold_dataframe(
        df_str,
        table_name="fact_store_daily_reconciliation",
        primary_key="store_date_key",
        required_columns=("store_date_key", "store_id", "conflict_flag"),
    )
    assert isinstance(schema, pa.Schema)
    assert schema.names == list(df_str.columns)

    df_int = pd.DataFrame(
        {
            "record_id": pd.Series([1, 2, 3], dtype="int64"),
            "label": pd.Series(["a", "b", None], dtype="string"),
        }
    )
    schema_int = validate_gold_dataframe(
        df_int,
        table_name="dim_example",
        primary_key="record_id",
    )
    assert pa.types.is_integer(schema_int.field("record_id").type)


@pytest.mark.parametrize(
    "bad_col",
    [
        "StoreId",
        "store-id",
        "store id",
        "店舗ID",
        "1st_col",
        "_leading_underscore",
        "sales(jpy)",
        "trailing_newline\n",
    ],
)
def test_validate_gold_dataframe_rejects_non_snake_case_columns(bad_col: str) -> None:
    df = pd.DataFrame({"row_key": ["k1"], bad_col: [1]})
    with pytest.raises(GoldSchemaError) as exc_info:
        validate_gold_dataframe(df, table_name="gold_sample", primary_key="row_key")
    err = exc_info.value
    assert repr(bad_col) in str(err)
    assert any(v.column == bad_col and v.rule == "snake_case_column" for v in err.violations)


def test_validate_gold_dataframe_rejects_non_snake_case_table_name() -> None:
    df = pd.DataFrame({"row_key": ["k1"]})
    with pytest.raises(GoldSchemaError) as exc_info:
        validate_gold_dataframe(df, table_name="GoldSample", primary_key="row_key")
    assert any(v.rule == "snake_case_table_name" for v in exc_info.value.violations)


def test_validate_gold_dataframe_rejects_invalid_pk_type_null_empty_and_duplicates() -> None:
    # Float primary key -> disallowed for Fabric IQ Ontology
    df_float_pk = pd.DataFrame({"row_key": [1.5, 2.5]})
    with pytest.raises(GoldSchemaError) as exc_float:
        validate_gold_dataframe(df_float_pk, table_name="gold_t", primary_key="row_key")
    assert any(
        v.column == "row_key" and v.rule == "primary_key_type"
        for v in exc_float.value.violations
    )

    # Boolean primary key -> disallowed
    df_bool_pk = pd.DataFrame({"row_key": [True, False]})
    with pytest.raises(GoldSchemaError) as exc_bool:
        validate_gold_dataframe(df_bool_pk, table_name="gold_t", primary_key="row_key")
    assert any(
        v.column == "row_key" and v.rule == "primary_key_type"
        for v in exc_bool.value.violations
    )

    # Null in primary key
    df_null_pk = pd.DataFrame({"row_key": pd.Series(["k1", pd.NA], dtype="string")})
    with pytest.raises(GoldSchemaError) as exc_null:
        validate_gold_dataframe(df_null_pk, table_name="gold_t", primary_key="row_key")
    assert any(
        v.column == "row_key" and v.rule == "primary_key_not_null"
        for v in exc_null.value.violations
    )

    # Empty/blank string in primary key
    df_blank_pk = pd.DataFrame({"row_key": pd.Series(["k1", "   "], dtype="string")})
    with pytest.raises(GoldSchemaError) as exc_blank:
        validate_gold_dataframe(df_blank_pk, table_name="gold_t", primary_key="row_key")
    assert any(
        v.column == "row_key" and v.rule == "primary_key_not_empty"
        for v in exc_blank.value.violations
    )

    # Duplicate primary key
    df_dup_pk = pd.DataFrame({"row_key": ["k1", "k1", "k2"]})
    with pytest.raises(GoldSchemaError) as exc_dup:
        validate_gold_dataframe(df_dup_pk, table_name="gold_t", primary_key="row_key")
    assert any(v.rule == "primary_key_unique" for v in exc_dup.value.violations)
    assert "k1" in str(exc_dup.value)


def test_validate_gold_dataframe_rejects_non_primitive_and_binary_types() -> None:
    for col_name, values in [
        ("raw_bytes", [b"\x00\x01"]),
        ("item_list", [["P001", "P002"]]),
        ("nested_struct", [{"product_id": "P001"}]),
    ]:
        df = pd.DataFrame({"row_key": ["k1"], col_name: values})
        with pytest.raises(GoldSchemaError) as exc_info:
            validate_gold_dataframe(df, table_name="gold_t", primary_key="row_key")
        assert any(
            v.column == col_name and v.rule == "primitive_type_only"
            for v in exc_info.value.violations
        )


def test_validate_gold_dataframe_rejects_delta_column_mapping_enabled() -> None:
    df = pd.DataFrame({"row_key": ["k1"], "sales_jpy": [100]})
    with pytest.raises(GoldSchemaError) as exc_info:
        validate_gold_dataframe(
            df,
            table_name="gold_t",
            primary_key="row_key",
            table_properties={"delta.columnMapping.mode": "name"},
        )
    assert any(v.rule == "delta_column_mapping_disabled" for v in exc_info.value.violations)

    # Explicit "none" is allowed
    validate_gold_dataframe(
        df,
        table_name="gold_t",
        primary_key="row_key",
        table_properties={"delta.columnMapping.mode": "none"},
    )


def test_write_and_validate_gold_parquet_roundtrip_and_rejects_invalid_parquet(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame(
        {
            "event_id": pd.Series(["e1", "e2"], dtype="string"),
            "amount_jpy": pd.Series([500, pd.NA], dtype="Int64"),
            "memo": pd.Series([None, None], dtype="string"),
        }
    )
    out = tmp_path / "gold_events.parquet"
    written = write_gold_parquet(df, out, table_name="gold_events", primary_key="event_id")
    assert written == out
    schema = validate_gold_parquet(out, table_name="gold_events", primary_key="event_id")
    assert schema.names == ["event_id", "amount_jpy", "memo"]

    # Parquet file containing a Arrow map/struct column must be rejected
    bad_path = tmp_path / "bad_map.parquet"
    bad_table = pa.table(
        {
            "event_id": pa.array(["e1"], type=pa.string()),
            "meta": pa.array([[("k", "v")]], type=pa.map_(pa.string(), pa.string())),
        }
    )
    pq.write_table(bad_table, bad_path)
    with pytest.raises(GoldSchemaError) as exc_info:
        validate_gold_parquet(bad_path, table_name="bad_map", primary_key="event_id")
    assert any(
        v.column == "meta" and v.rule == "primitive_type_only"
        for v in exc_info.value.violations
    )

    # DataFrame containing an untyped Arrow null column must also be rejected
    df_untyped_null = pd.DataFrame({"event_id": ["e1"], "untyped_col": [None]})
    with pytest.raises(GoldSchemaError) as exc_null_col:
        validate_gold_dataframe(df_untyped_null, table_name="bad_null", primary_key="event_id")
    assert any(
        v.column == "untyped_col" and v.rule == "primitive_type_only"
        for v in exc_null_col.value.violations
    )


def test_validate_gold_rejects_delta_incompatible_types_list_pk_and_duplicate_parquet_pk(
    tmp_path: Path,
) -> None:
    # List-typed primary key must raise GoldSchemaError (not TypeError on unhashable list)
    df_list_pk = pd.DataFrame({"row_key": [["a", "b"], ["c"]]})
    with pytest.raises(GoldSchemaError) as exc_list:
        validate_gold_dataframe(df_list_pk, table_name="gold_t", primary_key="row_key")
    assert any(v.rule == "primary_key_type" for v in exc_list.value.violations)

    # uint64 and decimal256 are not Delta/Spark compatible
    df_u64 = pd.DataFrame(
        {"row_key": ["k1"], "big_u": pd.Series([1], dtype="uint64")}
    )
    with pytest.raises(GoldSchemaError) as exc_u64:
        validate_gold_dataframe(df_u64, table_name="gold_t", primary_key="row_key")
    assert any(
        v.column == "big_u" and v.rule == "primitive_type_only"
        for v in exc_u64.value.violations
    )

    from decimal import Decimal

    dec_path = tmp_path / "dec256.parquet"
    pq.write_table(
        pa.table(
            {
                "row_key": pa.array(["k1"], type=pa.string()),
                "amount": pa.array([Decimal("1.23")], type=pa.decimal256(50, 2)),
            }
        ),
        dec_path,
    )
    with pytest.raises(GoldSchemaError) as exc_dec:
        validate_gold_parquet(dec_path, table_name="gold_t", primary_key="row_key")
    assert any(
        v.column == "amount" and v.rule == "primitive_type_only"
        for v in exc_dec.value.violations
    )

    # Parquet with duplicate primary key column name must raise GoldSchemaError (not KeyError)
    dup_path = tmp_path / "dup_pk.parquet"
    dup_table = pa.Table.from_arrays(
        [pa.array(["k1"], type=pa.string()), pa.array(["k2"], type=pa.string())],
        names=["row_key", "row_key"],
    )
    pq.write_table(dup_table, dup_path)
    with pytest.raises(GoldSchemaError) as exc_dup_col:
        validate_gold_parquet(dup_path, table_name="gold_t", primary_key="row_key")
    assert any(v.rule == "duplicate_column_name" for v in exc_dup_col.value.violations)
