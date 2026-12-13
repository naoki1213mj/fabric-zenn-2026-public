"""Gold Delta / Fabric IQ Ontology & Graph schema contract validator (RF-5).

Validates Spark-independent DataFrames and Parquet files before landing to
OneLake Lakehouse Gold tables so they satisfy Fabric IQ Ontology (new
experience) and Graph constraints:
  - Table and column names are ASCII English snake_case (`^[a-z][a-z0-9_]*$`),
    requiring no Delta column mapping (`delta.columnMapping.mode` disabled).
  - Primary key columns exist, are `string` or `integer` (not float/bool),
    non-null, non-empty (for strings), and unique.
  - All columns use primitive scalar types only (no binary, struct, list,
    map, union, variant, or untyped null columns).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_DISALLOWED_OBJECT_TYPES = (bytes, bytearray, memoryview, list, dict, tuple, set, frozenset)
_DISALLOWED_COLUMN_MAPPING_MODES = {"name", "id"}


@dataclass(frozen=True)
class SchemaViolation:
    """A single Gold schema contract violation."""

    rule: str
    column: str | None
    message: str


class GoldSchemaError(ValueError):
    """Raised when a DataFrame or Parquet file violates the Gold schema contract."""

    def __init__(self, table_name: str, violations: Sequence[SchemaViolation]) -> None:
        self.table_name = table_name
        self.violations = tuple(violations)
        details = "; ".join(
            f"[{v.rule}] {f'column={v.column!r}: ' if v.column else ''}{v.message}"
            for v in self.violations
        )
        super().__init__(f"Gold schema contract failed for table {table_name!r}: {details}")


def _normalize_primary_key(primary_key: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(primary_key, str):
        return (primary_key,) if primary_key else ()
    return tuple(primary_key)


def _is_allowed_primitive_type(dtype: pa.DataType) -> bool:
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype):
        return False
    if pa.types.is_fixed_size_binary(dtype):
        return False
    if hasattr(pa.types, "is_binary_view") and pa.types.is_binary_view(dtype):
        return False
    # Spark / Delta / Fabric IQ Ontology cannot represent uint64 or decimal256 (>38 precision)
    if pa.types.is_uint64(dtype):
        return False
    if hasattr(pa.types, "is_decimal256") and pa.types.is_decimal256(dtype):
        return False
    if pa.types.is_decimal(dtype) and getattr(dtype, "precision", 0) > 38:
        return False
    if (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_fixed_size_list(dtype)
        or pa.types.is_struct(dtype)
        or pa.types.is_map(dtype)
        or pa.types.is_union(dtype)
        or pa.types.is_dictionary(dtype)
        or pa.types.is_null(dtype)
    ):
        return False
    is_str_view = hasattr(pa.types, "is_string_view") and pa.types.is_string_view(dtype)
    return bool(
        pa.types.is_integer(dtype)
        or pa.types.is_floating(dtype)
        or pa.types.is_boolean(dtype)
        or pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or is_str_view
        or pa.types.is_date(dtype)
        or pa.types.is_timestamp(dtype)
        or pa.types.is_decimal(dtype)
    )


def _is_valid_primary_key_type(dtype: pa.DataType) -> bool:
    if pa.types.is_uint64(dtype):
        return False
    is_str_view = hasattr(pa.types, "is_string_view") and pa.types.is_string_view(dtype)
    return bool(
        pa.types.is_integer(dtype)
        or pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or is_str_view
    )


def _check_table_properties(
    table_properties: Mapping[str, str] | None,
    violations: list[SchemaViolation],
) -> None:
    if not table_properties:
        return
    for key, val in table_properties.items():
        if key.lower() == "delta.columnmapping.mode":
            mode = str(val).strip().lower()
            if mode in _DISALLOWED_COLUMN_MAPPING_MODES or mode not in {"", "none"}:
                violations.append(
                    SchemaViolation(
                        rule="delta_column_mapping_disabled",
                        column=None,
                        message=(
                            f"Table property {key!r}={val!r} enables Delta column mapping, "
                            "which is incompatible with Fabric IQ Ontology."
                        ),
                    )
                )


def _check_arrow_table(
    table: pa.Table,
    *,
    table_name: str,
    primary_key: tuple[str, ...],
    required_columns: Sequence[str],
    table_properties: Mapping[str, str] | None,
    allow_empty: bool,
    pre_violations: list[SchemaViolation],
) -> pa.Schema:
    violations = list(pre_violations)
    schema = table.schema

    if not table_name or not SNAKE_CASE_RE.fullmatch(table_name):
        violations.append(
            SchemaViolation(
                rule="snake_case_table_name",
                column=None,
                message=f"Table name {table_name!r} must match ^[a-z][a-z0-9_]*$.",
            )
        )

    _check_table_properties(table_properties, violations)

    if schema.metadata:
        decoded_meta = {
            k.decode("utf-8", errors="ignore"): v.decode("utf-8", errors="ignore")
            for k, v in schema.metadata.items()
        }
        _check_table_properties(decoded_meta, violations)

    seen_cols: set[str] = set()
    dup_cols: set[str] = set()
    for name in schema.names:
        if name in seen_cols:
            dup_cols.add(name)
            violations.append(
                SchemaViolation(
                    rule="duplicate_column_name",
                    column=name,
                    message=f"Duplicate column name {name!r}.",
                )
            )
        seen_cols.add(name)
        if not SNAKE_CASE_RE.fullmatch(name):
            violations.append(
                SchemaViolation(
                    rule="snake_case_column",
                    column=name,
                    message=(
                        f"Column {name!r} must be ASCII English snake_case "
                        "(^[a-z][a-z0-9_]*$) so Delta column mapping is unnecessary."
                    ),
                )
            )

    for req_col in required_columns:
        if req_col not in seen_cols:
            violations.append(
                SchemaViolation(
                    rule="missing_required_column",
                    column=req_col,
                    message=f"Required column {req_col!r} is missing.",
                )
            )

    for field in schema:
        if not _is_allowed_primitive_type(field.type):
            violations.append(
                SchemaViolation(
                    rule="primitive_type_only",
                    column=field.name,
                    message=(
                        f"Column {field.name!r} has disallowed Arrow type {field.type}; "
                        "only scalar primitive types (int/float/bool/string/date/"
                        "timestamp/decimal) are allowed for Fabric IQ Ontology & Graph."
                    ),
                )
            )

    if table.num_rows == 0 and not allow_empty:
        violations.append(
            SchemaViolation(
                rule="empty_table",
                column=None,
                message="Gold table contains 0 rows (pass allow_empty=True if intentional).",
            )
        )

    if not primary_key:
        violations.append(
            SchemaViolation(
                rule="primary_key_required",
                column=None,
                message="At least one primary key column must be specified.",
            )
        )
    else:
        pk_comparable = True
        for pk_col in primary_key:
            if pk_col not in seen_cols:
                pk_comparable = False
                violations.append(
                    SchemaViolation(
                        rule="primary_key_missing",
                        column=pk_col,
                        message=f"Primary key column {pk_col!r} does not exist.",
                    )
                )
                continue
            if pk_col in dup_cols:
                pk_comparable = False
                continue
            field = schema.field(pk_col)
            if not _is_valid_primary_key_type(field.type):
                pk_comparable = False
                violations.append(
                    SchemaViolation(
                        rule="primary_key_type",
                        column=pk_col,
                        message=(
                            f"Primary key column {pk_col!r} has type {field.type}; "
                            "Fabric IQ Ontology requires string or signed integer."
                        ),
                    )
                )
            col_arr = table[pk_col]
            if col_arr.null_count > 0:
                violations.append(
                    SchemaViolation(
                        rule="primary_key_not_null",
                        column=pk_col,
                        message=(
                            f"Primary key column {pk_col!r} contains {col_arr.null_count} "
                            "NULL value(s)."
                        ),
                    )
                )
            is_str_pk = (
                pa.types.is_string(field.type)
                or pa.types.is_large_string(field.type)
                or (hasattr(pa.types, "is_string_view") and pa.types.is_string_view(field.type))
            )
            if table.num_rows > 0 and is_str_pk and col_arr.null_count == 0:
                stripped = pc.utf8_trim_whitespace(col_arr)
                empty_mask = pc.equal(pc.utf8_length(stripped), 0)
                empty_count = int(pc.sum(empty_mask).as_py() or 0)
                if empty_count > 0:
                    violations.append(
                        SchemaViolation(
                            rule="primary_key_not_empty",
                            column=pk_col,
                            message=(
                                f"Primary key column {pk_col!r} contains {empty_count} "
                                "empty or whitespace-only string(s)."
                            ),
                        )
                    )

        if pk_comparable and table.num_rows > 0:
            pk_rows: list[Any]
            if len(primary_key) == 1:
                pk_rows = table[primary_key[0]].to_pylist()
            else:
                cols = [table[c].to_pylist() for c in primary_key]
                pk_rows = list(zip(*cols, strict=True))
            seen_keys: set[Any] = set()
            dup_samples: list[Any] = []
            dup_count = 0
            for key_val in pk_rows:
                if key_val in seen_keys:
                    dup_count += 1
                    if len(dup_samples) < 5 and key_val not in dup_samples:
                        dup_samples.append(key_val)
                else:
                    seen_keys.add(key_val)
            if dup_count > 0:
                violations.append(
                    SchemaViolation(
                        rule="primary_key_unique",
                        column=primary_key[0] if len(primary_key) == 1 else ",".join(primary_key),
                        message=(
                            f"Primary key {primary_key!r} has {dup_count} duplicate row(s); "
                            f"examples: {dup_samples!r}."
                        ),
                    )
                )

    if violations:
        raise GoldSchemaError(table_name=table_name, violations=violations)
    return schema


def validate_gold_dataframe(
    df: pd.DataFrame,
    *,
    table_name: str,
    primary_key: str | Sequence[str],
    required_columns: Sequence[str] = (),
    table_properties: Mapping[str, str] | None = None,
    allow_empty: bool = False,
) -> pa.Schema:
    """Validate a pandas DataFrame against Gold Delta / Fabric IQ Ontology rules."""
    pk_tuple = _normalize_primary_key(primary_key)
    pre_violations: list[SchemaViolation] = []

    if df.columns.duplicated().any():
        for col in df.columns[df.columns.duplicated()].unique():
            pre_violations.append(
                SchemaViolation(
                    rule="duplicate_column_name",
                    column=str(col),
                    message=f"Duplicate column name {str(col)!r}.",
                )
            )
        raise GoldSchemaError(table_name=table_name, violations=pre_violations)

    for col_name in df.columns:
        series = df[col_name]
        if series.dtype == object:
            for val in series.dropna():
                if isinstance(val, _DISALLOWED_OBJECT_TYPES):
                    pre_violations.append(
                        SchemaViolation(
                            rule="primitive_type_only",
                            column=str(col_name),
                            message=(
                                f"Column {str(col_name)!r} contains non-primitive Python "
                                f"value of type {type(val).__name__}."
                            ),
                        )
                    )
                    break

    try:
        table = pa.Table.from_pandas(df, preserve_index=False)
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as exc:
        pre_violations.append(
            SchemaViolation(
                rule="arrow_conversion_failed",
                column=None,
                message=f"Failed to convert DataFrame to Arrow table: {exc}",
            )
        )
        raise GoldSchemaError(table_name=table_name, violations=pre_violations) from exc

    return _check_arrow_table(
        table,
        table_name=table_name,
        primary_key=pk_tuple,
        required_columns=required_columns,
        table_properties=table_properties,
        allow_empty=allow_empty,
        pre_violations=pre_violations,
    )


def validate_gold_parquet(
    path: Path,
    *,
    table_name: str,
    primary_key: str | Sequence[str],
    required_columns: Sequence[str] = (),
    table_properties: Mapping[str, str] | None = None,
    allow_empty: bool = False,
) -> pa.Schema:
    """Validate a written Parquet file against Gold Delta / Fabric IQ Ontology rules."""
    pk_tuple = _normalize_primary_key(primary_key)
    file_path = Path(path)
    raw_schema = pq.read_schema(file_path)
    seen_names: set[str] = set()
    dup_violations: list[SchemaViolation] = []
    for name in raw_schema.names:
        if name in seen_names:
            dup_violations.append(
                SchemaViolation(
                    rule="duplicate_column_name",
                    column=name,
                    message=f"Duplicate column name {name!r} in Parquet file.",
                )
            )
        seen_names.add(name)
    if dup_violations:
        raise GoldSchemaError(table_name=table_name, violations=dup_violations)

    table = pq.read_table(file_path)
    return _check_arrow_table(
        table,
        table_name=table_name,
        primary_key=pk_tuple,
        required_columns=required_columns,
        table_properties=table_properties,
        allow_empty=allow_empty,
        pre_violations=[],
    )


def write_gold_parquet(
    df: pd.DataFrame,
    path: Path,
    *,
    table_name: str,
    primary_key: str | Sequence[str],
    required_columns: Sequence[str] = (),
    table_properties: Mapping[str, str] | None = None,
    allow_empty: bool = False,
) -> Path:
    """Validate a DataFrame, write it as Parquet without index, and re-validate on disk."""
    validate_gold_dataframe(
        df,
        table_name=table_name,
        primary_key=primary_key,
        required_columns=required_columns,
        table_properties=table_properties,
        allow_empty=allow_empty,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out_path)
    validate_gold_parquet(
        out_path,
        table_name=table_name,
        primary_key=primary_key,
        required_columns=required_columns,
        table_properties=table_properties,
        allow_empty=allow_empty,
    )
    return out_path
