"""Fabric-portable pure detection and reconciliation functions for Contoso Coffee."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

_HYPHEN_TRANS = str.maketrans(
    {
        "ー": "-",
        "−": "-",
        "―": "-",
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
        "－": "-",
    }
)

_STORE_ORDER_RE = re.compile(
    r"(?<![A-Z0-9])S(\d{2})[-\s]?(\d{6})[-\s]?(\d{4})(?![A-Z0-9])", re.IGNORECASE
)
_EC_ORDER_RE = re.compile(
    r"(?<![A-Z0-9])EC[-\s]?(\d{6})[-\s]?(\d{5})(?![A-Z0-9])", re.IGNORECASE
)
_SB_ORDER_RE = re.compile(
    r"(?<![A-Z0-9])SB[-\s]?(\d{6})[-\s]?(\d{5})(?![A-Z0-9])", re.IGNORECASE
)
_FULL_LOT_RE = re.compile(
    r"(?<![A-Z0-9])L?(\d{6})[-\s]?(R[12]|[DOP])[-\s]?(\d{2})(?![A-Z0-9])",
    re.IGNORECASE,
)
_PARTIAL_LOT_RE = re.compile(
    r"(?<![A-Z0-9])L?(\d{6})-(R[12]|[DOP])(?![-\s]?\d{2})(?![A-Z0-9])",
    re.IGNORECASE,
)


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def reconcile_closures_and_pos(
    closures_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    *,
    after_time: str = "16:00:00",
    reason_contains: str | None = None,
    closure_types: tuple[str, ...] | None = None,
    channel: str = "店舗",
    order_status: str = "完了",
) -> pd.DataFrame:
    """Reconcile store closure/shortened-hour records against completed POS order headers."""
    cl = closures_df.copy()
    if reason_contains is not None:
        cl = cl[cl["reason"].fillna("").str.contains(reason_contains, regex=False)]
    if closure_types is not None:
        cl = cl[cl["closure_type"].isin(closure_types)]

    if cl.empty:
        return pd.DataFrame(
            columns=[
                "closure_id",
                "store_id",
                "date",
                "closure_type",
                "reason",
                "total_completed_orders",
                "total_sales_incl_tax",
                "after_cutoff_orders",
                "after_cutoff_sales_incl_tax",
                "first_after_order_id",
                "last_after_order_id",
                "last_after_order_time",
            ]
        )

    od = orders_df[
        ["order_id", "order_datetime", "channel", "store_id", "order_status", "total_incl_tax"]
    ].copy()
    od = od[(od["channel"] == channel) & (od["order_status"] == order_status)]
    od = od.drop_duplicates(subset=["order_id"])

    dt_str = od["order_datetime"].astype(str)
    od["order_date"] = dt_str.str.slice(0, 10)
    od["order_time"] = dt_str.str.slice(11, 19)

    # Filter orders down to store-dates present in closures for speed
    closure_keys = cl[["store_id", "date"]].drop_duplicates()
    od = od.merge(
        closure_keys,
        left_on=["store_id", "order_date"],
        right_on=["store_id", "date"],
        how="inner",
    )

    if od.empty:
        all_agg = pd.DataFrame(
            columns=["store_id", "date", "total_completed_orders", "total_sales_incl_tax"]
        )
        after_agg = pd.DataFrame(
            columns=[
                "store_id",
                "date",
                "after_cutoff_orders",
                "after_cutoff_sales_incl_tax",
                "first_after_order_id",
                "last_after_order_id",
                "last_after_order_time",
            ]
        )
    else:
        all_agg = (
            od.groupby(["store_id", "date"], as_index=False)
            .agg(
                total_completed_orders=("order_id", "count"),
                total_sales_incl_tax=("total_incl_tax", "sum"),
            )
        )
        after = od[od["order_time"] > after_time].sort_values(["order_time", "order_id"])
        if after.empty:
            after_agg = pd.DataFrame(
                columns=[
                    "store_id",
                    "date",
                    "after_cutoff_orders",
                    "after_cutoff_sales_incl_tax",
                    "first_after_order_id",
                    "last_after_order_id",
                    "last_after_order_time",
                ]
            )
        else:
            after_agg = (
                after.groupby(["store_id", "date"], as_index=False)
                .agg(
                    after_cutoff_orders=("order_id", "count"),
                    after_cutoff_sales_incl_tax=("total_incl_tax", "sum"),
                    first_after_order_id=("order_id", "first"),
                    last_after_order_id=("order_id", "last"),
                    last_after_order_time=("order_time", "last"),
                )
            )

    merged = cl.merge(all_agg, on=["store_id", "date"], how="left").merge(
        after_agg, on=["store_id", "date"], how="left"
    )
    for int_col in (
        "total_completed_orders",
        "total_sales_incl_tax",
        "after_cutoff_orders",
        "after_cutoff_sales_incl_tax",
    ):
        merged[int_col] = merged[int_col].fillna(0).astype(int)

    return merged.sort_values(["date", "store_id", "closure_id"]).reset_index(drop=True)


def detect_price_changes(price_history_df: pd.DataFrame) -> pd.DataFrame:
    """Detect unit price revisions from product_price_history."""
    ph = price_history_df.sort_values(["product_id", "valid_from"]).copy()
    ph["old_price"] = ph.groupby("product_id")["unit_price"].shift(1)
    changed = ph[ph["old_price"].notna() & (ph["unit_price"] != ph["old_price"])].copy()
    changed["old_price"] = changed["old_price"].astype(int)
    changed["new_price"] = changed["unit_price"].astype(int)
    changed["price_diff"] = changed["new_price"] - changed["old_price"]
    changed["pct_change"] = changed["price_diff"] / changed["old_price"]
    changed = changed.rename(columns={"valid_from": "effective_date"})
    return changed[
        ["product_id", "effective_date", "old_price", "new_price", "price_diff", "pct_change"]
    ].reset_index(drop=True)


def compute_sales_residuals(
    orders_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    calendar_df: pd.DataFrame,
    *,
    channel: str = "店舗",
    order_status: str = "完了",
) -> pd.DataFrame:
    """Compute store-day sales residuals on a full active store x calendar grid."""
    od = orders_df[
        ["order_id", "order_datetime", "channel", "store_id", "order_status", "total_incl_tax"]
    ].copy()
    od = od[(od["channel"] == channel) & (od["order_status"] == order_status)]
    od = od.drop_duplicates(subset=["order_id"])
    od["date"] = od["order_datetime"].astype(str).str.slice(0, 10)

    if od.empty:
        return pd.DataFrame(
            columns=[
                "store_id",
                "date",
                "month",
                "weekday_num",
                "is_holiday",
                "order_count",
                "sales_incl_tax",
                "baseline_sales",
                "residual",
                "residual_pct",
                "z_score",
            ]
        )

    min_date = od["date"].min()
    max_date = od["date"].max()

    cal = calendar_df[(calendar_df["date"] >= min_date) & (calendar_df["date"] <= max_date)][
        ["date", "month", "weekday_num", "is_holiday"]
    ].copy()

    retail_stores = stores_df[stores_df["store_type"] == "直営店"][
        ["store_id", "open_date", "close_date"]
    ].copy()

    grid = retail_stores.merge(cal, how="cross")
    active_mask = grid["date"] >= grid["open_date"].astype(str)
    has_close = grid["close_date"].notna() & (grid["close_date"].astype(str).str.strip() != "")
    active_mask &= (~has_close) | (grid["date"] <= grid["close_date"].astype(str))
    grid = grid[active_mask].drop(columns=["open_date", "close_date"]).reset_index(drop=True)

    daily = (
        od.groupby(["store_id", "date"], as_index=False)
        .agg(
            order_count=("order_id", "count"),
            sales_incl_tax=("total_incl_tax", "sum"),
        )
    )

    df = grid.merge(daily, on=["store_id", "date"], how="left")
    df["order_count"] = df["order_count"].fillna(0).astype(int)
    df["sales_incl_tax"] = df["sales_incl_tax"].fillna(0).astype(int)

    df["baseline_sales"] = df.groupby(["store_id", "month", "weekday_num"])[
        "sales_incl_tax"
    ].transform("median")
    df["residual"] = df["sales_incl_tax"] - df["baseline_sales"]
    df["residual_pct"] = np.where(
        df["baseline_sales"] > 0, df["residual"] / df["baseline_sales"], np.nan
    )

    def _robust_z(series: pd.Series) -> pd.Series:
        med = float(series.median())
        mad = float((series - med).abs().median())
        scale = 1.4826 * mad
        if scale <= 0:
            scale = float(series.std(ddof=0))
        if scale <= 0 or np.isnan(scale):
            return pd.Series(0.0, index=series.index)
        return (series - med) / scale

    df["z_score"] = df.groupby("store_id")["residual"].transform(_robust_z)
    return df.sort_values(["store_id", "date"]).reset_index(drop=True)


def extract_inquiry_ids(
    text: str | None,
    *,
    store_names: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Extract and canonicalize order IDs, lot numbers, and store IDs from free text."""
    if not text:
        return {"order_ids": [], "lot_nos": [], "partial_lot_nos": [], "store_ids": []}

    norm = unicodedata.normalize("NFKC", str(text)).translate(_HYPHEN_TRANS)

    order_matches: list[tuple[int, str]] = []
    for m in _STORE_ORDER_RE.finditer(norm):
        order_matches.append((m.start(), f"S{m.group(1)}-{m.group(2)}-{m.group(3)}"))
    for m in _EC_ORDER_RE.finditer(norm):
        order_matches.append((m.start(), f"EC{m.group(1)}-{m.group(2)}"))
    for m in _SB_ORDER_RE.finditer(norm):
        order_matches.append((m.start(), f"SB{m.group(1)}-{m.group(2)}"))
    order_matches.sort(key=lambda pair: pair[0])
    order_ids = _dedup_preserve([oid for _, oid in order_matches])

    full_spans: list[tuple[int, int]] = []
    lot_nos: list[str] = []
    for m in _FULL_LOT_RE.finditer(norm):
        full_spans.append((m.start(), m.end()))
        lot_nos.append(f"L{m.group(1)}-{m.group(2).upper()}-{m.group(3)}")
    lot_nos = _dedup_preserve(lot_nos)

    partial_lot_nos: list[str] = []
    for m in _PARTIAL_LOT_RE.finditer(norm):
        overlaps_full = any(s <= m.start() and m.end() <= e for s, e in full_spans)
        if not overlaps_full:
            partial_lot_nos.append(f"{m.group(1)}-{m.group(2).upper()}")
    partial_lot_nos = _dedup_preserve(partial_lot_nos)

    store_ids: list[str] = []
    if store_names:
        hits: list[tuple[int, str]] = []
        for sid, sname in sorted(store_names.items(), key=lambda kv: len(kv[1]), reverse=True):
            if not sname:
                continue
            norm_name = unicodedata.normalize("NFKC", sname)
            variants = [norm_name]
            if norm_name.endswith("店") and len(norm_name) > 1:
                stem = norm_name[:-1]
                variants.append(f"{stem}のお店")
            best_idx = min((idx for v in variants if (idx := norm.find(v)) != -1), default=-1)
            if best_idx != -1:
                hits.append((best_idx, sid))
        hits.sort(key=lambda pair: pair[0])
        store_ids = _dedup_preserve([sid for _, sid in hits])

    return {
        "order_ids": order_ids,
        "lot_nos": lot_nos,
        "partial_lot_nos": partial_lot_nos,
        "store_ids": store_ids,
    }
