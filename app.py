"""Cart2Insights — Self-Contained SQL Analytics & Interactive Streamlit Dashboard.

Consolidates database path resolution, parameterized SQLite analytics queries
(CTEs, multi-table JOINs, GROUP BY / HAVING, subqueries, and window functions),
dynamic Observation -> Interpretation -> Business Impact generators, and the
6-section interactive Streamlit UI into a single module.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# =============================================================================
# 1. Configuration & Database Path Resolution
# =============================================================================

DB_ENV_VAR = "CART2INSIGHT_DB_PATH"
ALT_DB_ENV_VAR = "CART2INSIGHTS_DB_PATH"
DEFAULT_DB_FILENAME = "cart_to_insight.db"
PROJECT_ROOT = Path(__file__).resolve().parent

FALLBACK_DB_PATHS: tuple[Path, ...] = (
    PROJECT_ROOT / DEFAULT_DB_FILENAME,
    PROJECT_ROOT / "data" / DEFAULT_DB_FILENAME,
    PROJECT_ROOT / "data" / "processed" / DEFAULT_DB_FILENAME,
    PROJECT_ROOT / "data" / "cleaned" / DEFAULT_DB_FILENAME,
)

CATEGORY_EXPR = (
    "COALESCE(ct.product_category_name_english, p.product_category_name, 'Uncategorized')"
)

PALETTE = {
    "primary": "#1D4ED8",
    "secondary": "#0EA5E9",
    "accent": "#F59E0B",
    "success": "#10B981",
    "danger": "#EF4444",
    "muted": "#64748B",
}

SECTION_OPTIONS = [
    "All Sections",
    "1. Business Overview",
    "2. Sales Analysis",
    "3. Customer Analysis",
    "4. Seller & Product Analysis",
    "5. Delivery Analysis",
    "6. Customer Experience",
]


@dataclass(frozen=True)
class DashboardFilters:
    """Global sidebar filters applied across dashboard queries.

    When a sequence filter (states, statuses, payment_types) is ``None``,
    no restriction is applied for that dimension. When it is an empty sequence,
    queries safely return empty result sets via ``1 = 0``.
    """

    start_date: Optional[str] = None
    end_date: Optional[str] = None
    states: Optional[Sequence[str]] = None
    statuses: Optional[Sequence[str]] = None
    payment_types: Optional[Sequence[str]] = None


def resolve_db_path(db_path: Optional[str | Path] = None) -> Path:
    """Resolve the SQLite database path from arg, env var, or local fallbacks."""
    if db_path is not None:
        return Path(db_path).expanduser().resolve()

    env_path = os.getenv(DB_ENV_VAR) or os.getenv(ALT_DB_ENV_VAR)
    if env_path:
        return Path(env_path).expanduser().resolve()

    for candidate in FALLBACK_DB_PATHS:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved

    return FALLBACK_DB_PATHS[0].resolve()


def get_connection(db_path: Optional[str | Path] = None) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection after verifying the database exists."""
    resolved_path = resolve_db_path(db_path)
    if not resolved_path.exists():
        searched = ", ".join(str(p) for p in FALLBACK_DB_PATHS)
        raise FileNotFoundError(
            f"SQLite database not found at '{resolved_path}'. "
            f"Set environment variable {DB_ENV_VAR} or place '{DEFAULT_DB_FILENAME}' "
            f"in one of: {searched}."
        )
    conn = sqlite3.connect(str(resolved_path), check_same_thread=False)
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -64000;")
    conn.execute("PRAGMA mmap_size = 268435456;")
    return conn


def _run_query(
    query: str,
    params: Sequence[Any] = (),
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Execute a parameterized SQLite query and return a DataFrame."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(query, conn, params=list(params))
    finally:
        conn.close()


# =============================================================================
# 2. Modular SQL Queries (CTEs, JOINs, HAVING, Subqueries, Window Functions)
# =============================================================================


def _append_in_clause(
    clauses: list[str],
    params: list[Any],
    column_expr: str,
    values: Optional[Sequence[str]],
) -> None:
    """Append a parameterized IN (...) predicate, safely handling empty lists."""
    if values is None:
        return
    clean_values = [str(v) for v in values if v is not None]
    if not clean_values:
        clauses.append("1 = 0")
        return
    placeholders = ", ".join("?" for _ in clean_values)
    clauses.append(f"{column_expr} IN ({placeholders})")
    params.extend(clean_values)


def _build_filter_clause(filters: Optional[DashboardFilters]) -> tuple[str, list[Any]]:
    """Build a parameterized WHERE clause and bind parameters from DashboardFilters."""
    if filters is None:
        return "", []

    clauses: list[str] = []
    params: list[Any] = []

    if filters.start_date:
        clauses.append("o.order_purchase_timestamp >= ?")
        params.append(f"{filters.start_date} 00:00:00")

    if filters.end_date:
        clauses.append("o.order_purchase_timestamp <= ?")
        params.append(f"{filters.end_date} 23:59:59")

    _append_in_clause(clauses, params, "c.customer_state", filters.states)
    _append_in_clause(clauses, params, "o.order_status", filters.statuses)

    if filters.payment_types is not None:
        clean_payments = [str(p) for p in filters.payment_types if p is not None]
        if not clean_payments:
            clauses.append("1 = 0")
        else:
            placeholders = ", ".join("?" for _ in clean_payments)
            clauses.append(
                f"o.order_id IN ("
                f"SELECT DISTINCT op.order_id FROM order_payments op "
                f"WHERE op.payment_type IN ({placeholders})"
                f")"
            )
            params.extend(clean_payments)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where_sql, params


def _filtered_orders_cte(filters: Optional[DashboardFilters]) -> tuple[str, list[Any]]:
    """Return the shared filtered_orders CTE and its bound parameters."""
    where_sql, params = _build_filter_clause(filters)
    cte = f"""
    WITH filtered_orders AS MATERIALIZED (
        SELECT
            o.order_id,
            o.customer_id,
            c.customer_unique_id,
            c.customer_city,
            c.customer_state,
            o.order_status,
            o.order_purchase_timestamp,
            o.order_delivered_customer_date,
            o.order_estimated_delivery_date
        FROM orders o
        INNER JOIN customers c ON o.customer_id = c.customer_id
        {where_sql}
    )
    """
    return cte, params


def get_filter_options(db_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Fetch valid date bounds and distinct filter values for sidebar controls."""
    date_df = _run_query(
        """
        SELECT
            MIN(date(order_purchase_timestamp)) AS min_date,
            MAX(date(order_purchase_timestamp)) AS max_date
        FROM orders
        WHERE order_purchase_timestamp IS NOT NULL;
        """,
        db_path=db_path,
    )
    states_df = _run_query(
        """
        SELECT DISTINCT customer_state
        FROM customers
        WHERE customer_state IS NOT NULL
        ORDER BY customer_state;
        """,
        db_path=db_path,
    )
    statuses_df = _run_query(
        """
        SELECT DISTINCT order_status
        FROM orders
        WHERE order_status IS NOT NULL
        ORDER BY order_status;
        """,
        db_path=db_path,
    )
    payments_df = _run_query(
        """
        SELECT DISTINCT payment_type
        FROM order_payments
        WHERE payment_type IS NOT NULL
        ORDER BY payment_type;
        """,
        db_path=db_path,
    )

    min_raw = date_df["min_date"].iloc[0] if not date_df.empty else None
    max_raw = date_df["max_date"].iloc[0] if not date_df.empty else None

    return {
        "min_date": None if pd.isna(min_raw) else str(min_raw),
        "max_date": None if pd.isna(max_raw) else str(max_raw),
        "states": states_df["customer_state"].dropna().tolist(),
        "statuses": statuses_df["order_status"].dropna().tolist(),
        "payment_types": payments_df["payment_type"].dropna().tolist(),
    }


def fetch_overview_kpis(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, float | int]:
    """Compute top-level KPI metrics without payment/review join duplication."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    order_base AS (
        SELECT
            COUNT(DISTINCT order_id) AS total_orders,
            COUNT(DISTINCT customer_unique_id) AS total_customers
        FROM filtered_orders
    ),
    item_agg AS (
        SELECT
            COALESCE(SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)), 0.0)
                AS total_revenue,
            COALESCE(SUM(COALESCE(oi.price, 0.0)), 0.0) AS total_item_sales,
            COALESCE(SUM(COALESCE(oi.freight_value, 0.0)), 0.0) AS total_freight,
            COUNT(*) AS total_items_sold,
            COUNT(DISTINCT oi.order_id) AS orders_with_items,
            COUNT(DISTINCT oi.seller_id) AS total_sellers
        FROM order_items oi
        INNER JOIN filtered_orders fo ON oi.order_id = fo.order_id
    ),
    order_review_avg AS (
        SELECT
            r.order_id,
            AVG(CAST(r.review_score AS REAL)) AS order_review_score
        FROM order_reviews r
        INNER JOIN filtered_orders fo ON r.order_id = fo.order_id
        WHERE r.review_score IS NOT NULL
        GROUP BY r.order_id
    ),
    review_agg AS (
        SELECT COALESCE(AVG(order_review_score), 0.0) AS avg_review_score
        FROM order_review_avg
    )
    SELECT
        ia.total_revenue,
        ia.total_item_sales,
        ia.total_freight,
        ia.total_items_sold,
        ob.total_orders,
        ob.total_customers,
        ia.total_sellers,
        COALESCE(ia.total_revenue / NULLIF(ia.orders_with_items, 0), 0.0) AS aov,
        ra.avg_review_score
    FROM order_base ob
    CROSS JOIN item_agg ia
    CROSS JOIN review_agg ra;
    """
    df = _run_query(query, params, db_path=db_path)
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_item_sales": 0.0,
            "total_freight": 0.0,
            "total_items_sold": 0,
            "total_orders": 0,
            "total_customers": 0,
            "total_sellers": 0,
            "aov": 0.0,
            "avg_review_score": 0.0,
        }

    row = df.iloc[0]
    return {
        "total_revenue": float(row["total_revenue"] or 0.0),
        "total_item_sales": float(row["total_item_sales"] or 0.0),
        "total_freight": float(row["total_freight"] or 0.0),
        "total_items_sold": int(row["total_items_sold"] or 0),
        "total_orders": int(row["total_orders"] or 0),
        "total_customers": int(row["total_customers"] or 0),
        "total_sellers": int(row["total_sellers"] or 0),
        "aov": float(row["aov"] or 0.0),
        "avg_review_score": float(row["avg_review_score"] or 0.0),
    }


def fetch_order_status_mix(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Return order counts and percentage share across order statuses."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    status_counts AS (
        SELECT
            COALESCE(order_status, 'unknown') AS order_status,
            COUNT(DISTINCT order_id) AS order_count
        FROM filtered_orders
        GROUP BY COALESCE(order_status, 'unknown')
    )
    SELECT
        order_status,
        order_count,
        ROUND(order_count * 100.0 / NULLIF(SUM(order_count) OVER (), 0), 2) AS order_share_pct
    FROM status_counts
    ORDER BY order_count DESC;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_payment_mix(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Return payment value, transaction count, and share by payment type."""
    cte, params = _filtered_orders_cte(filters)
    extra_payment_filter = ""
    extra_params: list[Any] = []
    if filters and filters.payment_types is not None:
        clean_payments = [str(p) for p in filters.payment_types if p is not None]
        if not clean_payments:
            extra_payment_filter = "WHERE 1 = 0"
        else:
            placeholders = ", ".join("?" for _ in clean_payments)
            extra_payment_filter = f"WHERE op.payment_type IN ({placeholders})"
            extra_params.extend(clean_payments)

    query = f"""
    {cte},
    payment_agg AS (
        SELECT
            COALESCE(op.payment_type, 'not_defined') AS payment_type,
            COUNT(DISTINCT op.order_id) AS order_count,
            SUM(COALESCE(op.payment_value, 0.0)) AS total_payment_value,
            AVG(COALESCE(op.payment_installments, 0.0)) AS avg_installments
        FROM order_payments op
        WHERE op.order_id IN (SELECT order_id FROM filtered_orders)
          {extra_payment_filter.replace('WHERE ', 'AND ') if extra_payment_filter else ''}
        GROUP BY COALESCE(op.payment_type, 'not_defined')
    )
    SELECT
        payment_type,
        order_count,
        ROUND(total_payment_value, 2) AS total_payment_value,
        ROUND(avg_installments, 2) AS avg_installments,
        ROUND(
            total_payment_value * 100.0 / NULLIF(SUM(total_payment_value) OVER (), 0),
            2
        ) AS value_share_pct
    FROM payment_agg
    ORDER BY total_payment_value DESC;
    """
    return _run_query(query, [*params, *extra_params], db_path=db_path)


def fetch_monthly_sales_trend(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compute monthly revenue, order volume, cumulative revenue, and MoM % via LAG."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    monthly_metrics AS (
        SELECT
            strftime('%Y-%m', fo.order_purchase_timestamp) AS year_month,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS revenue,
            COUNT(DISTINCT fo.order_id) AS order_count,
            COUNT(oi.order_item_id) AS items_sold
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        WHERE fo.order_purchase_timestamp IS NOT NULL
        GROUP BY strftime('%Y-%m', fo.order_purchase_timestamp)
    )
    SELECT
        year_month,
        ROUND(revenue, 2) AS revenue,
        order_count,
        items_sold,
        ROUND(LAG(revenue) OVER (ORDER BY year_month), 2) AS prev_month_revenue,
        ROUND(
            (revenue - LAG(revenue) OVER (ORDER BY year_month)) * 100.0
            / NULLIF(LAG(revenue) OVER (ORDER BY year_month), 0),
            2
        ) AS mom_revenue_pct,
        LAG(order_count) OVER (ORDER BY year_month) AS prev_month_orders,
        ROUND(
            (order_count - LAG(order_count) OVER (ORDER BY year_month)) * 100.0
            / NULLIF(LAG(order_count) OVER (ORDER BY year_month), 0),
            2
        ) AS mom_orders_pct,
        ROUND(
            SUM(revenue) OVER (
                ORDER BY year_month
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ),
            2
        ) AS cumulative_revenue
    FROM monthly_metrics
    ORDER BY year_month;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_revenue_by_category(
    filters: Optional[DashboardFilters] = None,
    limit: int = 100,
    min_orders: int = 1,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Rank translated product categories by revenue with share % and DENSE_RANK."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    category_metrics AS (
        SELECT
            {CATEGORY_EXPR} AS category,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_revenue,
            COUNT(DISTINCT fo.order_id) AS order_count,
            COUNT(*) AS units_sold,
            AVG(COALESCE(oi.price, 0.0)) AS avg_item_price
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        INNER JOIN products p ON oi.product_id = p.product_id
        LEFT JOIN category_translation ct
            ON p.product_category_name = ct.product_category_name
        GROUP BY {CATEGORY_EXPR}
        HAVING COUNT(DISTINCT fo.order_id) >= ?
    ),
    ranked_categories AS (
        SELECT
            DENSE_RANK() OVER (ORDER BY total_revenue DESC) AS revenue_rank,
            category,
            ROUND(total_revenue, 2) AS total_revenue,
            order_count,
            units_sold,
            ROUND(avg_item_price, 2) AS avg_item_price,
            ROUND(
                total_revenue * 100.0 / NULLIF(SUM(total_revenue) OVER (), 0),
                2
            ) AS revenue_share_pct
        FROM category_metrics
    )
    SELECT *
    FROM ranked_categories
    ORDER BY revenue_rank, category
    LIMIT ?;
    """
    return _run_query(query, [*params, min_orders, limit], db_path=db_path)


def fetch_top_products(
    filters: Optional[DashboardFilters] = None,
    limit: int = 15,
    min_units: int = 1,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Rank top-selling products by revenue and units sold."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    product_metrics AS (
        SELECT
            p.product_id,
            {CATEGORY_EXPR} AS category,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_revenue,
            COUNT(*) AS units_sold,
            COUNT(DISTINCT fo.order_id) AS order_count,
            AVG(COALESCE(oi.price, 0.0)) AS avg_price
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        INNER JOIN products p ON oi.product_id = p.product_id
        LEFT JOIN category_translation ct
            ON p.product_category_name = ct.product_category_name
        GROUP BY p.product_id, {CATEGORY_EXPR}
        HAVING COUNT(*) >= ?
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY total_revenue DESC) AS revenue_rank,
        product_id,
        SUBSTR(product_id, 1, 10) AS product_short_id,
        category,
        ROUND(total_revenue, 2) AS total_revenue,
        units_sold,
        order_count,
        ROUND(avg_price, 2) AS avg_price
    FROM product_metrics
    ORDER BY revenue_rank, units_sold DESC
    LIMIT ?;
    """
    return _run_query(query, [*params, min_units, limit], db_path=db_path)


def fetch_sales_by_location(
    filters: Optional[DashboardFilters] = None,
    limit: int = 27,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Aggregate sales revenue, orders, AOV, and market share by customer state."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    state_sales AS (
        SELECT
            COALESCE(fo.customer_state, 'Unknown') AS state,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_revenue,
            COUNT(DISTINCT fo.order_id) AS order_count,
            COUNT(DISTINCT fo.customer_unique_id) AS customer_count
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        GROUP BY COALESCE(fo.customer_state, 'Unknown')
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY total_revenue DESC) AS state_rank,
        state,
        ROUND(total_revenue, 2) AS total_revenue,
        order_count,
        customer_count,
        ROUND(total_revenue / NULLIF(order_count, 0), 2) AS aov,
        ROUND(
            total_revenue * 100.0 / NULLIF(SUM(total_revenue) OVER (), 0),
            2
        ) AS revenue_share_pct
    FROM state_sales
    ORDER BY state_rank, state
    LIMIT ?;
    """
    return _run_query(query, [*params, limit], db_path=db_path)


def fetch_customer_distribution(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compute unique customer counts, share %, and spending by customer state."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    state_customers AS (
        SELECT
            COALESCE(fo.customer_state, 'Unknown') AS state,
            COUNT(DISTINCT fo.customer_unique_id) AS customer_count,
            COUNT(DISTINCT fo.order_id) AS order_count,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_spending
        FROM filtered_orders fo
        LEFT JOIN order_items oi ON fo.order_id = oi.order_id
        GROUP BY COALESCE(fo.customer_state, 'Unknown')
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY customer_count DESC) AS customer_rank,
        state,
        customer_count,
        order_count,
        ROUND(total_spending, 2) AS total_spending,
        ROUND(total_spending / NULLIF(customer_count, 0), 2) AS spend_per_customer,
        ROUND(
            customer_count * 100.0 / NULLIF(SUM(customer_count) OVER (), 0),
            2
        ) AS customer_share_pct
    FROM state_customers
    ORDER BY customer_rank, state;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_customer_spending(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Return customer-level spending, order counts, and spend brackets."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    customer_totals AS (
        SELECT
            fo.customer_unique_id,
            MAX(COALESCE(fo.customer_state, 'Unknown')) AS customer_state,
            COUNT(DISTINCT fo.order_id) AS order_count,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_spending
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        GROUP BY fo.customer_unique_id
    )
    SELECT
        customer_unique_id,
        customer_state,
        order_count,
        ROUND(total_spending, 2) AS total_spending,
        ROUND(total_spending / NULLIF(order_count, 0), 2) AS avg_order_value,
        CASE
            WHEN total_spending < 50 THEN 'Under 50 BRL'
            WHEN total_spending < 150 THEN '50 - 149 BRL'
            WHEN total_spending < 300 THEN '150 - 299 BRL'
            WHEN total_spending < 600 THEN '300 - 599 BRL'
            ELSE '600+ BRL'
        END AS spending_tier
    FROM customer_totals;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_repeat_vs_new_customers(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Segment customers into Repeat (order_count > 1) vs New (order_count = 1)."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    customer_orders AS (
        SELECT
            fo.customer_unique_id,
            COUNT(DISTINCT fo.order_id) AS order_count,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_spending
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        GROUP BY fo.customer_unique_id
    ),
    segmented AS (
        SELECT
            CASE
                WHEN order_count > 1 THEN 'Repeat Customer'
                ELSE 'New Customer'
            END AS customer_segment,
            COUNT(*) AS customer_count,
            SUM(order_count) AS total_orders,
            SUM(total_spending) AS total_revenue,
            AVG(total_spending) AS avg_ltv,
            AVG(CAST(order_count AS REAL)) AS avg_orders
        FROM customer_orders
        GROUP BY
            CASE
                WHEN order_count > 1 THEN 'Repeat Customer'
                ELSE 'New Customer'
            END
    )
    SELECT
        customer_segment,
        customer_count,
        total_orders,
        ROUND(total_revenue, 2) AS total_revenue,
        ROUND(avg_ltv, 2) AS avg_ltv,
        ROUND(avg_orders, 2) AS avg_orders,
        ROUND(
            customer_count * 100.0 / NULLIF(SUM(customer_count) OVER (), 0),
            2
        ) AS customer_share_pct,
        ROUND(
            total_revenue * 100.0 / NULLIF(SUM(total_revenue) OVER (), 0),
            2
        ) AS revenue_share_pct
    FROM segmented
    ORDER BY customer_count DESC;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_top_customers(
    filters: Optional[DashboardFilters] = None,
    limit: int = 15,
    min_orders: int = 1,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Return top customers ranked by total spending with HAVING threshold."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    customer_metrics AS (
        SELECT
            fo.customer_unique_id,
            MAX(COALESCE(fo.customer_state, 'Unknown')) AS state,
            MAX(COALESCE(fo.customer_city, 'Unknown')) AS city,
            COUNT(DISTINCT fo.order_id) AS order_count,
            COUNT(oi.order_item_id) AS items_bought,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_spending
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        GROUP BY fo.customer_unique_id
        HAVING COUNT(DISTINCT fo.order_id) >= ?
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY total_spending DESC) AS spending_rank,
        customer_unique_id,
        SUBSTR(customer_unique_id, 1, 10) AS customer_short_id,
        state,
        city,
        order_count,
        items_bought,
        ROUND(total_spending, 2) AS total_spending,
        ROUND(total_spending / NULLIF(order_count, 0), 2) AS avg_order_value
    FROM customer_metrics
    ORDER BY spending_rank, order_count DESC
    LIMIT ?;
    """
    return _run_query(query, [*params, min_orders, limit], db_path=db_path)


def fetch_seller_performance(
    filters: Optional[DashboardFilters] = None,
    min_orders: int = 5,
    limit: int = 500,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compute seller revenue, distinct orders, ratings, and window ranks."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    order_review_avg AS (
        SELECT
            r.order_id,
            AVG(CAST(r.review_score AS REAL)) AS order_review_score
        FROM order_reviews r
        INNER JOIN filtered_orders fo ON r.order_id = fo.order_id
        WHERE r.review_score IS NOT NULL
        GROUP BY r.order_id
    ),
    seller_agg AS (
        SELECT
            s.seller_id,
            COALESCE(s.seller_state, 'Unknown') AS seller_state,
            COALESCE(s.seller_city, 'Unknown') AS seller_city,
            COUNT(DISTINCT fo.order_id) AS distinct_orders,
            COUNT(*) AS items_sold,
            SUM(COALESCE(oi.price, 0.0)) AS item_revenue,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_revenue,
            AVG(COALESCE(oi.price, 0.0)) AS avg_item_price,
            AVG(ora.order_review_score) AS avg_review_score,
            COUNT(DISTINCT CASE WHEN ora.order_review_score IS NOT NULL THEN fo.order_id END)
                AS reviewed_orders
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        INNER JOIN sellers s ON oi.seller_id = s.seller_id
        LEFT JOIN order_review_avg ora ON fo.order_id = ora.order_id
        GROUP BY s.seller_id, s.seller_state, s.seller_city
        HAVING COUNT(DISTINCT fo.order_id) >= ?
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY total_revenue DESC) AS revenue_rank,
        DENSE_RANK() OVER (ORDER BY distinct_orders DESC) AS orders_rank,
        seller_id,
        SUBSTR(seller_id, 1, 10) AS seller_short_id,
        seller_state,
        seller_city,
        distinct_orders,
        items_sold,
        ROUND(item_revenue, 2) AS item_revenue,
        ROUND(total_revenue, 2) AS total_revenue,
        ROUND(avg_item_price, 2) AS avg_item_price,
        ROUND(avg_review_score, 2) AS avg_review_score,
        reviewed_orders
    FROM seller_agg
    ORDER BY revenue_rank, distinct_orders DESC
    LIMIT ?;
    """
    return _run_query(query, [*params, min_orders, limit], db_path=db_path)


def fetch_category_product_performance(
    filters: Optional[DashboardFilters] = None,
    min_orders: int = 5,
    limit: int = 100,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compare category unit economics, seller breadth, and freight burden."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    cat_agg AS (
        SELECT
            {CATEGORY_EXPR} AS category,
            COUNT(DISTINCT p.product_id) AS distinct_products,
            COUNT(DISTINCT oi.seller_id) AS distinct_sellers,
            COUNT(DISTINCT fo.order_id) AS distinct_orders,
            COUNT(*) AS units_sold,
            SUM(COALESCE(oi.price, 0.0) + COALESCE(oi.freight_value, 0.0)) AS total_revenue,
            AVG(COALESCE(oi.price, 0.0)) AS avg_item_price,
            AVG(COALESCE(oi.freight_value, 0.0)) AS avg_freight_value
        FROM filtered_orders fo
        INNER JOIN order_items oi ON fo.order_id = oi.order_id
        INNER JOIN products p ON oi.product_id = p.product_id
        LEFT JOIN category_translation ct
            ON p.product_category_name = ct.product_category_name
        GROUP BY {CATEGORY_EXPR}
        HAVING COUNT(DISTINCT fo.order_id) >= ?
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY total_revenue DESC) AS revenue_rank,
        category,
        distinct_products,
        distinct_sellers,
        distinct_orders,
        units_sold,
        ROUND(total_revenue, 2) AS total_revenue,
        ROUND(avg_item_price, 2) AS avg_item_price,
        ROUND(avg_freight_value, 2) AS avg_freight_value,
        ROUND(
            avg_freight_value * 100.0 / NULLIF(avg_item_price, 0),
            2
        ) AS freight_to_price_pct
    FROM cat_agg
    ORDER BY revenue_rank, category
    LIMIT ?;
    """
    return _run_query(query, [*params, min_orders, limit], db_path=db_path)


def fetch_delivery_overview(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> dict[str, float | int]:
    """Compute average delivery days, delay days, and on-time vs delayed split."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    delivered_orders AS (
        SELECT
            order_id,
            julianday(order_delivered_customer_date) - julianday(order_purchase_timestamp)
                AS delivery_days,
            julianday(order_delivered_customer_date) - julianday(order_estimated_delivery_date)
                AS delivery_delay
        FROM filtered_orders
        WHERE order_status = 'delivered'
          AND order_purchase_timestamp IS NOT NULL
          AND order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
    )
    SELECT
        COUNT(*) AS delivered_orders,
        COALESCE(AVG(delivery_days), 0.0) AS avg_delivery_days,
        COALESCE(AVG(delivery_delay), 0.0) AS avg_delivery_delay,
        COALESCE(SUM(CASE WHEN delivery_delay <= 0 THEN 1 ELSE 0 END), 0) AS on_time_orders,
        COALESCE(SUM(CASE WHEN delivery_delay > 0 THEN 1 ELSE 0 END), 0) AS delayed_orders,
        COALESCE(
            SUM(CASE WHEN delivery_delay <= 0 THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0),
            0.0
        ) AS on_time_pct,
        COALESCE(
            SUM(CASE WHEN delivery_delay > 0 THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0),
            0.0
        ) AS delayed_pct
    FROM delivered_orders;
    """
    df = _run_query(query, params, db_path=db_path)
    if df.empty:
        return {
            "delivered_orders": 0,
            "avg_delivery_days": 0.0,
            "avg_delivery_delay": 0.0,
            "on_time_orders": 0,
            "delayed_orders": 0,
            "on_time_pct": 0.0,
            "delayed_pct": 0.0,
        }

    row = df.iloc[0]
    return {
        "delivered_orders": int(row["delivered_orders"] or 0),
        "avg_delivery_days": float(row["avg_delivery_days"] or 0.0),
        "avg_delivery_delay": float(row["avg_delivery_delay"] or 0.0),
        "on_time_orders": int(row["on_time_orders"] or 0),
        "delayed_orders": int(row["delayed_orders"] or 0),
        "on_time_pct": float(row["on_time_pct"] or 0.0),
        "delayed_pct": float(row["delayed_pct"] or 0.0),
    }


def fetch_delivery_by_location(
    filters: Optional[DashboardFilters] = None,
    min_orders: int = 1,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Measure delivery speed and delay rate across customer states."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    delivered_orders AS (
        SELECT
            COALESCE(customer_state, 'Unknown') AS state,
            julianday(order_delivered_customer_date) - julianday(order_purchase_timestamp)
                AS delivery_days,
            julianday(order_delivered_customer_date) - julianday(order_estimated_delivery_date)
                AS delivery_delay
        FROM filtered_orders
        WHERE order_status = 'delivered'
          AND order_purchase_timestamp IS NOT NULL
          AND order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
    ),
    state_delivery AS (
        SELECT
            state,
            COUNT(*) AS delivered_orders,
            AVG(delivery_days) AS avg_delivery_days,
            AVG(delivery_delay) AS avg_delivery_delay,
            SUM(CASE WHEN delivery_delay <= 0 THEN 1 ELSE 0 END) AS on_time_orders,
            SUM(CASE WHEN delivery_delay > 0 THEN 1 ELSE 0 END) AS delayed_orders
        FROM delivered_orders
        GROUP BY state
        HAVING COUNT(*) >= ?
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY avg_delivery_days DESC) AS slowest_rank,
        state,
        delivered_orders,
        ROUND(avg_delivery_days, 2) AS avg_delivery_days,
        ROUND(avg_delivery_delay, 2) AS avg_delivery_delay,
        on_time_orders,
        delayed_orders,
        ROUND(delayed_orders * 100.0 / NULLIF(delivered_orders, 0), 2) AS delayed_rate_pct
    FROM state_delivery
    ORDER BY avg_delivery_days DESC, state;
    """
    return _run_query(query, [*params, min_orders], db_path=db_path)


def fetch_delivery_delay_vs_review(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Analyze how delivery timeliness buckets correlate with review scores."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    order_review_avg AS (
        SELECT
            r.order_id,
            AVG(CAST(r.review_score AS REAL)) AS order_review_score
        FROM order_reviews r
        WHERE r.review_score IS NOT NULL
          AND r.order_id IN (SELECT order_id FROM filtered_orders)
        GROUP BY r.order_id
    ),
    delivered_reviews AS (
        SELECT
            o.order_id,
            julianday(o.order_delivered_customer_date) - julianday(o.order_estimated_delivery_date)
                AS delivery_delay,
            ora.order_review_score
        FROM order_review_avg ora
        INNER JOIN orders o ON ora.order_id = o.order_id
        WHERE o.order_status = 'delivered'
          AND o.order_delivered_customer_date IS NOT NULL
          AND o.order_estimated_delivery_date IS NOT NULL
    ),
    bucketed AS (
        SELECT
            CASE
                WHEN delivery_delay <= -3 THEN 'Early (>3d early)'
                WHEN delivery_delay <= 0 THEN 'On-Time (0-3d early)'
                WHEN delivery_delay <= 3 THEN 'Slightly Delayed (1-3d)'
                WHEN delivery_delay <= 7 THEN 'Moderately Delayed (4-7d)'
                ELSE 'Severely Delayed (>7d)'
            END AS delay_bucket,
            CASE
                WHEN delivery_delay <= -3 THEN 1
                WHEN delivery_delay <= 0 THEN 2
                WHEN delivery_delay <= 3 THEN 3
                WHEN delivery_delay <= 7 THEN 4
                ELSE 5
            END AS bucket_order,
            delivery_delay,
            order_review_score
        FROM delivered_reviews
    )
    SELECT
        delay_bucket,
        bucket_order,
        COUNT(*) AS order_count,
        ROUND(AVG(delivery_delay), 2) AS avg_delay_days,
        ROUND(AVG(order_review_score), 2) AS avg_review_score,
        ROUND(
            SUM(CASE WHEN order_review_score <= 2.0 THEN 1 ELSE 0 END) * 100.0
            / NULLIF(COUNT(*), 0),
            2
        ) AS low_rating_pct,
        ROUND(
            COUNT(*) * 100.0 / NULLIF(SUM(COUNT(*)) OVER (), 0),
            2
        ) AS order_share_pct
    FROM bucketed
    GROUP BY delay_bucket, bucket_order
    ORDER BY bucket_order;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_review_distribution(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Return review score (1-5) counts and percentage distribution."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    score_counts AS (
        SELECT
            r.review_score,
            COUNT(*) AS review_count
        FROM order_reviews r
        WHERE r.review_score BETWEEN 1 AND 5
          AND r.order_id IN (SELECT order_id FROM filtered_orders)
        GROUP BY r.review_score
    )
    SELECT
        review_score,
        review_count,
        ROUND(review_count * 100.0 / NULLIF(SUM(review_count) OVER (), 0), 2) AS share_pct
    FROM score_counts
    ORDER BY review_score;
    """
    return _run_query(query, params, db_path=db_path)


def fetch_reviews_by_category(
    filters: Optional[DashboardFilters] = None,
    min_reviews: int = 20,
    limit: int = 100,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Evaluate average review score and polarity across product categories."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    order_review_avg AS (
        SELECT
            r.order_id,
            AVG(CAST(r.review_score AS REAL)) AS order_review_score
        FROM order_reviews r
        WHERE r.review_score IS NOT NULL
          AND r.order_id IN (SELECT order_id FROM filtered_orders)
        GROUP BY r.order_id
    ),
    order_categories AS (
        SELECT DISTINCT
            ora.order_id,
            {CATEGORY_EXPR} AS category,
            ora.order_review_score
        FROM order_review_avg ora
        INNER JOIN order_items oi ON ora.order_id = oi.order_id
        INNER JOIN products p ON oi.product_id = p.product_id
        LEFT JOIN category_translation ct
            ON p.product_category_name = ct.product_category_name
    ),
    category_reviews AS (
        SELECT
            oc.category,
            COUNT(*) AS reviewed_orders,
            AVG(oc.order_review_score) AS avg_review_score,
            SUM(CASE WHEN oc.order_review_score >= 4.5 THEN 1 ELSE 0 END) AS five_star_orders,
            SUM(CASE WHEN oc.order_review_score <= 1.5 THEN 1 ELSE 0 END) AS one_star_orders
        FROM order_categories oc
        GROUP BY oc.category
        HAVING COUNT(*) >= ?
    )
    SELECT
        DENSE_RANK() OVER (ORDER BY avg_review_score DESC) AS rating_rank,
        category,
        reviewed_orders,
        ROUND(avg_review_score, 2) AS avg_review_score,
        ROUND(five_star_orders * 100.0 / NULLIF(reviewed_orders, 0), 2) AS five_star_pct,
        ROUND(one_star_orders * 100.0 / NULLIF(reviewed_orders, 0), 2) AS one_star_pct
    FROM category_reviews
    ORDER BY avg_review_score DESC, reviewed_orders DESC
    LIMIT ?;
    """
    return _run_query(query, [*params, min_reviews, limit], db_path=db_path)


def fetch_rating_vs_delivery(
    filters: Optional[DashboardFilters] = None,
    db_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Compare delivery duration and delay rates across review scores 1-5."""
    cte, params = _filtered_orders_cte(filters)
    query = f"""
    {cte},
    order_review_rounded AS (
        SELECT
            r.order_id,
            CAST(ROUND(AVG(CAST(r.review_score AS REAL))) AS INTEGER) AS review_score
        FROM order_reviews r
        WHERE r.review_score BETWEEN 1 AND 5
          AND r.order_id IN (SELECT order_id FROM filtered_orders)
        GROUP BY r.order_id
    ),
    delivered_scored AS (
        SELECT
            orr.review_score,
            julianday(o.order_delivered_customer_date) - julianday(o.order_purchase_timestamp)
                AS delivery_days,
            julianday(o.order_delivered_customer_date) - julianday(o.order_estimated_delivery_date)
                AS delivery_delay
        FROM order_review_rounded orr
        INNER JOIN orders o ON orr.order_id = o.order_id
        WHERE o.order_status = 'delivered'
          AND o.order_purchase_timestamp IS NOT NULL
          AND o.order_delivered_customer_date IS NOT NULL
          AND o.order_estimated_delivery_date IS NOT NULL
    )
    SELECT
        review_score,
        COUNT(*) AS order_count,
        ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
        ROUND(AVG(delivery_delay), 2) AS avg_delivery_delay,
        ROUND(
            SUM(CASE WHEN delivery_delay > 0 THEN 1 ELSE 0 END) * 100.0
            / NULLIF(COUNT(*), 0),
            2
        ) AS delayed_rate_pct
    FROM delivered_scored
    GROUP BY review_score
    ORDER BY review_score;
    """
    return _run_query(query, params, db_path=db_path)


# =============================================================================
# 3. Business Insight Generators (Observation -> Interpretation -> Impact)
# =============================================================================


@dataclass(frozen=True)
class SectionInsight:
    """Structured three-part business takeaway for a dashboard section."""

    observation: str
    interpretation: str
    business_impact: str


def _empty_insight(section_name: str) -> SectionInsight:
    """Return a safe fallback takeaway when current filters yield no records."""
    return SectionInsight(
        observation=(
            f"No {section_name.lower()} records match the currently selected "
            "sidebar filters."
        ),
        interpretation=(
            "The active combination of date range, customer state, order status, "
            "and payment type excludes all matching transactions."
        ),
        business_impact=(
            "Widen one or more sidebar filters (or reset filters) to restore "
            "sample coverage before making operational decisions."
        ),
    )


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert scalar values to float without raising on None/NaN."""
    if value is None or pd.isna(value):
        return default
    return float(value)


def _fmt_currency(value: Optional[float]) -> str:
    """Format numeric currency values consistently in BRL."""
    return f"BRL {_safe_float(value):,.2f}"


def _fmt_int(value: Optional[float | int]) -> str:
    """Format integer counts with thousands separators."""
    return f"{int(round(_safe_float(value))):,}"


def _fmt_pct(value: Optional[float]) -> str:
    """Format percentage values cleanly."""
    return f"{_safe_float(value):.1f}%"


def _format_category_label(raw_name: Any) -> str:
    """Convert snake_case category names to readable title labels."""
    if raw_name is None or pd.isna(raw_name):
        return "Uncategorized"
    return str(raw_name).replace("_", " ").strip().title()


def generate_overview_insight(
    kpis: Mapping[str, Any],
    status_df: pd.DataFrame,
    payment_df: pd.DataFrame,
) -> SectionInsight:
    """Generate Observation -> Interpretation -> Business Impact for Business Overview."""
    total_orders = int(_safe_float(kpis.get("total_orders")))
    total_revenue = _safe_float(kpis.get("total_revenue"))
    if total_orders == 0:
        return _empty_insight("business overview")

    total_customers = int(_safe_float(kpis.get("total_customers")))
    total_sellers = int(_safe_float(kpis.get("total_sellers")))
    aov = _safe_float(kpis.get("aov"))
    avg_review = _safe_float(kpis.get("avg_review_score"))
    total_freight = _safe_float(kpis.get("total_freight"))
    freight_share = (total_freight / total_revenue * 100.0) if total_revenue > 0 else 0.0

    delivered_share = 0.0
    if not status_df.empty and "order_status" in status_df.columns:
        delivered_rows = status_df[status_df["order_status"] == "delivered"]
        if not delivered_rows.empty:
            delivered_share = _safe_float(delivered_rows["order_share_pct"].iloc[0])

    top_payment_str = "credit card"
    if not payment_df.empty:
        top_pay = payment_df.iloc[0]
        pay_name = str(top_pay.get("payment_type") or "unknown").replace("_", " ")
        pay_share = _safe_float(top_pay.get("value_share_pct"))
        top_payment_str = f"{pay_name} ({_fmt_pct(pay_share)} of payment value)"

    orders_per_customer = total_orders / total_customers if total_customers > 0 else 0.0

    return SectionInsight(
        observation=(
            f"Across {_fmt_int(total_orders)} orders from {_fmt_int(total_customers)} unique customers "
            f"and {_fmt_int(total_sellers)} active sellers, the marketplace generated "
            f"{_fmt_currency(total_revenue)} at an AOV of {_fmt_currency(aov)} and an average review "
            f"score of {avg_review:.2f}/5.00. {top_payment_str.capitalize()} leads checkout volume, and "
            f"delivered orders account for {_fmt_pct(delivered_share)} of filtered orders."
        ),
        interpretation=(
            f"With {orders_per_customer:.2f} orders per customer and freight representing "
            f"{_fmt_pct(freight_share)} of gross order value, marketplace scale is primarily "
            "driven by first-time buyer acquisition rather than high purchase frequency, while "
            "installment-friendly payment rails anchor basket conversion."
        ),
        business_impact=(
            "Prioritize post-purchase retention campaigns (targeted vouchers and category cross-sell) "
            "to lift repeat order frequency, and optimize shipping subsidies or regional fulfillment "
            "to protect net margin on freight-heavy baskets."
        ),
    )


def generate_sales_insight(
    monthly_df: pd.DataFrame,
    category_df: pd.DataFrame,
    location_df: pd.DataFrame,
    top_products_df: pd.DataFrame,
) -> SectionInsight:
    """Generate Observation -> Interpretation -> Business Impact for Sales Analysis."""
    if monthly_df.empty and category_df.empty and location_df.empty:
        return _empty_insight("sales analysis")

    parts_obs: list[str] = []

    if not monthly_df.empty:
        valid_rev = monthly_df.dropna(subset=["revenue"])
        if not valid_rev.empty:
            peak_row = valid_rev.loc[valid_rev["revenue"].idxmax()]
            parts_obs.append(
                f"Monthly revenue peaked in {peak_row['year_month']} at "
                f"{_fmt_currency(peak_row['revenue'])} ({_fmt_int(peak_row['order_count'])} orders)"
            )
        mom_valid = monthly_df.dropna(subset=["mom_revenue_pct"])
        if not mom_valid.empty:
            latest = mom_valid.iloc[-1]
            parts_obs.append(
                f"the latest transition ({latest['year_month']}) recorded "
                f"{_safe_float(latest['mom_revenue_pct']):+.1f}% MoM revenue change"
            )

    top_cat_label = "top categories"
    top3_cat_share = 0.0
    if not category_df.empty:
        top_cat = category_df.iloc[0]
        top_cat_label = _format_category_label(top_cat.get("category"))
        top_cat_share = _safe_float(top_cat.get("revenue_share_pct"))
        top3_cat_share = _safe_float(category_df.head(3)["revenue_share_pct"].sum())
        parts_obs.append(
            f"{top_cat_label} is the #1 category ({_fmt_currency(top_cat.get('total_revenue'))}, "
            f"{_fmt_pct(top_cat_share)} share)"
        )

    top_state_str = ""
    top_state_share = 0.0
    if not location_df.empty:
        top_state = location_df.iloc[0]
        top_state_share = _safe_float(top_state.get("revenue_share_pct"))
        top_state_str = (
            f"Geographically, {top_state['state']} leads with "
            f"{_fmt_currency(top_state.get('total_revenue'))} ({_fmt_pct(top_state_share)} of revenue)."
        )

    top_prod_str = ""
    if not top_products_df.empty:
        prod = top_products_df.iloc[0]
        top_prod_str = (
            f" The top SKU ({prod.get('product_short_id', 'N/A')}) in "
            f"{_format_category_label(prod.get('category'))} generated "
            f"{_fmt_currency(prod.get('total_revenue'))} across {_fmt_int(prod.get('units_sold'))} units."
        )

    lead_obs = ("; ".join(parts_obs) + ". ") if parts_obs else ""
    observation = f"{lead_obs}{top_state_str}{top_prod_str}".strip()
    if not observation:
        return _empty_insight("sales analysis")

    return SectionInsight(
        observation=observation,
        interpretation=(
            f"Revenue exhibits strong Pareto concentration: the top 3 categories capture "
            f"{_fmt_pct(top3_cat_share)} of filtered sales, and demand is heavily anchored in "
            f"leading states ({_fmt_pct(top_state_share)} in the top state alone). "
            "Seasonal surges and late-period shifts highlight sensitivity to promotional peaks."
        ),
        business_impact=(
            f"Double down on inventory depth and seller SLAs in {top_cat_label} and top-3 categories "
            "ahead of seasonal spikes, while deploying regional marketing and carrier partnerships in "
            "under-penetrated states to diversify geographic revenue."
        ),
    )


def generate_customer_insight(
    dist_df: pd.DataFrame,
    spending_df: pd.DataFrame,
    repeat_df: pd.DataFrame,
    top_customers_df: pd.DataFrame,
) -> SectionInsight:
    """Generate Observation -> Interpretation -> Business Impact for Customer Analysis."""
    if dist_df.empty and spending_df.empty and repeat_df.empty:
        return _empty_insight("customer analysis")

    repeat_share = 0.0
    repeat_rev_share = 0.0
    repeat_ltv = 0.0
    new_ltv = 0.0
    if not repeat_df.empty and "customer_segment" in repeat_df.columns:
        rep = repeat_df[repeat_df["customer_segment"] == "Repeat Customer"]
        new = repeat_df[repeat_df["customer_segment"] == "New Customer"]
        if not rep.empty:
            repeat_share = _safe_float(rep["customer_share_pct"].iloc[0])
            repeat_rev_share = _safe_float(rep["revenue_share_pct"].iloc[0])
            repeat_ltv = _safe_float(rep["avg_ltv"].iloc[0])
        if not new.empty:
            new_ltv = _safe_float(new["avg_ltv"].iloc[0])

    median_spend = 0.0
    p90_spend = 0.0
    if not spending_df.empty and "total_spending" in spending_df.columns:
        valid_spend = spending_df["total_spending"].dropna()
        if not valid_spend.empty:
            median_spend = float(valid_spend.median())
            p90_spend = float(valid_spend.quantile(0.90))

    top_state = str(dist_df.iloc[0]["state"]) if not dist_df.empty else "N/A"
    top_state_cust_pct = (
        _safe_float(dist_df.iloc[0].get("customer_share_pct")) if not dist_df.empty else 0.0
    )
    top_cust_spend = (
        _safe_float(top_customers_df.iloc[0].get("total_spending"))
        if not top_customers_df.empty
        else 0.0
    )

    ltv_multiplier = (repeat_ltv / new_ltv) if new_ltv > 0 else 0.0

    return SectionInsight(
        observation=(
            f"Repeat buyers make up {_fmt_pct(repeat_share)} of customers and generate "
            f"{_fmt_pct(repeat_rev_share)} of revenue, spending {_fmt_currency(repeat_ltv)} on average "
            f"versus {_fmt_currency(new_ltv)} for one-time buyers. Median customer spend is "
            f"{_fmt_currency(median_spend)} (90th percentile: {_fmt_currency(p90_spend)}), with "
            f"{top_state} holding {_fmt_pct(top_state_cust_pct)} of unique buyers and the highest-spending "
            f"customer reaching {_fmt_currency(top_cust_spend)}."
        ),
        interpretation=(
            f"Repeat customers deliver {ltv_multiplier:.2f}x the lifetime value of single-order shoppers, "
            "yet the vast majority of customers churn after one purchase. The right-skewed "
            "spending distribution confirms a small VIP cohort drives disproportionate value."
        ),
        business_impact=(
            "Launch automated 30-day and 60-day win-back flows targeting first-time buyers in the "
            "50–150 BRL tier, and introduce a loyalty or free-shipping threshold near the 90th-percentile "
            "basket to expand high-LTV retention."
        ),
    )


def generate_seller_product_insight(
    sellers_df: pd.DataFrame,
    category_perf_df: pd.DataFrame,
) -> SectionInsight:
    """Generate Observation -> Interpretation -> Business Impact for Seller & Product Analysis."""
    if sellers_df.empty and category_perf_df.empty:
        return _empty_insight("seller and product analysis")

    seller_obs = ""
    corr_note = ""
    if not sellers_df.empty:
        top_seller = sellers_df.iloc[0]
        top10_rev = _safe_float(sellers_df.head(10)["total_revenue"].sum())
        total_seller_rev = _safe_float(sellers_df["total_revenue"].sum())
        top10_share = (top10_rev / total_seller_rev * 100.0) if total_seller_rev > 0 else 0.0
        rated_scores = sellers_df["avg_review_score"].dropna()
        avg_seller_rating = _safe_float(rated_scores.mean()) if not rated_scores.empty else 0.0
        seller_obs = (
            f"Among qualifying sellers, top seller {top_seller['seller_short_id']} ({top_seller['seller_state']}) "
            f"generated {_fmt_currency(top_seller['total_revenue'])} across "
            f"{_fmt_int(top_seller['distinct_orders'])} distinct orders; the top 10 sellers capture "
            f"{_fmt_pct(top10_share)} of displayed seller revenue, with a cohort mean rating of "
            f"{avg_seller_rating:.2f}/5.00."
        )
        if len(sellers_df) >= 3:
            corr = sellers_df[["distinct_orders", "total_revenue"]].corr().iloc[0, 1]
            if pd.notna(corr):
                corr_note = f" Order volume and seller revenue show a correlation of r = {corr:.2f}."

    cat_obs = ""
    high_freight_cat = ""
    if not category_perf_df.empty:
        top_cat = category_perf_df.iloc[0]
        freight_sorted = category_perf_df.sort_values(
            "freight_to_price_pct", ascending=False, na_position="last"
        )
        worst_freight = freight_sorted.iloc[0]
        high_freight_cat = _format_category_label(worst_freight.get("category"))
        cat_obs = (
            f" At the category level, {_format_category_label(top_cat['category'])} leads with "
            f"{_fmt_int(top_cat['distinct_sellers'])} sellers and {_fmt_currency(top_cat['total_revenue'])}, "
            f"while {high_freight_cat} carries the highest freight-to-price burden at "
            f"{_fmt_pct(worst_freight.get('freight_to_price_pct'))}."
        )

    observation = f"{seller_obs}{corr_note}{cat_obs}".strip()
    if not observation:
        return _empty_insight("seller and product analysis")

    return SectionInsight(
        observation=observation,
        interpretation=(
            "Supply is concentrated in a small tier of high-throughput merchants whose revenue scales "
            "with order velocity, whereas high freight-to-price categories face price-competitiveness "
            "friction and margin compression from shipping costs."
        ),
        business_impact=(
            "Introduce seller performance tiers (rewarding high-volume, 4.3+ rated merchants with "
            "featured placement) and audit fulfillment/packaging rules in high-freight categories like "
            f"{high_freight_cat or 'bulky SKUs'} to reduce shipping drag on conversion."
        ),
    )


def generate_delivery_insight(
    delivery_overview: Mapping[str, Any],
    location_df: pd.DataFrame,
    delay_review_df: pd.DataFrame,
) -> SectionInsight:
    """Generate Observation -> Interpretation -> Business Impact for Delivery Analysis."""
    delivered_orders = int(_safe_float(delivery_overview.get("delivered_orders")))
    if delivered_orders == 0:
        return _empty_insight("delivery analysis")

    avg_days = _safe_float(delivery_overview.get("avg_delivery_days"))
    avg_delay = _safe_float(delivery_overview.get("avg_delivery_delay"))
    on_time_pct = _safe_float(delivery_overview.get("on_time_pct"))
    delayed_pct = _safe_float(delivery_overview.get("delayed_pct"))
    delayed_orders = int(_safe_float(delivery_overview.get("delayed_orders")))

    state_str = ""
    if len(location_df) >= 2:
        slowest = location_df.iloc[0]
        fastest = location_df.iloc[-1]
        state_str = (
            f" {slowest['state']} experiences the longest transit time "
            f"({_safe_float(slowest['avg_delivery_days']):.1f} days, "
            f"{_fmt_pct(slowest['delayed_rate_pct'])} delayed) compared to {fastest['state']} "
            f"({_safe_float(fastest['avg_delivery_days']):.1f} days)."
        )
    elif len(location_df) == 1:
        only_state = location_df.iloc[0]
        state_str = (
            f" In {only_state['state']}, mean transit time is "
            f"{_safe_float(only_state['avg_delivery_days']):.1f} days "
            f"({_fmt_pct(only_state['delayed_rate_pct'])} delayed)."
        )

    score_drop_str = ""
    if not delay_review_df.empty:
        early_rows = delay_review_df[delay_review_df["bucket_order"] <= 2]
        late_rows = delay_review_df[delay_review_df["bucket_order"] >= 4]
        if not early_rows.empty and not late_rows.empty:
            early_score = _safe_float(early_rows["avg_review_score"].dropna().mean())
            late_score = _safe_float(late_rows["avg_review_score"].dropna().mean())
            score_drop_str = (
                f" Average review score drops from {early_score:.2f} for on-time/early deliveries "
                f"to {late_score:.2f} when orders are delayed by 4+ days."
            )

    return SectionInsight(
        observation=(
            f"Across {_fmt_int(delivered_orders)} delivered orders, mean transit time is {avg_days:.1f} days "
            f"(average variance vs. estimate: {avg_delay:+.1f} days). {_fmt_pct(on_time_pct)} arrived on or "
            f"before the estimated date, while {_fmt_int(delayed_orders)} orders ({_fmt_pct(delayed_pct)}) "
            f"were delayed.{state_str}{score_drop_str}"
        ),
        interpretation=(
            "Although promised delivery buffers keep most orders nominally on time, severe regional "
            "disparities and late-delivery tail events directly erode customer satisfaction—turning "
            "logistics reliability into the primary driver of negative sentiment."
        ),
        business_impact=(
            "Rebalance seller inventory toward regional hubs serving high-delay states, enforce stricter "
            "carrier SLA penalties on >3-day delays, and send proactive delay alerts with compensation "
            "vouchers before the estimated date passes."
        ),
    )


def generate_cx_insight(
    review_dist_df: pd.DataFrame,
    category_reviews_df: pd.DataFrame,
    rating_delivery_df: pd.DataFrame,
) -> SectionInsight:
    """Generate Observation -> Interpretation -> Business Impact for Customer Experience."""
    if review_dist_df.empty and category_reviews_df.empty and rating_delivery_df.empty:
        return _empty_insight("customer experience")

    five_star_pct = 0.0
    one_star_pct = 0.0
    total_reviews = 0
    weighted_avg = 0.0
    if not review_dist_df.empty:
        total_reviews = int(_safe_float(review_dist_df["review_count"].sum()))
        if total_reviews > 0:
            weighted_avg = float(
                (review_dist_df["review_score"] * review_dist_df["review_count"]).sum()
                / total_reviews
            )
        r5 = review_dist_df[review_dist_df["review_score"] == 5]
        r1 = review_dist_df[review_dist_df["review_score"] == 1]
        if not r5.empty:
            five_star_pct = _safe_float(r5["share_pct"].iloc[0])
        if not r1.empty:
            one_star_pct = _safe_float(r1["share_pct"].iloc[0])

    cat_str = ""
    worst_cat_label = "low-scoring categories"
    if len(category_reviews_df) >= 2:
        best_cat = category_reviews_df.iloc[0]
        worst_cat = category_reviews_df.iloc[-1]
        worst_cat_label = _format_category_label(worst_cat.get("category"))
        cat_str = (
            f" {_format_category_label(best_cat['category'])} achieves the highest rating "
            f"({_safe_float(best_cat['avg_review_score']):.2f}), whereas {worst_cat_label} trails at "
            f"{_safe_float(worst_cat['avg_review_score']):.2f} "
            f"({_fmt_pct(worst_cat['one_star_pct'])} 1-star)."
        )
    elif len(category_reviews_df) == 1:
        only_cat = category_reviews_df.iloc[0]
        worst_cat_label = _format_category_label(only_cat.get("category"))
        cat_str = (
            f" {worst_cat_label} averages {_safe_float(only_cat['avg_review_score']):.2f}/5.00 "
            f"across {_fmt_int(only_cat['reviewed_orders'])} reviewed orders."
        )

    delivery_link_str = ""
    if not rating_delivery_df.empty:
        s1 = rating_delivery_df[rating_delivery_df["review_score"] == 1]
        s5 = rating_delivery_df[rating_delivery_df["review_score"] == 5]
        if not s1.empty and not s5.empty:
            delivery_link_str = (
                f" 1-star orders averaged {_safe_float(s1['avg_delivery_days'].iloc[0]):.1f} delivery days "
                f"({_fmt_pct(s1['delayed_rate_pct'].iloc[0])} delayed) vs. "
                f"{_safe_float(s5['avg_delivery_days'].iloc[0]):.1f} days "
                f"({_fmt_pct(s5['delayed_rate_pct'].iloc[0])} delayed) for 5-star orders."
            )

    return SectionInsight(
        observation=(
            f"Across {_fmt_int(total_reviews)} reviews (weighted mean {weighted_avg:.2f}/5.00), "
            f"ratings are polarized: {_fmt_pct(five_star_pct)} are 5-star and {_fmt_pct(one_star_pct)} "
            f"are 1-star.{cat_str}{delivery_link_str}"
        ),
        interpretation=(
            "Customer sentiment follows a classic J-curve where dissatisfaction concentrates sharply in "
            "1-star reviews—heavily co-occurring with late deliveries and specific problem categories "
            "where product expectations or fulfillment quality fail."
        ),
        business_impact=(
            f"Audit quality control, listing accuracy, and packaging in {worst_cat_label}, and trigger "
            "automated customer-support outreach whenever an order crosses its estimated delivery window "
            "to intercept avoidable 1-star reviews."
        ),
    )


# =============================================================================
# 4. Streamlit UI Helpers, Caching & Section Renderers
# =============================================================================


def _configure_page() -> None:
    """Configure Streamlit page metadata and lightweight custom styling."""
    st.set_page_config(
        page_title="Cart2Insights | E-Commerce Analytics",
        page_icon="🛒",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .insight-card {
            background-color: rgba(148, 163, 184, 0.08);
            border-left: 4px solid #1D4ED8;
            border-radius: 0.5rem;
            padding: 1rem 1.15rem;
            margin-top: 0.75rem;
            margin-bottom: 1.5rem;
        }
        .insight-label {
            font-weight: 700;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _to_filters(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
) -> DashboardFilters:
    """Reconstruct DashboardFilters from cacheable primitive values."""
    return DashboardFilters(
        start_date=start_date,
        end_date=end_date,
        states=states,
        statuses=statuses,
        payment_types=payment_types,
    )


@st.cache_data(ttl=600)
def load_filter_options() -> dict[str, Any]:
    """Cache sidebar filter options from SQLite."""
    return get_filter_options()


@st.cache_data(ttl=600)
def load_overview_data(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    filters = _to_filters(start_date, end_date, states, statuses, payment_types)
    return (
        fetch_overview_kpis(filters),
        fetch_order_status_mix(filters),
        fetch_payment_mix(filters),
    )


@st.cache_data(ttl=600)
def load_sales_data(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    filters = _to_filters(start_date, end_date, states, statuses, payment_types)
    return (
        fetch_monthly_sales_trend(filters),
        fetch_revenue_by_category(filters, limit=100),
        fetch_top_products(filters, limit=15),
        fetch_sales_by_location(filters, limit=27),
    )


@st.cache_data(ttl=600)
def load_customer_data(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    filters = _to_filters(start_date, end_date, states, statuses, payment_types)
    return (
        fetch_customer_distribution(filters),
        fetch_customer_spending(filters),
        fetch_repeat_vs_new_customers(filters),
        fetch_top_customers(filters, limit=15),
    )


@st.cache_data(ttl=600)
def load_seller_product_data(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
    min_seller_orders: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    filters = _to_filters(start_date, end_date, states, statuses, payment_types)
    return (
        fetch_seller_performance(filters, min_orders=min_seller_orders, limit=500),
        fetch_category_product_performance(filters, min_orders=5, limit=100),
    )


@st.cache_data(ttl=600)
def load_delivery_data(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    filters = _to_filters(start_date, end_date, states, statuses, payment_types)
    return (
        fetch_delivery_overview(filters),
        fetch_delivery_by_location(filters, min_orders=1),
        fetch_delivery_delay_vs_review(filters),
    )


@st.cache_data(ttl=600)
def load_cx_data(
    start_date: Optional[str],
    end_date: Optional[str],
    states: Optional[tuple[str, ...]],
    statuses: Optional[tuple[str, ...]],
    payment_types: Optional[tuple[str, ...]],
    min_cat_reviews: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    filters = _to_filters(start_date, end_date, states, statuses, payment_types)
    return (
        fetch_review_distribution(filters),
        fetch_reviews_by_category(filters, min_reviews=min_cat_reviews, limit=100),
        fetch_rating_vs_delivery(filters),
    )


def _style_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    """Apply consistent layout styling across all Plotly visualizations."""
    fig.update_layout(
        title=title,
        height=height,
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _format_category_col(df: pd.DataFrame, col: str = "category") -> pd.DataFrame:
    """Return a copy with human-readable category labels."""
    if df.empty or col not in df.columns:
        return df
    out = df.copy()
    out[col] = out[col].fillna("Uncategorized").astype(str).str.replace("_", " ").str.title()
    return out


def render_empty_notice(context: str) -> None:
    """Display a clean banner when active filters return no records."""
    st.info(f"No data available for **{context}** under the current filter selection.")


def render_insight_block(insight: SectionInsight) -> None:
    """Render the Observation -> Interpretation -> Business Impact card block."""
    st.markdown("#### Business Takeaways (Observation → Interpretation → Business Impact)")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="insight-card" style="border-left-color: {PALETTE['primary']};">
                <div class="insight-label" style="color: {PALETTE['primary']};">Observation</div>
                <div>{insight.observation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="insight-card" style="border-left-color: {PALETTE['accent']};">
                <div class="insight-label" style="color: {PALETTE['accent']};">Interpretation</div>
                <div>{insight.interpretation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="insight-card" style="border-left-color: {PALETTE['success']};">
                <div class="insight-label" style="color: {PALETTE['success']};">Business Impact</div>
                <div>{insight.business_impact}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _normalize_multiselect(
    selected: list[str],
    all_options: list[str],
) -> Optional[tuple[str, ...]]:
    """Convert multiselect values into a cacheable filter tuple."""
    if not selected:
        return ()
    if set(selected) == set(all_options):
        return None
    return tuple(sorted(selected))


def _reset_sidebar_filters(
    min_dt: date,
    max_dt: date,
    all_states: list[str],
    all_statuses: list[str],
    all_payments: list[str],
) -> None:
    """Reset all global sidebar filter keys in Streamlit session state."""
    st.session_state["date_range"] = (min_dt, max_dt)
    st.session_state["states_filter"] = list(all_states)
    st.session_state["statuses_filter"] = list(all_statuses)
    st.session_state["payments_filter"] = list(all_payments)


def render_sidebar(options: dict[str, Any]) -> tuple[
    tuple[
        Optional[str],
        Optional[str],
        Optional[tuple[str, ...]],
        Optional[tuple[str, ...]],
        Optional[tuple[str, ...]],
    ],
    str,
]:
    """Render global sidebar filters and return filter arguments plus selected view."""
    st.sidebar.title("Cart2Insights Filters")
    st.sidebar.caption("Global filters apply dynamically across all 6 sections.")

    min_str = options.get("min_date") or "2016-09-01"
    max_str = options.get("max_date") or "2018-10-31"
    min_dt = datetime.strptime(min_str, "%Y-%m-%d").date()
    max_dt = datetime.strptime(max_str, "%Y-%m-%d").date()

    all_states: list[str] = options.get("states", [])
    all_statuses: list[str] = options.get("statuses", [])
    all_payments: list[str] = options.get("payment_types", [])

    st.session_state.setdefault("date_range", (min_dt, max_dt))
    st.session_state.setdefault("states_filter", list(all_states))
    st.session_state.setdefault("statuses_filter", list(all_statuses))
    st.session_state.setdefault("payments_filter", list(all_payments))

    st.sidebar.button(
        "Reset All Filters",
        use_container_width=True,
        on_click=_reset_sidebar_filters,
        args=(min_dt, max_dt, all_states, all_statuses, all_payments),
    )

    raw_dates = st.sidebar.date_input(
        "Purchase Date Range",
        min_value=min_dt,
        max_value=max_dt,
        key="date_range",
    )

    if isinstance(raw_dates, (tuple, list)):
        if len(raw_dates) == 2:
            start_d, end_d = raw_dates[0], raw_dates[1]
        elif len(raw_dates) == 1:
            start_d = end_d = raw_dates[0]
        else:
            start_d, end_d = min_dt, max_dt
    elif isinstance(raw_dates, date):
        start_d = end_d = raw_dates
    else:
        start_d, end_d = min_dt, max_dt

    if start_d > end_d:
        start_d, end_d = end_d, start_d

    selected_states = st.sidebar.multiselect(
        "Customer State",
        options=all_states,
        key="states_filter",
        help="Filter orders by customer state abbreviation.",
    )
    selected_statuses = st.sidebar.multiselect(
        "Order Status",
        options=all_statuses,
        key="statuses_filter",
        help="Filter by order lifecycle status (e.g., delivered, shipped, canceled).",
    )
    selected_payments = st.sidebar.multiselect(
        "Payment Type",
        options=all_payments,
        key="payments_filter",
        help="Filter orders that include at least one selected payment method.",
    )

    st.sidebar.divider()
    active_section = st.sidebar.selectbox(
        "Section View",
        options=SECTION_OPTIONS,
        index=0,
        help="View all sections on one scrollable page or focus on a single section.",
    )
    st.sidebar.caption(f"SQLite source: `{resolve_db_path().name}`")

    filter_args = (
        start_d.isoformat(),
        end_d.isoformat(),
        _normalize_multiselect(selected_states, all_states),
        _normalize_multiselect(selected_statuses, all_statuses),
        _normalize_multiselect(selected_payments, all_payments),
    )
    return filter_args, active_section


def render_business_overview(filter_args: tuple[Any, ...]) -> None:
    """Section 1: Business Overview KPIs, status mix, payment mix, and insights."""
    st.header("1. Business Overview")
    kpis, status_df, payment_df = load_overview_data(*filter_args)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Revenue", f"BRL {kpis['total_revenue']:,.0f}")
    c2.metric("Total Orders", f"{kpis['total_orders']:,}")
    c3.metric("Total Customers", f"{kpis['total_customers']:,}")
    c4.metric("Total Sellers", f"{kpis['total_sellers']:,}")
    c5.metric("Avg Order Value (AOV)", f"BRL {kpis['aov']:,.2f}")
    c6.metric("Avg Review Score", f"{kpis['avg_review_score']:.2f} / 5")

    col_left, col_right = st.columns(2)
    with col_left:
        if status_df.empty:
            render_empty_notice("order status breakdown")
        else:
            fig_status = px.bar(
                status_df,
                x="order_count",
                y="order_status",
                orientation="h",
                text="order_share_pct",
                color="order_count",
                color_continuous_scale="Blues",
                labels={"order_count": "Orders", "order_status": "Order Status"},
            )
            fig_status.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_status.update_layout(
                coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}
            )
            st.plotly_chart(_style_fig(fig_status, "Orders by Status"), use_container_width=True)

    with col_right:
        if payment_df.empty:
            render_empty_notice("payment method mix")
        else:
            pay_clean = payment_df.copy()
            pay_clean["payment_type"] = (
                pay_clean["payment_type"].fillna("not_defined").str.replace("_", " ").str.title()
            )
            fig_pay = px.pie(
                pay_clean,
                names="payment_type",
                values="total_payment_value",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_pay.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(
                _style_fig(fig_pay, "Payment Value Share by Method"), use_container_width=True
            )

    render_insight_block(generate_overview_insight(kpis, status_df, payment_df))


def render_sales_analysis(filter_args: tuple[Any, ...]) -> None:
    """Section 2: Monthly trend (MoM), translated categories, top SKUs, and geography."""
    st.header("2. Sales Analysis")
    monthly_df, category_df, top_products_df, location_df = load_sales_data(*filter_args)

    if monthly_df.empty:
        render_empty_notice("monthly sales trend")
    else:
        col_trend, col_mom = st.columns([3, 2])
        with col_trend:
            fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
            fig_trend.add_trace(
                go.Bar(
                    x=monthly_df["year_month"],
                    y=monthly_df["revenue"],
                    name="Revenue (BRL)",
                    marker_color=PALETTE["primary"],
                    opacity=0.85,
                ),
                secondary_y=False,
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly_df["year_month"],
                    y=monthly_df["order_count"],
                    name="Orders",
                    mode="lines+markers",
                    line=dict(color=PALETTE["accent"], width=2.5),
                ),
                secondary_y=True,
            )
            fig_trend.update_yaxes(title_text="Revenue (BRL)", secondary_y=False)
            fig_trend.update_yaxes(title_text="Order Count", secondary_y=True)
            st.plotly_chart(
                _style_fig(fig_trend, "Monthly Revenue & Order Volume Trend", height=400),
                use_container_width=True,
            )

        with col_mom:
            mom_df = monthly_df.dropna(subset=["mom_revenue_pct"]).copy()
            if mom_df.empty:
                render_empty_notice("month-over-month change (requires 2+ months)")
            else:
                mom_df["direction"] = mom_df["mom_revenue_pct"].apply(
                    lambda x: "Growth" if x >= 0 else "Decline"
                )
                fig_mom = px.bar(
                    mom_df,
                    x="year_month",
                    y="mom_revenue_pct",
                    color="direction",
                    color_discrete_map={
                        "Growth": PALETTE["success"],
                        "Decline": PALETTE["danger"],
                    },
                    labels={"year_month": "Month", "mom_revenue_pct": "MoM Revenue Change (%)"},
                )
                st.plotly_chart(
                    _style_fig(fig_mom, "MoM Revenue Growth (%) via SQL LAG()", height=400),
                    use_container_width=True,
                )

    col_cat, col_loc = st.columns(2)
    with col_cat:
        if category_df.empty:
            render_empty_notice("revenue by product category")
        else:
            top_cat = _format_category_col(category_df.head(12))
            fig_cat = px.bar(
                top_cat,
                x="total_revenue",
                y="category",
                orientation="h",
                text="revenue_share_pct",
                color="total_revenue",
                color_continuous_scale="Teal",
                labels={"total_revenue": "Revenue (BRL)", "category": "Category"},
            )
            fig_cat.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_cat.update_layout(
                coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}
            )
            st.plotly_chart(
                _style_fig(fig_cat, "Top 12 Translated Categories by Revenue", height=420),
                use_container_width=True,
            )

    with col_loc:
        if location_df.empty:
            render_empty_notice("sales by customer state")
        else:
            top_loc = location_df.head(12)
            fig_loc = px.bar(
                top_loc,
                x="state",
                y="total_revenue",
                color="aov",
                text="revenue_share_pct",
                color_continuous_scale="Blues",
                labels={
                    "state": "Customer State",
                    "total_revenue": "Revenue (BRL)",
                    "aov": "AOV",
                },
            )
            fig_loc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(
                _style_fig(fig_loc, "Top States by Sales Revenue & AOV", height=420),
                use_container_width=True,
            )

    st.subheader("Top-Selling Products")
    if top_products_df.empty:
        render_empty_notice("top-selling products")
    else:
        display_prods = _format_category_col(top_products_df)[
            [
                "revenue_rank",
                "product_short_id",
                "category",
                "total_revenue",
                "units_sold",
                "order_count",
                "avg_price",
            ]
        ].rename(
            columns={
                "revenue_rank": "Rank",
                "product_short_id": "Product ID",
                "category": "Category",
                "total_revenue": "Revenue (BRL)",
                "units_sold": "Units Sold",
                "order_count": "Orders",
                "avg_price": "Avg Price (BRL)",
            }
        )
        st.dataframe(display_prods, use_container_width=True, hide_index=True)

    render_insight_block(
        generate_sales_insight(monthly_df, category_df, location_df, top_products_df)
    )


def render_customer_analysis(filter_args: tuple[Any, ...]) -> None:
    """Section 3: Geographic customer spread, spending distribution, repeat vs new, top buyers."""
    st.header("3. Customer Analysis")
    dist_df, spending_df, repeat_df, top_customers_df = load_customer_data(*filter_args)

    col_dist, col_spend = st.columns(2)
    with col_dist:
        if dist_df.empty:
            render_empty_notice("customer distribution by state")
        else:
            top_states = dist_df.head(12)
            fig_dist = px.bar(
                top_states,
                x="state",
                y="customer_count",
                text="customer_share_pct",
                color="spend_per_customer",
                color_continuous_scale="Purples",
                labels={
                    "state": "State",
                    "customer_count": "Unique Customers",
                    "spend_per_customer": "Spend / Customer (BRL)",
                },
            )
            fig_dist.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(
                _style_fig(fig_dist, "Customer Distribution (Top 12 States)"),
                use_container_width=True,
            )

    with col_spend:
        if spending_df.empty:
            render_empty_notice("customer spending distribution")
        else:
            tier_order = [
                "Under 50 BRL",
                "50 - 149 BRL",
                "150 - 299 BRL",
                "300 - 599 BRL",
                "600+ BRL",
            ]
            tier_df = spending_df.groupby("spending_tier", as_index=False).agg(
                customers=("customer_unique_id", "count"),
                total_spend=("total_spending", "sum"),
            )
            tier_df["spending_tier"] = pd.Categorical(
                tier_df["spending_tier"], categories=tier_order, ordered=True
            )
            tier_df = tier_df.sort_values("spending_tier")
            fig_tier = px.bar(
                tier_df,
                x="spending_tier",
                y="customers",
                color="total_spend",
                color_continuous_scale="Blues",
                labels={
                    "spending_tier": "Spending Tier",
                    "customers": "Unique Customers",
                    "total_spend": "Tier Revenue (BRL)",
                },
            )
            st.plotly_chart(
                _style_fig(fig_tier, "Customer Spending Distribution by Tier"),
                use_container_width=True,
            )

    col_rep, col_hist = st.columns(2)
    with col_rep:
        if repeat_df.empty:
            render_empty_notice("repeat vs. new customers")
        else:
            melted = repeat_df.melt(
                id_vars="customer_segment",
                value_vars=["customer_share_pct", "revenue_share_pct"],
                var_name="metric",
                value_name="share_pct",
            )
            melted["metric"] = melted["metric"].replace(
                {
                    "customer_share_pct": "Customer Share (%)",
                    "revenue_share_pct": "Revenue Share (%)",
                }
            )
            fig_rep = px.bar(
                melted,
                x="customer_segment",
                y="share_pct",
                color="metric",
                barmode="group",
                text="share_pct",
                color_discrete_sequence=[PALETTE["primary"], PALETTE["accent"]],
                labels={"customer_segment": "Segment", "share_pct": "Share (%)", "metric": ""},
            )
            fig_rep.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(
                _style_fig(fig_rep, "Repeat vs. New Customers (Order Count > 1)"),
                use_container_width=True,
            )

    with col_hist:
        valid_spending = (
            spending_df["total_spending"].dropna()
            if not spending_df.empty and "total_spending" in spending_df.columns
            else pd.Series(dtype=float)
        )
        if valid_spending.empty:
            render_empty_notice("customer spend histogram")
        else:
            p99 = float(valid_spending.quantile(0.99))
            trimmed = spending_df[spending_df["total_spending"] <= max(p99, 1.0)]
            fig_hist = px.histogram(
                trimmed,
                x="total_spending",
                nbins=40,
                color_discrete_sequence=[PALETTE["secondary"]],
                labels={"total_spending": "Customer Total Spending (BRL, up to P99)"},
            )
            st.plotly_chart(
                _style_fig(fig_hist, "Customer Spend Histogram (Trimmed at 99th Percentile)"),
                use_container_width=True,
            )

    st.subheader("Top Customers by Spending")
    if top_customers_df.empty:
        render_empty_notice("top customers")
    else:
        display_cust = top_customers_df[
            [
                "spending_rank",
                "customer_short_id",
                "state",
                "city",
                "order_count",
                "items_bought",
                "total_spending",
                "avg_order_value",
            ]
        ].rename(
            columns={
                "spending_rank": "Rank",
                "customer_short_id": "Customer ID",
                "state": "State",
                "city": "City",
                "order_count": "Orders",
                "items_bought": "Items",
                "total_spending": "Total Spend (BRL)",
                "avg_order_value": "AOV (BRL)",
            }
        )
        st.dataframe(display_cust, use_container_width=True, hide_index=True)

    render_insight_block(
        generate_customer_insight(dist_df, spending_df, repeat_df, top_customers_df)
    )


def render_seller_product_analysis(filter_args: tuple[Any, ...]) -> None:
    """Section 4: Top sellers, volume vs revenue scatter, category economics, and ratings."""
    st.header("4. Seller & Product Analysis")
    min_orders = st.slider(
        "Minimum Distinct Orders per Seller (HAVING threshold)",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
        key="seller_min_orders",
    )
    sellers_df, category_perf_df = load_seller_product_data(*filter_args, min_orders)

    col_top_rev, col_scatter = st.columns(2)
    with col_top_rev:
        if sellers_df.empty:
            render_empty_notice("top sellers")
        else:
            top10 = sellers_df.head(10).copy()
            top10["label"] = top10["seller_short_id"] + " (" + top10["seller_state"] + ")"
            fig_sellers = px.bar(
                top10,
                x="total_revenue",
                y="label",
                orientation="h",
                text="distinct_orders",
                color="avg_review_score",
                color_continuous_scale="RdYlGn",
                range_color=[1, 5],
                labels={
                    "total_revenue": "Revenue (BRL)",
                    "label": "Seller",
                    "avg_review_score": "Avg Rating",
                },
            )
            fig_sellers.update_traces(texttemplate="%{text} orders", textposition="outside")
            fig_sellers.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(
                _style_fig(fig_sellers, "Top 10 Sellers by Revenue & Rating", height=420),
                use_container_width=True,
            )

    with col_scatter:
        if sellers_df.empty:
            render_empty_notice("seller revenue vs. order volume")
        else:
            fig_sc = px.scatter(
                sellers_df,
                x="distinct_orders",
                y="total_revenue",
                size="items_sold",
                color="avg_review_score",
                color_continuous_scale="RdYlGn",
                range_color=[1, 5],
                hover_data=[
                    "seller_short_id",
                    "seller_state",
                    "avg_item_price",
                    "reviewed_orders",
                ],
                labels={
                    "distinct_orders": "Distinct Orders",
                    "total_revenue": "Total Revenue (BRL)",
                    "avg_review_score": "Avg Rating",
                },
            )
            st.plotly_chart(
                _style_fig(fig_sc, "Seller Revenue vs. Distinct Order Volume", height=420),
                use_container_width=True,
            )

    col_cat_perf, col_ratings = st.columns(2)
    with col_cat_perf:
        if category_perf_df.empty:
            render_empty_notice("category product performance")
        else:
            cat_clean = _format_category_col(category_perf_df.head(15))
            fig_cp = px.bar(
                cat_clean,
                x="category",
                y="total_revenue",
                color="freight_to_price_pct",
                color_continuous_scale="YlOrRd",
                labels={
                    "category": "Category",
                    "total_revenue": "Revenue (BRL)",
                    "freight_to_price_pct": "Freight / Price %",
                },
            )
            fig_cp.update_xaxes(tickangle=35)
            st.plotly_chart(
                _style_fig(fig_cp, "Top 15 Categories: Revenue vs. Freight Ratio", height=420),
                use_container_width=True,
            )

    with col_ratings:
        rated = (
            sellers_df.dropna(subset=["avg_review_score"])
            if not sellers_df.empty
            else sellers_df
        )
        if not rated.empty:
            rated = rated[rated["reviewed_orders"] >= min_orders]
        if rated.empty:
            render_empty_notice("seller ratings distribution")
        else:
            fig_rat = px.histogram(
                rated,
                x="avg_review_score",
                nbins=20,
                color_discrete_sequence=[PALETTE["primary"]],
                labels={"avg_review_score": "Seller Average Review Score"},
            )
            st.plotly_chart(
                _style_fig(fig_rat, "Distribution of Seller Average Ratings", height=420),
                use_container_width=True,
            )

    if not sellers_df.empty:
        with st.expander("View Ranked Seller Leaderboard (Top 25)"):
            st.dataframe(
                sellers_df.head(25)[
                    [
                        "revenue_rank",
                        "orders_rank",
                        "seller_short_id",
                        "seller_state",
                        "distinct_orders",
                        "items_sold",
                        "total_revenue",
                        "avg_item_price",
                        "avg_review_score",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    render_insight_block(generate_seller_product_insight(sellers_df, category_perf_df))


def render_delivery_analysis(filter_args: tuple[Any, ...]) -> None:
    """Section 5: Delivery KPIs, on-time vs delayed, state SLAs, and delay vs review."""
    st.header("5. Delivery Analysis")
    delivery_overview, location_df, delay_review_df = load_delivery_data(*filter_args)

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Delivered Orders", f"{delivery_overview['delivered_orders']:,}")
    d2.metric("Avg Delivery Time", f"{delivery_overview['avg_delivery_days']:.1f} days")
    d3.metric("On-Time Rate (≤ Estimate)", f"{delivery_overview['on_time_pct']:.1f}%")
    d4.metric(
        "Delayed Orders (Delay > 0)",
        f"{delivery_overview['delayed_orders']:,} ({delivery_overview['delayed_pct']:.1f}%)",
    )

    col_split, col_bucket = st.columns(2)
    with col_split:
        if delivery_overview["delivered_orders"] == 0:
            render_empty_notice("on-time vs. delayed breakdown")
        else:
            split_df = pd.DataFrame(
                {
                    "status": ["On-Time / Early (≤ 0d)", "Delayed (> 0d)"],
                    "orders": [
                        delivery_overview["on_time_orders"],
                        delivery_overview["delayed_orders"],
                    ],
                }
            )
            fig_split = px.pie(
                split_df,
                names="status",
                values="orders",
                hole=0.48,
                color="status",
                color_discrete_map={
                    "On-Time / Early (≤ 0d)": PALETTE["success"],
                    "Delayed (> 0d)": PALETTE["danger"],
                },
            )
            fig_split.update_traces(textinfo="percent+label")
            st.plotly_chart(
                _style_fig(fig_split, "On-Time vs. Delayed Orders"), use_container_width=True
            )

    with col_bucket:
        if delay_review_df.empty:
            render_empty_notice("delivery delay vs. review score")
        else:
            fig_dr = make_subplots(specs=[[{"secondary_y": True}]])
            fig_dr.add_trace(
                go.Bar(
                    x=delay_review_df["delay_bucket"],
                    y=delay_review_df["avg_review_score"],
                    name="Avg Review Score",
                    marker_color=PALETTE["primary"],
                    text=delay_review_df["avg_review_score"],
                    textposition="outside",
                ),
                secondary_y=False,
            )
            fig_dr.add_trace(
                go.Scatter(
                    x=delay_review_df["delay_bucket"],
                    y=delay_review_df["low_rating_pct"],
                    name="% Low Reviews (1–2★)",
                    mode="lines+markers",
                    line=dict(color=PALETTE["danger"], width=2.5),
                ),
                secondary_y=True,
            )
            fig_dr.update_yaxes(title_text="Avg Review Score", range=[0, 5.5], secondary_y=False)
            fig_dr.update_yaxes(title_text="Low Rating Share (%)", secondary_y=True)
            st.plotly_chart(
                _style_fig(fig_dr, "Delivery Delay Cohort vs. Customer Review Score"),
                use_container_width=True,
            )

    if location_df.empty:
        render_empty_notice("delivery performance by state")
    else:
        fig_loc = px.bar(
            location_df,
            x="state",
            y="avg_delivery_days",
            color="delayed_rate_pct",
            color_continuous_scale="YlOrRd",
            hover_data=["delivered_orders", "avg_delivery_delay"],
            labels={
                "state": "Customer State",
                "avg_delivery_days": "Avg Delivery Days",
                "delayed_rate_pct": "Delayed Rate (%)",
            },
        )
        st.plotly_chart(
            _style_fig(fig_loc, "Delivery Speed & Delay Rate by State", height=380),
            use_container_width=True,
        )

    render_insight_block(
        generate_delivery_insight(delivery_overview, location_df, delay_review_df)
    )


def render_customer_experience(filter_args: tuple[Any, ...]) -> None:
    """Section 6: Review score distribution, category ratings, and rating vs delivery."""
    st.header("6. Customer Experience")
    min_cat_reviews = st.slider(
        "Minimum Reviewed Orders per Category",
        min_value=1,
        max_value=200,
        value=20,
        step=5,
        key="cx_min_reviews",
    )
    review_dist_df, category_reviews_df, rating_delivery_df = load_cx_data(
        *filter_args, min_cat_reviews
    )

    col_dist, col_deliv = st.columns(2)
    with col_dist:
        if review_dist_df.empty:
            render_empty_notice("review score distribution")
        else:
            fig_rev = px.bar(
                review_dist_df,
                x="review_score",
                y="review_count",
                text="share_pct",
                color="review_score",
                color_continuous_scale="RdYlGn",
                range_color=[1, 5],
                labels={"review_score": "Review Score (1–5)", "review_count": "Reviews"},
            )
            fig_rev.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_rev.update_layout(coloraxis_showscale=False, xaxis=dict(dtick=1))
            st.plotly_chart(
                _style_fig(fig_rev, "Review Score Distribution (1–5 Stars)"),
                use_container_width=True,
            )

    with col_deliv:
        if rating_delivery_df.empty:
            render_empty_notice("rating vs. delivery performance")
        else:
            fig_rd = make_subplots(specs=[[{"secondary_y": True}]])
            fig_rd.add_trace(
                go.Bar(
                    x=rating_delivery_df["review_score"],
                    y=rating_delivery_df["avg_delivery_days"],
                    name="Avg Delivery Days",
                    marker_color=PALETTE["secondary"],
                ),
                secondary_y=False,
            )
            fig_rd.add_trace(
                go.Scatter(
                    x=rating_delivery_df["review_score"],
                    y=rating_delivery_df["delayed_rate_pct"],
                    name="Delayed Rate (%)",
                    mode="lines+markers",
                    line=dict(color=PALETTE["danger"], width=2.5),
                ),
                secondary_y=True,
            )
            fig_rd.update_xaxes(dtick=1, title_text="Review Score")
            fig_rd.update_yaxes(title_text="Avg Delivery Days", secondary_y=False)
            fig_rd.update_yaxes(title_text="Delayed Rate (%)", secondary_y=True)
            st.plotly_chart(
                _style_fig(fig_rd, "Review Score vs. Delivery Speed & Delay Rate"),
                use_container_width=True,
            )

    if category_reviews_df.empty:
        render_empty_notice("reviews by category")
    else:
        col_best, col_worst = st.columns(2)
        cat_clean = _format_category_col(category_reviews_df)
        with col_best:
            best_df = cat_clean.head(10)
            fig_best = px.bar(
                best_df,
                x="avg_review_score",
                y="category",
                orientation="h",
                text="avg_review_score",
                color_discrete_sequence=[PALETTE["success"]],
                labels={"avg_review_score": "Avg Score", "category": "Category"},
            )
            fig_best.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_best.update_layout(
                xaxis=dict(range=[0, 5.4]), yaxis={"categoryorder": "total ascending"}
            )
            st.plotly_chart(
                _style_fig(fig_best, "Top 10 Highest-Rated Categories", height=380),
                use_container_width=True,
            )

        with col_worst:
            worst_df = cat_clean.tail(10).sort_values("avg_review_score", ascending=True)
            fig_worst = px.bar(
                worst_df,
                x="avg_review_score",
                y="category",
                orientation="h",
                text="avg_review_score",
                color_discrete_sequence=[PALETTE["danger"]],
                labels={"avg_review_score": "Avg Score", "category": "Category"},
            )
            fig_worst.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_worst.update_layout(
                xaxis=dict(range=[0, 5.4]), yaxis={"categoryorder": "total descending"}
            )
            st.plotly_chart(
                _style_fig(fig_worst, "Bottom 10 Lowest-Rated Categories", height=380),
                use_container_width=True,
            )

    render_insight_block(
        generate_cx_insight(review_dist_df, category_reviews_df, rating_delivery_df)
    )


# =============================================================================
# 5. Application Entry Point
# =============================================================================


def main() -> None:
    """Entry point for the Cart2Insights Streamlit application."""
    _configure_page()
    st.title("Cart2Insights — Executive Analytics & Business Insights")
    st.caption(
        "Self-contained SQLite-powered e-commerce intelligence covering Sales, Customers, "
        "Sellers & Products, Delivery Performance, and Customer Experience."
    )

    try:
        options = load_filter_options()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            f"Verify that `{DEFAULT_DB_FILENAME}` exists in the project root, `data/`, or "
            f"`data/processed/`, or set `{DB_ENV_VAR}` before running `streamlit run app.py`."
        )
        st.stop()

    filter_args, active_section = render_sidebar(options)

    section_registry = [
        ("1. Business Overview", render_business_overview),
        ("2. Sales Analysis", render_sales_analysis),
        ("3. Customer Analysis", render_customer_analysis),
        ("4. Seller & Product Analysis", render_seller_product_analysis),
        ("5. Delivery Analysis", render_delivery_analysis),
        ("6. Customer Experience", render_customer_experience),
    ]

    for idx, (section_name, renderer) in enumerate(section_registry):
        if active_section in ("All Sections", section_name):
            if idx > 0 and active_section == "All Sections":
                st.divider()
            renderer(filter_args)


if __name__ == "__main__":
    main()
