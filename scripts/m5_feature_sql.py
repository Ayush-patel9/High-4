from split_m5_data import FORECAST_LEAD


def historical(aggregate, oldest, newest=FORECAST_LEAD):
    if oldest < newest or newest < FORECAST_LEAD:
        raise ValueError(f"Historical features must end at least {FORECAST_LEAD} days before the target date")
    return f"""
        ({aggregate} OVER (
            PARTITION BY series_id ORDER BY date
            RANGE BETWEEN INTERVAL {oldest} DAY PRECEDING
                      AND INTERVAL {newest} DAY PRECEDING
        ))::FLOAT
    """


FEATURE_GROUPS = {
    "recent_lags": {
        f"sales_lag_{days}d": historical("max(units_sold)", days, days)
        for days in (14, 21, 28, 42, 56)
    },
    "rolling_history": {
        "sales_mean_7d": historical("avg(units_sold)", 20),
        "sales_mean_28d": historical("avg(units_sold)", 41),
        "sales_mean_56d": historical("avg(units_sold)", 69),
        "sales_std_28d": historical("stddev_pop(units_sold)", 41),
        "sales_nonzero_rate_28d": historical("avg((units_sold > 0)::INT)", 41),
        "sales_observed_days_28d": historical("count(units_sold)", 41),
    },
    "calendar": {
        "day_of_week": "isodow(date)::UTINYINT",
        "month": "month(date)::UTINYINT",
        "day_of_month": "day(date)::UTINYINT",
        "snap_CA": "snap_CA",
    },
    "item_and_store": {
        "item_id": "item_id",
        "store_id": "store_id",
    },
    "annual_history": {
        "sales_lag_364d": historical("max(units_sold)", 364, 364),
        "sales_annual_mean_15d": historical("avg(units_sold)", 371, 357),
    },
    "other_store_history": {
        "other_store_sales_lag_14d": historical("max(other_store_sales)", 14, 14),
        "other_store_sales_mean_28d": historical("avg(other_store_sales)", 41),
    },
}

EXTRA_CALENDAR = {
    "day_of_year": "dayofyear(date)::USMALLINT",
    "iso_week_of_year": "week(date)::UTINYINT",
}
COMMON_GROUPS = ("recent_lags", "rolling_history", "calendar", "annual_history")
COMMON_FEATURES = (
    "sales_lag_14d", "sales_lag_21d", "sales_lag_28d", "sales_lag_42d",
    "sales_lag_56d", "sales_lag_364d", "sales_mean_7d", "sales_mean_28d",
    "sales_mean_56d", "sales_std_28d", "sales_nonzero_rate_28d",
    "sales_observed_days_28d", "day_of_week", "month", "day_of_month",
    "day_of_year", "iso_week_of_year",
)


def feature_names(groups):
    return [column for group in groups for column in FEATURE_GROUPS[group]]


def build_feature_table(db, groups=tuple(FEATURE_GROUPS), extra_features=None, *, selected=None):
    expressions = {
        column: expression
        for group in groups
        for column, expression in FEATURE_GROUPS[group].items()
    }
    expressions.update(extra_features or {})
    if selected is not None:
        expressions = {name: expressions[name] for name in selected}
    columns = ",\n".join(f"{expression} AS {name}" for name, expression in expressions.items())
    source = "development"
    if "other_store_history" in groups:
        source = """(
            SELECT *,
                   (sum(units_sold) OVER item_day - units_sold)::FLOAT
                       / nullif(count(*) OVER item_day - 1, 0) AS other_store_sales
            FROM development
            WINDOW item_day AS (PARTITION BY item_id, date)
        )"""
    db.execute(f"""
        CREATE TEMP TABLE features AS
        SELECT series_id, date, units_sold, {columns}
        FROM {source}
    """)


def build_common_feature_table(db):
    """Build the ordered inputs for the final comparison models."""
    build_feature_table(db, COMMON_GROUPS, EXTRA_CALENDAR, selected=COMMON_FEATURES)
