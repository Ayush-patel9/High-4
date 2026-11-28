"""Extended 14-day-safe predictors for the ensemble experiment.

Every sales-derived value for target date t uses observations dated t - 14 or
earlier, selected by calendar date (RANGE frames), so gaps never shift the
cutoff. Calendar features are pure date rules known years in advance; raw event
flags from the source are not used. Lagged prices are optional and use only
completed weeks (t - 21 and earlier); the project excludes prices by default.
"""
from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter

from build_m5_features import EXTRA_FEATURES
from m5_feature_sql import FEATURE_GROUPS, historical
from split_m5_data import FORECAST_LEAD


BASE_GROUPS = ("recent_lags", "rolling_history", "calendar", "annual_history", "item_and_store")
HOLIDAY_WINDOW = 10


def weekday_history(aggregate, weeks, column="units_sold", partition="series_id"):
    return f"""({aggregate.format(column=column)} OVER (
        PARTITION BY {partition}, isodow(date) ORDER BY date
        RANGE BETWEEN INTERVAL {FORECAST_LEAD + 7 * (weeks - 1)} DAY PRECEDING
                  AND INTERVAL {FORECAST_LEAD} DAY PRECEDING))::FLOAT"""


def window(aggregate, oldest, newest=FORECAST_LEAD, partition="series_id"):
    if newest < FORECAST_LEAD or oldest < newest:
        raise ValueError("Windows must end at least 14 days before the target")
    return f"""({aggregate} OVER (
        PARTITION BY {partition} ORDER BY date
        RANGE BETWEEN INTERVAL {oldest} DAY PRECEDING AND INTERVAL {newest} DAY PRECEDING))::FLOAT"""


SERIES_FEATURES = {
    "weekday_mean_8w": weekday_history("avg({column})", 8),
    "weekday_mean_16w": weekday_history("avg({column})", 16),
    "weekday_median_8w": weekday_history("median({column})", 8),
    "weekday_observations_8w": weekday_history("count({column})", 8),
    "sales_median_28d": historical("median(units_sold)", 41),
    "sales_max_28d": historical("max(units_sold)", 41),
    "sales_mean_84d": historical("avg(units_sold)", 97),
    "sales_mean_182d": historical("avg(units_sold)", 195),
    "sales_nonzero_rate_182d": historical("avg((units_sold > 0)::INT)", 195),
    "sales_lag_357d": historical("max(units_sold)", 357, 357),
    "sales_lag_371d": historical("max(units_sold)", 371, 371),
    "days_since_sale": f"""(date - max(CASE WHEN units_sold > 0 THEN date END) OVER (
        PARTITION BY series_id ORDER BY date
        RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL {FORECAST_LEAD} DAY PRECEDING))::FLOAT""",
    "series_age_days": f"""(date - min(date) OVER (
        PARTITION BY series_id ORDER BY date
        RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL {FORECAST_LEAD} DAY PRECEDING))::FLOAT""",
}
PRICE_FEATURES = {
    "price_lag_21d": window("max(sell_price_observed)", 21, 21),
    "price_mean_77d": window("avg(sell_price_observed)", 77, 21),
}
# Daily aggregates are joined back by key and date and then windowed, so they
# obey the same t - 14 rule (their own rows are only read through t - 14).
ITEM_FEATURES = {
    "item_mean_store_sales_28d": window("avg(item_total / item_stores)", 41, partition="item_id"),
    "item_mean_store_sales_7d": window("avg(item_total / item_stores)", 20, partition="item_id"),
    "item_weekday_mean_8w": weekday_history("avg(item_total / item_stores)", 8, partition="item_id"),
}
STORE_FEATURES = {
    "store_total_mean_28d": window("avg(store_total)", 41, partition="store_id"),
    "store_total_mean_7d": window("avg(store_total)", 20, partition="store_id"),
    "store_total_lag_14d": window("max(store_total)", 14, 14, partition="store_id"),
    "store_weekday_mean_8w": weekday_history("avg(store_total)", 8, partition="store_id"),
}
PEER_FEATURES = {
    "other_store_sales_lag_14d": historical("max(other_store_sales)", 14, 14),
    "other_store_sales_mean_28d": historical("avg(other_store_sales)", 41),
}

# Seasonal lift: last year's move from the window we can see now (t-41..t-14,
# shifted back 364 days to t-405..t-378) to the target period (t-371..t-357).
# Everything is a year old, so it ends far before t - 14. Aggregates over items,
# stores and the whole department are less noisy than one series.
LIFT_SERIES = {"sales_mean_ly_28d": historical("avg(units_sold)", 405, 378)}
LIFT_ITEM = {
    "item_mean_ly_28d": window("avg(item_total / item_stores)", 405, 378, partition="item_id"),
    "item_mean_ly_target_15d": window("avg(item_total / item_stores)", 371, 357, partition="item_id"),
}
LIFT_STORE = {
    "store_total_ly_28d": window("avg(store_total)", 405, 378, partition="store_id"),
    "store_total_ly_target_15d": window("avg(store_total)", 371, 357, partition="store_id"),
}
LIFT_DEPARTMENT = {
    "dept_total_mean_28d": window("avg(dept_total)", 41, partition="dept"),
    "dept_total_ly_28d": window("avg(dept_total)", 405, 378, partition="dept"),
    "dept_total_ly_target_15d": window("avg(dept_total)", 371, 357, partition="dept"),
}
LIFT_FEATURES = {**LIFT_SERIES, **LIFT_ITEM, **LIFT_STORE, **LIFT_DEPARTMENT}


def nth_weekday(year, month, weekday, n):
    first = date(year, month, 1)
    day = first + timedelta(days=(weekday - first.weekday()) % 7)
    return day + timedelta(weeks=n - 1)


def last_weekday(year, month, weekday):
    day = date(year, month + 1, 1) - timedelta(days=1)
    return day - timedelta(days=(day.weekday() - weekday) % 7)


def holidays(year):
    return {
        "new_year": date(year, 1, 1),
        "super_bowl": nth_weekday(year, 2, 6, 1),
        "easter": easter(year),
        "mothers_day": nth_weekday(year, 5, 6, 2),
        "memorial_day": last_weekday(year, 5, 0),
        "july_4": date(year, 7, 4),
        "labor_day": nth_weekday(year, 9, 0, 1),
        "halloween": date(year, 10, 31),
        "thanksgiving": nth_weekday(year, 11, 3, 4),
        "christmas": date(year, 12, 25),
    }


HOLIDAYS = tuple(holidays(2015))
CALENDAR_FEATURES = [f"days_to_{name}" for name in HOLIDAYS] + ["is_snap_window", "week_of_month"]


def calendar_table(first, last):
    """Signed days to the nearest occurrence of each rule-based holiday, within +-10 days."""
    dates = pd.date_range(first - timedelta(days=1), last + timedelta(days=1)).date
    frame = {"date": pd.to_datetime(dates)}
    for name in HOLIDAYS:
        occurrences = [holidays(year)[name] for year in range(first.year - 1, last.year + 2)]
        values = []
        for day in dates:
            nearest = min(((o - day).days for o in occurrences), key=abs)
            values.append(float(nearest) if abs(nearest) <= HOLIDAY_WINDOW else None)
        frame[f"days_to_{name}"] = values
    frame["is_snap_window"] = [float(day.day <= 10) for day in dates]  # CA SNAP issues on days 1-10
    frame["week_of_month"] = [float((day.day - 1) // 7) for day in dates]
    return pd.DataFrame(frame).astype({name: "float32" for name in CALENDAR_FEATURES})


def extended_names(include_price=False, include_lift=False):
    return [*SERIES_FEATURES, *PEER_FEATURES, *ITEM_FEATURES, *STORE_FEATURES, *CALENDAR_FEATURES,
            *(PRICE_FEATURES if include_price else ()), *(LIFT_FEATURES if include_lift else ())]


def build_extended_features(db, include_price=False, include_lift=False):
    """Create table ``features`` from view ``development`` (one row per series and date)."""
    base = {column: expr for group in BASE_GROUPS for column, expr in FEATURE_GROUPS[group].items()}
    series = {**base, **EXTRA_FEATURES, **SERIES_FEATURES, **PEER_FEATURES,
              **(PRICE_FEATURES if include_price else {}), **(LIFT_SERIES if include_lift else {})}
    item_features = {**ITEM_FEATURES, **(LIFT_ITEM if include_lift else {})}
    store_features = {**STORE_FEATURES, **(LIFT_STORE if include_lift else {})}
    [(first, last)] = db.sql("SELECT min(date)::DATE, max(date)::DATE FROM development").fetchall()
    db.register("calendar_rules", calendar_table(first, last))
    price = ", sell_price_observed" if include_price else ""
    db.execute(f"""
        CREATE TEMP TABLE features_series AS
        WITH source AS (
            SELECT series_id, item_id, store_id, date, units_sold, snap_CA{price},
                   (sum(units_sold) OVER item_day - units_sold)::FLOAT
                       / nullif(count(*) OVER item_day - 1, 0) AS other_store_sales
            FROM development
            WINDOW item_day AS (PARTITION BY item_id, date)
        )
        SELECT series_id, date, units_sold,
               {", ".join(f"{expr} AS {name}" for name, expr in series.items())}
        FROM source
    """)
    db.execute(f"""
        CREATE TEMP TABLE features_item AS
        WITH daily AS (
            SELECT item_id, date, sum(units_sold)::FLOAT AS item_total, count(*) AS item_stores
            FROM development GROUP BY item_id, date
        )
        SELECT item_id, date, {", ".join(f"{e} AS {n}" for n, e in item_features.items())} FROM daily
    """)
    db.execute(f"""
        CREATE TEMP TABLE features_store AS
        WITH daily AS (
            SELECT store_id, date, sum(units_sold)::FLOAT AS store_total
            FROM development GROUP BY store_id, date
        )
        SELECT store_id, date, {", ".join(f"{e} AS {n}" for n, e in store_features.items())} FROM daily
    """)
    department = ", d.* EXCLUDE (date)" if include_lift else ""
    if include_lift:
        db.execute(f"""
            CREATE TEMP TABLE features_department AS
            WITH daily AS (
                SELECT 'FOODS_3' AS dept, date, sum(units_sold)::FLOAT AS dept_total
                FROM development GROUP BY date
            )
            SELECT date, {", ".join(f"{e} AS {n}" for n, e in LIFT_DEPARTMENT.items())} FROM daily
        """)
    join_department = "JOIN features_department d ON d.date = s.date" if include_lift else ""
    db.execute(f"""
        CREATE TEMP TABLE features AS
        SELECT s.*, (s.date - INTERVAL 14 DAY)::DATE AS forecast_cutoff,
               i.* EXCLUDE (item_id, date), st.* EXCLUDE (store_id, date), c.* EXCLUDE (date){department}
        FROM features_series s
        JOIN features_item i USING (item_id, date)
        JOIN features_store st USING (store_id, date)
        JOIN calendar_rules c ON c.date = s.date
        {join_department}
    """)
    for name in ("features_series", "features_item", "features_store",
                 *(("features_department",) if include_lift else ())):
        db.execute(f"DROP TABLE {name}")
    db.unregister("calendar_rules")
