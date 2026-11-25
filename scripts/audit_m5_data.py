import argparse
import json

import duckdb

from split_m5_data import DEVELOPMENT_FILES, MANIFEST, VALID_SALES, records


def audit_development_cleaning(db, null_counts):
    checks = records(db, f"""
        SELECT count(*) AS rows, min(date) AS start_date, max(date) AS end_date,
               count(*) FILTER (WHERE {VALID_SALES}) AS valid_target_rows,
               count(*) FILTER (WHERE NOT coalesce(({VALID_SALES}), false)) AS invalid_target_rows,
               count(*) FILTER (WHERE units_sold IS NULL) AS missing_targets,
               count(*) FILTER (WHERE NOT isfinite(units_sold)) AS nonfinite_targets,
               count(*) FILTER (WHERE units_sold < 0) AS negative_targets,
               count(*) FILTER (WHERE isfinite(units_sold) AND units_sold != trunc(units_sold))
                   AS fractional_targets,
               count(*) FILTER (WHERE units_sold = 0) AS observed_zero_sales_rows,
               count(*) FILTER (WHERE units_sold > 100 AND ({VALID_SALES})) AS valid_rows_over_100_units,
               max(units_sold) FILTER (WHERE {VALID_SALES}) AS maximum_valid_units_sold,
               count(*) - count(DISTINCT (series_id, date)) AS duplicate_series_date_keys,
               count(*) FILTER (
                   WHERE date IS NULL OR series_id IS NULL OR item_id IS NULL OR store_id IS NULL
                      OR series_id IS DISTINCT FROM item_id || '_' || store_id
               ) AS invalid_keys,
               count(*) FILTER (WHERE NOT isfinite(sell_price_observed) OR sell_price_observed <= 0)
                   AS invalid_recorded_prices
        FROM development
    """)[0]
    history = records(db, f"""
        WITH series_history AS (
            SELECT series_id, count(*) FILTER (WHERE {VALID_SALES}) AS valid_rows,
                   date_diff('day', min(date), max(date)) + 1 - count(DISTINCT date)
                       AS missing_days
            FROM development
            GROUP BY series_id
        )
        SELECT count(*) AS development_series,
               count(*) FILTER (WHERE missing_days > 0) AS series_with_internal_gaps,
               coalesce(sum(missing_days), 0) AS missing_days_within_series,
               coalesce(list(series_id ORDER BY series_id) FILTER (WHERE valid_rows = 0), [])
                   AS series_without_valid_development_history
        FROM series_history
    """)[0]
    return {**checks, **history, "nulls_by_column": null_counts}


def main():
    parser = argparse.ArgumentParser(description="Audit the M5 development partitions.")
    parser.add_argument("--cleaning-only", action="store_true", help="Report development cleaning checks only.")
    args = parser.parse_args()
    with duckdb.connect(config={"threads": 4}) as db:
        db.read_parquet(DEVELOPMENT_FILES).create_view("development")
        schema = records(db, "DESCRIBE development")
        null_counts = ", ".join(
            f'count(*) - count("{column["column_name"]}") AS "{column["column_name"]}"'
            for column in schema
        )
        nulls = records(db, f"SELECT {null_counts} FROM development")[0]
        cleaning = audit_development_cleaning(db, nulls)
        if args.cleaning_only:
            print(json.dumps(cleaning, indent=2, default=str))
            return

        manifest = json.loads(MANIFEST.read_text())
        db.execute("""
            CREATE TEMP TABLE development_series AS
            SELECT series_id, count(*) AS rows, min(date) AS first_date, max(date) AS last_date,
                   count(*) FILTER (WHERE units_sold = 0) AS zeros,
                   avg(units_sold) AS mean_units, sum(units_sold) AS total_units
            FROM development
            GROUP BY series_id
        """)

        report = {
            "schema": {column["column_name"]: column["column_type"] for column in schema},
            "timeline": manifest["timeline"],
            "holdout": manifest["holdout"],
            "development": records(db, """
                SELECT count(*) AS rows, count(DISTINCT series_id) AS series,
                       count(*) - count(DISTINCT (series_id, date)) AS duplicate_keys,
                       count(*) FILTER (WHERE units_sold < 0) AS negative_sales,
                       count(*) FILTER (WHERE units_sold = 0) AS zero_sales,
                       count(*) FILTER (WHERE units_sold > 100) AS sales_over_100,
                       min(units_sold) AS min_units, max(units_sold) AS max_units,
                       quantile_cont(units_sold, [0.5, 0.95, 0.99, 0.999]) AS units_quantiles,
                       count(*) FILTER (WHERE NOT isfinite(sell_price_observed)
                                             OR sell_price_observed <= 0) AS invalid_prices
                FROM development
            """)[0],
            "development_nulls": nulls,
            "development_cleaning": cleaning,
            "series_scale_and_sparsity": records(db, """
                SELECT count(*) FILTER (WHERE rows = zeros) AS all_zero_series,
                       count(*) FILTER (WHERE rows != date_diff('day', first_date, last_date) + 1)
                           AS series_with_gaps,
                       count(*) FILTER (WHERE zeros::DOUBLE / rows >= 0.5) AS at_least_half_zero_series,
                       quantile_cont(zeros::DOUBLE / rows, [0.1, 0.5, 0.9]) AS zero_share_quantiles,
                       quantile_cont(mean_units, [0.1, 0.5, 0.9]) AS mean_units_quantiles,
                       sum(total_units) FILTER (WHERE volume_rank <= ceil(0.10 * series_count))
                           / sum(total_units) AS top_decile_unit_share
                FROM (
                    SELECT *, row_number() OVER (ORDER BY total_units DESC) AS volume_rank,
                           count(*) OVER () AS series_count
                    FROM development_series
                )
            """)[0],
            "weekday_means": records(db, """
                SELECT isodow(date) AS weekday, avg(units_sold) AS mean_units
                FROM development GROUP BY 1 ORDER BY 1
            """),
            "month_means_complete_years": records(db, """
                SELECT month(date) AS month, avg(units_sold) AS mean_units
                FROM development
                WHERE date < DATE '2016-01-01'
                GROUP BY 1 ORDER BY 1
            """),
            "year_means_complete_years": records(db, """
                SELECT year(s.date) AS year,
                       avg(s.units_sold) AS all_series_mean,
                       avg(s.units_sold) FILTER (WHERE d.first_date = DATE '2012-01-01'
                                                  AND d.last_date >= DATE '2015-12-31')
                           AS fixed_cohort_mean,
                       count(DISTINCT s.series_id) FILTER (WHERE d.first_date = DATE '2012-01-01'
                                                          AND d.last_date >= DATE '2015-12-31')
                           AS fixed_cohort_series
                FROM development AS s JOIN development_series AS d USING (series_id)
                WHERE s.date < DATE '2016-01-01'
                GROUP BY 1 ORDER BY 1
            """),
            "series_autocorrelation": records(db, """
                WITH lags AS (
                    SELECT series_id, units_sold,
                           lag(units_sold, 1) OVER series AS lag_1,
                           lag(units_sold, 7) OVER series AS lag_7,
                           lag(units_sold, 350) OVER series AS lag_350,
                           lag(units_sold, 364) OVER series AS lag_364
                    FROM development
                    WINDOW series AS (PARTITION BY series_id ORDER BY date)
                ), per_series AS (
                    SELECT corr(units_sold, lag_1) FILTER (WHERE lag_7 IS NOT NULL) AS corr_1,
                           corr(units_sold, lag_7) AS corr_7,
                           corr(units_sold, lag_350) FILTER (WHERE lag_364 IS NOT NULL) AS corr_350,
                           corr(units_sold, lag_364) AS corr_364
                    FROM lags GROUP BY series_id
                )
                SELECT median(corr_1) FILTER (WHERE isfinite(corr_1)) AS lag_1,
                       median(corr_7) FILTER (WHERE isfinite(corr_7)) AS lag_7,
                       median(corr_350) FILTER (WHERE isfinite(corr_350) AND isfinite(corr_364)) AS lag_350,
                       median(corr_364) FILTER (WHERE isfinite(corr_350) AND isfinite(corr_364)) AS lag_364
                FROM per_series
            """)[0],
        }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
