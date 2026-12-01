import duckdb
from pathlib import Path

n_min_start = None
n_min_end = None
s = 1
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "regime.duckdb"

def calendar(con):
    con.execute("""
        CREATE OR REPLACE VIEW calendar AS
        WITH valid_dates AS (
            SELECT date
            FROM features_sql
            WHERE log_ret IS NOT NULL
                and rv30 IS NOT NULL
            GROUP BY date
            HAVING COUNT(DISTINCT ticker) = 5
        )
        SELECT
            date,
            ROW_NUMBER() OVER (ORDER BY date) - 1 AS day_idx
        FROM valid_dates;

    """)

    con.execute("""
        CREATE OR REPLACE VIEW splitter AS
            WITH valid_dates AS (
                SELECT date
                FROM features_sql
                WHERE log_ret IS NOT NULL
                    and rv30 IS NOT NULL
                GROUP BY date
                HAVING COUNT(DISTINCT ticker) = 5
                ),
            all_dates AS (
                SELECT
                    MIN(date) AS first_valid_date
                FROM valid_dates
            ),
            year_dates AS (
                SELECT
                    YEAR(date) AS year,
                    MIN(date) AS first_date,
                    MAX(date) AS last_date
                FROM valid_dates
                GROUP BY YEAR(date)
            )

            SELECT
                yd.year,
                ad.first_valid_date AS train_start,
                LAG(yd.last_date) OVER (ORDER BY yd.year) AS train_end,
                yd.first_date AS test_start,
                yd.last_date AS test_end
            FROM year_dates AS yd
            CROSS JOIN all_dates as ad
            ORDER BY yd.year;

    """)

    return None

def get_folds(con, first_test_year=2011):
    """Walk-forward folds as a list of dicts (expanding train window, annual step).

    first_test_year=2011 makes N_min = start of sample -> end of 2010 (see README).
    Every fold is strictly causal: training ends before testing starts, and each
    fold trains on everything up to and including the previous fold's test year.
    """
    rows = con.execute("""
        SELECT year, train_start, train_end, test_start, test_end
        FROM splitter
        WHERE year >= ?
        ORDER BY year
    """, [first_test_year]).fetchall()
    keys = ["year", "train_start", "train_end", "test_start", "test_end"]
    folds = [dict(zip(keys, r)) for r in rows]

    for prev, f in zip([None] + folds[:-1], folds):
        assert f["train_end"] is not None, f"fold {f['year']} has no training data"
        assert f["train_start"] <= f["train_end"] < f["test_start"] <= f["test_end"], \
            f"fold {f['year']} is not causal"
        if prev is not None:
            assert f["train_start"] == prev["train_start"], "train window must expand"
            assert f["train_end"] == prev["test_end"], "folds must step by one test period"
    return folds


if __name__ == "__main__":
    con = duckdb.connect(str(DB_PATH))
    calendar(con)
    for f in get_folds(con):
        print(f)