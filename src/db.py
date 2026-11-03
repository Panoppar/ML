"""Gold-schema connection helper. Same pymysql connection pattern as
clinical-dwh/pipeline/pipeline_metadata.py's _connect_gold() -- this project
uses the dedicated kmch_ml_rw account (SELECT on all of gold, INSERT on
exactly ml_area_community_type/ml_area_profile_cluster)."""

import decimal
import os

import pymysql


def connect():
    return pymysql.connect(
        host=os.environ["DWH_DB_HOST"],
        port=int(os.environ["DWH_DB_PORT"]),
        user=os.environ["DWH_DB_USER"],
        password=os.environ["DWH_DB_PASSWORD"],
        database="gold",
        charset="utf8mb4",
        cursorclass=pymysql.cursors.Cursor,
        connect_timeout=10,
    )


def fetch_df(conn, sql: str, params=None):
    """-> pandas.DataFrame, column names taken from the cursor description.
    pymysql returns DECIMAL columns as decimal.Decimal, which pandas keeps as
    opaque objects (breaks numpy ufuncs like log1p) unless converted here --
    every DECIMAL-typed column in Gold (area_km2, lq_workers, etc.) goes
    through this, so callers never have to remember to cast individually."""
    import pandas as pd

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = [
            tuple(float(v) if isinstance(v, decimal.Decimal) else v for v in row)
            for row in cur.fetchall()
        ]
        columns = [d[0] for d in cur.description]
    return pd.DataFrame(rows, columns=columns)
