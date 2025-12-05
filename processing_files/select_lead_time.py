

import duckdb
import pyarrow.parquet as pq
import os
LEAD_TIMES  = [0, 1, 2, 4, 8, 12, 18, 24, 36, 48]
for LEAD in LEAD_TIMES:
    SRC   = "../data/inference/atlantic_grid_points_large_gfs.parquet"
    DEST  = f"../data/inference/lead_times_gridded_inference/atlantic_grid_points_large_{LEAD}.parquet"

    con = duckdb.connect()

    sql = f"""
    WITH diff AS (                               -- 1️⃣ add the column
        SELECT
            *,
            delta_time - {LEAD} AS lead_time_diff
        FROM read_parquet('{SRC}')
        WHERE delta_time - {LEAD} >= 0           -- 2️⃣ keep only ≥ 0
    ),
    ranked AS (                                  -- 3️⃣ rank inside each trip
        SELECT *,
            ROW_NUMBER() OVER (
                PARTITION BY unique_id
                ORDER BY lead_time_diff       -- smallest diff gets rnk = 1
            ) AS rnk
        FROM diff
    )
    SELECT *
    FROM ranked
    WHERE rnk = 1;                               -- 4️⃣ one row per unique_id
    """

    tbl = con.execute(sql).fetch_arrow_table()
    pq.write_table(tbl, DEST, compression="zstd")
    print("✓ wrote", tbl.num_rows, "rows to", DEST)