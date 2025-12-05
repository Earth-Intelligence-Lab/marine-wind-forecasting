import ee
import pandas as pd
import geemap
from pathlib import Path
import time

import multiprocessing as multipro
from functools import partial


import pyarrow.dataset as ds


ee.Authenticate()
ee.Initialize(project="gfs-data-loading")
_ = geemap.Map()


ERA5_FOLDER = Path("../data/unused_data/era5_folder_parquet")
GFS_OUT_DIR = Path("../data/unused_data/gfs_folder_parquet")
GFS_OUT_DIR.mkdir(parents=True, exist_ok=True)

era5_ds = ds.dataset(ERA5_FOLDER, format="parquet")

NEEDED = [
    "LON", "LAT", "time",
    "ID", "unique_id", "pt_values",
    "u_velocity", "v_velocity",
    "t2m", "d2m", "ssr", "sp", "tp",
    "u10", "v10",
]
BATCH = 250   # ← hard limit Earth-Engine can handle



gfs_dataset = ee.ImageCollection("NOAA/GFS0P25").filter(
    ee.Filter.lte("forecast_hours", 72)
)

nominal_scale = gfs_dataset.first().projection().nominalScale().getInfo()

def fc_to_dataframe(fc):
    """Return a pandas.DataFrame from an EE FeatureCollection—works on any geemap version."""
    import geemap, pandas as pd

    # geemap ≥ 0.26
    if hasattr(geemap, "ee_to_dataframe"):
        return geemap.ee_to_dataframe(fc)

    # geemap 0.22 – 0.25
    if hasattr(geemap, "ee_to_pandas_df"):
        return geemap.ee_to_pandas_df(fc)

    if hasattr(geemap, "ee_to_geojson"):
        gj = geemap.ee_to_geojson(fc)
        return pd.json_normalize(gj["features"])

    info = fc.getInfo()
    return pd.json_normalize(info["features"])

def _ensure_pylist(x):
    """
    Always return a *Python* list:
    • list / tuple           → copy as list
    • NumPy / Arrow array    → .tolist()
    • pandas scalar string   → wrap in one-element list
    • NaN / None             → empty list
    • any other scalar       → one-element list
    """
    if isinstance(x, (list, tuple)):
        return list(x)

    if hasattr(x, "tolist"):
        return list(x.tolist())

    if x is None or (pd.isna(x) if isinstance(x, (float, str)) else False):
        return []

    return [x]

def process_feature(feature):

    specific_time = ee.Date(feature.get("time"))

    specific_time_recent_run = specific_time.advance(
        specific_time.get("hour").mod(6).multiply(-1), "hour"
    )

    specific_time_previous_run = specific_time_recent_run.advance(-6, "hour")
    specific_time_2nd_previous_run = specific_time_previous_run.advance(-6, "hour")
    specific_time_3rd_previous_run = specific_time_2nd_previous_run.advance(-6, "hour")
    specific_time_4th_previous_run = specific_time_3rd_previous_run.advance(-6, "hour")
    specific_time_5th_previous_run = specific_time_4th_previous_run.advance(-6, "hour")
    specific_time_6th_previous_run = specific_time_5th_previous_run.advance(-6, "hour")
    specific_time_7th_previous_run = specific_time_6th_previous_run.advance(-6, "hour")
    specific_time_8th_previous_run = specific_time_7th_previous_run.advance(-6, "hour")


    past_runs = ee.List(
        [
            specific_time_recent_run,
            specific_time_previous_run,
            specific_time_2nd_previous_run,
            specific_time_3rd_previous_run,
            specific_time_4th_previous_run,
            specific_time_5th_previous_run,
            specific_time_6th_previous_run,
            specific_time_7th_previous_run,
            specific_time_8th_previous_run,
        ]
    )

    def get_values(specific_run, ship_feature):

        specific_time = ee.Date(ship_feature.get("time"))
        ship_point = ship_feature.geometry()
        specific_run = ee.Date(specific_run)

        delta_time = specific_time.difference(specific_run, "hour")

        delta_time_ee = ee.Number(delta_time)

        gfs_filtered = gfs_dataset.filterDate(specific_run)

        filtered_image = (
            gfs_filtered.map(
                lambda image: image.set(
                    "difference",
                    ee.Number(image.get("forecast_hours"))
                    .subtract(delta_time_ee)
                    .abs(),
                )
            )
            .sort("difference")
            .first()
        )

        filtered_image = filtered_image.slice(0, 5)

        timestamp = ee.Date(filtered_image.get("system:time_start")).format(
            "YYYY-MM-dd HH:mm:ss"
        )

        point_data = filtered_image.sample(
            region=ship_point,
            scale=nominal_scale,
            geometries=True,
        ).first()


        point_data = point_data.set("prediction_time", timestamp)
        point_data = point_data.set(
            "time", specific_time.format("YYYY-MM-dd HH:mm:ss")
        )
        point_data = point_data.set("LAT", ship_point.coordinates().get(1))
        point_data = point_data.set("LON", ship_point.coordinates().get(0))

        point_data = point_data.set("trip_id", ship_feature.get("trip_id"))
        point_data = point_data.set("unique_id", ship_feature.get("unique_id"))
        point_data = point_data.set("pt_values", ship_feature.get("pt_values"))
        point_data = point_data.set("u_velocity", ship_feature.get("u_velocity"))
        point_data = point_data.set("v_velocity", ship_feature.get("v_velocity"))
        point_data = point_data.set("temperature_era5", ship_feature.get("temperature"))
        point_data = point_data.set("d2m_era5", ship_feature.get("d2m"))
        point_data = point_data.set("ssr_era5", ship_feature.get("ssr"))
        point_data = point_data.set("sp_era5", ship_feature.get("sp"))
        point_data = point_data.set("tp_era5", ship_feature.get("tp"))
        point_data = point_data.set("u_velocity_era5", ship_feature.get("u_velocity_era5"))
        point_data = point_data.set("v_velocity_era5", ship_feature.get("v_velocity_era5"))
        point_data = point_data.set("delta_time", delta_time_ee)

        return point_data

    image_lists = ee.FeatureCollection(
        past_runs.map(lambda specific_run: get_values(specific_run, feature))
    )

    return image_lists




def process_fragment(fragment: ds.FileFragment, nominal_scale: float):
    fname   = Path(fragment.path).name
    out_path = GFS_OUT_DIR / (fname.replace(".parquet", "_gfs.parquet"))

    batch_dir = GFS_OUT_DIR / fname.replace(".parquet", "")
    if not (batch_dir.exists() and any(batch_dir.iterdir())):
        if out_path.exists():
            print(f"[{fname}] already processed – skipping", flush=True)

    batch_dir.mkdir(parents=True, exist_ok=True)
    df = fragment.to_table(columns=NEEDED).to_pandas()
    n_rows  = len(df)
    batches = range(0, n_rows, BATCH)

    batches_counter = 0
    for start in batches:

        batch_path = batch_dir / f"batch_{start//BATCH + 1}.parquet"

        if batch_path.exists():
            print(f"[{fname}] batch {start//BATCH + 1} already processed – skipping", flush=True)
            batches_counter += 1
            continue

        t0 = time.time()
        sub = df.iloc[start : start + BATCH]
        if sub.empty:
            continue

        try:
            features = [
                ee.Feature(
                    ee.Geometry.Point([row.LON, row.LAT]),
                    {
                        "time":          pd.to_datetime(row.time),
                        "trip_id":   ee.List(_ensure_pylist(row.ID)),
                        "pt_values": ee.List(_ensure_pylist(row.pt_values)),
                        "unique_id":     str(row.unique_id),
                        "u_velocity":    float(row.u_velocity),
                        "v_velocity":    float(row.v_velocity),
                        "temperature":   float(row.t2m),
                        "d2m":           float(row.d2m),
                        "ssr":           float(row.ssr),
                        "sp":            float(row.sp),
                        "tp":            float(row.tp),
                        "u_velocity_era5": float(row.u10),
                        "v_velocity_era5": float(row.v10),
                    }
                )
                for row in sub.itertuples(index=False)
            ]

            fc    = ee.FeatureCollection(features)
            batch_fc  = fc.map(process_feature).flatten()
            batch_df  = fc_to_dataframe(batch_fc)
            props_cols = ["id"] + [c for c in batch_df.columns if c.startswith("properties.")]
            props_df   = (
                batch_df[props_cols]
                .rename(columns=lambda c: c.split(".", 1)[1]
                        if c.startswith("properties.") else c)
            )

            done = start + len(sub)
            remain = n_rows - done
            props_df.to_parquet(batch_path, engine="pyarrow", compression="snappy", index=False)
            print(f"[{fname}] batch {start//BATCH + 1}/{len(batches)} "
                f"→ {len(sub)} rows, {remain} remaining "
                f"({time.time() - t0:.1f}s)", flush=True)

        except Exception as e:
            print(f"[{fname}] ⚠︎ batch starting at row {start} failed: {e!r}",
                  flush=True)
            continue



    if batches_counter != len(batches):
        print(f"[{fname}] merging batches")
        batch_files = sorted(batch_dir.glob("batch_*.parquet"))
        pieces = [pd.read_parquet(p) for p in batch_files]
        out_df = pd.concat(pieces, ignore_index=True)

        tmp = out_path.with_suffix(".tmp")
        out_df.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
        tmp.replace(out_path)

    else:
        print('File already completed')


fragments = list(era5_ds.get_fragments())
cpus      = min(len(fragments), 1)



if __name__ == "__main__":
    with multipro.Pool(cpus) as pool:
        pool.map(partial(process_fragment, nominal_scale=nominal_scale), fragments)

