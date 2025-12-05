import ee
import pandas as pd
import geemap
from pathlib import Path
import time
import pyarrow.parquet as pq
import multiprocessing as multipro
import pyarrow.dataset as ds


def _read_rows(path: Path, cols, start: int, length: int):
    """Version-agnostic parquet row slice."""

    dataset = ds.dataset(path)
    scanner = (
        dataset
        .scanner(columns=cols)
    )
    tbl = scanner.to_table()
    return tbl.slice(start, length)

ee.Authenticate()


_ = geemap.Map()

FILE = Path("../data/inference/atlantic_grid_points_large_2.parquet")



NEEDED = [
    "lat", "lon", "time", "unique_id"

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

    # universal helper present since very early geemap
    if hasattr(geemap, "ee_to_geojson"):
        gj = geemap.ee_to_geojson(fc)
        return pd.json_normalize(gj["features"])

    # last-resort: pure Earth-Engine JSON
    info = fc.getInfo()
    return pd.json_normalize(info["features"])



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
        point_data = point_data.set("unique_id", ship_feature.get("unique_id"))


        return point_data


    image_lists = ee.FeatureCollection(
        past_runs.map(lambda specific_run: get_values(specific_run, feature))
    )


    return image_lists




def process_slice(start, length, nominal_scale):
    ee.Initialize(project="gfs-data-loading", opt_url='https://earthengine-highvolume.googleapis.com')
    tbl = _read_rows(FILE, NEEDED, start, length)

    df = tbl.to_pandas()

    batch_path = Path(f"../data/inference/test/slice_{start}_{start+length}.parquet")

    if batch_path.exists():
        print(f"[{batch_path}] batch {start//BATCH + 1} already processed – skipping", flush=True)
        return 1

    t0 = time.time()


    try:
        features = [
            ee.Feature(
                ee.Geometry.Point([row.lon, row.lat]),
                {
                    "time":          pd.to_datetime(row.time),
                    "unique_id":     int(row.unique_id),

                }
            )
            for row in df.itertuples(index=False)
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
                    # <─ collect result
        props_df.to_parquet(batch_path, compression="snappy", index=False)
        print(f"[{batch_path}] batch {start//BATCH + 1} "

            f"({time.time() - t0:.1f}s)", flush=True)

    except Exception as e:
        print(f"[{batch_path}] ⚠︎ batch starting at row {start} failed: {e!r}",
                flush=True)
        return 1


cpus      = min(269, 64)

if __name__ == "__main__":
    total_rows = pq.read_metadata(FILE).num_rows
    nominal_scale = (
        ee.ImageCollection("NOAA/GFS0P25")
        .first().projection().nominalScale().getInfo()
    )
    tasks = [(s, min(BATCH, total_rows - s), nominal_scale)
             for s in range(0, total_rows, BATCH)]

    with multipro.Pool(cpus) as pool:
        pool.starmap(process_slice, tasks)





