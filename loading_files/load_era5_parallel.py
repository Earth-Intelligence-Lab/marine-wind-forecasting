import xarray as xr
from pathlib import Path
import s3fs
import numpy as np
import pandas as pd
import time
import multiprocessing as multipro

def GetZarrStore(key):
        aws_secret_access_key_id = "-"
        aws_access_key_id = "-"

        fs = s3fs.S3FileSystem(
            anon=False, key=aws_access_key_id, secret=aws_secret_access_key_id
        )
        store = s3fs.S3Map(
            f"s3://resresearcher-jgiezend-767397697436/WindData/ERA5/World_zarr/surface_{key}.zarr/",
            s3=fs,
        )
        return store

def load_correct_data(target_lons: list, target_lats: list, key, time_selected):
    store = GetZarrStore(key)

    with xr.open_zarr(store) as data_global:
        timer_start = time.time()

        total_times = data_global.valid_time.values
        total_lats = data_global.latitude.values
        total_lons = data_global.longitude.values
        lat_diff = np.abs(total_lats[:, None] - target_lats)
        lon_diff = np.abs(total_lons[:, None] - target_lons)
        time_diff = np.abs(total_times[:, None] - time_selected)

        lat_indices = np.argmin(lat_diff, axis=0)
        lon_indices = np.argmin(lon_diff, axis=0)
        time_indices = np.argmin(time_diff, axis=0)


        values_sel = data_global.isel(
            valid_time=xr.DataArray(time_indices, dims="points"),
            latitude=xr.DataArray(lat_indices, dims="points"),
            longitude=xr.DataArray(lon_indices, dims="points"),
        )

        loaded_values = values_sel.chunk()

        u10 = loaded_values.u10.values
        v10 = loaded_values.v10.values
        lat10 = loaded_values.latitude.values
        lon10 = loaded_values.longitude.values
        time10 = loaded_values.valid_time.values
        temperature = loaded_values.t2m.values
        d2m = loaded_values.d2m.values
        ssr = loaded_values.ssr.values
        sp = loaded_values.sp.values
        tp = loaded_values.tp.values
        swh = loaded_values.swh.values
        mwp = loaded_values.mwp.values
        mwd = loaded_values.mwd.values
        sst = loaded_values.sst.values

        print("time to load data", time.time() - timer_start)
    return (
        u10,
        v10,
        lat10,
        lon10,
        time10,
        temperature,
        d2m,
        ssr,
        sp,
        tp,
        swh,
        mwd,
        mwp,
        sst,
    )

if __name__ == "__main__":

    dataset = pd.DataFrame()
    for i in range(1):

        df = pd.read_csv(f"data/ships_data/unused_data/global_unused_data.csv")
        dataset = pd.concat([dataset, df])

    dataset = dataset.reset_index(drop=True)

    time_steps = np.array(
        [np.datetime64(t) for t in dataset["time"].values]
    )
    num_points = len(time_steps)
    print(len(time_steps))
    latitudes = dataset["LAT"].values
    longitudes = dataset["LON"].values
    d_values = dataset["D"].values
    w_values = dataset["W"].values
    idx_list = dataset.index.values



    latitudes_dict = {}
    longitudes_dict = {}
    time_steps_dict = {}
    id_folder_trip_dict = {}
    idx_list_dict = {}
    d_values_dict = {}
    w_values_dict = {}

    for i in range(len(time_steps)):
        year = time_steps[i].astype("datetime64[Y]").astype(int) + 1970
        month = (time_steps[i].astype("datetime64[M]").astype(int) % 12) + 1
        key = f"{year}_{month}"
        if key not in latitudes_dict:
            latitudes_dict[key] = [latitudes[i]]
            longitudes_dict[key] = [longitudes[i]]
            time_steps_dict[key] = [time_steps[i]]
            d_values_dict[key] = [d_values[i]]
            w_values_dict[key] = [w_values[i]]
            idx_list_dict[key] = [idx_list[i]]
        else:
            latitudes_dict[key].append(
                latitudes[i]
            )
            longitudes_dict[key].append(
                longitudes[i]
            )
            time_steps_dict[key].append(time_steps[i])
            d_values_dict[key].append(d_values[i])
            w_values_dict[key].append(w_values[i])
            idx_list_dict[key].append(idx_list[i])

    def process_key(key):
        target_file = Path(
            f"data/ships_data/unused_data/era5_folder/global_unused_data_{key}.csv"
        )
        if target_file.exists():
            return pd.read_csv(target_file)

        latitudes = latitudes_dict[key]
        longitudes = longitudes_dict[key]
        time_steps = time_steps_dict[key]
        d_data = d_values_dict[key]
        w_data = w_values_dict[key]

        (
            u10,
            v10,
            lat10,
            lon10,
            time10,
            temp10,
            d2m10,
            ssr10,
            sp10,
            tp10,
            swh10,
            mwd10,
            mwp10,
            sst10,
        ) = load_correct_data(
            longitudes, latitudes, key, time_steps
        )

        era5_df_temp = pd.DataFrame(
            {
                "LON": longitudes,
                "LAT": latitudes,
                "time": time_steps,
                "D": d_data,
                "W": w_data,
                "u_velocity_era5": u10,
                "v_velocity_era5": v10,
                "idx": idx_list_dict[key],
                "temperature": temp10,
                "d2m": d2m10,
                "ssr": ssr10,
                "sp": sp10,
                "tp": tp10,
                "swh": swh10,
                "mwd": mwd10,
                "mwp": mwp10,
                "sst": sst10,
            }
        )

        era5_df_temp.to_csv(target_file)

        return era5_df_temp

    cpus = min(len(latitudes_dict.keys()), 64)

    keys = list(latitudes_dict.keys())

    with multipro.Pool(cpus) as pool:
        results = pool.map(process_key, keys)

    era5_df = pd.concat(results, ignore_index=False)

    era5_df.to_csv('data/ships_data/unused_data/era5_folder/global_unused_data.csv')
