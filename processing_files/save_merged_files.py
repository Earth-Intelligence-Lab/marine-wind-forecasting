
import pyarrow.dataset as ds

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import numpy as np

import sys

lead_time = int(sys.argv[1])

final_ds = ds.dataset(f'../data/unused_data/global_updated/grouped_files/global_file_grouped_{lead_time}_ocean.parquet', format="parquet")
prev_ds = ds.dataset(f'../data/unused_data/global_updated/grouped_files/global_file_grouped_0_ocean.parquet', format="parquet")
table = final_ds.to_table()
df_final = table.to_pandas()

table = prev_ds.to_table()
df_prev = table.to_pandas()

df_final = df_final.rename(columns=lambda x: x + '_x' if x != 'time' else x)
df_prev = df_prev.rename(columns=lambda x: x + '_y' if x != 'time' else x)

df_final = df_final.sort_values("time")
df_prev = df_prev.sort_values("time")

df = df_final.sort_values('time').copy()
df['time'] = pd.to_datetime(df['time'])
df_prev['time'] = pd.to_datetime(df_prev['time'])
prev = df_prev.copy()
prev_2 = df_prev.copy()

x_cols = [c for c in df.columns if c.endswith('_x')]

prev['time'] = prev['time'] + pd.Timedelta(hours=lead_time)
prev_2['time'] = prev_2['time'] + pd.Timedelta(hours=lead_time + 1)

SHIFT_H = -lead_time
SHIFT_H_2 = - (lead_time + 1)

prev['delta_time_y'] = prev['LAT_y'].apply(
    lambda arr: np.full(len(arr), SHIFT_H, dtype=int)
)

prev_2['delta_time_y'] = prev_2['LAT_y'].apply(
    lambda arr: np.full(len(arr), SHIFT_H_2, dtype=int)
)

merged = (
    prev.merge(prev_2, on='time', how='inner', suffixes=('_a', '_b'))
)

for col in merged.filter(regex='_a$').columns:
    base = col[:-2]


    merged[base] = merged[col].combine(
        merged[base + '_b'],
        lambda a, b: np.concatenate((a, b))
    )

    merged.drop([col, base + '_b'], axis=1, inplace=True)



df = df.merge(merged, on='time', how='left')

y_cols = [c.replace('_x', '_y') for c in x_cols]

for col in y_cols:
    df[col] = df[col].apply(
        lambda v: v
        if isinstance(v, (list, np.ndarray))
        else np.empty(0, dtype=float)
    )





df['n_x'] = df['LAT_x'].apply(len)
df['n_y'] = df['LAT_y'].apply(len)



nested_cols = [c for c in df.columns
               if df[c].dtype == "object"]

for c in nested_cols:
    df[c] = df[c].apply(lambda v: v.tolist() if isinstance(v, np.ndarray) else v)
import pyarrow.parquet as pq
import pyarrow as pa

OUT = f"../data/unused_data/global_updated/merged_files/merged_{lead_time}_ocean_back_2_h.parquet"

table = pa.Table.from_pandas(df, preserve_index=False)
pq.write_table(table, OUT, compression="zstd")

print("✓ saved", OUT)




import pyarrow.dataset as ds
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import xarray as xr
import numpy as np
import glob
from collections import defaultdict
import os
import time
import sys

lead_time =sys.argv[1] if len(sys.argv) > 1 else "8"


dataset_path = f"../data/unused_data/global_updated/merged_files/merged_{lead_time}_ocean_back_2_h.parquet"
output_dir = f"../data/unused_data/global_updated/merged_files/merged_{lead_time}_ocean_back_2_h/"
os.makedirs(output_dir, exist_ok=True)

dataset = ds.dataset(dataset_path, format="parquet")
print("🔎 Scanning trip_id column...")
times_list = []
for batch in dataset.to_batches(columns=["trip_id_x", 'time'], batch_size=10_000):
    times_list.extend(batch.column(1).to_pylist())
times = pd.to_datetime(times_list).values.astype("datetime64[s]")
sorted_indices = np.argsort(times)
unique_times_ids = np.array(times)[sorted_indices]
times = times[sorted_indices]


days = np.arange(1, 367)
hours = np.arange(24)

day_of_year_sin_lookup = np.sin(2 * np.pi * days / 366)
day_of_year_cos_lookup = np.cos(2 * np.pi * days / 366)
hour_sin_lookup = np.sin(2 * np.pi * hours / 24)
hour_cos_lookup = np.cos(2 * np.pi * hours / 24)

day_of_year_sin_arrow = pa.array(day_of_year_sin_lookup.tolist(), type=pa.float32())
day_of_year_cos_arrow = pa.array(day_of_year_cos_lookup.tolist(), type=pa.float32())
hour_sin_arrow = pa.array(hour_sin_lookup.tolist(), type=pa.float32())
hour_cos_arrow = pa.array(hour_cos_lookup.tolist(), type=pa.float32())



def add_cyclic_encoding_to_listarray(batch):
    regrouped_dates = batch.column('regrouped_dates')

    if not pa.types.is_list(regrouped_dates.type):
        raise ValueError("Expected a ListArray for 'regrouped_dates'.")

    flat_dates = pc.list_flatten(regrouped_dates)

    if flat_dates.type.unit != 'ms':
        flat_dates = pc.cast(flat_dates, pa.timestamp('ms'))

    day_of_year = pc.day_of_year(flat_dates)
    hour = pc.hour(flat_dates)

    day_of_year_index = pc.subtract(day_of_year, 1)

    day_sin = pc.take(day_of_year_sin_arrow, day_of_year_index)
    day_cos = pc.take(day_of_year_cos_arrow, day_of_year_index)
    hour_sin = pc.take(hour_sin_arrow, hour)
    hour_cos = pc.take(hour_cos_arrow, hour)

    list_offsets = regrouped_dates.offsets

    day_sin_list = pa.ListArray.from_arrays(list_offsets, day_sin)
    day_cos_list = pa.ListArray.from_arrays(list_offsets, day_cos)
    hour_sin_list = pa.ListArray.from_arrays(list_offsets, hour_sin)
    hour_cos_list = pa.ListArray.from_arrays(list_offsets, hour_cos)

    fields = batch.schema.names + ['day_of_year_sin_y', 'day_of_year_cos_y', 'hour_sin_y', 'hour_cos_y']
    columns = batch.columns + [day_sin_list, day_cos_list, hour_sin_list, hour_cos_list]

    return pa.RecordBatch.from_arrays(columns, fields)

def add_cyclic_encoding(batch):
    time_col = batch.column('time')

    if not pa.types.is_timestamp(time_col.type):
        time_col = pc.cast(time_col, pa.timestamp('ms'))

    day_of_year = pc.day_of_year(time_col)
    hour = pc.hour(time_col)

    day_of_year_index = pc.subtract(day_of_year, 1)

    day_sin = pc.take(day_of_year_sin_arrow, day_of_year_index)
    day_cos = pc.take(day_of_year_cos_arrow, day_of_year_index)
    hour_sin = pc.take(hour_sin_arrow, hour)
    hour_cos = pc.take(hour_cos_arrow, hour)

    fields = batch.schema.names + ['day_of_year_sin', 'day_of_year_cos', 'hour_sin', 'hour_cos']
    columns = batch.columns + [day_sin, day_cos, hour_sin, hour_cos]

    return pa.RecordBatch.from_arrays(columns, fields)


n = len(unique_times_ids)
times_id_to_split = {}

for tid in unique_times_ids[:int(0.8 * n)]:
    times_id_to_split[tid] = "train"
for tid in unique_times_ids[int(0.8 * n):int(0.9 * n)]:
    times_id_to_split[tid] = "val"
for tid in unique_times_ids[int(0.9 * n):]:
    times_id_to_split[tid] = "test"


writers = {"train": None, "val": None, "test": None}
paths = {k: os.path.join(output_dir, f"{k}.parquet") for k in writers}


for batch in dataset.to_batches(batch_size=50_000):

    print(f"Processing batch with {batch.num_rows} rows")
    start_time = time.time()

    delta_time_y = batch.column('delta_time_y')

    valid_mask = pc.is_valid(delta_time_y)
    batch = batch.filter(valid_mask)

    time_x = batch.column('time')  # Timestamps
    delta_time_y = batch.column('delta_time_y')

    time_x_parsed = pc.cast(time_x, pa.timestamp('s'))

    flattened_deltas = pc.list_flatten(delta_time_y)

    parent_indices = pc.list_parent_indices(delta_time_y)

    expanded_time_x = pc.take(time_x_parsed, parent_indices)

    delta_seconds = pc.multiply(flattened_deltas, pa.scalar(3600, type=pa.int64()))
    delta_seconds_int = pc.cast(delta_seconds, pa.int64())

    delta_duration = pc.cast(delta_seconds_int, pa.duration('s'))

    result_dates = pc.add(expanded_time_x, delta_duration)

    list_offsets = delta_time_y.offsets
    regrouped = pa.ListArray.from_arrays(list_offsets, result_dates, type=pa.list_(pa.timestamp('s')))

    batch = batch.append_column('regrouped_dates', regrouped)



    batch = add_cyclic_encoding_to_listarray(batch)

    batch = add_cyclic_encoding(batch)

    table = pa.Table.from_batches([batch])
    col_time = table.column("time").to_numpy(zero_copy_only=False).astype("datetime64[s]")

    row_groups = {"train": [], "val": [], "test": []}


    for i, tid in enumerate(col_time):
        split = times_id_to_split.get(tid)
        if split:
            row_groups[split].append(i)

    for split_name, row_idxs in row_groups.items():
        if not row_idxs:
            continue

        row_idx_array = pa.array(row_idxs)
        sub_batch = table.take(row_idx_array).to_batches()[0]


        if writers[split_name] is None:
            writers[split_name] = pq.ParquetWriter(paths[split_name], sub_batch.schema)

        writers[split_name].write_batch(sub_batch)


for w in writers.values():
    if w:
        w.close()

