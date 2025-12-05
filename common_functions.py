import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import torch


def wind_loss(output, target, mask=None, reduction="mean"):
    """
    output, target : (B, S, 2)
    mask           : (B, S)   – True/1 where the value is valid
    """
    diff   = output - target                       # (B, S, 2)
    error  = torch.linalg.norm(diff, dim=-1)       # (B, S)


    if mask is None:
        masked_error = error
    else:
        mask = mask.bool().to(error.device)
        masked_error = error[mask]


    if reduction == "mean":
        return masked_error.mean()
    elif reduction == "sum":
        return masked_error.sum()
    elif reduction == "none":
        if mask is None:
            return error
        else:
            out = torch.zeros_like(error)
            out[mask] = masked_error
            return out
    else:
        raise ValueError(f"Invalid reduction: {reduction}")




def prepare_mask_pytorch(binary_mask: torch.Tensor, attn_buf: torch.Tensor, max_value_valid: int, nb_heads: int):

    nb_rows  = binary_mask.size(0)
    BxH      = nb_rows * nb_heads

    bool_mask = binary_mask.unsqueeze(1)\
                            .expand(-1, nb_heads, -1, -1)\
                            .reshape(BxH, max_value_valid, max_value_valid)

    attn_mask = attn_buf[:BxH]
    attn_mask.fill_(0)
    attn_mask.masked_fill_(bool_mask, float('-inf'))

    return attn_mask

def prepare_cross_attn_mask_pytorch(cross_attn_mask: torch.Tensor, cross_attn_buf: torch.Tensor, max_target_valid: int, max_value_valid: int, nb_heads: int):

    nb_rows  = cross_attn_mask.size(0)
    BxH      = nb_rows * nb_heads

    bool_mask = cross_attn_mask.unsqueeze(1)\
                            .expand(-1, nb_heads, -1, -1)\
                            .reshape(BxH, max_target_valid, max_value_valid)

    attn_mask = cross_attn_buf[:BxH]
    attn_mask.fill_(0)
    attn_mask.masked_fill_(bool_mask, float('-inf'))

    return attn_mask



def pad_multiple_list_columns(batch: pa.RecordBatch, column_names: list[str], max_len: int) -> dict:
    """
    Vectorized: pad multiple list-valued columns into dense tensors with NaN padding.
    Uses parent indices for correct row mapping.
    """
    list_array = batch.column(column_names[0])
    if isinstance(list_array, pa.ChunkedArray):
        list_array = list_array.chunk(0)

    parent_indices = pc.list_parent_indices(list_array).to_numpy(zero_copy_only=False)
    offsets = list_array.offsets.to_numpy()

    flat_indices = np.arange(offsets[0], offsets[-1])
    in_list_pos = flat_indices - offsets[parent_indices]

    valid_mask = in_list_pos < max_len
    row_indices = parent_indices[valid_mask]
    col_indices = in_list_pos[valid_mask]

    padded = {}
    batch_size = len(list_array)

    for name in column_names:
        col = batch.column(name)
        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0)
        flat = col.flatten().to_numpy(zero_copy_only=False)

        padded_array = np.full((batch_size, max_len), np.nan, dtype=np.float32)
        padded_array[row_indices, col_indices] = flat[valid_mask]

        padded[name] = torch.from_numpy(padded_array).contiguous().clone()

    return padded

def count_batches(dataset_path, batch_size_arrow):
    dataset = ds.dataset(dataset_path, format="parquet")
    num_rows = dataset.count_rows()
    return (num_rows + batch_size_arrow - 1) // batch_size_arrow

def max_nearby_elements(dataset, column="delta_time_y"):
    max_count = 0
    for batch in dataset.to_batches(columns=[column]):

        col = batch.column(column)

        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0)
        offsets = col.offsets.to_numpy()
        lengths = offsets[1:] - offsets[:-1]
        batch_max = lengths.max()
        if batch_max > max_count:
            max_count = batch_max
    return max_count


def max_target_elements(dataset, column="LAT_x"):
    max_count = 0
    for batch in dataset.to_batches(columns=[column]):
        col = batch.column(column)

        if isinstance(col, pa.ChunkedArray):
            col = col.chunk(0)
        offsets = col.offsets.to_numpy()
        lengths = offsets[1:] - offsets[:-1]
        batch_max = lengths.max()
        if batch_max > max_count:
            max_count = batch_max
    return max_count




def count_nearby_elements(dataset, lead_time, back_hour, distance):
    all_counts = []
    for batch in dataset.to_batches(columns=["delta_time_y", ]):
        col = batch.column("delta_time_y")

        flattened = col.flatten()

        parent_indices = pc.list_parent_indices(col)

        arr_neg = pc.multiply(flattened, -1.0)
        mask = pc.and_(
            pc.greater_equal(arr_neg, int(lead_time)),
            pc.less_equal(arr_neg, int(back_hour))
        )

        filtered_parents = pc.filter(parent_indices, mask)

        counts = pc.value_counts(filtered_parents).to_pandas()

        for i in range(len(counts.values[:])):
            all_counts.append(counts.values[i]['counts'])

    return all_counts



def normalize_feature(arr, stats, variable, method):
    """Normalize a feature array using stats and method = 'std' or 'minmax'."""
    row = stats[(stats['dataset'] == 'combined') & (stats['variable'] == variable)]

    if method == 'std':
        mean = row['mean'].values[0]
        std = row['std_dev'].values[0]
        return (arr - mean) / std

    elif method == 'minmax':
        mn = row['min'].values[0]
        mx = row['max'].values[0]
        return (arr - mn) / (mx - mn)

    else:
        raise ValueError("method must be 'std' or 'minmax'")


def apply_normalization(
    normalization,
    stats,
    targets_train,
    features_era5_train,
    features_gfs_train,
    close_obs_train,
    close_gfs_train,
    close_era5_train
):
    # velocity normalization on channels 0 and 1
    for arr in [
        targets_train, features_era5_train, features_gfs_train,
        close_obs_train, close_gfs_train, close_era5_train
    ]:
        arr[:, :, 0] = normalize_feature(arr[:, :, 0], stats, 'velocity', normalization)
        arr[:, :, 1] = normalize_feature(arr[:, :, 1], stats, 'velocity', normalization)

    # ERA5 extra variables
    era5_vars = ['d2m_era5', 'sp_era5', 'ssr_era5', 'temperature_era5', 'tp_era5']
    for i, var in enumerate(era5_vars, start=2):
        features_era5_train[:, :, i] = normalize_feature(features_era5_train[:, :, i], stats, var, normalization)
        close_era5_train[:, :, i] = normalize_feature(close_era5_train[:, :, i], stats, var, normalization)

    # GFS extra variables
    gfs_vars = ['relative_humidity_2m_above_ground',
                'specific_humidity_2m_above_ground',
                'temperature_2m_above_ground']
    for i, var in enumerate(gfs_vars, start=2):
        features_gfs_train[:, :, i] = normalize_feature(features_gfs_train[:, :, i], stats, var, normalization)
        close_gfs_train[:, :, i] = normalize_feature(close_gfs_train[:, :, i], stats, var, normalization)

    return (
        targets_train,
        features_era5_train,
        features_gfs_train,
        close_obs_train,
        close_gfs_train,
        close_era5_train
    )

def denormalize_all(arrays, stats, normalization):
    """
    Denormalize multiple arrays using the same stats and normalization method.

    arrays: dict of name -> np.ndarray, each shaped (..., 2)
            Example:
            {
                "output": output,
                "era5": features_era5_test,
                "gfs": features_gfs_test,
                "targets": targets_test
            }
    """
    # extract stats once
    stat_row = stats[(stats['dataset'] == 'combined') & (stats['variable'] == 'velocity')].iloc[0]

    if normalization == 'std':
        mean = stat_row['mean']
        std  = stat_row['std_dev']
        def denorm(x): return x * std + mean

    elif normalization == 'minmax':
        vmin = stat_row['min']
        vmax = stat_row['max']
        def denorm(x): return x * (vmax - vmin) + vmin

    else:
        raise ValueError(f"Unknown normalization: {normalization}")

    # apply to all arrays in the dict
    result = {}
    for key, arr in arrays.items():
        arr = arr.copy()
        arr[:, :, 0] = denorm(arr[:, :, 0])
        arr[:, :, 1] = denorm(arr[:, :, 1])
        result[key]  = arr

    return result

