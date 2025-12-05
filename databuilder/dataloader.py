import numpy as np
import pyarrow.dataset as ds
import torch
from torch.utils.data import IterableDataset
from common_functions import pad_multiple_list_columns



class DataloaderGlobalPrediction(IterableDataset):
    def __init__(self, path, batch_size_arrow=128, max_nearby_elements=0, max_target_elements=0):
        self.dataset = ds.dataset(path, format="parquet")
        self.batch_size_arrow = batch_size_arrow
        self.max_nearby_elements = max_nearby_elements
        self.max_target_elements = max_target_elements

        self.features_era5_col = ["u_velocity_era5_x", "v_velocity_era5_x", "d2m_era5_x", "sp_era5_x", "ssr_era5_x", "temperature_era5_x", "tp_era5_x", ]
        self.features_gfs_col = ["u_component_of_wind_10m_above_ground_x", "v_component_of_wind_10m_above_ground_x", "relative_humidity_2m_above_ground_x", "specific_humidity_2m_above_ground_x", "temperature_2m_above_ground_x"]
        self.target_cols = ["u_velocity_x", "v_velocity_x"]
        self.target_pos_col = ['LAT_x', 'LON_x']
        self.absolute_time_col = ['day_of_year_sin', 'day_of_year_cos', 'hour_sin', 'hour_cos']
        self.trip_id_x = ['trip_id_x_codes']
        self.trip_id_y = ['trip_id_y_codes']
        self.pt_values_x = ['pt_values_x_codes']
        self.pt_values_y = ['pt_values_y_codes']
        self.unique_id_x = ['unique_id_x']
        self.unique_id_y = ['unique_id_y']
        self.target_time = ['time']

        self.close_obs_col = ['u_velocity_y', 'v_velocity_y']
        self.close_gfs_col = ["u_component_of_wind_10m_above_ground_y", "v_component_of_wind_10m_above_ground_y", "relative_humidity_2m_above_ground_y", "specific_humidity_2m_above_ground_y", "temperature_2m_above_ground_y"]
        self.close_era5_col  = ["u_velocity_era5_y", "v_velocity_era5_y", "d2m_era5_y", "sp_era5_y", "ssr_era5_y", "temperature_era5_y", "tp_era5_y"]

        self.close_time_absolute_col = [ 'day_of_year_sin_y', 'day_of_year_cos_y', 'hour_sin_y', 'hour_cos_y']
        self.close_pos_col = ['LAT_y', 'LON_y']
        self.close_time_col = ['delta_time_y']


        self.all_cols = self.features_era5_col + self.target_cols + self.features_gfs_col + self.close_obs_col  + self.target_pos_col + self.close_gfs_col + self.close_era5_col + self.close_pos_col   + self.close_time_col + self.trip_id_x + self.trip_id_y + self.absolute_time_col + self.close_time_absolute_col + self.target_time + self.pt_values_x + self.pt_values_y + self.unique_id_x + self.unique_id_y
        self.all_close = self.close_obs_col+ self.close_time_col + self.close_gfs_col + self.close_era5_col  + self.close_pos_col  + self.close_time_absolute_col + self.unique_id_y + self.pt_values_y + self.trip_id_y
        self.all_target_cols = self.features_era5_col + self.target_cols + self.features_gfs_col + self.target_pos_col + self.unique_id_x + self.pt_values_x + self.trip_id_x


    def __iter__(self):


        for batch in self.dataset.to_batches(batch_size=self.batch_size_arrow, columns=self.all_cols):
            padded_dict_target = pad_multiple_list_columns(batch, self.all_target_cols, self.max_target_elements)



            features_era5 =torch.stack([padded_dict_target[col] for col in self.features_era5_col], dim=-1)

            features_gfs = torch.stack([padded_dict_target[col] for col in self.features_gfs_col], dim=-1)
            targets = torch.stack([padded_dict_target[col] for col in self.target_cols], dim=-1)
            feature_pos = torch.stack([padded_dict_target[col] for col in self.target_pos_col], dim=-1)
            feature_time_absolute = torch.tensor(
                np.stack([batch.column(name).to_numpy(zero_copy_only=False) for name in self.absolute_time_col], axis=1),

            ).contiguous().clone().to(torch.float32)
            feature_time_absolute = feature_time_absolute.unsqueeze(1).expand(-1, self.max_target_elements, -1)
            feature_unique_id = torch.stack([padded_dict_target[col] for col in self.unique_id_x], dim=-1)

            feature_trip_id = torch.stack([padded_dict_target[col] for col in self.trip_id_x], dim=-1)
            feature_pt_values = torch.stack([padded_dict_target[col] for col in self.pt_values_x], dim=-1)
            feature_target_time = torch.from_numpy(
                batch.column('time')
                     .to_numpy(zero_copy_only=False)
                     .astype('datetime64[s]')
                     .astype(np.int64)
                ).float()


            mask_target = torch.isnan(feature_unique_id).squeeze(2)

            valid_rows_target = ~mask_target.all(dim=1)

            padded_dict = pad_multiple_list_columns(batch, self.all_close, self.max_nearby_elements)
            close_obs = torch.stack([padded_dict[col] for col in self.close_obs_col], dim=-1)
            close_gfs = torch.stack([padded_dict[col] for col in self.close_gfs_col], dim=-1)
            close_era5 = torch.stack([padded_dict[col] for col in self.close_era5_col], dim=-1)

            close_time_absolute = torch.stack([padded_dict[col] for col in self.close_time_absolute_col], dim=-1)
            close_time_relative = torch.stack([padded_dict[col] for col in self.close_time_col], dim=-1)

            close_pos = torch.stack([padded_dict[col] for col in self.close_pos_col], dim=-1)
            close_unique_id = torch.stack([padded_dict[col] for col in self.unique_id_y], dim=-1)
            close_trip_id = torch.stack([padded_dict[col] for col in self.trip_id_y], dim=-1)
            close_pt_values = torch.stack([padded_dict[col] for col in self.pt_values_y], dim=-1)

            mask_total = torch.isnan(close_time_relative)
            mask_total = mask_total.squeeze(2)

            valid_rows = ~mask_total.all(dim=1)

            global_valid_rows = valid_rows & valid_rows_target


            close_obs = close_obs[global_valid_rows]
            close_gfs = close_gfs[global_valid_rows]
            close_era5 = close_era5[global_valid_rows]
            close_time_absolute = close_time_absolute[global_valid_rows]
            close_time_relative = close_time_relative[global_valid_rows]
            close_pos = close_pos[global_valid_rows]
            close_unique_id = close_unique_id[global_valid_rows]
            close_trip_id = close_trip_id[global_valid_rows]
            close_pt_values = close_pt_values[global_valid_rows]

            close_obs = torch.nan_to_num(close_obs)
            close_gfs = torch.nan_to_num(close_gfs)
            close_era5 = torch.nan_to_num(close_era5)
            close_time_absolute = torch.nan_to_num(close_time_absolute)
            close_time_relative = torch.nan_to_num(close_time_relative)
            close_pos = torch.nan_to_num(close_pos)
            close_unique_id = torch.nan_to_num(close_unique_id)
            close_trip_id = torch.nan_to_num(close_trip_id)
            close_pt_values = torch.nan_to_num(close_pt_values)

            features_era5 = torch.nan_to_num(features_era5)
            features_gfs = torch.nan_to_num(features_gfs)
            targets = torch.nan_to_num(targets)
            feature_time_absolute = torch.nan_to_num(feature_time_absolute)
            feature_pos = torch.nan_to_num(feature_pos)
            feature_unique_id = torch.nan_to_num(feature_unique_id)
            feature_trip_id = torch.nan_to_num(feature_trip_id)
            feature_pt_values = torch.nan_to_num(feature_pt_values)



            mask_total = mask_total[global_valid_rows]
            mask_target = mask_target[global_valid_rows]

            if global_valid_rows.sum() != 0:
                yield (
                    features_era5[global_valid_rows],
                    targets[global_valid_rows],
                    features_gfs[global_valid_rows],
                    feature_time_absolute[global_valid_rows],
                    feature_pos[global_valid_rows],
                    feature_unique_id[global_valid_rows],
                    close_obs,
                    close_gfs,
                    close_era5,
                    close_time_relative,
                    close_time_absolute,
                    close_pos,
                    close_unique_id,
                    mask_total,
                    mask_target,
                    feature_target_time[global_valid_rows],
                    feature_trip_id[global_valid_rows],
                    feature_pt_values[global_valid_rows],
                    close_trip_id,
                    close_pt_values,


                )




class DataloaderGriddedInference(IterableDataset):
    def __init__(self, path, batch_size_arrow=128, max_nearby_elements=0, max_target_elements=0):
        self.dataset = ds.dataset(path, format="parquet")
        self.batch_size_arrow = batch_size_arrow
        self.max_nearby_elements = max_nearby_elements
        self.max_target_elements = max_target_elements

        self.features_gfs_col = ["u_component_of_wind_10m_above_ground_x", "v_component_of_wind_10m_above_ground_x", "relative_humidity_2m_above_ground_x", "specific_humidity_2m_above_ground_x", "temperature_2m_above_ground_x"]
        self.target_pos_col = ['LAT_x', 'LON_x']
        self.absolute_time_col = ['day_of_year_sin', 'day_of_year_cos', 'hour_sin', 'hour_cos']
        self.trip_id_y = ['trip_id_y']
        self.pt_values_y = ['pt_values_y']
        self.unique_id_x = ['unique_id_x']
        self.unique_id_y = ['unique_id_y']
        self.target_time = ['time']

        self.close_obs_col = ['u_velocity_y', 'v_velocity_y']
        self.close_gfs_col = ["u_component_of_wind_10m_above_ground_y", "v_component_of_wind_10m_above_ground_y", "relative_humidity_2m_above_ground_y", "specific_humidity_2m_above_ground_y", "temperature_2m_above_ground_y"]
        self.close_era5_col  = ["u_velocity_era5_y", "v_velocity_era5_y", "d2m_era5_y", "sp_era5_y", "ssr_era5_y", "temperature_era5_y", "tp_era5_y"]

        self.close_time_absolute_col = [ 'day_of_year_sin_y', 'day_of_year_cos_y', 'hour_sin_y', 'hour_cos_y']
        self.close_pos_col = ['LAT_y', 'LON_y']
        self.close_time_col = ['delta_time_y']


        self.all_cols = self.features_gfs_col + self.close_obs_col  + self.target_pos_col + self.close_gfs_col + self.close_era5_col + self.close_pos_col   + self.close_time_col + self.trip_id_y + self.absolute_time_col + self.close_time_absolute_col + self.target_time  + self.pt_values_y + self.unique_id_x + self.unique_id_y
        self.all_close = self.close_obs_col+ self.close_time_col + self.close_gfs_col + self.close_era5_col  + self.close_pos_col  + self.close_time_absolute_col + self.unique_id_y
        self.all_target_cols =  self.features_gfs_col + self.target_pos_col + self.unique_id_x


    def __iter__(self):

        for batch in self.dataset.to_batches(batch_size=self.batch_size_arrow, columns=self.all_cols):

            padded_dict_target = pad_multiple_list_columns(batch, self.all_target_cols, self.max_target_elements)
            features_gfs = torch.stack([padded_dict_target[col] for col in self.features_gfs_col], dim=-1)
            feature_pos = torch.stack([padded_dict_target[col] for col in self.target_pos_col], dim=-1)
            feature_time_absolute = torch.tensor(
                np.stack([batch.column(name).to_numpy(zero_copy_only=False) for name in self.absolute_time_col], axis=1),

            ).contiguous().clone().to(torch.float32)
            feature_time_absolute = feature_time_absolute.unsqueeze(1).expand(-1, self.max_target_elements, -1)
            feature_unique_id = torch.stack([padded_dict_target[col] for col in self.unique_id_x], dim=-1)


            feature_target_time = torch.from_numpy(
                batch.column('time')
                     .to_numpy(zero_copy_only=False)
                     .astype('datetime64[s]')
                     .astype(np.int64)
                ).float()

            mask_target = torch.isnan(feature_unique_id).squeeze(2)
            valid_rows_target = ~mask_target.all(dim=1)
            padded_dict = pad_multiple_list_columns(batch, self.all_close, self.max_nearby_elements)
            close_obs = torch.stack([padded_dict[col] for col in self.close_obs_col], dim=-1)
            close_gfs = torch.stack([padded_dict[col] for col in self.close_gfs_col], dim=-1)
            close_era5 = torch.stack([padded_dict[col] for col in self.close_era5_col], dim=-1)

            close_time_absolute = torch.stack([padded_dict[col] for col in self.close_time_absolute_col], dim=-1)
            close_time_relative = torch.stack([padded_dict[col] for col in self.close_time_col], dim=-1)

            close_pos = torch.stack([padded_dict[col] for col in self.close_pos_col], dim=-1)
            close_unique_id = torch.stack([padded_dict[col] for col in self.unique_id_y], dim=-1)
            close_trip_id = batch.column('trip_id_y').to_numpy(zero_copy_only=False)
            close_pt_values = batch.column('pt_values_y').to_numpy(zero_copy_only=False)


            mask_total = torch.isnan(close_time_relative)
            mask_total = mask_total.squeeze(2)
            valid_rows = ~mask_total.all(dim=1)

            global_valid_rows = valid_rows & valid_rows_target
            close_obs = close_obs[global_valid_rows]
            close_gfs = close_gfs[global_valid_rows]
            close_era5 = close_era5[global_valid_rows]
            close_time_absolute = close_time_absolute[global_valid_rows]
            close_time_relative = close_time_relative[global_valid_rows]
            close_pos = close_pos[global_valid_rows]
            close_unique_id = close_unique_id[global_valid_rows]
            close_trip_id = close_trip_id[global_valid_rows]
            close_pt_values = close_pt_values[global_valid_rows]

            close_obs = torch.nan_to_num(close_obs)
            close_gfs = torch.nan_to_num(close_gfs)
            close_era5 = torch.nan_to_num(close_era5)
            close_time_absolute = torch.nan_to_num(close_time_absolute)
            close_time_relative = torch.nan_to_num(close_time_relative)
            close_pos = torch.nan_to_num(close_pos)
            close_unique_id = torch.nan_to_num(close_unique_id)

            features_gfs = torch.nan_to_num(features_gfs)
            feature_time_absolute = torch.nan_to_num(feature_time_absolute)
            feature_pos = torch.nan_to_num(feature_pos)
            feature_unique_id = torch.nan_to_num(feature_unique_id)

            mask_total = mask_total[global_valid_rows]
            mask_target = mask_target[global_valid_rows]

            if global_valid_rows.sum() != 0:
                yield (

                    features_gfs[global_valid_rows],
                    feature_time_absolute[global_valid_rows],
                    feature_pos[global_valid_rows],
                    close_obs,
                    close_gfs,
                    close_era5,
                    close_time_relative,
                    close_time_absolute,
                    close_pos,
                    close_unique_id,
                    mask_total,
                    mask_target,
                    feature_target_time[global_valid_rows],
                    close_trip_id,
                    close_pt_values,
                )
