import numpy as np
import torch
from tqdm import tqdm
import pyarrow.dataset as ds
from models.transformers_global import ViT_Global_Time_Step
from torch.utils.data import DataLoader
import os
from common_functions import count_batches, max_nearby_elements, prepare_mask_pytorch, max_target_elements, prepare_cross_attn_mask_pytorch
from databuilder.dataloader import DataloaderGriddedInference
import argparse



parser = argparse.ArgumentParser()
parser.add_argument("--local_rank", type=int, default=None)

parser.add_argument("--lead_time", type=int, required=True, help="Lead time for the model")
parser.add_argument("--type_data", type=str, required=True, help="Type of data to use (e.g., 'global')")
parser.add_argument("--global_position_embedding", type=str, default="False", help="Use global position embedding (True/False)")
parser.add_argument("--absolute_time_embedding", type=str, default="False", help="Use absolute time embedding (True/False)")
args = parser.parse_args()


device = (
    'cuda:0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
)


global_position_embedding = args.global_position_embedding
absolute_time_embedding = args.absolute_time_embedding
lead_time = args.lead_time
type_data = args.type_data




pytorch = True
batch_size = 32
nb_layers = 8
nb_heads = 8
nb_era5_features = 2
nb_gfs_features = 2

model_path = f"global_updated/lead_time_{lead_time}/ocean/"
path = f"results_inference/lead_time_{lead_time}/ocean_large/"



test_dataset_path = f"data/inference/merged_files_inference/atlantic_grid_points_merged_large_{lead_time}_time.parquet"




test_dataset = ds.dataset(test_dataset_path, format="parquet")




test_max_nearby = max_nearby_elements(test_dataset)

test_target_elements = max_target_elements(test_dataset)



max_nearby_elements_ = max([ test_max_nearby])
max_target_elements_ = max([ test_target_elements])

print("Max nearby elements:", max_nearby_elements_)
print("Max target elements:", max_target_elements_  )


model = ViT_Global_Time_Step(
        hidden_dim=128,
        output_dim=2,
        global_position_embedding=global_position_embedding,
        absolute_time_embedding=absolute_time_embedding,
        input_dim_era5=nb_era5_features,
        input_dim_gfs=nb_gfs_features,
        input_dim_distance=1,
        input_dim_time=1,
        pytorch=pytorch,
        nb_layers=nb_layers,
        nb_heads=nb_heads,
    )

model = model.to(device)
print(f"Number of parameters in the model: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

test_dataset_args = dict(path=test_dataset_path, batch_size_arrow=batch_size, max_nearby_elements=max_nearby_elements_, max_target_elements=max_target_elements_)




test_loader = DataLoader(
    DataloaderGriddedInference(**test_dataset_args),
    batch_size=None,
    num_workers=0   ,
    pin_memory=True,
    persistent_workers=False
)

test_batches = count_batches(test_dataset_path, batch_size_arrow=batch_size)







attn_buf  = torch.full((batch_size*nb_heads, max_nearby_elements_, max_nearby_elements_), 0,  dtype=torch.float32, device=device)
cross_attn_buf = torch.full((batch_size*nb_heads, max_target_elements_, max_nearby_elements_), 0,  dtype=torch.float32, device=device)


checkpoint = torch.load(f"{model_path}best.pt")
model.load_state_dict(checkpoint["model"])



os.makedirs(f"{path}outputs/", exist_ok=True)
os.makedirs(f"{path}targets/", exist_ok=True)
os.makedirs(f"{path}time/", exist_ok=True)
os.makedirs(f"{path}lat_lon/", exist_ok=True)
os.makedirs(f"{path}gfs_outputs/", exist_ok=True)
os.makedirs(f"{path}mask_targets/", exist_ok=True)
os.makedirs(f"{path}mask_nearby_obs/", exist_ok=True)
os.makedirs(f"{path}lat_lon_close/", exist_ok=True)


test_loss = 0.0
model.eval()
batch_idx = 0

for batch in tqdm(test_loader, total=test_batches, desc=f"Test"):



    features_gfs_test, feature_time_absolute_test, feature_pos_test, close_obs_test, close_gfs_test, close_era5_test, close_time_relative_test, close_time_absolute_test, close_pos_test, close_unique_id_test, binary_mask, mask_target, target_time, close_trip_id, close_pt_values  = batch


    features_gfs_test = features_gfs_test.to(device)
    feature_time_absolute_test = feature_time_absolute_test.to(device)
    feature_pos_test = feature_pos_test.to(device)
    close_obs_test = close_obs_test.to(device)
    close_gfs_test = close_gfs_test.to(device)
    close_era5_test = close_era5_test.to(device)
    close_time_relative_test = close_time_relative_test.to(device)
    close_time_absolute_test = close_time_absolute_test.to(device)
    close_pos_test = close_pos_test.to(device)

    binary_mask = binary_mask.to(device)
    mask_target = mask_target.to(device)

    attn_mask = binary_mask.unsqueeze(1) | binary_mask.unsqueeze(2)
    cross_attn_mask = binary_mask.unsqueeze(1) | mask_target.unsqueeze(2)





    if pytorch:
        attn_mask = prepare_mask_pytorch(attn_mask, attn_buf, max_nearby_elements_, nb_heads)
        cross_attn_mask = prepare_cross_attn_mask_pytorch(cross_attn_mask, cross_attn_buf, max_target_elements_, max_nearby_elements_, nb_heads)
    else:
        attn_mask = attn_mask


    with torch.no_grad():

        output = model(
            x_gfs=features_gfs_test[:,:, :nb_gfs_features],
            x_positions=feature_pos_test,
            x_time_absolute=feature_time_absolute_test,
            x_close_unused=close_obs_test,
            x_close_unused_gfs=close_gfs_test[:, :, :nb_gfs_features],
            x_close_unused_era5_data=close_era5_test[:, :, :nb_era5_features],
            x_close_unused_time_relative=close_time_relative_test,
            x_close_unused_time_absolute=close_time_absolute_test,
            x_close_unused_mask=attn_mask,
            x_close_unused_positions=close_pos_test,
            cross_attn_mask=cross_attn_mask
        )



    np.save(f"{path}outputs/batch_{batch_idx}.npy", output.cpu().numpy())
    np.save(f"{path}time/batch_{batch_idx}.npy", target_time)
    np.save(f"{path}lat_lon/batch_{batch_idx}.npy", feature_pos_test.cpu().numpy())
    np.save(f"{path}lat_lon_close/batch_{batch_idx}.npy", close_pos_test.cpu().numpy())
    np.save(f"{path}gfs_outputs/batch_{batch_idx}.npy", features_gfs_test[:,:,  :2].cpu().numpy())
    np.save(f"{path}mask_targets/batch_{batch_idx}.npy", mask_target.cpu().numpy())
    np.save(f"{path}mask_nearby_obs/batch_{batch_idx}.npy", binary_mask.cpu().numpy())

    batch_idx += 1








