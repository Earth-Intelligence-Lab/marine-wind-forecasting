import sys
import numpy as np
import torch
from tqdm import tqdm
import pyarrow.dataset as ds
from models.transformers_global import ViT_Global_Time_Step
from torch.utils.data import DataLoader
import os
from common_functions import count_batches,wind_loss, max_nearby_elements, prepare_mask_pytorch, max_target_elements, prepare_cross_attn_mask_pytorch, apply_normalization, denormalize_all
from databuilder.dataloader import DataloaderGlobalPrediction
import argparse
import time
from pathlib import Path
import pandas as pd
from math import sqrt
from torch.optim import AdamW
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast   # ← old namespace
scaler = GradScaler()                             # no device_type kwarg
from torch.nn.utils import clip_grad_norm_
from models.early_stopper import EarlyStopper

stopper = EarlyStopper(patience=25, min_delta=1e-4)   # tweak to taste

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
batch_size = 64
nb_layers = 8
nb_heads = 8
nb_era5_features = 2
nb_gfs_features = 5

path = f"global_updated/lead_time_{lead_time}/ocean_embedded_both_ids_residual_more_gfs/"





print('num gpus:', torch.cuda.device_count())







train_dataset_path = f"data/global_updated/merged_files/merged_{lead_time}_ocean/train.parquet"
val_dataset_path = f"data/global_updated/merged_files/merged_{lead_time}_ocean/val.parquet"
test_dataset_path = f"data/global_updated/merged_files/merged_{lead_time}_ocean/test.parquet"




train_dataset = ds.dataset(train_dataset_path, format="parquet")
val_dataset = ds.dataset(val_dataset_path, format="parquet")
test_dataset = ds.dataset(test_dataset_path, format="parquet")



train_max_nearby = max_nearby_elements(train_dataset)

val_max_nearby = max_nearby_elements(val_dataset)

test_max_nearby = max_nearby_elements(test_dataset)

train_target_elements = max_target_elements(train_dataset)
val_target_elements = max_target_elements(val_dataset)
test_target_elements = max_target_elements(test_dataset)



max_nearby_elements_ = max([train_max_nearby, val_max_nearby, test_max_nearby])
max_target_elements_ = max([train_target_elements, val_target_elements, test_target_elements])

print("Max nearby elements:", max_nearby_elements_)
print("Max target elements:", max_target_elements_)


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

train_dataset_args = dict(path=train_dataset_path, batch_size_arrow=batch_size, max_nearby_elements=max_nearby_elements_, max_target_elements=max_target_elements_)
val_dataset_args = dict(path=val_dataset_path, batch_size_arrow=batch_size, max_nearby_elements=max_nearby_elements_, max_target_elements=max_target_elements_)
test_dataset_args = dict(path=test_dataset_path, batch_size_arrow=batch_size, max_nearby_elements=max_nearby_elements_, max_target_elements=max_target_elements_)



train_loader = DataLoader(
    DataloaderGlobalPrediction(**train_dataset_args),
    batch_size=None,
    num_workers=0,
    pin_memory=True,
    persistent_workers=False,
)

train_batches = count_batches(train_dataset_path, batch_size_arrow=batch_size)


val_loader = DataLoader(
    DataloaderGlobalPrediction(**val_dataset_args),
    batch_size=None,
    num_workers=0,
    pin_memory=True,
    persistent_workers=False
)

val_batches = count_batches(val_dataset_path, batch_size_arrow=batch_size)

test_loader = DataLoader(
    DataloaderGlobalPrediction(**test_dataset_args),
    batch_size=None,
    num_workers=0   ,
    pin_memory=True,
    persistent_workers=False
)

test_batches = count_batches(test_dataset_path, batch_size_arrow=batch_size)

train_losses = []
val_losses = []


num_epochs = 100

decay, no_decay = [], []
for n, p in model.named_parameters():
    if p.ndim < 2 or n.endswith("bias") or "norm" in n.lower():
        no_decay.append(p)
    else:
        decay.append(p)


base_lr = 1e-3 * sqrt(batch_size / 512)
optimizer = AdamW(
    [
        {"params": decay,    "weight_decay": 1e-4},
        {"params": no_decay, "weight_decay": 0.0},
    ],
    lr=base_lr,
    betas=(0.9, 0.95),
    eps=1e-8,
)


total_steps  = num_epochs * train_batches
warmup_steps = int(0.10 * total_steps)

sched_warm = LinearLR(
    optimizer, start_factor=1/25, end_factor=1.0, total_iters=warmup_steps)
sched_cos  = CosineAnnealingLR(
    optimizer, T_max=total_steps - warmup_steps, eta_min=3e-6)

scheduler = SequentialLR(
    optimizer, schedulers=[sched_warm, sched_cos],
    milestones=[warmup_steps])


max_norm   = 1.0         # clip value






train_losses = []
val_losses = []

normalization = None

if normalization is not None:
    stats = pd.read_csv(f"data/unused_data/global_updated/stats/stats_{lead_time}.csv")

else:
    stats = None

attn_buf  = torch.full((batch_size*nb_heads, max_nearby_elements_, max_nearby_elements_), 0,  dtype=torch.float32, device=device)
cross_attn_buf = torch.full((batch_size*nb_heads, max_target_elements_, max_nearby_elements_), 0,  dtype=torch.float32, device=device)


best_val   = float("inf")
os.makedirs(path, exist_ok=True)
for epoch in range(1, num_epochs + 1):

    train_loss = 0.0
    val_loss = 0.0

    model.train()


    for batch in tqdm(train_loader, total=train_batches, desc=f"Epoch {epoch} - Training"):

        start_time = time.time()



        features_era5_train, targets_train, features_gfs_train, feature_time_absolute_train, feature_pos_train, feature_unique_id_train, close_obs_train, close_gfs_train, close_era5_train, close_time_relative_train, close_time_absolute_train, close_pos_train, close_unique_id, binary_mask, mask_target, _, feature_trip_id, feature_pt_values, close_trip_id, close_pt_values= batch



        features_era5_train = features_era5_train.to(device)
        targets_train = targets_train.to(device)
        features_gfs_train = features_gfs_train.to(device)
        feature_time_absolute_train = feature_time_absolute_train.to(device)
        feature_trip_id = feature_trip_id.to(device)
        feature_pt_values = feature_pt_values.to(device)
        feature_pos_train = feature_pos_train.to(device)
        close_obs_train = close_obs_train.to(device)
        close_gfs_train = close_gfs_train.to(device)
        close_era5_train = close_era5_train.to(device)
        close_time_relative_train = close_time_relative_train.to(device)
        close_time_absolute_train = close_time_absolute_train.to(device)
        close_pos_train = close_pos_train.to(device)
        close_trip_id = close_trip_id.to(device)
        close_pt_values = close_pt_values.to(device)
        binary_mask = binary_mask.to(device)
        mask_target = mask_target.to(device)


        attn_mask = binary_mask.unsqueeze(1) | binary_mask.unsqueeze(2)
        cross_attn_mask = binary_mask.unsqueeze(1) | mask_target.unsqueeze(2)





        if pytorch:
            attn_mask = prepare_mask_pytorch(attn_mask, attn_buf, max_nearby_elements_, nb_heads)
            cross_attn_mask = prepare_cross_attn_mask_pytorch(cross_attn_mask, cross_attn_buf, max_target_elements_, max_nearby_elements_, nb_heads)
        else:
            attn_mask = attn_mask



        targets_train,features_era5_train,features_gfs_train,close_obs_train,close_gfs_train,close_era5_train = apply_normalization(normalization, stats,targets_train,features_era5_train,features_gfs_train,close_obs_train,close_gfs_train,close_era5_train )





        optimizer.zero_grad(set_to_none=True)

        with autocast():
            output = model(
                x_gfs=features_gfs_train[:,:, :nb_gfs_features],
                x_positions=feature_pos_train,
                x_time_absolute=feature_time_absolute_train,
                x_data_era5_destination=features_era5_train[:, :, :nb_era5_features],
                x_trip_id = feature_trip_id,
                x_pt_values=feature_pt_values,
                x_close_unused=close_obs_train,
                x_close_unused_gfs=close_gfs_train[:, :, :nb_gfs_features],
                x_close_unused_era5_data=close_era5_train[:, :, :nb_era5_features],
                x_close_unused_time_relative=close_time_relative_train,
                x_close_unused_time_absolute=close_time_absolute_train,
                x_close_unused_trip_id = close_trip_id,
                x_close_unused_pt_values=close_pt_values,
                x_close_unused_mask=attn_mask,
                x_close_unused_positions=close_pos_train,
                cross_attn_mask=cross_attn_mask
            )
            loss = wind_loss(output, targets_train, mask=~mask_target)

        scaler.scale(loss).backward()
        clip_grad_norm_(model.parameters(), max_norm)

        scaler.step(optimizer)
        scaler.update()

        scheduler.step()
        train_loss += loss.item()

    train_loss /= train_batches

    model.eval()

    for batch in tqdm(val_loader, total=val_batches, desc=f"Epoch {epoch} - Validation"):

        features_era5_val, targets_val, features_gfs_val, feature_time_absolute_val, feature_pos_val, feature_unique_id_val, close_obs_val, close_gfs_val, close_era5_val, close_time_relative_val, close_time_absolute_val, close_pos_val, close_unique_id_val, binary_mask, mask_target, _, feature_trip_id, feature_pt_values, close_trip_id, close_pt_values = batch


        features_era5_val = features_era5_val.to(device)
        targets_val = targets_val.to(device)
        features_gfs_val = features_gfs_val.to(device)
        feature_time_absolute_val = feature_time_absolute_val.to(device)
        feature_trip_id = feature_trip_id.to(device)
        feature_pt_values = feature_pt_values.to(device)
        feature_pos_val = feature_pos_val.to(device)
        close_obs_val = close_obs_val.to(device)
        close_gfs_val = close_gfs_val.to(device)
        close_era5_val = close_era5_val.to(device)
        close_time_relative_val = close_time_relative_val.to(device)
        close_time_absolute_val = close_time_absolute_val.to(device)
        close_pos_val = close_pos_val.to(device)
        close_trip_id = close_trip_id.to(device)
        close_pt_values = close_pt_values.to(device)
        binary_mask = binary_mask.to(device)
        mask_target = mask_target.to(device)
        attn_mask = binary_mask.unsqueeze(1) | binary_mask.unsqueeze(2)
        cross_attn_mask = binary_mask.unsqueeze(1) | mask_target.unsqueeze(2)




        if pytorch:
            attn_mask = prepare_mask_pytorch(attn_mask, attn_buf, max_nearby_elements_, nb_heads)
            cross_attn_mask = prepare_cross_attn_mask_pytorch(cross_attn_mask, cross_attn_buf, max_target_elements_, max_nearby_elements_, nb_heads)
        else:
            attn_mask = attn_mask

        targets_val,features_era5_val,features_gfs_val,close_obs_val,close_gfs_val,close_era5_val = apply_normalization(normalization, stats,targets_val,features_era5_val,features_gfs_val,close_obs_val,close_gfs_val,close_era5_val )


        with torch.no_grad():

            val_output = model(
                x_gfs=features_gfs_val[:,:, :nb_gfs_features],
                x_positions=feature_pos_val,
                x_time_absolute=feature_time_absolute_val,
                x_data_era5_destination=features_era5_val[:, :, :nb_era5_features],
                x_trip_id = feature_trip_id,
                x_pt_values = feature_pt_values,
                x_close_unused=close_obs_val,
                x_close_unused_gfs=close_gfs_val[:, :, :nb_gfs_features],
                x_close_unused_era5_data=close_era5_val[:, :, :nb_era5_features],
                x_close_unused_time_relative=close_time_relative_val,
                x_close_unused_time_absolute=close_time_absolute_val,
                x_close_unused_trip_id = close_trip_id,
                x_close_unused_pt_values = close_pt_values,
                x_close_unused_mask=attn_mask,
                x_close_unused_positions=close_pos_val,
                cross_attn_mask=cross_attn_mask
            )


            val_loss_batch = wind_loss(val_output, targets_val, mask=~mask_target)



        val_loss += val_loss_batch.item()


    val_loss /= val_batches
    lr_now    = scheduler.get_last_lr()[0]

    print(f"epoch {epoch:03d} | lr={lr_now:.2e} | "
          f"train={train_loss:.4f} | val={val_loss:.4f}")

    if stopper(val_loss, model, optimizer, path):
        print(f"⏹️  Early stopping triggered at epoch {epoch}. "
              f"Best val = {stopper.best:.4f}")
        break
    print(f"epoch {epoch:03d} | lr={lr_now:.2e} | "
          f"train={train_loss:.4f} | val={val_loss:.4f}")



    val_losses.append(
        val_loss
    )
    train_losses.append(
        train_loss
    )

    print(
        f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
    )


checkpoint = torch.load(f"{path}best.pt")
model.load_state_dict(checkpoint["model"])



os.makedirs(f"{path}outputs/", exist_ok=True)
os.makedirs(f"{path}targets/", exist_ok=True)
os.makedirs(f"{path}time/", exist_ok=True)
os.makedirs(f"{path}lat_lon/", exist_ok=True)
os.makedirs(f"{path}lat_lon_close/", exist_ok=True)
os.makedirs(f"{path}gfs_outputs/", exist_ok=True)
os.makedirs(f"{path}era5_outputs/", exist_ok=True)
os.makedirs(f"{path}mask_targets/", exist_ok=True)
os.makedirs(f"{path}mask_nearby_obs/", exist_ok=True)
os.makedirs(f"{path}target_trip_id/", exist_ok=True)
os.makedirs(f"{path}target_pt_values/", exist_ok=True)
os.makedirs(f"{path}target_unique_id/", exist_ok=True)
os.makedirs(f"{path}close_trip_id/", exist_ok=True)
os.makedirs(f"{path}close_pt_values/", exist_ok=True)
os.makedirs(f"{path}close_unique_id/", exist_ok=True)

means_era5 = []
means_gfs = []
test_loss = 0.0
model.eval()
batch_idx = 0
total_outputs = []
total_targets = []
total_era5_outputs = []
total_gfs_outputs = []
total_mask_targets = []
for batch in tqdm(test_loader, total=test_batches, desc=f"Test"):

    features_era5_test, targets_test, features_gfs_test, feature_time_absolute_test, feature_pos_test, feature_unique_id_test, close_obs_test, close_gfs_test, close_era5_test, close_time_relative_test, close_time_absolute_test, close_pos_test, close_unique_id_test, binary_mask, mask_target, target_time, feature_trip_id, feature_pt_values, close_trip_id, close_pt_values  = batch

    features_era5_test = features_era5_test.to(device)
    targets_test = targets_test.to(device)
    features_gfs_test = features_gfs_test.to(device)
    feature_time_absolute_test = feature_time_absolute_test.to(device)
    feature_trip_id = feature_trip_id.to(device)
    feature_pt_values = feature_pt_values.to(device)
    feature_pos_test = feature_pos_test.to(device)
    close_obs_test = close_obs_test.to(device)
    close_gfs_test = close_gfs_test.to(device)
    close_era5_test = close_era5_test.to(device)
    close_time_relative_test = close_time_relative_test.to(device)
    close_time_absolute_test = close_time_absolute_test.to(device)
    close_pos_test = close_pos_test.to(device)
    close_trip_id = close_trip_id.to(device)
    close_pt_values = close_pt_values.to(device)

    binary_mask = binary_mask.to(device)
    mask_target = mask_target.to(device)

    attn_mask = binary_mask.unsqueeze(1) | binary_mask.unsqueeze(2)
    cross_attn_mask = binary_mask.unsqueeze(1) | mask_target.unsqueeze(2)



    if pytorch:
        attn_mask = prepare_mask_pytorch(attn_mask, attn_buf, max_nearby_elements_, nb_heads)
        cross_attn_mask = prepare_cross_attn_mask_pytorch(cross_attn_mask, cross_attn_buf, max_target_elements_, max_nearby_elements_, nb_heads)
    else:
        attn_mask = attn_mask


    features_era5_test,features_gfs_test,close_obs_test,close_gfs_test,close_era5_test = apply_normalization(normalization, stats,None,features_era5_test,features_gfs_test,close_obs_test,close_gfs_test,close_era5_test )

    with torch.no_grad():

        output = model(
            x_gfs=features_gfs_test[:,:, :nb_gfs_features],
            x_positions=feature_pos_test,
            x_time_absolute=feature_time_absolute_test,
            x_data_era5_destination=features_era5_test[:, :, :nb_era5_features],
            x_trip_id=feature_trip_id,
            x_pt_values=feature_pt_values,
            x_close_unused=close_obs_test,
            x_close_unused_gfs=close_gfs_test[:, :, :nb_gfs_features],
            x_close_unused_era5_data=close_era5_test[:, :, :nb_era5_features],
            x_close_unused_time_relative=close_time_relative_test,
            x_close_unused_time_absolute=close_time_absolute_test,
            x_close_unused_trip_id=close_trip_id,
            x_close_unused_pt_values=close_pt_values,
            x_close_unused_mask=attn_mask,
            x_close_unused_positions=close_pos_test,
            cross_attn_mask=cross_attn_mask
        )


    arrays = {
        "output": output,
        "era5": features_era5_test,
        "gfs": features_gfs_test,
        "targets": targets_test
    }

    denorm = denormalize_all(arrays, stats, normalization)

    output              = denorm["output"]
    features_era5_test  = denorm["era5"]
    features_gfs_test   = denorm["gfs"]
    targets_test        = denorm["targets"]


    np.save(f"{path}outputs/batch_{batch_idx}.npy", output.cpu().numpy())
    np.save(f"{path}targets/batch_{batch_idx}.npy", targets_test.cpu().numpy())
    np.save(f"{path}time/batch_{batch_idx}.npy", target_time)
    np.save(f"{path}lat_lon/batch_{batch_idx}.npy", feature_pos_test.cpu().numpy())
    np.save(f"{path}lat_lon_close/batch_{batch_idx}.npy", close_pos_test.cpu().numpy())
    np.save(f"{path}gfs_outputs/batch_{batch_idx}.npy", features_gfs_test[:,:,  :2].cpu().numpy())
    np.save(f"{path}era5_outputs/batch_{batch_idx}.npy", features_era5_test[:,:,  :2].cpu().numpy())
    np.save(f"{path}mask_targets/batch_{batch_idx}.npy", mask_target.cpu().numpy())
    np.save(f"{path}mask_nearby_obs/batch_{batch_idx}.npy", binary_mask.cpu().numpy())
    np.save(f"{path}target_trip_id/batch_{batch_idx}.npy", feature_trip_id.cpu().numpy())
    np.save(f"{path}target_pt_values/batch_{batch_idx}.npy", feature_pt_values.cpu().numpy())
    np.save(f"{path}target_unique_id/batch_{batch_idx}.npy", feature_unique_id_test.cpu().numpy())
    np.save(f"{path}close_trip_id/batch_{batch_idx}.npy", close_trip_id.cpu().numpy())
    np.save(f"{path}close_pt_values/batch_{batch_idx}.npy", close_pt_values.cpu().numpy())
    np.save(f"{path}close_unique_id/batch_{batch_idx}.npy", close_unique_id_test)
    batch_idx += 1



    test_loss_batch = wind_loss(output, targets_test, mask=~mask_target)

    total_outputs.append(output.cpu().numpy())
    total_targets.append(targets_test.cpu().numpy())
    total_era5_outputs.append(features_era5_test[:,:,  :2].cpu().numpy())
    total_gfs_outputs.append(features_gfs_test[:,:,  :2].cpu().numpy())
    total_mask_targets.append(mask_target.cpu().numpy())

    test_loss += test_loss_batch.item()

    means_era5.append(wind_loss(targets_test.cpu(), features_era5_test[:,:,  :2].cpu(), mask=~mask_target))
    means_gfs.append(wind_loss(targets_test.cpu(), features_gfs_test[:,:,  :2].cpu(), mask=~mask_target))



test_loss = test_loss / test_batches

total_outputs = torch.tensor(np.concatenate(total_outputs, axis=0))
total_targets = torch.tensor(np.concatenate(total_targets, axis=0))
total_era5_outputs = torch.tensor(np.concatenate(total_era5_outputs, axis=0))
total_gfs_outputs = torch.tensor(np.concatenate(total_gfs_outputs, axis=0))
total_mask_targets = torch.tensor(np.concatenate(total_mask_targets, axis=0))
print(f"Test Loss: {test_loss:.4f}")
print('error era5', np.mean(means_era5))
print('error gfs', np.mean(means_gfs))


global_test_loss = wind_loss(
    total_outputs,
    total_targets, mask=~total_mask_targets
)
print(f"Global Test Loss: {global_test_loss:.4f}")
print('Global error era5', wind_loss(
    total_targets,
    total_era5_outputs, mask=~total_mask_targets
))
print('Global error gfs', wind_loss(
    total_targets,
    total_gfs_outputs, mask=~total_mask_targets
))


np.save(f"{path}test_loss.npy", test_loss)
np.save(f"{path}global_test_loss.npy", global_test_loss)
np.save(f"{path}train_loss.npy", train_losses)
np.save(f"{path}val_loss.npy", val_losses)
np.save(f"{path}means_era5.npy", np.mean(means_era5))
np.save(f"{path}global_error_era5.npy", wind_loss(
    total_targets,
    total_era5_outputs, mask=~total_mask_targets
))
np.save(f"{path}means_gfs.npy", np.mean(means_gfs))
np.save(f"{path}global_error_gfs.npy", wind_loss(
    total_targets,
    total_gfs_outputs, mask=~total_mask_targets
))

torch.save(model.state_dict(), f"{path}model_best.pth")




