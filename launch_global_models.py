
import os

# List of lead_times to map from SLURM_ARRAY_TASK_ID
lead_times = [1, 2, 4, 8, 12, 18, 24, 36, 48]


# lead_times = [7]

# Write the Slurm array script
slurm_script = f"""#!/bin/bash
#SBATCH --job-name=ids_embedding_residual_more_gfs
#SBATCH --output=slurm_jobs/ids_embedding_residual_more_gfs_%A_%a.out
#SBATCH --error=slurm_jobs/ids_embedding_residual_more_gfs_%A_%a.err
#SBATCH --time=160:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=500G
#SBATCH --partition=cpu-gpu-v100
#SBATCH --gpus=1
#SBATCH --gpus-per-node=1
#SBATCH --array=0-{len(lead_times)-1}

# Load environment
module load python/3.9
source ~/.bashrc
conda activate earth_env
mkdir -p logs

# Lead time list
lead_times=({" ".join(map(str, lead_times))})

# Get the current lead_time based on SLURM_ARRAY_TASK_ID
lead_time=${{lead_times[$SLURM_ARRAY_TASK_ID]}}

# Compute back_hour
back_hour=$((lead_time + 10))

# Run your Python script
python train_global_models.py --lead_time $lead_time --type_data global --global_position_embedding global --absolute_time_embedding absolute
"""

# Ensure output directory exists
os.makedirs("slurm_jobs", exist_ok=True)

# Write the script to file
with open("submit_array.sh", "w") as f:
    f.write(slurm_script)

print("✅ Slurm job array script written to submit_array.sh")
print("➡ Submit the jobs using:")
print("   sbatch submit_array.sh")


