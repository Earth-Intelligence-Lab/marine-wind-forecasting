#!/bin/bash
#SBATCH --job-name=save_merged_files_inference
#SBATCH --output=slurm_jobs/save_merged_files_inference_%A_%a.out
#SBATCH --error=slurm_jobs/save_merged_files_inference_%A_%a.err
#SBATCH --time=130:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=500G
#SBATCH --partition=cpu
#SBATCH --array=0-7

# Load environment
module load python/3.9
source ~/.bashrc
conda activate earth_env
mkdir -p logs

# Lead time list
lead_times=(2 4 8 12 18 24 36 48)

# Get the current lead_time based on SLURM_ARRAY_TASK_ID
lead_time=${lead_times[$SLURM_ARRAY_TASK_ID]}


# Run the Python script for this task
python save_merged_files_inference.py $lead_time
