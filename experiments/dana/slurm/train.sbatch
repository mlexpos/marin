#!/bin/bash
# Train one Delphi config with Levanter. Arguments after the script go to delphi_train.py, e.g.
#   sbatch train.sbatch --slug 3e18 --seed 0
#   sbatch --gpus-per-node=h100:4 --ntasks-per-node=4 --cpus-per-task=8 train.sbatch --slug 3e19
# One process per GPU (Levanter reads the Slurm environment). Compute nodes have no internet:
# the tokenizer must already be in $HF_HOME and wandb runs offline (sync from a login node).
#SBATCH --job-name=delphi
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
export HF_HUB_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$DELPHI/wandb"; mkdir -p "$WANDB_DIR" "$DELPHI/runs"
cd "$DELPHI/marin"
echo "job $SLURM_JOB_ID on $(hostname): $(git rev-parse --short HEAD) args: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun "$UV_PROJECT_ENVIRONMENT/bin/python" experiments/dana/delphi_train.py \
  --manifest "$DELPHI_DATA/manifest.json" --cache-root "$DELPHI_DATA/cache" --out-root "$DELPHI/runs" "$@"
