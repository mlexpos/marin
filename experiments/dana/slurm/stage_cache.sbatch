#!/bin/bash
# Build the Levanter caches for the staged Delphi data on one whole CPU node (no internet needed).
# Run after `stage_delphi_data.py plan` and `download` on a login node.
#SBATCH --job-name=delphi-cache
#SBATCH --account=rrg-bengioy-ad_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --time=6:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
export HF_HUB_OFFLINE=1
cd "$DELPHI/marin"
S="$UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/stage_delphi_data.py --root $DELPHI_DATA"
$S cache
$S report
