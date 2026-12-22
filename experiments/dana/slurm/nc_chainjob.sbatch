#!/bin/bash
# Delphi game v2 chain step on a CPU node: nc_chain.py CMD ARGS (centre / extend / record) over $DELPHI/runs/nc, files in $CHAIN.
#SBATCH --job-name=ncchain
#SBATCH --account=def-epaq_cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:30:00
set -uo pipefail
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.project.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}; CHAIN=${CHAIN:-$DELPHI/chain}; mkdir -p $CHAIN
echo "chain step $* at $(date) code $(cd $CODE && git rev-parse --short HEAD)"
$UV_PROJECT_ENVIRONMENT/bin/python $CODE/experiments/dana/slurm/nc_chain.py "$@" --data $CHAIN --runs $DELPHI/runs/nc
cp -f $CHAIN/slots_*.json $CHAIN/fit_*.json $CHAIN/hist/ 2>/dev/null || true
