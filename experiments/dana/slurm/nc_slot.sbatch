#!/bin/bash
# Delphi game v2 chain slot: one adanap (projected ADana-SLQ) WSD trunk whose (s, lr multiplier) is read at START from the chain's
# slot file $CHAIN/slots_<MODEL>_<KIND>.json (written by nc_chain.py centre/extend); an empty slot exits at once.
#   sbatch nc_slot.sbatch MODEL B KIND IDX        KIND = grid (9 slots per batch) | ext (EXT_SLOTS per batch)
#SBATCH --job-name=ncslot
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=14:00:00
set -uo pipefail
MODEL=$1; B=$2; KIND=$3; IDX=$4
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.project.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}; CHAIN=${CHAIN:-$DELPHI/chain}
read S M < <($UV_PROJECT_ENVIRONMENT/bin/python $CODE/experiments/dana/slurm/nc_chain.py slot --target $MODEL --kind $KIND --B $B \
  --idx $IDX --data $CHAIN --runs $DELPHI/runs/nc)
if [ -z "${S:-}" ] || [ "$S" = skip ]; then echo "slot $MODEL B$B $KIND $IDX: empty"; exit 0; fi
echo "slot $MODEL B$B $KIND $IDX -> s=$S lr mult=$M (from $CHAIN/slots_${MODEL}_${KIND}.json)"
export ARM=adana BASE=adana_proj S LRMULT=$M KMAX=${KMAX:-2}
exec bash $CODE/experiments/dana/slurm/nc_wsd.sbatch $MODEL $B
