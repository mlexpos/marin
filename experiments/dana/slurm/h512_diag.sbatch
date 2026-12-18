#!/bin/bash
# One standalone AdamH run (no branching): the AdamH-offset diagnosis and the Delphi ladder anchors (18 Dec 2026).
#   env SLUG (default hid512), OUTSUB (runs/<OUTSUB>, default hid512diag), GROUP, SPE (steps per eval)
#   sbatch --job-name=NAME h512_diag.sbatch NAME B [delphi_train flags...]     e.g. --steps 3810 --warmup-steps 381 --decay-steps 762
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=2:00:00
set -uo pipefail
N=$1; B=$2; shift 2
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}
MANIFEST=${MANIFEST:-$DELPHI_DATA/manifest.json}
OUT=$DELPHI/runs/${OUTSUB:-hid512diag}
CK=$HOME/scratch/delphi/ckpt/${OUTSUB:-hid512diag}
export HF_HUB_OFFLINE=1 WANDB_MODE=offline WANDB_DIR=$DELPHI/wandb
mkdir -p $WANDB_DIR $OUT $CK
export PYTHONPATH=$(ls -d $CODE/lib/*/src | tr "\n" ":")${PYTHONPATH:-}
_S=$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages
export PYTHONPATH=$DELPHI/te:$PYTHONPATH CUDA_VERSION=13 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
export LD_LIBRARY_PATH=$_S/nvidia/cudnn/lib:$_S/nvidia/cu13/lib:$_S/nvidia/nccl/lib:$DELPHI/te/transformer_engine/wheel_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cd $CODE
echo "job ${SLURM_JOB_ID:-} on $(hostname): $(git rev-parse --short HEAD) $N B=$B $*"
NOSLURM=$(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /" | tr "\n" " ")
env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/delphi_train.py --slug ${SLUG:-hid512} --run-id $N \
  --manifest $MANIFEST --cache-root $DELPHI_DATA/cache --out-root $OUT --ckpt-root $CK --attn-backend nvte \
  --wandb-mode offline --wandb-project delphi-test --wandb-group ${GROUP:-hid512-diag} --batch-size $B --ckpt-minutes 20 \
  --steps-per-eval ${SPE:-381} --tags diag "$@" > $OUT/$N.log 2>&1
rc=$?
mkdir -p $OUT/$N; cp -f $CK/$N/checkpoints/eval_metrics.jsonl $OUT/$N/ 2>/dev/null
[ $rc = 0 ] && touch $OUT/$N/FINISHED
echo "$N exit $rc"
