#!/bin/bash
# One lr of the hid512 AdamH WSD sweep on one H100: a 5B-token trunk (38,150 steps at B=32 x 4096) and two
# decay branches started from its checkpoints, run on the same GPU as soon as the checkpoints exist:
#   1B   = steps 0..7,630  (decay from 6,104)     2.5B = steps 0..19,075 (decay from 15,260)
#   5B   = the trunk itself (decay from 30,520).  Warmup 763 steps (1e8 tokens) for all three.
# lr, adam_lr = MULT x the completed_adamh rule at B=32, T=2.5e9 (4.4548e-3, 4.6386e-4).
#   sbatch hid512_lr.sbatch MULT           (SMOKE=1 for a 300-step check; env: ATTN=nvte|jax_flash, MANIFEST, PREFIX, CODE)
# Resubmitting the same MULT resumes every unfinished run from its latest checkpoint.
#SBATCH --job-name=h512
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
set -uo pipefail
M=$1
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}
ATTN=${ATTN:-nvte}
MANIFEST=${MANIFEST:-$DELPHI_DATA/manifest.json}
PREFIX=${PREFIX:-rq-h512b32}
OUT=$DELPHI/runs/hid512
export HF_HUB_OFFLINE=1 WANDB_MODE=offline WANDB_DIR=$DELPHI/wandb XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
mkdir -p $WANDB_DIR $OUT
# The longmom worktree shadows the editable installs of the main clone.
export PYTHONPATH=$(ls -d $CODE/lib/*/src | tr "\n" ":")${PYTHONPATH:-}
if [ "$ATTN" = nvte ]; then
  _S=$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages
  export PYTHONPATH=$DELPHI/te:$PYTHONPATH CUDA_VERSION=13 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
  export LD_LIBRARY_PATH=$_S/nvidia/cudnn/lib:$_S/nvidia/cu13/lib:$_S/nvidia/nccl/lib:$DELPHI/te/transformer_engine/wheel_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
LR=$(python3 -c "print(f\"{0.004454772721*$M:.4g}\")"); ALR=$(python3 -c "print(f\"{0.000463862*$M:.4g}\")")
T=$PREFIX-lr$LR
cd $CODE
echo "job $SLURM_JOB_ID on $(hostname): $(git rev-parse --short HEAD) MULT=$M lr=$LR adam_lr=$ALR attn=$ATTN manifest=$MANIFEST"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
NOSLURM=$(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /" | tr "\n" " ")   # single-process Levanter, two per GPU
run() {  # NAME ARGS...: skip if finished, else start or resume
  local n=$1; shift
  [ -f $OUT/$n/FINISHED ] && { echo "$n already finished"; return 0; }
  env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/delphi_train.py --slug hid512 --run-id $n \
    --manifest $MANIFEST --cache-root $DELPHI_DATA/cache --out-root $OUT --attn-backend $ATTN \
    --wandb-mode offline --wandb-project delphi-test --wandb-group hid512-B32-wsd \
    --lr $LR --adam-lr $ALR --warmup-steps 763 --steps-per-eval 763 --ckpt-minutes 20 "$@" > $OUT/$n.log 2>&1 \
    && touch $OUT/$n/FINISHED
  echo "$n exit $? at $(date +%H:%M)"
}
if [ "${SMOKE:-0}" = 1 ]; then  # 300 steps, two full Paloma evals, attention check first; no branches
  [ "$ATTN" = nvte ] && env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/check_attention_dp.py 2>&1 | grep -vE "^[WI][0-9]" | tail -6
  run smoke-$T-$SLURM_JOB_ID --steps 300 --steps-per-eval 150 --ckpt-minutes 1000 --tags smoke --warmup-steps 30 --decay-steps 60
  grep -E "rate:|paloma/macro|Traceback|Error" $OUT/smoke-$T-$SLURM_JOB_ID.log | grep -vE "Progress on:eval" | tail -8
  exit 0
fi
run $T-5B --steps 38150 --decay-steps 7630 --keep-every 3052 --keep-until 15300 --tags wsd trunk T=5B &
TP=$!
branch() {  # START STEPS DECAY NAME
  until [ -f $OUT/$T-5B/checkpoints/step-$1/metadata.json ]; do
    kill -0 $TP 2>/dev/null || { echo "trunk ended before step $1"; return; }; sleep 60; done
  sleep 30
  run $T-$4 --steps $2 --decay-steps $3 --initialize-from $OUT/$T-5B/checkpoints/step-$1 --tags wsd branch T=$4
}
branch 6104 7630 1526 1B &
branch 15260 19075 3815 2p5B &
wait
echo "DONE $T"
