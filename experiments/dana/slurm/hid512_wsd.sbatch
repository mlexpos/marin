#!/bin/bash
# hid512 AdamH at one batch size, all hyperparameters frozen at Delphi's rule (completed_adamh) for T = 2.5e9 tokens:
#   lr = 0.0063 sqrt(B/64), adam_lr = 0.000656 sqrt(B/64), eps = 1.85e-8 sqrt(64/B), beta2 = clip(0.9999^(B/64)) = 0.9999,
#   beta1 = 0.9, clip 0.1, z-loss 1e-7 (delphi_train defaults).
# One WSD run gives three budgets. With u = steps per 1e8 tokens (B x 4096 tokens per step):
#   trunk  5B  = 50u steps, linear decay over the last 10u
#   branch 1B  = 10u steps, decay over the last 2u, started from the trunk checkpoint at 8u
#   branch 2.5B = 25u steps, decay over the last 5u, started from the trunk checkpoint at 20u
#   warmup u steps (10% of the 1B budget) for all three. Branches share the GPU with the trunk.
#   sbatch hid512_wsd.sbatch B            (SMOKE=1: attention check + 300 steps; env ATTN=nvte|jax_flash, MANIFEST, CODE)
#   ARM=adana S=0.5 LRMULT=2 sbatch hid512_wsd.sbatch 64   long-momentum arm via dana_train.py (lr and adam_lr x LRMULT)
# Resubmitting the same B resumes every unfinished run from its latest checkpoint.
#SBATCH --job-name=h512wsd
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
set -uo pipefail
B=$1
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}
ATTN=${ATTN:-nvte}
MANIFEST=${MANIFEST:-$DELPHI_DATA/manifest.json}
OUT=$DELPHI/runs/hid512
CK=${CKPT_ROOT:-$HOME/scratch/delphi/ckpt/hid512}   # checkpoints live on scratch; logs, slq_diag, FINISHED and eval_metrics stay in OUT
export HF_HUB_OFFLINE=1 WANDB_MODE=offline WANDB_DIR=$DELPHI/wandb XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
mkdir -p $WANDB_DIR $OUT $CK
# The longmom worktree shadows the editable installs of the main clone.
export PYTHONPATH=$(ls -d $CODE/lib/*/src | tr "\n" ":")${PYTHONPATH:-}
if [ "$ATTN" = nvte ]; then
  _S=$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages
  export PYTHONPATH=$DELPHI/te:$PYTHONPATH CUDA_VERSION=13 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
  export LD_LIBRARY_PATH=$_S/nvidia/cudnn/lib:$_S/nvidia/cu13/lib:$_S/nvidia/nccl/lib:$DELPHI/te/transformer_engine/wheel_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
read U LR ALR EPS < <(python3 -c "
import math; B=$B
print(round(1e8/(B*4096)), f'{0.0063*math.sqrt(B/64):.6g}', f'{0.000656*math.sqrt(B/64):.6g}', f'{1.85e-8*math.sqrt(64/B):.6g}')")
ARM=${ARM:-adamh}; M=${LRMULT:-1}
read LR ALR < <(python3 -c "print(f'{$LR*$M:.6g}', f'{$ALR*$M:.6g}')")
if [ "$ARM" = adamh ] && [ "$M" = 1 ]; then
  SCRIPT=experiments/dana/delphi_train.py; ARMARGS=""; T=rq-h512fz-B$B
elif [ "$ARM" = adamh ]; then
  SCRIPT=experiments/dana/delphi_train.py; ARMARGS=""; T=rq-h512fz-m$M-B$B
else
  SCRIPT=experiments/dana/dana_train.py; ARMARGS="--arm $ARM --s ${S:?set S for long-momentum arms}"; T=rq-h512-$ARM-s$S-m$M-B$B
fi
cd $CODE
echo "job ${SLURM_JOB_ID:-} on $(hostname): $(git rev-parse --short HEAD) arm=$ARM ${S:+s=$S }lrmult=$M B=$B u=$U lr=$LR adam_lr=$ALR eps=$EPS attn=$ATTN manifest=$MANIFEST"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
NOSLURM=$(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /" | tr "\n" " ")   # single-process Levanter, two per GPU
run() {  # NAME ARGS...: skip if finished, else start or resume
  local n=$1; shift
  [ -f $OUT/$n/FINISHED ] && { echo "$n already finished"; return 0; }
  env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python $SCRIPT $ARMARGS --slug hid512 --run-id $n \
    --manifest $MANIFEST --cache-root $DELPHI_DATA/cache --out-root $OUT --ckpt-root $CK --attn-backend $ATTN \
    --wandb-mode offline --wandb-project delphi-test --wandb-group hid512-wsd-frozen \
    --batch-size $B --lr $LR --adam-lr $ALR --epsilon $EPS --beta2 0.9999 \
    --warmup-steps $U --steps-per-eval $U --ckpt-minutes 20 "$@" > $OUT/$n.log 2>&1
  local rc=$?
  mkdir -p $OUT/$n; cp -f $CK/$n/checkpoints/eval_metrics.jsonl $OUT/$n/ 2>/dev/null
  [ $rc = 0 ] && touch $OUT/$n/FINISHED
  echo "$n exit $rc at $(date +%H:%M)"
}
if [ "${SMOKE:-0}" = 1 ]; then  # attention check, a 120-step trunk with a checkpoint at 40, and a branch from it to 100
  [ "$ATTN" = nvte ] && env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/check_attention_dp.py 2>&1 | grep -vE "^[WI][0-9]" | tail -3
  SM=smoke-$T-${SLURM_JOB_ID:-0}
  run $SM --steps 120 --steps-per-eval 120 --ckpt-minutes 1000 --tags smoke --warmup-steps 10 --decay-steps 24 --keep-every 40 --keep-until 41
  run $SM-br --steps 100 --steps-per-eval 100 --ckpt-minutes 1000 --tags smoke --warmup-steps 10 --decay-steps 20 --initialize-from $CK/$SM/checkpoints/step-40
  for f in $SM $SM-br; do echo "== $f"; grep -E "rate:|macro_loss|SLQ refresh|Initializing from|Resuming|Traceback|Error" $OUT/$f.log | grep -vE "Progress on:eval" | sed -E "s/^I[0-9]+ [0-9:]+ [0-9]+ //" | cut -c1-170 | tail -9; done
  exit 0
fi
run $T-5B --steps $((50 * U)) --decay-steps $((10 * U)) --keep-every $((4 * U)) --keep-until $((20 * U + 1)) --tags wsd trunk T=5B B=$B &
TP=$!
branch() {  # START STEPS DECAY NAME
  until [ -f $CK/$T-5B/checkpoints/step-$1/metadata.json ]; do
    kill -0 $TP 2>/dev/null || { echo "trunk ended before step $1"; return; }; sleep 60; done
  sleep 30
  run $T-$4 --steps $2 --decay-steps $3 --initialize-from $CK/$T-5B/checkpoints/step-$1 --tags wsd branch T=$4 B=$B
}
branch $((8 * U)) $((10 * U)) $((2 * U)) 1B &
branch $((20 * U)) $((25 * U)) $((5 * U)) 2p5B &
wait
echo "DONE $T"
