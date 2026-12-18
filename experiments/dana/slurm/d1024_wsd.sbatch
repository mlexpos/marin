#!/bin/bash
# d1024-L11 at B=16 on one H100: AdamH at the exact hparams of Delphi's ladder run isoflop-9e+18-d1024-L11-B16-adamh_scaling_v6
# (56003 steps = 3.67B tokens, lr 2.807e-3, adam_lr 2.707e-4, eps 4.483e-8, beta2 0.9999, beta1 0.9, clip 0.1, z-loss 1e-7,
# linear WSD: warmup 10% = 5600 steps, decay 20% = 11200 steps; published paloma macro 3.392), or a long-momentum arm on top.
# One WSD job gives three budgets; warmup 5600 steps in all three, decay 20% of each run's own length:
#   trunk  3.67B = 56003 steps, decay 11200            (the published run)
#   branch 1.22B = 18668 steps, decay 3734, started from the trunk checkpoint at 14934
#   branch 2.45B = 37335 steps, decay 7467, started from the trunk checkpoint at 29868
#   sbatch d1024_wsd.sbatch                            AdamH
#   ARM=adana S=0.5 LRMULT=0.25 sbatch d1024_wsd.sbatch   long-momentum arm via dana_train.py (lr and adam_lr x LRMULT)
#   SMOKE=1 ARM=adana S=0.5 sbatch d1024_wsd.sbatch      attention check + 120-step trunk with a concurrent branch from step 40
# Resubmitting resumes every unfinished run from its latest checkpoint.
#SBATCH --job-name=d1024wsd
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=24:00:00
set -uo pipefail
B=16
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}
ATTN=${ATTN:-nvte}
MANIFEST=${MANIFEST:-$DELPHI_DATA/manifest.json}
OUT=$DELPHI/runs/d1024
CK=${CKPT_ROOT:-$HOME/scratch/delphi/ckpt/d1024}   # checkpoints live on scratch; logs, slq_diag, FINISHED and eval_metrics stay in OUT
export HF_HUB_OFFLINE=1 WANDB_MODE=offline WANDB_DIR=$DELPHI/wandb XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
mkdir -p $WANDB_DIR $OUT $CK
export PYTHONPATH=$(ls -d $CODE/lib/*/src | tr "\n" ":")${PYTHONPATH:-}
if [ "$ATTN" = nvte ]; then
  _S=$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages
  export PYTHONPATH=$DELPHI/te:$PYTHONPATH CUDA_VERSION=13 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
  export LD_LIBRARY_PATH=$_S/nvidia/cudnn/lib:$_S/nvidia/cu13/lib:$_S/nvidia/nccl/lib:$DELPHI/te/transformer_engine/wheel_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
fi
ARM=${ARM:-adamh}; M=${LRMULT:-1}
read LR ALR < <(python3 -c "print(f'{0.0028072831112969624*$M:.6g}', f'{0.00027070728442951073*$M:.6g}')")
EPS=4.4830710874941697e-08; WU=5600
if [ "$ARM" = adamh ] && [ "$M" = 1 ]; then
  SCRIPT=experiments/dana/delphi_train.py; ARMARGS=""; T=rq-d1024fz-B$B
elif [ "$ARM" = adamh ]; then
  SCRIPT=experiments/dana/delphi_train.py; ARMARGS=""; T=rq-d1024fz-m$M-B$B
else
  SCRIPT=experiments/dana/dana_train.py; ARMARGS="--arm $ARM --s ${S:?set S for long-momentum arms}"; T=rq-d1024-$ARM-s$S-m$M-B$B
fi
cd $CODE
echo "job ${SLURM_JOB_ID:-} on $(hostname): $(git rev-parse --short HEAD) arm=$ARM ${S:+s=$S }lrmult=$M B=$B lr=$LR adam_lr=$ALR eps=$EPS attn=$ATTN manifest=$MANIFEST"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
NOSLURM=$(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /" | tr "\n" " ")   # single-process Levanter, two per GPU
run() {  # NAME ARGS...: skip if finished, else start or resume
  local n=$1; shift
  [ -f $OUT/$n/FINISHED ] && { echo "$n already finished"; return 0; }
  env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python $SCRIPT $ARMARGS --slug d1024 --run-id $n \
    --manifest $MANIFEST --cache-root $DELPHI_DATA/cache --out-root $OUT --ckpt-root $CK --attn-backend $ATTN \
    --wandb-mode offline --wandb-project delphi-test --wandb-group d1024-wsd \
    --batch-size $B --lr $LR --adam-lr $ALR --epsilon $EPS --beta2 0.9999 \
    --steps-per-eval 1000 --ckpt-minutes 20 "$@" > $OUT/$n.log 2>&1
  local rc=$?
  mkdir -p $OUT/$n; cp -f $CK/$n/checkpoints/eval_metrics.jsonl $OUT/$n/ 2>/dev/null
  [ $rc = 0 ] && touch $OUT/$n/FINISHED
  echo "$n exit $rc at $(date +%H:%M)"
}
branch() {  # TRUNK START STEPS DECAY NAME ARGS...: start a branch from the trunk checkpoint once it exists
  local tr=$1 st=$2 n=$3 dc=$4 nm=$5; shift 5
  until [ -f $CK/$tr/checkpoints/step-$st/metadata.json ]; do
    kill -0 $TP 2>/dev/null || { echo "trunk ended before step $st"; return; }; sleep 60; done
  sleep 30
  run $nm --steps $n --decay-steps $dc --initialize-from $CK/$tr/checkpoints/step-$st "$@"
}
if [ "${SMOKE:-0}" = 1 ]; then  # attention check; 120-step trunk (checkpoint at 40) with a concurrent branch from it to 100
  [ "$ATTN" = nvte ] && env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python experiments/dana/check_attention_dp.py 2>&1 | grep -vE "^[WI][0-9]" | tail -3
  SM=smoke-$T-${SLURM_JOB_ID:-0}
  run $SM --steps 120 --steps-per-eval 120 --ckpt-minutes 1000 --tags smoke --warmup-steps 10 --decay-steps 24 --keep-every 40 --keep-until 41 &
  TP=$!
  branch $SM 40 100 20 $SM-br --steps-per-eval 100 --ckpt-minutes 1000 --tags smoke --warmup-steps 10
  wait
  for f in $SM $SM-br; do echo "== $f"; grep -E "rate:|macro loss|SLQ refresh|Initializing from|Resuming|Traceback|Error|RESOURCE" $OUT/$f.log | grep -vE "Progress on:eval" | sed -E "s/^I[0-9]+ [0-9:]+ [0-9]+ //" | cut -c1-170 | tail -9; done
  exit 0
fi
run $T-3p7B --steps 56003 --warmup-steps $WU --decay-steps 11200 --keep-every 14934 --keep-until 29869 --tags wsd trunk T=3.67B B=$B &
TP=$!
branch $T-3p7B 14934 18668 3734 $T-1p2B --warmup-steps $WU --tags wsd branch T=1.22B B=$B &
branch $T-3p7B 29868 37335 7467 $T-2p4B --warmup-steps $WU --tags wsd branch T=2.45B B=$B &
wait
echo "DONE $T"
