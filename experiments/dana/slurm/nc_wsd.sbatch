#!/bin/bash
# Near-Chinchilla WSD grid on Delphi shapes (d512 / d768 / d896 / d1024): one trunk per setting to T = KMAX * T_chin, decay
# branches at T/T_chin = 0.5 and 1 (those below KMAX). T_chin = 20 N, N = 16 L d^2 non-embedding parameters.
#   s1 = steps at T_chin, rounded to a multiple of 20 (B x 4096 tokens per step)
#   trunk KMAX*s1 steps, decay over its last 20%; branch k0p5 = s1/2 steps (decay s1/10, from the trunk at 0.4 s1);
#   branch k1 = s1 steps (decay s1/5, from 0.8 s1); warmup s1/20 (10% of the k0p5 budget) for all.
# Rates: Delphi's AdamH rule at T = s1 B 4096 (lr, adam_lr, eps, beta2 = min(0.9999, 0.9999^(B/64))), lr and adam_lr x LRMULT.
#   sbatch nc_wsd.sbatch MODEL B                       AdamH (env LRMULT, default 1)
#   ARM=adana S=0.5 LRMULT=0.5 sbatch nc_wsd.sbatch d768 64
#   env KMAX (default 2), PERDEV (microbatch; default by model), SMOKE=1 (120-step trunk + branch, no rule budgets).
# Resubmitting the same setting resumes every unfinished run from its latest checkpoint.
# Off rorqual (plain bash, one GPU via CUDA_VISIBLE_DEVICES): DELPHI_ENV, CKROOT (checkpoint root), TE_DIR + EXTRA_LD (Transformer
#   Engine and its CUDA libs), RUNPFX (run-name prefix, default rq), WBMODE (wandb mode, default offline).
#SBATCH --job-name=nc
#SBATCH --account=rrg-epaq_gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
set -uo pipefail
MODEL=$1; B=$2
source "${DELPHI_ENV:-$HOME/scratch/delphi/env.sh}"
CODE=${CODE:-$DELPHI/marin-longmom}
MANIFEST=${MANIFEST:-$DELPHI_DATA/manifest.json}
OUT=$DELPHI/runs/nc/$MODEL
CK=${CKROOT:-$HOME/scratch/delphi/ckpt}/nc/$MODEL   # checkpoints on scratch; logs, slq_diag, FINISHED, eval_metrics in OUT
WBMODE=${WBMODE:-offline}; PFX=${RUNPFX:-rq}
export HF_HUB_OFFLINE=1 WANDB_MODE=$WBMODE WANDB_DIR=$DELPHI/wandb XLA_PYTHON_CLIENT_MEM_FRACTION=0.45
mkdir -p $WANDB_DIR $OUT $CK
export PYTHONPATH=$(ls -d $CODE/lib/*/src | tr "\n" ":")${PYTHONPATH:-}
_S=$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages
TE=${TE_DIR:-$DELPHI/te}
export PYTHONPATH=$TE:$PYTHONPATH CUDA_VERSION=13 CUDNN_FRONTEND_CUDART_LIB_NAME=libcudart.so.13
export LD_LIBRARY_PATH=$_S/nvidia/cudnn/lib:$_S/nvidia/cu13/lib:$_S/nvidia/nccl/lib:$TE/transformer_engine/wheel_lib${EXTRA_LD:+:$EXTRA_LD}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
KMAX=${KMAX:-2}; M=${LRMULT:-1}; ARM=${ARM:-adamh}
read S1 LR ALR EPS B2 PD < <(python3 -c "
import math
d, L = {'d512': (512, 6), 'd768': (768, 8), 'd896': (896, 10), 'd1024': (1024, 11)}['$MODEL']
B, M = $B, $M
N = 16 * L * d * d; s1 = 20 * round(20 * N / (B * 4096 * 20)); T = s1 * B * 4096
r = B * 2.5e9 / (64 * T)
lr = min(0.01, 0.0063 * math.sqrt(B / 64) * (2.5e9 / T) ** 0.3) * M
alr = 0.000656 * math.sqrt(r) * M; eps = 1.85e-8 / math.sqrt(r); b2 = min(0.9999, 0.9999 ** (B / 64))
pd = {'d512': 48 if B > 64 else B, 'd768': min(B, 32), 'd896': min(B, 16), 'd1024': min(B, 16)}['$MODEL']
print(s1, f'{lr:.6g}', f'{alr:.6g}', f'{eps:.6g}', f'{b2:.8g}', pd)")
PD=${PERDEV:-$PD}
if [ "$ARM" = adamh ]; then
  SCRIPT=experiments/dana/delphi_train.py; ARMARGS=""; T=$PFX-nc-$MODEL-fz-m$M-B$B
else
  SCRIPT=experiments/dana/dana_train.py; ARMARGS="--arm $ARM --s ${S:?set S for long-momentum arms}"; T=$PFX-nc-$MODEL-$ARM-s$S-m$M-B$B
  if [ "${BASE:-adamh}" = adana ]; then ARMARGS="$ARMARGS --base adana"; T=$PFX-nc-$MODEL-${ARM}v-s$S-m$M-B$B; fi
  # BASE=adana_proj: naive projected ADana-SLQ; the matrices' rate is a Euclidean gamma0 = G0 x LRMULT (adam_lr as above)
  if [ "${BASE:-adamh}" = adana_proj ]; then LR=$(python3 -c "print(${G0:-3e-4} * $M)"); ARMARGS="$ARMARGS --base adana_proj"
    T=$PFX-nc-$MODEL-${ARM}p-s$S-m$M-B$B; fi
fi
cd $CODE
echo "job ${SLURM_JOB_ID:-} on $(hostname): $(git rev-parse --short HEAD) $T s1=$S1 KMAX=$KMAX lr=$LR adam_lr=$ALR eps=$EPS beta2=$B2 per_device=$PD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
NOSLURM=$(env | grep -o "^SLURM_[A-Z_]*" | sed "s/^/-u /" | tr "\n" " ")   # single-process Levanter, two per GPU
run() {  # NAME ARGS...: skip if finished, else start or resume
  local n=$1; shift
  [ -f $OUT/$n/FINISHED ] && { echo "$n already finished"; return 0; }
  env $NOSLURM $UV_PROJECT_ENVIRONMENT/bin/python $SCRIPT $ARMARGS --slug $MODEL --run-id $n \
    --manifest $MANIFEST --cache-root $DELPHI_DATA/cache --out-root $OUT --ckpt-root $CK --attn-backend nvte \
    --wandb-mode $WBMODE --wandb-project delphi-test --wandb-group nc-$MODEL \
    --batch-size $B --lr $LR --adam-lr $ALR --epsilon $EPS --beta2 $B2 --per-device $PD \
    --warmup-steps $((S1 / 20)) --steps-per-eval $((S1 / 10)) --ckpt-minutes 20 "$@" > $OUT/$n.log 2>&1
  local rc=$?
  mkdir -p $OUT/$n; cp -f $CK/$n/checkpoints/eval_metrics.jsonl $OUT/$n/ 2>/dev/null
  [ $rc = 0 ] && touch $OUT/$n/FINISHED
  echo "$n exit $rc at $(date +%H:%M)"
}
if [ "${SMOKE:-0}" = 1 ]; then  # a 120-step trunk with a checkpoint at 40 and a concurrent branch from it to 100
  SM=smoke-$T-${SLURM_JOB_ID:-0}
  run $SM --steps 120 --steps-per-eval 120 --max-eval-batches 4 --ckpt-minutes 1000 --tags smoke --warmup-steps 10 --decay-steps 24 --keep-every 40 --keep-until 41 &
  TP=$!
  until [ -f $CK/$SM/checkpoints/step-40/metadata.json ]; do kill -0 $TP 2>/dev/null || break; sleep 20; done
  run $SM-br --steps 100 --steps-per-eval 100 --max-eval-batches 4 --ckpt-minutes 1000 --tags smoke --warmup-steps 10 --decay-steps 20 --initialize-from $CK/$SM/checkpoints/step-40
  wait
  for f in $SM $SM-br; do echo "== $f"; grep -E "rate:|macro_loss|SLQ refresh|Initializing from|Resuming|Traceback|Error|RESOURCE" $OUT/$f.log | grep -vE "Progress on:eval" | sed -E "s/^I[0-9]+ [0-9:]+ [0-9]+ //" | cut -c1-170 | tail -8; done
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  exit 0
fi
run $T-k$KMAX --steps $((KMAX * S1)) --decay-steps $((KMAX * S1 / 5)) --keep-every $((2 * S1 / 5)) --keep-until $((4 * S1 / 5 + 1)) --tags nc trunk k=$KMAX B=$B &
TP=$!
branch() {  # START STEPS DECAY NAME
  until [ -f $CK/$T-k$KMAX/checkpoints/step-$1/metadata.json ]; do
    kill -0 $TP 2>/dev/null || { echo "trunk ended before step $1"; return; }; sleep 60; done
  sleep 30
  run $T-$4 --steps $2 --decay-steps $3 --initialize-from $CK/$T-k$KMAX/checkpoints/step-$1 --tags nc branch $4 B=$B
}
branch $((2 * S1 / 5)) $((S1 / 2)) $((S1 / 10)) k0p5 &
[ "$KMAX" = 2 ] && branch $((4 * S1 / 5)) $S1 $((S1 / 5)) k1 &
wait
echo "DONE $T"
