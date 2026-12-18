#!/bin/bash
# d1024-L11 B=16 grid: AdamH at Delphi's ladder-run hparams + adana (hyperball ADana, SLQ ratio, log-time Delta)
# at s in {0.25, 0.5, 1} x lr multiplier in MS (default 0.125 0.25 0.5 1 2). One 24 h job each. Extra args go to sbatch.
#   ./q_d1024.sh [--test-only]          NO_ADAMH=1 skips the AdamH job; ACCT overrides the account
cd "$(dirname "$0")"
O=/project/rrg-epaq/shared/delphi_env/runs/d1024; mkdir -p $O
export DELPHI_ENV=$HOME/scratch/delphi/env.project.sh
A=${ACCT:-rrg-epaq_gpu}
[ "${NO_ADAMH:-0}" = 1 ] || sbatch --export=ALL --account=$A --job-name=d1024adamh-B16 --output=$O/%x_%j.out "$@" d1024_wsd.sbatch
for S in 0.25 0.5 1; do
  for M in ${MS:-0.125 0.25 0.5 1 2}; do
    ARM=adana S=$S LRMULT=$M sbatch --export=ALL --account=$A --job-name=d1024adana-s$S-m$M-B16 --output=$O/%x_%j.out "$@" d1024_wsd.sbatch
  done
done
