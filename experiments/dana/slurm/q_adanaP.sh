#!/bin/bash
# adana-P (hyperball ADana, SLQ-measured ratio, log-time Delta) on d512-L6 at one batch size:
# s in {0.25, 0.5, 1} x lr multiplier in {0.5, 1, 2} on the frozen AdamH settings of hid512_wsd.sbatch.
# Each job is one WSD run (5B trunk + 1B and 2.5B decay branches). Accounts alternate unless ACCT is set. Extra args go to sbatch.
#   ./q_adanaP.sh 64 [--test-only]
#   MS="0.25 0.125" ACCT=rrg-epaq_gpu ./q_adanaP.sh 64      other lr multipliers, one account
B=${1:?batch}; shift
cd "$(dirname "$0")"
O=/project/rrg-epaq/shared/delphi_env/runs/hid512; mkdir -p $O
export DELPHI_ENV=$HOME/scratch/delphi/env.project.sh
i=0
for S in 0.25 0.5 1; do
  for M in ${MS:-0.5 1 2}; do
    A=${ACCT:-$([ $((i % 2)) = 0 ] && echo rrg-epaq_gpu || echo rrg-bengioy-ad_gpu)}
    ARM=adana S=$S LRMULT=$M sbatch --export=ALL --account=$A --time=12:00:00 --job-name=h512adana-s$S-m$M-B$B \
      --output=$O/%x_%j.out "$@" hid512_wsd.sbatch $B
    i=$((i + 1))
  done
done
