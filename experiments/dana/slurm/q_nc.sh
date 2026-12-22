#!/bin/bash
# Submit the near-Chinchilla grid for one Delphi shape (18 Dec 2026 plan, delphi_game/hb_grid.tex sec:plan):
#   AdamH    B {32,64,96} x lr mult {0.5,1,2}
#   adana-P  B {32,64,96} x s {0.25,0.5,1} (d896: {0.25,0.5}) x lr mult {0.25,0.5,1}
# each one nc_wsd.sbatch trunk (T up to KMAX T_chin; d896 KMAX=1) with its decay branches.
#   ./q_nc.sh d768      (env ACCT, BS, NO_ADAMH=1, NO_ADANA=1, SS_OVERRIDE, MA, BASE, DRY=1)
#   BASE=adana: adana-P with the ADana-v base and averaged normalizer (dana_train --base adana), runs named adanav.
set -euo pipefail
MODEL=$1
cd "$(dirname "$0")"
export DELPHI_ENV=${DELPHI_ENV:-$HOME/scratch/delphi/env.project.sh}
ACCT=${ACCT:-rrg-epaq_gpu}
O=/project/rrg-epaq/shared/delphi_env/runs/nc/$MODEL; mkdir -p $O
case $MODEL in
  d512) TIME=5:00:00;  KMAX=2; SS="0.25 0.5 1" ;;
  d768) TIME=14:00:00; KMAX=2; SS="0.25 0.5 1" ;;
  d896) TIME=16:00:00; KMAX=1; SS="0.25 0.5" ;;
  d1024) TIME=40:00:00; KMAX=2; SS="0.25 0.5 1" ;;
  *) echo "unknown model $MODEL"; exit 1 ;;
esac
SS=${SS_OVERRIDE:-$SS}; MA=${MA:-0.25 0.5 1}   # adana-P s and lr-multiplier lists (overridable for grid extensions)
BASE=${BASE:-adamh}; AL=adana; [ "$BASE" = adana ] && AL=adanav
sub() {  # NAME ARM S LRMULT
  local ex="ALL,ARM=$2,LRMULT=$4,KMAX=$KMAX,DELPHI_ENV=$DELPHI_ENV,BASE=$BASE"; [ -n "$3" ] && ex="$ex,S=$3"
  if [ "${DRY:-0}" = 1 ]; then echo "would submit $1 B=$B --export=$ex"; return; fi
  sbatch --account=$ACCT --time=$TIME --job-name=$1 --output=$O/%x_%j.out --export=$ex nc_wsd.sbatch $MODEL $B
}
for B in ${BS:-32 64 96}; do
  if [ "${NO_ADAMH:-0}" != 1 ]; then
    for M in 0.5 1 2; do sub nc-$MODEL-fz-m$M-B$B adamh "" $M; done
  fi
  if [ "${NO_ADANA:-0}" != 1 ]; then
    for S in $SS; do for M in $MA; do sub nc-$MODEL-$AL-s$S-m$M-B$B adana $S $M; done; done
  fi
done
