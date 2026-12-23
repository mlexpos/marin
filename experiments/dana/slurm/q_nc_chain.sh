#!/bin/bash
# Delphi game v2 holiday chain (23 Dec 2026 - 5 Jan 2027), adanap only; AdamH d1024 goes through q_nc.sh.
#   C768  centre d768 (from d512)       --begin $BEGIN
#   G768  27 grid slots (B 32/64/96)    afterany C768
#   E768  extend d768                   afterany G768
#   X768  9 extension slots             afterany E768
#   C1024 centre d1024 (d512 + d768)    afterany G768 X768
#   G1024 27 grid slots (B 32/64/128)   afterany C1024
#   E1024 extend d1024; X1024 9 slots; R record fit
#   ./q_nc_chain.sh       (env DRY=1, BEGIN=2026-12-23T02:00:00, DEP0=id:id (centre waits for these), ACCT, T768, T1024)
set -euo pipefail
cd "$(dirname "$0")"
export DELPHI_ENV=${DELPHI_ENV:-$HOME/scratch/delphi/env.project.sh}
source $DELPHI_ENV >/dev/null 2>&1
CHAIN=$DELPHI/chain; LOG=$CHAIN/out; mkdir -p $LOG $CHAIN/hist
ACCT=${ACCT:-rrg-epaq_gpu}; BEGIN=${BEGIN:-now}
T768=${T768:-14:00:00}; T1024=${T1024:-60:00:00}
J=$LOG/jobs_$(date +%Y%m%d_%H%M).txt
sb() {  # NAME DEP TIME SCRIPT ARGS... -> prints job id
  local name=$1 dep=$2 tim=$3; shift 3
  local d=""; [ -n "$dep" ] && d="--dependency=afterany:$dep"
  if [ "${DRY:-0}" = 1 ]; then echo "DRY$RANDOM"; echo "would: sbatch $d --time=$tim --job-name=$name $*" >&2; return; fi
  local id; id=$(sbatch --parsable $d --time=$tim --job-name=$name --output=$LOG/%x_%j.out --export=ALL,DELPHI_ENV=$DELPHI_ENV,CHAIN=$CHAIN "$@")
  echo "$name $id" >> $J; echo $id
}
slots() {  # MODEL KIND N_PER_B TIME DEP BATCHES... -> colon-joined ids
  local mo=$1 kind=$2 n=$3 tim=$4 dep=$5; shift 5; local ids=()
  for B in "$@"; do for ((i = 0; i < n; i++)); do
    ids+=($(sb nc2-$mo-$kind-B$B-$i "$dep" $tim --account=$ACCT nc_slot.sbatch $mo $B $kind $i)); done; done
  local IFS=:; echo "${ids[*]}"
}
C768=$(sb nc2-centre-d768 "${DEP0:-}" 0:30:00 --begin=$BEGIN nc_chainjob.sbatch centre --target d768)
G768=$(slots d768 grid 9 $T768 $C768 32 64 96)
E768=$(sb nc2-extend-d768 "$G768" 0:30:00 nc_chainjob.sbatch extend --target d768)
X768=$(slots d768 ext 3 $T768 $E768 32 64 96)
C1024=$(sb nc2-centre-d1024 "$G768:$X768" 0:30:00 nc_chainjob.sbatch centre --target d1024)
G1024=$(slots d1024 grid 9 $T1024 $C1024 32 64 128)
E1024=$(sb nc2-extend-d1024 "$G1024" 0:30:00 nc_chainjob.sbatch extend --target d1024)
X1024=$(slots d1024 ext 3 $T1024 $E1024 32 64 128)
R=$(sb nc2-record "$X1024" 0:30:00 nc_chainjob.sbatch record)
echo "submitted chain: centre $C768 ... record $R; ids in $J"
