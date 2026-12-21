#!/bin/bash
# Run nc_wsd.sbatch settings off-Slurm on a multi-GPU machine: one worker per GPU pulls the next line of a queue file.
#   local_queue.sh QUEUE_FILE GPU_IDS...      e.g.  local_queue.sh ~/q.txt 0 1 2 3
# Queue line = env assignments for nc_wsd.sbatch plus MODEL and B, e.g.
#   MODEL=d512 B=64 ARM=adana BASE=adana S=0.25 LRMULT=1
# Lines are removed when taken (under flock), so the file can be edited while workers run (append, delete, move to another
# machine). Taken lines go to QUEUE_FILE.taken, finished ones to QUEUE_FILE.done with the exit code. Machine settings
# (DELPHI_ENV, CKROOT, TE_DIR, EXTRA_LD, RUNPFX, WBMODE, CODE) come from the caller's environment.
set -u
Q=$(readlink -f "$1"); shift
HERE=$(dirname "$(readlink -f "$0")")
LOGD=$(dirname "$Q")/queue_logs; mkdir -p "$LOGD"
take() {  # print and remove the first non-empty, non-comment line of the queue
  exec 9>"$Q.lock"; flock 9
  local line; line=$(grep -m1 -vE '^\s*(#|$)' "$Q" 2>/dev/null)
  if [ -n "$line" ]; then grep -vxF -- "$line" "$Q" > "$Q.tmp" || true; mv "$Q.tmp" "$Q"; echo "$line" >> "$Q.taken"; fi
  flock -u 9; echo "$line"
}
worker() {
  local g=$1
  while true; do
    [ -f "$Q.stop" ] && { echo "gpu $g: stop file, exiting"; return; }
    local line; line=$(take)
    [ -z "$line" ] && { echo "gpu $g: queue empty, exiting"; return; }
    local tag; tag=$(echo "$line" | tr ' =' '_-')
    echo "gpu $g: start $line at $(date +%F_%T)"
    ( eval "export $line"; CUDA_VISIBLE_DEVICES=$g bash "$HERE/nc_wsd.sbatch" "$MODEL" "$B" ) > "$LOGD/$tag.out" 2>&1
    local rc=$?
    echo "$line rc=$rc gpu=$g end=$(date +%F_%T)" >> "$Q.done"
    echo "gpu $g: end $line rc=$rc at $(date +%F_%T)"
  done
}
for g in "$@"; do worker "$g" & sleep 5; done
wait
echo "QUEUE_FINISHED $(date +%F_%T)"
