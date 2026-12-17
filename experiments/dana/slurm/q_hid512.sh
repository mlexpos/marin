#!/bin/bash
# Submit the hid512 AdamH WSD lr sweep: 8 multipliers 2^(k/2), k=-4..3, of the completed_adamh rule at B=32, T=2.5e9
# (lr 1.11e-3 .. 1.26e-2), alternating rrg-epaq_gpu / rrg-bengioy-ad_gpu. Extra args go to sbatch (e.g. --test-only).
cd "$(dirname "$0")"
mkdir -p $HOME/scratch/delphi/runs/hid512
i=0
for M in 0.25 0.3535534 0.5 0.7071068 1 1.4142136 2 2.8284271; do
  A=$([ $((i % 2)) = 0 ] && echo rrg-epaq_gpu || echo rrg-bengioy-ad_gpu)
  sbatch --account=$A --job-name=h512-m$M --output=$HOME/scratch/delphi/runs/hid512/%x_%j.out "$@" hid512_lr.sbatch $M
  i=$((i + 1))
done
