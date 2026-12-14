#!/usr/bin/env bash
# Robust per-seed particle centres for a large offset: (a) global fit over |delta| <= 40 A with 12 optima refined,
# (b) consensus: each seed refined from every seed's delta carried by a CA Kabsch rotation (best kept).
# Usage: GPU=2 nohup bash delta_fix.sh 8A93 13465_RecFR > out/delta/8A93_fix.log 2>&1 &
set -u; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${GPU:-2}; S=$1; DK=$2
D="--data out/real/${DK}_origins_mask.npz --alpha-from out/real/${DK}_origins.npz --system $S --dmin 4 --fit-offset"
python -u -m moments.real_data compare $D --model out/sel/${S}_s4*.cif --offset-radius 40 --offset-top 12 \
    --offset-json out/delta/${S}_r40.json > out/delta/${S}_r40.log 2>&1; echo "== $S global r40 done $(date)"
python -u -m moments.real_data compare $D --model out/sel/${S}_s4*.cif --offset-init out/delta/${S}_r40.json \
    --offset-ref "out/sel/${S}_s{seed}.cif" --offset-pool --offset-json out/delta/${S}_pool.json > out/delta/${S}_pool.log 2>&1
echo "== $S consensus done $(date)"
