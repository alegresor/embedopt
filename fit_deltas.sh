#!/usr/bin/env bash
# per-seed particle centres (offline global fit) for the off-centre targets; jobs claimed atomically, one per GPU at a time
set -u; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
declare -A D=([9I8V]=13358 [13FO]=13543 [8A8J]=13465_RecF [8AB0]=13465_RecOR)
mkdir -p out/delta; rm -rf out/delta/claim_*
work() { export CUDA_VISIBLE_DEVICES=$1
  for id in 13FO 9I8V 8A8J 8AB0; do for k in 0 1 2 3 4; do
    mkdir out/delta/claim_${id}_$k 2>/dev/null || continue
    M=$(ls out/sel/${id}_s*.cif | sort | awk -v k=$k 'NR % 5 == k' | tr '\n' ' ')
    python -u -m moments.real_data compare --data out/real/${D[$id]}_origins_mask.npz --alpha-from out/real/${D[$id]}_origins.npz \
      --system $id --dmin 4 --model $M --fit-offset --offset-json out/delta/${id}_$k.json > out/delta/${id}_$k.log 2>&1
  done; done; }
for g in 3 4 5 6 7; do work $g & done; wait
python -c "import json,glob; [json.dump({k: v for f in sorted(glob.glob(f'out/delta/{i}_[0-4].json')) for k, v in json.load(open(f)).items()}, open(f'out/delta/{i}.json', 'w'), indent=1) for i in ('13FO','9I8V','8A8J','8AB0')]"
echo "== done $(date)"
