#!/usr/bin/env bash
# Unguided seeds of MSA-depleted variants, spread over GPUs, then confidence + RMSD per run.
# Usage: bash run_depleted.sh "9I8V 9C91" "1 32" "301 302 303" "7 6 5 4 3" [--paired-only]
set -u
IDS=$1; DEPTHS=$2; SEEDS=$3; GPUS=($4); MODE=${5:-}; L=$([ "$MODE" = --paired-only ] && echo p || echo d)
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
jobs=()
for id in $IDS; do for n in $DEPTHS; do
  python deplete_msa.py $id $n $MODE
  for s in $SEEDS; do jobs+=("${id}_$L$n $s"); done
done; done
# round-robin over GPUs; each GPU runs its share sequentially
for g in "${!GPUS[@]}"; do
  ( for j in $(seq $g ${#GPUS[@]} $((${#jobs[@]} - 1))); do
      set -- ${jobs[$j]}
      CUDA_VISIBLE_DEVICES=${GPUS[$g]} make run SYSTEM=$1 METHOD=base SEEDS=$2 TAG=_s$2 > out/${1}_base_s$2.log 2>&1
    done ) &
done
wait
{ for j in "${jobs[@]}"; do
    set -- $j
    P=$(ls out/$1/base_s$2/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null) || { echo "== $1 seed $2: no prediction"; continue; }
    C=$(ls out/$1/base_s$2/*/seed_$2/predictions/*summary_confidence*.json)
    R=$(python decoys.py $1 --pred $P --angles 5)
    echo "== $1 seed $2: $(python -c "import json; d=json.load(open('$C')); print('rank %.3f ipTM %.3f' % (d.get('ranking_score',0), d.get('iptm',0)))") | $(echo "$R" | grep -E 'RMSD after superposition' | grep -oE '[0-9.]+ A$') | chains: $(echo "$R" | grep -E 'chain . vs|rotation' | grep -oE 'RMSD [0-9.]+ A|[0-9.]+ deg' | tr '\n' ' ')"
  done; } | tee out/depleted_prior_screen_$L.txt
