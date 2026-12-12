set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2
for p in "13544 13FN" "13465 8A93"; do set -- $p
  PRIOR_ONLY=1 bash process_candidate.sh $1 $2 - - 2 ebi > out/prior_$2.log 2>&1 || { echo "== $2 prior screen FAILED $(date)"; continue; }
  make run SYSTEM=$2 METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 > out/${2}_sel20.log 2>&1
  for s in $(seq 401 420); do f=$(ls out/$2/base_sel20/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1); [ -n "$f" ] && cp $f out/sel/${2}_s$s.cif; done
  echo "== $2 done: $(ls out/sel/${2}_s4*.cif 2>/dev/null | wc -l)/20 seeds $(date)"
done
