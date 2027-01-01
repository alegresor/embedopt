#!/usr/bin/env bash
# Compute-matched comparison of selection against guidance, with the particle centre fitted per bootstrap seed.
#
# run_bootstrap.sh passed every guided seed the delta of seed 401 (DELTA_REF=out/sel/<SYS>_s401.cif). Where that
# seed's fit was an outlier the guidance was centred metres from the truth: 9I8V's 401 fits 15.0 A against a 6.9-8.9
# cluster and x*'s 6.9, and its guided arm collapsed (1/43 samples under 3 A against 92/100 unguided); 8K9Z_A's 401
# fits 12.5 A against a true 6.7. Targets whose 401 sat inside the cluster (13FO, 13FN) and the centred simulated
# ones (23VW, 8H1I_A) were unaffected, which is why only those two arms collapsed.
#
# Here the 100 unguided samples are drawn first, their centres are fitted as a group (one `compare --offset-json`
# call, as run_proc.sh does for 401-420), and each guided seed is then centred on its own prior.
#
# Usage: SMOKE=1 bash run_bootstrap2.sh "" 9I8V            (no GPU: prints the plan and checks the inputs)
#        nohup bash run_bootstrap2.sh "4 5" 9I8V 8K9Z_A > out/bs2/run.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=($1); shift; TARGETS=("$@"); NG=${#G[@]}; [ $NG = 0 ] && NG=1
NU=${NU:-100}; NGS=${NGS:-43}; B=out/bs2; SMOKE=${SMOKE:-0}; NIMG=${NIMG:-100000}
mkdir -p $B/res
[ $SMOKE = 1 ] && { NU=${NU_SMOKE:-4}; NGS=${NGS_SMOKE:-2}; }

declare -A DK=([13FN]=13544 [13FO]=13543 [9I8V]=13358 [8A8J]=13465_RecF [8A93]=13465_RecFR \
               [8AHU_A]=8AHU_A_sim [8K9Z_A]=8K9Z_A_sim [8H1I_A]=8H1I_A_sim [23VW]=23VW_sim)
declare -A SIMT=([8AHU_A]=1 [8K9Z_A]=1 [8H1I_A]=1 [23VW]=1)
data() { if [ -n "${SIMT[$1]:-}" ]; then echo "--data out/real/$1_sim.npz --system $1 --dmin 4"
         else echo "--data out/real/${DK[$1]}_origins_mask.npz --alpha-from out/real/${DK[$1]}_origins.npz --system $1 --dmin 4"; fi; }
guide_data() { if [ -n "${SIMT[$1]:-}" ]; then echo out/oracle/$1/moments_N$NIMG.npz
               else echo out/real/${DK[$1]}_origins_mask_h0_corr.npz; fi; }
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
useq() { seq 501 $((500 + NU)); }
gseq() { seq 501 $((500 + NGS)); }
grp() { useq; }                       # placeholder so the two helpers read alike
run() { if [ $SMOKE = 1 ]; then echo "   would run: $*" >&2; else "$@"; fi; }
die() { echo "== FAILED: $* $(date)"; exit 1; }

echo "== plan: $NU unguided + $NGS guided seeds per target, $(( NU * 100 + NGS * 235 )) network evaluations each arm"
for S in "${TARGETS[@]}"; do
  for f in $(guide_data $S) examples/synthetic_map_benchmark/pdb_clean/$S.pdb; do
    [ -e $f ] || die "$S: missing $f"; done; done
echo "== preflight ok"

for S in "${TARGETS[@]}"; do
  H0=$(guide_data $S)
  # ---------- 1. the unguided pool (also the source of every guided seed's starting structure and centre)
  for g in $(seq 0 $((NG - 1))); do
    SS=$(useq | awk -v n=$NG -v g=$g 'NR % n == g' | paste -sd,)
    [ -n "$SS" ] || continue
    ( export CUDA_VISIBLE_DEVICES=${G[$g]:-0}
      run make run SYSTEM=$S METHOD=base SEEDS=$SS TAG=_bs ) > $B/${S}_base_g$g.log 2>&1 &
  done; wait
  for s in $(useq); do f=$(pred out/$S/base_bs $s); [ -n "$f" ] && cp $f $B/res/${S}_un_s$s.cif; done
  n=$(ls $B/res/${S}_un_s*.cif 2>/dev/null | wc -l)
  echo "== $S unguided: $n/$NU $(date)"
  [ $SMOKE = 1 ] || [ "$n" -ge $((NU / 2)) ] || { echo "== $S: unguided arm mostly failed, see $B/${S}_base_g*.log"; continue; }

  # ---------- 2. particle centre per seed, fitted on the samples themselves (not borrowed from seed 401)
  if [ ! -f $B/${S}_delta.json ]; then
    run env CUDA_VISIBLE_DEVICES=${G[0]:-0} python -u -m moments.real_data compare $(data $S) \
        --model $B/res/${S}_un_s*.cif --fit-offset --offset-radius 30 --offset-top 6 \
        --offset-json $B/${S}_delta.json > $B/${S}_delta.log 2>&1 || die "$S deltas: see $B/${S}_delta.log"
  fi
  [ $SMOKE = 1 ] || [ -f $B/${S}_delta.json ] || die "$S: no $B/${S}_delta.json"
  if [ -f $B/${S}_delta.json ]; then
    python - "$B/${S}_delta.json" <<'PY'
import json, sys, numpy as np
d = {k: float(np.linalg.norm(v)) for k, v in json.load(open(sys.argv[1])).items()}
q = np.percentile(list(d.values()), [5, 50, 95])
print(f"   fitted |delta| over the pool: median {q[1]:.1f} A, 5-95% {q[0]:.1f}-{q[2]:.1f} A "
      f"({sum(v > q[1] + 5 for v in d.values())} of {len(d)} more than 5 A above the median)")
PY
  fi

  # ---------- 3. guided arm: each seed started from noise, centred on its own prior
  for g in $(seq 0 $((NG - 1))); do
    SS=$(gseq | awk -v n=$NG -v g=$g 'NR % n == g' | paste -sd,)
    [ -n "$SS" ] || continue
    ( export CUDA_VISIBLE_DEVICES=${G[$g]:-0}; t=_bs$g
      E="METHOD=moment SPACE=image DATA=$H0 DTAG=_${DK[$S]}h0 M12=corr M3=corr LR=0.1 DELTA=$B/${S}_delta.json DELTA_REF=$B/res/${S}_un_s{seed}.cif DELTA_FIT=10"
      run make run SYSTEM=$S ORDER=2 $E SEEDS=$SS TAG=$t > $B/${S}_g2$t.log 2>&1
      prev=moment2_imgd_${DK[$S]}h0_lr0.1$t
      for sg in 80 30 15; do t=${t}_seq$sg
        run make run SYSTEM=$S ORDER=3 $E SEEDS=$SS SIGMA0=$sg TAG=$t \
            INIT="out/$S/$prev/*/seed_{seed}/predictions/*_sample_0.cif" > $B/${S}_g3$t.log 2>&1
        prev=moment3_imgd_${DK[$S]}h0_m3corr_lr0.1$t; done
      echo "$SS $prev" > $B/${S}_chain_g$g.txt ) &
  done; wait
  for g in $(seq 0 $((NG - 1))); do
    [ -f $B/${S}_chain_g$g.txt ] || continue
    read SS prev < $B/${S}_chain_g$g.txt
    for s in $(echo $SS | tr , ' '); do f=$(pred out/$S/$prev $s); [ -n "$f" ] && cp $f $B/res/${S}_gd_s$s.cif; done
  done
  n=$(ls $B/res/${S}_gd_s*.cif 2>/dev/null | wc -l)
  echo "== $S guided: $n/$NGS $(date)"

  # ---------- 4. held-out score for both arms, each structure centred by its own fitted delta
  for arm in un gd; do
    run env CUDA_VISIBLE_DEVICES=${G[0]:-0} python -u -m moments.real_data compare $(data $S) --eval-half 1 \
        --model $B/res/${S}_${arm}_s*.cif --fit-offset --offset-radius 30 --offset-top 6 \
        > $B/score_${S}_$arm.log 2>&1
  done
  echo "== $S scored $(date)"
  run python bootstrap_compare.py $S --dir $B
done
echo "== all done $(date)"
