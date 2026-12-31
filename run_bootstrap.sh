#!/usr/bin/env bash
# Compute-matched comparison of selection against guidance, on one or more targets.
#
#   unguided arm: NU seeds, plain Protenix                      (100 network evaluations each)
#   guided arm:   NG seeds, the from-noise moment chain          (235 each: order 2 + restarts at sigma 80/30/15)
# With NU = 100 and NG = 43 the two arms cost the same 10 000 network evaluations, so "is guidance worth it?"
# becomes a question about one fixed budget rather than about per-sample accuracy. Both arms are then scored by
# held-out c3 at the fitted particle centre, exactly as in run_proc.sh, and bootstrap_compare.py resamples the two
# pools to give the distribution of what each procedure hands back.
#
# Seeds start at 501 so the 401-420 results of run_proc.sh are untouched. No map stage: this compares the moment
# stage against selection, not the refinement.
#
# Usage: SMOKE=1 bash run_bootstrap.sh "" 13FO                  (CPU dry run, no GPU, prints the plan)
#        nohup bash run_bootstrap.sh "0 1 2 3" 13FO 8H1I_A > out/bs/run.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=($1); shift; TARGETS=("$@"); NG_GPU=${#G[@]}
[ $NG_GPU = 0 ] && NG_GPU=1      # smoke runs pass no GPUs
NU=${NU:-100}; NGS=${NGS:-43}; B=out/bs; SMOKE=${SMOKE:-0}; NIMG=${NIMG:-100000}
mkdir -p $B
[ $SMOKE = 1 ] && { NU=${NU_SMOKE:-2}; NGS=${NGS_SMOKE:-2}; }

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
run() { if [ $SMOKE = 1 ]; then echo "   would run: $*" >&2; else "$@"; fi; }

echo "== plan: $NU unguided + $NGS guided seeds per target, $(( NU * 100 + NGS * 235 )) network evaluations each arm"
miss=0
for S in "${TARGETS[@]}"; do
  for f in $(guide_data $S) out/delta/$S.json examples/synthetic_map_benchmark/pdb_clean/$S.pdb \
           examples/synthetic_map_benchmark/stage3a_cfgs; do
    [ -e $f ] || { echo "MISSING ($S) $f"; miss=1; }; done
  # delta is per seed in run_proc.sh's json; these new seeds have no entry, so the reward needs a reference it can
  # find. Seed 401's prior is used as the delta reference for every bootstrap seed (the fit is re-done per call).
  [ -e out/sel/${S}_s401.cif ] || { echo "MISSING ($S) out/sel/${S}_s401.cif (delta reference)"; miss=1; }
done
[ $miss = 1 ] && { echo "== preflight failed"; exit 1; }
echo "== preflight ok"

for S in "${TARGETS[@]}"; do
  H0=$(guide_data $S)
  # ---------- unguided arm, split over the GPUs
  for g in $(seq 0 $((NG_GPU - 1))); do
    SS=$(useq | awk -v n=$NG_GPU -v g=$g 'NR % n == g' | paste -sd,)
    [ -n "$SS" ] || continue
    ( export CUDA_VISIBLE_DEVICES=${G[$g]:-0}
      run make run SYSTEM=$S METHOD=base SEEDS=$SS TAG=_bs ) > $B/${S}_base_g$g.log 2>&1 &
  done; wait
  for s in $(useq); do f=$(pred out/$S/base_bs $s); [ -n "$f" ] && cp $f $B/res/${S}_un_s$s.cif 2>/dev/null; done
  n=$(ls $B/res/${S}_un_s*.cif 2>/dev/null | wc -l)
  echo "== $S unguided: $n/$NU $(date)"
  [ $SMOKE = 1 ] || [ "$n" -ge $((NU / 2)) ] || { echo "== $S: unguided arm mostly failed, see $B/${S}_base_g*.log"; continue; }
  # ---------- guided arm: the from-noise chain, order 2 then restarts at 80/30/15
  for g in $(seq 0 $((NG_GPU - 1))); do
    SS=$(gseq | awk -v n=$NG_GPU -v g=$g 'NR % n == g' | paste -sd,)
    [ -n "$SS" ] || continue
    ( export CUDA_VISIBLE_DEVICES=${G[$g]:-0}; t=_bs$g
      E="METHOD=moment SPACE=image DATA=$H0 DTAG=_${DK[$S]}h0 M12=corr M3=corr LR=0.1 DELTA=out/delta/$S.json DELTA_REF=out/sel/${S}_s401.cif DELTA_FIT=10"
      run make run SYSTEM=$S ORDER=2 $E SEEDS=$SS TAG=$t > $B/${S}_g2$t.log 2>&1
      prev=moment2_imgd_${DK[$S]}h0_lr0.1$t
      for sg in 80 30 15; do t=${t}_seq$sg
        run make run SYSTEM=$S ORDER=3 $E SEEDS=$SS SIGMA0=$sg TAG=$t \
            INIT="out/$S/$prev/*/seed_{seed}/predictions/*_sample_0.cif" > $B/${S}_g3$t.log 2>&1
        prev=moment3_imgd_${DK[$S]}h0_m3corr_lr0.1$t; done
      echo "$SS $prev" > $B/${S}_chain_g$g.txt ) &
  done; wait
  for g in $(seq 0 $((NG_GPU - 1))); do
    [ -f $B/${S}_chain_g$g.txt ] || continue
    read SS prev < $B/${S}_chain_g$g.txt
    for s in $(echo $SS | tr , ' '); do f=$(pred out/$S/$prev $s); [ -n "$f" ] && cp $f $B/res/${S}_gd_s$s.cif; done
  done
  n=$(ls $B/res/${S}_gd_s*.cif 2>/dev/null | wc -l)
  echo "== $S guided: $n/$NGS $(date)"
  [ $SMOKE = 1 ] || [ "$n" -ge $((NGS / 2)) ] || { echo "== $S: guided arm mostly failed, see $B/${S}_g*_bs*.log"; continue; }
  # ---------- held-out score for both arms
  for arm in un gd; do
    run python -u -m moments.real_data compare $(data $S) --eval-half 1 --model $B/res/${S}_${arm}_s*.cif \
        --fit-offset --offset-init out/delta/$S.json --offset-ref "out/sel/${S}_s401.cif" \
        > $B/score_${S}_$arm.log 2>&1
  done
  echo "== $S scored $(date)"
  run python bootstrap_compare.py $S
done
echo "== all done $(date)"
