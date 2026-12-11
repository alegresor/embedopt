#!/usr/bin/env bash
# Follow-up to run_array.sh (same targets, seeds, data, maps, docked priors). Arms, all from each seed's unguided prior:
#   pmom     moments with delta, order 3 restarts at sigma 30 then 15 from the prior (no order-2 pass from noise)
#   pmap     map restart at sigma 30 from the prior, LR 0.2 and 0.5 (control: map without moments)
#   phyb     map restart at sigma 30 from the pmom result, LR 0.2 and 0.5
#   score    c2/c3 at the particle centre for prior, moments_d, moments_c, pmom results: local fit of delta from the
#            seed's prior delta carried by a CA Kabsch rotation (compare --offset-init); oracle-free selection score
# Then array2_summary.py <SYS> -> out/array2/<SYS>_summary.txt (RMSDs, scores, selection per arm).
# Usage: nohup bash run_array2.sh "3 4 5 6 7" > out/array2/run.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
TARGETS=(13FO 9I8V 8A8J)
declare -A DK=([13FO]=13543 [9I8V]=13358 [8A8J]=13465_RecF)
declare -A EMD=([13FO]=77048 [9I8V]=52744 [8A8J]=15231)
SEEDS=($(seq 401 420)); A=out/array; B=out/array2; mkdir -p $B/res
G=($1); NG=${#G[@]}
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
chain_of() { local f; for f in $3/$1_chain$2_g*.txt; do grep -qw "$4" <(tr , ' ' < $f) && awk '{print $2}' $f; done; }
mom() { echo "METHOD=moment SPACE=image DATA=out/real/${DK[$1]}_origins_mask_corr.npz DTAG=_${DK[$1]} M12=corr M3=corr LR=0.1"; }
mrun() {  # SYS seed lr tag init mapdir log
  MAP_FRAME=fit make run SYSTEM=$1 METHOD=map LR=$3 SEEDS=$2 MAP=$6/map_crop.mrc MAPREF=$6/docked.pdb MTAG=_dep \
      TAG=$4 SIGMA0=30 INIT="$5" > $7 2>&1; }

for S in "${TARGETS[@]}"; do
  for s in "${SEEDS[@]}"; do [ -f $A/${S}_dock_prior_s$s/map_crop.mrc ] || { echo "MISSING docked prior $S s$s"; exit 1; }; done
  # ---- pmom chain (one seed group per GPU)
  for g in $(seq 0 $((NG - 1))); do
    SS=$(for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do echo -n "${SEEDS[$i]},"; done); SS=${SS%,}
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}; D="DELTA=out/delta/$S.json DELTA_REF=out/sel/${S}_s{seed}.cif DELTA_FIT=10"
      init="out/sel/${S}_s{seed}.cif"; t=_p$g
      for sg in 30 15; do
        t=${t}_seq$sg
        make run SYSTEM=$S ORDER=3 $(mom $S) $D SEEDS=$SS SIGMA0=$sg TAG=$t INIT="$init" > $B/${S}_pmom$t.log 2>&1
        prev=moment3_imgd_${DK[$S]}_m3corr_lr0.1$t; init="out/$S/$prev/*/seed_{seed}/predictions/*_sample_0.cif"
      done
      echo "$SS $prev" > $B/${S}_chainp_g$g.txt ) &
  done
  wait; echo "== $S pmom done $(date)"
  # ---- map arms per seed
  for g in $(seq 0 $((NG - 1))); do
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}
      for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do
        s=${SEEDS[$i]}; P=$A/${S}_dock_prior_s$s; Q=$B/${S}_dock_pmom_s$s; m=$(pred out/$S/$(chain_of $S p $B $s) $s)
        [ -f $Q/dock.json ] || python -m moments.dock dock --map maps/emd_${EMD[$S]}.mrc --model $m --n-coarse 5000 --out $Q > $Q.log 2>&1
        python -m moments.dock crop --dir $Q > /dev/null 2>&1
        for lr in 0.2 0.5; do
          mrun $S $s $lr _pmap_s$s out/sel/${S}_s$s.cif $P $B/${S}_pmap${lr}_s$s.log
          mrun $S $s $lr _phybrid_s$s "$m" $Q $B/${S}_phyb${lr}_s$s.log
        done
      done ) &
  done
  wait; echo "== $S map arms done $(date)"
done

# ---- scoring: one (target, arm) job per GPU at a time
for S in "${TARGETS[@]}"; do for s in "${SEEDS[@]}"; do
  ln -sf $PWD/out/sel/${S}_s$s.cif $B/res/${S}_prior_s$s.cif
  for k in d c; do f=$(pred out/$S/$(chain_of $S $k $A $s) $s); [ -n "$f" ] && ln -sf $PWD/$f $B/res/${S}_moments${k}_s$s.cif; done
  f=$(pred out/$S/$(chain_of $S p $B $s) $s); [ -n "$f" ] && ln -sf $PWD/$f $B/res/${S}_pmom_s$s.cif
done; done
rm -rf $B/claim_*
work() { export CUDA_VISIBLE_DEVICES=$1
  for S in "${TARGETS[@]}"; do for arm in pmom momentsd prior momentsc; do
    mkdir $B/claim_${S}_$arm 2>/dev/null || continue
    python -u -m moments.real_data compare --data out/real/${DK[$S]}_origins_mask.npz --alpha-from out/real/${DK[$S]}_origins.npz \
      --system $S --dmin 4 --model $B/res/${S}_${arm}_s*.cif --fit-offset --offset-init out/delta/$S.json \
      --offset-ref "out/sel/${S}_s{seed}.cif" > $B/score_${S}_$arm.log 2>&1
  done; done; }
for g in "${G[@]}"; do work $g & done; wait
echo "== scoring done $(date)"
for S in "${TARGETS[@]}"; do python array2_summary.py $S; done
echo "== all done $(date)"
