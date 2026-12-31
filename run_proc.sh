#!/usr/bin/env bash
# The procedure, end to end, no oracle information (x* only for the RMSD columns of the summary):
#   1. unguided priors (out/sel/<SYS>_s401-420.cif) with fitted particle centres (out/delta/<SYS>.json)
#   2. msh: moments from scratch with delta, on HALF 0 of the particles (order 2, order 3 restarts at sigma 80/30/15)
#   3. scores on the held-out HALF 1: c3 at the particle centre (local delta fit) for the priors and the msh results
#   4. map restart at sigma 30, LR 0.2 on the deposited map maps/<SYS>.map.gz, from every prior (pmap) and every msh
#      result (mhyb); final structure: of {pmap from the best-scored prior, mhyb from the best-scored msh result},
#      the one with the lower final map loss (proc_summary.py)
# Usage: nohup bash run_proc.sh "3 4 5 6 7" 13FN 13FO 9I8V 8A8J > out/proc/run.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
declare -A DK=([13FN]=13544 [13FO]=13543 [9I8V]=13358 [8A8J]=13465_RecF [8A93]=13465_RecFR \
               [8AHU_A]=8AHU_A_sim [8K9Z_A]=8K9Z_A_sim [8H1I_A]=8H1I_A_sim [23VW]=23VW_sim)   # simulated targets
G=($1); NG=${#G[@]}; shift; TARGETS=("$@")
SEEDS=($(seq 401 420)); P=out/proc; mkdir -p $P/res
NIMG=${NIMG:-100000}
MAP_SIGMA=${MAP_SIGMA:-45}   # map-restart sigma; 45 beats 30 on 8A8J (a rigid DNA duplex has to reorient)
                             # and is within the seed spread on 13FN, 13FO, 9I8V
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
chain_of() { local f; for f in $P/$1_chainh_g*.txt; do grep -qw "$2" <(tr , ' ' < $f) && awk '{print $2}' $f; done; }
declare -A SIMT=([8AHU_A]=1 [8K9Z_A]=1 [8H1I_A]=1 [23VW]=1)      # simulated: one packed file, no alpha (already debiased)
data() { if [ -n "${SIMT[$1]:-}" ]; then echo "--data out/real/$1_sim.npz --system $1 --dmin 4"
         else echo "--data out/real/${DK[$1]}_origins_mask.npz --alpha-from out/real/${DK[$1]}_origins.npz --system $1 --dmin 4"; fi; }
guide_data() { if [ -n "${SIMT[$1]:-}" ]; then echo out/oracle/$1/moments_N$NIMG.npz   # half 0: the guidance stack
               else echo out/real/${DK[$1]}_origins_mask_h0_corr.npz; fi; }
group() { local g=$1 i s=""; for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do s="$s${SEEDS[$i]},"; done; echo ${s%,}; }

miss=0
for S in "${TARGETS[@]}"; do
  pf="out/real/${DK[$S]}_origins_mask.npz out/real/${DK[$S]}_origins.npz"
  [ -n "${SIMT[$S]:-}" ] && pf="out/real/${S}_sim.npz out/oracle/$S/moments_N$NIMG.npz"
  for f in $pf out/delta/$S.json maps/$S.map.gz \
           examples/synthetic_map_benchmark/pdb_clean/$S.pdb $(for s in "${SEEDS[@]}"; do echo out/sel/${S}_s$s.cif; done); do
    [ -e $f ] || { echo "MISSING $f"; miss=1; }; done; done
[ $miss = 1 ] && { echo "== preflight failed"; exit 1; }

for S in "${TARGETS[@]}"; do
  M=maps/$S.mrc; [ -f $M ] || gunzip -c maps/$S.map.gz > $M
  H0=$(guide_data $S)
  if [ -z "${SIMT[$S]:-}" ] && [ ! -f $H0 ]; then
    CUDA_VISIBLE_DEVICES=${G[0]} python -m moments.real_data export $(data $S) --use-half 0 --out $H0 > $P/${S}_export_h0.log 2>&1 \
      || { echo "== $S export failed"; continue; }
  fi
  [ -f $H0 ] || { echo "== $S: missing guidance data $H0"; continue; }
  # ---- 2. msh chain (half 0)
  for g in $(seq 0 $((NG - 1))); do
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}; SS=$(group $g); t=_h$g
      E="METHOD=moment SPACE=image DATA=$H0 DTAG=_${DK[$S]}h0 M12=corr M3=corr LR=0.1 DELTA=out/delta/$S.json DELTA_REF=out/sel/${S}_s{seed}.cif DELTA_FIT=10"
      make run SYSTEM=$S ORDER=2 $E SEEDS=$SS TAG=$t > $P/${S}_msh2$t.log 2>&1
      prev=moment2_imgd_${DK[$S]}h0_lr0.1$t
      for sg in 80 30 15; do t=${t}_seq$sg
        make run SYSTEM=$S ORDER=3 $E SEEDS=$SS SIGMA0=$sg TAG=$t INIT="out/$S/$prev/*/seed_{seed}/predictions/*_sample_0.cif" > $P/${S}_msh3$t.log 2>&1
        prev=moment3_imgd_${DK[$S]}h0_m3corr_lr0.1$t; done
      echo "$SS $prev" > $P/${S}_chainh_g$g.txt ) &
  done; wait; echo "== $S msh done $(date)"
  # ---- 4. map arms per seed (pmap reused from run_array2 where it exists)
  for g in $(seq 0 $((NG - 1))); do
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}
      for s in $(group $g | tr , ' '); do
        m=$(pred out/$S/$(chain_of $S $s) $s)
        for kind in prior msh; do D=$P/${S}_dock_${kind}_s$s; x=out/sel/${S}_s$s.cif; [ $kind = msh ] && x=$m
          [ $kind = prior ] && [ -f out/array/${S}_dock_prior_s$s/map_crop.mrc ] && { ln -sfn $PWD/out/array/${S}_dock_prior_s$s $D; continue; }
          [ -f $D/dock.json ] || python -m moments.dock dock --map $M --model $x --n-coarse 5000 --out $D > $D.log 2>&1
          python -m moments.dock crop --dir $D > /dev/null 2>&1; done
        [ -n "$(pred out/$S/map_dep_lr0.2_pmap_s$s $s)" ] || MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=0.2 SEEDS=$s \
            MAP=$P/${S}_dock_prior_s$s/map_crop.mrc MAPREF=$P/${S}_dock_prior_s$s/docked.pdb MTAG=_dep TAG=_pmap_s$s SIGMA0=$MAP_SIGMA \
            INIT=out/sel/${S}_s$s.cif > $P/${S}_pmap0.2_s$s.log 2>&1
        MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=0.2 SEEDS=$s MAP=$P/${S}_dock_msh_s$s/map_crop.mrc \
            MAPREF=$P/${S}_dock_msh_s$s/docked.pdb MTAG=_dep TAG=_mhybrid_s$s SIGMA0=$MAP_SIGMA INIT="$m" > $P/${S}_mhyb0.2_s$s.log 2>&1
      done ) &
  done; wait; echo "== $S map arms done $(date)"
done

# ---- 3. held-out scores (half 1), one (target, arm) job per GPU at a time
for S in "${TARGETS[@]}"; do for s in "${SEEDS[@]}"; do
  ln -sf $PWD/out/sel/${S}_s$s.cif $P/res/${S}_prior_s$s.cif
  f=$(pred out/$S/$(chain_of $S $s) $s); [ -n "$f" ] && ln -sf $PWD/$f $P/res/${S}_msh_s$s.cif; done; done
rm -rf $P/claim_*
work() { export CUDA_VISIBLE_DEVICES=$1; local S arm
  for S in "${TARGETS[@]}"; do for arm in msh prior; do mkdir $P/claim_${S}_$arm 2>/dev/null || continue
    python -u -m moments.real_data compare $(data $S) --eval-half 1 --model $P/res/${S}_${arm}_s*.cif --fit-offset \
      --offset-init out/delta/$S.json --offset-ref "out/sel/${S}_s{seed}.cif" > $P/score_${S}_$arm.log 2>&1; done; done; }
for g in "${G[@]}"; do work $g & done; wait
echo "== scoring done $(date)"
for S in "${TARGETS[@]}"; do python proc_summary.py $S; done
echo "== all done $(date)"
