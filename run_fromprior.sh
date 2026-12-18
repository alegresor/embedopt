#!/usr/bin/env bash
# Does the order-2 pass from noise cause the lost basins? The procedure's moment chain is order 2 from noise then
# order-3 restarts at sigma 80/30/15; this arm (fp) keeps the order-3 restarts but starts from each seed's own
# unguided prior, so a correct prior can only be lost by the order-3 passes. Same half-0 data, same delta, LR 0.1.
# Then the map restart at sigma 45 from each fp result, so the arm is comparable with the hybrid.
# Usage: nohup bash run_fromprior.sh "0 1 2 3" 8H1I_A 13FO > out/fp/run.log 2>&1 &
set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=($1); shift; TARGETS=("$@"); NG=${#G[@]}; P=out/proc; W=out/fp; mkdir -p $W
SEEDS=($(seq 401 420)); NIMG=${NIMG:-100000}
declare -A DK=([13FN]=13544 [13FO]=13543 [9I8V]=13358 [8A8J]=13465_RecF \
               [8AHU_A]=8AHU_A_sim [8K9Z_A]=8K9Z_A_sim [8H1I_A]=8H1I_A_sim)
declare -A SIMT=([8AHU_A]=1 [8K9Z_A]=1 [8H1I_A]=1)
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
chain_of() { local f; for f in $W/$1_chainf_g*.txt; do grep -qw "$2" <(tr , ' ' < $f) && awk '{print $2}' $f; done; }
for S in "${TARGETS[@]}"; do
  if [ -n "${SIMT[$S]:-}" ]; then H0=out/oracle/$S/moments_N$NIMG.npz; DT=_${S}_simh0
  else H0=out/real/${DK[$S]}_origins_mask_h0_corr.npz; DT=_${DK[$S]}h0; fi
  [ -f $H0 ] || { echo "== $S: no guidance data $H0"; continue; }
  for g in $(seq 0 $((NG - 1))); do
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}
      SS=$(for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do echo -n "${SEEDS[$i]},"; done); SS=${SS%,}
      E="METHOD=moment SPACE=image DATA=$H0 DTAG=$DT M12=corr M3=corr LR=0.1 DELTA=out/delta/$S.json DELTA_REF=out/sel/${S}_s{seed}.cif DELTA_FIT=10"
      init="out/sel/${S}_s{seed}.cif"; t=_f$g
      for sg in 80 30 15; do t=${t}_seq$sg
        make run SYSTEM=$S ORDER=3 $E SEEDS=$SS SIGMA0=$sg TAG=$t INIT="$init" > $W/${S}_fp$t.log 2>&1
        prev=moment3_imgd${DT}_m3corr_lr0.1$t; init="out/$S/$prev/*/seed_{seed}/predictions/*_sample_0.cif"; done
      echo "$SS $prev" > $W/${S}_chainf_g$g.txt ) &
  done; wait; echo "== $S fp chain done $(date)"
  for g in $(seq 0 $((NG - 1))); do
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}
      for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do s=${SEEDS[$i]}; m=$(pred out/$S/$(chain_of $S $s) $s)
        [ -n "$m" ] || continue
        D=$W/${S}_dock_fp_s$s
        [ -f $D/dock.json ] || python -m moments.dock dock --map maps/$S.mrc --model $m --n-coarse 5000 --out $D > $D.log 2>&1
        python -m moments.dock crop --dir $D > /dev/null 2>&1
        MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=0.2 SEEDS=$s MAP=$D/map_crop.mrc MAPREF=$D/docked.pdb \
            MTAG=_dep TAG=_fphyb_s$s SIGMA0=45 INIT="$m" > $W/${S}_fphyb_s$s.log 2>&1
      done ) &
  done; wait; echo "== $S fp map arm done $(date)"
  for s in "${SEEDS[@]}"; do f=$(pred out/$S/$(chain_of $S $s) $s)
    echo -n "   s$s prior $(python perm_rmsd.py $S out/sel/${S}_s$s.cif | grep -oE ': [0-9.]+ A' | grep -oE '[0-9.]+')"
    echo -n "  fp $([ -n "$f" ] && python perm_rmsd.py $S $f | grep -oE ': [0-9.]+ A' | grep -oE '[0-9.]+' || echo nan)"
    g=$(pred out/$S/map_dep_lr0.2_fphyb_s$s $s)
    echo "  fphyb $([ -n "$g" ] && python perm_rmsd.py $S $g | grep -oE ': [0-9.]+ A' | grep -oE '[0-9.]+' || echo nan)"; done
done
echo "== all done $(date)"
