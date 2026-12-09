#!/usr/bin/env bash
# SiR (9C91), seeds 401-420: moment-only guidance, map-only guidance and the hybrid, as in experiments/full_pipeline.sh
# but on real images and the deposited map EMD-45359. Unguided samples + selection are already in out/sel/9C91_s*.cif.
#   moments : order 2 from scratch, then order 3 restarts at sigma 80, 30, 15 (each from the previous pass), corr loss
#   map only: each seed's unguided prediction docked into the map (moments.dock), map reward from scratch, LR 0.5,
#             MAP_FRAME=fit (frame initialized from the docked model, then refined against the map)
#   hybrid  : each seed's moment result docked into the map, map reward restarted from it at sigma 30, LR 0.5, MAP_FRAME=fit
# Usage: nohup bash run_hybrid_sir.sh "7 6 5 4 3" > hybrid.log 2>&1 &
set -u
G=($1); NG=${#G[@]}
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
SYS=9C91; D=out/real/12180_J72_stack_origins_mask76-96_corr.npz
SEEDS=($(seq 401 420)); H=out/hybrid; mkdir -p $H
[ -f maps/emd_45359.mrc ] || gunzip -c maps/emd_45359.map.gz > maps/emd_45359.mrc
MOM="METHOD=moment SPACE=image DATA=$D DTAG=_12180 M12=corr M3=corr LR=0.1"
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }

# ---- 1. moment chain: seeds split into one group per GPU (group tags keep the configs of parallel runs apart)
for g in $(seq 0 $((NG - 1))); do
  S=$(for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do echo -n "${SEEDS[$i]},"; done); S=${S%,}
  ( export CUDA_VISIBLE_DEVICES=${G[$g]}; t=_g$g
    make run SYSTEM=$SYS ORDER=2 $MOM SEEDS=$S TAG=$t > $H/mom2_g$g.log 2>&1
    prev=moment2_imgd_12180_lr0.1$t
    for s in 80 30 15; do
      t=${t}_seq$s
      make run SYSTEM=$SYS ORDER=3 $MOM SEEDS=$S SIGMA0=$s TAG=$t \
          INIT="out/$SYS/$prev/*/seed_{seed}/predictions/*_sample_0.cif" > $H/mom3${t}.log 2>&1
      prev=moment3_imgd_12180_m3corr_lr0.1$t
    done
    echo "$S $prev" > $H/chain_g$g.txt ) &
done
wait; echo "== moment chains done $(date)"

# ---- 2. per-seed docking (unguided prediction and moment result) and the two map arms; one worker per GPU
job() {  # seed gpu
  local s=$1 gpu=$2 g mom
  for f in $H/chain_g*.txt; do grep -qw "$s" <(tr , ' ' < $f) && mom=$(awk '{print $2}' $f); done
  export CUDA_VISIBLE_DEVICES=$gpu
  for kind in prior moment; do
    local m; [ $kind = prior ] && m=out/sel/${SYS}_s$s.cif || m=$(pred out/$SYS/$mom $s)
    [ -f $H/dock_${kind}_s$s/dock.json ] || python -m moments.dock dock --map maps/emd_45359.mrc --model $m --n-coarse 5000 \
        --out $H/dock_${kind}_s$s > $H/dock_${kind}_s$s.log 2>&1
    python -m moments.dock crop --dir $H/dock_${kind}_s$s > /dev/null 2>&1
  done
  MAP_FRAME=fit make run SYSTEM=$SYS METHOD=map LR=0.5 SEEDS=$s MAP=$H/dock_prior_s$s/map_crop.mrc \
      MAPREF=$H/dock_prior_s$s/docked.pdb MTAG=_dep TAG=_maponly_s$s > $H/maponly_s$s.log 2>&1
  MAP_FRAME=fit make run SYSTEM=$SYS METHOD=map LR=0.5 SEEDS=$s MAP=$H/dock_moment_s$s/map_crop.mrc \
      MAPREF=$H/dock_moment_s$s/docked.pdb MTAG=_dep TAG=_hybrid_s$s SIGMA0=30 \
      INIT="$(pred out/$SYS/$mom $s)" > $H/hybrid_s$s.log 2>&1
}
for g in $(seq 0 $((NG - 1))); do
  ( for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do job ${SEEDS[$i]} ${G[$g]}; done ) &
done
wait; echo "== map arms done $(date)"

# ---- 3. summary: RMSD to 9C91 per seed and arm
rmsd() { python decoys.py $SYS --pred $1 --angles 5 2>/dev/null | grep -oE 'after superposition [0-9.]+ A' | tail -1 | grep -oE '[0-9.]+'; }
{ printf "%-6s %10s %10s %10s %10s\n" seed unguided moments map_only hybrid
  for s in "${SEEDS[@]}"; do
    for f in $H/chain_g*.txt; do grep -qw "$s" <(tr , ' ' < $f) && mom=$(awk '{print $2}' $f); done
    u=$(rmsd out/sel/${SYS}_s$s.cif); m=$(rmsd $(pred out/$SYS/$mom $s))
    mo=$(rmsd $(pred out/$SYS/map_dep_lr0.5_maponly_s$s $s)); hy=$(rmsd $(pred out/$SYS/map_dep_lr0.5_hybrid_s$s $s))
    printf "%-6s %10s %10s %10s %10s\n" $s "${u:-nan}" "${m:-nan}" "${mo:-nan}" "${hy:-nan}"
  done; } | tee out/hybrid_sir_summary.txt
echo "== all done $(date)"