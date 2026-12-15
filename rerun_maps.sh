#!/usr/bin/env bash
# Redo every missing pmap / mhyb map run of run_proc.sh (crashed on RNA-first targets before the map_entry fix), after
# run_proc.sh has finished, spread over the given GPUs; then rebuild the summaries.
# Usage: nohup bash rerun_maps.sh "2 3 4 5 6 7" 13FN 13FO 9I8V 8A8J > out/proc/rerun.log 2>&1 &
set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=($1); shift; TARGETS=("$@"); P=out/proc
until grep -q "== all done" $P/run.log; do sleep 300; done; echo "== run_proc finished, starting $(date)"
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
chain_of() { local f; for f in $P/$1_chainh_g*.txt; do grep -qw "$2" <(tr , ' ' < $f) && awk '{print $2}' $f; done; }
J=$P/rerun_jobs.txt; : > $J
for S in "${TARGETS[@]}"; do for s in $(seq 401 420); do
  [ -n "$(pred out/$S/map_dep_lr0.2_pmap_s$s $s)" ] || echo "$S pmap $s" >> $J
  [ -n "$(pred out/$S/map_dep_lr0.2_mhybrid_s$s $s)" ] || echo "$S mhybrid $s" >> $J; done; done
echo "== $(wc -l < $J) map runs to redo"; rm -rf $P/rclaim_*
work() { export CUDA_VISIBLE_DEVICES=$1; local S a s n=0
  while read S a s; do n=$((n + 1)); mkdir $P/rclaim_$n 2>/dev/null || continue
    if [ $a = pmap ]; then D=$P/${S}_dock_prior_s$s; I=out/sel/${S}_s$s.cif; L=$P/${S}_pmap0.2_s$s.log
    else D=$P/${S}_dock_msh_s$s; I=$(pred out/$S/$(chain_of $S $s) $s); L=$P/${S}_mhyb0.2_s$s.log; fi
    rm -rf out/$S/map_dep_lr0.2_${a}_s$s
    MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=0.2 SEEDS=$s MAP=$D/map_crop.mrc MAPREF=$D/docked.pdb MTAG=_dep \
        TAG=_${a}_s$s SIGMA0=30 INIT="$I" > $L 2>&1 < /dev/null
  done < $J; }
for g in "${G[@]}"; do work $g & done; wait
echo "== reruns done $(date)"
for S in "${TARGETS[@]}"; do python proc_summary.py $S; done
echo "== all done $(date)"
