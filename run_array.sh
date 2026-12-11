#!/usr/bin/env bash
# Full method array on real images + deposited maps for the off-centre targets (generalizes run_hybrid_sir.sh).
# Seeds 401-420; unguided samples in out/sel/<SYS>_s<seed>.cif, per-seed particle centres in out/delta/<SYS>.json
# (fit_deltas.sh: global fit of delta on each seed's own unguided prediction, no oracle information).
#   phase 1 (per target)   moments_d : order 2 from scratch, order 3 restarts at sigma 80, 30, 15, corr loss, LR 0.1,
#                                      moments about COM + delta (delta from the json, refit every 10 calls, t <= 30)
#   phase 2 (per target)   per seed: dock the unguided prediction and the moments_d result into the deposited map, then
#                          map_only at LR 0.5 and 0.2 (from scratch, docked prior's frame, MAP_FRAME=fit) and
#                          hybrid at LR 0.2 (gentle) and 0.5 (restart from the moments_d result at sigma 30)
#   phase 3 (all targets)  ablation moments_c: the same chain about the centre of mass (no delta)
#   summary                out/array/<SYS>_summary.txt after each phase: CA/P RMSD to x* (perm_rmsd, chain
#                          permutations), prior c3 at delta (selection score; * = selected seed), final map losses
# Usage:   nohup bash run_array.sh "3 4 5 6 7" > out/array/run.log 2>&1 &
#          bash run_array.sh summary 13FO              (table from whatever has finished)
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
TARGETS=(13FO 9I8V 8A8J)
declare -A DK=([13FO]=13543 [9I8V]=13358 [8A8J]=13465_RecF)
declare -A EMD=([13FO]=77048 [9I8V]=52744 [8A8J]=15231)
SEEDS=($(seq 401 420)); A=out/array; mkdir -p $A
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
mom() { echo "METHOD=moment SPACE=image DATA=out/real/${DK[$1]}_origins_mask_corr.npz DTAG=_${DK[$1]} M12=corr M3=corr LR=0.1"; }
chain_of() { local f; for f in $A/$1_chain$2_g*.txt; do grep -qw "$3" <(tr , ' ' < $f) && awk '{print $2}' $f; done; }

summary() {  # SYS
  local S=$1 s
  rmsd() { [ -n "$1" ] && [ -f "$1" ] && python perm_rmsd.py $S "$1" 2>/dev/null | grep -oE ': [0-9.]+ A' | grep -oE '[0-9.]+'; }
  mloss() { [ -f "$1" ] && grep -oE 'map loss after rigid refinement [-0-9.e+]+' "$1" | tail -1 | awk '{print $NF}'; }
  c3() { grep -h -E "^\s+${S}_s$1\.cif\s+\[" out/delta/${S}_[0-4].log | head -1 | sed -E 's/.*\]\s+[0-9.]+\s+[+-][0-9.]+ \/ ([+-][0-9.]+).*/\1/'; }
  local best=$(for s in "${SEEDS[@]}"; do echo "$(c3 $s) $s"; done | sort -gr | head -1 | awk '{print $2}')
  { echo "$S: CA/P RMSD to x* (A); c3@d = prior's c3 at its fitted centre (* = selected); mloss = final map loss"
    printf "%-5s %7s %8s %9s %9s %10s %10s %9s %9s %10s %10s\n" seed c3@d unguided moments_d moments_c \
        map0.5 map0.2 hyb0.2 hyb0.5 mloss_m0.5 mloss_h0.2
    for s in "${SEEDS[@]}"; do
      local md=$(chain_of $S d $s) mc=$(chain_of $S c $s) v=()
      for f in out/sel/${S}_s$s.cif "$([ -n "$md" ] && pred out/$S/$md $s)" "$([ -n "$mc" ] && pred out/$S/$mc $s)" \
               "$(pred out/$S/map_dep_lr0.5_maponly_s$s $s)" "$(pred out/$S/map_dep_lr0.2_maponly_s$s $s)" \
               "$(pred out/$S/map_dep_lr0.2_hybrid_s$s $s)" "$(pred out/$S/map_dep_lr0.5_hybrid_s$s $s)"; do
        local r=$(rmsd "$f"); v+=("${r:-nan}"); done
      local l1=$(mloss $A/${S}_maponly0.5_s$s.log) l2=$(mloss $A/${S}_hybrid0.2_s$s.log)
      printf "%-5s %7s %8s %9s %9s %10s %10s %9s %9s %10s %10s\n" "$s$([ $s = "$best" ] && echo '*')" "$(c3 $s)" "${v[@]}" \
          "${l1:-nan}" "${l2:-nan}"
    done; } > $A/${S}_summary.txt
  cat $A/${S}_summary.txt
}
[ "${1:-}" = summary ] && { summary $2; exit 0; }

G=($1); NG=${#G[@]}
# ---- preflight: every input present before any GPU time is spent
miss=0
for S in "${TARGETS[@]}"; do
  for f in out/real/${DK[$S]}_origins_mask_corr.npz out/delta/$S.json maps/emd_${EMD[$S]}.map.gz \
           examples/synthetic_map_benchmark/pdb_clean/$S.pdb $(for s in "${SEEDS[@]}"; do echo out/sel/${S}_s$s.cif; done); do
    [ -f $f ] || { echo "MISSING $f"; miss=1; }; done
done
[ $miss = 1 ] && { echo "== preflight failed"; exit 1; }
for S in "${TARGETS[@]}"; do m=maps/emd_${EMD[$S]}; [ -f $m.mrc ] || gunzip -c $m.map.gz > $m.mrc; done

chain() {  # SYS d|c   (moment chain over all seeds, one seed group per GPU)
  local S=$1 k=$2 g
  for g in $(seq 0 $((NG - 1))); do
    local SS=$(for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do echo -n "${SEEDS[$i]},"; done); SS=${SS%,}
    ( export CUDA_VISIBLE_DEVICES=${G[$g]}; t=_$k$g
      D=""; [ $k = d ] && D="DELTA=out/delta/$S.json DELTA_REF=out/sel/${S}_s{seed}.cif DELTA_FIT=10"
      make run SYSTEM=$S ORDER=2 $(mom $S) $D SEEDS=$SS TAG=$t > $A/${S}_mom2$t.log 2>&1
      prev=moment2_imgd_${DK[$S]}_lr0.1$t
      for s in 80 30 15; do
        t=${t}_seq$s
        make run SYSTEM=$S ORDER=3 $(mom $S) $D SEEDS=$SS SIGMA0=$s TAG=$t \
            INIT="out/$S/$prev/*/seed_{seed}/predictions/*_sample_0.cif" > $A/${S}_mom3$t.log 2>&1
        prev=moment3_imgd_${DK[$S]}_m3corr_lr0.1$t
      done
      echo "$SS $prev" > $A/${S}_chain${k}_g$g.txt ) &
  done
  wait; echo "== $S moments_$k done $(date)"
}

maparms() {  # SYS seed gpu
  local S=$1 s=$2 M=maps/emd_${EMD[$1]}.mrc md=$(chain_of $1 d $2) kind m
  export CUDA_VISIBLE_DEVICES=$3
  for kind in prior moment; do
    [ $kind = prior ] && m=out/sel/${S}_s$s.cif || m=$(pred out/$S/$md $s)
    [ -f $A/${S}_dock_${kind}_s$s/dock.json ] || python -m moments.dock dock --map $M --model $m --n-coarse 5000 \
        --out $A/${S}_dock_${kind}_s$s > $A/${S}_dock_${kind}_s$s.log 2>&1
    python -m moments.dock crop --dir $A/${S}_dock_${kind}_s$s > /dev/null 2>&1
  done
  local P=$A/${S}_dock_prior_s$s Q=$A/${S}_dock_moment_s$s lr
  for lr in 0.5 0.2; do
    MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=$lr SEEDS=$s MAP=$P/map_crop.mrc MAPREF=$P/docked.pdb MTAG=_dep \
        TAG=_maponly_s$s > $A/${S}_maponly${lr}_s$s.log 2>&1
  done
  for lr in 0.2 0.5; do
    MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=$lr SEEDS=$s MAP=$Q/map_crop.mrc MAPREF=$Q/docked.pdb MTAG=_dep \
        TAG=_hybrid_s$s SIGMA0=30 INIT="$(pred out/$S/$md $s)" > $A/${S}_hybrid${lr}_s$s.log 2>&1
  done
}

for S in "${TARGETS[@]}"; do
  chain $S d; summary $S > /dev/null
  for g in $(seq 0 $((NG - 1))); do
    ( for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do maparms $S ${SEEDS[$i]} ${G[$g]}; done ) &
  done
  wait; echo "== $S map arms done $(date)"; summary $S
done
for S in "${TARGETS[@]}"; do chain $S c; summary $S; done
echo "== all done $(date)"
