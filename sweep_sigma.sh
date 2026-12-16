#!/usr/bin/env bash
# Map-restart sigma sweep on one target: the procedure's map stage (LR 0.2, from the msh result of run_proc.sh and from
# the unguided prior) re-run at each sigma, everything else unchanged. Dockings are reused from out/proc.
# Choose sigma by the oracle-free signals (held-out c3 is unchanged by this stage, so: final map loss), and accept it
# only if no other target gets worse at it; RMSD columns are for evaluation after the choice.
# Usage: nohup bash sweep_sigma.sh 8A8J "0 1 2 3" 45 60 > out/sweep/8A8J.log 2>&1 &
set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
S=$1; G=($2); shift 2; SIGMAS=("$@"); NG=${#G[@]}; P=out/proc; W=out/sweep; mkdir -p $W
SEEDS=($(seq 401 420))
pred() { ls $1/*/seed_$2/predictions/*_sample_0.cif 2>/dev/null | head -1; }
chain_of() { local f; for f in $P/${S}_chainh_g*.txt; do grep -qw "$1" <(tr , ' ' < $f) && awk '{print $2}' $f; done; }
for s in "${SEEDS[@]}"; do [ -f $P/${S}_dock_msh_s$s/map_crop.mrc ] || { echo "MISSING dock $S s$s: run run_proc.sh first"; exit 1; }; done
for g in $(seq 0 $((NG - 1))); do
  ( export CUDA_VISIBLE_DEVICES=${G[$g]}
    for i in $(seq $g $NG $((${#SEEDS[@]} - 1))); do s=${SEEDS[$i]}; m=$(pred out/$S/$(chain_of $s) $s)
      for sg in "${SIGMAS[@]}"; do
        [ -n "$(pred out/$S/map_dep_lr0.2_mhyb${sg}_s$s $s)" ] || MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=0.2 \
            SEEDS=$s MAP=$P/${S}_dock_msh_s$s/map_crop.mrc MAPREF=$P/${S}_dock_msh_s$s/docked.pdb MTAG=_dep \
            TAG=_mhyb${sg}_s$s SIGMA0=$sg INIT="$m" > $W/${S}_mhyb${sg}_s$s.log 2>&1
        [ -n "$(pred out/$S/map_dep_lr0.2_pmap${sg}_s$s $s)" ] || MAP_FRAME=fit make run SYSTEM=$S METHOD=map LR=0.2 \
            SEEDS=$s MAP=$P/${S}_dock_prior_s$s/map_crop.mrc MAPREF=$P/${S}_dock_prior_s$s/docked.pdb MTAG=_dep \
            TAG=_pmap${sg}_s$s SIGMA0=$sg INIT=out/sel/${S}_s$s.cif > $W/${S}_pmap${sg}_s$s.log 2>&1
      done; done ) &
done; wait
echo "== $S sweep done $(date)"
python sweep_summary.py $S "${SIGMAS[@]}"
