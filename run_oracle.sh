#!/usr/bin/env bash
# The procedure on the simulated targets. Moments come from moments.image_data (the path the earlier oracle work used;
# moments.real_data stack is for RELION/EMPIAR stacks and does not read ASPIRE output correctly). image_data has no
# half-split, so each target is simulated twice with different seeds: stack A guides, stack B scores (sim_halves.py
# packs both into the file `compare` reads). The map stage uses the 5.0 A synthetic map, the analogue of a deposited
# map -- coarser than the ~3 A deposited maps of the real targets, which is worth stating.
# Usage: SNR=0.0625 N=100000 OFFSET_8K9Z_A=5,-4,3 nohup bash run_oracle.sh "0 1 2 3" 8AHU_A 8K9Z_A 8H1I_A > out/oracle/run.log 2>&1 &
set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=$1; shift; TARGETS=("$@"); SNR=${SNR:-0.0625}; N=${N:-100000}; O=out/oracle; mkdir -p $O out/sel out/delta
G0=$(echo $G | awk '{print $1}'); export CUDA_VISIBLE_DEVICES=$G0
for S in "${TARGETS[@]}"; do
  M=examples/synthetic_map_benchmark/synthetic_maps/5.0A/$S.map
  [ -f $M ] || { echo "MISSING $M"; continue; }
  off=$(eval echo \${OFFSET_$S:-})
  for H in a b; do                              # two independent stacks: a guides, b scores
    SIM=$O/$S; sd=0; [ $H = b ] && { SIM=${SIM}_b; sd=1; }
    [ -f $SIM/particles.star ] || python -m moments.simulate --system $S --snr $SNR --n $N --seed $sd --out $SIM \
        ${off:+--offset $off} > $O/${S}_sim_$H.log 2>&1 || { echo "== $S simulate $H failed"; continue 2; }
    [ -f $SIM/moments_N$N.npz ] || python -m moments.image_data stack --sim $SIM > $O/${S}_mom_$H.log 2>&1 \
        || { echo "== $S moments $H failed"; continue 2; }
  done
  python sim_halves.py $O/$S/moments_N$N.npz $O/${S}_b/moments_N$N.npz $O/$S/sim.json out/real/${S}_sim.npz \
      > $O/${S}_pack.log 2>&1 || { echo "== $S pack failed"; continue; }
  echo "== $S moments done $(date): $(tail -1 $O/${S}_pack.log)"
  if [ "$(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)" -lt 20 ]; then
    make run SYSTEM=$S METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 > $O/${S}_base.log 2>&1
    for s in $(seq 401 420); do f=$(ls out/$S/base_sel20/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
      [ -n "$f" ] && cp $f out/sel/${S}_s$s.cif; done
  fi
  echo "== $S priors: $(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)/20 $(date)"
  python -u -m moments.real_data compare --data out/real/${S}_sim.npz --system $S --dmin 4 \
      --model out/sel/${S}_s4*.cif --fit-offset --offset-radius 30 --offset-top 6 \
      --offset-json out/delta/$S.json > out/delta/${S}.log 2>&1
  echo "== $S deltas done (true offset ${off:-0,0,0}; x* and three seeds) $(date)"
  grep -E "^\s+(${S}_s40[1-3]\.cif|x\*)\s+\[" out/delta/${S}.log | \
      sed -E 's/^\s+(\S+).*\]\s+([0-9.]+)\s+([+-][0-9.]+) \/ ([+-][0-9.]+).*/   \1 |d| \2  c2 \3  c3 \4/'
  [ -f maps/$S.map.gz ] || gzip -c $M > maps/$S.map.gz
done
NIMG=$N bash run_proc.sh "$G" "${TARGETS[@]}"
