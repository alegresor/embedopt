#!/usr/bin/env bash
# The same procedure on the simulated targets: simulate particles (optionally off-centre by a known delta), build the
# moment files through the real-data path (so the half-split is identical), 20 unguided priors, fit delta, then
# run_proc.sh. The map stage uses the 5.0 A synthetic map, the analogue of a deposited map (the exact truth.mrc would
# be an oracle); note it is coarser than the ~3 A deposited maps of the real targets.
# Usage: SNR=0.0625 N=100000 OFFSET_8K9Z_A=5,-4,3 nohup bash run_oracle.sh "0 1 2 3" 8AHU_A 8K9Z_A 8H1I_A > out/oracle/run.log 2>&1 &
set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=$1; shift; TARGETS=("$@"); SNR=${SNR:-0.0625}; N=${N:-100000}; O=out/oracle; mkdir -p $O
G0=$(echo $G | awk '{print $1}')
for S in "${TARGETS[@]}"; do
  SIM=$O/$S; M=examples/synthetic_map_benchmark/synthetic_maps/5.0A/$S.map
  [ -f $M ] || { echo "MISSING $M"; continue; }
  off=$(eval echo \${OFFSET_$S:-})
  # 1. simulate (a known delta when OFFSET_<SYS> is set: the one centre we can check against the truth)
  [ -f $SIM/particles.star ] || CUDA_VISIBLE_DEVICES=$G0 python -m moments.simulate --system $S --snr $SNR --n $N \
      --out $SIM ${off:+--offset $off} > $O/${S}_sim.log 2>&1 || { echo "== $S simulate failed"; continue; }
  # 2. moments through the real-data path: no origins to centre on, mask from the particle radius as for real data
  R=$(python -c "import json;m=json.load(open('$SIM/sim.json'));print(int(m['particle_radius']))")
  D=out/real/${S}_sim
  [ -f ${D}_origins.npz ] || CUDA_VISIBLE_DEVICES=$G0 python -m moments.real_data stack --star $SIM/particles.star \
      --root $SIM --system $S --center none --out ${D}_origins.npz > $O/${S}_stack.log 2>&1
  [ -f ${D}_origins_mask.npz ] || CUDA_VISIBLE_DEVICES=$G0 python -m moments.real_data stack --star $SIM/particles.star \
      --root $SIM --system $S --center none --mask $((R + 5)) $((R + 25)) --out ${D}_origins_mask.npz >> $O/${S}_stack.log 2>&1
  for H in "" "--use-half 0"; do
    CUDA_VISIBLE_DEVICES=$G0 python -m moments.real_data export --data ${D}_origins_mask.npz \
        --alpha-from ${D}_origins.npz --system $S --dmin 4 $H >> $O/${S}_stack.log 2>&1
  done
  # 3. priors
  if [ "$(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)" -lt 20 ]; then
    CUDA_VISIBLE_DEVICES=$G0 make run SYSTEM=$S METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 > $O/${S}_base.log 2>&1
    for s in $(seq 401 420); do f=$(ls out/$S/base_sel20/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
      [ -n "$f" ] && cp $f out/sel/${S}_s$s.cif; done
  fi
  echo "== $S priors: $(ls out/sel/${S}_s4*.cif 2>/dev/null | wc -l)/20 $(date)"
  for s in $(seq 401 420); do python perm_rmsd.py $S out/sel/${S}_s$s.cif; done
  # 4. particle centres (true delta known: OFFSET_<SYS>, or zero)
  CUDA_VISIBLE_DEVICES=$G0 python -u -m moments.real_data compare --data ${D}_origins_mask.npz \
      --alpha-from ${D}_origins.npz --system $S --dmin 4 --model out/sel/${S}_s4*.cif --fit-offset \
      --offset-radius 30 --offset-top 6 --offset-json out/delta/$S.json > out/delta/${S}.log 2>&1
  echo "== $S deltas done (true offset: ${off:-0,0,0}) $(date)"
  grep -E "^\s+(${S}_s4[0-9]{2}\.cif|x\*)\s+\[" out/delta/${S}.log | \
      sed -E 's/^\s+(\S+).*\]\s+([0-9.]+)\s+([+-][0-9.]+) \/ ([+-][0-9.]+).*/\1 |d| \2  c3 \4/' | head -5
  # 5. the map stage needs maps/<SYS>.map.gz, as for the real targets
  [ -f maps/$S.map.gz ] || gzip -c $M > maps/$S.map.gz
done
bash run_proc.sh "$G" "${TARGETS[@]}"
