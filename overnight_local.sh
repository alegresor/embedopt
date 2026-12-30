#!/usr/bin/env bash
# Overnight, on the local server: build each candidate target, fetch its MSA, and screen it with three unguided
# seeds. Everything a candidate needs before it can be simulated, plus the one measurement that decides whether it
# is worth simulating at all -- does Protenix fold the chains but misassemble them?
#
# Each target is independent: a failure is logged and the script moves on, so one bad entry cannot cost the night.
# Steps already done are skipped, so it can be restarted.
#
# Usage: nohup bash overnight_local.sh 23VW 34PX 10WE > out/screen/overnight.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
IDS=("$@"); B=examples/synthetic_map_benchmark; O=out/screen; mkdir -p $O targets
GPU=${GPU:-0}; SEEDS=${SEEDS:-301,302,303}

for ID in "${IDS[@]}"; do
  echo; echo "=========== $ID  $(date)"
  # 1. structure
  if [ ! -f targets/$ID/$ID.cif ]; then
    mkdir -p targets/$ID
    wget -q -O targets/$ID/$ID.cif https://files.rcsb.org/download/$ID.cif \
      || { echo "== $ID FAILED: no cif from RCSB"; continue; }
  fi
  # 2. target build (before the MSA: it reports the entities and catches unbuildable entries early)
  python make_target.py $ID --keep-ligands --allow-gaps --merge-copies > $O/${ID}_target.log 2>&1
  if grep -q "non-standard residue in modeled range" $O/${ID}_target.log; then
    echo "== $ID SKIPPED: a modified residue has no parent mapping (see $O/${ID}_target.log)"
    grep -m1 "non-standard residue" $O/${ID}_target.log | cut -c1-100; continue
  fi
  grep -E "^entity|^x\*|tokens =" $O/${ID}_target.log | cut -c1-140
  # 3. MSA, then rebuild so the config picks it up
  if [ "$(find $B/msa/${ID}_minimal -name '*.a3m' 2>/dev/null | wc -l)" = 0 ]; then
    echo "   MSA search $(date +%H:%M)"
    MMSEQS_SERVICE_HOST_URL=https://api.colabfold.com protenix msa --input $B/json_minimal/${ID}_minimal.json \
        --out_dir $B/msa --msa_server_mode colabfold > $O/${ID}_msa.log 2>&1
    fb=$(grep -c "using the sequence itself as MSA" $O/${ID}_msa.log)
    [ "$fb" = 0 ] || { echo "== $ID FAILED: MSA server fell back on $fb sequence(s)"; continue; }
  fi
  echo "   MSA: $(find $B/msa/${ID}_minimal -name '*.a3m' 2>/dev/null | wc -l) a3m files"
  python make_target.py $ID --keep-ligands --allow-gaps --merge-copies > $O/${ID}_target.log 2>&1
  grep -qE "wrote ${ID}_minimal.json" $O/${ID}_target.log \
    || { echo "== $ID FAILED: config not written (see $O/${ID}_target.log)"; grep -m2 "no MSA\|Error" $O/${ID}_target.log; continue; }
  # 4. three unguided seeds, one at a time so an out-of-memory on this 16 GB card costs one seed, not the target
  for s in $(echo $SEEDS | tr , ' '); do
    [ -n "$(ls out/$ID/base_screen/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null)" ] && continue
    CUDA_VISIBLE_DEVICES=$GPU make run SYSTEM=$ID METHOD=base SEEDS=$s TAG=_screen > $O/${ID}_base_s$s.log 2>&1 \
      || echo "   seed $s failed (see $O/${ID}_base_s$s.log)"
  done
  n=$(ls out/$ID/base_screen/*/seed_30*/predictions/*_sample_0.cif 2>/dev/null | wc -l)
  echo "== $ID seeds: $n/3 $(date)"
  [ "$n" = 0 ] && { echo "   nothing to score; check $O/${ID}_base_s*.log for out-of-memory"; continue; }
  # 5. is it misassembled? total RMSD against the per-chain fold/placement split
  for f in $(ls out/$ID/base_screen/*/seed_30*/predictions/*_sample_0.cif 2>/dev/null); do
    python perm_rmsd.py $ID $f 2>&1 | cut -c1-140; done
  python chain_breakdown.py $ID $(ls out/$ID/base_screen/*/seed_30*/predictions/*_sample_0.cif) 2>&1 | cut -c1-160
done
echo; echo "=========== overnight screen done $(date)"