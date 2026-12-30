#!/usr/bin/env bash
# Does Protenix misassemble this target? Three unguided seeds per PDB id, then perm_rmsd and the per-chain
# breakdown. A candidate is interesting when the chains are folded (per-chain fold RMSD small) but placed wrongly
# (total RMSD large) -- that is the misassembly the moment score is meant to catch. Targets that come out right,
# or whose chains misfold, are dropped before any simulation or MSA work is spent on them.
#
# Usage: SMOKE=1 bash screen_unguided.sh "" 9ABC 9DEF     (no GPU: prints the plan and checks the inputs)
#        nohup bash screen_unguided.sh "0 1" 9ABC 9DEF > out/screen/run.log 2>&1 &
set -u
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
G=($1); shift; IDS=("$@"); NG=${#G[@]}; O=out/screen; SMOKE=${SMOKE:-0}; mkdir -p $O
run() { if [ $SMOKE = 1 ]; then echo "   would run: $*"; else "$@"; fi; }

for ID in "${IDS[@]}"; do
  echo "== $ID $(date)"
  # 1. structure and config (needs RCSB: run this part on a machine with access, or pre-fetch the cif)
  if [ ! -f examples/synthetic_map_benchmark/pdb_clean/$ID.pdb ]; then
    [ -f targets/$ID/$ID.cif ] || run bash -c "mkdir -p targets/$ID && wget -q -O targets/$ID/$ID.cif https://files.rcsb.org/download/$ID.cif"
    run python make_target.py $ID --keep-ligands --allow-gaps --merge-copies > $O/${ID}_target.log 2>&1 \
      || { echo "   make_target failed: see $O/${ID}_target.log"; continue; }
  fi
  grep -E "^entity|^x\*" $O/${ID}_target.log 2>/dev/null | cut -c1-120
  # 2. MSA (ColabFold; blocked on the A100 proxy, so run on a machine with access)
  if ! ls examples/synthetic_map_benchmark/msa/${ID}_minimal/**/*.a3m > /dev/null 2>&1; then
    run bash -c "MMSEQS_SERVICE_HOST_URL=https://api.colabfold.com LAYERNORM_TYPE=torch_layernorm protenix msa \
        --input examples/synthetic_map_benchmark/json_minimal/${ID}_minimal.json \
        --out_dir examples/synthetic_map_benchmark/msa --msa_server_mode colabfold" > $O/${ID}_msa.log 2>&1
    run python make_target.py $ID --keep-ligands --allow-gaps --merge-copies >> $O/${ID}_target.log 2>&1
  fi
  # 3. three unguided seeds
  run env CUDA_VISIBLE_DEVICES=${G[0]:-0} make run SYSTEM=$ID METHOD=base SEEDS=301,302,303 TAG=_screen \
      > $O/${ID}_base.log 2>&1
  for s in 301 302 303; do
    f=$(ls out/$ID/base_screen/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
    [ -n "$f" ] && run python perm_rmsd.py $ID $f
  done
  fs=$(ls out/$ID/base_screen/*/seed_30*/predictions/*_sample_0.cif 2>/dev/null)
  [ -n "$fs" ] && run python chain_breakdown.py $ID $fs
done
echo "== screen done $(date)"
