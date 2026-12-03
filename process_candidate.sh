#!/usr/bin/env bash
# One candidate end to end, deleting the raw particles once the moment files exist:
#   download particle stack + STAR -> stack (unmasked, masked) -> export reward data -> delete raw -> prior screen.
# Usage: bash process_candidate.sh <EMPIAR> <PDB> <STAR path inside the entry> <stack dir inside the entry> [GPU]
#   e.g. bash process_candidate.sh 12180 9C91 data/J72_stack.star data 3
# Keeps out/real/<EMPIAR>_*.npz (~1-2 GB) and the prior screen; the raw stack (often 50-700 GB) is removed.
set -euo pipefail
E=$1; ID=$2; STARREL=$3; STACKREL=$4; GPU=${5:-3}
RAW=scratch/$E; mkdir -p $RAW targets/$ID out/real
export LAYERNORM_TYPE=torch_layernorm CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
B=examples/synthetic_map_benchmark

# 1. reference model (with cofactors; unmodeled loops allowed) and its radius -> mask
[ -f targets/$ID/$ID.cif ] || wget -q -O targets/$ID/$ID.cif https://files.rcsb.org/download/$ID.cif
python make_target.py $ID --keep-ligands --allow-gaps | tail -4
RP=$(python -c "import numpy as np,biotite.structure.io as b; import biotite.structure as bs; x=b.load_structure('$B/pdb_clean/$ID.pdb'); x=x[0] if isinstance(x,bs.AtomArrayStack) else x; c=x.coord; print(int(np.ceil(np.linalg.norm(c-c.mean(0),axis=1).max())))")
R0=$((RP + 5)); R1=$((RP + 25)); echo "particle radius $RP A -> mask $R0-$R1 A"

# 2. particles: STAR first (small), then the stack directory (resumable, retried)
until rsync -av --partial rsync://empiar.pdbj.org/empiar/archive/$E/$STARREL $RAW/; do sleep 30; done
until rsync -av --partial --append-verify --include='*/' --include='*.mrcs' --include='*.mrc' --exclude='*' \
      rsync://empiar.pdbj.org/empiar/archive/$E/$STACKREL/ $RAW/; do sleep 30; done
S=$RAW/$(basename $STARREL); du -sh $RAW

# 3. moments (the box must exceed the mask: stack prints the box size)
python -m moments.real_data stack --star $S --root $RAW --system $ID --center origins --out out/real/${E}_origins.npz
python -m moments.real_data stack --star $S --root $RAW --system $ID --center origins --mask $R0 $R1 \
       --out out/real/${E}_origins_mask.npz
python -m moments.real_data export --data out/real/${E}_origins_mask.npz --alpha-from out/real/${E}_origins.npz \
       --system $ID --dmin 4
python -m moments.real_data export --data out/real/${E}_origins_mask.npz --alpha-from out/real/${E}_origins.npz \
       --system $ID --dmin 4 --use-half 0

# 4. delete the raw particles once all four moment files exist
for f in out/real/${E}_origins.npz out/real/${E}_origins_mask.npz out/real/${E}_origins_mask_corr.npz \
         out/real/${E}_origins_mask_corr_h0.npz; do [ -s $f ] || { echo "missing $f: raw data kept"; exit 1; }; done
rm -rf $RAW; echo "deleted $RAW"

# 5. prior screen: MSA (capped), 3 unguided seeds, confidence and RMSD to the deposited model
LAYERNORM_TYPE=torch_layernorm protenix msa --input $B/json_minimal/${ID}_minimal.json --out_dir $B/msa --msa_server_mode protenix
for f in $B/msa/${ID}_minimal/msa/*/*.a3m; do [ -f $f.full ] || cp $f $f.full; awk '/^>/{n++} n<=2048' $f.full > $f; done
python make_target.py $ID --keep-ligands --allow-gaps | tail -2
for s in 201 202 203; do make run SYSTEM=$ID METHOD=base SEEDS=$s TAG=_s$s > out/${ID}_base_s$s.log 2>&1; done
{ for s in 201 202 203; do
    P=$(ls out/$ID/base_s$s/*/seed_$s/predictions/*_sample_0.cif)
    C=$(ls out/$ID/base_s$s/*/seed_$s/predictions/*summary_confidence*.json)
    echo "== $ID seed $s: $(python -c "import json; d=json.load(open('$C')); print('rank %.3f ipTM %.3f' % (d.get('ranking_score',0), d.get('iptm',0)))") | $(python decoys.py $ID --pred $P --angles 5 | grep -E 'RMSD after superposition' | grep -oE '[0-9.]+ A$')"
  done; } | tee out/${ID}_prior_screen.txt
