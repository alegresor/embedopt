#!/usr/bin/env bash
# One candidate end to end, deleting the raw particles once the moment files exist:
#   download particle stack + STAR -> stack (unmasked, masked) -> export reward data -> delete raw -> prior screen.
# Usage: bash process_candidate.sh <EMPIAR> <PDB> <STAR path in the entry> <stack file or dir in the entry> [GPU] [ebi|pdbj]
#   e.g. bash process_candidate.sh 13358 9I8V data/particles/EMD-52744_particlestack.star \
#                                  data/particles/EMD-52744_particlestack.mrcs 4 ebi
#   (WGET_OPTS=--no-check-certificate if the server's certificate cannot be verified)
# MOMENTS_ONLY=1: steps 1-4 (model, download, moments, delete raw), e.g. on a machine with a fast connection;
# PRIOR_ONLY=1: steps 1 and 5 (model, MSA, unguided seeds), e.g. on the GPU machine after copying out/real/<E>_*.npz
# Keeps out/real/<EMPIAR>_*.npz (~1-2 GB) and the prior screen; the raw stack (often 50-700 GB) is removed.
set -euo pipefail
E=$1; ID=$2; STARREL=$3; STACKREL=$4; GPU=${5:-3}; SRC=${6:-ebi}; WGET_OPTS=${WGET_OPTS:-}
N=${NAME:-$E}                                   # file names (NAME= for several datasets of one entry)
RAW=${SCRATCH:-/mnt/win/scratch}/$N; mkdir -p $RAW targets/$ID out/real
export LAYERNORM_TYPE=torch_layernorm CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
B=examples/synthetic_map_benchmark

# 1. reference model (with cofactors; unmodeled loops allowed) and its radius -> mask
[ -f targets/$ID/$ID.cif ] || wget -q $WGET_OPTS -O targets/$ID/$ID.cif https://files.rcsb.org/download/$ID.cif
python make_target.py $ID --keep-ligands --allow-gaps | tail -4
RP=$(python -c "import numpy as np,biotite.structure.io as b; import biotite.structure as bs; x=b.load_structure('$B/pdb_clean/$ID.pdb'); x=x[0] if isinstance(x,bs.AtomArrayStack) else x; c=x.coord; print(int(np.ceil(np.linalg.norm(c-c.mean(0),axis=1).max())))")
R0=$((RP + 5)); R1=$((RP + 25)); echo "particle radius $RP A -> mask $R0-$R1 A"

if [ "${PRIOR_ONLY:-0}" != 1 ]; then
# 2. particles: STAR first (small), then the stack (single .mrcs file or a directory of them); resumable, retried
if [ "$SRC" = ebi ]; then
  URL=ftp://ftp.ebi.ac.uk/empiar/world_availability/$E     # FTP: no HTTPS rate limits
  if command -v aria2c > /dev/null; then                   # parallel connections (several times faster than wget)
    A="aria2c -c --max-tries=0 --retry-wait=30 --summary-interval=300 -U Mozilla/5.0 --file-allocation=none --max-connection-per-server=16"
    until $A -d $RAW -o $(basename $STARREL) $URL/$STARREL; do sleep 30; done     # aria2c exits nonzero on any failed file
    if [[ $STACKREL == *.mrc* ]]; then
      # single large stack: HTTPS (EBI's FTP caps connections per client at ~2; HTTPS allows ~8-16)
      until $A -x 16 -s 16 -k 16M -d $RAW -o $(basename $STACKREL) \
            https://ftp.ebi.ac.uk/empiar/world_availability/$E/$STACKREL; do sleep 30; done
    else                                                   # a folder of stacks: list it over FTP, 8 files at a time
      curl -s --max-time 300 "$URL/$STACKREL/" | awk '{print $9}' | grep -E '\.mrcs?$' | sed "s#^#$URL/$STACKREL/#" > $RAW/files.txt
      NF=$(wc -l < $RAW/files.txt); echo "$NF stack files"
      if [ "$NF" -le 4 ]; then      # a few large files: HTTPS with many connections each (FTP caps at ~2 per client)
        sed -i 's#^ftp://#https://#' $RAW/files.txt
        until $A -j 2 -x 16 -s 16 -k 16M -d $RAW -i $RAW/files.txt; do echo "retrying incomplete files $(date)"; sleep 30; done
      else                          # many small files: FTP, 16 at a time
        until $A -j 16 -x 2 -d $RAW -i $RAW/files.txt; do echo "retrying incomplete files $(date)"; sleep 30; done
      fi
      for f in $(sed 's#.*/##' $RAW/files.txt); do [ -s $RAW/$f ] || { echo "missing $f"; exit 1; }; done
    fi
  else
    until wget -c $WGET_OPTS -O $RAW/$(basename $STARREL) $URL/$STARREL; do sleep 30; done
    if [[ $STACKREL == *.mrc* ]]; then
      until wget -c $WGET_OPTS -O $RAW/$(basename $STACKREL) $URL/$STACKREL; do sleep 30; done
    else
      NCUT=$(( $(echo "empiar/world_availability/$E/$STACKREL" | tr -cd '/' | wc -c) + 1 ))
      until wget -c -r -np -nH --cut-dirs=$NCUT -e robots=off -A "*.mrcs,*.mrc" $WGET_OPTS -P $RAW $URL/$STACKREL/; do sleep 30; done
    fi
  fi
else
  until rsync -av --partial rsync://empiar.pdbj.org/empiar/archive/$E/$STARREL $RAW/; do sleep 30; done
  until rsync -av --partial --append-verify --include='*/' --include='*.mrcs' --include='*.mrc' --exclude='*' \
        rsync://empiar.pdbj.org/empiar/archive/$E/$STACKREL/ $RAW/; do sleep 30; done
fi
S=$RAW/$(basename $STARREL); du -sh $RAW

# 3. moments (the box must exceed the mask: stack prints the box size)
python -m moments.real_data stack --star $S --root $RAW --system $ID --center origins --out out/real/${N}_origins.npz
python -m moments.real_data stack --star $S --root $RAW --system $ID --center origins --mask $R0 $R1 \
       --out out/real/${N}_origins_mask.npz
python -m moments.real_data export --data out/real/${N}_origins_mask.npz --alpha-from out/real/${N}_origins.npz \
       --system $ID --dmin 4
python -m moments.real_data export --data out/real/${N}_origins_mask.npz --alpha-from out/real/${N}_origins.npz \
       --system $ID --dmin 4 --use-half 0

# 4. delete the raw particles once all four moment files exist
for f in out/real/${N}_origins.npz out/real/${N}_origins_mask.npz out/real/${N}_origins_mask_corr.npz \
         out/real/${N}_origins_mask_corr_h0.npz; do [ -s $f ] || { echo "missing $f: raw data kept"; exit 1; }; done
rm -rf $RAW; echo "deleted $RAW"
fi
[ "${MOMENTS_ONLY:-0}" = 1 ] && { echo "moments done: copy out/real/${N}_*.npz to the GPU machine, then PRIOR_ONLY=1"; exit 0; }

# 5. prior screen: MSA (capped), 3 unguided seeds, confidence and RMSD to the deposited model
# an MSA counts only if every chain of >= 50 residues has more than its query (a failed search writes query-only files)
msa_ok() { python - "$B/msa/${ID}_minimal/msa" <<'PY'
import glob, sys
fs = sorted(glob.glob(sys.argv[1] + "/**/non_pairing.a3m", recursive=True))
best = {}                                     # per query sequence, the file with the most sequences
for f in fs:
    lines = open(f).read().split("\n")
    n = sum(l.startswith(">") for l in lines)
    q = next((lines[i + 1] for i, l in enumerate(lines) if l.startswith(">")), "").strip()
    best[q] = max(best.get(q, 0), n)
bad = [q for q, n in best.items() if len(q) >= 50 and n <= 1]
print(f"MSA check: {len(fs)} files, {len(best)} sequences, {len(bad)} long ones with query only")
sys.exit(0 if best and not bad else 1)
PY
}
if msa_ok; then echo "MSA present: skipping the search"; else
  rm -rf $B/msa/${ID}_minimal
  # ColabFold's server (the Protenix server failed for every input on 2026-12-03); Protenix 2.0 reads its address here
  MMSEQS_SERVICE_HOST_URL=https://api.colabfold.com LAYERNORM_TYPE=torch_layernorm \
      protenix msa --input $B/json_minimal/${ID}_minimal.json --out_dir $B/msa --msa_server_mode colabfold
  msa_ok || { echo "MSA search failed (query-only MSAs): not running the prior screen"; exit 1; }
fi
for f in $(find $B/msa/${ID}_minimal -name non_pairing.a3m -o -name pairing.a3m); do
  [ -f $f.full ] || cp $f $f.full; awk '/^>/{n++} n<=2048' $f.full > $f; done
python make_target.py $ID --keep-ligands --allow-gaps | tail -2
for s in 201 202 203; do make run SYSTEM=$ID METHOD=base SEEDS=$s TAG=_s$s > out/${ID}_base_s$s.log 2>&1; done
{ for s in 201 202 203; do
    P=$(ls out/$ID/base_s$s/*/seed_$s/predictions/*_sample_0.cif)
    C=$(ls out/$ID/base_s$s/*/seed_$s/predictions/*summary_confidence*.json)
    echo "== $ID seed $s: $(python -c "import json; d=json.load(open('$C')); print('rank %.3f ipTM %.3f' % (d.get('ranking_score',0), d.get('iptm',0)))") | $(python decoys.py $ID --pred $P --angles 5 | grep -E 'RMSD after superposition' | grep -oE '[0-9.]+ A$')"
  done; } | tee out/${ID}_prior_screen.txt