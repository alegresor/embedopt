#!/usr/bin/env bash
# 8A93 rebuilt with --merge-copies: 20 unguided priors, particle centres, then the procedure. GPUs 0-3.
# Needs the new MSA for the merged RecR sequence (run on the local server, rsynced here) and run_proc.sh.
# Usage: nohup bash run_8A93b.sh > out/proc/8A93b_run.log 2>&1 &
set -u; export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1
B=examples/synthetic_map_benchmark
python - <<'PY'
import json, glob
j = json.load(open("examples/synthetic_map_benchmark/json_minimal/8A93_minimal.json")); j = j[0] if isinstance(j, list) else j
want = {v["sequence"] for e in j["sequences"] for v in e.values() if isinstance(v, dict) and "sequence" in v}
have = set()
for f in glob.glob("examples/synthetic_map_benchmark/msa/8A93_minimal/**/non_pairing.a3m", recursive=True):
    L = open(f).read().split("\n"); have |= {L[i + 1].strip() for i, l in enumerate(L) if l.startswith(">")}
miss = [s for s in want if s not in have and not set(s) <= set("ACGTU")]
raise SystemExit(f"MSA missing for {len(miss)} protein sequence(s): rerun protenix msa on the local server" if miss else 0)
PY
[ $? = 0 ] || exit 1
mv out/sel/8A93_s4*.cif out/sel/old_split 2>/dev/null; mkdir -p out/sel/old_split
mv out/sel/8A93_s4*.cif out/sel/old_split/ 2>/dev/null
CUDA_VISIBLE_DEVICES=0 make run SYSTEM=8A93 METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20b > out/8A93_sel20b.log 2>&1
for s in $(seq 401 420); do f=$(ls out/8A93/base_sel20b/*/seed_$s/predictions/*_sample_0.cif 2>/dev/null | head -1)
  [ -n "$f" ] && cp $f out/sel/8A93_s$s.cif; done
echo "== 8A93 priors: $(ls out/sel/8A93_s4*.cif | wc -l)/20 $(date)"
for s in $(seq 401 420); do python perm_rmsd.py 8A93 out/sel/8A93_s$s.cif; done
python chain_breakdown.py 8A93 out/sel/8A93_s4*.cif
CUDA_VISIBLE_DEVICES=0 python -u -m moments.real_data compare --data out/real/13465_RecFR_origins_mask.npz \
  --alpha-from out/real/13465_RecFR_origins.npz --system 8A93 --dmin 4 --model out/sel/8A93_s4*.cif --fit-offset \
  --offset-radius 40 --offset-top 12 --offset-json out/delta/8A93_b0.json > out/delta/8A93_b0.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -u -m moments.real_data compare --data out/real/13465_RecFR_origins_mask.npz \
  --alpha-from out/real/13465_RecFR_origins.npz --system 8A93 --dmin 4 --model out/sel/8A93_s4*.cif --fit-offset \
  --offset-init out/delta/8A93_b0.json --offset-ref "out/sel/8A93_s{seed}.cif" --offset-pool \
  --offset-json out/delta/8A93.json > out/delta/8A93_b1.log 2>&1
echo "== 8A93 deltas done $(date)"
rm -rf out/proc/8A93_* out/proc/res/8A93_* out/8A93/moment*h0* out/8A93/map_dep_lr0.2_{pmap,mhybrid}_s4*
bash run_proc.sh "0 1 2 3" 8A93
