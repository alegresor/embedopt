#!/usr/bin/env bash
# The procedure on 8A93, on GPUs 0-3. Particle centres: consensus fit (out/delta/8A93_pool.json) with the five
# stragglers (|delta| 22-27 A, false optima) refit from the cluster's median delta first.
# Usage: nohup bash run_8A93.sh > out/proc/8A93_run.log 2>&1 &
set -u; export PYTHONUNBUFFERED=1
python - <<'PY'
import json, numpy as np
d = {k: np.array(v, float) for k, v in json.load(open("out/delta/8A93_pool.json")).items()}
n = {k: np.linalg.norm(v) for k, v in d.items()}
good = [k for k in d if n[k] < 21]
print(f"cluster {len(good)}/20 seeds, |delta| {min(n[k] for k in good):.1f}-{max(n[k] for k in good):.1f} A; "
      f"refitting {sorted(k for k in d if k not in good)}")
json.dump({k: list(d[k]) for k in good}, open("out/delta/8A93_good.json", "w"), indent=1)
PY
CUDA_VISIBLE_DEVICES=0 python -u -m moments.real_data compare --data out/real/13465_RecFR_origins_mask.npz \
  --alpha-from out/real/13465_RecFR_origins.npz --system 8A93 --dmin 4 --model out/sel/8A93_s4*.cif --fit-offset \
  --offset-init out/delta/8A93_good.json --offset-ref "out/sel/8A93_s{seed}.cif" --offset-pool \
  --offset-json out/delta/8A93.json > out/delta/8A93_final.log 2>&1
echo "== 8A93 deltas done $(date)"
bash run_proc.sh "0 1 2 3" 8A93
