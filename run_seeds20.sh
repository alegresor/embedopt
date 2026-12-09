#!/usr/bin/env bash
# 20 unguided seeds per molecule, scored by ranking score, moments and RMSD (selection table for the paper).
#   Mpro: SYSTEM 8EY2 (config with both peptides), moments on the 10810 data (grid of 7N6N, as the data were made)
#   tRNA ligase: SYSTEM 9I8V, seeds 411-420 added to 401-410; all 20 scored with the fitted particle centre
#   SiR: already done (out/steps12_summary.txt)
# Usage: nohup bash run_seeds20.sh "7 6 5 4 3" > seeds20.log 2>&1 &
set -u
G=($1)
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
B=examples/synthetic_map_benchmark
python make_target.py 8EY2 --allow-gaps | tail -3                 # config with this machine's paths and the MSA
python -c "import json; c=json.load(open('$B/stage3a_cfgs/8EY2_benchmark.json'))[0]; \
  n=[bool(s['proteinChain'].get('unpairedMsaPath')) for s in c['sequences'] if 'proteinChain' in s]; \
  print('8EY2 chains with MSA:', n); assert all(n), 'missing MSA'" || exit 1

( CUDA_VISIBLE_DEVICES=${G[0]} make run SYSTEM=8EY2 METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 > out/8EY2_sel20.log 2>&1 ) &
( CUDA_VISIBLE_DEVICES=${G[1]} make run SYSTEM=9I8V METHOD=base SEEDS=$(seq -s, 411 420) TAG=_sel10b > out/9I8V_sel10b.log 2>&1 ) &
wait; echo "== runs done $(date)"

mkdir -p out/sel
for f in out/8EY2/base_sel20/*/seed_*/predictions/*_sample_0.cif; do s=$(echo $f | grep -oE "seed_[0-9]+" | cut -d_ -f2)
  ln -sf $(realpath $f) out/sel/8EY2_s$s.cif; done
for f in out/9I8V/base_sel*/*/seed_*/predictions/*_sample_0.cif; do s=$(echo $f | grep -oE "seed_[0-9]+" | cut -d_ -f2)
  ln -sf $(realpath $f) out/sel/9I8V_s$s.cif; done

# Mpro: CPU scoring in chunks of 5 (uniform viewing density; dmin 4)
i=0
for chunk in $(ls out/sel/8EY2_s*.cif | xargs -n 5 | tr ' ' ','); do
  python -u -m moments.real_data compare --data out/real/10810_shiny_origins_mask52-72.npz \
      --alpha-from out/real/10810_shiny_origins.npz --system 7N6N --dmin 4 --model $B/pdb_clean/8EY2.pdb ${chunk//,/ } \
      > out/sel/cmp_8EY2_$i.log 2>&1 & i=$((i+1)); done
# tRNA ligase: fitted particle centre (GPU), 4 chunks of 5 on the GPUs
i=0
for chunk in $(ls out/sel/9I8V_s*.cif | xargs -n 5 | tr ' ' ','); do
  CUDA_VISIBLE_DEVICES=${G[$((i % ${#G[@]}))]} python -u -m moments.real_data compare --data out/real/13358_origins_mask.npz \
      --alpha-from out/real/13358_origins.npz --system 9I8V --dmin 4 --model ${chunk//,/ } --fit-offset \
      > out/sel/cmpoff_9I8V_$i.log 2>&1 & i=$((i+1)); done
wait; echo "== scoring done $(date)"

python - <<'PY' | tee out/seeds20_summary.txt
import glob, json, re, subprocess, itertools
def table(logs, pat):
    rows = {}
    for log in logs:
        for l in open(log):
            m = re.match(pat, l)
            if m: rows[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return rows
uni = r"\s+(\S+\.cif|8EY2\.pdb)\s+([+-][0-9.]+) / [+-][0-9.]+\s+([+-][0-9.]+) /"
off = r"\s+(\S+\.cif)\s+\[[^\]]*\]\s+[0-9.]+\s+([+-][0-9.]+) / ([+-][0-9.]+)"
def rmsd(sys_, p):
    out = subprocess.run(["python", "decoys.py", sys_, "--pred", p, "--angles", "5"], capture_output=True, text=True).stdout
    m = re.findall(r"RMSD after superposition ([0-9.]+) A$", out, re.M)
    return float(m[-1]) if m else float("nan")
for id, logs, pat, note in (("8EY2", glob.glob("out/sel/cmp_8EY2_*.log"), uni, "uniform viewing density"),
                            ("9I8V", glob.glob("out/sel/cmpoff_9I8V_*.log"), off, "fitted particle centre")):
    sc = table(logs, pat)
    print(f"== {id} ({note}): seed, RMSD, ranking score, c2, c3" + (f"   deposited model: {sc.get('8EY2.pdb')}" if id == "8EY2" else ""))
    tab = []
    for p in sorted(glob.glob(f"out/sel/{id}_s*.cif")):
        s = re.search(r"_s(\d+)\.cif", p).group(1)
        c = glob.glob(f"out/{id}/base_sel*/*/seed_{s}/predictions/*summary_confidence*.json")
        d = json.load(open(c[0])) if c else {}
        c2, c3 = sc.get(p.split("/")[-1], (float("nan"),) * 2)
        tab.append((int(s), rmsd(id, p), d.get("ranking_score", float("nan")), c2, c3))
    for t in tab: print("   %d  %6.2f A  rank %.3f  c2 %+.3f  c3 %+.3f" % t)
    wrong = [t for t in tab if t[1] > 5]
    print(f"   wrong (> 5 A): {len(wrong)} of {len(tab)}")
    for n in (1, 3, 5):
        out = []
        for k in (2, 3, 4):
            subs = list(itertools.combinations(tab, n))
            out.append(sum(max(s, key=lambda t: t[k])[1] > 5 for s in subs) / len(subs))
        print(f"   pool of {n}: wrong pick by ranking {out[0]:.1%}, by c2 {out[1]:.1%}, by c3 {out[2]:.1%}")
PY
echo "== all done $(date)"
