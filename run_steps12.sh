#!/usr/bin/env bash
# Step 1: selection at scale (20 unguided 9C91 seeds, 10 unguided 9I8V seeds; scored by ranking score, c2/c3, RMSD)
# Step 2: select-then-refine (partial diffusion from the c2-selected 9C91 seed 105 at sigma 16 A, LR 0 / 0.03 / 0.1)
# Usage: nohup bash run_steps12.sh "7 6 5 4 3" > steps12.log 2>&1 &      (GPUs: 2 for step 1, 3 for step 2)
set -u
G=($1)
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D12=out/real/12180_J72_stack_origins_mask76-96_corr.npz
S9C91=$(seq -s, 401 420); S9I8V=$(seq -s, 401 410)

# ---- step 1: unguided samples (one process per target: the setup is paid once)
( CUDA_VISIBLE_DEVICES=${G[0]} make run SYSTEM=9C91 METHOD=base SEEDS=$S9C91 TAG=_sel20 > out/9C91_sel20.log 2>&1 ) &
( CUDA_VISIBLE_DEVICES=${G[1]} make run SYSTEM=9I8V METHOD=base SEEDS=$S9I8V TAG=_sel10 > out/9I8V_sel10.log 2>&1 ) &

# ---- step 2: refine the selected seed (runs in parallel with step 1)
INIT=$(ls out/9C91/base_s105/*/seed_105/predictions/*_sample_0.cif)
for k in 0 1 2; do lr=(0 0.03 0.1); lr=${lr[$k]}
  ( CUDA_VISIBLE_DEVICES=${G[$((k + 2))]} make run SYSTEM=9C91 METHOD=moment ORDER=3 SPACE=image DATA=$D12 M12=corr M3=corr \
        DTAG=_12180 LR=$lr SEEDS=501 INIT=$INIT SIGMA0=16 TAG=_ref105_sig16 > out/9C91_ref105_lr$lr.log 2>&1 ) &
done
wait
echo "== runs done $(date)"

# ---- step 1 scoring: unique names (compare labels structures by file name), then moments in parallel chunks (CPU)
mkdir -p out/sel
for id in 9C91 9I8V; do
  for f in out/$id/base_sel*/*/seed_*/predictions/*_sample_0.cif; do s=$(echo $f | grep -oE "seed_[0-9]+" | cut -d_ -f2)
    ln -sf $(realpath $f) out/sel/${id}_s$s.cif; done; done
score() {  # $1 system, $2 masked npz, $3 unmasked npz, rest: structures
  local id=$1 m=$2 u=$3; shift 3
  python -u -m moments.real_data compare --data $m --alpha-from $u --system $id --dmin 4 --model "$@"
}
i=0
for chunk in $(ls out/sel/9C91_s*.cif | xargs -n 5 | tr ' ' ','); do
  score 9C91 out/real/12180_J72_stack_origins_mask76-96.npz out/real/12180_J72_stack_origins.npz ${chunk//,/ } \
      > out/sel/cmp_9C91_$i.log 2>&1 & i=$((i+1)); done
i=0
for chunk in $(ls out/sel/9I8V_s*.cif | xargs -n 5 | tr ' ' ','); do
  score 9I8V out/real/13358_origins_mask.npz out/real/13358_origins.npz ${chunk//,/ } \
      > out/sel/cmp_9I8V_$i.log 2>&1 & i=$((i+1)); done
wait
echo "== scoring done $(date)"

# ---- summary table
python - <<'PY' | tee out/steps12_summary.txt
import glob, json, re, subprocess
rows = {}
for log in glob.glob("out/sel/cmp_*.log"):
    for l in open(log):
        m = re.match(r"\s+(\S+\.cif)\s+([+-][0-9.]+) / [+-][0-9.]+\s+([+-][0-9.]+) /", l)
        if m: rows[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        m = re.match(r"\s+x\*\s+([+-][0-9.]+) / [+-][0-9.]+\s+([+-][0-9.]+) /", l)
        if m: rows["x*_" + log.split("_")[1]] = (float(m.group(1)), float(m.group(2)))
def rmsd(sys_, p):
    out = subprocess.run(["python", "decoys.py", sys_, "--pred", p, "--angles", "5"], capture_output=True, text=True).stdout
    m = re.findall(r"RMSD after superposition ([0-9.]+) A$", out, re.M)
    return float(m[-1]) if m else float("nan")
for id in ("9C91", "9I8V"):
    print(f"== {id}: seed, RMSD, ranking score, ipTM, c2, c3 (all particles, dmin 4)   x*: {rows.get('x*_' + id)}")
    tab = []
    for p in sorted(glob.glob(f"out/sel/{id}_s*.cif")):
        s = re.search(r"_s(\d+)\.cif", p).group(1)
        c = glob.glob(f"out/{id}/base_sel*/*/seed_{s}/predictions/*summary_confidence*.json")
        d = json.load(open(c[0])) if c else {}
        c2, c3 = rows.get(p.split("/")[-1], (float("nan"),) * 2)
        tab.append((int(s), rmsd(id, p), d.get("ranking_score", float("nan")), d.get("iptm", float("nan")), c2, c3))
    for t in tab: print("   %d  %6.2f A  rank %.3f  ipTM %.3f  c2 %+.3f  c3 %+.3f" % t)
    best = lambda k: min(tab, key=lambda t: -t[k])
    print("   pick by ranking score: seed %d (%.2f A);  by c2: seed %d (%.2f A);  by c3: seed %d (%.2f A);  best possible %.2f A"
          % (best(2)[0], best(2)[1], best(4)[0], best(4)[1], best(5)[0], best(5)[1], min(t[1] for t in tab)))
print("== step 2: refine seed 105 (unguided 1.10 A) by partial diffusion, sigma 16 A")
for f in sorted(glob.glob("out/9C91/moment3_*_ref105_sig16")):
    p = glob.glob(f + "/*/seed_501/predictions/*_sample_0.cif")
    print(f"   {f.split('/')[-1]}: {rmsd('9C91', p[0]) if p else float('nan'):.2f} A")
PY
echo "== all done $(date)"