#!/usr/bin/env bash
# (A) 20 unguided seeds for the 4 new targets (one GPU each), scored by ranking score, moments, RMSD;
#     plus the deposited model with and without a fitted particle centre (does this target need the centre fit?)
# (B) gentler hybrid on all 20 SiR seeds: map stage at LR 0.2 (was 0.5) from each seed's moment result, sigma 30,
#     reusing the existing dockings; one worker starts at once, four more join when (A)'s GPU runs are done
# Usage: nohup bash run_next.sh "7 6 5 4 3" > next.log 2>&1 &      (first four GPUs: A, fifth: B)
set -u
G=($1)
export LAYERNORM_TYPE=torch_layernorm PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
B=examples/synthetic_map_benchmark; H=out/hybrid; mkdir -p out/sel out/next
declare -A DATA=([13FO]=13543 [8A8J]=13465_RecF [8BPR]=13465_RecFOR [8AB0]=13465_RecOR)
IDS=(13FO 8A8J 8BPR 8AB0)

# ---- (B) worker: claims SiR seeds atomically (mkdir), so any number of workers can share the queue
hyb2() {  # gpu
  export CUDA_VISIBLE_DEVICES=$1
  for s in $(seq 401 420); do
    mkdir $H/claim2_s$s 2> /dev/null || continue
    for f in $H/chain_g*.txt; do grep -qw "$s" <(tr , ' ' < $f) && mom=$(awk '{print $2}' $f); done
    P=$(ls out/9C91/$mom/*/seed_$s/predictions/*_sample_0.cif | head -1)
    MAP_FRAME=fit make run SYSTEM=9C91 METHOD=map LR=0.2 SEEDS=$s MAP=$H/dock_moment_s$s/map_crop.mrc \
        MAPREF=$H/dock_moment_s$s/docked.pdb MTAG=_dep TAG=_hybrid2_s$s SIGMA0=30 INIT=$P > $H/hybrid2_s$s.log 2>&1
  done
}
rm -rf $H/claim2_s*
hyb2 ${G[4]} &

# ---- (A) unguided seeds, one target per GPU
for k in 0 1 2 3; do id=${IDS[$k]}
  ( python make_target.py $id --keep-ligands --allow-gaps > out/next/${id}_target.log 2>&1
    CUDA_VISIBLE_DEVICES=${G[$k]} make run SYSTEM=$id METHOD=base SEEDS=$(seq -s, 401 420) TAG=_sel20 > out/next/${id}_sel20.log 2>&1
    for f in out/$id/base_sel20/*/seed_*/predictions/*_sample_0.cif; do s=$(echo $f | grep -oE "seed_[0-9]+" | cut -d_ -f2)
      ln -sf $(realpath $f) out/sel/${id}_s$s.cif; done
    hyb2 ${G[$k]}                                                  # then help with (B)
  ) &
done
wait; echo "== GPU runs done $(date)"

# ---- (A) scoring: moments (uniform, CPU chunks of 5) for all samples + the deposited model with a fitted centre (GPU)
for k in 0 1 2 3; do id=${IDS[$k]}; d=${DATA[$id]}
  M=out/real/${d}_origins_mask.npz; U=out/real/${d}_origins.npz; i=0
  for chunk in $(ls out/sel/${id}_s*.cif | xargs -n 5 | tr ' ' ','); do
    python -u -m moments.real_data compare --data $M --alpha-from $U --system $id --dmin 4 --model ${chunk//,/ } \
        > out/next/cmp_${id}_$i.log 2>&1 & i=$((i+1)); done
  CUDA_VISIBLE_DEVICES=${G[$k]} python -u -m moments.real_data compare --data $M --alpha-from $U --system $id --dmin 4 \
      --fit-offset > out/next/xoff_${id}.log 2>&1 &
done
wait; echo "== scoring done $(date)"

# ---- summaries
python - <<'PY' | tee out/next_summary.txt
import glob, json, re, subprocess, itertools
def rmsd(sys_, p):
    out = subprocess.run(["python", "decoys.py", sys_, "--pred", p, "--angles", "5"], capture_output=True, text=True).stdout
    m = re.findall(r"after superposition ([0-9.]+) A", out)
    return float(m[-1]) if m else float("nan")
uni = r"\s+(\S+\.cif|x\*)\s+([+-][0-9.]+) / [+-][0-9.]+\s+([+-][0-9.]+) /"
for id in ("13FO", "8A8J", "8BPR", "8AB0"):
    sc = {}
    for log in glob.glob(f"out/next/cmp_{id}_*.log"):
        for l in open(log):
            m = re.match(uni, l)
            if m: sc[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    xo = [l.strip() for l in open(f"out/next/xoff_{id}.log") if re.match(r"\s+x\*\s+\[", l)] if glob.glob(f"out/next/xoff_{id}.log") else []
    print(f"== {id}: deposited model c2/c3 at its centre of mass {sc.get('x*')} | fitted centre: {xo[0] if xo else 'n/a'}")
    tab = []
    for p in sorted(glob.glob(f"out/sel/{id}_s*.cif")):
        s = re.search(r"_s(\d+)\.cif", p).group(1)
        c = glob.glob(f"out/{id}/base_sel20/*/seed_{s}/predictions/*summary_confidence*.json")
        d = json.load(open(c[0])) if c else {}
        c2, c3 = sc.get(p.split("/")[-1], (float("nan"),) * 2)
        tab.append((int(s), rmsd(id, p), d.get("ranking_score", float("nan")), c2, c3))
    for t in tab: print("   %d  %6.2f A  rank %.3f  c2 %+.3f  c3 %+.3f" % t)
    print(f"   wrong (> 5 A): {sum(t[1] > 5 for t in tab)} of {len(tab)}")
    for n in (1, 3, 5):
        subs = list(itertools.combinations(tab, n))
        print(f"   pool of {n}: wrong pick by ranking {sum(max(x, key=lambda t: t[2])[1] > 5 for x in subs)/len(subs):.1%}, "
              f"by c2 {sum(max(x, key=lambda t: t[3])[1] > 5 for x in subs)/len(subs):.1%}, "
              f"by c3 {sum(max(x, key=lambda t: t[4])[1] > 5 for x in subs)/len(subs):.1%}")

print("== SiR hybrid: RMSD and final map score (last logged reward; higher = better fit), LR 0.5 vs LR 0.2")
last = lambda f: (lambda v: float(v[-1]) if v else float("nan"))(re.findall(r"Reward value: ([-0-9.e]+)", open(f).read()) if glob.glob(f) else [])
for s in range(401, 421):
    p5 = glob.glob(f"out/9C91/map_dep_lr0.5_hybrid_s{s}/*/seed_{s}/predictions/*_sample_0.cif")
    p2 = glob.glob(f"out/9C91/map_dep_lr0.2_hybrid2_s{s}/*/seed_{s}/predictions/*_sample_0.cif")
    r5 = rmsd("9C91", p5[0]) if p5 else float("nan"); r2 = rmsd("9C91", p2[0]) if p2 else float("nan")
    print(f"   {s}  LR 0.5: {r5:6.2f} A  score {last(f'out/hybrid/hybrid_s{s}.log'):+.4f}   LR 0.2: {r2:6.2f} A  score {last(f'out/hybrid/hybrid2_s{s}.log'):+.4f}")
PY
echo "== all done $(date)"
