"""Summary of run_array.sh + run_array2.sh for one target: CA/P RMSD to x* (perm_rmsd), oracle-free scores, and per
arm: median RMSD, # seeds < 3 A, seed selected by the arm's own score and its RMSD, best seed (oracle).
Scores: c3 at the particle centre (prior, moment arms; higher better), final map loss (map arms; lower better).
Usage: python array2_summary.py 13FO   -> out/array2/13FO_summary.txt"""
import glob, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

S = sys.argv[1]; A, B = "out/array", "out/array2"; seeds = list(range(401, 421))
pred = lambda run, s: (sorted(glob.glob(f"out/{S}/{run}/*/seed_{s}/predictions/*_sample_0.cif")) or [None])[0]


def chain(k, d, s):
    for f in glob.glob(f"{d}/{S}_chain{k}_g*.txt"):
        ss, run = open(f).read().split()
        if str(s) in ss.split(","):
            return run


def mloss(f):
    try:
        v = re.findall(r"map loss after rigid refinement ([-0-9.e+]+)", open(f).read())
        return float(v[-1]) if v else np.nan
    except OSError:
        return np.nan


def c3(log, name):
    try:
        for l in open(log):
            m = re.match(rf"^\s+{re.escape(name)}\s+\[[^\]]*\]\s+[\d.]+\s+[+-][\d.]+ / ([+-][\d.]+)", l)
            if m:
                return float(m.group(1))
    except OSError:
        pass
    return np.nan


def rmsd(f):
    if not f:
        return np.nan
    o = subprocess.run(["python", "perm_rmsd.py", S, f], capture_output=True, text=True).stdout
    m = re.search(r": ([0-9.]+) A", o)
    return float(m.group(1)) if m else np.nan


arms = {  # name: (structure path(seed), score(seed), higher-is-better)
    "unguided": (lambda s: f"out/sel/{S}_s{s}.cif", lambda s: c3(f"{B}/score_{S}_prior.log", f"{S}_prior_s{s}.cif"), 1),
    "moments_d": (lambda s: chain("d", A, s) and pred(chain("d", A, s), s),
                  lambda s: c3(f"{B}/score_{S}_momentsd.log", f"{S}_momentsd_s{s}.cif"), 1),
    "moments_c": (lambda s: chain("c", A, s) and pred(chain("c", A, s), s),
                  lambda s: c3(f"{B}/score_{S}_momentsc.log", f"{S}_momentsc_s{s}.cif"), 1),
    "pmom": (lambda s: chain("p", B, s) and pred(chain("p", B, s), s),
             lambda s: c3(f"{B}/score_{S}_pmom.log", f"{S}_pmom_s{s}.cif"), 1),
    "hyb0.2": (lambda s: pred(f"map_dep_lr0.2_hybrid_s{s}", s), lambda s: mloss(f"{A}/{S}_hybrid0.2_s{s}.log"), -1),
    "pmap0.2": (lambda s: pred(f"map_dep_lr0.2_pmap_s{s}", s), lambda s: mloss(f"{B}/{S}_pmap0.2_s{s}.log"), -1),
    "pmap0.5": (lambda s: pred(f"map_dep_lr0.5_pmap_s{s}", s), lambda s: mloss(f"{B}/{S}_pmap0.5_s{s}.log"), -1),
    "phyb0.2": (lambda s: pred(f"map_dep_lr0.2_phybrid_s{s}", s), lambda s: mloss(f"{B}/{S}_phyb0.2_s{s}.log"), -1),
    "phyb0.5": (lambda s: pred(f"map_dep_lr0.5_phybrid_s{s}", s), lambda s: mloss(f"{B}/{S}_phyb0.5_s{s}.log"), -1),
}
files = {(a, s): f(s) for a, (f, _, _) in arms.items() for s in seeds}
with ThreadPoolExecutor(8) as ex:
    R = dict(zip(files, ex.map(rmsd, files.values())))
Sc = {(a, s): sc(s) for a, (_, sc, _) in arms.items() for s in seeds}

out = [f"{S}: CA/P RMSD to x* (A) | score: c3 at the particle centre (unguided, moment arms) or final map loss (map arms)"]
out.append(f"{'seed':<5}" + "".join(f"{a:>10}" for a in arms) + "   |" + "".join(f"{a:>10}" for a in arms))
for s in seeds:
    out.append(f"{s:<5}" + "".join(f"{R[a, s]:10.2f}" for a in arms) + "   |" + "".join(f"{Sc[a, s]:10.3f}" for a in arms))
out.append(f"\n{'arm':<10}{'median':>8}{'<3 A':>6}{'selected':>10}{'RMSD':>7}{'best':>7}   (selected = best own score)")
for a, (_, _, sign) in arms.items():
    r = np.array([R[a, s] for s in seeds]); sc = np.array([Sc[a, s] for s in seeds]) * sign
    ok = ~np.isnan(sc) & ~np.isnan(r)
    i = int(np.nanargmax(np.where(ok, sc, -np.inf))) if ok.any() else None
    sel = f"{seeds[i]:>10}{r[i]:7.2f}" if i is not None else f"{'-':>10}{'nan':>7}"
    out.append(f"{a:<10}{np.nanmedian(r):8.2f}{int(np.sum(r < 3)):6d}{sel}{np.nanmin(r):7.2f}")
open(f"{B}/{S}_summary.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
