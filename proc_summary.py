"""Summary of run_proc.sh for one target -> out/proc/<SYS>_summary.txt. Scores without oracle information: c3 at the
particle centre on the held-out half 1 (priors, msh), final map loss (map arms); RMSD to x* (perm_rmsd) for evaluation.
Procedure: p = prior with the best held-out c3, m = msh result with the best held-out c3; final = pmap(p) or mhyb(m),
whichever has the lower map loss."""
import glob, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

S = sys.argv[1]; P = "out/proc"; seeds = list(range(401, 421))
pred = lambda run, s: (sorted(glob.glob(f"out/{S}/{run}/*/seed_{s}/predictions/*_sample_0.cif")) or [None])[0]


def chain(s):
    for f in glob.glob(f"{P}/{S}_chainh_g*.txt"):
        ss, run = open(f).read().split()
        if str(s) in ss.split(","):
            return run


def mloss(*fs):
    for f in fs:
        try:
            v = re.findall(r"map loss after rigid refinement ([-0-9.e+]+)", open(f).read())
            if v:
                return float(v[-1])
        except OSError:
            pass
    return np.nan


def c3(arm, s):
    try:
        for l in open(f"{P}/score_{S}_{arm}.log"):
            m = re.match(rf"^\s+{S}_{arm}_s{s}\.cif\s+\[[^\]]*\]\s+[\d.]+\s+[+-][\d.]+ / ([+-][\d.]+)", l)
            if m:
                return float(m.group(1))
    except OSError:
        pass
    return np.nan


def rmsd(f):
    if not f:
        return np.nan
    m = re.search(r": ([0-9.]+) A", subprocess.run(["python", "perm_rmsd.py", S, f], capture_output=True, text=True).stdout)
    return float(m.group(1)) if m else np.nan


F = {"unguided": lambda s: f"out/sel/{S}_s{s}.cif", "msh": lambda s: chain(s) and pred(chain(s), s),
     "pmap0.2": lambda s: pred(f"map_dep_lr0.2_pmap_s{s}", s), "mhyb0.2": lambda s: pred(f"map_dep_lr0.2_mhybrid_s{s}", s)}
keys = [(a, s) for a in F for s in seeds]
with ThreadPoolExecutor(8) as ex:
    R = dict(zip(keys, ex.map(rmsd, [F[a](s) for a, s in keys])))
sc = {s: (c3("prior", s), c3("msh", s), mloss(f"out/array2/{S}_pmap0.2_s{s}.log", f"{P}/{S}_pmap0.2_s{s}.log"),
          mloss(f"{P}/{S}_mhyb0.2_s{s}.log")) for s in seeds}
o = [f"{S}: CA/P RMSD to x* (A) | scores: held-out (half 1) c3 at the particle centre; final map loss",
     f"{'seed':<5}{'unguided':>9}{'msh':>7}{'pmap0.2':>9}{'mhyb0.2':>9}   |{'c3 prior':>9}{'c3 msh':>8}{'ml pmap':>9}{'ml mhyb':>9}"]
for s in seeds:
    o.append(f"{s:<5}" + "".join(f"{R[a, s]:{w}.2f}" for a, w in zip(F, (9, 7, 9, 9))) + "   |" +
             "".join(f"{v:{w}.3f}" for v, w in zip(sc[s], (9, 8, 9, 9))))
arr = lambda i: np.array([sc[s][i] for s in seeds])
best = lambda v, sign: seeds[int(np.nanargmax(sign * v))] if np.isfinite(v).any() else None
p, m = best(arr(0), 1), best(arr(1), 1)
o.append("")
for a in F:
    r = np.array([R[a, s] for s in seeds]); o.append(f"{a:<9} median {np.nanmedian(r):6.2f}  <3 A {int(np.sum(r < 3)):2d}  best {np.nanmin(r):6.2f}")
if p and m:
    fin = ("pmap0.2", p) if not sc[m][3] < sc[p][2] else ("mhyb0.2", m)
    o.append(f"procedure: prior s{p} ({R['unguided', p]:.2f} A) -> pmap {R['pmap0.2', p]:.2f} A (map loss {sc[p][2]:.3f}); "
             f"msh s{m} ({R['msh', m]:.2f} A) -> mhyb {R['mhyb0.2', m]:.2f} A (map loss {sc[m][3]:.3f}); "
             f"final {fin[0]} s{fin[1]}: {R[fin]:.2f} A")
open(f"{P}/{S}_summary.txt", "w").write("\n".join(o) + "\n"); print("\n".join(o))
