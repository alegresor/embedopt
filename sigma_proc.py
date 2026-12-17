"""The procedure's rule at each map-restart sigma: seed chosen by held-out c3, arm by final map loss.
Usage: python sigma_proc.py 8A8J 45 60"""
import glob, re, subprocess, sys
import numpy as np

S, sigmas = sys.argv[1], ["30"] + sys.argv[2:]
seeds = list(range(401, 421))
pred = lambda r, s: (sorted(glob.glob(f"out/{S}/{r}/*/seed_{s}/predictions/*_sample_0.cif")) or [None])[0]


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
        for l in open(f"out/proc/score_{S}_{arm}.log"):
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


def logs(arm, sg, s):
    """Every place a run of this arm and sigma may have written its log (sigma 30 predates out/sweep, and the pmap
    runs of sigma 30 were made by run_array2.sh before run_proc.sh reused them)."""
    a = "mhyb" if arm == "mhybrid" else "pmap"
    if sg != "30":
        return [f"out/sweep/{S}_{a}{sg}_s{s}.log"]
    return [f"out/proc/{S}_{a}0.2_s{s}.log", f"out/array2/{S}_{a}0.2_s{s}.log", f"out/array/{S}_{a}0.2_s{s}.log"]


p = seeds[int(np.nanargmax([c3("prior", s) for s in seeds]))]
m = seeds[int(np.nanargmax([c3("msh", s) for s in seeds]))]
print(f"{S}: c3-selected prior s{p}, msh s{m}")
for sg in sigmas:
    tag = lambda a: (a if sg == "30" else f"{'mhyb' if a == 'mhybrid' else 'pmap'}{sg}")
    rows = {}
    for arm, seed in (("pmap", p), ("mhybrid", m)):
        rows[arm] = (rmsd(pred(f"map_dep_lr0.2_{tag(arm)}_s{seed}", seed)), mloss(*logs(arm, sg, seed)), seed)
    ok = {a: v for a, v in rows.items() if np.isfinite(v[1])}
    fin = min(ok, key=lambda a: ok[a][1]) if ok else None
    f = lambda v: ("nan" if not np.isfinite(v[0]) else f"{v[0]:.2f}") + " A (ml " + ("nan" if not np.isfinite(v[1]) else f"{v[1]:.3f}") + ")"
    print(f"  sigma {sg}: pmap s{rows['pmap'][2]} {f(rows['pmap'])}, mhyb s{rows['mhybrid'][2]} {f(rows['mhybrid'])}"
          + (f" -> procedure: {fin} {rows[fin][0]:.2f} A" if fin else " -> procedure: no map loss found"))
