"""Map-restart sigma sweep: per sigma and arm, the seed selected by final map loss (oracle-free) and its RMSD, the
median and the best. sigma 30 is the procedure's current setting, read from out/proc.
Usage: python sweep_summary.py 8A8J 45 60"""
import glob, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

S, sigmas = sys.argv[1], ["30"] + sys.argv[2:]
pred = lambda r, s: (sorted(glob.glob(f"out/{S}/{r}/*/seed_{s}/predictions/*_sample_0.cif")) or [None])[0]
seeds = list(range(401, 421))


def mloss(*fs):
    for f in fs:
        try:
            v = re.findall(r"map loss after rigid refinement ([-0-9.e+]+)", open(f).read())
            if v:
                return float(v[-1])
        except OSError:
            pass
    return np.nan


def rmsd(f):
    if not f:
        return np.nan
    m = re.search(r": ([0-9.]+) A", subprocess.run(["python", "perm_rmsd.py", S, f], capture_output=True, text=True).stdout)
    return float(m.group(1)) if m else np.nan


runs, logs = {}, {}
for sg in sigmas:
    for arm, base in (("mhyb", "mhybrid"), ("pmap", "pmap")):
        tag = base if sg == "30" else f"{arm}{sg}"
        for s in seeds:
            runs[sg, arm, s] = f"map_dep_lr0.2_{tag}_s{s}"
            logs[sg, arm, s] = ([f"out/proc/{S}_{'mhyb' if arm == 'mhyb' else 'pmap'}0.2_s{s}.log"] if sg == "30"
                                else [f"out/sweep/{S}_{arm}{sg}_s{s}.log"])
keys = list(runs)
with ThreadPoolExecutor(8) as ex:
    R = dict(zip(keys, ex.map(rmsd, [pred(runs[k], k[2]) for k in keys])))
L = {k: mloss(*logs[k]) for k in keys}
print(f"{S}: map restart at LR 0.2, by sigma. selected = lowest final map loss (no oracle); RMSD to x* in A")
print(f"{'sigma':<7}{'arm':<6}{'selected':>9}{'RMSD':>7}{'median':>8}{'best':>7}{'<3 A':>6}")
for sg in sigmas:
    for arm in ("mhyb", "pmap"):
        r = np.array([R[sg, arm, s] for s in seeds]); l = np.array([L[sg, arm, s] for s in seeds])
        if np.isnan(l).all():
            continue
        i = int(np.nanargmin(l))
        print(f"{sg:<7}{arm:<6}{seeds[i]:>9}{r[i]:7.2f}{np.nanmedian(r):8.2f}{np.nanmin(r):7.2f}{int(np.sum(r < 3)):6d}")
