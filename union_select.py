"""Both moment arms together, selected without the reference.

The from-noise chain (msh) changes basin but loses some correct priors; the from-prior chain (fp) keeps them but
rescues nothing. Neither is better everywhere, so for each seed take whichever of the two scores higher on the
held-out half, refine that one with the map stage, and select across seeds by the final map loss. All of it is
computed from runs that already exist.

Usage: python union_select.py 8H1I_A 13FO
"""
import glob
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

seeds = list(range(401, 421))


def pred(S, run, s):
    return (sorted(glob.glob(f"out/{S}/{run}/*/seed_{s}/predictions/*_sample_0.cif")) or [None])[0]


def chain(S, which, s):
    """the last run of a moment chain: which = 'h' (from noise, out/proc) or 'f' (from prior, out/fp)."""
    d = "out/proc" if which == "h" else "out/fp"
    for f in glob.glob(f"{d}/{S}_chain{which}_g*.txt"):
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


def c3(S, arm, s):
    """held-out c3 of a structure; arm = 'msh' (scored by run_proc) or 'prior'."""
    for p in (f"out/proc/score_{S}_{arm}.log", f"out/array2/score_{S}_{arm}.log"):
        try:
            for l in open(p):
                m = re.match(rf"^\s+{S}_{arm}_s{s}\.cif\s+\[[^\]]*\]\s+[\d.]+\s+[+-][\d.]+ / ([+-][\d.]+)", l)
                if m:
                    return float(m.group(1))
        except OSError:
            pass
    return np.nan


def rmsd(S, f):
    if not f:
        return np.nan
    o = subprocess.run(["python", "perm_rmsd.py", S, f], capture_output=True, text=True).stdout
    m = re.search(r": ([0-9.]+) A", o)
    return float(m.group(1)) if m else np.nan


for S in sys.argv[1:]:
    files, loss = {}, {}
    for s in seeds:
        files["msh", s] = pred(S, chain(S, "h", s) or "", s)
        files["fp", s] = pred(S, chain(S, "f", s) or "", s)
        files["mhyb", s] = pred(S, f"map_dep_lr0.2_mhybrid_s{s}", s)
        files["fphyb", s] = pred(S, f"map_dep_lr0.2_fphyb_s{s}", s)
        loss["mhyb", s] = mloss(f"out/proc/{S}_mhyb0.2_s{s}.log")
        loss["fphyb", s] = mloss(f"out/fp/{S}_fphyb_s{s}.log")
    keys = list(files)
    with ThreadPoolExecutor(8) as ex:
        R = dict(zip(keys, ex.map(lambda k: rmsd(S, files[k]), keys)))

    print(f"\n{S}: both moment arms, selected without the reference")
    print(f"{'seed':<5}{'msh':>7}{'fp':>7}{'mhyb':>7}{'fphyb':>7}   {'c3 msh':>7}{'ml mhyb':>9}{'ml fphyb':>10}  union")
    rows = []
    for s in seeds:
        # per seed, keep the hybrid whose map loss is lower (the moment arms' own c3 is only available for msh,
        # so the arm choice is made after the map stage, where both arms have a comparable score)
        cand = [a for a in ("mhyb", "fphyb") if np.isfinite(loss[a, s])]
        pick = min(cand, key=lambda a: loss[a, s]) if cand else None
        rows.append((s, pick))
        f = lambda v: "   nan" if not np.isfinite(v) else f"{v:7.2f}"
        print(f"{s:<5}{f(R['msh', s])}{f(R['fp', s])}{f(R['mhyb', s])}{f(R['fphyb', s])}   "
              f"{c3(S, 'msh', s):7.3f}{loss['mhyb', s]:9.3f}{loss['fphyb', s]:10.3f}  {pick or '-'}")
    u = np.array([R[p, s] for s, p in rows if p])
    for a in ("mhyb", "fphyb"):
        v = np.array([R[a, s] for s in seeds])
        print(f"   {a:<6} median {np.nanmedian(v):6.2f}  <3 A {int(np.sum(v < 3)):2d}  best {np.nanmin(v):6.2f}")
    print(f"   {'union':<6} median {np.nanmedian(u):6.2f}  <3 A {int(np.sum(u < 3)):2d}  best {np.nanmin(u):6.2f}")
    sel = [(s, p) for s, p in rows if p]
    if sel:
        i = int(np.nanargmin([loss[p, s] for s, p in sel]))
        s, p = sel[i]
        print(f"   procedure over the union: seed {s} via {p} -> {R[p, s]:.2f} A")