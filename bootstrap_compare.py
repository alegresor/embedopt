"""Compute-matched comparison: selection over unguided samples against selection over guided ones.

Both arms are scored by held-out c3. A budget of E network evaluations buys E/100 unguided samples or E/235 guided
ones; for each budget we resample that many, keep the highest-scoring one, and record the RMSD of the structure the
procedure hands back. The question is whether the guided curve lies below the unguided one at equal budget.

--dir selects the run directory (out/bs for run_bootstrap.sh, out/bs2 for the per-seed-delta rerun).

Usage: python bootstrap_compare.py 9I8V [--dir out/bs2] [--thresh 3.0] [--reps 20000]
"""
import argparse
import glob
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

COST = {"un": 100, "gd": 235}          # network evaluations per sample (the chain is 100 + 53 + 44 + 38)


def scores(path, prefix):
    out = {}
    try:
        for l in open(path):
            m = re.match(rf"^\s+{prefix}_s(\d+)\.cif\s+\[[^\]]*\]\s+[\d.]+\s+[+-][\d.]+ / ([+-][\d.]+)", l)
            if m:
                out[int(m.group(1))] = float(m.group(2))
    except OSError:
        pass
    return out


def pool(S, arm, d):
    files = sorted(glob.glob(f"{d}/res/{S}_{arm}_s*.cif"))
    sc = scores(f"{d}/score_{S}_{arm}.log", f"{S}_{arm}")
    seeds = [int(re.search(r"_s(\d+)\.cif$", f).group(1)) for f in files]
    keep = [i for i, s in enumerate(seeds) if s in sc and np.isfinite(sc[s])]
    if not keep:
        return np.array([]), np.array([])

    def rmsd(f):
        o = subprocess.run(["python", "perm_rmsd.py", S, f], capture_output=True, text=True).stdout
        m = re.search(r": ([0-9.]+) A", o)
        return float(m.group(1)) if m else np.nan
    with ThreadPoolExecutor(8) as ex:
        r = list(ex.map(rmsd, [files[i] for i in keep]))
    return np.array([sc[seeds[i]] for i in keep]), np.array(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--dir", default="out/bs")
    ap.add_argument("--thresh", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=20000)
    a = ap.parse_args()
    S, d = a.system, a.dir.rstrip("/")
    rng = np.random.default_rng(0)

    P = {arm: pool(S, arm, d) for arm in ("un", "gd")}
    for arm, (sc, r) in P.items():
        if len(sc) == 0:
            raise SystemExit(f"{S}: no scored {arm} samples under {d}")
        print(f"{S} {arm}: {len(sc)} samples, RMSD {np.nanmin(r):.2f}-{np.nanmax(r):.2f} A "
              f"(median {np.nanmedian(r):.2f}), {int(np.sum(r < a.thresh))} below {a.thresh:g} A")

    print(f"\n{'budget':>8}{'n_un':>6}{'n_gd':>6} | {'unguided: med [5-95%]':>26}{'P<thr':>8} | "
          f"{'guided: med [5-95%]':>26}{'P<thr':>8}")
    for E in (500, 1000, 2350, 4700, 10000):
        cells, ns = [], {}
        for arm in ("un", "gd"):
            sc, r = P[arm]
            n = E // COST[arm]
            ns[arm] = n
            if n < 1:
                cells.append((np.nan,) * 4); continue
            idx = rng.integers(0, len(sc), size=(a.reps, min(n, 10 * len(sc))))
            best = idx[np.arange(a.reps), np.argmax(sc[idx], axis=1)]
            got = r[best]
            cells.append((np.nanmedian(got), np.nanpercentile(got, 5), np.nanpercentile(got, 95),
                          float(np.mean(got < a.thresh))))
        f = lambda c: (f"{c[0]:8.2f} [{c[1]:.2f}-{c[2]:.2f}]".rjust(26) + f"{c[3]:8.1%}") if np.isfinite(c[0]) \
            else f"{'-':>26}{'-':>8}"
        print(f"{E:>8}{ns['un']:>6}{ns['gd']:>6} | {f(cells[0])} | {f(cells[1])}")
    print(f"\nPools under {d}. Sampling is with replacement, so budgets far above the pool size understate the\n"
          "spread; n is capped at 10x the pool. Costs: 100 network evaluations per unguided sample, 235 per guided.")


main()
