"""Can the regime be called before any guidance is run?

tab:budget says guidance pays when the prior is wrong but close, and loses when it is right already or hopeless.
That is only useful if it can be decided in advance. The candidate rule: draw a few unguided samples, score them on
the held-out half, and read off the best c3. This compares that number with what the matched-budget experiment
actually found, and asks how few samples the call can be made from.

For each target: the best held-out c3 over the unguided pool, the fraction of the pool below the threshold, and the
matched-budget outcome. Then, over resamplings of k samples, how often the best c3 of k lands in the band that the
full pool gives -- i.e. whether k samples suffice to make the call.

Usage: python regime_predictor.py 13FO 23VW 8H1I_A 8K9Z_A [--k 3 5 10] [--thresh 3.0]
"""
import argparse
import glob
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def scored(S, arm="un"):
    """(held-out c3, RMSD) over the arm's pool, aligned."""
    files = sorted(glob.glob(f"out/bs/res/{S}_{arm}_s*.cif"))
    sc = {}
    try:
        for l in open(f"out/bs/score_{S}_{arm}.log"):
            m = re.match(rf"^\s+{S}_{arm}_s(\d+)\.cif\s+\[[^\]]*\]\s+[\d.]+\s+[+-][\d.]+ / ([+-][\d.]+)", l)
            if m:
                sc[int(m.group(1))] = float(m.group(2))
    except OSError:
        return np.array([]), np.array([])
    seeds = [int(re.search(r"_s(\d+)\.cif$", f).group(1)) for f in files]
    keep = [i for i, s in enumerate(seeds) if s in sc]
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
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--thresh", type=float, default=3.0)
    ap.add_argument("--reps", type=int, default=20000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    rows = []
    for S in a.systems:
        sc, r = scored(S)
        if len(sc) == 0:
            print(f"{S}: no scored unguided pool, skipped"); continue
        rows.append((S, sc, r))

    print(f"{'target':<9}{'n':>4}{'best c3':>9}{'c3 of best RMSD':>17}{'frac <thr':>11}{'best RMSD':>11}"
          + "".join(f"{'best c3 of ' + str(k):>15}" for k in a.k))
    for S, sc, r in rows:
        cells = ""
        for k in a.k:
            idx = rng.integers(0, len(sc), size=(a.reps, k))
            b = np.sort(sc[idx], axis=1)[:, -1]
            cells += f"{np.median(b):8.3f} [{np.percentile(b, 5):.2f}]".rjust(15)
        print(f"{S:<9}{len(sc):>4}{np.nanmax(sc):9.3f}{sc[np.nanargmin(r)]:17.3f}"
              f"{np.mean(r < a.thresh):11.1%}{np.nanmin(r):11.2f}{cells}")
    print("\nbest c3 of k: median over resamplings of k unguided samples, with the 5th percentile in brackets.\n"
          "The rule is useful only if the targets separate at small k, and if the gap to the guided regime is wider\n"
          "than the spread at that k.")


main()
