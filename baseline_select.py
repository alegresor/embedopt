"""Selection baselines on the unguided samples: the model's own confidence (ranking score, ipTM) against held-out
c3 at the fitted particle centre. All three pick one of the 20 seeds without the reference; the RMSD columns say
which was right. This is the comparison a reviewer asks for: does the moment score beat what the model already gives
you for free?
Usage: python baseline_select.py 13FN 13FO 9I8V 8A8J 8AHU_A 8K9Z_A 8H1I_A
"""
import glob
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

seeds = list(range(401, 421))


def conf(S, s):
    """ranking score and ipTM of the unguided sample (the base run that out/sel was copied from)."""
    for pat in (f"out/{S}/base_sel20/*/seed_{s}/predictions/*summary_confidence*.json",
                f"out/{S}/base_sel20b/*/seed_{s}/predictions/*summary_confidence*.json",
                f"out/{S}/base/*/seed_{s}/predictions/*summary_confidence*.json",
                f"out/{S}/base_sel10/*/seed_{s}/predictions/*summary_confidence*.json"):
        f = sorted(glob.glob(pat))
        if f:
            d = json.load(open(f[0]))
            return float(d.get("ranking_score", np.nan)), float(d.get("iptm", np.nan))
    return np.nan, np.nan


def c3(S, s):
    """held-out c3 of the prior at its fitted centre (the procedure's selection score)."""
    for p in (f"out/proc/score_{S}_prior.log", f"out/array2/score_{S}_prior.log"):
        try:
            for l in open(p):
                m = re.match(rf"^\s+{S}_prior_s{s}\.cif\s+\[[^\]]*\]\s+[\d.]+\s+[+-][\d.]+ / ([+-][\d.]+)", l)
                if m:
                    return float(m.group(1))
        except OSError:
            pass
    return np.nan


def rmsd(S, s):
    o = subprocess.run(["python", "perm_rmsd.py", S, f"out/sel/{S}_s{s}.cif"], capture_output=True, text=True).stdout
    m = re.search(r": ([0-9.]+) A", o)
    return float(m.group(1)) if m else np.nan


print(f"{'target':<8}{'by rank':>18}{'by ipTM':>18}{'by c3':>18}{'best':>8}{'median':>8}")
for S in sys.argv[1:]:
    with ThreadPoolExecutor(8) as ex:
        R = np.array(list(ex.map(lambda s: rmsd(S, s), seeds)))
    C = np.array([conf(S, s) for s in seeds], float)
    M = np.array([c3(S, s) for s in seeds], float)
    cells = ""
    for v in (C[:, 0], C[:, 1], M):
        if np.isfinite(v).any():
            i = int(np.nanargmax(v))
            cells += f"  s{seeds[i]} {R[i]:7.2f} A"
        else:
            cells += f"{'-':>18}"
    print(f"{S:<8}{cells}{np.nanmin(R):8.2f}{np.nanmedian(R):8.2f}")
