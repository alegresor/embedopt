"""Pack two independent simulated stacks into one file that `real_data compare` can read.

`moments.image_data stack` writes pooled, already-debiased moments with no half-split, while `compare` expects the
keys `real_data stack` writes: L_img, pixel, the pooled a/c2/c3 and the per-half h0_*/h1_*. Two simulations of the
same system with different seeds are independent, so each becomes one half and their n-weighted mean is the pooled
estimate. No sum_s2 is written, so `compare` skips the noise recalibration (image_data has already debiased).

Usage: python sim_halves.py out/oracle/8AHU_A/moments_N100000.npz out/oracle/8AHU_A_b/moments_N100000.npz \
           out/oracle/8AHU_A/sim.json out/real/8AHU_A_sim.npz
"""
import json
import sys

import numpy as np

h0, h1, simjson, out = sys.argv[1:5]
A, B = dict(np.load(h0)), dict(np.load(h1))
for k in ("kappa", "shells3", "L", "nb3", "Q3"):
    if not np.array_equal(A[k], B[k]):
        raise SystemExit(f"the two stacks disagree on {k}")
m = json.load(open(simjson))
nA, nB = float(A["n_images"]), float(B["n_images"])
D = {k: A[k] for k in ("kappa", "shells3", "L", "nb3", "Q3")}
D["L_img"], D["pixel"], D["n_images"] = np.int64(m["L"]), np.float64(m["pixel"]), np.int64(nA + nB)
D["sigma2"] = (nA * A["sigma2"] + nB * B["sigma2"]) / (nA + nB)
for k in ("a", "c2", "c3"):
    D[k] = (nA * A[k] + nB * B[k]) / (nA + nB)          # n-weighted mean of two independent estimates
    D[f"h0_{k}"], D[f"h1_{k}"] = A[k], B[k]
np.savez(out, **D)
print(f"{out}: {int(nA)} + {int(nB)} images, halves from {h0} and {h1}")
