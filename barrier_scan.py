"""Finer scan of the c3 landscape along the duplex's rotation: variants of x* with the nucleic-acid chains rotated by
a range of angles about each principal axis of the duplex, to map the barrier between the correct pose and the flip.
Usage: python barrier_scan.py 8A8J out/variants/scan [axis]      (axis 0 long, 1 middle, 2 short; default 2)"""
import os, sys
import biotite.structure as bs, biotite.structure.io as bio, numpy as np

S, out = sys.argv[1], sys.argv[2]
ax = int(sys.argv[3]) if len(sys.argv) > 3 else 2
os.makedirs(out, exist_ok=True)
a = bio.load_structure(f"examples/synthetic_map_benchmark/pdb_clean/{S}.pdb")
a = a[0] if hasattr(a, "stack_depth") else a
nuc = bs.filter_nucleotides(a)
c = a.coord[nuc].mean(0)
V = np.linalg.svd(a.coord[nuc] - c)[2]
for deg in (0, 20, 40, 60, 90, 120, 140, 160, 180, 200, 240, 300):
    t = np.radians(deg); u = V[ax]; K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    b = a.copy()
    b.coord[nuc] = (b.coord[nuc] - c) @ (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K).T + c
    p = f"{out}/{S}_a{ax}d{deg:03d}.cif"; bio.save_structure(p, b)
    print(f"  {deg:3d} deg about axis {ax}: DNA moved {np.sqrt(((b.coord[nuc] - a.coord[nuc]) ** 2).sum(1).mean()):5.1f} A")
print(f"\nscore: --model {out}/{S}_a{ax}d*.cif")
