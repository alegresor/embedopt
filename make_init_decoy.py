"""Folded-but-misassembled starting structure for partial diffusion: a correct Protenix prediction with one protein
chain (and the ligand chains bound to it) rigidly rotated about its centroid. Keeps Protenix's own atom layout, so it
can be used as INIT for `make run ... INIT=<cif> SIGMA0=<A>`.

    python make_init_decoy.py <prediction.cif> <protein chain ordinal (0-based)> <angle deg> <out.cif> [--seed 0]

Ligand chains whose centroid is closer to the moved chain than to any other protein chain move with it.
"""
import sys
import numpy as np
import biotite.structure as bs
import biotite.structure.io.pdbx as pdbx

src, k, ang, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
f = pdbx.CIFFile.read(src)
a = pdbx.get_structure(f, model=1)
poly = bs.filter_amino_acids(a) | bs.filter_nucleotides(a)
pchains = list(dict.fromkeys(a.chain_id[poly]))
mv = pchains[k]
cent = {c: a.coord[poly & (a.chain_id == c)].mean(0) for c in pchains}
move = a.chain_id == mv
for c in dict.fromkeys(a.chain_id[~poly]):
    m = (a.chain_id == c) & ~poly
    x = a.coord[m].mean(0)
    if min(cent, key=lambda p: np.linalg.norm(cent[p] - x)) == mv:
        move |= a.chain_id == c
u = np.random.default_rng(seed).standard_normal(3); u /= np.linalg.norm(u)
th = np.deg2rad(ang)
K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
c0 = a.coord[move].mean(0)
a.coord[move] = (a.coord[move] - c0) @ R.T + c0
g = pdbx.CIFFile()
pdbx.set_structure(g, a)
g.write(out)
print(f"moved chain {mv} (+{len(set(a.chain_id[move])) - 1} ligand chains, {move.sum()} atoms) by {ang:g} deg about "
      f"axis {np.round(u, 3)}; wrote {out}")
