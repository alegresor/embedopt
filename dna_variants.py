"""Variants of a deposited model that move or remove its nucleic-acid chains, to measure how much the image moments
see the DNA at all. Rotations are about the duplex's own centre of mass, so the protein and the duplex's internal
geometry are untouched and only the duplex's pose changes; the 180 degree variant is the end-to-end flip the prior
produces on 8A93 and (partly) on 8A8J.

Usage: python dna_variants.py 8A8J out/variants
Writes <out>/<SYS>_intact.cif, _nodna.cif, _rot060.cif, _rot120.cif, _rot180.cif, _shift10.cif and prints the
fraction of the model's electrons that sit in the nucleic-acid chains (the quantity the moments weight by).
"""
import os
import sys

import biotite.structure as bs
import biotite.structure.io as bio
import numpy as np

Z = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16, "MG": 12, "ZN": 30, "MN": 25, "CA": 20, "FE": 26}


def rotation(axis, deg):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def main():
    S, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    a = bio.load_structure(f"examples/synthetic_map_benchmark/pdb_clean/{S}.pdb")
    a = a[0] if hasattr(a, "stack_depth") else a
    nuc = bs.filter_nucleotides(a)
    e = np.array([Z.get(str(x).upper(), 6) for x in a.element], float)
    print(f"{S}: {len(a)} atoms, {int(nuc.sum())} nucleic ({sorted(set(a.chain_id[nuc]))}); "
          f"nucleic electrons {e[nuc].sum() / e.sum():.1%} of the total")
    if not nuc.any():
        raise SystemExit("no nucleic-acid chains")

    # principal axis of the duplex: rotating about it changes the pose least, so it is the hardest case for the moments
    c = a.coord[nuc].mean(0)
    _, _, V = np.linalg.svd(a.coord[nuc] - c)
    paths = []
    for name, f in [("intact", None), ("nodna", "drop"), ("rot060", 60.0), ("rot120", 120.0), ("rot180", 180.0),
                    ("shift10", "shift")]:
        b = a.copy()
        if f == "drop":
            b = b[~nuc]
        elif f == "shift":
            b.coord[nuc] = b.coord[nuc] + 10.0 * V[0]
        elif f is not None:
            b.coord[nuc] = (b.coord[nuc] - c) @ rotation(V[2], f).T + c       # about the duplex's short axis
        p = f"{out}/{S}_{name}.cif"
        bio.save_structure(p, b)
        paths.append(p)
        d = np.nan if f == "drop" else float(np.sqrt(((b.coord[nuc] - a.coord[nuc]) ** 2).sum(1).mean()))
        print(f"  {name:<8} {len(b):5d} atoms, DNA moved {d:6.1f} A -> {p}")
    print("\nscore them with: --model " + " ".join(paths))


main()
