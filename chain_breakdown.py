"""Where a prediction's error sits, chain by chain.

For each model, take perm_rmsd's best chain assignment, then report per x* chain:
  place = RMSD of that chain after superposing the WHOLE complex (how badly the chain is placed), and
  fold  = RMSD of that chain after superposing THAT CHAIN alone (how badly its own shape is predicted),
plus, for each chain, the rigid motion that carries its own frame to the whole-complex frame: a rotation angle and a
translation, i.e. how the chain sits relative to the rest. A chain with small `fold` and large `place` is predicted
correctly but put in the wrong place; a large `fold` means the chain itself is wrong.

Usage: python chain_breakdown.py 8A93 out/sel/8A93_s4*.cif
"""
import itertools
import sys

import numpy as np

import perm_rmsd as pr


def kabsch(P, Q):
    """R, t with P @ R + t ~ Q (proper rotation), and the resulting RMSD."""
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, cq - cp @ R, float(np.sqrt((((P - cp) @ R - (Q - cq)) ** 2).sum(1).mean()))


def matched(X, Pc, assign, xk):
    """{x* chain: (prediction coords, x* coords)} for the aligned residues of each chain."""
    out = {}
    for xc, pc in zip(xk, assign):
        ij = pr.align(X[xc][0], Pc[pc][0])
        out[xc] = (np.array([Pc[pc][1][j] for _, j in ij]), np.array([X[xc][1][i] for i, _ in ij]))
    return out


def main():
    S = sys.argv[1]
    x = pr.load(f"examples/synthetic_map_benchmark/pdb_clean/{S}.pdb")
    X = pr.chains(x)
    nuc = {c: bool(set(X[c][0]) <= set("ACGTU")) for c in X}
    size = {c: len(X[c][0]) for c in X}
    print(f"{S} chains: " + ", ".join(f"{c}{'(nuc)' if nuc[c] else ''}:{size[c]}" for c in X))
    print(f"{'model':<22}{'total':>7}  " + "".join(f"{c + ' place/fold':>18}" for c in X))
    rows = {}
    for f in sys.argv[2:]:
        Pc = pr.chains(pr.load(f))
        cand = {xc: [pc for pc in Pc if pr.same(X[xc], Pc[pc])] for xc in X}
        xk = [xc for xc in X if cand[xc]]
        best = None
        for assign in itertools.product(*[cand[xc] for xc in xk]):
            if len(set(assign)) != len(assign):
                continue
            m = matched(X, Pc, assign, xk)
            P = np.concatenate([m[c][0] for c in xk]); Q = np.concatenate([m[c][1] for c in xk])
            r = kabsch(P, Q)[2]
            if best is None or r < best[0]:
                best = (r, assign, m)
        tot, assign, m = best
        P = np.concatenate([m[c][0] for c in xk]); Q = np.concatenate([m[c][1] for c in xk])
        Rg, tg, _ = kabsch(P, Q)
        cells, rel = "", {}
        for c in X:
            if c not in m:
                cells += f"{'-':>18}"; continue
            p, q = m[c]
            place = float(np.sqrt(((p @ Rg + tg - q) ** 2).sum(1).mean()))
            Rc, tc, fold = kabsch(p, q)
            ang = np.degrees(np.arccos(np.clip((np.trace(Rc.T @ Rg) - 1) / 2, -1, 1)))      # own frame vs global frame
            shift = float(np.linalg.norm(p.mean(0) @ Rg + tg - q.mean(0)))
            cells += f"{place:9.1f}/{fold:<8.1f}"
            rel[c] = (place, fold, ang, shift)
        name = f.split("/")[-1].replace(".cif", "")
        print(f"{name:<22}{tot:7.2f}  {cells}")
        rows[name] = rel
    print(f"\n{'model':<22}" + "".join(f"{c + ' rot/shift':>18}" for c in X))
    for n, rel in rows.items():
        print(f"{n:<22}" + "".join(f"{rel[c][2]:8.0f}/{rel[c][3]:<9.1f}" if c in rel else f"{'-':>18}" for c in X))


main()
