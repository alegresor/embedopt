"""CA/P RMSD after superposition, minimized over permutations of chains with identical sequences.

    python perm_rmsd.py <SYSTEM> <prediction.cif> [...]       (x* = examples/synthetic_map_benchmark/pdb_clean/SYSTEM.pdb)

Chains are grouped by sequence in x* and in the prediction; every assignment that maps each prediction chain to an
x* chain of the same sequence is tried (product of permutations within groups), residues are matched by offset from
the chain's first residue, and the minimum RMSD over assignments is reported with the order-based one for comparison.
"""
import itertools, sys
import numpy as np
import biotite.structure as bs
import biotite.structure.io as bio


def load(p):
    a = bio.load_structure(p)
    a = a[0] if isinstance(a, bs.AtomArrayStack) else a
    return a[(a.atom_name == "CA") | (a.atom_name == "P")]


def chains(a):
    """chain -> {residue offset from the chain's first residue: (res_name, CA/P coordinate)}"""
    out = {}
    for c in dict.fromkeys(a.chain_id):
        m = a[a.chain_id == c]
        out[c] = {int(r - m.res_id.min()): (n, xyz) for r, n, xyz in zip(m.res_id, m.res_name, m.coord)}
    return out


def kabsch_rmsd(P, Q):
    P0, Q0 = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((P0 @ R - Q0) ** 2).sum(1).mean()))


def same(xc, pc):
    """Same sequence: >90% identical residue names at the common residue offsets (robust to gaps in x*)."""
    common = set(xc) & set(pc)
    return len(common) >= 0.5 * len(xc) and sum(xc[i][0] == pc[i][0] for i in common) > 0.9 * len(common)


def best(x, p):
    X, Pc = chains(x), chains(p)
    allc = list(X)
    cand_all = {xc: [pc for pc in Pc if same(X[xc], Pc[pc])] for xc in allc}
    unmatched = [xc for xc in allc if not cand_all[xc]]          # e.g. DNA built generically in a low-resolution model
    xk = [xc for xc in allc if cand_all[xc]]
    cand = [cand_all[xc] for xc in xk]                            # each matched x* chain -> a prediction chain
    results = []
    for assign in itertools.product(*cand):
        if len(set(assign)) != len(assign):
            continue
        P, Q = [], []
        for xc, pc in zip(xk, assign):
            common = sorted(set(X[xc]) & set(Pc[pc]))
            P += [Pc[pc][i][1] for i in common]; Q += [X[xc][i][1] for i in common]
        if len(P) > 10:
            results.append((kabsch_rmsd(np.array(P), np.array(Q)), assign, len(P)))
    return (min(results) if results else None), unmatched


if __name__ == "__main__":
    sys_ = sys.argv[1]
    x = load(f"examples/synthetic_map_benchmark/pdb_clean/{sys_}.pdb")
    for f in sys.argv[2:]:
        r, un = best(x, load(f))
        skip = f"; x* chains left out (no same-sequence prediction chain): {''.join(map(str, un))}" if un else ""
        print(f"{f.split('/')[-1]}: " + (f"{r[0]:.2f} A over {r[2]} CA/P, prediction chains for x* chains: {''.join(r[1])}{skip}"
              if r else f"no match{skip}"), flush=True)