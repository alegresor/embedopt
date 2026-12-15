"""CA/P RMSD after superposition, minimized over permutations of chains with identical sequences.

    python perm_rmsd.py <SYSTEM> <prediction.cif> [...]       (x* = examples/synthetic_map_benchmark/pdb_clean/SYSTEM.pdb)

Chains are grouped by sequence in x* and in the prediction; every assignment that maps each prediction chain to an
x* chain of the same sequence is tried (product of permutations within groups), residues are matched by offset from
the chain's first residue, and the minimum RMSD over assignments is reported with the order-based one for comparison.
"""
import functools, itertools, sys
import numpy as np
import biotite.structure as bs
import biotite.structure.io as bio


def load(p):
    a = bio.load_structure(p)
    a = a[0] if isinstance(a, bs.AtomArrayStack) else a
    return a[(a.atom_name == "CA") | (a.atom_name == "P")]


def chains(a):
    """chain -> (sequence as a 1-letter string, (N, 3) CA/P coordinates in residue order)"""
    out = {}
    for c in dict.fromkeys(a.chain_id):
        m = a[a.chain_id == c]
        o = np.argsort(m.res_id)
        out[c] = ("".join(CODE.get(n, "X") for n in m.res_name[o]), m.coord[o])
    return out


CODE = {**{n: c for n, c in zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(), "ARNDCQEGHILKMFPSTWYV")},
    **{n: n[-1] for n in ("DA", "DC", "DG", "DT", "DU")}, **{n: n for n in "ACGU"}}


@functools.lru_cache(maxsize=4096)
def align(s1, s2):
    """Indices (i in s1, j in s2) of the residues matched by a global alignment of the two sequences (identities only);
    unlike matching on residue offsets, this tolerates a leading/trailing residue in one of the two (modelled range,
    an extra base at a DNA strand's end) and internal gaps."""
    n, m = len(s1), len(s2)
    D = np.zeros((n + 1, m + 1))                       # Needleman-Wunsch, match 1, mismatch 0, gap -0.5
    D[0, 1:] = -0.5 * np.arange(1, m + 1); D[1:, 0] = -0.5 * np.arange(1, n + 1)
    B = np.zeros((n + 1, m + 1), np.int8); B[0, 1:], B[1:, 0] = 2, 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            v = (D[i - 1, j - 1] + (s1[i - 1] == s2[j - 1]), D[i - 1, j] - 0.5, D[i, j - 1] - 0.5)
            B[i, j] = int(np.argmax(v)); D[i, j] = v[B[i, j]]
    out, i, j = [], n, m
    while i > 0 and j > 0:
        b = B[i, j]
        if b == 0:
            i, j = i - 1, j - 1
            if s1[i] == s2[j]:
                out.append((i, j))
        elif b == 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def kabsch_rmsd(P, Q):
    P0, Q0 = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((P0 @ R - Q0) ** 2).sum(1).mean()))


def same(xc, pc):
    """Same sequence: an alignment matching >90% of the shorter chain's residues."""
    return len(align(xc[0], pc[0])) > 0.9 * min(len(xc[0]), len(pc[0]))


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
            ij = align(X[xc][0], Pc[pc][0])
            P += [Pc[pc][1][j] for _, j in ij]; Q += [X[xc][1][i] for i, _ in ij]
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