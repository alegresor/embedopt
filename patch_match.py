"""Residue-number atom matching for moments/invariants.py (match_atoms): robust to unmodeled loops in x* and cofactors.

    python patch_match.py        # edits moments/invariants.py in place (backup invariants.py.bak2)

Keys: polymer atoms 'p<chain ordinal>:<res_id - first res_id of the chain>:<atom name>' (chains in order of appearance,
so x*'s chain order must follow the Protenix sequence order, as make_target.py writes it; numbering offsets survive
gaps because residue numbers do), ligand atoms 'l<res name>#<instance of that name>:<atom name>'. For gap-free
single-chain targets the matching is the same as before.
"""
import shutil
from pathlib import Path

P = Path("moments/invariants.py")
s = P.read_text()
old = '''def atom_keys(a):
    """'residue ordinal:atom name' for each atom; the residue ordinal counts residues in chain order."""
    starts = bs.get_residue_starts(a)
    res = np.searchsorted(starts, np.arange(len(a)), side="right") - 1
    return [f"{r}:{n}" for r, n in zip(res, a.atom_name)]'''
new = '''def atom_keys(a):
    """Polymer atoms 'p<chain ordinal>:<res_id - first res_id>:<atom name>' (robust to unmodeled loops), ligand atoms
    'l<res name>#<instance>:<atom name>'."""
    poly = bs.filter_amino_acids(a) | bs.filter_nucleotides(a)
    keys = [None] * len(a)
    for ci, c in enumerate(dict.fromkeys(a.chain_id[poly])):
        m = np.flatnonzero(poly & (a.chain_id == c))
        r0 = a.res_id[m].min()
        for i in m:
            keys[i] = f"p{ci}:{a.res_id[i] - r0}:{a.atom_name[i]}"
    count, seen = {}, {}
    for i in np.flatnonzero(~poly):
        rk = (a.chain_id[i], a.res_id[i], a.res_name[i])
        if rk not in seen:
            count[a.res_name[i]] = count.get(a.res_name[i], -1) + 1
            seen[rk] = count[a.res_name[i]]
        keys[i] = f"l{a.res_name[i]}#{seen[rk]}:{a.atom_name[i]}"
    return keys'''
if s.count(old) != 1:
    raise SystemExit("atom_keys not found exactly once (already patched, or the file differs)")
shutil.copy(P, str(P) + ".bak2")
P.write_text(s.replace(old, new))
print(f"patched {P} (backup {P}.bak2)")
