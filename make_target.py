"""Benchmark inputs for a (multi-chain) PDB entry, in the format of the synthetic-map benchmark.

    python make_target.py 7N6N          # before MSA: pdb_clean + json_minimal (+ cfg without MSA paths)
    protenix msa --input $B/json_minimal/7N6N_minimal.json --out_dir $B/msa --msa_server_mode protenix
    python make_target.py 7N6N          # after MSA: cfg with MSA paths

Input : targets/<ID>/<ID>.cif
Output: $B/pdb_clean/<ID>.pdb, $B/json_minimal/<ID>_minimal.json, $B/stage3a_cfgs/<ID>_benchmark.json

x* is cleaned as 03_clean_cif_to_pdb.py (polymer only, B = 50, no ANISOU, P1 cell = bbox + 10 A, centered), with all
polymer chains kept. moments.invariants.match_atoms pairs atoms by global residue ordinal, so x* and the prediction
must have identical residue lists: each entity is trimmed to the label_seq range modeled in every copy, the Protenix
sequence is that range, and an unmodeled residue inside it is an error.
"""
import json, sys
from pathlib import Path
import gemmi
import numpy as np

ID = sys.argv[1]
KEEP_LIG = "--keep-ligands" in sys.argv[2:]   # keep cofactors (non-polymer, non-water) in x* and add them to the JSON
GAPS = "--allow-gaps" in sys.argv[2:]          # keep internal unmodeled loops (x* lacks them; Protenix gets the full range)
MERGE = "--merge-copies" in sys.argv[2:]      # one sequence per entity (the union of its copies' modeled ranges,
# count = number of copies), instead of one per distinct modeled range. Copies of one protein that are modeled over
# different ranges (a well-ordered copy and a partly disordered one) are the same molecule, and splitting them asks
# Protenix to fold truncated fragments with nothing to anchor them: on 8A93 the 13- and 44-residue pieces of RecR come
# out perfectly folded but 25-35 A out of place. Leave it off where the copies really are different molecules (a
# protease and a peptide of its own sequence).
gaps_seen = []
B = Path("examples/synthetic_map_benchmark").resolve()
PAD = 10.0

st = gemmi.read_structure(str(Path("targets") / ID / f"{ID}.cif"))
st.setup_entities(); st.remove_hydrogens(); st.remove_alternative_conformations()
st.remove_waters() if KEEP_LIG else st.remove_ligands_and_waters()
st.remove_empty_chains()
model = st[0]

# Group chains by entity, in entity order (the order of the Protenix sequences).
ents = [e for e in st.entities if e.entity_type == gemmi.EntityType.Polymer]
groups = []
for e in ents:
    chains = [ch.name for ch in model if len(ch.get_polymer()) and ch.get_polymer().subchain_id() in e.subchains]
    if not chains: continue
    full = gemmi.one_letter_code([gemmi.Entity.first_mon(m) for m in e.full_sequence])
    seqs = {c: [r.label_seq for r in model[c].get_polymer()] for c in chains}
    # copies modeled over different ranges (e.g. a protease chain and a peptide of the same entity) become
    # separate sequences; copies with the same range share one (count = number of copies)
    byrange = {}
    for c in chains:
        byrange.setdefault((min(seqs[c]), max(seqs[c])), []).append(c)
    if MERGE and len(byrange) > 1:
        byrange = {(min(lo for lo, _ in byrange), max(hi for _, hi in byrange)): [c for cs in byrange.values() for c in cs]}
    if len(byrange) > 1:
        # merge ranges that nearly coincide (termini differing by a few residues) by intersecting them
        merged = []
        for (lo, hi), cs in sorted(byrange.items(), key=lambda kv: -(kv[0][1] - kv[0][0])):
            for m in merged:
                if min(hi, m[1]) - max(lo, m[0]) >= 0.9 * max(hi - lo, m[1] - m[0]):
                    m[0], m[1] = max(lo, m[0]), min(hi, m[1]); m[2] += cs; break
            else:
                merged.append([lo, hi, list(cs)])
        byrange = {(lo, hi): cs for lo, hi, cs in merged}
    for (lo, hi), cs in byrange.items():
        for c in cs:
            gap = sorted(set(range(lo, hi + 1)) - set(seqs[c]))
            if gap and not GAPS: sys.exit(f"entity {e.name} chain {c}: unmodeled residues {gap} inside {lo}-{hi} "
                                          f"(rerun with --allow-gaps to keep them unmodeled)")
            if gap: gaps_seen.append((c, gap))
        if "X" in full[lo - 1:hi]: sys.exit(f"entity {e.name}: non-standard residue in modeled range: {full[lo - 1:hi]}")
        pt = e.polymer_type
        kind = ("rnaSequence" if pt == gemmi.PolymerType.Rna else "dnaSequence" if pt == gemmi.PolymerType.Dna
                else "proteinChain")
        groups.append(dict(entity=e.name, chains=cs, lo=lo, hi=hi, seq=full[lo - 1:hi], full=full, kind=kind))
        print(f"entity {e.name}: chains {cs}, modeled {lo}-{hi} of {len(full)} "
              f"(dropped {lo - 1} N-term, {len(full) - hi} C-term): {full[lo - 1:hi]}")

left = [ch.name for ch in model if len(ch.get_polymer()) and ch.name not in {c for g in groups for c in g["chains"]}]
if left: sys.exit(f"polymer chains {left} not assigned to any entity")

# Trim to the common range, reorder chains by entity, uniform B, center in the P1 box.
order = [c for g in groups for c in g["chains"]]
rng = {c: (g["lo"], g["hi"]) for g in groups for c in g["chains"]}
is_lig = lambda r: r.entity_type == gemmi.EntityType.NonPolymer
for ch in model:
    for i in reversed(range(len(ch))):
        if KEEP_LIG and is_lig(ch[i]):
            continue
        if ch.name not in rng or ch[i].label_seq is None or not rng[ch.name][0] <= ch[i].label_seq <= rng[ch.name][1]:
            del ch[i]
ligs = [(ch.name, r.name) for ch in model for r in ch if is_lig(r)] if KEEP_LIG else []
for name in [ch.name for ch in model if ch.name not in order and not len(ch)]: model.remove_chain(name)
new = gemmi.Model("1")
for c in order: new.add_chain(model[c])
for c in [ch.name for ch in model if ch.name not in order]: new.add_chain(model[c])     # ligand-only chains
st.add_model(new); del st[0]
st.renumber_models()

atoms = [a for ch in st[0] for r in ch for a in r]
X = np.array([a.pos.tolist() for a in atoms])
size = X.max(0) - X.min(0) + 2 * PAD
shift = size / 2 - (X.max(0) + X.min(0)) / 2
for a, x in zip(atoms, X + shift):
    a.pos = gemmi.Position(*x); a.b_iso = 50.0; a.aniso = gemmi.SMat33f(0, 0, 0, 0, 0, 0)
st.cell = gemmi.UnitCell(*size, 90, 90, 90); st.spacegroup_hm = "P 1"
for d in ("pdb_clean", "json_minimal"): (B / d).mkdir(exist_ok=True)
st.write_pdb(str(B / "pdb_clean" / f"{ID}.pdb"))
print(f"x*: {len(order)} chains {order}, {sum(len(ch) for ch in st[0])} residues, {len(atoms)} atoms, "
      f"cell {np.round(size, 1).tolist()} A")

# Minimal JSON (MSA input) and benchmark config (copy of an existing one with this target's sequences/paths).
chains = [{g["kind"]: {"sequence": g["seq"], "count": len(g["chains"])}} for g in groups]   # protein, RNA or DNA
if ligs:
    from collections import Counter
    cnt = Counter(n for _, n in ligs)
    print("ligands kept: " + ", ".join(f"{n} x{c}" for n, c in cnt.items()))
    lig_entries = [{"ligand": {"ligand": f"CCD_{n}", "count": c}} for n, c in cnt.items()]
else:
    lig_entries = []
json.dump([{"name": f"{ID}_minimal", "sequences": chains + lig_entries}],
          open(B / "json_minimal" / f"{ID}_minimal.json", "w"), indent=2)
cfg = json.load(open(B / "stage3a_cfgs" / "8AHU_A_benchmark.json"))[0]
cfg["name"] = f"{ID}_embedopt_0.1_5A"
def a3m_query(p):
    """First sequence of an a3m (the query), insertions (lowercase) removed."""
    lines = Path(p).read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(">"))
    return "".join(c for c in lines[i + 1].strip() if not c.islower())

# MSA files per sequence: Protenix's own <ID>_minimal-update-msa.json if it lists them (any server layout), else a
# recursive search matched by query sequence: non_pairing.a3m anywhere under msa/<ID>_minimal, and pairing.a3m in the
# same folder or in complex/<k>/ (ColabFold layout).
root = B / "msa" / f"{ID}_minimal"
upd = B / "json_minimal" / f"{ID}_minimal-update-msa.json"
listed = {}
if upd.exists():
    for e in json.load(open(upd))[0].get("sequences", []):
        pc = e.get("proteinChain", {})
        if pc.get("unpairedMsaPath"):
            listed[pc["sequence"]] = (pc.get("pairedMsaPath"), pc["unpairedMsaPath"])
found, nseq = {}, {}
for f in sorted(root.glob("**/non_pairing.a3m")):            # per query, the file with the most sequences (stale
    q = a3m_query(f)                                           # query-only files from a failed search lose)
    n = sum(l.startswith(">") for l in f.read_text().splitlines())
    if n <= nseq.get(q, 0):
        continue
    k = f.parent.name
    pair = next((p for p in (f.parent / "pairing.a3m", root / "msa" / "complex" / k / "pairing.a3m") if p.exists()), None)
    found[q], nseq[q] = (str(pair) if pair else None, str(f)), n
missing = []
for k, c in enumerate(chains):
    if "proteinChain" not in c:                     # nucleic acids: no MSA (single-sequence)
        continue
    seq = c["proteinChain"]["sequence"]
    hit = listed.get(seq) if seq in listed and Path(listed[seq][1]).exists() else found.get(seq)
    if hit:
        pair, unp = hit
        c["proteinChain"]["unpairedMsaPath"] = str(Path(unp).resolve())
        if pair: c["proteinChain"]["pairedMsaPath"] = str(Path(pair).resolve())
        print(f"sequence {k} ({len(seq)} aa): MSA {Path(unp).resolve().relative_to(B)}"
              + ("" if pair else " (no paired MSA)"))
    else:
        missing.append(k)
cfg["sequences"] = chains + lig_entries
cfg["reward"]["params"].update(ref_pdb_path=str(B / "pdb_clean" / f"{ID}.pdb"),
                               ref_map_path=str(B / "synthetic_maps" / "5.0A" / f"{ID}.map"))
json.dump([cfg], open(B / "stage3a_cfgs" / f"{ID}_benchmark.json", "w"), indent=2)
print(f"wrote {ID}_minimal.json and {ID}_benchmark.json; tokens = {sum(len(g['seq']) * len(g['chains']) for g in groups)}")
if gaps_seen:
    print("WARNING internal gaps kept (x* lacks these residues, the Protenix sequence includes them): "
          + "; ".join(f"chain {c}: {g[0]}-{g[-1]} ({len(g)})" for c, g in gaps_seen)
          + ". moments/stack/compare are fine; the reward's match_atoms (residue order) is not, before guidance.")
if missing: print(f"no MSA whose query matches sequence(s) {missing}: run `protenix msa` (or check "
                  f"{B.name}/msa/{ID}_minimal/msa/*/non_pairing.a3m) and rerun this script")
