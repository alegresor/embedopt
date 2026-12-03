"""Rank EMPIAR candidates for a 'confidently wrong prior' test, from find_datasets.py's all_entries.csv.

    python screen_candidates.py --peak9c91 <guided 9C91 peak GB> [--budget 40] [--after 2021-09-30]

Keeps: deposited particle stack, single particle, <= --max-res A, soluble (no membrane markers or keywords), no
nucleic acid, multi-chain or >= 600 residues (domain arrangements to get wrong), PDB released after --after (outside
Protenix's training data, so its prior cannot be memorized), and an estimated guided-run peak <= --budget GB, from
peak ~ peak9c91 (N / 1267)^2 with N the deposited model's residue count. Writes candidates_v2.csv, prints the ranking.
Symmetric entries whose deposited model may be one copy (fewer chains than the point group order) are flagged: their
particle has more tokens than the model.
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="all_entries.csv")
ap.add_argument("--peak9c91", type=float, required=True)
ap.add_argument("--budget", type=float, default=40.0)
ap.add_argument("--after", default="2021-09-30")
ap.add_argument("--max-res", type=float, default=4.0)
a = ap.parse_args()

d = pd.read_csv(a.csv)
d["released"] = d.get("released", pd.Series("", index=d.index)).fillna("")
nmax = 1267 * np.sqrt(a.budget / a.peak9c91)
bad = "MEMBRANE|TRANSPORT|VIRUS|RIBOSOM|CHANNEL|RECEPTOR"
keep = (d.has_particles.astype(bool) & d.method.astype(str).str.contains("singleParticle")
        & (d.resolution <= a.max_res) & ~d.membrane_flag.astype(bool)
        & ~d.keywords.fillna("").str.upper().str.contains(bad) & (d.n_na_ent.fillna(0) == 0)
        & (d.n_res <= nmax) & ((d.n_chains >= 2) | (d.n_res >= 600)) & (d.released > a.after))
c = d[keep].drop_duplicates(["empiar", "pdb"]).copy()
order = {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "D2": 4, "D3": 6, "D4": 8}
c["sym_flag"] = [("model may be one copy" if order.get(str(s), 1) > 1 and n < order.get(str(s), 1) else "")
                 for s, n in zip(c.symmetry, c.n_chains)]
c["peak_est_GB"] = (a.peak9c91 * (c.n_res / 1267) ** 2).round(1)
c = c.sort_values(["released", "resolution"], ascending=[False, True])
cols = ["empiar", "pdb", "released", "resolution", "symmetry", "n_res", "n_chains", "n_protein_ent", "peak_est_GB",
        "sym_flag", "title", "imagesets"]
c[cols].to_csv("candidates_v2.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200)
print(f"{len(c)} candidates (token cap ~{nmax:.0f} for {a.budget:g} GB) -> candidates_v2.csv")
print(c[cols[:-1]].to_string(index=False))
