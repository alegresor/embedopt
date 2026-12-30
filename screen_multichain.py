"""Shortlist multi-chain PDB entries for simulated targets: several chains, released after the model's training
cutoff, and small enough to run. Unlike find_datasets.py this starts from the PDB rather than from EMPIAR, because
a simulated target needs no raw data -- only a structure.

Usage: python screen_multichain.py --after 2024-09-30 --max-residues 900 --min-chains 2 --out screen.csv
Then screen_unguided.sh runs three unguided seeds on the top entries to see which ones Protenix misassembles.
"""
import argparse
import json
import time

import pandas as pd
import requests

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA = "https://data.rcsb.org/rest/v1/core/entry/"


def query(after, min_chains, max_res, limit):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_accession_info.initial_release_date", "operator": "greater", "value": after}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.experimental_method", "operator": "exact_match", "value": "EM"}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.deposited_polymer_entity_instance_count",
            "operator": "greater_or_equal", "value": min_chains}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.deposited_polymer_monomer_count", "operator": "less_or_equal",
            "value": max_res}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 4.0}},
    ]}, "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": limit},
                                                    "results_verbosity": "compact"}}
    r = requests.post(SEARCH, json=q, timeout=60)
    r.raise_for_status()
    return r.json().get("result_set", [])


def details(pid):
    r = requests.get(DATA + pid, timeout=30)
    if r.status_code != 200:
        return None
    d = r.json()
    i = d.get("rcsb_entry_info", {})
    return dict(pdb=pid,
                released=d.get("rcsb_accession_info", {}).get("initial_release_date", "")[:10],
                chains=i.get("deposited_polymer_entity_instance_count"),
                entities=i.get("polymer_entity_count"),
                residues=i.get("deposited_polymer_monomer_count"),
                resolution=(i.get("resolution_combined") or [None])[0],
                title=(d.get("struct", {}).get("title") or "")[:70])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", default="2024-09-30", help="initial release date (model training cutoff)")
    ap.add_argument("--min-chains", type=int, default=2)
    ap.add_argument("--max-residues", type=int, default=900, help="token budget: residues over all polymer chains")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="screen.csv")
    a = ap.parse_args()

    ids = query(a.after, a.min_chains, a.max_residues, a.limit)
    print(f"{len(ids)} entries match: EM, released after {a.after}, >= {a.min_chains} chains, "
          f"<= {a.max_residues} residues, <= 4 A")
    rows = []
    for k, pid in enumerate(ids):
        d = details(pid)
        if d:
            rows.append(d)
        time.sleep(0.2)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{len(ids)}")
    df = pd.DataFrame(rows)
    if len(df):
        # prefer several distinct entities (a real complex, not n copies of one chain) and a moderate size
        df["distinct"] = df["entities"].fillna(1)
        df = df.sort_values(["distinct", "residues"], ascending=[False, True])
        df.to_csv(a.out, index=False)
        print(f"\n{a.out}: {len(df)} entries\n")
        print(df[["pdb", "released", "chains", "entities", "residues", "resolution", "title"]].head(20).to_string(index=False))


main()
