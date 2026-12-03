"""MSA-depleted variant of a prepared target: <ID>_d<N> keeps the first N rows (query first) of every unpaired and
paired MSA. Paired rows are truncated identically across chains, so the pairing stays consistent.

    python deplete_msa.py 9I8V 1      # query only  -> SYSTEM=9I8V_d1
    python deplete_msa.py 9I8V 32     # 32 rows     -> SYSTEM=9I8V_d32
    python deplete_msa.py 9I8V 1 --paired-only    # full unpaired MSAs, paired MSA cut to the query -> 9I8V_p1
                                                  # (chains fold from their own MSAs; no interface coevolution)

Writes msa/<ID>_minimal_d<N>/<k>/{non_pairing,pairing}.a3m, stage3a_cfgs/<ID>_d<N>_benchmark.json (same reward and
reference as <ID>) and pdb_clean/<ID>_d<N>.pdb (a copy of x*, so decoys.py / RMSD logs find it under the new name).
"""
import json, shutil, sys
from pathlib import Path

ID, N = sys.argv[1], int(sys.argv[2])
PAIRED_ONLY = "--paired-only" in sys.argv[3:]
B = Path("examples/synthetic_map_benchmark").resolve()
new = f"{ID}_{'p' if PAIRED_ONLY else 'd'}{N}"
cfg = json.load(open(B / "stage3a_cfgs" / f"{ID}_benchmark.json"))[0]


def head(src, dst, n):
    """First n records (header + sequence lines) of an a3m."""
    out, k = [], 0
    for line in Path(src).read_text().splitlines():
        if line.startswith(">"):
            k += 1
            if k > n:
                break
        out.append(line)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n")
    return k if k <= n else n


for k, s in enumerate(cfg["sequences"]):
    p = s.get("proteinChain")
    if not p or not p.get("unpairedMsaPath"):
        continue
    d = B / "msa" / f"{ID}_minimal_{new[len(ID) + 1:]}" / str(k)
    if PAIRED_ONLY:                                    # unpaired MSA untouched
        nu = sum(l.startswith(">") for l in Path(p["unpairedMsaPath"]).read_text().splitlines())
    else:
        nu = head(p["unpairedMsaPath"], d / "non_pairing.a3m", N)
        p["unpairedMsaPath"] = str(d / "non_pairing.a3m")
    msg = f"chain {k} ({len(p['sequence'])} aa): unpaired {nu}"
    if p.get("pairedMsaPath"):
        npair = head(p["pairedMsaPath"], d / "pairing.a3m", N)
        p["pairedMsaPath"] = str(d / "pairing.a3m")
        msg += f", paired {npair}"
    print(msg)
cfg["name"] = f"{new}_embedopt_0.1_5A"
json.dump([cfg], open(B / "stage3a_cfgs" / f"{new}_benchmark.json", "w"), indent=2)
shutil.copy(B / "pdb_clean" / f"{ID}.pdb", B / "pdb_clean" / f"{new}.pdb")
print(f"wrote {new}_benchmark.json and pdb_clean/{new}.pdb")
