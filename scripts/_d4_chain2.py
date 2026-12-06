"""D4 chain-level, using the exact rule from OpenFold3's cleanup.py.

remove_chains_with_CA_gaps:
  * distances are taken between consecutive CA atoms in the atom array;
  * positions where the residue id is discontinuous (missing residues) are masked to
    NaN and therefore never trigger removal;
  * a chain is removed only if a distance between two *sequence-consecutive* CA
    atoms exceeds 10 A.

So the gap must be computed on residues whose label_seq_id differs by exactly 1.
"""
import os
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
CIF = ROOT / "results/water_census"
DB = ROOT / "results/D4_membership/pdb_aws.sqlite"
THRESH = 10.0


def ca_by_chain(path):
    tags, rows, started = [], [], False
    for line in open(path, errors="ignore"):
        s = line.rstrip("\n")
        if s.startswith("_atom_site."):
            tags.append(s.split(".", 1)[1].strip())
            continue
        if tags and not started:
            if not s.strip() or s.startswith("#"):
                continue
            started = True
        if started:
            if s.startswith("#") or s.startswith("_") or s.startswith("loop_"):
                break
            if s.strip():
                rows.append(s)
    if not tags:
        return {}
    idx = {t: i for i, t in enumerate(tags)}
    need = ("group_PDB", "label_atom_id", "label_asym_id", "label_seq_id",
            "Cartn_x", "Cartn_y", "Cartn_z")
    if any(k not in idx for k in need):
        return {}
    out = defaultdict(dict)
    for r in rows:
        v = r.split()
        if len(v) < len(tags) or v[idx["group_PDB"]] != "ATOM":
            continue
        if v[idx["label_atom_id"]] != "CA":
            continue
        sid = v[idx["label_seq_id"]]
        if not sid.isdigit():
            continue
        try:
            xyz = [float(v[idx["Cartn_x"]]), float(v[idx["Cartn_y"]]), float(v[idx["Cartn_z"]])]
        except ValueError:
            continue
        out[v[idx["label_asym_id"]]][int(sid)] = xyz
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def max_consecutive_gap(chain_ca):
    ids = list(chain_ca)
    worst = 0.0
    for a, b in zip(ids, ids[1:]):
        if b - a != 1:            # residue id discontinuous -> masked by OF3
            continue
        d = float(np.linalg.norm(np.array(chain_ca[a]) - np.array(chain_ca[b])))
        worst = max(worst, d)
    return worst


import sqlite3
con = sqlite3.connect(str(DB))
meta = {r[0].lower(): {"release": r[1], "resolution": r[2], "chain_count": r[3]}
        for r in con.execute("SELECT id, release_date, resolution, chain_count FROM datapoints")}

rows = []
for cid in sorted(p.name for p in (ROOT / "data/cases").iterdir() if p.is_dir()):
    cj = ROOT / "data/cases" / cid / "case.json"
    if not cj.exists():
        continue
    c = json.loads(cj.read_text())
    ch = sorted(c["ca"])[0]
    cifp = CIF / (cid.split("_")[0] + ".cif")
    gab = None
    if cifp.exists():
        chains = ca_by_chain(cifp)
        if ch in chains:
            gab = max_consecutive_gap(chains[ch])
    pdb = cid.split("_")[0].lower()
    m = meta.get(pdb)
    rows.append({
        "case": cid, "pdb": pdb, "in_index": m is not None,
        "chain": ch, "max_consec_gap": None if gab is None else round(gab, 1),
        "passes_gap": True if gab is None else gab <= THRESH,
        "release": (m or {}).get("release"), "resolution": (m or {}).get("resolution"),
        "chain_count": (m or {}).get("chain_count"),
    })

n = len(rows)
in_idx = [r for r in rows if r["in_index"]]
fails = [r for r in in_idx if not r["passes_gap"]]
print("cases", n, " entered", sum(1 for r in rows if r["max_consec_gap"] is None))
print("entry-level in index: %d (%.1f%%)" % (len(in_idx), 100 * len(in_idx) / n))
print("chains failing the exact CA-gap rule: %d" % len(fails))
for r in fails[:8]:
    print("   ", r["case"], "gap", r["max_consec_gap"])
chain_in = len(in_idx) - len(fails)
print("chain-level in set: %d (%.1f%%)" % (chain_in, 100 * chain_in / n))

json.dump({"summary": {"n": n, "entry_in": len(in_idx), "chain_in": chain_in,
                       "fail_gap": len(fails)}, "rows": rows},
          open(ROOT / "results/D4_membership/chain_level2.json", "w"), indent=1)
print("written chain_level2.json")
