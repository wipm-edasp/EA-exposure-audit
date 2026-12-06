"""Resolve the four chains whose author id differs from the label id, by CA count."""
import os
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
CIFDIR = ROOT / "structures_benchmark"
OUT = ROOT / "results/D4_membership/chain_gap_check.json"
d = json.loads(OUT.read_text())
todo = [m.split(":")[0] for m in d["missing"]]
print("to resolve", todo)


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
    idx = {t: i for i, t in enumerate(tags)}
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
        out[v[idx["label_asym_id"]]][int(sid)] = [
            float(v[idx["Cartn_x"]]), float(v[idx["Cartn_y"]]), float(v[idx["Cartn_z"]])]
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def worst_gap(chain_ca):
    ids = list(chain_ca)
    w = 0.0
    for a, b in zip(ids, ids[1:]):
        if b - a != 1:
            continue
        w = max(w, float(np.linalg.norm(np.array(chain_ca[a]) - np.array(chain_ca[b]))))
    return w


for cid in todo:
    pdb = cid.split("_")[0]
    case = json.loads((ROOT / "data/cases" / cid / "case.json").read_text())
    ch = sorted(case["chains"])[0]
    want = len(case["ca"][ch])
    chains = ca_by_chain(CIFDIR / (pdb.upper() + ".cif"))
    cand = [k for k, v in chains.items() if len(v) == want]
    if not cand:
        cand = sorted(chains, key=lambda k: -len(chains[k]))[:1]
    ch2 = cand[0]
    g = worst_gap(chains[ch2])
    d["rows"].append({"case": cid, "chain": ch2, "n_ca": len(chains[ch2]),
                      "worst_gap": round(g, 2), "passes": g <= 10.0})
    print(" ", cid, "->", ch2, "n_ca", len(chains[ch2]), "gap %.2f" % g)

d["missing"] = []
OUT.write_text(json.dumps(d, indent=1))
gaps = sorted(r["worst_gap"] for r in d["rows"])
print("total", len(d["rows"]), "fail", sum(1 for r in d["rows"] if not r["passes"]),
      "max gap %.2f" % gaps[-1])
