"""Chain-level check, parallel download version (resumes from cache)."""
import os
import concurrent.futures as cf
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
CIFDIR = ROOT / "structures_benchmark"
CIFDIR.mkdir(exist_ok=True)
THRESH = 10.0
cases = sorted(p.name for p in (ROOT / "data/cases").iterdir() if p.is_dir())


def fetch(pdb):
    f = CIFDIR / (pdb.upper() + ".cif")
    if f.exists() and f.stat().st_size > 5000:
        return f
    url = "https://files.rcsb.org/download/%s.cif" % pdb.upper()
    try:
        with urllib.request.urlopen(url, timeout=90) as r:
            data = r.read()
        if len(data) > 5000:
            f.write_bytes(data)
            return f
    except Exception:
        return None
    return None


pdbs = sorted({c.split("_")[0] for c in cases})
have = [p for p in pdbs if (CIFDIR / (p.upper() + ".cif")).exists()]
need = [p for p in pdbs if p not in set(have)]
print("cached", len(have), "to fetch", len(need), flush=True)
with cf.ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(fetch, need))
print("downloaded; present:", len([p for p in pdbs if (CIFDIR / (p.upper() + ".cif")).exists()]),
      flush=True)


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
    if not idx:
        return {}
    out = defaultdict(dict)
    for r in rows:
        v = r.split()
        if len(v) < len(tags) or v[idx.get("group_PDB", 0)] != "ATOM":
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
        d = float(np.linalg.norm(np.array(chain_ca[a]) - np.array(chain_ca[b])))
        w = max(w, d)
    return w


rows, missing = [], []
for cid in cases:
    pdb = cid.split("_")[0]
    case = json.loads((ROOT / "data/cases" / cid / "case.json").read_text())
    ch = sorted(case["chains"])[0]
    f = CIFDIR / (pdb.upper() + ".cif")
    if not f.exists():
        missing.append(cid)
        continue
    chains = ca_by_chain(f)
    if ch not in chains:
        missing.append(cid + ":chain")
        continue
    g = worst_gap(chains[ch])
    rows.append({"case": cid, "chain": ch, "n_ca": len(chains[ch]),
                 "worst_gap": round(g, 2), "passes": g <= THRESH})

fails = [r for r in rows if not r["passes"]]
gaps = sorted(r["worst_gap"] for r in rows)
print("evaluated", len(rows), "missing", len(missing), flush=True)
print("fail 10A:", len(fails), [f["case"] for f in fails][:10], flush=True)
print("gap median %.2f p90 %.2f max %.2f" %
      (float(np.median(gaps)), gaps[int(0.9 * len(gaps))], gaps[-1]), flush=True)
json.dump({"rows": rows, "missing": missing},
          open(ROOT / "results/D4_membership/chain_gap_check.json", "w"), indent=1)
print("written", flush=True)
