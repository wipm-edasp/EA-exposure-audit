"""Availability scan for the pose-swap design: how many benchmark complexes have a
pre-cutoff sibling structure with the same UniProt accession and the same ligand code?"""
import os
import json, ssl, urllib.request, urllib.error
from pathlib import Path
import importlib.util

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
OUT = Path(os.environ.get("D4_OUT", "out")).resolve(); OUT.mkdir(parents=True, exist_ok=True)
CTX = ssl._create_unverified_context()
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"

def http(url, data=None, timeout=30):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          "User-Agent": "scan/1.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()

def T(a, v, op="exact_match"):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": a, "operator": op, "value": v}}

def count_siblings(acc, lig):
    u = T("rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", acc)
    l = T("rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", lig)
    d = T("rcsb_accession_info.initial_release_date", "2021-09-29T00:00:00Z", "less_or_equal")
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [u, l, d]},
         "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": 40}}}
    try:
        r = json.loads(http(SEARCH, json.dumps(q).encode()))
        return [x["identifier"].lower() for x in r.get("result_set", [])], r.get("total_count")
    except Exception as e:
        return [], f"{type(e).__name__}"

dose = {m["case"]: m for m in json.load(open(ROOT / "results/D4_membership/exposure_dose.json"))}
rows = []
for cdir in sorted((ROOT / "data/cases").iterdir()):
    if not cdir.is_dir():
        continue
    cid = json.loads((cdir / "case.json").read_text())["id"]
    pdb, lig = cid.split("_", 1)
    m = dose.get(cid) or {}
    if not m.get("accession"):
        continue
    sibs, tot = count_siblings(m["accession"], lig)
    sibs = [s for s in sibs if s != pdb.lower()]
    rows.append(dict(case=cid, acc=m["accession"], lig=lig, dose=m.get("dose"),
                     n_total=tot, n_sib=len(sibs), sibs=sibs[:5]))
    print(f"{cid:14s} dose={str(m.get('dose')):>5} total={str(tot):>4} sibs={len(sibs):2d} {sibs[:3]}", flush=True)

json.dump(rows, open(OUT / "pose_swap_availability.json", "w"), indent=2)
have = [r for r in rows if r["n_sib"] > 0]
print(f"\ncases scanned {len(rows)}; with >=1 same-protein-same-ligand pre-cutoff sibling: "
      f"{len(have)} ({100*len(have)/len(rows):.1f}%)")
print(f"with >=2 siblings: {sum(1 for r in have if r['n_sib']>=2)}")
