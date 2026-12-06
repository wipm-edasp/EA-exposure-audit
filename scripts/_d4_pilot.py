"""D4 pilot: membership of benchmark complexes in the open OpenFold3 training set,
and whether membership predicts accuracy.

Index: s3://openfold3-data/portal_indexes/pdb.sqlite, `datapoints.id` = 4-char PDB code,
release dates 1976 to 2021-09-29 (the AF3 cut).
"""
import os
import csv
import json
import sqlite3
from pathlib import Path
import statistics as st

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
OUT = ROOT / "results/D4_membership"
DB = OUT / "pdb.sqlite"

con = sqlite3.connect(str(DB))
cur = con.cursor()
cur.execute("SELECT COUNT(*) FROM datapoints")
print("index rows", cur.fetchone()[0])
cur.execute("SELECT MIN(release_date), MAX(release_date) FROM datapoints")
print("release range", cur.fetchone())
members = {r[0].lower() for r in cur.execute("SELECT id FROM datapoints")}
print("unique ids", len(members))


def pdbid(case):
    return case.split("_")[0].lower()


def rate(vals, cut=2.0):
    v = [x for x in vals if x is not None]
    return (100 * sum(1 for x in v if x <= cut) / len(v), len(v)) if v else (None, 0)


res = {"n_index": len(members)}

# --- W3 benchmark: membership and accuracy split
w3 = json.loads((ROOT / "E_template/scaled.json").read_text())
seen = [r for r in w3 if pdbid(r["case"]) in members]
unseen = [r for r in w3 if pdbid(r["case"]) not in members]
print("W3 benchmark: n=%d seen=%d unseen=%d" % (len(w3), len(seen), len(unseen)))
for arm in ("nomsa", "tpl"):
    a, na = rate([r[arm] for r in seen])
    b, nb = rate([r[arm] for r in unseen])
    print("  %-6s seen %.1f%% (n=%d)  unseen %.1f%% (n=%d)"
          % (arm, a if a is not None else -1, na, b if b is not None else -1, nb))
    res["w3_" + arm] = {"seen_rate": a, "seen_n": na, "unseen_rate": b, "unseen_n": nb}
res["w3_n"] = len(w3)
res["w3_seen"] = len(seen)

# --- water census 1,200
cen = json.loads((ROOT / "results/water_census/census_1200.json").read_text())
cids = {r["id"].lower() for r in cen["rows"]}
hit = sorted(i for i in cids if i in members)
print("census: n=%d in training set=%d (%.1f%%)" % (len(cids), len(hit), 100 * len(hit) / len(cids)))
res["census_n"] = len(cids)
res["census_seen"] = len(hit)

# --- prospective set: must be absent
prov = ROOT / "deposit/NCS_template_2026-11-17/manifest_prospective.csv"
if prov.exists():
    pids = sorted({r["entry"].lower() for r in csv.DictReader(open(prov)) if r.get("entry")})
    ph = [i for i in pids if i in members]
    print("prospective: n=%d in training set=%d (%.1f%%) [expect 0]"
          % (len(pids), len(ph), 100 * len(ph) / max(len(pids), 1)))
    res["prospective_n"] = len(pids)
    res["prospective_seen"] = len(ph)

json.dump(res, open(OUT / "pilot.json", "w"), indent=1)
print("written", OUT / "pilot.json")
