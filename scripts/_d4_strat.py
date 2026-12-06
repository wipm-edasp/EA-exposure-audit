"""D4: three-way stratification of the template benchmark by training-set membership.

  in_set    released <= 2021-09-29 and present in the OpenFold3 PDB index
  excluded  released <= 2021-09-29 but absent from the index (removed by preprocessing)
  post_cut  released after 2021-09-29 (cannot be in the index by construction)

Accuracy = fraction of cases with ligand RMSD <= 2 A.
"""
import os
import json
import sqlite3
from pathlib import Path

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
OUT = ROOT / "results/D4_membership"
CUT = "2021-09-29"

con = sqlite3.connect(str(OUT / "pdb_aws.sqlite"))
cur = con.cursor()
rel = {i.lower(): d for i, d in cur.execute("SELECT id, release_date FROM datapoints")}
print("index", len(rel), "range", min(rel.values()), max(rel.values()))

cases = json.loads((ROOT / "E_template/leakage.json").read_text())
dates = json.loads((OUT / "benchmark_release_dates.json").read_text())


def rate(vals, cut=2.0):
    v = [x for x in vals if x is not None]
    if not v:
        return None, 0
    return 100 * sum(1 for x in v if x <= cut) / len(v), len(v)


groups = {"in_set": [], "excluded": [], "post_cut": []}
unknown = []
for c in cases:
    pid = c["case"].split("_")[0]
    low = pid.lower()
    c2 = dict(c, pdb=low, release=rel.get(low) or dates.get(pid.upper(), ""))
    if low in rel:
        groups["in_set"].append(c2)
    elif c2["release"] and c2["release"] > CUT:
        groups["post_cut"].append(c2)
    elif c2["release"]:
        groups["excluded"].append(c2)
    else:
        unknown.append(c2)

print("groups:", {k: len(v) for k, v in groups.items()}, "unknown", len(unknown))
res = {"cut": CUT, "n_index": len(rel), "groups": {},
       "unknown_cases": [c["case"] for c in unknown]}

hdr = "%-10s %4s %7s %7s %7s %7s %6s"
print("\n" + hdr % ("group", "n", "nomsa", "tpl", "gain", "msa", "n_tpl"))
for g, rows in groups.items():
    a, na = rate([r.get("nomsa") for r in rows])
    b, nb = rate([r.get("tpl") for r in rows])
    m, nm = rate([r.get("msa") for r in rows])
    gain = (b - a) if (a is not None and b is not None) else None
    ntp = sorted(r["n_tpl"] for r in rows if r.get("n_tpl") is not None)
    res["groups"][g] = {
        "n": len(rows), "nomsa": a, "nomsa_n": na, "tpl": b, "tpl_n": nb,
        "gain": gain, "msa": m, "msa_n": nm,
        "median_n_tpl": ntp[len(ntp) // 2] if ntp else None,
        "release_range": [min((r["release"] for r in rows if r["release"]), default=""),
                          max((r["release"] for r in rows if r["release"]), default="")],
        "cases": [r["case"] for r in rows],
    }
    print(hdr % (g, len(rows),
                 "%.1f" % a if a is not None else "-",
                 "%.1f" % b if b is not None else "-",
                 "%+.1f" % gain if gain is not None else "-",
                 "%.1f" % m if m is not None else "-",
                 res["groups"][g]["median_n_tpl"]))

never = groups["post_cut"] + groups["excluded"]
a, _ = rate([r.get("nomsa") for r in never])
b, _ = rate([r.get("tpl") for r in never])
m, _ = rate([r.get("msa") for r in never])
res["never"] = {"n": len(never), "nomsa": a, "tpl": b, "gain": (b - a) if a and b else None, "msa": m}
print("\nnever-trained (post_cut+excluded): n=%d nomsa %.1f%% tpl %.1f%% gain %+.1f msa %s"
      % (len(never), a or -1, b or -1, (b - a) if (a and b) else -1,
         "%.1f" % m if m else "-"))

post = sum(1 for d in rel.values() if d > CUT)
res["index_post_cut"] = post
print("index entries after cut:", post, "(must be 0)")
(OUT / "stratified.json").write_text(json.dumps(res, indent=1))
print("written", OUT / "stratified.json")
