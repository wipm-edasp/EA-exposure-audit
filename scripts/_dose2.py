"""Dose via UniProt cross-references to PDB (reliable, one call per accession)."""
import os
import json
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
OUT = ROOT / "results/D4_membership/exposure_dose.json"
INDEX = ROOT / "results/D4_membership/pdb_aws.sqlite"

con = sqlite3.connect(str(INDEX))
index_ids = {r[0].lower() for r in con.execute("SELECT id FROM datapoints")}

rows = json.loads(OUT.read_text())
accs = sorted({r["accession"] for r in rows if r["accession"]})
print("accessions", len(accs), flush=True)


def pdb_ids(acc):
    url = "https://rest.uniprot.org/uniprotkb/%s.json?fields=xref_pdb" % acc
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read())
    out = set()
    for x in d.get("uniProtKBCrossReferences", []) or []:
        if x.get("database") == "PDB":
            out.add(x.get("id", "").lower())
    return out


dose = {}
for i, a in enumerate(accs):
    n = None
    for attempt in range(3):
        try:
            n = len(pdb_ids(a) & index_ids)
            break
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                n = 0
                break
            time.sleep(2)
        except Exception:
            time.sleep(1)
    dose[a] = n
    if (i + 1) % 25 == 0:
        print("done", i + 1, flush=True)

for r in rows:
    r["dose"] = dose.get(r["accession"]) if r["accession"] else None
json.dump(rows, open(OUT, "w"), indent=1)

vals = sorted(r["dose"] for r in rows if r["dose"] is not None)
print("dose n=%d min %d median %d p90 %d max %d zero in %d"
      % (len(vals), vals[0], vals[len(vals) // 2], vals[int(0.9 * len(vals))], vals[-1],
         sum(1 for v in vals if v == 0)))
