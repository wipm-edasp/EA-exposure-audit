"""Mantel-Haenszel strata with the final (entry=chain) labels, for the D4 SI."""
import os
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
chain = {r["case"]: r for r in json.loads((ROOT / "results/D4_membership/chain_level2.json").read_text())["rows"]}
perf = {r["case"]: r for r in json.loads((ROOT / "results/D3_channel_matrix/msa225.json").read_text())}

rows = []
for cid, c in chain.items():
    p = perf.get(cid)
    cj = ROOT / "data/cases" / cid / "case.json"
    if p is None or not cj.exists():
        continue
    case = json.loads(cj.read_text())
    rows.append({"in": bool(c["in_index"]), "n_heavy": case["n_heavy"],
                 "ok": p["nomsa"] <= 2.0})

print("n =", len(rows))
q = np.quantile([r["n_heavy"] for r in rows], [1 / 3, 2 / 3])
print("tertile edges: %.1f, %.1f" % (q[0], q[1]))
strata = []
for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 1e9)):
    sel = [r for r in rows if lo < r["n_heavy"] <= hi]
    a = sum(1 for r in sel if r["in"] and r["ok"])
    b = sum(1 for r in sel if r["in"] and not r["ok"])
    c = sum(1 for r in sel if not r["in"] and r["ok"])
    d = sum(1 for r in sel if not r["in"] and not r["ok"])
    strata.append((len(sel), a, b, c, d))
    print("  n=%3d  in %d/%d  out %d/%d  OR=%.2f" %
          (len(sel), a, a + b, c, c + d, (a * d) / (b * c) if b * c else float("inf")))

num = sum(a * d / (a + b + c + d) for _, a, b, c, d in strata)
den = sum(b * c / (a + b + c + d) for _, a, b, c, d in strata)
or_mh = num / den
P = sum((a + d) * a * d / (a + b + c + d) ** 2 for _, a, b, c, d in strata)
Q = sum(((a + d) * b * c + (b + c) * a * d) / (a + b + c + d) ** 2 for _, a, b, c, d in strata)
R = sum((b + c) * b * c / (a + b + c + d) ** 2 for _, a, b, c, d in strata)
se = math.sqrt(P / num ** 2 + Q / (num * den) + R / den ** 2)
print("MH OR %.2f (%.2f-%.2f)" % (or_mh, math.exp(math.log(or_mh) - 1.96 * se),
                                  math.exp(math.log(or_mh) + 1.96 * se)))
