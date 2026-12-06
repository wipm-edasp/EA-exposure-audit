"""Final D4 statistics with the exact chain-level label (equals entry-level here)."""
import os
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
chain = {r["case"]: r for r in json.loads(
    (ROOT / "results/D4_membership/chain_level2.json").read_text())["rows"]}
perf = {r["case"]: r for r in json.loads(
    (ROOT / "results/D3_channel_matrix/msa225.json").read_text())}

rows = []
for cid, c in chain.items():
    p = perf.get(cid)
    cj = ROOT / "data/cases" / cid / "case.json"
    if p is None or not cj.exists():
        continue
    case = json.loads(cj.read_text())
    rows.append({"case": cid, "in": bool(c["in_index"] and c["passes_gap"]),
                 "n_heavy": case.get("n_heavy"), "n_res": case.get("n_residues"),
                 "nomsa": p.get("nomsa"), "msa": p.get("msa")})

print("cases %d, in-set %d (%.1f%%)" % (len(rows), sum(r["in"] for r in rows),
                                        100 * sum(r["in"] for r in rows) / len(rows)))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d


res = {}
for key, label in (("nomsa", "no MSA"), ("msa", "full MSA")):
    tab, g = [], {}
    for gi in (True, False):
        v = [r[key] for r in rows if r["in"] is gi and r.get(key) is not None]
        k = sum(1 for x in v if x <= 2.0)
        lo, hi = wilson(k, len(v))
        g[gi] = (k, len(v), 100 * k / len(v), lo, hi)
        tab.append([k, len(v) - k])
    p = fisher_exact(tab)[1]
    print("\n%s" % label)
    print("  in set     %2d/%3d = %5.1f%% [%.1f-%.1f]" % g[True])
    print("  not in set %2d/%3d = %5.1f%% [%.1f-%.1f]" % g[False])
    print("  gap %+.1f points, Fisher p = %.5f" % (g[True][2] - g[False][2], p))
    res[key] = {"in": g[True], "out": g[False], "gap": round(g[True][2] - g[False][2], 1),
                "p": p}

print("\ncovariates")
for k in ("n_heavy", "n_res"):
    a = [r[k] for r in rows if r["in"]]
    b = [r[k] for r in rows if not r["in"]]
    print("  %-7s in %5.1f  out %5.1f  MWU p=%.3f"
          % (k, np.median(a), np.median(b), mannwhitneyu(a, b).pvalue))

q = np.quantile([r["n_heavy"] for r in rows], [1 / 3, 2 / 3])
strata = []
for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 1e9)):
    sel = [r for r in rows if lo < r["n_heavy"] <= hi]
    a = sum(1 for r in sel if r["in"] and r["nomsa"] <= 2)
    b = sum(1 for r in sel if r["in"] and r["nomsa"] > 2)
    c = sum(1 for r in sel if not r["in"] and r["nomsa"] <= 2)
    d = sum(1 for r in sel if not r["in"] and r["nomsa"] > 2)
    strata.append((a, b, c, d))
num = sum(a * d / (a + b + c + d) for a, b, c, d in strata)
den = sum(b * c / (a + b + c + d) for a, b, c, d in strata)
or_mh = num / den
P = sum((a + d) * a * d / (a + b + c + d) ** 2 for a, b, c, d in strata)
Q = sum(((a + d) * b * c + (b + c) * a * d) / (a + b + c + d) ** 2 for a, b, c, d in strata)
R = sum((b + c) * b * c / (a + b + c + d) ** 2 for a, b, c, d in strata)
se = math.sqrt(P / num ** 2 + Q / (num * den) + R / den ** 2)
print("\nMantel-Haenszel OR (ligand-size strata) = %.2f (%.2f-%.2f)"
      % (or_mh, math.exp(math.log(or_mh) - 1.96 * se), math.exp(math.log(or_mh) + 1.96 * se)))
res["mh_or"] = {"or": round(or_mh, 2),
                "ci": [round(math.exp(math.log(or_mh) - 1.96 * se), 2),
                       round(math.exp(math.log(or_mh) + 1.96 * se), 2)]}
res["n"] = len(rows)
res["in_pct"] = round(100 * sum(r["in"] for r in rows) / len(rows), 1)
json.dump(res, open(ROOT / "results/D4_membership/final_stats.json", "w"), indent=1)
print("\nwritten final_stats.json")
