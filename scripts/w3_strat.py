"""W3 optimization: does the template gain survive training exposure?

121 template-arm complexes joined to D4's membership and exposure dose.
Outputs: gain by in/out-of-index, by dose tertile, and an exposure-adjusted estimate.
"""
import csv, json, os
import numpy as np
from scipy import stats
from common import boot_diff_rate

ROOT = os.path.expanduser("~/work/nature")
ARM = f"{ROOT}/export/2026-11-23/02_D3_NMI/source_data/source_data_three_arm.csv"
MEM = f"{ROOT}/submission/D4_NCS_2026-11-24/source_data/source_data_membership.csv"
DOSE = f"{ROOT}/export/2026-11-23/08_reproduce/results/D4_membership/exposure_dose.json"
OUT = f"{ROOT}/out"
os.makedirs(OUT, exist_ok=True)


def f(x):
    try:
        return float(x)
    except Exception:
        return None


mem = {r["case"]: r for r in csv.DictReader(open(MEM, encoding="utf-8"))}
dose = {d["case"]: d.get("dose") for d in json.load(open(DOSE, encoding="utf-8"))}
rows = []
for r in csv.DictReader(open(ARM, encoding="utf-8")):
    m = mem.get(r["case"])
    if not m:
        continue
    rows.append(dict(case=r["case"], base=f(r["no_msa_A"]), tpl=f(r["templates_A"]),
                     msa=f(r["full_msa_A"]), inidx=int(m["in_training_set"]),
                     dose=dose.get(r["case"]), rel=m["release_date"]))

ok = [r for r in rows if r["base"] is not None and r["tpl"] is not None]
print(f"template-arm cases {len(rows)}  scored in both arms {len(ok)}  in-index {sum(r['inidx'] for r in ok)}")

def rate(s, k):
    return np.mean([1.0 if r[k] <= 2 else 0.0 for r in s]) * 100

def block(name, s):
    if not s:
        return None
    b, t = rate(s, "base"), rate(s, "tpl")
    ci = boot_diff_rate([1.0 if r["base"] <= 2 else 0.0 for r in s],
                        [1.0 if r["tpl"] <= 2 else 0.0 for r in s])
    print(f"{name:24s} n={len(s):3d}  base {b:5.1f}%  template {t:5.1f}%  gain {t-b:+5.1f} "
          f"[{ci[0]:+.1f},{ci[1]:+.1f}]")
    return dict(n=len(s), base=b, tpl=t, gain=t - b, ci=[float(ci[0]), float(ci[1])])

res = {}
print("\n=== by index membership")
res["in"] = block("in index", [r for r in ok if r["inidx"] == 1])
res["out"] = block("out of index", [r for r in ok if r["inidx"] == 0])

print("\n=== by dose tertile (cut on the 225-complex benchmark)")
d = np.array([r["dose"] for r in ok if r["dose"] is not None], float)
edges = np.percentile(d, [100 / 3, 200 / 3])
print(f"  tertile edges {edges[0]:.0f}, {edges[1]:.0f}")
res["tertiles"] = []
for i, (lo, hi) in enumerate([(-1, edges[0]), (edges[0], edges[1]), (edges[1], 1e9)]):
    s = [r for r in ok if r["dose"] is not None and lo < r["dose"] <= hi]
    res["tertiles"].append(block(f"dose tertile {i+1}", s))

print("\n=== by release year")
res["years"] = []
for y in ["2002-2005", "2021", "2022", "2023"]:
    s = [r for r in ok if (y == "2002-2005" and r["rel"][:4] in ("2002", "2003", "2004", "2005"))
         or (y not in ("2002-2005",) and r["rel"][:4] == y)]
    if s:
        res["years"].append(block(y, s))

# exposure-adjusted: logistic with an arm indicator and a case-paired structure is not
# available in a single model, so we report a Mantel-Haenszel-style stratified gain and
# a logistic fit on the stacked data with case fixed effects approximated by cluster-robust SE.
print("\n=== stacked logistic: correct ~ template_arm + in_index + log10(dose+1)  (cluster by case)")
X, y, g = [], [], []
for r in ok:
    for k in ("base", "tpl"):
        X.append([1.0, 1.0 if k == "tpl" else 0.0, r["inidx"], np.log10((r["dose"] or 0) + 1)])
        y.append(1.0 if r[k] <= 2 else 0.0); g.append(r["case"])
X = np.array(X); y = np.array(y); g = np.array(g)
b = np.zeros(X.shape[1])
for _ in range(80):
    eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = np.clip(p * (1 - p), 1e-8, None)
    z = eta + (y - p) / w
    b = np.linalg.pinv(X.T @ (X * w[:, None])) @ (X.T @ (w * z))
eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta))
XtWX_inv = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))
# cluster-robust meat
meat = np.zeros((X.shape[1], X.shape[1]))
for c in np.unique(g):
    m = g == c
    u = (X[m] * (y[m] - p[m])[:, None]).sum(0)
    meat += np.outer(u, u)
V = XtWX_inv @ meat @ XtWX_inv
se = np.sqrt(np.diag(V))
names = ["const", "template arm", "in index", "log10(dose+1)"]
for nm, bb, ss in zip(names, b, se):
    print(f"  {nm:16s} OR {np.exp(bb):6.2f}  [{np.exp(bb-1.96*ss):.2f},{np.exp(bb+1.96*ss):.2f}]"
          if nm != "const" else f"  {nm:16s} {bb:6.2f}")
res["stacked"] = {nm: dict(or_=float(np.exp(bb)), lo=float(np.exp(bb - 1.96 * ss)),
                           hi=float(np.exp(bb + 1.96 * ss))) for nm, bb, ss in zip(names, b, se) if nm != "const"}
json.dump(res, open(f"{OUT}/w3_strat.json", "w"), indent=2)
print(f"\nwrote {OUT}/w3_strat.json")
