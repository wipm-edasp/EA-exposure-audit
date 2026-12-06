"""Does the date effect survive adjustment for dose?"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(r"C:\Users\CryoProbe\Documents\OpenScience\projects\Natrure文章\.worktrees\new-direction-isolated")
dose = {r["case"]: r["dose"] for r in json.loads(
    (ROOT / "results/D4_membership/exposure_dose.json").read_text())}
dates = json.loads((ROOT / "results/D4_membership/release_dates_all.json").read_text())
perf = {r["case"]: r for r in json.loads(
    (ROOT / "results/D3_channel_matrix/msa225.json").read_text())}
chain = {r["case"]: r for r in json.loads(
    (ROOT / "results/D4_membership/chain_level2.json").read_text())["rows"]}

rows = []
for cid, p in perf.items():
    d = dates.get(cid.split("_")[0].upper(), "")
    k = dose.get(cid)
    if not d or k is None or p.get("nomsa") is None:
        continue
    rows.append({"case": cid, "date": d, "dose": k, "ok": p["nomsa"] <= 2.0,
                 "old": d <= "2005-12-31", "in_index": bool(chain[cid]["in_index"])})

# terciles of dose
q = np.percentile([r["dose"] for r in rows], [33.3, 66.7])
for r in rows:
    r["stratum"] = 0 if r["dose"] <= q[0] else (1 if r["dose"] <= q[1] else 2)

print("tercile edges", [int(x) for x in q])
print("\nold vs recent inside each dose tercile")
strata = []
for s in (0, 1, 2):
    sel = [r for r in rows if r["stratum"] == s]
    a = [r for r in sel if r["old"]]
    b = [r for r in sel if not r["old"]]
    ka = sum(r["ok"] for r in a); kb = sum(r["ok"] for r in b)
    if a and b:
        p = fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]
        print("  T%d (n=%d): old %d/%d=%.0f%%  recent %d/%d=%.0f%%  diff %+.0f  p=%.3f"
              % (s + 1, len(sel), ka, len(a), 100 * ka / len(a), kb, len(b),
                 100 * kb / len(b), 100 * ka / len(a) - 100 * kb / len(b), p))
        strata.append((ka, len(a) - ka, kb, len(b) - kb))
    else:
        print("  T%d: old %d, recent %d (no contrast)" % (s + 1, len(a), len(b)))

# dose effect adjusted for old vs recent (MH)
print("\ndose effect (T3 vs T1) inside old and recent strata")
for label, sel in (("old", [r for r in rows if r["old"]]),
                   ("recent", [r for r in rows if not r["old"]])):
    a = [r for r in sel if r["stratum"] == 2]
    b = [r for r in sel if r["stratum"] == 0]
    ka = sum(r["ok"] for r in a); kb = sum(r["ok"] for r in b)
    if a and b:
        print("  %-7s T3 %d/%d=%.0f%%  T1 %d/%d=%.0f%%  p=%.3f"
              % (label, ka, len(a), 100 * ka / len(a), kb, len(b), 100 * kb / len(b),
                 fisher_exact([[ka, len(a) - ka], [kb, len(b) - kb]])[1]))

# simple logistic via statsmodels if available
try:
    import statsmodels.api as sm
    X = np.column_stack([np.ones(len(rows)),
                         [1.0 if r["old"] else 0.0 for r in rows],
                         [np.log10(r["dose"] + 1) for r in rows]])
    y = np.array([1.0 if r["ok"] else 0.0 for r in rows])
    m = sm.Logit(y, X).fit(disp=0)
    print("\nlogistic success ~ old + log10(dose+1)")
    print("  old   coef %+.2f (p=%.3f)  OR %.2f" % (m.params[1], m.pvalues[1], math.exp(m.params[1])))
    print("  dose  coef %+.2f (p=%.4f) OR %.2f" % (m.params[2], m.pvalues[2], math.exp(m.params[2])))
except Exception as e:
    print("\nlogistic skipped:", repr(e)[:80])
