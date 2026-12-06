"""R3 verification: cluster bootstrap for the D4 dose model, denominators, Table 3 median."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(r"C:\Users\CryoProbe\Documents\OpenScience\projects\Natrure文章\.worktrees\new-direction-isolated")
R = ROOT / "results/D4_membership"

dose = json.loads((R / "exposure_dose.json").read_text())
dates = json.loads((R / "release_dates_all.json").read_text())
perf = json.loads((ROOT / "results/D3_channel_matrix/msa225.json").read_text())

rows = []
for p in perf:
    cid = p["case"]
    k = next((r["dose"] for r in dose if r["case"] == cid), None)
    d = dates.get(cid.split("_")[0].upper(), "")
    if p.get("nomsa") is None or k is None or not d:
        continue
    rows.append({"case": cid, "acc": p.get("accession") or next(r["accession"] for r in dose if r["case"] == cid),
                 "dose": k, "date": d, "ok": p["nomsa"] <= 2.0, "rmsd": p["nomsa"]})

print("n with dose+date+score:", len(rows))
print("unique accessions:", len({r["acc"] for r in rows}))
from collections import Counter
c = Counter(r["acc"] for r in rows)
print("accessions with >1 case:", sum(1 for v in c.values() if v > 1), "cases involved:", sum(v for v in c.values() if v > 1))

# cluster bootstrap of the logistic dose coefficient
import statsmodels.api as sm


def fit(sub):
    X = np.column_stack([np.ones(len(sub)),
                         [1.0 if r["date"] <= "2005-12-31" else 0.0 for r in sub],
                         [np.log10(r["dose"] + 1) for r in sub]])
    y = np.array([1.0 if r["ok"] else 0.0 for r in sub])
    m = sm.Logit(y, X).fit(disp=0)
    return m.params[1], m.params[2]


b_old, b_dose = fit(rows)
print("point: old coef %+.3f (OR %.2f)  dose coef %+.3f (OR %.2f)" % (b_old, np.exp(b_old), b_dose, np.exp(b_dose)))

accs = sorted({r["acc"] for r in rows})
by = {a: [r for r in rows if r["acc"] == a] for a in accs}
rng = np.random.default_rng(7)
bo, bd = [], []
for _ in range(2000):
    pick = rng.choice(accs, size=len(accs), replace=True)
    sub = [r for a in pick for r in by[a]]
    if len({r["ok"] for r in sub}) < 2:
        continue
    try:
        o, d = fit(sub)
    except Exception:
        continue
    bo.append(o); bd.append(d)
print("cluster bootstrap (accession), %d reps" % len(bd))
print("  date OR  %.2f  (95%% CI %.2f-%.2f)  p-like %.4f" % (np.exp(b_old), np.exp(np.percentile(bo, 2.5)), np.exp(np.percentile(bo, 97.5)),
      2 * min((np.array(bo) <= 0).mean(), (np.array(bo) >= 0).mean())))
print("  dose OR  %.2f  (95%% CI %.2f-%.2f)  p-like %.4f" % (np.exp(b_dose), np.exp(np.percentile(bd, 2.5)), np.exp(np.percentile(bd, 97.5)),
      2 * min((np.array(bd) <= 0).mean(), (np.array(bd) >= 0).mean())))

# Table 3: median RMSD for 2022 by arm
df = pd.read_csv(ROOT / "papers/D4_membership/source_data_membership.csv")
print("\ncolumns:", list(df.columns)[:12])
