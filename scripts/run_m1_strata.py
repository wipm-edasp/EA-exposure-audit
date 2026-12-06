"""M1 second pass: stratum-wise model comparison + within-model MSA control."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(r"C:\Users\CryoProbe\Documents\OpenScience\projects\Natrure文章\.worktrees\new-direction-isolated")
perf = json.loads((ROOT / "results/B_multimodel/per_case_accuracy.json").read_text())
dose = {r["case"]: r["dose"] for r in json.loads(
    (ROOT / "results/D4_membership/exposure_dose.json").read_text())}
MODELS = ["boltz2", "chai", "protenix"]
rmsd = {m: {r["case"]: r["a0"] for r in perf[m] if r.get("a0") is not None} for m in MODELS}

common = [c for c in sorted(set(rmsd["boltz2"]) & set(rmsd["chai"]) & set(rmsd["protenix"]))
          if dose.get(c) is not None]
d = np.array([dose[c] for c in common])
rank = np.argsort(np.argsort(d))
stratum = np.where(rank < len(d) / 3, 0, np.where(rank < 2 * len(d) / 3, 1, 2))
names = ["low dose", "middle", "high dose"]


def correct(m, cases):
    return np.array([rmsd[m][c] <= 2.0 for c in cases])


print("stratum n:", np.bincount(stratum).tolist())
print("\naccuracy by stratum (%)")
print("%-10s %s" % ("model", "  ".join("%-10s" % n for n in names)))
for m in MODELS:
    vals = []
    for k in range(3):
        cs = [c for c, s in zip(common, stratum) if s == k]
        vals.append(100 * correct(m, cs).mean())
    print("%-10s %s" % (m, "  ".join("%-10.1f" % v for v in vals)))

print("\nboltz2 vs chai inside each stratum")
for k in range(3):
    cs = [c for c, s in zip(common, stratum) if s == k]
    a, b = correct("boltz2", cs), correct("chai", cs)
    tab = [[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]
    p = fisher_exact(tab)[1]
    print("  %-10s boltz %.1f (n=%d)  chai %.1f  diff %+.1f  p=%.4f"
          % (names[k], 100 * a.mean(), len(a), 100 * b.mean(), 100 * (a.mean() - b.mean()), p))

# interaction: logistic accuracy ~ model + stratum + model:stratum
import statsmodels.api as sm
rows = []
for c, s in zip(common, stratum):
    for m in ("boltz2", "chai"):
        rows.append((1.0 if m == "boltz2" else 0.0, float(s), 1.0 if rmsd[m][c] <= 2 else 0.0))
X = np.array([[1.0, r[0], r[1], r[0] * r[1]] for r in rows])
y = np.array([r[2] for r in rows])
fit = sm.Logit(y, X).fit(disp=0)
print("\ninteraction model (boltz2 vs chai): interaction coef %+.2f  p=%.4f"
      % (fit.params[3], fit.pvalues[3]))
print("  model main effect (boltz2) %+.2f  dose slope %+.2f" % (fit.params[1], fit.params[2]))

# within-model control: boltz2 with and without MSA on the same cases
have = sorted(set(rmsd["boltz2"]) & set(rmsd["boltz2_msa"]) & set(dose))
have = [c for c in have if dose.get(c) is not None]
print("\nwithin-model MSA control, n = %d" % len(have))
sl = {c: dose[c] for c in have}
med = np.median(list(sl.values()))
lo = [c for c in have if sl[c] <= med]
hi = [c for c in have if sl[c] > med]
for label, cs in (("low dose", lo), ("high dose", hi)):
    a = np.array([rmsd["boltz2"][c] <= 2 for c in cs])
    b = np.array([rmsd["boltz2_msa"][c] <= 2 for c in cs])
    print("  %-10s n=%2d  no MSA %.0f%%  +MSA %.0f%%  gain %+.0f"
          % (label, len(cs), 100 * a.mean(), 100 * b.mean(), 100 * (b.mean() - a.mean())))
