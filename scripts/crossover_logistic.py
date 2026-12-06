"""M1: crossover from a logistic interaction model, bootstrapped over cases."""
import json
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(r"C:\Users\CryoProbe\Documents\OpenScience\projects\Natrure文章\.worktrees\new-direction-isolated")
perf = json.loads((ROOT / "results/B_multimodel/per_case_accuracy.json").read_text())
dose = {r["case"]: r["dose"] for r in json.loads(
    (ROOT / "results/D4_membership/exposure_dose.json").read_text())}

rows = []
for m in ("boltz2", "chai"):
    for r in perf[m]:
        c = r["case"]
        if r.get("a0") is None or dose.get(c) is None:
            continue
        rows.append({"case": c, "model": m, "x": np.log10(dose[c] + 1),
                     "y": 1.0 if r["a0"] <= 2 else 0.0})
print("rows", len(rows), "cases", len({r['case'] for r in rows}))


def fit(sub):
    X = np.array([[1.0, 1.0 if r["model"] == "boltz2" else 0.0, r["x"],
                    (1.0 if r["model"] == "boltz2" else 0.0) * r["x"]] for r in sub])
    y = np.array([r["y"] for r in sub])
    m = sm.Logit(y, X).fit(disp=0)
    b = m.params  # intercept, model, x, model:x
    # p_boltz = p_chai  -> b1 + b3*x = 0
    if abs(b[3]) < 1e-9:
        return None
    x = -b[1] / b[3]
    return 10 ** x - 1


point = fit(rows)
print("crossover (logistic, all cases): %.0f entries" % point)

cases = sorted({r["case"] for r in rows})
by = {c: [r for r in rows if r["case"] == c] for c in cases}
rng = np.random.default_rng(7)
draws = []
for _ in range(2000):
    pick = rng.choice(cases, size=len(cases), replace=True)
    sub = [r for c in pick for r in by[c]]
    try:
        v = fit(sub)
    except Exception:
        continue
    if v is not None and 0 < v < 5000:
        draws.append(v)
draws = np.array(draws)
print("bootstrap: median %.0f  (95%% CI %.0f to %.0f), n=%d"
      % (np.median(draws), *np.percentile(draws, [2.5, 97.5]), len(draws)))
json.dump({"point": float(point), "median": float(np.median(draws)),
           "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)),
           "n_draws": int(len(draws))},
          open(ROOT / "results/M1_exposure_matched/crossover_logistic.json", "w"), indent=1)
