"""M1 third pass: template handle + bootstrap of the crossover; correct the panel-a labels."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(r"C:\Users\CryoProbe\Documents\OpenScience\projects\Natrure文章\.worktrees\new-direction-isolated")
OUT = ROOT / "results/M1_exposure_matched"
OUT.mkdir(parents=True, exist_ok=True)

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
print("common", len(common), "sizes", np.bincount(stratum).tolist())

# ---- bootstrap of the per-stratum difference and of the crossover point
rng = np.random.default_rng(20261120)
by_s = [[c for c, s in zip(common, stratum) if s == k] for k in range(3)]
diff_draws = {k: [] for k in range(3)}
cross_draws = []
dose_of = {c: dose[c] for c in common}


def acc(model, cases):
    return np.array([rmsd[model][c] <= 2.0 for c in cases], dtype=float)


for _ in range(3000):
    boot = []
    for k in range(3):
        pick = rng.choice(by_s[k], size=len(by_s[k]), replace=True)
        boot.append((k, list(pick)))
    for k, cases in boot:
        a, b = acc("boltz2", cases), acc("chai", cases)
        diff_draws[k].append(100 * (a.mean() - b.mean()))
    # crossover: fit a line to each model across the three stratum medians, solve for equality
    xs, ya, yb = [], [], []
    for k, cases in boot:
        xs.append(np.median([dose_of[c] for c in cases]))
        ya.append(acc("boltz2", cases).mean())
        yb.append(acc("chai", cases).mean())
    xs, ya, yb = np.log10(np.array(xs) + 1), np.array(ya), np.array(yb)
    slope_a, int_a = np.polyfit(xs, ya, 1)
    slope_b, int_b = np.polyfit(xs, yb, 1)
    if abs(slope_a - slope_b) > 1e-9:
        x = (int_b - int_a) / (slope_a - slope_b)
        cross_draws.append(10 ** x - 1)

for k in range(3):
    v = np.array(diff_draws[k])
    print("stratum %d: boltz2-chai %+.1f  (95%% CI %+.1f to %+.1f)" % (k + 1, v.mean(), *np.percentile(v, [2.5, 97.5])))
cd = np.array(cross_draws)
print("crossover dose: median %.0f  (95%% CI %.0f to %.0f), n=%d" % (np.median(cd), *np.percentile(cd, [2.5, 97.5]), len(cd)))

# ---- template handle on the 121 three-arm complexes
three = json.loads((ROOT / "results/D3_channel_matrix/three_arm_disk.json").read_text())
t3 = [r for r in three if dose.get(r["case"]) is not None
      and all(k in r for k in ("nomsa", "tpl", "msa"))]
print("\nthree-arm cases with dose:", len(t3))
d3 = np.array([dose[r["case"]] for r in t3])
r3 = np.argsort(np.argsort(d3))
s3 = np.where(r3 < len(d3) / 3, 0, np.where(r3 < 2 * len(d3) / 3, 1, 2))
print("tertile sizes", np.bincount(s3).tolist())
for arm in ("nomsa", "tpl", "msa"):
    vals = [100 * np.mean([t3[i][arm] <= 2 for i in np.where(s3 == k)[0]]) for k in range(3)]
    print("%-6s %s" % (arm, "  ".join("%5.1f" % v for v in vals)))

json.dump({"common_n": len(common), "crossover": {"median": float(np.median(cd)),
           "lo": float(np.percentile(cd, 2.5)), "hi": float(np.percentile(cd, 97.5))},
           "stratum_diff": {str(k + 1): [float(np.mean(diff_draws[k])),
                                         float(np.percentile(diff_draws[k], 2.5)),
                                         float(np.percentile(diff_draws[k], 97.5))] for k in range(3)}},
          open(OUT / "bootstrap_crossover.json", "w"), indent=1)
print("written", OUT / "bootstrap_crossover.json")
