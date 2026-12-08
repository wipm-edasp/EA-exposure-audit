"""W4 optimization: same-subset comparison for the '1.28 -> 0.28 A' claim, and arm counts."""
import json, os
import numpy as np
import csv

from pathlib import Path
ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
P = ROOT / "results" / "B_calibration" / "poses.csv"
OUT = ROOT / "out"
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(P, encoding="utf-8")))
print(f"poses.csv rows {len(rows)}")

def f(x):
    try:
        return float(x)
    except Exception:
        return float("nan")

res = {}
print(f"\n{'model':12s} {'n':>4} {'med(all)':>9} {'n(acc<=2)':>10} {'med(acc<=2)':>12} {'p90(all)':>9}")
for model in ["boltz2", "boltz2_msa", "chai", "chai_msa", "protenix"]:
    s = [r for r in rows if r["model"] == model]
    a = np.array([f(r["acc"]) for r in s], float)
    sh = np.array([f(r["shift"]) for r in s], float)
    m = np.isfinite(a) & np.isfinite(sh)
    a, sh = a[m], sh[m]
    sub = a <= 2
    print(f"{model:12s} {len(a):4d} {np.median(sh):9.2f} {sub.sum():10d} {np.median(sh[sub]):12.3f} {np.percentile(sh,90):9.2f}")
    res[model] = dict(n=int(len(a)), med_all=float(np.median(sh)), n_acc2=int(sub.sum()),
                      med_acc2=float(np.median(sh[sub])), p90=float(np.percentile(sh, 90)),
                      frac_gt2=float((sh > 2).mean()), frac_gt1=float((sh > 1).mean()))

print("\nmanuscript Table 1 says: chai n=217 (>1 31.8%, >2 18.0%); chai_msa n=42 (>1 11.9%, >2 0.0%)")
print("poses.csv gives:        chai n=%d (>1 %.1f%%, >2 %.1f%%); chai_msa n=%d (>1 %.1f%%, >2 %.1f%%)" % (
    res["chai"]["n"], 100 * res["chai"]["frac_gt1"], 100 * res["chai"]["frac_gt2"],
    res["chai_msa"]["n"], 100 * res["chai_msa"]["frac_gt1"], 100 * res["chai_msa"]["frac_gt2"]))

print("\n=== the abstract's 1.28 -> 0.28 A")
b = res["boltz2"]
print(f"  unconditional median {b['med_all']:.2f} (n={b['n']})")
print(f"  on cases whose canonical pose is <=2 A: {b['med_acc2']:.3f} (n={b['n_acc2']})")
print("  (the manuscript's 0.28 A is the both-arms-accurate subset, which poses.csv cannot reproduce:")
print("   it has only the canonical accuracy, not the re-encoded one.)")
json.dump(res, open(f"{OUT}/w4_subset.json", "w"), indent=2)
print(f"\nwrote {OUT}/w4_subset.json")
