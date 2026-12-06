"""Prospective (post-cutoff) set: what the model actually has to work with.

All values on the manuscript's standard ligand-RMSD scale, taken from the
deposit manifest (built by K_prospective/802_eval2.py, sequence-matched
alignment + sqrt(<d^2>)).
"""
import os
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
MAN = ROOT / "deposit/NCS_template_2026-11-17/manifest_prospective.csv"

rows = [r for r in csv.DictReader(open(MAN)) if r.get("rmsd_no_msa")]

def f(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else None

def band(r):
    v = f(r, "max_identity")
    if v is None:
        return "no template"
    if v < 0.40:
        return "<40%"
    if v < 0.60:
        return "40-60%"
    return ">60%"

def summarize(label, rs, key="rmsd_no_msa"):
    v = np.array([f(r, key) for r in rs if f(r, key) is not None])
    if not len(v):
        print("%-22s n=0" % label); return
    print("%-22s n=%3d  <=2A %5.1f%%  <=4A %5.1f%%  median %5.2f"
          % (label, len(v), 100 * (v <= 2).mean(), 100 * (v <= 4).mean(), np.median(v)))

print("== no-MSA arm, n=%d entries with a score" % len(rows))
print("release dates: %s .. %s" % (min(r["release_date"] for r in rows), max(r["release_date"] for r in rows)))
summarize("all", rows)

order = ["no template", "<40%", "40-60%", ">60%"]
for b in order:
    summarize("identity " + b, [r for r in rows if band(r) == b])

print("\n== template-count strata")
for lo, hi, lab in ((0, 0, "0 templates"), (1, 2, "1-2 templates"), (3, 99, "3-4 templates")):
    summarize(lab, [r for r in rows if lo <= int(f(r, "n_templates") or 0) <= hi])

print("\n== paired template arm (both arms present)")
both = [r for r in rows if f(r, "rmsd_template") is not None]
summarize("no-MSA (paired)", both)
summarize("template (paired)", both, "rmsd_template")
d = np.array([f(r, "rmsd_template") - f(r, "rmsd_no_msa") for r in both])
print("  paired delta median %+.2f   better %d / worse %d"
      % (np.median(d), (d < 0).sum(), (d > 0).sum()))

print("\n== trend of accuracy on identity (isotonic-free check)")
xs = np.array([f(r, "max_identity") or 0.0 for r in rows])
ys = np.array([f(r, "rmsd_no_msa") for r in rows])
rho, p = stats.spearmanr(xs, ys)
print("  Spearman(identity, RMSD) %+.2f  p=%.2g  (negative = closer template, better pose)" % (rho, p))
hit = (ys <= 2).astype(int)
rho2, p2 = stats.spearmanr(xs, hit)
print("  Spearman(identity, <=2A)  %+.2f  p=%.2g" % (rho2, p2))
