"""Paired evaluation of the two arms over the whole 225-case benchmark.

Uses the paper's own functions (26_analyze.py) so the protocol matches
results/B1_metrics.csv exactly.
"""
import os
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
spec = importlib.util.spec_from_file_location("an", ROOT / "26_analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def find(base, name):
    hits = sorted((base / ("boltz_results_" + name) / "predictions" / name).glob("*_model_0.json")) \
        + sorted((base / ("boltz_results_" + name) / "predictions" / name).glob("*_model_0.pdb"))
    pdb = [h for h in hits if h.suffix == ".pdb"]
    return pdb[0] if pdb else None


rows = []
for d in sorted(p for p in (ROOT / "data/cases").iterdir() if p.is_dir()):
    cid = d.name
    name = cid + "__v0_canon"
    pa = find(ROOT / "runs/out", name)
    pb = find(ROOT / "runs/out_msa", name)
    if pa is None:
        continue
    case = json.loads((d / "case.json").read_text())
    cryst_ca = np.asarray(next(iter(case["ca"].values())), dtype=float)
    cryst = an.read_crystal_ligand(case)
    rec = {"case": cid}
    for arm, p in (("nomsa", pa), ("msa", pb)):
        if p is None:
            continue
        prot, lig = an.read_structure(p)
        if len(prot) == 0 or not lig:
            continue
        rot, tr = an.kabsch(prot, cryst_ca[:len(prot)])
        aligned = an.apply(rot, tr, np.asarray([x[1] for x in lig]))
        r, _, _ = an.lig_rmsd([(e, xyz) for (e, _), xyz in zip(lig, aligned)], cryst)
        rec[arm] = None if not np.isfinite(r) else round(float(r), 3)
    rows.append(rec)

both = [r for r in rows if r.get("nomsa") is not None and r.get("msa") is not None]
(ROOT / "results/D3_channel_matrix/msa225.json").write_text(json.dumps(rows, indent=1))

print("cases with a no-MSA prediction:", sum(1 for r in rows if r.get("nomsa") is not None))
print("cases with an MSA prediction   :", sum(1 for r in rows if r.get("msa") is not None))
print("paired                         :", len(both))


def rate(v, cut=2.0):
    return 100 * sum(1 for x in v if x <= cut) / len(v) if v else None


for arm in ("nomsa", "msa"):
    v = [r[arm] for r in both]
    print("%-6s n=%d  <=2A=%.1f%%  median=%.2f  <=4A=%.1f%%"
          % (arm, len(v), rate(v), float(np.median(v)), rate(v, 4.0)))

if both:
    a = np.array([r["nomsa"] for r in both])
    b = np.array([r["msa"] for r in both])
    d = b - a
    print("gain in success rate: %+.1f points" % (rate(list(b)) - rate(list(a))))
    print("paired delta RMSD: median %+.2f A (negative = MSA better)" % float(np.median(d)))
    print("improved >0.5 A: %d, worsened >0.5 A: %d, unchanged: %d"
          % (int((d < -0.5).sum()), int((d > 0.5).sum()), int((np.abs(d) <= 0.5).sum())))
    try:
        print("wilcoxon p = %.4f" % float(wilcoxon(d).pvalue))
    except Exception as e:
        print("wilcoxon failed", e)
