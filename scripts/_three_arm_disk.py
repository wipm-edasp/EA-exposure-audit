"""Three-arm table built from what is actually on disk.

Template arm: every directory in E_template/out (123).
No-MSA / MSA arms: runs/out and runs/out_msa for the 225 benchmark cases.
All three evaluated with the paper's own functions.
"""
import os
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
spec = importlib.util.spec_from_file_location("an", ROOT / "26_analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

tpl_ids = sorted(p.name.replace("boltz_results_", "")
                 for p in (ROOT / "E_template/out").glob("boltz_results_*"))
print("template-arm dirs:", len(tpl_ids))


def find(base, name):
    d = base / ("boltz_results_" + name) / "predictions" / name
    return sorted(d.glob("*_model_0.pdb"))[0] if d.exists() and list(d.glob("*_model_0.pdb")) else None


rows = []
for cid in tpl_ids:
    cdir = ROOT / "data/cases" / cid / "case.json"
    if not cdir.exists():
        print("no case.json for", cid)
        continue
    case = json.loads(cdir.read_text())
    cryst_ca = np.asarray(next(iter(case["ca"].values())), dtype=float)
    cryst = an.read_crystal_ligand(case)
    rec = {"case": cid}
    for arm, p in (("nomsa", find(ROOT / "runs/out", cid + "__v0_canon")),
                   ("msa", find(ROOT / "runs/out_msa", cid + "__v0_canon")),
                   ("tpl", find(ROOT / "E_template/out", cid))):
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

tri = [r for r in rows if all(r.get(k) is not None for k in ("nomsa", "msa", "tpl"))]
(ROOT / "results/D3_channel_matrix/three_arm_disk.json").write_text(json.dumps(rows, indent=1))
print("evaluated rows:", len(rows), " three-arm:", len(tri))


def succ(v, cut=2.0):
    return 100.0 * (v <= cut).mean()


A = np.array([r["nomsa"] for r in tri])
T = np.array([r["tpl"] for r in tri])
M = np.array([r["msa"] for r in tri])
n = len(tri)
rng = np.random.default_rng(0)
for name, v in (("no MSA", A), ("templates", T), ("full MSA", M)):
    print("  %-10s <=2A %5.1f%%  <=4A %5.1f%%  median %.2f" % (name, succ(v), succ(v, 4), np.median(v)))
gain = succ(T) - succ(A)
bs = [succ(T[i]) - succ(A[i]) for i in (rng.integers(0, n, n) for _ in range(10000))]
lo, hi = np.percentile(bs, [2.5, 97.5])
d = T - A
md = float(np.median(d))
bs2 = [float(np.median(d[i])) for i in (rng.integers(0, n, n) for _ in range(10000))]
lo2, hi2 = np.percentile(bs2, [2.5, 97.5])
red = float(np.median(A) - np.median(T))
bs3 = [float(np.median(A[i]) - np.median(T[i])) for i in (rng.integers(0, n, n) for _ in range(10000))]
lo3, hi3 = np.percentile(bs3, [2.5, 97.5])
gap = succ(M) - succ(A)
print("\nn=%d" % n)
print("template gain %.1f (%.1f to %.1f)" % (gain, lo, hi))
print("median change %.2f (%.2f to %.2f)" % (md, lo2, hi2))
print("median reduction %.2f (%.2f to %.2f)" % (red, lo3, hi3))
print("improved %d  worsened %d  unchanged %d" % (int((d < -0.5).sum()), int((d > 0.5).sum()),
                                                  int((np.abs(d) <= 0.5).sum())))
print("gap %.1f points, recovered %.0f%%" % (gap, 100 * gain / gap))
json.dump({"n": n, "rate": [round(succ(A), 1), round(succ(T), 1), round(succ(M), 1)],
           "rate4": [round(succ(A, 4), 1), round(succ(T, 4), 1), round(succ(M, 4), 1)],
           "median": [round(float(np.median(A)), 2), round(float(np.median(T)), 2),
                      round(float(np.median(M)), 2)],
           "gain": round(gain, 1), "gain_ci": [round(lo, 1), round(hi, 1)],
           "median_change": round(md, 2), "median_change_ci": [round(lo2, 2), round(hi2, 2)],
           "median_reduction": round(red, 2), "median_reduction_ci": [round(lo3, 2), round(hi3, 2)],
           "improved": int((d < -0.5).sum()), "worsened": int((d > 0.5).sum()),
           "unchanged": int((np.abs(d) <= 0.5).sum()), "gap": round(gap, 1),
           "gap_recovered": round(100 * gain / gap)},
          open(ROOT / "results/D3_channel_matrix/three_arm_disk_stats.json", "w"), indent=1)
print("written three_arm_disk_stats.json")
