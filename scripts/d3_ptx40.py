"""Count Protenix no-MSA successes on D3's 40-case set, canonical variant, to cross-check D3 Table 4."""
import os
import csv, json, importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
spec = importlib.util.spec_from_file_location("mm", ROOT / "B_physics_consistency/160_analyze_multimodel.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)

import glob, sys
sys.path.insert(0, str(Path(os.environ.get("D4_WORK", "legacy")) / "scripts"))
import pose_swap_pilot as psp
cand = glob.glob(str(Path(os.environ.get("D4_WORK", "legacy")) / "**" / "source_data_unified.csv"), recursive=True)
print("csv:", cand[:3])
cases = [r["case"] for r in csv.DictReader(open(cand[0], encoding="utf-8-sig"))]
print("cases", len(cases))
for variant in ["v0_canon", "v1_perm"]:
    vals = []
    for cid in cases:
        pred = ROOT / "runs/protenix_out" / f"{cid}__{variant}" / "predictions" / f"{cid}__{variant}" / f"{cid}__{variant}_model_0.pdb"
        case = ROOT / "data/cases" / cid / "case.json"
        if not (pred.exists() and case.exists()):
            vals.append(None); continue
        try:
            c = json.loads(case.read_text())
            prot, lig = mm.parse_pdb(pred)
            ca0, lig0 = psp.crystal(c)
            A0 = np.asarray(ca0[next(iter(ca0))], float)
            n = min(len(prot), len(A0))
            rot, tr = mm.kabsch(np.asarray(prot[:n], float), A0[:n])
            pt = [(e, list(rot @ np.asarray(x) + tr)) for e, x in lig]
            vals.append(mm.lig_rmsd(pt, lig0))
        except Exception as e:
            vals.append(None)
    ok = [v for v in vals if v is not None]
    print(variant, "scored", len(ok), "/", len(cases),
          "<=2A:", sum(1 for v in ok if v <= 2),
          "median:", round(float(np.median(ok)), 2) if ok else None)
