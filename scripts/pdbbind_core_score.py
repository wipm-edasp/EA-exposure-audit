import csv
import importlib.util
import os
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("D4_PDBBIND", ROOT / "pdbbind_core" / "v2013-core")).resolve()
OUT = Path(os.environ.get("D4_OUT", ROOT / "runs" / "pdbbind_core" / "out")).resolve()
RESULT = Path(os.environ.get("D4_PDBBIND_RMSD", ROOT / "pdbbind_core" / "rmsd.csv")).resolve()

spec = importlib.util.spec_from_file_location("an", HERE / "26_analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


def crystal(pdb, sdf):
    chains = {}
    for line in pdb.read_text(errors="ignore").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            chains.setdefault(line[21], []).append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not chains:
        return None, []
    A = np.asarray(max(chains.values(), key=len), float)
    mol = Chem.MolFromMolFile(str(sdf), removeHs=True, sanitize=True)
    if mol is None:
        return A, []
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if frags:
        mol = max(frags, key=lambda m: m.GetNumAtoms())
    conf = mol.GetConformer()
    lig = []
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lig.append((atom.GetSymbol().upper(), [p.x, p.y, p.z]))
    return A, lig


rows = []
for d in sorted(p for p in SRC.iterdir() if p.is_dir()):
    cid = d.name.lower()
    pred = OUT / f"boltz_results_{cid}" / "predictions" / cid / f"{cid}_model_0.pdb"
    pdb = d / f"{cid}_protein.pdb"
    sdf = d / f"{cid}_ligand.sdf"
    if not pred.exists() or not pdb.exists() or not sdf.exists():
        continue
    try:
        A, Lc = crystal(pdb, sdf)
        P, L = an.read_structure(pred)
        if len(P) == 0 or not L or not Lc:
            continue
        n = min(len(P), len(A))
        rot, tr = an.kabsch(P[:n], A[:n])
        Lp = [(e, (rot @ np.asarray(x) + tr).tolist()) for e, x in L]
        r, _, _ = an.lig_rmsd(Lp, Lc)
        if np.isfinite(r):
            rows.append((cid, r))
    except Exception:
        pass
with open(RESULT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pdb_id", "ligand_rmsd_A"])
    w.writerows(rows)
print("scored", len(rows))
