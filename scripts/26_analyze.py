"""Analyze kill test B1: how much does a co-folding prediction move when the
same molecule is presented under a different (chemically identical) encoding?

Metrics per case:
  acc_v0        predicted v0 pose vs crystal pose (after protein superposition)
  inv_perm      v1 (shuffled atom order) vs v0
  inv_kekule    v2 (Kekule instead of aromatic) vs v0
  prot_shift    v3 (deprotonated acid) vs v0   [chemistry changes: context only]
  prot_rmsd     protein backbone RMSD of each pair (sanity check)

Ligand RMSD uses the minimum over element-consistent atom correspondences
(Hungarian assignment), i.e. a symmetry-aware RMSD that does not depend on
knowing the bond graph of the predicted pose.
"""
import os
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
CASES = ROOT / "data" / "cases"
OUT = ROOT / "runs" / "out"
RES = ROOT / "results"

ELEMS = {"C", "N", "O", "S", "P", "F", "CL", "BR", "I", "B", "SI", "SE"}


REC = re.compile(r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+\d+\.\d+\s+\d+\.\d+")


def read_structure(path: Path):
    """Return (protein_ca, ligand_atoms) from a Boltz PDB output.

    Boltz writes ligand HETATM records with a multi-character chain id ("LIG"),
    which shifts the fixed columns, so coordinates are recovered by regex and the
    element from the trailing token.
    """
    prot = []
    lig = []
    for line in path.read_text(errors="ignore").splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        m = REC.search(line)
        if not m:
            continue
        xyz = [float(m.group(1)), float(m.group(2)), float(m.group(3))]
        name = line[12:16].strip()
        toks = line.split()
        elem = ""
        if toks and toks[-1].isalpha() and len(toks[-1]) <= 2:
            elem = toks[-1].upper()
        if not elem:
            elem = re.sub(r"[^A-Za-z]", "", name)[:1].upper()
        if line.startswith("ATOM"):
            if name == "CA":
                prot.append(xyz)
        elif elem in ELEMS:
            lig.append((elem, xyz))
    return np.asarray(prot, dtype=float), lig


def kabsch(p: np.ndarray, q: np.ndarray):
    """Rotation+translation that maps p onto q (both Nx3, same order).

    H = P^T Q = U S V^T;  R = V D U^T  (D fixes a reflection).
    """
    pc = p - p.mean(0)
    qc = q - q.mean(0)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, q.mean(0) - rot @ p.mean(0)


def apply(rot, trans, xyz):
    return xyz @ rot.T + trans


def lig_rmsd(a, b):
    """Element-consistent minimum RMSD between two ligand atom lists."""
    if not a or not b or len(a) != len(b):
        return float("nan"), len(a), len(b)
    ea = [x[0] for x in a]
    eb = [x[0] for x in b]
    xa = np.asarray([x[1] for x in a], dtype=float)
    xb = np.asarray([x[1] for x in b], dtype=float)
    big = 1e6
    cost = np.full((len(a), len(b)), big)
    for i, ei in enumerate(ea):
        for j, ej in enumerate(eb):
            if ei == ej:
                cost[i, j] = np.linalg.norm(xa[i] - xb[j])
    rows, cols = linear_sum_assignment(cost)
    if cost[rows, cols].max() >= big:
        return float("nan"), len(a), len(b)
    diff = xa[rows] - xb[cols]
    return float(np.sqrt((diff ** 2).sum(1).mean())), len(a), len(b)


def pred_path(cid: str, vid: str) -> Path:
    """Boltz 2.x writes out/boltz_results_<name>/predictions/<name>/<name>_model_0.pdb."""
    name = f"{cid}__{vid}"
    cands = [
        OUT / f"boltz_results_{name}" / "predictions" / name / f"{name}_model_0.pdb",
        OUT / name / f"{name}_model_0.pdb",
    ]
    for cand in cands:
        if cand.exists():
            return cand
    hits = sorted(OUT.glob(f"**/{name}_model_0.pdb"))
    return hits[0] if hits else cands[0]


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for cdir in sorted(p for p in CASES.iterdir() if p.is_dir()):
        case = json.loads((cdir / "case.json").read_text())
        cid = case["id"]
        crystal_ca = np.asarray(next(iter(case["ca"].values())), dtype=float)

        base = pred_path(cid, "v0_canon")
        if not base.exists():
            print(f"skip {cid}: no v0 prediction")
            continue
        p0, l0 = read_structure(base)
        if len(p0) == 0 or not l0:
            print(f"skip {cid}: empty prediction")
            continue

        # accuracy of v0 against the crystal pose
        rot, trans = kabsch(p0, crystal_ca[: len(p0)])
        l0_cryst = apply(rot, trans, np.asarray([x[1] for x in l0]))
        cryst = read_crystal_ligand(case)
        acc, na, nb = lig_rmsd([(e, xyz) for (e, _), xyz in zip(l0, l0_cryst)], cryst)
        rows.append(dict(case=cid, pair="acc_v0_vs_crystal", rmsd=acc,
                         prot_rmsd=float("nan"), n_pred=na, n_cryst=nb))

        for vid in ("v1_perm", "v2_kekule", "v3_charge"):
            p = pred_path(cid, vid)
            if not p.exists():
                continue
            pv, lv = read_structure(p)
            if len(pv) == 0 or not lv:
                continue
            n = min(len(pv), len(p0))
            rot2, trans2 = kabsch(pv[:n], p0[:n])
            prot_rmsd = float(np.sqrt(((apply(rot2, trans2, pv[:n]) - p0[:n]) ** 2).sum(1).mean()))
            lv_aligned = apply(rot2, trans2, np.asarray([x[1] for x in lv]))
            r, _, _ = lig_rmsd([(e, xyz) for (e, _), xyz in zip(lv, lv_aligned)], l0)
            rows.append(dict(case=cid, pair=f"{vid}_vs_v0", rmsd=r,
                             prot_rmsd=prot_rmsd, n_pred=len(lv), n_cryst=len(l0)))

    csv_path = RES / "B1_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as fh:
        fh.write("case,pair,ligand_rmsd,protein_rmsd,n_pred,n_ref\n")
        for r in rows:
            fh.write(f"{r['case']},{r['pair']},{r['rmsd']:.4f},"
                     f"{r['prot_rmsd']:.4f},{r['n_pred']},{r['n_cryst']}\n")

    summary = {}
    for pair in sorted({r["pair"] for r in rows}):
        vals = [r["rmsd"] for r in rows if r["pair"] == pair and np.isfinite(r["rmsd"])]
        if not vals:
            continue
        arr = np.asarray(vals)
        summary[pair] = {
            "n": int(arr.size),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "p90": float(np.percentile(arr, 90)),
            "max": float(arr.max()),
            "frac_gt_1A": float((arr > 1.0).mean()),
            "frac_gt_2A": float((arr > 2.0).mean()),
        }
    (RES / "B1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"\nwrote {csv_path} ({len(rows)} rows)")


def read_crystal_ligand(case):
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(case["ligand_molblock"], removeHs=True, sanitize=False)
    if mol is None:
        return []
    conf = mol.GetConformer()
    out = []
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        out.append((atom.GetSymbol().upper(), [p.x, p.y, p.z]))
    return out


if __name__ == "__main__":
    sys.exit(main())
