"""K evaluation with residue correspondence instead of index order.

The first pass superimposed crystal and predicted Cα by list position. Crystal
structures have disordered stretches, so the two lists differ in length and every
residue after the first gap is compared against the wrong residue. On a 150-CA
crystal chain with a 167-residue sequence that alone produces a multi-ångström
error and drowns the effect being measured.

Here Cα are matched on residue number: Boltz numbers output residues 1..N over the
input sequence, and mmCIF label_seq_id indexes the same deposited sequence.
"""
import os
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
spec = importlib.util.spec_from_file_location(
    "mm", ROOT / "B_physics_consistency" / "160_analyze_multimodel.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)

K = ROOT / "K_prospective"
CASES, CIF = K / "cases", K / "cif"


def fetch_cif(pid):
    p = CIF / (pid + ".cif")
    if p.exists() and p.stat().st_size > 20000:
        return p
    subprocess.run(["wget", "-q", "-O", str(p),
                    "https://files.rcsb.org/download/" + pid + ".cif"], timeout=300)
    return p if p.exists() and p.stat().st_size > 20000 else None


def crystal_ca_by_resid(cif, seq_len):
    """{residue_number: xyz} for the protein chain with the most Cα."""
    block = gemmi.cif.read(str(cif)).sole_block()
    cols = {}
    for c in ("_atom_site.group_PDB", "_atom_site.label_atom_id",
              "_atom_site.label_asym_id", "_atom_site.label_seq_id",
              "_atom_site.auth_seq_id", "_atom_site.Cartn_x",
              "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.label_alt_id"):
        try:
            cols[c] = list(block.find_values(c))
        except Exception:
            cols[c] = None
    if not cols["_atom_site.Cartn_x"]:
        return {}
    n = len(cols["_atom_site.Cartn_x"])
    by_asym = {}
    for i in range(n):
        if (cols["_atom_site.group_PDB"][i] != "ATOM"
                or cols["_atom_site.label_atom_id"][i] != "CA"):
            continue
        alt = (cols["_atom_site.label_alt_id"][i] or "").strip()
        if alt not in ("", ".", "A"):
            continue
        try:
            xyz = [float(cols["_atom_site.Cartn_x"][i]),
                   float(cols["_atom_site.Cartn_y"][i]),
                   float(cols["_atom_site.Cartn_z"][i])]
        except (TypeError, ValueError):
            continue
        resid = (cols["_atom_site.label_seq_id"][i] or "").strip()
        if resid in ("", ".", "?"):
            resid = (cols["_atom_site.auth_seq_id"][i] or "").strip()
        try:
            resid = int(resid)
        except (TypeError, ValueError):
            continue
        asym = cols["_atom_site.label_asym_id"][i]
        by_asym.setdefault(asym, {})[resid] = xyz
    if not by_asym:
        return {}
    return max(by_asym.values(), key=len)


def pred_ca_by_resid(pdb):
    """{residue_number: xyz} from a Boltz output."""
    out = {}
    for line in pdb.read_text(errors="ignore").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        try:
            out[int(line[22:26])] = [float(line[30:38]), float(line[38:46]),
                                     float(line[46:54])]
        except ValueError:
            continue
    return out


def ligand_xyz(path):
    _prot, lig = mm.parse_pdb(path)
    return lig


def crystal_ligand(case):
    mol = Chem.MolFromMolBlock(case["ligand_molblock"], removeHs=True, sanitize=False)
    conf = mol.GetConformer()
    out = []
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        out.append((a.GetSymbol().upper(), [p.x, p.y, p.z]))
    return out


def acc(arm, cid, case, xtal_lig):
    p = (K / ("out_" + arm) / ("boltz_results_" + cid) / "predictions" / cid
         / (cid + "_model_0.pdb"))
    if not p.exists():
        return None
    cif = fetch_cif(cid)
    if cif is None:
        return None
    seq = next(iter(case["chains"].values()))
    c_ca = crystal_ca_by_resid(cif, len(seq))
    p_ca = pred_ca_by_resid(p)
    common = sorted(set(c_ca) & set(p_ca))
    if len(common) < 60:
        return {"case": cid, "arm": arm, "rmsd": None,
                "note": "only %d shared residues" % len(common)}
    A = np.array([c_ca[r] for r in common], float)
    B = np.array([p_ca[r] for r in common], float)
    rot, tr = mm.kabsch(B, A)
    lig = ligand_xyz(p)
    if not lig or len(lig) != len(xtal_lig):
        return {"case": cid, "arm": arm, "rmsd": None,
                "note": "ligand atom count %s vs %d"
                        % (len(lig) if lig else None, len(xtal_lig))}
    moved = [(e, list(rot @ np.asarray(x) + tr)) for e, x in lig]
    return {"case": cid, "arm": arm, "rmsd": float(mm.lig_rmsd(moved, xtal_lig)),
            "n_common": len(common), "n_crystal": len(c_ca), "n_seq": len(seq)}


def main():
    rows = []
    metas = {}
    for cdir in sorted(p for p in CASES.iterdir() if p.is_dir()):
        cid = cdir.name
        case = json.loads((cdir / "case.json").read_text())
        mp = K / "tpl_meta" / (cid + ".json")
        metas[cid] = json.loads(mp.read_text()) if mp.exists() else {}
        xtal = crystal_ligand(case)
        for arm in ("nomsa", "tpl"):
            r = acc(arm, cid, case, xtal)
            if r:
                r["max_identity"] = metas[cid].get("max_identity")
                r["n_templates"] = metas[cid].get("n_templates")
                r["release"] = case.get("release")
                rows.append(r)
    (K / "eval_by_resid.json").write_text(json.dumps(rows, indent=2))

    paired = {}
    for r in rows:
        paired.setdefault(r["case"], {})[r["arm"]] = r
    both = [(k, v) for k, v in paired.items()
            if v.get("nomsa", {}).get("rmsd") is not None
            and v.get("tpl", {}).get("rmsd") is not None]
    if not both:
        print("no paired cases with a ligand RMSD")
        for r in rows[:10]:
            print("  ", r)
        return

    def report(title, sel):
        if not sel:
            return
        a = np.array([v["tpl"]["rmsd"] for _k, v in sel])
        b = np.array([v["nomsa"]["rmsd"] for _k, v in sel])
        d = a - b
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(a), size=(5000, len(a)))
        rates = np.array([((a[i] <= 2).mean() - (b[i] <= 2).mean()) for i in idx])
        print("%-16s n=%2d  nomsa %5.2f/%4.0f%%  tpl %5.2f/%4.0f%%  "
              "d %+5.2f  dRate %+5.1f%% [%+.1f, %+.1f]"
              % (title, len(sel), np.median(b), 100 * (b <= 2).mean(),
                 np.median(a), 100 * (a <= 2).mean(), np.median(d),
                 100 * ((a <= 2).mean() - (b <= 2).mean()),
                 100 * np.percentile(rates, 2.5), 100 * np.percentile(rates, 97.5)))

    print("K prospective, residue-matched superposition")
    print("(median RMSD A / fraction within 2 A, for each arm)")
    report("all", both)
    bins = [(0.0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)]
    for lo, hi in bins:
        sel = [(k, v) for k, v in both
               if v["tpl"].get("max_identity") is not None
               and lo <= v["tpl"]["max_identity"] < hi]
        report("identity %.1f-%.1f" % (lo, hi), sel)
    noid = [(k, v) for k, v in both if v["tpl"].get("max_identity") is None]
    if noid:
        report("no identity", noid)
    shared = np.array([v["nomsa"].get("n_common", 0) for _k, v in both])
    print("shared residues per case: median %d  min %d"
          % (np.median(shared), shared.min()))


if __name__ == "__main__":
    main()
