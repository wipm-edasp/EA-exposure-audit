"""Protein-level accuracy by dose tertile for every model arm, using the project's own MODELS map."""
import os
import glob, json, math, statistics as st
from pathlib import Path
import numpy as np
import importlib.util

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
OUT = Path(os.environ.get("D4_OUT", "out")).resolve()
spec = importlib.util.spec_from_file_location("mm", ROOT / "B_physics_consistency/160_analyze_multimodel.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
print("MODELS:", list(mm.MODELS))

conf = json.load(open(OUT / "confidence_control.json"))
dose = {r["case"]: r["dose"] for r in conf}
lig = {r["case"]: r["rmsd"] for r in conf}


def ca(path):
    path = str(path)
    xs = []
    if path.endswith(".cif"):
        tags, started = [], False
        for line in open(path, errors="ignore"):
            if line.startswith("_atom_site."):
                tags.append(line[11:].strip()); continue
            if tags and not started:
                if not line.strip() or line.startswith("#"):
                    continue
                started = True
            if started:
                if line.startswith("#") or line.startswith("loop_") or line.startswith("_"):
                    break
                if not line.strip():
                    continue
                v = line.split()
                if len(v) < len(tags):
                    continue
                g = dict(zip(tags, v))
                if g.get("group_PDB") == "ATOM" and g.get("label_atom_id", "").strip('"') == "CA":
                    try:
                        xs.append([float(g["Cartn_x"]), float(g["Cartn_y"]), float(g["Cartn_z"])])
                    except Exception:
                        pass
        return np.asarray(xs, float) if xs else None
    for line in open(path, errors="ignore"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                xs.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except Exception:
                pass
    return np.asarray(xs, float) if xs else None


def prot_rmsd(cid, model):
    p = Path(mm.MODELS[model](cid, "v0_canon"))
    if not p.exists():
        return None
    pdbs = [p]
    case = ROOT / "data/cases" / cid / "case.json"
    if not case.exists():
        return None
    ca0 = json.loads(case.read_text())["ca"]
    A0 = np.asarray(ca0[next(iter(ca0))], float)
    P = ca(pdbs[0])
    if P is None or len(P) < 0.5 * len(A0):
        return None
    n = min(len(A0), len(P))
    rot, tr = mm.kabsch(P[:n], A0[:n])
    return float(np.sqrt((((rot @ P[:n].T).T + tr - A0[:n]) ** 2).sum(1).mean()))


out = {}
for model in [k for k in mm.MODELS if k in ("boltz2", "chai", "protenix", "protenix_msa", "chai_msa", "boltz2_msa")]:
    rows = []
    for cid, dd in dose.items():
        r = prot_rmsd(cid, model)
        if r is None or dd is None:
            continue
        rows.append(dict(case=cid, dose=dd, prot=r, lig=lig.get(cid)))
    if not rows:
        print(model, "no rows"); continue
    srt = sorted(range(len(rows)), key=lambda i: rows[i]["dose"])
    ter = [[srt[i] for i in range(len(srt)) if min(2, i * 3 // len(srt)) == k] for k in range(3)]
    line = []
    for k, idx in enumerate(ter):
        p = [rows[i]["prot"] for i in idx]
        line.append(f"T{k+1} n={len(idx)} med={st.median(p):.2f} <=2A={100*sum(1 for v in p if v<=2)/len(p):.1f}%")
    pc = [r for r in rows if r["prot"] <= 2]
    cond = [r for r in pc if r["lig"] is not None and r["lig"] <= 2]
    out[model] = dict(n=len(rows), tertiles=[dict(n=len(idx), med=st.median([rows[i]["prot"] for i in idx]),
                                                  frac2=100*sum(1 for i in idx if rows[i]["prot"] <= 2)/len(idx)) for idx in ter],
                      prot_le2=len(pc), cond=len(cond),
                      cond_rate=100*len(cond)/len(pc) if pc else None)
    print(f"{model:14s} " + " | ".join(line) + f" || protein<=2A {len(pc)}/{len(rows)}, of those ligand<=2A {len(cond)} ({out[model]['cond_rate']:.1f}%)")

json.dump(out, open(OUT / "protein_rmsd_multimodel.json", "w"), indent=1)
print("wrote", OUT / "protein_rmsd_multimodel.json")
