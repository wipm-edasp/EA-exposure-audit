"""D4 follow-up 2: protein-level accuracy by exposure-dose tertile.

For every complex with a no-alignment prediction, superpose predicted protein C-alpha atoms on
the crystal chain and report the CA RMSD. If the low-dose deficit is a folding failure rather
than a pocket-placement failure, protein CA RMSD must rise steeply across dose tertiles.
"""
import os
import glob, json, math, statistics as st
from pathlib import Path
import numpy as np
import importlib.util

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
OUT = Path(os.environ.get("D4_OUT", "out")).resolve()
spec = importlib.util.spec_from_file_location("mm", ROOT / "B_physics_consistency/160_analyze_multimodel.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)

conf = json.load(open(OUT / "confidence_control.json"))
print("cases in confidence table:", len(conf))


def pred_ca(pdb):
    xs = []
    for line in open(pdb, errors="ignore"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                xs.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except Exception:
                pass
    return np.asarray(xs, float) if xs else None


rows = []
for r in conf:
    cid = r["case"]
    cj = ROOT / "data/cases" / cid / "case.json"
    pdb = ROOT / "runs/out" / f"boltz_results_{cid}__v0_canon" / "predictions" / f"{cid}__v0_canon" / f"{cid}__v0_canon_model_0.pdb"
    if not (cj.exists() and pdb.exists()):
        continue
    case = json.loads(cj.read_text())
    ca = case["ca"]; ch = next(iter(ca))
    A0 = np.asarray(ca[ch], float)
    P = pred_ca(pdb)
    if P is None or len(P) < 0.5 * len(A0):
        continue
    n = min(len(A0), len(P))
    rot, tr = mm.kabsch(P[:n], A0[:n])
    rms = float(np.sqrt((((rot @ P[:n].T).T + tr - A0[:n]) ** 2).sum(1).mean()))
    rows.append(dict(case=cid, acc=r["acc"], dose=r["dose"], ok=r["ok"],
                     lig_rmsd=r["rmsd"], prot_ca_rmsd=round(rms, 2), ca_plddt=r["ca_plddt"],
                     n_ca=n))

print("scored protein RMSD:", len(rows))


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); rk = [0.0]*len(v); i = 0
        while i < len(order):
            j = i
            while j+1 < len(order) and v[order[j+1]] == v[order[i]]:
                j += 1
            av = (i+j)/2+1
            for k in range(i, j+1):
                rk[order[k]] = av
            i = j+1
        return rk
    a, b = rank(x), rank(y); n = len(a); ma, mb = sum(a)/n, sum(b)/n
    num = sum((p-ma)*(q-mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p-ma)**2 for p in a)*sum((q-mb)**2 for q in b))
    return num/den if den else float("nan")


srt = sorted(range(len(rows)), key=lambda i: rows[i]["dose"])
ter = [[srt[i] for i in range(len(srt)) if min(2, i*3//len(srt)) == k] for k in range(3)]
print("\n| tertile | n | dose median | protein CA RMSD median | <=2 A | <=5 A | ligand median | pLDDT median |")
for k, idx in enumerate(ter):
    pr = [rows[i]["prot_ca_rmsd"] for i in idx]
    lr = [rows[i]["lig_rmsd"] for i in idx]
    pl = [rows[i]["ca_plddt"] for i in idx if rows[i]["ca_plddt"]]
    print(f"| T{k+1} | {len(idx)} | {st.median([rows[i]['dose'] for i in idx]):.0f} | "
          f"**{st.median(pr):.2f}** | {100*sum(1 for v in pr if v<=2)/len(pr):.1f}% | "
          f"{100*sum(1 for v in pr if v<=5)/len(pr):.1f}% | {st.median(lr):.2f} | {st.median(pl):.1f} |")

print(f"\nSpearman(log dose, protein CA RMSD) = {spearman([math.log10(r['dose']+1) for r in rows], [r['prot_ca_rmsd'] for r in rows]):+.3f}")
print(f"Spearman(CA pLDDT, protein CA RMSD) = {spearman([r['ca_plddt'] for r in rows], [r['prot_ca_rmsd'] for r in rows]):+.3f}")
bad = [r for r in rows if r["prot_ca_rmsd"] > 5]
print(f"protein RMSD >5 A: {len(bad)}/{len(rows)}; of those ligand <=2 A: {sum(1 for r in bad if r['lig_rmsd']<=2)}")
good = [r for r in rows if r["prot_ca_rmsd"] <= 2]
print(f"protein RMSD <=2 A: {len(good)}/{len(rows)}; of those ligand <=2 A: {sum(1 for r in good if r['lig_rmsd']<=2)}")
json.dump(rows, open(OUT / "protein_rmsd_by_dose.json", "w"), indent=1)
print("wrote", OUT / "protein_rmsd_by_dose.json")
