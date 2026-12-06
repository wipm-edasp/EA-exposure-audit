"""D4 follow-up: is the exposure gradient explained by 'these proteins are intrinsically easier'?

Proxy for intrinsic difficulty that is independent of the ligand pose: the model's own
protein confidence in the same prediction (median pLDDT over protein CA atoms, B-factor
column), and the reported complex_plddt.

Reports:
  1. dose vs confidence (does the model find high-dose proteins easier?)
  2. confidence vs accuracy
  3. dose odds ratio before and after adjusting for confidence, cluster-bootstrapped by accession
"""
import os
import csv, glob, json, math, os, random, statistics as st
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
WORK = Path(os.environ.get("D4_WORK", "legacy")).resolve()
OUT = WORK / "out"; OUT.mkdir(parents=True, exist_ok=True)

mem_p = sorted(glob.glob(str(WORK / "**/source_data_membership.csv"), recursive=True))[0]
dose_p = sorted(glob.glob(str(WORK / "**/D4_membership/exposure_dose.json"), recursive=True))[0]
print("membership:", mem_p)
print("dose:", dose_p)

mem = list(csv.DictReader(open(mem_p, encoding="utf-8-sig")))
dose = {r["case"]: r for r in json.load(open(dose_p, encoding="utf-8"))}


def fnum(v):
    try:
        return float(v)
    except Exception:
        return None


def ca_plddt(pdb):
    vals = []
    for line in open(pdb, errors="ignore"):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                vals.append(float(line[60:66]))
            except Exception:
                pass
    return st.median(vals) if vals else None


rows = []
for r in mem:
    cid = r["case"]
    rmsd = fnum(r.get("ligand_rmsd_no_msa_A"))
    d = dose.get(cid, {})
    if rmsd is None or d.get("dose") is None:
        continue
    base = ROOT / "runs/out" / f"boltz_results_{cid}__v0_canon" / "predictions" / f"{cid}__v0_canon"
    cj = base / f"confidence_{cid}__v0_canon_model_0.json"
    pdb = base / f"{cid}__v0_canon_model_0.pdb"
    conf = {}
    if cj.exists():
        try:
            conf = json.load(open(cj))
        except Exception:
            conf = {}
    pld = ca_plddt(pdb) if pdb.exists() else None
    rows.append(dict(case=cid, acc=d.get("accession"), dose=d["dose"], ok=int(rmsd <= 2), rmsd=rmsd,
                     complex_plddt=conf.get("complex_plddt"), ligand_iptm=conf.get("ligand_iptm"),
                     confidence_score=conf.get("confidence_score"), ca_plddt=pld))

have = [r for r in rows if r["ca_plddt"] is not None]
print(f"cases with dose+rmsd {len(rows)}; with CA pLDDT {len(have)}")


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk
    a, b = rank(x), rank(y)
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    den = math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
    return num / den if den else float("nan")

logd = [math.log10(r["dose"] + 1) for r in have]
pld = [r["ca_plddt"] for r in have]
cpl = [r["complex_plddt"] for r in have if r["complex_plddt"] is not None]
lipt = [r["ligand_iptm"] for r in have if r["ligand_iptm"] is not None]
print(f"\n[1] dose vs confidence")
print(f"    spearman(log10 dose, CA pLDDT)      = {spearman(logd, pld):+.3f}")
print(f"    spearman(log10 dose, complex_plddt) = {spearman([math.log10(r['dose']+1) for r in have if r['complex_plddt'] is not None], cpl):+.3f}")
print(f"    spearman(log10 dose, ligand_iptm)   = {spearman([math.log10(r['dose']+1) for r in have if r['ligand_iptm'] is not None], lipt):+.3f}")
print(f"    spearman(CA pLDDT, accuracy)        = {spearman(pld, [r['ok'] for r in have]):+.3f}")
print(f"    spearman(ligand_iptm, accuracy)     = {spearman(lipt, [r['ok'] for r in have if r['ligand_iptm'] is not None]):+.3f}")

# tertiles of dose: median pLDDT
srt = sorted(range(len(have)), key=lambda i: have[i]["dose"])
ter = [[srt[i] for i in range(len(srt)) if i * 3 // len(srt) == k] for k in range(3)]
print("\n[2] median CA pLDDT by dose tertile")
for k, idx in enumerate(ter):
    v = [have[i]["ca_plddt"] for i in idx]
    print(f"    T{k+1}: n={len(idx)} dose median={st.median([have[i]['dose'] for i in idx]):.0f} "
          f"pLDDT median={st.median(v):.3f} acc={sum(have[i]['ok'] for i in idx)/len(idx)*100:.1f}%")

# logistic models with cluster bootstrap over accession
X_dose = np.array([[math.log10(r["dose"] + 1)] for r in have])
X_both = np.array([[math.log10(r["dose"] + 1), (r["ca_plddt"] - st.mean(pld)) / (st.pstdev(pld) or 1)] for r in have])
y = np.array([r["ok"] for r in have])
groups = [r["acc"] for r in have]


def fit_ors(X, y, idx=None):
    if idx is not None:
        X, y = X[idx], y[idx]
    m = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    m.fit(X, y)
    return np.exp(m.coef_[0])


ors_d = fit_ors(X_dose, y)
ors_b = fit_ors(X_both, y)
print(f"\n[3] logistic (225 complexes)")
print(f"    unadjusted: OR per 10x dose = {ors_d[0]:.2f}")
print(f"    adjusted  : OR per 10x dose = {ors_b[0]:.2f}   OR per SD pLDDT = {ors_b[1]:.2f}")

random.seed(11)
by_acc = {}
for i, g in enumerate(groups):
    by_acc.setdefault(g, []).append(i)
keys = list(by_acc)
B = []
for _ in range(400):
    idx = []
    for g in random.choices(keys, k=len(keys)):
        idx.extend(by_acc[g])
    idx = [i for i in idx]
    if len({y[i] for i in idx}) < 2:
        continue
    try:
        B.append(list(fit_ors(X_both, y, idx)))
    except Exception:
        pass
B = np.array(B)
print(f"    cluster bootstrap ({len(B)} reps)")

# separate bootstrap for the unadjusted model
Bu = []
random.seed(12)
for _ in range(400):
    idx = [i for g in random.choices(keys, k=len(keys)) for i in by_acc[g]]
    if len({y[i] for i in idx}) < 2:
        continue
    try:
        Bu.append(fit_ors(X_dose, y, idx)[0])
    except Exception:
        pass
Bu = np.array(Bu)
if len(Bu):
    print(f"    unadjusted OR10 95% CI [{np.percentile(Bu,2.5):.2f}, {np.percentile(Bu,97.5):.2f}] (n={len(Bu)})")
if len(B):
    print(f"    adjusted OR10  95% CI [{np.percentile(B[:,0],2.5):.2f}, {np.percentile(B[:,0],97.5):.2f}]")
    print(f"    adjusted OR_SD(pLDDT) 95% CI [{np.percentile(B[:,1],2.5):.2f}, {np.percentile(B[:,1],97.5):.2f}]")

json.dump(rows, open(OUT / "confidence_control.json", "w"), indent=1)
print("\nwrote", OUT / "confidence_control.json")
