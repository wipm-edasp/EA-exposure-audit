"""Corrected Table-5 audit: which Protenix arm did the paper use?

Computes per-case ligand RMSD for four arms on the 226-complex benchmark:
  boltz2 no-MSA, chai no-MSA (chai_out), protenix no-MSA (protenix_out),
  protenix MSA (protenix_out_msa),
then the exposure-dose strata with the paper's tertile edges (8, 54).
"""
import os
import importlib.util, json
from pathlib import Path
import numpy as np
from rdkit import Chem

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
HERE = ROOT / "B_physics_consistency"
spec = importlib.util.spec_from_file_location("mm", HERE / "160_analyze_multimodel.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
CASES = ROOT / "data" / "cases"
OUT = Path(os.environ.get("D4_OUT", "out")).resolve(); OUT.mkdir(parents=True, exist_ok=True)

ARMS = {
    "boltz2_noMSA": ("pdb", lambda c: ROOT / "runs/out" / f"boltz_results_{c}__v0_canon" / "predictions" / f"{c}__v0_canon" / f"{c}__v0_canon_model_0.pdb"),
    "chai_noMSA": ("cif", lambda c: ROOT / "runs/chai_out" / f"{c}__v0_canon" / "pred.model_idx_0.cif"),
    "protenix_noMSA": ("cif", lambda c: ROOT / "runs/protenix_out" / f"{c}__v0_canon" / "seed_42/predictions" / f"{c}__v0_canon_seed_42_sample_0.cif"),
    "protenix_MSA": ("cif", lambda c: ROOT / "runs/protenix_out_msa" / f"{c}__v0_canon" / "seed_42/predictions" / f"{c}__v0_canon_seed_42_sample_0.cif"),
}


def crystal(case):
    mol = Chem.MolFromMolBlock(case["ligand_molblock"], removeHs=True, sanitize=False)
    conf = mol.GetConformer()
    lig = [(a.GetSymbol().upper(), [conf.GetAtomPosition(a.GetIdx()).x,
                                    conf.GetAtomPosition(a.GetIdx()).y,
                                    conf.GetAtomPosition(a.GetIdx()).z]) for a in mol.GetAtoms()]
    ca = np.asarray(next(iter(case["ca"].values())), float)
    return ca, lig


dose = {d["case"]: d.get("dose") for d in json.load(open(ROOT / "results/D4_membership/exposure_dose.json"))}
res = {}
for tag, (kind, getter) in ARMS.items():
    parser = mm.parse_pdb if kind == "pdb" else mm.parse_cif
    vals = {}
    for cdir in sorted(p for p in CASES.iterdir() if p.is_dir()):
        case = json.loads((cdir / "case.json").read_text())
        cid = case["id"]
        p0 = getter(cid)
        if not p0.exists():
            continue
        try:
            prot, lig = parser(p0)
            if len(prot) < 10 or not lig:
                continue
            ca, xtal = crystal(case)
            n = min(len(prot), len(ca))
            rot, tr = mm.kabsch(prot[:n], ca[:n])
            lig_t = [(e, list(rot @ np.asarray(x) + tr)) for e, x in lig]
            r = mm.lig_rmsd(lig_t, xtal)
        except Exception:
            r = None
        if r is not None:
            vals[cid] = float(r)
    a = np.array(list(vals.values()))
    print(f"{tag:16s} n={a.size:3d}  median {np.median(a):5.2f} A  <=2A {100*(a<=2).mean():5.1f}%")
    res[tag] = vals

common = set.intersection(*[set(v) for v in res.values()])
print(f"\ncommon cases scored by all four arms: {len(common)}")
edges = (8.0, 54.0)
print(f"\n{'arm':16s} {'n':>4} " + " ".join(f"{'dose<='+str(int(e)):>12s}" for e in edges) + f" {'>'+str(int(edges[-1])):>12s}")
table = {}
for tag, vals in res.items():
    c = [x for x in common if dose.get(x) is not None]
    a = np.array([vals[x] for x in c]); d = np.array([dose[x] for x in c])
    bins = [d <= edges[0], (d > edges[0]) & (d <= edges[1]), d > edges[1]]
    acc = [float((a[b] <= 2).mean() * 100) for b in bins]
    ns = [int(b.sum()) for b in bins]
    print(f"{tag:16s} {len(c):4d} " + " ".join(f"{v:7.1f}%({k:2d})" for v, k in zip(acc, ns)))
    table[tag] = dict(n=len(c), strata=acc, sizes=ns, pooled=float((a <= 2).mean() * 100),
                      median=float(np.median(a)))
    # bootstrap low-high gap
    rng = np.random.default_rng(3); gaps = []
    for _ in range(3000):
        i = rng.integers(0, len(c), len(c)); aa, dd = a[i], d[i]
        b0 = dd <= edges[0]; b2 = dd > edges[1]
        if b0.sum() < 3 or b2.sum() < 3:
            continue
        gaps.append((aa[b2] <= 2).mean() * 100 - (aa[b0] <= 2).mean() * 100)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    table[tag]["gap_low_high"] = float(acc[2] - acc[0]); table[tag]["gap_ci"] = [float(lo), float(hi)]
    print(f"{'':16s}      low-to-high {acc[2]-acc[0]:+6.1f} pts  95% CI [{lo:+.1f},{hi:+.1f}]")

json.dump(table, open(OUT / "ptx_arms.json", "w"), indent=2)
print(f"\nwrote {OUT/'ptx_arms.json'}")

# --- ceiling-free comparison: logistic OR per tenfold dose, and headroom-normalised gap
def logit_or(x, y):
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(80):
        eta = np.clip(X @ b, -30, 30); pr = 1/(1+np.exp(-eta)); w = np.clip(pr*(1-pr), 1e-8, None)
        z = eta + (y - pr)/w
        b = np.linalg.pinv(X.T @ (X*w[:, None]) + 1e-9*np.eye(2)) @ (X.T @ (w*z))
    eta = np.clip(X @ b, -30, 30); pr = 1/(1+np.exp(-eta))
    Hi = np.linalg.pinv(X.T @ (X*(pr*(1-pr))[:, None]))
    meat = X.T @ (X*((y-pr)**2)[:, None])
    V = Hi @ meat @ Hi
    se = np.sqrt(np.diag(V))
    return float(np.exp(b[1])), float(np.exp(b[1]-1.96*se[1])), float(np.exp(b[1]+1.96*se[1])), float(2*__import__("scipy").stats.norm.sf(abs(b[1]/se[1])))

print("\n=== ceiling-free: logistic OR per tenfold dose (211 common cases)")
for tag, vals in res.items():
    c = [x for x in common if dose.get(x) is not None]
    a = np.array([1.0 if vals[x] <= 2 else 0.0 for x in c])
    d = np.log10(np.array([dose[x] for x in c], float) + 1)
    if a.std() == 0:
        print(f"{tag:16s} OR undefined (accuracy is constant {a.mean()*100:.0f}%)"); continue
    orr, lo, hi, pv = logit_or(d, a)
    print(f"{tag:16s} OR {orr:5.2f} [{lo:.2f},{hi:.2f}] p={pv:.3g}")
    table[tag]["or10"], table[tag]["or10_ci"], table[tag]["or10_p"] = orr, [lo, hi], pv

print("\n=== gain as a fraction of available headroom (low -> high dose)")
for tag, vals in res.items():
    c = [x for x in common if dose.get(x) is not None]
    a = np.array([vals[x] for x in c]); d = np.array([dose[x] for x in c])
    b0 = d <= edges[0]; b2 = d > edges[1]
    acc0 = (a[b0] <= 2).mean()*100; acc2 = (a[b2] <= 2).mean()*100
    head = 100 - acc0
    print(f"{tag:16s} {acc0:5.1f}% -> {acc2:5.1f}%   gain {acc2-acc0:+6.1f} of {head:5.1f} available = {(acc2-acc0)/head*100 if head>1 else float('nan'):5.1f}%")
    table[tag]["headroom_frac"] = float((acc2-acc0)/head*100) if head > 1 else None
json.dump(table, open(OUT / "ptx_arms.json", "w"), indent=2)
print("\nrewrote", OUT / "ptx_arms.json")
