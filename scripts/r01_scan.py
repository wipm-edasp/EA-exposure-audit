"""Power check for the pose-swap design: how different are the sibling crystal poses?

For every benchmark complex that has a same-protein/same-ligand pre-cutoff sibling,
superpose the sibling on the benchmark by CA and measure the ligand displacement
R0-R1. Only pairs with R0-R1 large enough can discriminate memorisation from
generalisation.
"""
import os
import json, re, sys
from pathlib import Path
import numpy as np

import pose_swap_pilot as psp

ROOT = psp.ROOT
OUT = psp.OUT
LOG = Path(os.environ.get("D4_OUT", "out")).resolve() / "scan.log"

pairs = {}
for line in open(LOG):
    if "JSONDecodeError" in line or "sibs=" not in line:
        continue
    m = re.match(r"(\S+)\s+dose=\s*(\S+)\s+total=\s*\S+\s+sibs=\s*(\d+)\s*\[(.*)\]", line.strip())
    if not m:
        continue
    cid, dose, n, rest = m.groups()
    sibs = re.findall(r"'([0-9a-zA-Z]{4})'", rest)
    if sibs:
        pairs[cid] = sibs

print(f"cases with a sibling list: {len(pairs)}")
rows = []
for cid, sibs in sorted(pairs.items()):
    case = json.loads((ROOT / "data/cases" / cid / "case.json").read_text())
    ca0, lig0 = psp.crystal(case)
    ch0 = next(iter(ca0)); A0 = ca0[ch0]
    pred = ROOT / "runs/out" / f"boltz_results_{cid}__v0_canon" / "predictions" / f"{cid}__v0_canon" / f"{cid}__v0_canon_model_0.pdb"
    lig = cid.split("_", 1)[1]
    best = None
    for s in sibs[:3]:
        try:
            raw = psp.http(f"https://files.rcsb.org/download/{s.upper()}.cif.gz", timeout=90)
            p = OUT / f"{s}.cif.gz"; p.write_bytes(raw)
            ca1, ligall = psp.parse_cif(p)
        except Exception as e:
            continue
        lig1 = [(el, xyz) for comp, el, xyz, atom in ligall if comp == lig]
        if not lig1:
            continue
        for ch, A1 in ca1.items():
            A1 = np.asarray(A1, float)
            if len(A1) < 0.8 * len(A0):
                continue
            n = min(len(A0), len(A1))
            rot, tr = psp.mm.kabsch(A1[:n], A0[:n])
            rms = float(np.sqrt((((rot @ A1[:n].T).T + tr - A0[:n]) ** 2).sum(1).mean()))
            if rms > 2.0:
                continue
            lig1t = [(el, list(rot @ np.asarray(x) + tr)) for el, x in lig1]
            r01 = psp.mm.lig_rmsd(lig1t, lig0)
            if r01 is None:
                continue
            if best is None or rms < best[2]:
                best = (s, ch, rms, r01, lig1t)
    if best is None:
        print(f"{cid:14s} no usable sibling"); continue
    s, ch, rms, r01, lig1t = best
    rec = dict(case=cid, sib=s, ca_rmsd=round(rms, 2), r01=round(r01, 2))
    if pred.exists():
        prot, plig = psp.mm.parse_pdb(pred)
        n = min(len(prot), len(A0))
        rot, tr = psp.mm.kabsch(prot[:n], A0[:n])
        pt = [(e, list(rot @ np.asarray(x) + tr)) for e, x in plig]
        d0 = psp.mm.lig_rmsd(pt, lig0); d1 = psp.mm.lig_rmsd(pt, lig1t)
        rec.update(d0=round(d0, 2) if d0 else None, d1=round(d1, 2) if d1 else None)
    rows.append(rec)
    print(rec, flush=True)

json.dump(rows, open(OUT / "r01_scan.json", "w"), indent=2)
r = np.array([x["r01"] for x in rows])
print(f"\nusable pairs {len(rows)}; R0-R1 median {np.median(r):.2f} A, "
      f">1 A {int((r>1).sum())}, >2 A {int((r>2).sum())}")
sel = [x for x in rows if x.get("d0") is not None and x.get("d1") is not None]
if sel:
    d0 = np.array([x["d0"] for x in sel]); d1 = np.array([x["d1"] for x in sel]); rr = np.array([x["r01"] for x in sel])
    print(f"with predictions: n={len(sel)}  median d0 {np.median(d0):.2f}  d1 {np.median(d1):.2f}")
    big = rr > 1.0
    if big.sum():
        print(f"R0-R1>1 A (n={int(big.sum())}): median d0 {np.median(d0[big]):.2f} vs d1 {np.median(d1[big]):.2f}; "
              f"closer to sibling {int((d1[big]<d0[big]).sum())}/{int(big.sum())}")
