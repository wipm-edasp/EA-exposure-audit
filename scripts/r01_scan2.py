"""Pose-swap v2: offset-tolerant CA alignment and ligand-copy selection.

Fixes two artefacts of v1 that suppressed the yield:
  * sibling constructs are longer/shorter -> align with an offset search, not by index;
  * a sibling may carry several copies of the ligand -> pick the copy whose heavy-atom
    count matches the benchmark ligand.
"""
import os
import gzip, json, re, sys
from pathlib import Path
import numpy as np

import pose_swap_pilot as psp

ROOT = psp.ROOT; OUT = psp.OUT
LOG = Path(os.environ.get("D4_OUT", "out")).resolve() / "scan.log"


def parse_cif2(path):
    txt = gzip.open(path, "rt", errors="ignore").read() if str(path).endswith(".gz") else open(path, errors="ignore").read()
    tags, started = [], False
    ca, lig = {}, []
    for line in txt.splitlines():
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
            try:
                xyz = [float(g["Cartn_x"]), float(g["Cartn_y"]), float(g["Cartn_z"])]
            except Exception:
                continue
            comp = g.get("label_comp_id", "").strip('"')
            atom = g.get("label_atom_id", "").strip('"')
            chain = g.get("auth_asym_id", g.get("label_asym_id", "?")).strip('"')
            seq = g.get("auth_seq_id", g.get("label_seq_id", "?")).strip('"')
            kind = g.get("group_PDB", "")
            if kind == "ATOM" and atom == "CA":
                ca.setdefault(chain, []).append(xyz)
            elif kind == "HETATM":
                el = g.get("type_symbol", "").strip('"').upper()
                if el != "H":
                    lig.append((comp, el, xyz, (chain, seq)))
    return ca, lig


def best_offset_fit(A1, A0, max_off=None):
    """return (rmsd, offset) for the best contiguous CA match of A0 inside A1"""
    n = len(A0)
    if len(A1) < n:
        return (999.0, -1)
    max_off = len(A1) - n if max_off is None else min(max_off, len(A1) - n)
    best = (999.0, -1)
    for off in range(0, max_off + 1):
        rot, tr = psp.mm.kabsch(A1[off:off + n], A0)
        pred = (rot @ A1[off:off + n].T).T + tr
        r = float(np.sqrt(((pred - A0) ** 2).sum(1).mean()))
        if r < best[0]:
            best = (r, off)
    return best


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

rows = []
for cid, sibs in sorted(pairs.items()):
    case = json.loads((ROOT / "data/cases" / cid / "case.json").read_text())
    ca0, lig0 = psp.crystal(case)
    ch0 = next(iter(ca0)); A0 = np.asarray(ca0[ch0], float)
    n0 = len(lig0)
    pred = ROOT / "runs/out" / f"boltz_results_{cid}__v0_canon" / "predictions" / f"{cid}__v0_canon" / f"{cid}__v0_canon_model_0.pdb"
    lig = cid.split("_", 1)[1]
    best = None
    for s in sibs[:4]:
        p = OUT / f"{s}.cif.gz"
        if not p.exists():
            try:
                p.write_bytes(psp.http(f"https://files.rcsb.org/download/{s.upper()}.cif.gz", timeout=90))
            except Exception:
                continue
        try:
            ca1, ligall = parse_cif2(p)
        except Exception:
            continue
        # group ligand copies by (chain, seq) and keep those matching the atom count
        groups = {}
        for comp, el, xyz, key in ligall:
            if comp == lig:
                groups.setdefault(key, []).append((el, xyz))
        if not groups:
            continue
        key, atoms = min(groups.items(), key=lambda kv: abs(len(kv[1]) - n0))
        if abs(len(atoms) - n0) > 2:
            continue
        for ch, A1 in ca1.items():
            A1 = np.asarray(A1, float)
            rms, off = best_offset_fit(A1, A0)
            if rms > 2.0:
                continue
            rot, tr = psp.mm.kabsch(A1[off:off + len(A0)], A0)
            lig1t = [(el, list(rot @ np.asarray(x) + tr)) for el, x in atoms]
            r01 = psp.mm.lig_rmsd(lig1t, lig0)
            if r01 is None:
                continue
            if best is None or rms < best[2]:
                best = (s, ch, rms, r01, lig1t, off)
    if best is None:
        print(f"{cid:14s} no usable sibling", flush=True); continue
    s, ch, rms, r01, lig1t, off = best
    rec = dict(case=cid, sib=s, ca_rmsd=round(rms, 2), offset=off, r01=round(r01, 2))
    if pred.exists():
        prot, plig = psp.mm.parse_pdb(pred)
        n = min(len(prot), len(A0))
        rot, tr = psp.mm.kabsch(np.asarray(prot[:n], float), A0[:n])
        pt = [(e, list(rot @ np.asarray(x) + tr)) for e, x in plig]
        d0 = psp.mm.lig_rmsd(pt, lig0); d1 = psp.mm.lig_rmsd(pt, lig1t)
        rec.update(d0=round(d0, 2) if d0 else None, d1=round(d1, 2) if d1 else None)
    rows.append(rec)
    print(rec, flush=True)

json.dump(rows, open(OUT / "r01_scan2.json", "w"), indent=2)
r = np.array([x["r01"] for x in rows]) if rows else np.array([])
print(f"\nusable pairs {len(rows)}")
if len(r):
    print(f"R0-R1 median {np.median(r):.2f} A, >1 A {int((r>1).sum())}, >2 A {int((r>2).sum())}")
sel = [x for x in rows if x.get("d0") is not None and x.get("d1") is not None]
if sel:
    d0 = np.array([x["d0"] for x in sel]); d1 = np.array([x["d1"] for x in sel]); rr = np.array([x["r01"] for x in sel])
    print(f"with predictions n={len(sel)}; median d0 {np.median(d0):.2f}, d1 {np.median(d1):.2f}")
    big = rr > 1.0
    if big.sum():
        print(f"R0-R1>1 A (n={int(big.sum())}): d0 {np.median(d0[big]):.2f} vs d1 {np.median(d1[big]):.2f}; "
              f"closer to sibling {int((d1[big]<d0[big]).sum())}/{int(big.sum())}")
