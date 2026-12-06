"""Pose-swap pilot: does a co-folding prediction favour a training pose over a held-out pose?

For each out-of-index benchmark complex that has a pre-cutoff sibling structure
(same UniProt, same ligand code, released on or before 2021-09-29), we compare the
Boltz-2 prediction P with
  R0 = the benchmark's own (unseen) crystal pose, and
  R1 = the sibling's crystal pose, superposed on the benchmark via CA.
If the model memorised the protein-ligand complex it saw, d(P,R1) < d(P,R0).
"""
import os
import gzip, io, json, math, ssl, sys, time, urllib.request
from pathlib import Path
import numpy as np
from rdkit import Chem

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
HERE = ROOT / "B_physics_consistency"
import importlib.util
spec = importlib.util.spec_from_file_location("mm", HERE / "160_analyze_multimodel.py")
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)

OUT = Path(os.environ.get("D4_OUT", "out")).resolve(); OUT.mkdir(parents=True, exist_ok=True)
CTX = ssl._create_unverified_context()   # public PDB data only

def http(url, data=None, timeout=40):
    req = urllib.request.Request(url, data=data,
                                 headers={"User-Agent": "pose-swap/1.0",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"

def siblings(acc, lig, cutoff="2021-09-29T00:00:00Z", rows=80):
    """Entries containing the same UniProt accession and the same ligand code."""
    T = lambda a, v, op="exact_match": {"type": "terminal", "service": "text",
                                         "parameters": {"attribute": a, "operator": op, "value": v}}
    u = T("rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", acc)
    l = T("rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", lig)
    d = T("rcsb_accession_info.initial_release_date", cutoff, "less_or_equal")
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [u, l, d]},
         "return_type": "entry", "request_options": {"paginate": {"start": 0, "rows": rows}}}
    try:
        res = json.loads(http(SEARCH, json.dumps(q).encode()))
    except Exception:
        q["query"]["nodes"] = [u, l]           # date filter is a convenience only
        try:
            res = json.loads(http(SEARCH, json.dumps(q).encode()))
        except Exception as e:
            return [], f"{type(e).__name__}: {e}"
    return [r["identifier"].lower() for r in res.get("result_set", [])], None


def release(pdb):
    try:
        d = json.loads(http(f"https://data.rcsb.org/rest/v1/core/entry/{pdb.upper()}"))
        return d.get("rcsb_accession_info", {}).get("initial_release_date", "")[:10]
    except Exception:
        return ""


def parse_cif(path):
    """return dict chain -> CA coords, list of (comp, element, xyz) for HETATM"""
    txt = gzip.open(path, "rt", errors="ignore").read() if str(path).endswith(".gz") else open(path, errors="ignore").read()
    tags, started = [], False
    ca = {}
    lig = []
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
            kind = g.get("group_PDB", "")
            if kind == "ATOM" and atom == "CA":
                ca.setdefault(chain, []).append(xyz)
            elif kind == "HETATM":
                el = g.get("type_symbol", "").strip('"').upper()
                if el != "H":
                    lig.append((comp, el, xyz, atom))
    return ca, lig


def crystal(case):
    mol = Chem.MolFromMolBlock(case["ligand_molblock"], removeHs=True, sanitize=False)
    conf = mol.GetConformer()
    lig = [(a.GetSymbol().upper(), [conf.GetAtomPosition(a.GetIdx()).x,
                                    conf.GetAtomPosition(a.GetIdx()).y,
                                    conf.GetAtomPosition(a.GetIdx()).z]) for a in mol.GetAtoms()]
    return {ch: np.asarray(v, float) for ch, v in case["ca"].items()}, lig


def main(n_cases=20):
    mem = json.load(open(ROOT / "results/D4_membership/exposure_dose.json"))
    info = {m["case"]: m for m in mem}
    # out-of-index, protein seen (dose>0), evenly spaced by dose
    cand = []
    for cdir in sorted((ROOT / "data/cases").iterdir()):
        if not cdir.is_dir():
            continue
        case = json.loads((cdir / "case.json").read_text())
        cid = case["id"]; pdb, lig = cid.split("_", 1)
        m = info.get(cid)
        if not m or m.get("dose") in (None, 0):
            continue
        if m.get("accession") is None:
            continue
        cand.append((cid, pdb, lig, m["accession"], m["dose"]))
    cand.sort(key=lambda x: x[4])
    step = max(1, len(cand) // n_cases)
    pick = cand[::step][:n_cases]
    print(f"out-of-index candidates with dose>0: {len(cand)}; pilot {len(pick)}")

    rows = []
    for cid, pdb, lig, acc, dose in pick:
        case = json.loads((ROOT / "data/cases" / cid / "case.json").read_text())
        ca0, lig0 = crystal(case)
        ch0 = next(iter(ca0)); A0 = ca0[ch0]
        pred = ROOT / "runs/out" / f"boltz_results_{cid}__v0_canon" / "predictions" / f"{cid}__v0_canon" / f"{cid}__v0_canon_model_0.pdb"
        rec = dict(case=cid, pdb=pdb, lig=lig, acc=acc, dose=dose)
        sibs, err = siblings(acc, lig)
        sibs = [s for s in sibs if s != pdb.lower()]
        sibs = [s for s in sibs if (release(s) or "0000") <= "2021-09-29"] if sibs else sibs
        rec["n_sib"] = len(sibs)
        if not sibs:
            rec["status"] = f"no sibling {err or ''}"
            rows.append(rec); print(rec); continue
        best = None
        for s in sibs[:12]:
            try:
                raw = http(f"https://files.rcsb.org/download/{s.upper()}.cif.gz", timeout=60)
                p = OUT / f"{s}.cif.gz"; p.write_bytes(raw)
                ca1, ligall = parse_cif(p)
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
                rot, tr = mm.kabsch(A1[:n], A0[:n])
                rms = float(np.sqrt((((rot @ A1[:n].T).T + tr - A0[:n]) ** 2).sum(1).mean()))
                if rms > 2.0:
                    continue
                lig1t = [(el, list(rot @ np.asarray(x) + tr)) for el, x in lig1]
                r01 = mm.lig_rmsd(lig1t, lig0)
                if r01 is None:
                    continue
                if best is None or rms < best[2]:
                    best = (s, ch, rms, r01, lig1t)
        if best is None:
            rec["status"] = "no usable sibling (CA alignment failed or ligand missing)"
            rows.append(rec); print(rec); continue
        s, ch, rms, r01, lig1t = best
        rec.update(sib=s, chain=ch, ca_rmsd=round(rms, 2), r01=round(r01, 2))
        if pred.exists():
            prot, plig = mm.parse_pdb(pred)
            n = min(len(prot), len(A0))
            rot, tr = mm.kabsch(prot[:n], A0[:n])
            pt = [(e, list(rot @ np.asarray(x) + tr)) for e, x in plig]
            d0 = mm.lig_rmsd(pt, lig0)
            d1 = mm.lig_rmsd(pt, lig1t)
            rec.update(d0=round(d0, 2) if d0 else None, d1=round(d1, 2) if d1 else None,
                       closer="R1(sibling)" if (d0 is not None and d1 is not None and d1 < d0) else "R0(held-out)")
        else:
            rec["status"] = "prediction missing"
        rows.append(rec)
        print({k: rec[k] for k in rec if k not in ("sib",)})
        time.sleep(0.3)

    ok = [r for r in rows if "d0" in r and r.get("d0") is not None]
    print(f"\nusable pairs: {len(ok)}/{len(rows)}")
    if ok:
        d0 = np.array([r["d0"] for r in ok]); d1 = np.array([r["d1"] for r in ok]); r01 = np.array([r["r01"] for r in ok])
        print(f"median d(P,R0)={np.median(d0):.2f}  d(P,R1)={np.median(d1):.2f}  R0-R1={np.median(r01):.2f}")
        print(f"closer to the sibling: {sum(r['closer'].startswith('R1') for r in ok)}/{len(ok)}")
        big = r01 > 1.0
        if big.sum():
            print(f"restricted to R0-R1 > 1 A (n={int(big.sum())}): d0 {np.median(d0[big]):.2f} vs d1 {np.median(d1[big]):.2f};"
                  f" closer to sibling {sum(d1[big] < d0[big])}/{int(big.sum())}")
    json.dump(rows, open(OUT / "pose_swap_pilot.json", "w"), indent=2)
    print("wrote", OUT / "pose_swap_pilot.json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
