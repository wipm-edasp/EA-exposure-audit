import os
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(os.environ.get("D4_ROOT", ".")).resolve()
SRC = Path(os.environ.get("D4_PDBBIND", ROOT / "pdbbind_core" / "v2013-core")).resolve()
OUT = Path(os.environ.get("D4_PDBBIND_INPUTS", ROOT / "pdbbind_core" / "inputs")).resolve()
OUT.mkdir(parents=True, exist_ok=True)

AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
      "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
      "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
      "SEC": "U", "PYL": "O"}


def protein_seq(pdb):
    chains = {}
    for line in pdb.read_text(errors="ignore").splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        chains.setdefault(line[21], []).append((line[22:27], line[17:20].strip()))
    if not chains:
        return None
    chain = max(chains, key=lambda c: len(chains[c]))
    seen, seq = set(), []
    for num, res in chains[chain]:
        if num in seen:
            continue
        seen.add(num)
        if res in AA:
            seq.append(AA[res])
    return "".join(seq) if seq else None


def ligand_smiles(sdf, mol2):
    for path in (sdf, mol2):
        if not path.exists():
            continue
        try:
            if path.suffix.lower() == ".sdf":
                mol = Chem.MolFromMolFile(str(path), removeHs=True, sanitize=True)
            else:
                mol = Chem.MolFromMol2File(str(path), removeHs=True, sanitize=True)
            if mol is None:
                continue
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
            if frags:
                mol = max(frags, key=lambda m: m.GetNumAtoms())
            smi = Chem.MolToSmiles(mol)
            if smi:
                return smi
        except Exception:
            pass
    return None


rows = []
for d in sorted(p for p in SRC.iterdir() if p.is_dir()):
    cid = d.name.lower()
    pdb = d / f"{cid}_protein.pdb"
    sdf = d / f"{cid}_ligand.sdf"
    mol2 = d / f"{cid}_ligand.mol2"
    if not pdb.exists():
        continue
    seq = protein_seq(pdb)
    smi = ligand_smiles(sdf, mol2)
    if not seq or not smi:
        print("SKIP", cid, "seq", bool(seq), "smi", bool(smi))
        continue
    text = (f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {seq}\n"
            f"      msa: empty\n  - ligand:\n      id: LIG\n      smiles: '{smi}'\n")
    (OUT / f"{cid}.yaml").write_text(text, encoding="utf-8")
    rows.append((cid, len(seq), smi))
with open(OUT.parent / "cases.csv", "w", newline="", encoding="utf-8") as f:
    import csv
    w = csv.writer(f)
    w.writerow(["pdb_id", "n_residues", "smiles"])
    w.writerows(rows)
print("wrote", len(rows), "yaml")
