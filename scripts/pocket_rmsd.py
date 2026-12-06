"""Pocket-level sensitivity for D4.

For each benchmark case and arm, align on protein C-alpha atoms of binding-site residues
(any atom within 8 A of the crystal ligand; fallback 12 A), then report the ligand RMSD.
Also report the RMSD of the pocket C-alpha atoms after the global protein fit.
Requires data/cases/<case>/case.json and runs/out[_msa]/... predictions.

Usage: python3 pocket_rmsd.py --root /path/to/project --out pocket_level_case_list.csv
"""
import argparse, json, os, re
import numpy as np
from scipy.optimize import linear_sum_assignment
from rdkit import Chem

ELEMS={"C","N","O","S","P","F","CL","BR","I","B","SI","SE"}
REC=re.compile(r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+\d+\.\d+\s+\d+\.\d+")

def read_pred(path):
    prot=[]; lig=[]
    for line in open(path,errors="ignore"):
        if not (line.startswith("ATOM") or line.startswith("HETATM")): continue
        m=REC.search(line)
        if not m: continue
        xyz=[float(m.group(1)),float(m.group(2)),float(m.group(3))]
        name=line[12:16].strip(); toks=line.split(); elem=""
        if toks and toks[-1].isalpha() and len(toks[-1])<=2: elem=toks[-1].upper()
        if not elem: elem=re.sub(r"[^A-Za-z]","",name)[:1].upper()
        if line.startswith("ATOM"):
            if name=="CA": prot.append(xyz)
        elif elem in ELEMS and line[21:22]=="L": lig.append((elem,xyz))
    return np.asarray(prot,float),lig

def crystal_lig(case):
    mol=Chem.MolFromMolBlock(case["ligand_molblock"],removeHs=True,sanitize=False)
    if mol is None: return []
    conf=mol.GetConformer(); out=[]
    for atom in mol.GetAtoms():
        p=conf.GetAtomPosition(atom.GetIdx()); out.append((atom.GetSymbol().upper(),[p.x,p.y,p.z]))
    return out

def kabsch(p,q):
    pc=p-p.mean(0); qc=q-q.mean(0); u,_,vt=np.linalg.svd(pc.T@qc); d=np.sign(np.linalg.det(vt.T@u.T))
    rot=vt.T@np.diag([1.,1.,d])@u.T; return rot,q.mean(0)-rot@p.mean(0)

def lig_rmsd(a,b):
    if not a or not b or len(a)!=len(b): return float("nan"),len(a),len(b)
    ea=[x[0] for x in a]; eb=[x[0] for x in b]
    xa=np.asarray([x[1] for x in a]); xb=np.asarray([x[1] for x in b]); big=1e6
    cost=np.full((len(a),len(b)),big)
    for i,ei in enumerate(ea):
        for j,ej in enumerate(eb):
            if ei==ej: cost[i,j]=np.linalg.norm(xa[i]-xb[j])
    r,c=linear_sum_assignment(cost)
    if cost[r,c].max()>=big: return float("nan"),len(a),len(b)
    d=xa[r]-xb[c]; return float(np.sqrt((d*d).sum(1).mean())),len(a),len(b)

def one(root,cid,arm):
    cj=os.path.join(root,"data","cases",cid,"case.json")
    if not os.path.exists(cj): return None
    case=json.load(open(cj)); A=np.asarray(next(iter(case["ca"].values())),float)
    d="out" if arm=="nomsa" else "out_msa"; name=f"{cid}__v0_canon"
    p=os.path.join(root,"runs",d,f"boltz_results_{name}","predictions",name,f"{name}_model_0.pdb")
    if not os.path.exists(p): return None
    P,L=read_pred(p); Lc=crystal_lig(case)
    if len(P)==0 or not L or not Lc: return None
    n=min(len(P),len(A)); rot,tr=kabsch(P[:n],A[:n])
    Lcxyz=np.asarray([x[1] for x in Lc])
    dmin=np.min(np.linalg.norm(A[:,None,:]-Lcxyz[None,:,:],axis=2),axis=1)
    idx=np.where(dmin<=8.0)[0]
    if len(idx)<3: idx=np.where(dmin<=12.0)[0]
    idx=idx[idx<n]
    if len(idx)<3: idx=np.arange(n)
    Pp=(rot@P[idx].T).T+tr
    pp=float(np.sqrt(((Pp-A[idx])**2).sum(1).mean()))
    Lp=[(e,(rot@np.asarray(x)+tr).tolist()) for e,x in L]
    g,_,_=lig_rmsd(Lp,Lc)
    rot2,tr2=kabsch(P[idx],A[idx])
    Lp2=[(e,(rot2@np.asarray(x)+tr2).tolist()) for e,x in L]
    pk,_,_=lig_rmsd(Lp2,Lc)
    return (cid,arm,g,pk,pp,int(len(idx)),int(n),int(len(L)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="pocket_level_case_list.csv")
    a=ap.parse_args()
    rows=[]
    for cid in sorted(os.listdir(os.path.join(a.root,"data","cases"))):
        for arm in ("nomsa","msa"):
            r=one(a.root,cid,arm)
            if r: rows.append(r)
    with open(a.out,"w",encoding="utf-8") as f:
        f.write("case,arm,global_lig_A,pocket_lig_A,pocket_prot_A,n_pocket,n_ca,n_lig\n")
        for r in rows:
            f.write("%s,%s,%.4f,%.4f,%.4f,%d,%d,%d\n"%r)
    print("wrote",a.out,len(rows),"rows")

if __name__=="__main__":
    main()
