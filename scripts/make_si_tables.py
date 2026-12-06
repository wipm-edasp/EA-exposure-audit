"""Generate Source Data tables for the D4, D3 and D2 supplementary information."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\CryoProbe\Documents\OpenScience\projects\Natrure文章\.worktrees\new-direction-isolated")
RES = ROOT / "results"


def load(p):
    return json.loads((RES / p).read_text())


# ---------------------------------------------------------------- D4
chain = load("D4_membership/chain_level2.json")["rows"]
perf = {r["case"]: r for r in load("D3_channel_matrix/msa225.json")}
gaps = {r["case"]: r for r in load("D4_membership/chain_gap_check.json")["rows"]}

d4 = ROOT / "papers/D4_membership"
d4.mkdir(parents=True, exist_ok=True)
rows = []
for r in sorted(chain, key=lambda x: x["case"]):
    p = perf.get(r["case"], {})
    g = gaps.get(r["case"], {})
    rows.append({
        "case": r["case"], "pdb": r["pdb"], "release_date": r["release"] or "",
        "resolution_A": r["resolution"] if r["resolution"] is not None else "",
        "chain_count": r["chain_count"] if r["chain_count"] is not None else "",
        "in_training_set": int(bool(r["in_index"]) and bool(g.get("passes", True))),
        "assessed_chain": g.get("chain", ""),
        "max_consecutive_CA_gap_A": g.get("worst_gap", ""),
        "ligand_rmsd_no_msa_A": p.get("nomsa", ""),
        "ligand_rmsd_full_msa_A": p.get("msa", ""),
    })
with open(d4 / "source_data_membership.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("D4 source data rows:", len(rows), "in-set:", sum(r["in_training_set"] for r in rows))

# ---------------------------------------------------------------- D3
uni = load("D3_channel_matrix/unified_eval.json")
uni_arms = defaultdict(list)
for r in uni:
    for k, v in r.items():
        if k not in ("id", "seed") and isinstance(v, (int, float)):
            uni_arms[r["id"]].append((k, v))

arms = ["nomsa", "msa", "water", "ion", "prot"]
d3 = ROOT / "papers/D3_channel_matrix"
d3.mkdir(parents=True, exist_ok=True)
by = defaultdict(dict)
for r in uni:
    for a in arms:
        if a in r:
            by[r["id"]].setdefault(a, []).append(r[a])
with open(d3 / "source_data_unified.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case", "nomsa_A", "msa_A", "water_A", "ion_A", "prot_A", "n_arms", "n_seeds"])
    for cid in sorted(by):
        row = [cid]
        for a in arms:
            v = by[cid].get(a, [])
            row.append(round(float(np.mean(v)), 3) if v else "")
        row.append(len(by[cid]))
        row.append(max(len(by[cid][a]) for a in by[cid]))
        w.writerow(row)
print("D3 unified cases:", len(by))

# MSA at benchmark scale
m225 = load("D3_channel_matrix/msa225.json")
with open(d3 / "source_data_msa225.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case", "ligand_rmsd_no_msa_A", "ligand_rmsd_full_msa_A", "difference_A"])
    for r in m225:
        if r.get("nomsa") is None:
            continue
        diff = "" if r.get("msa") is None else round(r["msa"] - r["nomsa"], 3)
        w.writerow([r["case"], r["nomsa"], r.get("msa", ""), diff])
print("D3 msa225 rows:", sum(1 for r in m225 if r.get("nomsa") is not None))

# three-arm
tri = load("D3_channel_matrix/three_arm_disk.json")
with open(d3 / "source_data_three_arm.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case", "no_msa_A", "templates_A", "full_msa_A", "n_templates"])
    for r in tri:
        if all(r.get(k) is not None for k in ("nomsa", "tpl", "msa")):
            w.writerow([r["case"], r["nomsa"], r["tpl"], r["msa"], r.get("n_tpl", "")])
print("D3 three-arm rows:", sum(1 for r in tri if all(r.get(k) is not None for k in ("nomsa", "tpl", "msa"))))

# ---------------------------------------------------------------- D2
ev = load("D2_consequence_eval.json")
byc = defaultdict(lambda: defaultdict(list))
for r in ev:
    for k in ("rmsd_A", "rmsd_B", "rmsd_C", "disp_AB", "disp_AC", "disp_BC", "clash_A"):
        if r.get(k) is not None:
            byc[r["id"]][k].append(r[k])
    byc[r["id"]]["aid"].append(r["aid"])
d2 = ROOT / "papers/D2_environment"
d2.mkdir(parents=True, exist_ok=True)
with open(d2 / "source_data_aid_test.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case", "aid", "rmsd_A", "rmsd_B", "rmsd_C", "disp_A_to_B", "disp_A_to_C",
                "disp_B_to_C", "clash_A_fraction", "n_seeds"])
    for cid in sorted(byc):
        d = byc[cid]
        w.writerow([cid, d["aid"][0]] + [round(float(np.mean(d[k])), 3) for k in
                                         ("rmsd_A", "rmsd_B", "rmsd_C", "disp_AB", "disp_AC",
                                          "disp_BC", "clash_A")] + [len(d["rmsd_A"])])
print("D2 cases:", len(byc))

cov = load("W_water/20261118_training_audit/environment_census_v2.json")["summary"]
pock = load("W_water/20261118_training_audit/aid_in_pocket.json")["summary"]
with open(d2 / "source_data_coverage.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["quantity", "n", "percent_or_value"])
    for k in ("has_aid", "has_metal", "has_cofactor", "has_sugar", "has_alt", "has_mse"):
        w.writerow([k, cov[k]["n"], cov[k]["pct"]])
    for k in ("within_3.5", "within_4.0", "within_5.0", "within_8.0"):
        w.writerow([k, pock[k]["n"], pock[k]["pct"]])
print("D2 coverage rows written; aid within 4 A:", pock["within_4.0"])
