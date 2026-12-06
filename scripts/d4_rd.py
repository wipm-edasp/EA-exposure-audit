"""D4 optimization: sharp RD at the index cutoff + covariate adjustment.

Running variable: days between deposition and the OpenFold3 index cutoff (2021-09-29).
Treatment: in_index (== release on or before the cutoff) -> deterministic in this benchmark,
so the design is a sharp RD; the estimand is the jump in accuracy at the cutoff.
"""
import json, os, sys
import numpy as np
from scipy import stats
from common import ols_hc1, logit_hc1

ROOT = os.path.expanduser("~/work/nature")
MEM = f"{ROOT}/submission/D4_NCS_2026-11-24/source_data/source_data_membership.csv"
DOSE = f"{ROOT}/export/2026-11-23/08_reproduce/results/D4_membership/exposure_dose.json"
CUT = "2021-09-29"
OUT = f"{ROOT}/out"
os.makedirs(OUT, exist_ok=True)


def load():
    import csv, datetime as dt
    cut = dt.date.fromisoformat(CUT)
    dose = {d["case"]: d.get("dose") for d in json.load(open(DOSE, encoding="utf-8"))}
    rows = []
    for r in csv.DictReader(open(MEM, encoding="utf-8")):
        try:
            rel = dt.date.fromisoformat(r["release_date"])
        except Exception:
            continue
        def f(x):
            try:
                return float(x)
            except Exception:
                return None
        rows.append(dict(case=r["case"], rel=rel, d=(rel - cut).days,
                         inidx=1 if r["in_training_set"] == "1" else 0,
                         res=f(r["resolution_A"]),
                         y0=f(r["ligand_rmsd_no_msa_A"]), y1=f(r["ligand_rmsd_full_msa_A"]),
                         dose=dose.get(r["case"])))
    return rows


def rd(rows, key, h, inter=True, donut=0):
    s = [r for r in rows if r[key] is not None and abs(r["d"]) <= h and abs(r["d"]) > donut]
    if len(s) < 8:
        return None
    d = np.array([r["d"] for r in s], float) / 365.0
    D = np.array([r["inidx"] for r in s], float)
    y = np.array([1.0 if r[key] <= 2 else 0.0 for r in s])
    X = np.column_stack([np.ones_like(d), D, d, D * d]) if inter else np.column_stack([np.ones_like(d), D, d])
    b, se, p, n = ols_hc1(X, y)
    pre = [r for r in s if r["inidx"] == 1]; post = [r for r in s if r["inidx"] == 0]
    a1 = np.mean([1.0 if r[key] <= 2 else 0.0 for r in pre]); a0 = np.mean([1.0 if r[key] <= 2 else 0.0 for r in post])
    tab = [[sum(1 for r in pre if r[key] <= 2), len(pre) - sum(1 for r in pre if r[key] <= 2)],
           [sum(1 for r in post if r[key] <= 2), len(post) - sum(1 for r in post if r[key] <= 2)]]
    fish = stats.fisher_exact(tab).pvalue
    return dict(h=h, n=n, n_pre=len(pre), n_post=len(post), jump=float(b[1]), se=float(se[1]),
                p=float(p[1]), acc_pre=a1, acc_post=a0, diff=float(a1 - a0), fisher=float(fish),
                slope_pre=float(b[2]), slope_post=float(b[2] + b[3]) if inter else None)


def main():
    rows = load()
    mis = [r for r in rows if (r["d"] <= 0) != (r["inidx"] == 1)]
    print(f"cases {len(rows)}  treatment/date mismatches {len(mis)}")
    res = {"cutoff": CUT, "n": len(rows), "mismatch": len(mis), "rd": {}, "adjacent_bins": []}
    for key, lab in [("y0", "no-MSA"), ("y1", "full-MSA")]:
        print(f"\n=== RD, outcome = {lab} (1 if RMSD <= 2 A)")
        print(f"{'h(d)':>5} {'n':>4} {'pre':>4} {'post':>4} {'acc_pre':>8} {'acc_post':>8} {'jump':>7} {'se':>6} {'p':>7} {'fisher':>7}")
        for h in [183, 274, 365, 548, 730, 1095]:
            r = rd(rows, key, h)
            if r:
                print(f"{h:5d} {r['n']:4d} {r['n_pre']:4d} {r['n_post']:4d} {r['acc_pre']:8.3f} {r['acc_post']:8.3f} "
                      f"{r['jump']:+7.3f} {r['se']:6.3f} {r['p']:7.3f} {r['fisher']:7.3f}")
                res["rd"].setdefault(lab, []).append(r)
    # design-consistent contrast: difference in means with a bootstrap CI
    rng = np.random.default_rng(5)
    print("\n=== difference in means (design-consistent) vs the paper's 2021-only test")
    for h in [183, 274, 365]:
        s = [r for r in rows if r["y0"] is not None and abs(r["d"]) <= h]
        y = np.array([1.0 if r["y0"] <= 2 else 0.0 for r in s])
        D = np.array([r["inidx"] for r in s], float)
        d_obs = y[D == 1].mean() - y[D == 0].mean()
        bs = []
        for _ in range(5000):
            i = rng.integers(0, len(y), len(y))
            yy, DD = y[i], D[i]
            if DD.min() == DD.max():
                continue
            bs.append(yy[DD == 1].mean() - yy[DD == 0].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  +/-{h:4d}d  n={len(s):3d}  diff {d_obs:+.3f}  95% CI [{lo:+.3f},{hi:+.3f}]")
        res.setdefault("dim", []).append(dict(h=h, n=len(s), diff=float(d_obs), ci=[float(lo), float(hi)]))
    # donut + no-interaction robustness on +/-12 months
    for donut in [0, 30, 90]:
        r = rd(rows, "y0", 365, inter=True, donut=donut)
        r2 = rd(rows, "y0", 365, inter=False, donut=donut)
        print(f"\ndonut +/-{donut}d  +/-12m: jump {r['jump']:+.3f} (se {r['se']:.3f}, p {r['p']:.3f})  "
              f"parallel-slopes jump {r2['jump']:+.3f} (p {r2['p']:.3f})")
        res.setdefault("donut", []).append(dict(donut=donut, jump=r["jump"], p=r["p"],
                                                 jump_par=r2["jump"], p_par=r2["p"]))
    # adjacent 6-month bins around the cutoff
    print("\n=== adjacent 6-month bins (no-MSA accuracy)")
    bins = [(-730, -548), (-548, -365), (-365, -183), (-183, 0), (0, 183), (183, 365), (365, 548), (548, 730)]
    for lo, hi in bins:
        s = [r for r in rows if r["y0"] is not None and lo < r["d"] <= hi]
        if not s:
            continue
        acc = np.mean([1.0 if r["y0"] <= 2 else 0.0 for r in s])
        print(f"  ({lo:+4d},{hi:+4d}]  n={len(s):3d}  acc={acc:.3f}  inidx={sum(r['inidx'] for r in s)}")
        res["adjacent_bins"].append(dict(lo=lo, hi=hi, n=len(s), acc=float(acc)))
    # covariate adjustment
    s = [r for r in rows if r["y0"] is not None and r["res"] is not None and abs(r["d"]) <= 365]
    d = np.array([r["d"] for r in s], float) / 365.0
    D = np.array([r["inidx"] for r in s], float)
    y = np.array([1.0 if r["y0"] <= 2 else 0.0 for r in s])
    lr = np.log2(np.array([r["res"] for r in s], float))
    X = np.column_stack([np.ones_like(d), D, d, lr])
    b, se, p, n = logit_hc1(X, y)
    print(f"\n=== adjusted RD (logit, +/-12m, n={n}): in_index OR {np.exp(b[1]):.2f} "
          f"[{np.exp(b[1]-1.96*se[1]):.2f},{np.exp(b[1]+1.96*se[1]):.2f}] p={p[1]:.4f}; "
          f"log2(res) OR {np.exp(b[3]):.2f} p={p[3]:.3f}")
    res["adj"] = dict(n=n, or_inidx=float(np.exp(b[1])), lo=float(np.exp(b[1]-1.96*se[1])),
                      hi=float(np.exp(b[1]+1.96*se[1])), p=float(p[1]), or_res=float(np.exp(b[3])), p_res=float(p[3]))
    # full-sample dose slope
    s = [r for r in rows if r["y0"] is not None and r["dose"] is not None and r["res"] is not None]
    y = np.array([1.0 if r["y0"] <= 2 else 0.0 for r in s])
    ld = np.log10(np.array([r["dose"] for r in s], float) + 1)
    lr = np.log2(np.array([r["res"] for r in s], float))
    yr = np.array([r["rel"].year for r in s], float)
    X = np.column_stack([np.ones_like(ld), ld, lr, yr - 2021])
    b, se, p, n = logit_hc1(X, y)
    print(f"=== full sample (n={n}): OR per 10x dose {np.exp(b[1]):.2f} "
          f"[{np.exp(b[1]-1.96*se[1]):.2f},{np.exp(b[1]+1.96*se[1]):.2f}] p={p[1]:.2g}; "
          f"per doubling resolution {np.exp(b[2]):.2f} p={p[2]:.3f}")
    res["dose_full"] = dict(n=n, or10=float(np.exp(b[1])), lo=float(np.exp(b[1]-1.96*se[1])),
                            hi=float(np.exp(b[1]+1.96*se[1])), p=float(p[1]))
    json.dump(res, open(f"{OUT}/d4_rd.json", "w"), indent=2)
    print(f"\nwrote {OUT}/d4_rd.json")


if __name__ == "__main__":
    main()
