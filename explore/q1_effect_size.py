"""Q1: is reciprocity confined to strong perturbations?

For each dataset, perturbations are binned by the number of genes they change beyond noise (effect_size.py's
rules) and, for CRISPRi, by knockdown strength (Replogle fold_expr). In each bin: mean reciprocity and mean
random-predictor score, with 0 and 10 shared axes removed.   -> results/explore_q1.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE
J = lambda f: json.load(open(HERE / "results" / f))
out = {}


def report(lab, R, size, key):
    pc0 = np.array([r["pc0"] for r in R]); pc10 = np.array([r["pc10"] for r in R])
    r0 = np.array([r["rand_pc0"] for r in R]); r10 = np.array([r["rand_pc10"] for r in R])
    s = np.array(size, float); ok = np.isfinite(s) & np.isfinite(pc10)
    q = np.quantile(s[ok], [0, .2, .4, .6, .8, 1]); b = np.clip(np.searchsorted(q, s, side="right") - 1, 0, 4)
    rows = []
    for k in range(5):
        m = ok & (b == k)
        rows.append(dict(lo=float(q[k]), hi=float(q[k + 1]), n=int(m.sum()), recip0=float(pc0[m].mean()), rand0=float(r0[m].mean()),
                         recip10=float(pc10[m].mean()), rand10=float(r10[m].mean())))
    rho = spearmanr(s[ok], pc10[ok] - r10[ok])[0]
    out.setdefault(lab, {})[key] = dict(bins=rows, spearman10=float(rho))
    print(f"{lab} by {key}: Spearman(size, recip10 - rand10) {rho:+.2f}")
    for r in rows:
        print(f"   [{r['lo']:7.2f}, {r['hi']:7.2f}] n={r['n']:4d}  0 axes {r['recip0']:+.3f} (rand {r['rand0']:+.3f})   10 axes {r['recip10']:+.3f} (rand {r['rand10']:+.3f})")


# yeast transcripts: authors' criterion
d = np.load(ROOT / "data/processed/kemmeren2014.npz", allow_pickle=True)
nch = dict(zip(d["mutants"], ((d["P"] < 0.05) & (np.abs(d["M"]) > np.log2(1.7))).sum(0)))
R = J("yeast_deleteome.json"); report("yeast", R, [nch.get(r["g"], np.nan) for r in R], "genes changed")

for which, lab in (("replogle_K562ess", "K562"), ("replogle_RPE1", "RPE1")):
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    sd = d["ctrl"].std(0); sd[sd == 0] = np.inf
    n = dict(zip(d["perts"], (np.abs(d["Y"] / sd) > 3).sum(1))); fe = dict(zip(d["perts"], d["fold_expr"]))
    R = J(f"human_{which}.json")
    report(lab, R, [n.get(r["g"], np.nan) for r in R], "genes changed")
    report(lab, R, [-fe.get(r["g"], np.nan) for r in R], "knockdown strength (-fraction remaining)")

d = np.load(HERE / "data/processed/worm_wps.npz")
Z = d["Y"].astype(float) / np.sqrt(1 / d["nrep"] + 1 / 6)[:, None]
n = dict(zip(d["perts"], (np.abs(Z) > 3).sum(1)))
R = J("worm_wps.json"); report("worm", R, [n.get(r["g"], np.nan) for r in R], "genes changed")
json.dump(out, open(HERE / "results/explore_q1.json", "w"), indent=0)
