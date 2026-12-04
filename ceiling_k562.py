"""Replicate ceiling for K562 (Miller et al. 2026 calibration): the same CRISPRi knockdown profiled twice,
in the essential screen and independently in the genome-wide screen (Replogle 2022).

For each target in both: the essential-screen profile minus the essential-screen mean, with the target's
locus masked and the top K principal axes (of the essential screen) projected out, correlated with the
same quantity from the genome-wide screen. That is the most any predictor of the gene-specific part could
reach. Reported beside the reciprocity prediction (results/human_replogle_K562ess.json) for the same
targets, as a dynamic-range fraction: (reciprocity - random) / (ceiling - random).
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
VC = HERE / "data/processed"
C = json.load(open(HERE / "data/raw/ensembl_coords.json"))
e = np.load(VC / "replogle_K562ess.npz", allow_pickle=True)
g = np.load(VC / "replogle_K562.npz", allow_pickle=True)
print({k: g[k].shape for k in g.files if hasattr(g[k], "shape")})
genes = [x for x in e["genes"] if x in set(g["genes"])]
ie = {x: i for i, x in enumerate(e["genes"])}
ig = {x: i for i, x in enumerate(g["genes"])}
E = np.nan_to_num(e["Y"].astype(float))[:, [ie[x] for x in genes]].T
G = np.nan_to_num(g["Y"].astype(float))[:, [ig[x] for x in genes]].T
row = {x: i for i, x in enumerate(genes)}
bychr = {}
for x in genes:
    if x in C:
        bychr.setdefault(C[x][0], []).append((C[x][1], C[x][2], row[x]))


def near(t, win=50000):
    s = {row[t]} if t in row else set()
    if t in C:
        c, a, b, _ = C[t]
        s |= {i for p, q, i in bychr.get(c, []) if q > a - win and p < b + win}
    return np.array(sorted(s), int)


pe, pg = list(e["pert_ensg"]), list(g["pert_ensg"])
sym = dict(zip(e["pert_ensg"], e["perts"]))
jg = {t: j for j, t in enumerate(pg)}
common = [j for j, t in enumerate(pe) if t in jg]
Re = E - E.mean(1, keepdims=True)
Rg = G - G.mean(1, keepdims=True)
U = np.linalg.svd(Re, full_matrices=False)[0]
recip = {o["g"]: o for o in json.load(open(HERE / "results/human_replogle_K562ess.json"))}
rows = []
for j in common:
    t = pe[j]
    keep = np.ones(len(genes), bool)
    keep[near(t)] = False
    o = {"g": sym[t]}
    for K in (0, 3, 10):
        Uk = U[keep, :K]
        proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
        a, b = proj(Re[keep, j]), proj(Rg[keep, jg[t]])
        o[f"ceil_p{K}"] = float(np.corrcoef(a, b)[0, 1])
        o[f"ceil_s{K}"] = float(spearmanr(a, b)[0])
    rows.append(o)
print(f"{len(rows)} targets profiled in both screens")
for K in (0, 3, 10):
    c = np.array([o[f"ceil_p{K}"] for o in rows])
    r = np.array([recip[o["g"]][f"pc{K}"] for o in rows if o["g"] in recip])
    n = np.array([recip[o["g"]][f"rand_pc{K}"] for o in rows if o["g"] in recip])
    cc = np.array([o[f"ceil_p{K}"] for o in rows if o["g"] in recip])
    frac = (r.mean() - n.mean()) / (cc.mean() - n.mean())
    print(f"K={K:2d}: replicate ceiling r {c.mean():+.3f} (Spearman {np.mean([o[f'ceil_s{K}'] for o in rows]):+.3f}); "
          f"reciprocity {r.mean():+.3f}; random {n.mean():+.3f}; dynamic-range fraction {frac:.2f} (n={len(r)})")
    good = cc > 0.3
    if good.sum():
        print(f"        on targets with a reproducible gene-specific profile (ceiling > 0.3, n={good.sum()}): "
              f"ceiling {cc[good].mean():+.3f}, reciprocity {r[good].mean():+.3f}, fraction "
              f"{(r[good].mean() - n[good].mean()) / (cc[good].mean() - n[good].mean()):.2f}")
json.dump(rows, open(HERE / "results/ceiling_k562.json", "w"), indent=0)
