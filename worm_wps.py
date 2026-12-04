"""Reciprocity in Worm Perturb-Seq (whole-animal RNAi, C. elegans metabolic genes; worm_prepare.py first).

Same test as human_perturbseq.py: 10 folds over knockdowns, row similarity over training columns, the
150 most similar training knockdowns, top-K shared axes removed, random-predictor control. The mask
for each knockdown is the target, its operon partners and genes within 1 kb.

Replicate ceiling within the screen: the target profile is ONE replicate of the held-out knockdown; the
ceiling predictor is the mean of its other replicates; reciprocity and the random predictor are scored
against the same single replicate, so all three face the same measurement noise.

Writes results/worm_wps.json.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
d = np.load(HERE / "data/processed/worm_wps.npz", allow_pickle=False)
Y = np.nan_to_num(d["Y"].astype(float)).T                    # genes x knockdowns
R1 = np.nan_to_num(d["R1"].astype(float)).T
RR = d["Rrest"].astype(float).T
genes = list(d["genes"]); pe = list(d["pert_wb"]); sym = list(d["perts"])
NEAR = np.split(d["near_flat"], np.cumsum(d["near_len"])[:-1])
row = {g: i for i, g in enumerate(genes)}
cols = [j for j, g in enumerate(pe) if g in row]
nresp = (np.abs(Y) > 2).sum(0)
rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(cols), 10)
KS = (0, 3, 10)
out = []


def cor(a, b):
    return float(np.corrcoef(a, b)[0, 1])


for f in folds:
    test = set(f); tr = [j for j in range(Y.shape[1]) if j not in test]
    Mt = Y[:, tr].copy()
    for c, j in enumerate(tr): Mt[NEAR[j], c] = np.nan
    mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
    Zr = Y[:, tr] - Y[:, tr].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    trg = [c for c, j in enumerate(tr) if pe[j] in row]
    Ztr = np.array([Zr[row[pe[tr[c]]]] for c in trg]); Rtr = R[:, trg]
    U = np.linalg.svd(R, full_matrices=False)[0]
    for j in f:
        keep = np.ones(len(genes), bool); keep[NEAR[j]] = False
        s = Ztr @ Zr[row[pe[j]]]
        idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
        p = (Rtr[:, idx] * w).sum(1) / w.sum(); pr = Rtr[:, rng.choice(len(trg), 150, replace=False)].mean(1)
        y, y1, rest = Y[keep, j] - mean[keep], R1[keep, j] - mean[keep], RR[keep, j] - mean[keep]
        o = {"g": sym[j], "id": pe[j], "nresp": int(nresp[j]), "nrep": int(d["nrep"][j])}
        for K in KS:
            Uk = U[keep, :K]; proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
            yy, py, ry = proj(y), proj(p[keep]), proj(pr[keep])
            o[f"pc{K}"], o[f"rand_pc{K}"] = cor(yy, py), cor(yy, ry)
            y1p = proj(y1)                                   # single-replicate target
            o[f"rep1_recip{K}"], o[f"rep1_rand{K}"] = cor(y1p, py), cor(y1p, ry)
            o[f"rep1_ceil{K}"] = cor(y1p, proj(rest)) if np.all(np.isfinite(rest)) else float("nan")
        out.append(o)

A = {k: np.array([o[k] for o in out], float) for k in out[0] if k not in ("g", "id")}
print(f"worm WPS: {len(out)} knockdowns with a measured target")
for K in KS:
    print(f"  {K:2d} axes: reciprocity {np.nanmean(A[f'pc{K}']):+.3f} (frac>0 {np.mean(A[f'pc{K}'] > 0):.2f}); "
          f"random {np.nanmean(A[f'rand_pc{K}']):+.3f}; r>0.2: {np.sum(A[f'pc{K}'] > 0.2)} vs random {np.sum(A[f'rand_pc{K}'] > 0.2)}")
ok = np.isfinite(A["rep1_ceil0"])
print(f"  replicate ceiling, single-replicate target ({ok.sum()} knockdowns with >= 2 replicates):")
for K in KS:
    c, r, z = (np.nanmean(A[f"rep1_{x}{K}"][ok]) for x in ("ceil", "recip", "rand"))
    print(f"    {K:2d} axes: other replicates {c:+.3f}; reciprocity {r:+.3f}; random {z:+.3f}; share {(r - z) / (c - z):.0%}")
strong = ok & (A["nresp"] >= 50)
print(f"  knockdowns with >= 50 genes |z| > 2: {strong.sum()}")
for K in KS:
    c, r, z = (np.nanmean(A[f"rep1_{x}{K}"][strong]) for x in ("ceil", "recip", "rand"))
    print(f"    {K:2d} axes: other replicates {c:+.3f}; reciprocity {r:+.3f}; random {z:+.3f}; share {(r - z) / (c - z):.0%}")
out.sort(key=lambda o: -o["pc10"])
print("top 30 (10 axes):", ", ".join(f"{o['g']}({o['pc10']:.2f})" for o in out[:30]))
json.dump(out, open(HERE / "results/worm_wps.json", "w"))
