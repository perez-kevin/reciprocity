"""Q2: is worm reciprocity a developmental-composition shift?

A knockdown that slows growth changes the animal's stage mix: fewer yolk (vitellogenin) and germline
transcripts, more larval cuticle collagens. Analogous to composition.py's cell-cycle control, three axes
(yolk, cuticle/molting, germline scores, each the mean of its marker genes) are projected out of every
profile, prediction and measurement alike, and reciprocity and direction are repeated.
    -> results/explore_q2.json
"""
import json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
d = np.load(HERE / "data/processed/worm_wps.npz")
Y = np.nan_to_num(d["Y"].astype(float)).T
genes, pe, sym, gsym = list(d["genes"]), list(d["pert_wb"]), list(d["perts"]), list(d["gene_symbols"])
NEAR = np.split(d["near_flat"], np.cumsum(d["near_len"])[:-1])
row = {g: i for i, g in enumerate(genes)}
MARK = {"yolk": r"^vit-\d$", "cuticle": r"^(col-\d+|dpy-\d+|rol-\d+|sqt-\d+|bli-\d+)$",
        "germline": r"^(pgl-\d|glh-\d|his-\d+|cey-\d|mex-\d|pos-1|oma-\d|puf-\d|gld-\d)$"}
sets = {k: [i for i, x in enumerate(gsym) if re.match(p, x)] for k, p in MARK.items()}
print({k: len(v) for k, v in sets.items()})
R0 = Y - Y.mean(1, keepdims=True)
sc = np.vstack([R0[v].mean(0) for v in sets.values()])
B = R0 @ np.linalg.pinv(sc); Q = np.linalg.qr(B)[0]
print("variance of profiles on the 3 stage axes: %.1f%%" % (100 * np.sum((Q.T @ R0) ** 2) / np.sum(R0 ** 2)))

cols = [j for j, g in enumerate(pe) if g in row]
rng = np.random.default_rng(0); folds = np.array_split(rng.permutation(cols), 10)
res = {}
for f in folds:
    test = set(f); tr = [j for j in range(Y.shape[1]) if j not in test]
    Mt = Y[:, tr].copy()
    for c, j in enumerate(tr): Mt[NEAR[j], c] = np.nan
    mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
    Zr = Y[:, tr] - Y[:, tr].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    trg = [c for c, j in enumerate(tr) if pe[j] in row]
    Ztr = np.array([Zr[row[pe[tr[c]]]] for c in trg]); Rtr = R[:, trg]
    for j in f:
        keep = np.ones(len(genes), bool); keep[NEAR[j]] = False
        Qk = np.linalg.qr(Q[keep])[0]; proj = lambda v: v - Qk @ (Qk.T @ v)
        s = Ztr @ Zr[row[pe[j]]]; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
        p = (Rtr[:, idx] * w).sum(1) / w.sum(); pr = Rtr[:, rng.choice(len(trg), 150, replace=False)].mean(1)
        y = Y[keep, j] - mean[keep]
        res[sym[j]] = (float(np.corrcoef(y, p[keep])[0, 1]), float(np.corrcoef(proj(y), proj(p[keep]))[0, 1]),
                       float(np.corrcoef(proj(y), proj(pr[keep]))[0, 1]), float(np.corrcoef(y, pr[keep])[0, 1]))
r = np.array(list(res.values()))
print(f"reciprocity: raw {r[:, 0].mean():+.3f} (random {r[:, 3].mean():+.3f}); stage axes removed {r[:, 1].mean():+.3f} "
      f"(frac>0 {np.mean(r[:, 1] > 0):.2f}; random {r[:, 2].mean():+.3f})")
dirn = {o["g"]: o["module_shift"] for o in json.load(open(HERE / "results/direction_worm.json"))}
Yc = Y - Q @ (Q.T @ R0); out = {}
for j in cols:
    others = np.ones(Y.shape[1], bool); others[j] = False
    Z = Yc[:, others] - Yc[:, others].mean(1, keepdims=True); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    s = Z @ Z[row[pe[j]]]; s[NEAR[j]] = -np.inf; module = np.argsort(-s)[:50]
    y = Yc[:, j].copy(); y[NEAR[j]] = np.nan; sd = np.nanstd(y)
    rand = rng.choice(np.setdiff1d(np.arange(len(genes)), np.r_[module, NEAR[j]]), 50, replace=False)
    out[sym[j]] = float((np.nanmean(y[module]) - np.nanmean(y[rand])) / sd)
A = np.array(list(out.values())); keys = [k for k in out if k in dirn]
agree = np.corrcoef([dirn[k] for k in keys], [out[k] for k in keys])[0, 1]
print(f"direction, stage-corrected: mean {A.mean():+.3f}, up > 0.5: {(A > 0.5).sum()}, down < -0.5: {(A < -0.5).sum()}; agreement with uncorrected r = {agree:.2f}")
for g in ("pod-2", "elo-1", "elo-2", "elo-5", "pmt-2", "ahcy-1", "vha-6", "gldc-1"):
    if g in out: print(f"   {g}: {dirn.get(g, float('nan')):+.2f} -> {out[g]:+.2f}")
json.dump({"reciprocity": res, "direction": out, "agreement": agree}, open(HERE / "results/explore_q2.json", "w"), indent=0)
