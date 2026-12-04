"""Q3: predict knockdowns that were never made in the training screen.

Training: every knockdown of the K562 essential-gene screen (day 6). Query: genes measured in that screen
but not perturbed there, whose knockdown is in the K562 genome-wide screen (day 8, same readout genes).
A query gene's profile is predicted from its own row in the essential screen: the weighted mean of the
150 knockdowns whose target rows are most like it (the reciprocity predictor), and scored against its
genome-wide profile outside its 50 kb locus, after removing 0 or 10 shared axes of the training screen.
Random predictor: 150 random training knockdowns. Stratified by genes changed in the genome-wide profile.
    -> results/explore_q3.json
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]; VC = HERE / "data/processed"
a = np.load(VC / "replogle_K562ess.npz", allow_pickle=True); b = np.load(VC / "replogle_K562.npz", allow_pickle=True)
Y = np.nan_to_num(a["Y"].astype(float)).T; G = np.nan_to_num(b["Y"].astype(float)).T
genes = list(a["genes"]); row = {g: i for i, g in enumerate(genes)}
pe = list(a["pert_ensg"]); gw = list(b["pert_ensg"]); gsym = dict(zip(b["pert_ensg"], b["perts"]))
C = json.load(open(HERE / "data/raw/ensembl_coords.json"))
bychr = {}
for g in genes:
    if g in C: bychr.setdefault(C[g][0], []).append((C[g][1], C[g][2], row[g]))


def near(g, win=50000):
    s = {row[g]} if g in row else set()
    if g in C:
        c, x0, x1, _ = C[g]; s |= {i for x, y, i in bychr.get(c, []) if y > x0 - win and x < x1 + win}
    return np.array(sorted(s), int)


Mt = Y.copy()
for j, g in enumerate(pe): Mt[near(g), j] = np.nan
mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
Zr = Y - Y.mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
trg = [j for j, g in enumerate(pe) if g in row]
Ztr = np.array([Zr[row[pe[j]]] for j in trg]); Rtr = R[:, trg]
U = np.linalg.svd(R, full_matrices=False)[0]
gmean = G.mean(1)
sd = b["ctrl"].std(0); sd[sd == 0] = np.inf; nch = (np.abs(b["Y"] / sd) > 3).sum(1)
ess = set(pe); rng = np.random.default_rng(0); out = []


def cor(x, y): return float(np.corrcoef(x, y)[0, 1])


for k, g in enumerate(gw):
    if g in ess or g not in row: continue
    keep = np.ones(len(genes), bool); keep[near(g)] = False
    s = Ztr @ Zr[row[g]]; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
    p = (Rtr[:, idx] * w).sum(1) / w.sum(); pr = Rtr[:, rng.choice(len(trg), 150, replace=False)].mean(1)
    y = G[keep, k] - gmean[keep]; o = {"g": gsym[g], "nch": int(nch[k]), "sim": float(np.sort(s)[-150:].mean())}
    for K in (0, 10):
        Uk = U[keep, :K]; proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
        o[f"pc{K}"], o[f"rand{K}"] = cor(proj(y), proj(p[keep])), cor(proj(y), proj(pr[keep]))
    out.append(o)
A = {k: np.array([o[k] for o in out], float) for k in ("nch", "pc0", "rand0", "pc10", "rand10")}
print(f"{len(out)} genes never perturbed in the essential screen, knocked down in the genome-wide screen")
for lo, hi in ((0, 10), (10, 100), (100, 500), (500, 10 ** 5), (0, 10 ** 5)):
    m = (A["nch"] >= lo) & (A["nch"] < hi)
    print(f"  genes changed [{lo}, {hi}): n={m.sum():4d}  0 axes {A['pc0'][m].mean():+.3f} (random {A['rand0'][m].mean():+.3f})"
          f"   10 axes {A['pc10'][m].mean():+.3f} (random {A['rand10'][m].mean():+.3f}); r > 0.2 at 10 axes: {np.sum(A['pc10'][m] > 0.2)} vs {np.sum(A['rand10'][m] > 0.2)}")
out.sort(key=lambda o: -o["pc10"])
print("top (10 axes):", ", ".join(f"{o['g']}({o['pc10']:.2f},{o['nch']})" for o in out[:30]))

# positive control: essential-screen genes also knocked down genome-wide, each predicted with its own training
# column left out, scored against the same genome-wide screen
pos = []; tix = {j: c for c, j in enumerate(trg)}
for k, g in enumerate(gw):
    if g not in ess or g not in row: continue
    j = pe.index(g); keepc = np.ones(len(trg), bool)
    if j in tix: keepc[tix[j]] = False
    keep = np.ones(len(genes), bool); keep[near(g)] = False
    s = Ztr[keepc] @ Zr[row[g]]; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
    p = (Rtr[:, keepc][:, idx] * w).sum(1) / w.sum(); pr = Rtr[:, keepc][:, rng.choice(keepc.sum(), 150, replace=False)].mean(1)
    y = G[keep, k] - gmean[keep]; o = {"g": gsym[g], "nch": int(nch[k]), "sim": float(np.sort(s)[-150:].mean())}
    for K in (0, 10):
        Uk = U[keep, :K]; proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
        o[f"pc{K}"], o[f"rand{K}"] = cor(proj(y), proj(p[keep])), cor(proj(y), proj(pr[keep]))
    pos.append(o)
P = {k: np.array([o[k] for o in pos], float) for k in ("nch", "pc0", "rand0", "pc10", "rand10")}
print(f"positive control: {len(pos)} essential-screen genes, own column left out, scored on the genome-wide screen")
for lo, hi in ((0, 100), (100, 500), (500, 10 ** 5), (0, 10 ** 5)):
    m = (P["nch"] >= lo) & (P["nch"] < hi)
    print(f"  genes changed [{lo}, {hi}): n={m.sum():4d}  0 axes {P['pc0'][m].mean():+.3f} (random {P['rand0'][m].mean():+.3f})"
          f"   10 axes {P['pc10'][m].mean():+.3f} (random {P['rand10'][m].mean():+.3f})")
json.dump({"unperturbed": out, "positive_control": pos}, open(HERE / "results/explore_q3.json", "w"))
