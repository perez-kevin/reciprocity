"""How much does each perturbation change? Number of measured genes changed beyond each dataset's noise.

  - yeast transcripts: the authors' criterion, p < 0.05 and fold change > 1.7 (Kemmeren et al.).
  - K562 / RPE1: each gene's value divided by its SD across the non-targeting control pseudobulks;
    changed = |z| > 3. The same count for each control profile (its gene SDs computed without it) is the
    noise floor.
  - worm: profiles are in units of single-sample vector noise; a knockdown's profile is the mean of its
    replicates against its library's vector mean (replicates mostly share one library, ~6 vectors), so
    z = value / sqrt(1/replicates + 1/6); changed = |z| > 3. Noise floor: 3 vector samples of one library
    against that library's other vectors, scored the same way.
  - yeast proteins: no control samples in the processed matrix; each protein is in units of its SD
    across deletion strains, so changed = |z| > 3 measures departure from other strains, not from noise.
Only perturbations used in the reciprocity test (target measured) are counted.

    python3 -I effect_size.py   -> results/effect_size.json
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
out = {}

d = np.load(ROOT / "data/processed/kemmeren2014.npz", allow_pickle=True)
tr = set(d["transcripts"]); keep = np.array([m in tr for m in d["mutants"]])
ch = (d["P"] < 0.05) & (np.abs(d["M"]) > np.log2(1.7))
out["yeast"] = dict(n=ch.sum(0)[keep].tolist(), measured=int(d["M"].shape[0]), rule="p < 0.05 and FC > 1.7")

for which, lab in (("replogle_K562ess", "K562"), ("replogle_RPE1", "RPE1")):
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    Y, C = d["Y"].astype(float), d["ctrl"].astype(float)
    sd = C.std(0); sd[sd == 0] = np.inf
    gs = set(d["genes"]); keep = np.array([e in gs for e in d["pert_ensg"]])
    n = (np.abs(Y[keep] / sd) > 3).sum(1)
    nc = []
    for i in range(len(C)):                                   # leave-one-out noise floor
        o = np.delete(C, i, 0); s = o.std(0); s[s == 0] = np.inf
        nc.append(int((np.abs((C[i] - o.mean(0)) / s) > 3).sum()))
    out[lab] = dict(n=n.tolist(), ctrl=nc, measured=int(Y.shape[1]), rule="|z| > 3 vs non-targeting controls")

d = np.load(HERE / "data/processed/worm_wps.npz", allow_pickle=False)
gs = set(d["genes"]); keep = np.array([g in gs for g in d["pert_wb"]])
Z = d["Y"].astype(float) / np.sqrt(1 / d["nrep"] + 1 / 6)[:, None]      # replicates mostly share one library (~6 vectors)
gw = {"__file__": str(HERE / "worm_prepare.py")}                        # control floor: 3 vectors vs the library's others
exec(open(HERE / "worm_prepare.py").read().split("# ---- one profile per knockdown")[0], gw)
L, lib, isvec, s = gw["L"], gw["lib"], gw["isvec"], np.maximum(gw["sd"], 0.05)
rng = np.random.default_rng(0); nc = []
for lb in np.unique(lib):
    v = np.flatnonzero(isvec & (lib == lb))
    if len(v) < 5: continue
    for t in range(10):
        a = rng.choice(v, 3, replace=False); b = np.setdiff1d(v, a)
        nc.append(int((np.abs((L[:, a].mean(1) - L[:, b].mean(1)) / (s * np.sqrt(1 / 3 + 1 / len(b)))) > 3).sum()))
out["worm"] = dict(n=(np.abs(Z[keep]) > 3).sum(1).tolist(), ctrl=nc, measured=int(Z.shape[1]),
                   rule="|z| > 3 vs empty-vector noise (replicate mean)")

X, genes, perts, _ = g0["load"]("yeast protein")
X = np.asarray(X, float); gs = set(genes); keep = np.array([p in gs for p in perts])
out["yeast protein"] = dict(n=(np.abs(X[:, keep]) > 3).sum(0).tolist(), measured=int(X.shape[0]),
                            rule="|z| > 3 across deletion strains (no controls)")

for lab, o in out.items():
    n = np.array(o["n"]); f = n / o["measured"]
    o["chance"] = round(0.0027 * o["measured"], 1) if lab in ("K562", "RPE1", "worm") else None
    print(f"{lab:14s} {len(n):5d} perturbations; genes changed: median {np.median(n):.0f} ({np.median(f):.2%}), "
          f"90th pct {np.percentile(n, 90):.0f}; <= 3 changed {np.mean(n <= 3):.0%}; >= 100 changed {np.mean(n >= 100):.0%}"
          + (f"; controls median {np.median(o['ctrl']):.0f}, 95th pct {np.percentile(o['ctrl'], 95):.0f}" if "ctrl" in o else ""))
json.dump(out, open(HERE / "results/effect_size.json", "w"))
