"""Q9: dose response. Is a weaker knockdown a scaled-down version of a stronger one?

Replogle et al. targets with two guide sets (alternative promoters), from the raw pseudobulk files.
For each target: knockdowns k_s > k_w (1 - remaining fraction), both with the target down to <= 80%.
Shape: correlation of the two profiles (target gene excluded). Amplitude: slope of the weak profile on
the strong one over genes moved by the strong one (|z| > 3 vs non-targeting SD). If profiles scale with
dose, slope ~ k_w / k_s. Baseline for shape: pairs of different targets matched on strength.
    -> results/explore_q9.json
"""
import json
from pathlib import Path
import numpy as np, anndata as ad
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]; RAW = HERE / "data/raw/replogle2022"
rng = np.random.default_rng(0); out = {}
for f, lab in (("K562_gwps_normalized_bulk_01.h5ad", "K562 genome-wide"), ("K562_essential_normalized_bulk_01.h5ad", "K562 essential"),
               ("rpe1_normalized_bulk_01.h5ad", "RPE1 essential")):
    a = ad.read_h5ad(RAW / f)  ; X = np.asarray(a.X, float); X[~np.isfinite(X)] = 0; X = np.clip(X, -20, 20)        # a few entries are non-finite or extreme
    parts = a.obs.index.to_series().str.split("_", expand=True); tgt = parts[1].values; ens = parts[3].values
    ctrl = tgt == "non-targeting"; sd = X[ctrl].std(0); sd[sd == 0] = np.inf
    col = {g: i for i, g in enumerate(a.var.index)}
    kd = 1 - a.obs["fold_expr"].values
    rows = {}
    for i, t in enumerate(tgt):
        if not ctrl[i]: rows.setdefault(t, []).append(i)
    res = []
    for t, ix in rows.items():
        ix = [i for i in ix if kd[i] >= 0.2]
        if len(ix) < 2: continue
        ix = sorted(ix, key=lambda i: -kd[i])[:2]; s, w = ix
        keep = np.ones(X.shape[1], bool)
        if ens[s] in col: keep[col[ens[s]]] = False
        zs, zw = X[s, keep] / sd[keep], X[w, keep] / sd[keep]
        mv = np.abs(zs) > 3
        if mv.sum() < 20: continue
        slope = float(np.dot(zw[mv], zs[mv]) / np.dot(zs[mv], zs[mv]))
        u = mv | (np.abs(zw) > 3)
        res.append(dict(t=t, ks=float(kd[s]), kw=float(kd[w]), r=float(np.corrcoef(zs[u], zw[u])[0, 1]), slope=slope, moved=int(mv.sum())))
    # baseline: two different targets, each with a single strong profile of similar size
    prof = {x["t"]: X[max(rows[x["t"]], key=lambda i: kd[i])] / sd for x in res}
    ts = list(prof); base = []
    for _ in range(1000):
        t1, t2 = rng.choice(len(ts), 2, replace=False); zs, zw = prof[ts[t1]], prof[ts[t2]]
        u = (np.abs(zs) > 3) | (np.abs(zw) > 3); base.append(np.corrcoef(zs[u], zw[u])[0, 1])
    r = np.array([x["r"] for x in res]); sl = np.array([x["slope"] for x in res]); ratio = np.array([x["kw"] / x["ks"] for x in res])
    print(f"{lab}: {len(res)} targets with two effective guide sets and >= 20 genes moved; profile r median {np.median(r):+.2f} "
          f"(different targets: {np.median(base):+.2f}); amplitude slope median {np.median(sl):.2f}, knockdown ratio median {np.median(ratio):.2f}; "
          f"Spearman(slope, knockdown ratio) {spearmanr(sl, ratio)[0]:+.2f}")
    kw = np.array([x["kw"] for x in res])
    for lo, hi in ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
        m = (kw >= lo) & (kw < hi)
        if m.sum(): print(f"   weaker knockdown [{lo}, {hi}): n={m.sum():3d}, ratio median {np.median(ratio[m]):.2f},  slope median {np.median(sl[m]):.2f}, profile r median {np.median(r[m]):+.2f}")
    out[lab] = res
json.dump(out, open(HERE / "results/explore_q9.json", "w"))
