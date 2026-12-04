"""Neighbour-leak check. Knocking down or deleting h can also silence its chromosomal neighbour g (CRISPRi
spreading, deletion-cassette effects). g's row then dips in h's column, as does h's own row, which makes the
two rows look alike for a technical reason; h's column then helps predict g's. The reciprocity test masks
loci in the columns used for prediction and scoring but not in the row comparison. Here the row comparison
for each held-out g also drops every training column whose perturbed locus contains g.

Same folds, masking and prediction as yeast_deleteome.py / human_perturbseq.py; reports mean r with and
without the extra exclusion, overall and for targets that had at least one neighbour column dropped.

    python3 -I leak_check.py    -> results/leak_check.json
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = sys.argv[:1]
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
summary = {}
for which in ["yeast", "replogle_K562ess", "replogle_RPE1", "yeast protein", "worm"]:
    X, genes, perts, near = g0["load"](which)
    Y = np.nan_to_num(np.asarray(X, float))
    row = {g: i for i, g in enumerate(genes)}
    NEAR = [near(j) for j in range(len(perts))]
    NS = [set(v.tolist()) for v in NEAR]
    cols = [j for j, g in enumerate(perts) if g in row]
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(cols), 10)
    res = []
    for f in folds:
        test = set(f); tr = [j for j in range(Y.shape[1]) if j not in test]
        Mt = Y[:, tr].copy()
        for c, j in enumerate(tr): Mt[NEAR[j], c] = np.nan
        mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
        A = Y[:, tr] - Y[:, tr].mean(1, keepdims=True)
        Zr = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        trg = [c for c, j in enumerate(tr) if perts[j] in row]
        rows_tr = [row[perts[tr[c]]] for c in trg]
        Ztr = Zr[rows_tr]; Atr = A[rows_tr]; Rtr = R[:, trg]
        U = np.linalg.svd(R, full_matrices=False)[0]
        for j in f:
            gi = row[perts[j]]
            drop = [c for c, jj in enumerate(tr) if gi in NS[jj]]
            keep = np.ones(len(genes), bool); keep[NEAR[j]] = False
            y = Y[keep, j] - mean[keep]
            s0 = Ztr @ Zr[gi]
            if drop:
                kc = np.ones(len(tr), bool); kc[drop] = False
                x = A[gi, kc] - A[gi, kc].mean(); Xi = Atr[:, kc] - Atr[:, kc].mean(1, keepdims=True)
                s1 = (Xi @ x) / (np.linalg.norm(Xi, axis=1) * np.linalg.norm(x) + 1e-9)
            else:
                s1 = s0
            o = {"g": perts[j], "n_drop": len(drop)}
            for tag, s in (("orig", s0), ("masked", s1)):
                idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
                p = (Rtr[:, idx] * w).sum(1) / w.sum()
                for K in (0, 3, 10):
                    Uk = U[keep, :K]; proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
                    o[f"{tag}{K}"] = float(np.corrcoef(proj(y), proj(p[keep]))[0, 1])
            res.append(o)
    nd = np.array([o["n_drop"] for o in res]); hit = nd > 0
    out = {"n": len(res), "n_with_neighbour_columns": int(hit.sum()), "median_cols_dropped_if_any": float(np.median(nd[hit])) if hit.any() else 0}
    print(f"{which}: {len(res)} targets; {hit.sum()} had neighbour columns dropped (median {out['median_cols_dropped_if_any']:.0f})")
    for K in (0, 3, 10):
        a = np.array([o[f"orig{K}"] for o in res]); b = np.array([o[f"masked{K}"] for o in res])
        out[f"K{K}"] = dict(orig=float(np.nanmean(a)), masked=float(np.nanmean(b)),
                            orig_affected=float(np.nanmean(a[hit])) if hit.any() else None,
                            masked_affected=float(np.nanmean(b[hit])) if hit.any() else None,
                            n_r_gt_0p2_orig=int((a > 0.2).sum()), n_r_gt_0p2_masked=int((b > 0.2).sum()))
        e = out[f"K{K}"]
        print(f"   {K:2d} axes: all {e['orig']:.4f} -> {e['masked']:.4f};  affected targets "
              f"{(e['orig_affected'] or 0):.4f} -> {(e['masked_affected'] or 0):.4f};  r>0.2: {e['n_r_gt_0p2_orig']} -> {e['n_r_gt_0p2_masked']}")
    summary[which] = out
json.dump(summary, open(HERE / "results/leak_check.json", "w"), indent=1)
