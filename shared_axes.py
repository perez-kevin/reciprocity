"""What the shared axes are (Fig. 1d): the top principal components of the perturbation-residual matrix.

For each dataset: residuals = profile minus the mean over perturbations (per gene), each perturbation's
own locus masked to 0. Reports the variance share of the top 1, 3 and 10 axes, the genes loading most on
axis 1, and how alike two random, unrelated knockouts look (Pearson r of their residual profiles over
3,000 random pairs) with 0, 3 or 10 axes removed.

    python3 -I shared_axes.py   -> results/shared_axes.json
"""
import csv, gzip, json, sys
from scipy.stats import hypergeom
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
sys.argv = sys.argv[:1]
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
nm = {}
for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
    if len(r) > 4 and r[3]: nm[r[3]] = r[4] or r[3]
def go_names():
    names = {}
    obo = ROOT / "data/raw/go/go-basic.obo"
    if obo.exists():
        cur = None
        for line in open(obo):
            if line.startswith("id: GO:"): cur = line[4:].strip()
            elif line.startswith("name: ") and cur: names[cur] = line[6:].strip(); cur = None
    return names
GONAME = go_names()
def enrich(genes_sel, universe, ann):
    """best specific GO terms (10-500 annotated in universe) for a gene set, hypergeometric"""
    U = [g for g in universe if ann.get(g)]; sel = set(genes_sel) & set(U)
    cnt, hit = {}, {}
    for g in U:
        for t in ann[g]: cnt[t] = cnt.get(t, 0) + 1
    for g in sel:
        for t in ann[g]: hit[t] = hit.get(t, 0) + 1
    res = [(hypergeom.sf(k - 1, len(U), cnt[t], len(sel)), t, k, cnt[t]) for t, k in hit.items() if 10 <= cnt[t] <= 500 and k >= 4]
    return [dict(term=t, name=GONAME.get(t, t), k=k, n=n, p=float(pv)) for pv, t, k, n in sorted(res)[:4]]
out = {}
for which in ["yeast", "replogle_K562ess", "replogle_RPE1", "worm"]:
    X, genes, perts, near = g0["load"](which)
    X = np.nan_to_num(np.asarray(X, float))
    R = X - X.mean(1, keepdims=True)
    for j in range(X.shape[1]): R[near(j), j] = 0
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    lab = [nm.get(g, g) for g in genes] if which == "yeast" else genes
    u1 = U[:, 0] * np.sign(np.median(Vt[0]))           # orient: typical knockout has a positive score
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, X.shape[1], (2, 6000)); keep = a != b; a, b = a[keep][:3000], b[keep][:3000]
    pair = {}
    for K in (0, 3, 10):
        Rk = R - U[:, :K] @ (U[:, :K].T @ R) if K else R
        Z = (Rk - Rk.mean(0)) / (Rk.std(0) + 1e-9)
        pair[K] = (Z[:, a] * Z[:, b]).mean(0).round(4).tolist()
    terms, _ = g0["go_terms"]({"yeast": "yeast", "worm": "worm"}.get(which, "human"))
    axes = []
    for k in range(10):
        u = U[:, k] * np.sign(np.median(Vt[k]))
        hi, lo = np.argsort(-u)[:150], np.argsort(u)[:150]
        axes.append(dict(var=float(var[k]), up_genes=[lab[i] for i in hi[:8]], down_genes=[lab[i] for i in lo[:8]],
                         up_go=enrich([genes[i] for i in hi], genes, terms), down_go=enrich([genes[i] for i in lo], genes, terms)))
        if k < 6:
            print(f"   axis {k + 1} ({var[k]:.1%}): UP " + "; ".join(f"{e['name'][:38]} ({e['p']:.0e})" for e in axes[-1]["up_go"][:2])
                  + " | DOWN " + "; ".join(f"{e['name'][:38]} ({e['p']:.0e})" for e in axes[-1]["down_go"][:2]))
            print("        up genes:", ", ".join(axes[-1]["up_genes"]), "| down:", ", ".join(axes[-1]["down_genes"]))
    out[which] = dict(axes=axes, var_top1=float(var[0]), var_top3=float(var[:3].sum()), var_top10=float(var[:10].sum()),
                      frac_pert_positive_axis1=float((Vt[0] * np.sign(np.median(Vt[0])) > 0).mean()),
                      axis1_down=[lab[i] for i in np.argsort(u1)[:12]], axis1_up=[lab[i] for i in np.argsort(-u1)[:12]],
                      pair_r=pair)
    print(f"{which}: top 1/3/10 axes carry {var[0]:.0%}/{var[:3].sum():.0%}/{var[:10].sum():.0%} of variance; "
          f"median r between random knockouts {np.median(pair[0]):+.3f} -> {np.median(pair[3]):+.3f} -> {np.median(pair[10]):+.3f}")
    print("   axis 1 down:", ", ".join(out[which]["axis1_down"]), "\n   axis 1 up:  ", ", ".join(out[which]["axis1_up"]))
json.dump(out, open(HERE / "results/shared_axes.json", "w"))
