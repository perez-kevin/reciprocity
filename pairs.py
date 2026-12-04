"""The general form of reciprocity, pair by pair: do two genes that RESPOND alike (similar rows) also ACT alike
when perturbed (similar columns)?

For every pair of perturbed genes (g, h) that are also measured:
  row similarity    = correlation of g's and h's rows, over perturbations other than g and h;
  column similarity = correlation of g's and h's columns, over genes outside both loci (and g, h), after
                      removing K shared axes (K = 0, 10) from the columns.
Reported: Spearman correlation across pairs; mean column similarity by row-similarity percentile; and the
same for pairs with no shared GO term (specific, 5-200 genes) and pairs on different chromosomes.

    python3 -I pairs.py   -> results/pairs_{dataset}.json
"""
import csv, gzip, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE
sys.argv = sys.argv[:1]
exec(open(HERE / "complexes.py").read().split("def complexes(")[0])   # reuse load()


def go_sets(species, ids):
    """gene id -> set of specific GO terms (5-200 genes among ids), IEP excluded"""
    f = {"yeast": ROOT / "data/raw/go/gene_association.sgd.gaf.gz",
         "worm": HERE / "data/raw/worm/met/c_elegans.PRJNA13758.WS289.gene_association.wb"}.get(species, HERE / "data/raw/goa_human.gaf.gz")
    ann = {}
    syn = {}
    for line in (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)):
        if line.startswith("!"): continue
        c = line.rstrip("\n").split("\t")
        if len(c) < 11 or c[6] == "IEP" or "NOT" in c[3]: continue
        if species == "yeast":
            keys = [x for x in c[10].split("|") if x] + [c[2]]
        else:
            keys = [c[2]]
        for k in keys: ann.setdefault(k, set()).add(c[4])
    idset = set(ids)
    g2t = {g: ann.get(g, set()) for g in ids}
    size = {}
    for ts in g2t.values():
        for t in ts: size[t] = size.get(t, 0) + 1
    return {g: {t for t in ts if 5 <= size[t] <= 200} for g, ts in g2t.items()}


def run(which):
    X, genes, perts, near = load(which)
    species = "yeast" if which.startswith("yeast") else ("worm" if which == "worm" else "human")
    row = {g: i for i, g in enumerate(genes)}
    P = [j for j, p in enumerate(perts) if p in row]
    seen = set(); P = [j for j in P if not (perts[j] in seen or seen.add(perts[j]))]
    n = len(P); print(f"{which}: {n} perturbed genes that are also measured; {n * (n - 1) // 2} pairs")
    rows = X[[row[perts[j]] for j in P]]                       # n x perturbations
    # row similarity: correlate over perturbations other than the pair's own (approximate: drop all n own columns)
    own = np.zeros(X.shape[1], bool); own[P] = True
    Rr = rows[:, ~own]; Rr = Rr - Rr.mean(1, keepdims=True); Rr /= np.linalg.norm(Rr, axis=1, keepdims=True) + 1e-9
    S_row = Rr @ Rr.T
    # column similarity: mask each perturbed gene's locus in its own column, and all perturbed genes' rows
    mask = np.zeros(len(genes), bool)
    for j in P: mask[near(j)] = True
    Cm = X[:, P][~mask]                                         # genes x n
    Cm = Cm - Cm.mean(1, keepdims=True)
    out = {"n_genes": n}
    iu = np.triu_indices(n, 1)
    # pair filters: different chromosome is implicit in masking; GO-sharing
    sets = go_sets(species, [perts[j] for j in P])
    share = np.array([[bool(sets[perts[P[a]]] & sets[perts[P[b]]]) for b in range(n)] for a in range(n)])[iu]
    sr = S_row[iu]
    for K in (0, 10):
        C = Cm.copy()
        if K:
            U = np.linalg.svd(C, full_matrices=False)[0][:, :K]; C = C - U @ (U.T @ C)
        C = C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9)
        sc = (C.T @ C)[iu]
        rho = spearmanr(sr, sc)[0]; rho_ns = spearmanr(sr[~share], sc[~share])[0]
        q = np.quantile(sr, [0.5, 0.9, 0.99, 0.999])
        bins = [(-1, q[0]), (q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], 1.01)]
        prof = [float(sc[(sr > a) & (sr <= b)].mean()) for a, b in bins]
        prof_ns = [float(sc[~share & (sr > a) & (sr <= b)].mean()) for a, b in bins]
        out[f"K{K}"] = dict(spearman=float(rho), spearman_no_shared_GO=float(rho_ns),
                            col_sim_by_row_pct=prof, col_sim_by_row_pct_no_shared_GO=prof_ns,
                            pct_edges=["<50", "50-90", "90-99", "99-99.9", ">99.9"])
        print(f"  {K:2d} axes removed: Spearman(row sim, column sim) {rho:+.3f}; pairs sharing no GO term {rho_ns:+.3f}")
        print("     mean column similarity by row-similarity percentile <50 / 50-90 / 90-99 / 99-99.9 / >99.9: "
              + " / ".join(f"{v:+.3f}" for v in prof) + "   (no shared GO: " + " / ".join(f"{v:+.3f}" for v in prof_ns) + ")")
    out["frac_pairs_sharing_GO"] = float(share.mean())
    tag = {"yeast": "yeast", "yeast protein": "yeast_proteome"}.get(which, which)
    # a thinned sample of pairs for plotting
    rng = np.random.default_rng(0); pick = rng.choice(len(sr), min(40000, len(sr)), replace=False)
    out["sample"] = dict(row=sr[pick].round(4).tolist(), col10=None)
    json.dump(out, open(HERE / f"results/pairs_{tag}.json", "w"))


for w in ["yeast", "replogle_K562ess", "replogle_RPE1", "yeast protein", "worm"]:
    run(w)
