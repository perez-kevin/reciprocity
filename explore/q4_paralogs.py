"""Q4: paralog compensation. When a gene is lost, does its closest paralog go up?

For each perturbed gene g: its most similar paralog p (Ensembl Compara; min of the two %identities >= 25),
measured and outside g's locus. The paralog's change in g's perturbation, in column-SD units, is compared
with its change in the 20 non-paralog perturbations of closest overall strength (as in complexes.py).
Specific shift = own - matched. Tested against 2,000 draws of the matched set. Yeast transcripts and
proteins, K562, RPE1, worm.     -> results/explore_q4.json
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE; D = HERE / "data/raw/ensembl_homology"
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
rng = np.random.default_rng(0)


def paralogs(f, key=lambda x: x):
    best = defaultdict(list)
    for r in csv.reader(open(D / f), delimiter="\t"):
        if r[0].startswith("Gene stable") or not r[2]: continue
        idn = min(float(r[3] or 0), float(r[4] or 0))
        if idn >= 25: best[key(r[0])].append((idn, key(r[2])))
    return {g: sorted(v, reverse=True) for g, v in best.items()}


def run(lab, X, genes, perts, near, PAR):
    X = np.asarray(X, float); row = {g: i for i, g in enumerate(genes)}
    sd = X.std(0) + 1e-9; Z = (X - X.mean(0)) / sd; strength = X.std(0)
    res = []
    for j, g in enumerate(perts):
        cand = [(idn, p) for idn, p in PAR.get(g, []) if p in row and row[p] not in set(near(j))]
        if not cand: continue
        idn, p = cand[0]; i = row[p]
        pars = {q for _, q in PAR.get(g, [])}
        other = np.array([k for k, h in enumerate(perts) if h not in pars and h != g])
        m = other[np.argsort(np.abs(strength[other] - strength[j]))[:20]]
        own, matched = Z[i, j], Z[i, m].mean()
        null = Z[i, m[rng.integers(0, 20, (2000, 20))]].mean(1)
        res.append(dict(g=g, paralog=p, identity=idn, own=float(own), matched=float(matched), specific=float(own - matched),
                        p=float((np.sum(np.abs(null - null.mean()) >= abs(own - matched)) + 1) / 2001)))
    s = np.array([r["specific"] for r in res]); idn = np.array([r["identity"] for r in res])
    up, dn = np.mean(s > 1), np.mean(s < -1)
    print(f"{lab}: {len(res)} perturbed genes with a measured paralog; specific shift mean {s.mean():+.2f}, median {np.median(s):+.2f} SD; "
          f"> +1 SD {up:.0%}, < -1 SD {dn:.0%}; p < 0.01 up {np.sum((s > 0) & (np.array([r['p'] for r in res]) < 0.01))}, "
          f"down {np.sum((s < 0) & (np.array([r['p'] for r in res]) < 0.01))}")
    for lo, hi in ((25, 40), (40, 60), (60, 101)):
        k = (idn >= lo) & (idn < hi)
        if k.sum(): print(f"   identity [{lo}, {hi}): n={k.sum():4d} mean {s[k].mean():+.2f}, > +1 SD {np.mean(s[k] > 1):.0%}, < -1 SD {np.mean(s[k] < -1):.0%}")
    top = sorted(res, key=lambda r: -r["specific"])[:12]
    print("   strongest up:", ", ".join(f"{r['g']}->{r['paralog']}({r['specific']:+.1f})" for r in top))
    return res


out = {}
yp = paralogs("yeast_paralogs.tsv")
for which in ("yeast", "yeast protein"):
    X, genes, perts, near = g0["load"](which); out[which] = run(which, X, genes, perts, near, yp)
# human: loader rows are symbols; perturbations are symbols -> map paralogs through Ensembl ids
hp = defaultdict(list); e2s = {}
for r in csv.reader(open(D / "human_paralogs.tsv"), delimiter="\t"):
    if r[0].startswith("Gene stable"): continue
    e2s[r[0]] = r[1]
for which, lab in (("replogle_K562ess", "K562"), ("replogle_RPE1", "RPE1")):
    X, genes, perts, near = g0["load"](which)
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    s2e = dict(zip(d["perts"], d["pert_ensg"])); gs2e = dict(zip(d["gene_symbols"], d["genes"])); ge2s = {v: k for k, v in gs2e.items()}
    P = paralogs("human_paralogs.tsv")
    PAR = {s: [(i, ge2s[p]) for i, p in P.get(e, []) if p in ge2s] for s, e in s2e.items()}
    out[lab] = run(lab, X, genes, perts, near, PAR)
X, genes, perts, near = g0["load"]("worm")
d = np.load(HERE / "data/processed/worm_wps.npz"); w2s = dict(zip(d["genes"], d["gene_symbols"])); w2s.update(zip(d["pert_wb"], d["perts"]))
P = paralogs("worm_paralogs.tsv"); s2w = dict(zip(d["perts"], d["pert_wb"]))
PAR = {s: [(i, w2s[p]) for i, p in P.get(w, []) if p in w2s] for s, w in s2w.items()}
out["worm"] = run("worm", X, genes, perts, near, PAR)
json.dump(out, open(HERE / "results/explore_q4.json", "w"))
