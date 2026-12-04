"""Do reciprocal perturbations sit in annotated programmes? Permutation-controlled.

For each perturbed gene g: its module is the 50 transcripts whose response rows correlate most with g's
row (g's own column left out, its locus excluded). Coherence = the fraction of the module that shares at
least one specific GO term with g (terms with 5-200 genes in the panel; IEP evidence, which is inferred
from expression patterns, is excluded so the annotation cannot restate the data). Null = the same
fraction for 50 random transcripts, 20 draws. Then: is reciprocity (results/*.json, r after 10 axes)
stronger for perturbations with coherent modules?

    python3 -I enrichment.py yeast | replogle_K562ess | replogle_RPE1
"""
import csv, gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE
which = sys.argv[1]
rng = np.random.default_rng(0)
ann = defaultdict(set)
if which == "yeast":
    d = np.load(ROOT / "data/processed/kemmeren2014.npz", allow_pickle=True)
    X = d["M"].astype(float)
    genes, perts = list(d["transcripts"]), list(d["mutants"])
    sgd2orf, pos, name = {}, {}, {}
    for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
        if len(r) > 11 and r[3]:
            sgd2orf[r[0]] = r[3]
            name[r[3]] = r[4] or r[3]
            try:
                pos[r[3]] = (r[8], min(int(r[9]), int(r[10])), max(int(r[9]), int(r[10])))
            except ValueError:
                pass
    for line in gzip.open(ROOT / "data/raw/go/gene_association.sgd.gaf.gz", "rt"):
        if line.startswith("!"):
            continue
        f = line.split("\t")
        if f[6] != "IEP" and "NOT" not in f[3] and f[1] in sgd2orf:
            ann[sgd2orf[f[1]]].add(f[4])
    WIN, label = 10000, (lambda g: name.get(g, g))
    recip = {name.get(o["g"], o["g"]): o["pc10"] for o in json.load(open(HERE / "results/yeast_deleteome.json"))}
elif which == "worm":
    g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
    exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
    X, genes, perts, nearj = g0["load"]("worm")
    NEARW = {p: nearj(j) for j, p in enumerate(perts)}
    for line in open(HERE / "data/raw/worm/met/c_elegans.PRJNA13758.WS289.gene_association.wb"):
        if line.startswith("!"):
            continue
        f = line.split("\t")
        if len(f) > 6 and f[6] != "IEP" and "NOT" not in f[3]:
            ann[f[2]].add(f[4])
    pos, WIN, label = {}, 0, (lambda g: g)
    recip = {o["g"]: o["pc10"] for o in json.load(open(HERE / "results/worm_wps.json"))}
else:
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    X = np.nan_to_num(d["Y"].astype(float)).T
    genes, perts = list(d["genes"]), list(d["pert_ensg"])
    s_of = dict(zip(d["genes"], d["gene_symbols"]))
    s_of.update(zip(d["pert_ensg"], d["perts"]))
    by_sym = defaultdict(set)
    for line in gzip.open(HERE / "data/raw/goa_human.gaf.gz", "rt"):
        if line.startswith("!"):
            continue
        f = line.split("\t")
        if f[6] != "IEP" and "NOT" not in f[3]:
            by_sym[f[2]].add(f[4])
    for g, s in s_of.items():
        ann[g] = by_sym.get(s, set())
    C = json.load(open(HERE / "data/raw/ensembl_coords.json"))
    pos = {g: (c[0], c[1], c[2]) for g, c in C.items()}
    WIN, label = 50000, (lambda g: s_of.get(g, g))
    recip = {o["g"]: o["pc10"] for o in json.load(open(HERE / f"results/human_{which}.json"))}

row = {g: i for i, g in enumerate(genes)}
size = defaultdict(int)
for g in genes:
    for t in ann[g]:
        size[t] += 1
spec = {g: {t for t in ann[g] if 5 <= size[t] <= 200} for g in set(genes) | set(perts)}
bychr = {}
for g in genes:
    if g in pos:
        bychr.setdefault(pos[g][0], []).append((pos[g][1], pos[g][2], row[g]))


def near(g):
    s = {row[g]} if g in row else set()
    if g in pos:
        c, a, b = pos[g]
        s |= {i for x, y, i in bychr.get(c, []) if y > a - WIN and x < b + WIN}
    return np.array(sorted(s), int)


if which == "worm":
    near = lambda g: NEARW[g]                     # target, operon partners, genes within 1 kb


def coherence(g, idx):
    tg = spec.get(g, set())
    return float(np.mean([bool(tg & spec.get(genes[i], set())) for i in idx]))


rows = []
annotated = np.array([bool(spec.get(g)) for g in genes])
for j, g in enumerate(perts):
    if g not in row or not spec.get(g):
        continue
    others = np.ones(X.shape[1], bool)
    others[j] = False
    Z = X[:, others] - X[:, others].mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    s = Z @ Z[row[g]]
    s[near(g)] = -np.inf
    s[~annotated] = -np.inf                       # compare like with like: annotated transcripts only
    module = np.argsort(-s)[:50]
    pool = np.setdiff1d(np.flatnonzero(annotated), np.r_[module, near(g)])
    null = np.mean([coherence(g, rng.choice(pool, 50, replace=False)) for _ in range(20)])
    rows.append({"g": label(g), "coh": coherence(g, module), "null": float(null), "recip": recip.get(label(g))})
c = np.array([r["coh"] for r in rows])
n = np.array([r["null"] for r in rows])
print(f"{which}: {len(rows)} annotated perturbations; module shares a specific GO term with the perturbed gene: "
      f"{c.mean():.3f} of module genes vs {n.mean():.3f} for random genes ({c.mean() / n.mean():.1f}x); "
      f"higher than its own null for {np.mean(c > n):.2f} of perturbations")
rr = [(r["coh"] - r["null"], r["recip"]) for r in rows if r["recip"] is not None]
a, b = np.array(rr).T
print(f"  enrichment vs reciprocity (r after 10 axes): Spearman {spearmanr(a, b)[0]:+.2f}")
q = np.quantile(a, [1 / 3, 2 / 3])
for lab, sel in (("low", a <= q[0]), ("mid", (a > q[0]) & (a <= q[1])), ("high", a > q[1])):
    print(f"  {lab} enrichment tertile: reciprocity {b[sel].mean():+.3f} (frac>0 {np.mean(b[sel] > 0):.2f}, n={sel.sum()})")
json.dump(rows, open(HERE / f"results/enrichment_{which}.json", "w"), indent=0)
