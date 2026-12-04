"""Direction of reciprocity: when gene g is perturbed, do the transcripts co-regulated with g (its module)
go up (compensation) or down (co-loss)?

Module of g = the 50 transcripts whose response rows (across all OTHER perturbations, g's column left out)
correlate most with g's row; g's own locus excluded. Score = mean of g's column over its module, minus
the mean over 50 random transcripts matched on nothing, in units of the column's SD. A module score
near 0 means no reciprocity; the sign says which way.

    python3 -I direction.py yeast | replogle_K562ess | replogle_RPE1 | worm
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
which = sys.argv[1]
rng = np.random.default_rng(0)

if which == "yeast":
    d = np.load(ROOT / "data/processed/kemmeren2014.npz", allow_pickle=True)
    X = d["M"].astype(float)                                  # transcripts x deletions
    genes, perts = list(d["transcripts"]), list(d["mutants"])
    pos = {}
    for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
        if len(r) > 11 and r[3] and r[8] and r[9]:
            try:
                pos[r[3]] = (r[8], min(int(r[9]), int(r[10])), max(int(r[9]), int(r[10])))
            except ValueError:
                pass
    names = {}
    for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
        if len(r) > 4 and r[3]:
            names[r[3]] = r[4] or r[3]
    WIN = 10000
    label = lambda g: names.get(g, g)
elif which == "worm":                                         # worm_prepare.py; mask = target, operon, 1 kb
    d = np.load(HERE / "data/processed/worm_wps.npz", allow_pickle=False)
    X = np.nan_to_num(d["Y"].astype(float)).T
    genes, perts = list(d["genes"]), list(d["pert_wb"])
    NEARW = dict(zip(perts, np.split(d["near_flat"], np.cumsum(d["near_len"])[:-1])))
    sym = dict(zip(d["pert_wb"], d["perts"])); sym.update(zip(d["genes"], d["gene_symbols"]))
    label = lambda g: sym.get(g, g)
    pos, WIN = {}, 0
else:
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    X = np.nan_to_num(d["Y"].astype(float)).T
    genes, perts = list(d["genes"]), list(d["pert_ensg"])
    C = json.load(open(HERE / "data/raw/ensembl_coords.json"))
    pos = {g: (c[0], c[1], c[2]) for g, c in C.items()}
    WIN = 50000
    sym = dict(zip(d["pert_ensg"], d["perts"]))
    sym.update(zip(d["genes"], d["gene_symbols"]))
    label = lambda g: sym.get(g, g)

row = {g: i for i, g in enumerate(genes)}
bychr = {}
for g in genes:
    if g in pos:
        bychr.setdefault(pos[g][0], []).append((pos[g][1], pos[g][2], row[g]))


def near(g):
    if which == "worm": return np.asarray(NEARW[g], int)
    s = {row[g]} if g in row else set()
    if g in pos:
        c, a, b = pos[g]
        s |= {i for x, y, i in bychr.get(c, []) if y > a - WIN and x < b + WIN}
    return np.array(sorted(s), int)


cols = [j for j, g in enumerate(perts) if g in row]
out = []
for j in cols:
    g = perts[j]
    others = np.ones(X.shape[1], bool)
    others[j] = False
    Z = X[:, others] - X[:, others].mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    s = Z @ Z[row[g]]
    s[near(g)] = -np.inf
    module = np.argsort(-s)[:50]
    y = X[:, j].copy()
    y[near(g)] = np.nan
    sd = np.nanstd(y)
    pool = np.setdiff1d(np.arange(len(genes)), np.r_[module, near(g)])
    rand = rng.choice(pool, 50, replace=False)
    out.append({"g": label(g), "id": g, "module_shift": float((np.nanmean(y[module]) - np.nanmean(y[rand])) / sd),
                "module_mean_sim": float(np.mean(s[module])), "n_strong": int(np.sum(np.abs(y[~np.isnan(y)]) > 2 * sd))})

A = np.array([o["module_shift"] for o in out])
print(f"{which}: {len(out)} perturbations; module shift (column SD units): mean {A.mean():+.3f}, "
      f"median {np.median(A):+.3f}; up > +0.5: {(A > 0.5).sum()}, down < -0.5: {(A < -0.5).sum()}")
out.sort(key=lambda o: o["module_shift"])
print("most DOWN (co-loss):", ", ".join(f"{o['g']}({o['module_shift']:+.2f})" for o in out[:25]))
print("most UP (compensation):", ", ".join(f"{o['g']}({o['module_shift']:+.2f})" for o in out[::-1][:25]))
json.dump(out, open(HERE / f"results/direction_{which}.json", "w"), indent=0)
