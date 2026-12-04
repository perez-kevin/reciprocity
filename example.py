"""Worked examples for Fig. 1: one perturbation held out, its column predicted from its row, same method as
yeast_deleteome.py / human_perturbseq.py (150 most similar training columns, locus masked, 10 shared axes
removed from prediction and measurement).

    python3 -I example.py    -> results/example_{tag}.json
"""
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
import sys
EXAMPLES = [tuple(a.split(":")) for a in sys.argv[1:]] or [("replogle_RPE1", "HSPA5"), ("yeast", "MRT4")]


def load(which):
    if which == "yeast":
        d = np.load(ROOT / "data/processed/kemmeren2014.npz", allow_pickle=True)
        X, genes, perts = d["M"].astype(float), list(d["transcripts"]), list(d["mutants"])
        pos, nm = {}, {}
        for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
            if len(r) > 4 and r[3]: nm[r[3]] = r[4] or r[3]
            if len(r) > 11 and r[3] and r[8] and r[9]:
                try: pos[r[3]] = (r[8], min(int(r[9]), int(r[10])), max(int(r[9]), int(r[10])))
                except ValueError: pass
        return X, genes, perts, pos, 10000, [nm.get(g, g) for g in genes], [nm.get(g, g) for g in perts]
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    X = np.nan_to_num(d["Y"].astype(float)).T
    pos = {g: tuple(c[:3]) for g, c in json.load(open(HERE / "data/raw/ensembl_coords.json")).items()}
    return X, list(d["genes"]), list(d["pert_ensg"]), pos, 50000, list(d["gene_symbols"]), list(d["perts"])


for which, target in EXAMPLES:
    X, genes, perts, pos, W, gsym, psym = load(which)
    row = {g: i for i, g in enumerate(genes)}
    bychr = {}
    for g in genes:
        if g in pos: bychr.setdefault(pos[g][0], []).append((pos[g][1], pos[g][2], row[g]))
    def near(g):
        s = {row[g]} if g in row else set()
        if g in pos:
            c, a, b = pos[g]; s |= {i for x, y, i in bychr.get(c, []) if y > a - W and x < b + W}
        return np.array(sorted(s), int)
    j = psym.index(target); g = perts[j]
    tr = [k for k in range(X.shape[1]) if k != j]
    Mt = X[:, tr].copy()
    for c, k in enumerate(tr): Mt[near(perts[k]), c] = np.nan
    mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
    Zr = X[:, tr] - X[:, tr].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    trg = [c for c, k in enumerate(tr) if perts[k] in row]
    Ztr = np.array([Zr[row[perts[tr[c]]]] for c in trg]); Rtr = R[:, trg]
    s = Ztr @ Zr[row[g]]; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
    p = (Rtr[:, idx] * w).sum(1) / w.sum()
    keep = np.ones(len(genes), bool); keep[near(g)] = False
    y = X[:, j] - mean
    U = np.linalg.svd(R, full_matrices=False)[0][keep, :10]
    proj = lambda v: v - U @ (U.T @ v)
    yy, pp = proj(y[keep]), proj(p[keep])
    # module: the 50 genes whose response rows are most like g's
    zs = Zr @ Zr[row[g]]; zs[near(g)] = -9
    module = set(np.argsort(-zs)[:50].tolist())
    kept = np.flatnonzero(keep)
    out = dict(dataset=which, gene=target, r_raw=float(np.corrcoef(y[keep], p[keep])[0, 1]),
               r_10axes=float(np.corrcoef(yy, pp)[0, 1]), neighbours=[psym[tr[trg[i]]] for i in idx[:12]],
               measured=yy.round(4).tolist(), predicted=pp.round(4).tolist(),
               in_module=[int(i in module) for i in kept], labels=[gsym[i] for i in kept])
    mm = np.array(out["in_module"], bool); contrib = (yy - yy.mean()) * (pp - pp.mean())
    out["module_share"] = float(contrib[mm].sum() / contrib.sum())
    print(f"{which} {target}: module share of covariance {out['module_share']:.2f}; r raw {out['r_raw']:+.2f}, after 10 axes {out['r_10axes']:+.2f}; "
          f"closest rows: {', '.join(out['neighbours'][:8])}")
    json.dump(out, open(HERE / f"results/example_{which}_{target}.json", "w"))
