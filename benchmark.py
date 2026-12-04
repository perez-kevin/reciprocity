"""Where does perturbation-prediction skill come from? Baselines, knowledge-based models and a neural
network on the Replogle CRISPRi screens, scored per perturbation and stratified by programme membership.

Models (all fit on the training folds only; same 10 folds, locus masking and residual centring as
human_perturbseq.py):
  mean        the training mean profile (gene-specific residual 0; the reference point)
  linear      Ahlmann-Eltze et al. 2025 linear baseline: Y ~ G W P^T, G = top-10 PCs of the training
              matrix (genes), P = G's rows for the perturbed genes, ridge lambda 0.1
  knn         reciprocity: similarity-weighted mean of the 150 columns whose genes' rows are closest
  go          ridge from a GO embedding of the target (64-d SVD of specific terms; high-throughput and
              expression-inferred evidence excluded) to the profile
  depmap      ridge from DepMap co-essentiality (64-d) to the profile
  mlp_know    neural network on GO + DepMap only (prior knowledge, no expression row)
  mlp_all     neural network on GO + DepMap + the target's expression row (50 PCs)
Metrics per held-out perturbation, on the gene-specific residual (measured minus training mean,
perturbed locus masked): Pearson r over all genes, r over the 200 most changed genes, each with 0
and 10 shared axes removed. K562 also gets replicate-scaled r (the other screen as ceiling).
Strata, fixed before scoring: programme membership = mean of the target's 10 highest row
correlations with training targets (within fold); and GO coherence tertile (enrichment.py).

    python3 -I benchmark.py replogle_K562ess | replogle_RPE1 | yeast | yeast_proteome [shuffled]\n\nIn yeast the second knowledge source is the Costanzo et al. 2016 genetic-interaction profile (64-d SVD)\nin place of DepMap; GO comes from SGD. Coherence tertiles in yeast are those of the Kemmeren transcript modules.
"""
import csv, gzip, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE
which = sys.argv[1]
rng = np.random.default_rng(0)
torch.manual_seed(0)
torch.set_num_threads(4)

YEAST = which.startswith("yeast")
WORM = which == "worm"
if WORM:                                                       # Worm Perturb-Seq; mask = target, operon, 1 kb
    g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
    exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
    X, genes, pe, nearj = g0["load"]("worm")
    Y = np.nan_to_num(np.asarray(X, float)); genes, pe = list(genes), list(pe)
    NEAR = [nearj(j) for j in range(len(pe))]
    row = {g: i for i, g in enumerate(genes)}
    sym = list(pe)
elif not YEAST:
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    Y = np.nan_to_num(d["Y"].astype(float)).T                 # genes x perturbations
    genes, pe, sym = list(d["genes"]), list(d["pert_ensg"]), list(d["perts"])
    C = json.load(open(HERE / "data/raw/ensembl_coords.json"))
    WIN = 50000
    row = {g: i for i, g in enumerate(genes)}
    bychr = {}
    for g in genes:
        if g in C: bychr.setdefault(C[g][0], []).append((C[g][1], C[g][2], row[g]))
    def near(g):
        s = {row[g]} if g in row else set()
        if g in C:
            c, a, b, _ = C[g]; s |= {i for x, y, i in bychr.get(c, []) if y > a - WIN and x < b + WIN}
        return np.array(sorted(s), int)
    NEAR = [near(g) for g in pe]
else:                                                          # Kemmeren deletions, or Messner deletion proteomes
    import csv
    g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
    exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
    X, genes, pe, nearj = g0["load"]("yeast" if which == "yeast" else "yeast protein")
    Y = np.nan_to_num(np.asarray(X, float)); genes, pe = list(genes), list(pe)
    NEAR = [nearj(j) for j in range(len(pe))]
    row = {g: i for i, g in enumerate(genes)}
    nm = {}
    for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
        if len(r) > 4 and r[3]: nm[r[3]] = r[4] or r[3]
    sym = [nm.get(g, g) for g in pe]
cols = [j for j, g in enumerate(pe) if g in row]
folds = np.array_split(rng.permutation(cols), 10)            # identical to the reciprocity scripts

# ---------------- prior-knowledge features for every perturbation target ----------------
# GO (both species); second source: DepMap co-essentiality (human) or Costanzo genetic interactions (yeast)
syn2cur = {}
GOA = {}
EXCL = {"IEP", "HTP", "HDA", "HMP", "HGI", "HEP"}
GAF = (ROOT / "data/raw/go/gene_association.sgd.gaf.gz" if YEAST else
       HERE / "data/raw/worm/met/c_elegans.PRJNA13758.WS289.gene_association.wb" if WORM else HERE / "data/raw/goa_human.gaf.gz")
for line in (gzip.open(GAF, "rt") if GAF.suffix == ".gz" else open(GAF)):
    if line.startswith("!"): continue
    c = line.rstrip("\n").split("\t")
    if len(c) < 11: continue
    cur = c[1] if YEAST else c[2]
    for sy in [c[2]] + c[10].split("|"):
        if sy: syn2cur.setdefault(sy, cur)
    if c[6] in EXCL or "NOT" in c[3]: continue
    GOA.setdefault(cur, set()).add(c[4])
cur_sym = [syn2cur.get(s, s) for s in (pe if YEAST else sym)]
size = {}
for ts in GOA.values():
    for t in ts: size[t] = size.get(t, 0) + 1
terms = sorted(t for t, n in size.items() if 5 <= n <= 500)
tix = {t: i for i, t in enumerate(terms)}
genes_go = sorted(GOA)
A = np.zeros((len(genes_go), len(terms)), np.float32)
for i, g in enumerate(genes_go):
    for t in GOA[g]:
        if t in tix: A[i, tix[t]] = 1
A /= np.sqrt(A.sum(1, keepdims=True) + 1)
A *= 1 / np.sqrt(A.sum(0, keepdims=True) + 1)                # damp very common terms
from sklearn.decomposition import TruncatedSVD
GOE = TruncatedSVD(64, random_state=0).fit_transform(A)
goi = {g: i for i, g in enumerate(genes_go)}
F_go = np.array([GOE[goi[s]] if s in goi else np.zeros(64) for s in cur_sym])
has_go = np.array([s in goi for s in cur_sym])
if WORM:                                                       # no genome-wide co-essentiality or GI map: GO only
    dmg, dme, keys2 = [], np.zeros((0, 64)), cur_sym
elif not YEAST:
    dm = np.load(ROOT / "data/processed/depmap.npz", allow_pickle=True)
    dmg, dme = list(dm["genes"]), dm["emb"]
    keys2 = cur_sym
else:
    from scipy.sparse import coo_matrix
    cz = np.load(ROOT / "data/processed/costanzo2016_nxn.npz", allow_pickle=True)
    n2 = len(cz["genes"])
    GI = coo_matrix((cz["eps"].astype(np.float32), (cz["i"], cz["j"])), shape=(n2, n2)).tocsr()
    GI = GI + GI.T
    dmg, dme = list(cz["genes"]), TruncatedSVD(64, random_state=0).fit_transform(GI)
    keys2 = pe
dmi = {g: i for i, g in enumerate(dmg)}
F_dm = np.array([dme[dmi[s]] if s in dmi else np.zeros(64) for s in keys2])
has_dm = np.array([s in dmi for s in keys2])
SHUF = len(sys.argv) > 2 and sys.argv[2] == "shuffled"
if SHUF:                                                       # negative control: features of a random other target
    pm = np.random.default_rng(1).permutation(len(sym))
    F_go, F_dm, has_go, has_dm = F_go[pm], F_dm[pm], has_go[pm], has_dm[pm]
print(f"{which}: {len(cols)} targets; GO features for {has_go[cols].mean():.0%}, {'Costanzo GI' if YEAST else 'DepMap'} for {has_dm[cols].mean():.0%}")

def std(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return (X - mu) / sd

def ridge(Xtr, Ttr, Xte, alphas=(1, 10, 100, 1000, 10000)):
    """multi-output ridge, alpha by efficient leave-one-out over training rows"""
    U, s, Vt = np.linalg.svd(Xtr, full_matrices=False)
    UT = U.T @ Ttr
    best, bestloss = None, np.inf
    for a in alphas:
        f = s ** 2 / (s ** 2 + a)
        H = (U * f) @ U.T
        fit = H @ Ttr
        loo = ((Ttr - fit) / (1 - np.diag(H))[:, None]) ** 2
        if loo.mean() < bestloss: best, bestloss = a, loo.mean()
    W = Vt.T @ np.diag(s / (s ** 2 + best)) @ UT
    return Xte @ W

def mlp(Xtr, Ttr, Xte, epochs=300):
    """2-layer network to the top training PCs of the profile, early stopping on 10% of training"""
    Xtr, Ttr, Xte = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, Ttr, Xte))
    n = len(Xtr); perm = torch.randperm(n); nv = max(20, n // 10)
    va, tr = perm[:nv], perm[nv:]
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(256, Ttr.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for b in torch.split(tr[torch.randperm(len(tr))], 64):
            opt.zero_grad(); loss = ((net(Xtr[b]) - Ttr[b]) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = ((net(Xtr[va]) - Ttr[va]) ** 2).mean().item()
        if v < best - 1e-5: best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad > 25: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): return net(Xte).numpy()

MODELS = ["linear", "knn", "go", "depmap", "mlp_know", "mlp_all"]
out = []
for fi, f in enumerate(folds):
    test = set(f); tr = [j for j in range(Y.shape[1]) if j not in test]
    Mt = Y[:, tr].copy()
    for c, j in enumerate(tr): Mt[NEAR[j], c] = np.nan
    mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])          # genes x train
    U, S, Vt = np.linalg.svd(R, full_matrices=False)
    trg = [c for c, j in enumerate(tr) if pe[j] in row]
    trj = [tr[c] for c in trg]                                                  # training targets (cols)
    Rtg = R[:, trg]
    Zr = Y[:, tr] - Y[:, tr].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    Ztr = np.array([Zr[row[pe[j]]] for j in trj])
    # linear baseline (Ahlmann-Eltze): G from the training matrix, P = G rows of perturbed genes
    G = U[:, :10] * S[:10]
    P = np.array([G[row[pe[j]]] for j in trj]); lam = 0.1
    Wl = np.linalg.solve(G.T @ G + lam * np.eye(10), G.T @ Rtg @ P) @ np.linalg.inv(P.T @ P + lam * np.eye(10))
    # targets for ridge / MLP: top 100 PC scores of the training residual columns
    B = U[:, :100]; T = (B.T @ Rtg).T                                           # ntrain x 100
    rowpc = (Zr @ (Vt[:50].T)) if False else None
    # expression-row features: each target's row projected on the top 50 right singular vectors
    RowF = Y[:, tr] - Y[:, tr].mean(1, keepdims=True)
    RowF = RowF @ Vt[:50].T / (S[:50] + 1e-9)                                  # genes x 50
    test_j = [j for j in f]
    Xgo, Xdm = std(F_go, trj), std(F_dm, trj)
    Kn = np.c_[Xgo, Xdm, has_go, has_dm]
    Xrow = np.array([RowF[row[pe[j]]] for j in range(Y.shape[1]) if True]) if False else None
    rowfeat = lambda js: np.array([RowF[row[pe[j]]] for j in js])
    preds = {}
    preds["go"] = B @ ridge(np.c_[Xgo[trj], has_go[trj]], T, np.c_[Xgo[test_j], has_go[test_j]]).T
    preds["depmap"] = B @ ridge(np.c_[Xdm[trj], has_dm[trj]], T, np.c_[Xdm[test_j], has_dm[test_j]]).T
    sc = T.std(0, keepdims=True) + 1e-9
    preds["mlp_know"] = B @ (mlp(Kn[trj], T / sc, Kn[test_j]) * sc).T
    Ra = rowfeat(trj); Rs = Ra.std(0) + 1e-9
    preds["mlp_all"] = B @ (mlp(np.c_[Kn[trj], Ra / Rs], T / sc, np.c_[Kn[test_j], rowfeat(test_j) / Rs]) * sc).T
    for t, j in enumerate(test_j):
        keep = np.ones(len(genes), bool); keep[NEAR[j]] = False
        y = Y[:, j] - mean
        s = Ztr @ Zr[row[pe[j]]]
        idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
        p = {"knn": (Rtg[:, idx] * w).sum(1) / w.sum(), "linear": G @ Wl @ G[row[pe[j]]]}
        for m in ("go", "depmap", "mlp_know", "mlp_all"): p[m] = preds[m][:, t]
        o = {"g": sym[j], "member": float(np.sort(s)[-10:].mean()), "has_go": bool(has_go[j]), "has_dm": bool(has_dm[j])}
        yk = y[keep]; top = np.argsort(-np.abs(yk))[:200]
        for K in (0, 10):
            Uk = U[keep, :K]
            proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
            yy = proj(yk)
            for m in MODELS:
                pp = proj(p[m][keep])
                o[f"{m}_r{K}"] = float(np.corrcoef(yy, pp)[0, 1])
                o[f"{m}_top{K}"] = float(np.corrcoef(yy[top], pp[top])[0, 1])
        out.append(o)
    print(f"  fold {fi + 1}/10 done", flush=True)

# ---------------- summaries ----------------
coh = {}
ef = HERE / f"results/enrichment_{'yeast' if YEAST else which}.json"   # worm: enrichment_worm.json
if ef.exists():
    for e in json.load(open(ef)): coh[e["g"]] = e["coh"] - e["null"]
mem = np.array([o["member"] for o in out]); qm = np.quantile(mem, [1 / 3, 2 / 3])
for o in out:
    o["member_tertile"] = int(np.digitize(o["member"], qm))
    o["coh"] = coh.get(o["g"])
cv = np.array([o["coh"] for o in out if o["coh"] is not None]); qc = np.quantile(cv, [1 / 3, 2 / 3])
for o in out: o["coh_tertile"] = None if o["coh"] is None else int(np.digitize(o["coh"], qc))
def M(key, sel): return np.nanmean([o[key] for o in out if sel(o)])
for metric in ("r0", "r10", "top10"):
    print(f"\n{which}, metric {metric} (mean per perturbation; mean baseline = 0)")
    print("  model      all     | programme membership: low   mid   high | GO coherence: low   mid   high")
    for m in MODELS:
        a = M(f"{m}_{metric}", lambda o: True)
        mm = [M(f"{m}_{metric}", lambda o, t=t: o["member_tertile"] == t) for t in range(3)]
        cc = [M(f"{m}_{metric}", lambda o, t=t: o["coh_tertile"] == t) for t in range(3)]
        print(f"  {m:9s} {a:+.3f}  | {mm[0]:+.3f} {mm[1]:+.3f} {mm[2]:+.3f} | {cc[0]:+.3f} {cc[1]:+.3f} {cc[2]:+.3f}")
summary = {"n": len(out), "models": MODELS}
if which == "replogle_K562ess":
    ceil = {o["g"]: o for o in json.load(open(HERE / "results/ceiling_k562.json"))}
    both = [o for o in out if o["g"] in ceil]
    for K in (0, 10):
        rep = np.mean([ceil[o["g"]][f"ceil_p{K}"] for o in both])
        print(f"\nK562 replicate-scaled, {K} axes (n={len(both)}): replicate {rep:.3f}; " +
              ", ".join(f"{m} {np.nanmean([o[f'{m}_r{K}'] for o in both]) / rep:.0%}" for m in MODELS))
        for t in range(3):
            sub = [o for o in both if o["member_tertile"] == t]
            rp = np.mean([ceil[o["g"]][f"ceil_p{K}"] for o in sub])
            print(f"   membership tertile {t}: replicate {rp:.3f}; " +
                  ", ".join(f"{m} {np.nanmean([o[f'{m}_r{K}'] for o in sub]) / rp:.0%}" for m in MODELS))
json.dump(out, open(HERE / f"results/benchmark_{which}{'_shuffled' if SHUF else ''}.json", "w"))
