"""Reciprocity on a second readout: the yeast deletion proteomes (Messner et al. 2023, Cell).

1. Proteome only: a protein's response row (across other deletions) predicts its own deletion's
   proteome column. Same test as yeast_deleteome.py.
2. Across modalities: the gene's TRANSCRIPT row in Kemmeren 2014 (other lab, other technology)
   predicts its own deletion's PROTEOME column. Kemmeren columns of held-out deletions are excluded
   from the similarity, so the held-out deletion's own transcript response never enters.

Run: python3 -I yeast_proteome.py   (writes results/yeast_proteome.json)
"""
import csv, json, pathlib
import numpy as np, pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / 'data/raw/messner2023/'
Y = str(__import__('pathlib').Path(__file__).resolve().parent / 'data') + '/'

# ---- proteome matrix: proteins x deletions, log2 relative to plate median ----
meta = pd.read_csv(RAW / 'yeast5k_metadata.csv')
X = pd.read_csv(RAW / 'yeast5k_noimpute_wide.csv', index_col=0)
acc2orf = {}
for r in csv.DictReader(open(RAW / 'uniprot_yeast_oln.tsv'), delimiter='\t'):
    o = (r['Gene Names (ordered locus)'] or '').split(';')[0].split()[0] if r['Gene Names (ordered locus)'] else ''
    if o: acc2orf[r['Entry']] = o
porf = []
for pg in X.index:
    o = next((acc2orf[a] for a in pg.split(';') if a in acc2orf), None)
    porf.append(o)
ok = [i for i, o in enumerate(porf) if o]
seen = set(); keep_rows = []
for i in ok:
    if porf[i] not in seen: seen.add(porf[i]); keep_rows.append(i)
X = X.iloc[keep_rows]; PROT = [porf[i] for i in keep_rows]
meta = meta.set_index('Filename').loc[X.columns]
L = np.log2(X.values.clip(min=1e-3))
L = L - np.nanmedian(L, 0, keepdims=True)                          # sample loading
ko = (meta.sampletype == 'ko').values
for p in meta['Plate (batch) nr'].unique():                       # plate effect
    c = (meta['Plate (batch) nr'] == p).values
    L[:, c] -= np.nanmedian(L[:, c & ko], 1, keepdims=True) if (c & ko).sum() >= 5 else np.nanmedian(L[:, c], 1, keepdims=True)
df = pd.DataFrame(L[:, ko], columns=meta.ORF[ko].values)
df = df.T.groupby(level=0).mean().T                                # average replicate strains
MU = list(df.columns); M = np.nan_to_num(df.values)                # missing = no measured change
M = M / (M.std(1, keepdims=True) + 1e-9)                           # protein-wise scale
print(f'proteome: {len(PROT)} proteins x {len(MU)} deletions')

# ---- locus masking: the deleted gene and anything within 10 kb ----
pos, name = {}, {}
for r in csv.reader(open(Y + 'raw/sgd/SGD_features.tab'), delimiter='\t'):
    if len(r) > 4 and r[3]: name[r[3]] = r[4] or r[3]
    if len(r) > 11 and r[3] and r[8] and r[9]:
        try: pos[r[3]] = (r[8], min(int(r[9]), int(r[10])), max(int(r[9]), int(r[10])))
        except ValueError: pass
row = {t: i for i, t in enumerate(PROT)}
chrom = {}
for t in PROT:
    if t in pos: chrom.setdefault(pos[t][0], []).append((pos[t][1], pos[t][2], row[t]))
def near(g, W=10000):
    out = {row[g]} if g in row else set()
    if g in pos:
        c, s, e = pos[g]; out |= {i for a, b, i in chrom.get(c, []) if b > s - W and a < e + W}
    return np.array(sorted(out), int)
NEAR = {g: near(g) for g in MU}

# ---- Kemmeren transcript rows, for the cross-modal test ----
k = np.load(Y + 'processed/kemmeren2014.npz', allow_pickle=True)
KM, KT, KMU = k['M'].astype(float), list(k['transcripts']), list(k['mutants'])
krow = {t: i for i, t in enumerate(KT)}

def run(rowvec_fn, test_genes, label, seed=0):
    """rowvec_fn(g, test_set) -> similarity vector source; returns per-deletion scores."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(test_genes), 10)
    out = []
    for f in folds:
        test = set(f); tr = [j for j, g in enumerate(MU) if g not in test]
        Mt = M[:, tr].copy()
        for c, j in enumerate(tr): Mt[NEAR[MU[j]], c] = np.nan
        mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
        U = np.linalg.svd(R, full_matrices=False)[0]
        Z = rowvec_fn(test, tr)                                     # dict gene -> unit row vector
        trg = [c for c, j in enumerate(tr) if MU[j] in Z]
        Ztr = np.array([Z[MU[tr[c]]] for c in trg]); Rtr = R[:, trg]
        for g in f:
            if g not in Z: continue
            j = MU.index(g); kp = np.ones(len(PROT), bool); kp[NEAR[g]] = False
            s = Ztr @ Z[g]; y = M[kp, j] - mean[kp]
            idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
            p = (Rtr[:, idx] * w).sum(1) / w.sum()
            pr = Rtr[:, rng.choice(len(trg), 150, replace=False)].mean(1)
            o = {'g': g, 'n': int((np.abs(y) > 2).sum())}
            for K in (0, 3, 10):
                Uk = U[kp, :K]
                proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
                yy = proj(y); o[f'pc{K}'] = float(np.corrcoef(yy, proj(p[kp]))[0, 1])
                o[f'rand_pc{K}'] = float(np.corrcoef(yy, proj(pr[kp]))[0, 1])
            out.append(o)
    v = {K: np.array([o[f'pc{K}'] for o in out]) for K in (0, 3, 10)}
    r10 = np.array([o['rand_pc10'] for o in out])
    print(f'{label}: n={len(out)}  r raw {v[0].mean():+.3f}  3 axes {v[3].mean():+.3f}  10 axes {v[10].mean():+.3f} '
          f'(frac>0 {(v[10] > 0).mean():.2f})  random 10 axes {r10.mean():+.3f}  n r>0.2: {(v[10] > .2).sum()} vs random {(r10 > .2).sum()}')
    n = np.array([o['n'] for o in out])
    for lo, hi in ((0, 20), (20, 60), (60, 10**6)):
        m = (n >= lo) & (n < hi)
        print(f'   deletions moving {lo}-{hi} proteins (|z|>2): n={m.sum()}  r 10 axes {v[10][m].mean():+.3f} (frac>0 {(v[10][m] > 0).mean():.2f})  random {r10[m].mean():+.3f}')
    out.sort(key=lambda o: -o['pc10'])
    print('   top:', ', '.join(f"{name.get(o['g'], o['g'])}({o['pc10']:.2f})" for o in out[:30]))
    return out

# 1. proteome rows (computed on training deletions only)
def prot_rows(test, tr):
    Zr = M[:, tr] - M[:, tr].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    return {g: Zr[row[g]] for g in MU if g in row}
genes1 = [g for g in MU if g in row]
res1 = run(prot_rows, genes1, 'proteome row -> proteome column')

# 2. transcript rows from Kemmeren, without the held-out deletions' Kemmeren columns
def tx_rows(test, tr):
    kc = [j for j, m in enumerate(KMU) if m not in test]
    Zr = KM[:, kc] - KM[:, kc].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    return {g: Zr[krow[g]] for g in MU if g in krow}
genes2 = [g for g in MU if g in krow]
res2 = run(tx_rows, genes2, 'Kemmeren transcript row -> proteome column')

# same deletions in both tests
both = {o['g'] for o in res1} & {o['g'] for o in res2}
for lab, rr in (('proteome rows', res1), ('transcript rows', res2)):
    v = np.array([o['pc10'] for o in rr if o['g'] in both]); print(f'  on the {len(both)} shared deletions, {lab}: {v.mean():+.3f}')

json.dump({'n_proteins': len(PROT), 'n_deletions': len(MU), 'proteome_rows': res1, 'transcript_rows': res2},
          open(HERE / 'results/yeast_proteome.json', 'w'))

# 3. direction: the 50 proteins with the most similar response rows; their shift in the deletion's own column
Zr = M - M.mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
sh = []
for j, g in enumerate(MU):
    if g not in row: continue
    s = Zr @ Zr[row[g]]; s[NEAR[g]] = -9
    mod = np.argsort(-s)[:50]; kp = np.ones(len(PROT), bool); kp[NEAR[g]] = False; kp[mod] = False
    col = M[:, j]; sh.append((g, float((col[mod].mean() - col[kp].mean()) / (col[kp].std() + 1e-9))))
v = np.array([x[1] for x in sh])
print(f'module shift: mean {v.mean():+.3f}, up > 0.5: {(v > .5).sum()}, down < -0.5: {(v < -.5).sum()}')
sh.sort(key=lambda x: x[1])
print('most DOWN:', ', '.join(f'{name.get(g, g)}({x:+.2f})' for g, x in sh[:25]))
print('most UP:', ', '.join(f'{name.get(g, g)}({x:+.2f})' for g, x in sh[::-1][:25]))
json.dump([{'g': g, 'shift': x} for g, x in sh], open(HERE / 'results/direction_yeast_proteome.json', 'w'))
