"""Composition control: is human reciprocity a cell-cycle or proliferation shift rather than feedback?

A knockdown that arrests cells changes which cell-cycle phases are present, and so moves every phase-
specific transcript, whatever the gene does. We project three axes out of every profile, prediction and
measurement alike: a G1/S score and a G2/M score (the Tirosh et al. 2016 phase genes, as used by
Seurat/Scanpy) and the mean of the proliferation genes. Then the reciprocity test and the direction test
are repeated. Signal that survives is not explained by those population shifts.

    python3 -I composition.py replogle_K562ess | replogle_RPE1
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
which = sys.argv[1]
G1S = "MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 MLF1IP HELLS RFC2 RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8".split()
G2M = "HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 FAM64A SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 HN1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA".split()
VC = HERE / "data/processed"
C = json.load(open(HERE / "data/raw/ensembl_coords.json"))
d = np.load(VC / f"{which}.npz", allow_pickle=True)
Y = np.nan_to_num(d["Y"].astype(float)).T
genes, pe, sym = list(d["genes"]), list(d["pert_ensg"]), list(d["perts"])
gsym = list(d["gene_symbols"])
row = {g: i for i, g in enumerate(genes)}
s1 = [i for i, s in enumerate(gsym) if s in G1S]
s2 = [i for i, s in enumerate(gsym) if s in G2M]
print(f"{which}: {len(s1)} G1/S and {len(s2)} G2/M genes in the panel")
# per-perturbation phase scores; the axes are their regression signatures across perturbations
R0 = Y - Y.mean(1, keepdims=True)
sc = np.vstack([R0[s1].mean(0), R0[s2].mean(0), R0[s1 + s2].mean(0)])          # 3 x perts
B = R0 @ np.linalg.pinv(sc)                                                     # genes x 3 loadings
Q = np.linalg.qr(B)[0]                                                          # orthonormal composition axes
bychr = {}
for g in genes:
    if g in C:
        bychr.setdefault(C[g][0], []).append((C[g][1], C[g][2], row[g]))


def near(g, win=50000):
    s = {row[g]} if g in row else set()
    if g in C:
        c, a, b, _ = C[g]
        s |= {i for x, y, i in bychr.get(c, []) if y > a - win and x < b + win}
    return np.array(sorted(s), int)


NEAR = [near(g) for g in pe]
cols = [j for j, g in enumerate(pe) if g in row]
rng = np.random.default_rng(0)
folds = np.array_split(rng.permutation(cols), 10)
res = {}
shift = {}
for f in folds:
    test = set(f)
    tr = [j for j in range(Y.shape[1]) if j not in test]
    Mt = Y[:, tr].copy()
    for c, j in enumerate(tr):
        Mt[NEAR[j], c] = np.nan
    mean = np.nanmean(Mt, 1)
    R = np.nan_to_num(Mt - mean[:, None])
    Zr = Y[:, tr] - Y[:, tr].mean(1, keepdims=True)
    Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
    trg = [c for c, j in enumerate(tr) if pe[j] in row]
    Ztr = np.array([Zr[row[pe[tr[c]]]] for c in trg])
    Rtr = R[:, trg]
    for j in f:
        keep = np.ones(len(genes), bool)
        keep[NEAR[j]] = False
        Qk = np.linalg.qr(Q[keep])[0]
        proj = lambda v: v - Qk @ (Qk.T @ v)
        s = Ztr @ Zr[row[pe[j]]]
        idx = np.argsort(-s)[:150]
        w = np.clip(s[idx], 0, None) + 1e-3
        p = (Rtr[:, idx] * w).sum(1) / w.sum()
        pr = Rtr[:, rng.choice(len(trg), 150, replace=False)].mean(1)
        y = Y[keep, j] - mean[keep]
        res[sym[j]] = (float(np.corrcoef(y, p[keep])[0, 1]), float(np.corrcoef(proj(y), proj(p[keep]))[0, 1]),
                       float(np.corrcoef(proj(y), proj(pr[keep]))[0, 1]))
r = np.array(list(res.values()))
print(f"  reciprocity r: raw {r[:, 0].mean():+.3f}; cell-cycle axes removed {r[:, 1].mean():+.3f} "
      f"(frac>0 {np.mean(r[:, 1] > 0):.2f}); random, axes removed {r[:, 2].mean():+.3f}")
# direction again, on composition-corrected profiles
dirn = {o["g"]: o["module_shift"] for o in json.load(open(HERE / f"results/direction_{which}.json"))}
Yc = Y - Q @ (Q.T @ R0)
out = {}
for j in cols:
    g = pe[j]
    others = np.ones(Y.shape[1], bool)
    others[j] = False
    Z = Yc[:, others] - Yc[:, others].mean(1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    s = Z @ Z[row[g]]
    s[NEAR[j]] = -np.inf
    module = np.argsort(-s)[:50]
    y = Yc[:, j].copy()
    y[NEAR[j]] = np.nan
    sd = np.nanstd(y)
    pool = np.setdiff1d(np.arange(len(genes)), np.r_[module, NEAR[j]])
    rand = rng.choice(pool, 50, replace=False)
    out[sym[j]] = float((np.nanmean(y[module]) - np.nanmean(y[rand])) / sd)
A = np.array(list(out.values()))
print(f"  direction, composition-corrected: mean {A.mean():+.3f}, up > +0.5: {(A > 0.5).sum()}, down < -0.5: {(A < -0.5).sum()}")
keys = [k for k in out if k in dirn]
print(f"  agreement with uncorrected direction: r = {np.corrcoef([dirn[k] for k in keys], [out[k] for k in keys])[0, 1]:.2f}")
srt = sorted(out.items(), key=lambda kv: kv[1])
print("  most DOWN:", ", ".join(f"{k}({v:+.2f})" for k, v in srt[:20]))
print("  most UP:", ", ".join(f"{k}({v:+.2f})" for k, v in srt[::-1][:20]))
json.dump({"reciprocity": res, "direction": out}, open(HERE / f"results/composition_{which}.json", "w"), indent=0)
