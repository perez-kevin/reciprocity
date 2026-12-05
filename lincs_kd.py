"""Reciprocity in LINCS L1000 shRNA knockdowns, nine core cell lines, 978 landmark genes (lincs_prepare.py first).

Per cell line, the same test as human_perturbseq.py: 10 folds over knockdowns whose target is a landmark gene
(only those knockdowns are used, as training columns too: they form their own batch in LINCS),
row similarity over training columns, the 150 most similar training knockdowns, top-K shared axes removed,
random predictor. The knockdown profile is the consensus over the gene's hairpins (trt_sh.cgs); the mask is
the target and every landmark gene within 50 kb.

Replicate ceiling with independent reagents: the target profile is ONE hairpin's signature; the ceiling
predictor is the mean of the gene's other hairpins; reciprocity and the random predictor are scored against
the same single hairpin.

Also, per knockdown: the target's own value (QC; SD units of the consensus profile), the number of
landmarks with |z| > 3 in a single hairpin against empty-vector signatures scored the same way (effect
size), and reciprocity after projecting out cell-cycle axes (Tirosh G1/S and G2/M landmark genes), as in
composition.py.   -> results/lincs_kd.json
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
d = np.load(HERE / "data/processed/lincs_kd.npz", allow_pickle=False)
X = d["Y"].astype(float); genes = list(d["genes"]); gsym = list(d["gene_symbols"])
ptype, iname, pid, cell, pens = d["pert_type"], d["pert_iname"], d["pert_id"], d["cell_id"], d["pert_ensg"]
pos = {e: (c, a, b) for e, c, a, b in zip(d["coord_ensg"], d["coord_chr"], d["coord_start"], d["coord_end"])}
row = {g: i for i, g in enumerate(genes)}
bychr = defaultdict(list)
for g in genes:
    if g in pos: bychr[pos[g][0]].append((pos[g][1], pos[g][2], row[g]))
G1S = set("MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 MLF1IP HELLS RFC2 RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8".split())
G2M = set("HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 FAM64A SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 HN1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA".split())
s1 = [i for i, s in enumerate(gsym) if s in G1S]; s2 = [i for i, s in enumerate(gsym) if s in G2M]
KS = (0, 3, 10); rng = np.random.default_rng(0); out = []


def near(e, W=50000):
    s = {row[e]} if e in row else set()
    if e in pos:
        c, a, b = pos[e]; s |= {i for x, y, i in bychr[c] if y > a - W and x < b + W}
    return np.array(sorted(s), int)


def cor(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


CELLS = [c for c in sorted(set(cell)) if ((cell == c) & (ptype == "trt_sh.cgs")).sum() >= 500]   # VCAP: 28 at 96 h
for cl in CELLS:
    mc = cell == cl
    cg = np.where(mc & (ptype == "trt_sh.cgs"))[0]
    by = defaultdict(list)
    for i in cg: by[(iname[i], pens[i])].append(i)
    # only knockdowns of landmark genes: they were profiled as their own batch, so mixing them with other
    # knockdowns makes any landmark knockdown resemble any other (the random predictor would score the same)
    keys = sorted(k for k in by if k[1] in row); Y = np.column_stack([X[by[k]].mean(0) for k in keys])
    sym = [k[0] for k in keys]; pe = [k[1] for k in keys]
    hp = defaultdict(list)
    for i in np.where(mc & (ptype == "trt_sh"))[0]: hp[iname[i]].append(i)
    ctl = X[mc & (ptype == "ctl_vector")]
    ctl_n = (np.abs(ctl) > 3).sum(1)
    NEAR = [near(e) for e in pe]
    R0 = Y - Y.mean(1, keepdims=True)
    sc = np.vstack([R0[s1].mean(0), R0[s2].mean(0), R0[s1 + s2].mean(0)])
    Q = np.linalg.qr(R0 @ np.linalg.pinv(sc))[0]                                         # cell-cycle axes
    cols = [j for j, e in enumerate(pe) if e in row]
    for f in np.array_split(rng.permutation(cols), 10):
        test = set(f); tr = [j for j in range(Y.shape[1]) if j not in test]
        Mt = Y[:, tr].copy()
        for c, j in enumerate(tr): Mt[NEAR[j], c] = np.nan
        mean = np.nanmean(Mt, 1); R = np.nan_to_num(Mt - mean[:, None])
        Zr = Y[:, tr] - Y[:, tr].mean(1, keepdims=True); Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-9
        trg = [c for c, j in enumerate(tr) if pe[tr[c]] in row]
        Ztr = np.array([Zr[row[pe[tr[c]]]] for c in trg]); Rtr = R[:, trg]
        U = np.linalg.svd(R, full_matrices=False)[0][:, :max(KS)]
        for j in f:
            keep = np.ones(len(genes), bool); keep[NEAR[j]] = False
            s = Ztr @ Zr[row[pe[j]]]; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
            p = (Rtr[:, idx] * w).sum(1) / w.sum(); pr = Rtr[:, rng.choice(len(trg), 150, replace=False)].mean(1)
            y = Y[keep, j] - mean[keep]
            h = sorted(hp.get(sym[j], []), key=lambda i: pid[i])
            o = {"g": sym[j], "cell": cl, "nhp": len(h),
                 "own": float(Y[row[pe[j]], j] / (Y[:, j].std() + 1e-9))}
            if h: o["nresp"] = int((np.abs(X[h[0]]) > 3).sum())
            for K in KS:
                Uk = np.linalg.qr(U[keep, :K])[0] if K else None
                proj = (lambda v: v - Uk @ (Uk.T @ v)) if K else (lambda v: v)
                yy, py, ry = proj(y), proj(p[keep]), proj(pr[keep])
                o[f"pc{K}"], o[f"rand_pc{K}"] = cor(yy, py), cor(yy, ry)
                if len(h) >= 2:
                    y1 = proj(X[h[0]][keep] - mean[keep]); rest = proj(X[h[1:]].mean(0)[keep] - mean[keep])
                    o[f"rep1_recip{K}"], o[f"rep1_rand{K}"], o[f"rep1_ceil{K}"] = cor(y1, py), cor(y1, ry), cor(y1, rest)
            Qk = np.linalg.qr(Q[keep])[0]; pc = lambda v: v - Qk @ (Qk.T @ v)
            o["cc"], o["cc_rand"] = cor(pc(y), pc(p[keep])), cor(pc(y), pc(pr[keep]))
            out.append(o)
    A = [o for o in out if o["cell"] == cl]
    print(f"{cl}: {len(cg)} consensus, {len(A)} tested; reciprocity 0/3/10 axes "
          + " ".join(f"{np.nanmean([o[f'pc{K}'] for o in A]):+.3f}" for K in KS)
          + f"; random " + " ".join(f"{np.nanmean([o[f'rand_pc{K}'] for o in A]):+.3f}" for K in KS)
          + f"; vector controls {len(ctl)} (median {np.median(ctl_n) if len(ctl) else np.nan:.0f} genes |z|>3)")
    out.append({"cell": cl, "ctl_n": ctl_n.tolist(), "control_record": True})

T = [o for o in out if not o.get("control_record")]
print(f"\nLINCS, {len(CELLS)} lines: {len(T)} knockdowns with a landmark target")
for K in KS:
    print(f"  {K:2d} axes: reciprocity {np.nanmean([o[f'pc{K}'] for o in T]):+.3f} (frac>0 {np.mean([o[f'pc{K}'] > 0 for o in T]):.2f}); "
          f"random {np.nanmean([o[f'rand_pc{K}'] for o in T]):+.3f}; r>0.2 {sum(o[f'pc{K}'] > 0.2 for o in T)} vs random {sum(o[f'rand_pc{K}'] > 0.2 for o in T)}")
H = [o for o in T if "rep1_ceil0" in o]
print(f"  replicate ceiling, single-hairpin target ({len(H)} knockdowns with >= 2 hairpins):")
for K in KS:
    c, r, z = (np.nanmean([o[f"rep1_{x}{K}"] for o in H]) for x in ("ceil", "recip", "rand"))
    print(f"    {K:2d} axes: other hairpins {c:+.3f}; reciprocity {r:+.3f}; random {z:+.3f}; share {(r - z) / (c - z):.0%}")
print(f"  cell-cycle axes removed: {np.nanmean([o['cc'] for o in T]):+.3f} (raw {np.nanmean([o['pc0'] for o in T]):+.3f}; random {np.nanmean([o['cc_rand'] for o in T]):+.3f})")
own = np.array([o["own"] for o in T]); print(f"  own target: median {np.median(own):+.2f} SD; below -2 SD {np.mean(own < -2):.0%}")
nr = np.array([o["nresp"] for o in T if "nresp" in o]); cn = np.concatenate([o["ctl_n"] for o in out if o.get("control_record")])
print(f"  genes |z| > 3 per hairpin: median {np.median(nr):.0f} of 978; controls median {np.median(cn):.0f}; "
      f"above the controls' 95th percentile {np.mean(nr > np.percentile(cn, 95)):.0%}")
# consistency across lines: the same gene's reciprocity in two lines
from scipy.stats import spearmanr
byg = defaultdict(dict)
for o in T: byg[o["g"]][o["cell"]] = o["pc10"]
pa = [(v[a], v[b]) for v in byg.values() for i, a in enumerate(sorted(v)) for b in sorted(v)[i + 1:]]
pa = np.array(pa); rho = spearmanr(pa[:, 0], pa[:, 1])[0]
print(f"  same gene in two lines ({len(pa):,} pairs, {sum(len(v) > 1 for v in byg.values())} genes): Spearman of reciprocity (10 axes) {rho:+.2f}")
srt = sorted(T, key=lambda o: -o["pc10"])
print("  top 30 (10 axes):", ", ".join(f"{o['g']}/{o['cell']}({o['pc10']:.2f})" for o in srt[:30]))
json.dump(out, open(HERE / "results/lincs_kd.json", "w"))
