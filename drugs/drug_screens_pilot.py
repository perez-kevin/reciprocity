"""reciprocity with drugs in genome-wide single-cell drug screens.

Data
  sci-Plex 3 (Srivatsan et al. 2020): 188 compounds x 4 doses in A549, K562, MCF7; pseudobulk log1p(CP10k)
    minus vehicle, 6,941 genes (data/processed/sciplex.npz, from scPerturb).
  Tahoe-100M (Zhang et al. 2025): DESeq2 Wald statistics, drug vs DMSO, at 5 uM in six cell lines
    (data/processed/tahoe_5uM.npz; drugs/tahoe_prepare.py).
  Targets: Tahoe's own drug annotation, and the Broad Drug Repurposing Hub (2020-03-24) by compound name.

Per cell line (and dose), with each gene standardised by its SD across that line's drug profiles:
  (P) prerequisite: do two drugs sharing a target have more alike profiles than two that do not?
  (A) drug -> drug: a held-out drug's profile, predicted from the training drugs whose target rows (over
      training drugs) are most like its target row; training drugs sharing a target or name are excluded.
  (B) K562 only: Replogle K562 knockdown rows -> drug, and connectivity with the target's own knockdown.
  (C) direction: the target's own transcript in the drug profile (SD units), and, in K562, the target's
      knockdown module (30 genes whose Replogle rows are most like the target's) under the drug and under
      the knockdown.
Shared axes removed at K = 0, 3, 10; random predictor as in the paper.   -> results/drugs_screens_pilot.json
"""
import csv, json, re
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parent
KS = (0, 3, 10); rng = np.random.default_rng(0)


def norm(n):
    n = n.lower().strip()
    n = re.sub(r"\b(hcl|hydrochloride|dihydrochloride|sodium|mesylate|maleate|tosylate|sulfate|citrate|"
               r"trihydrate|hydrate|dihydrate|phosphate|acetate|fumarate|tartrate|malate|besylate|"
               r"\d*hcl|2hcl|potassium|calcium|bromide)\b", " ", n)
    return re.sub(r"[^a-z0-9]", "", n)


HUB = {}
for r in csv.DictReader((x for x in open(HERE / "data/raw/drug_targets/repurposing_drugs_20200324.txt")
                         if not x.startswith("!")), delimiter="\t"):
    if r["target"]: HUB[norm(r["pert_iname"])] = r["target"].split("|")


def hub_targets(name):
    keys = [name] + re.findall(r"\(([^)]*)\)", name) + [re.sub(r"\(.*?\)", "", name)]
    keys += [k for x in re.findall(r"\(([^)]*)\)", name) for k in x.split(",")]
    for k in keys:
        t = HUB.get(norm(k))
        if t: return t
    return []


def cor(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def unit_rows(M):
    Z = M - M.mean(1, keepdims=True)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


def projector(U, K, keep):
    if not K: return lambda v: v
    Uk = np.linalg.qr(U[keep, :K])[0]
    return lambda v: v - Uk @ (Uk.T @ v)


def standardise(Y):
    sd = Y.std(1, keepdims=True); sd[sd == 0] = 1
    return Y / sd


def run(lab, Y, genes, drugs, TGT, kd=None, nn=30):
    """Y genes x drugs (standardised). TGT: drug -> list of measured target genes."""
    row = {g: i for i, g in enumerate(genes)}
    act = (np.abs(Y) > 3).sum(0)
    test = [j for j, d in enumerate(drugs) if TGT.get(d)]
    res = {"P": {}, "A": [], "B": [], "C": []}

    # (P) prerequisite: same-target pairs against other pairs, after K axes
    U = np.linalg.svd(Y - Y.mean(1, keepdims=True), full_matrices=False)[0][:, :max(KS)]
    for K in KS:
        P = projector(U, K, np.ones(len(genes), bool)); Yp = np.column_stack([P(Y[:, j]) for j in test])
        C = np.corrcoef(Yp.T); same, other = [], []
        for a in range(len(test)):
            for b in range(a + 1, len(test)):
                (same if set(TGT[drugs[test[a]]]) & set(TGT[drugs[test[b]]]) else other).append(C[a, b])
        res["P"][K] = dict(same=float(np.mean(same)) if same else np.nan, other=float(np.mean(other)), n_same=len(same))

    # (A) drug -> drug
    for f in np.array_split(rng.permutation(test), 10):
        fs = set(f); tr = [j for j in range(Y.shape[1]) if j not in fs]
        mean = Y[:, tr].mean(1); R = Y[:, tr] - mean[:, None]; Z = unit_rows(Y[:, tr])
        Ua = np.linalg.svd(R, full_matrices=False)[0][:, :max(KS)]
        for j in f:
            T = TGT[drugs[j]]; tset = set(T); keep = np.ones(len(genes), bool); keep[[row[t] for t in T]] = False
            cand = [c for c, k in enumerate(tr) if TGT.get(drugs[k]) and drugs[k] != drugs[j] and not (tset & set(TGT[drugs[k]]))]
            if len(cand) < 2 * nn: continue
            trow = Z[[row[t] for t in T]].mean(0)
            crow = np.array([Z[[row[t] for t in TGT[drugs[tr[c]]]]].mean(0) for c in cand])
            s = crow @ trow / (np.linalg.norm(crow, axis=1) * np.linalg.norm(trow) + 1e-9)
            idx = np.argsort(-s)[:nn]; w = np.clip(s[idx], 0, None) + 1e-3
            p = (R[:, cand][:, idx] * w).sum(1) / w.sum(); pr = R[:, rng.choice(cand, nn, replace=False)].mean(1)
            y = Y[:, j] - mean; o = {"drug": drugs[j], "act": int(act[j])}
            for K in KS:
                P = projector(Ua, K, keep); o[f"pc{K}"], o[f"rand{K}"] = cor(P(y[keep]), P(p[keep])), cor(P(y[keep]), P(pr[keep]))
            res["A"].append(o)

    # (C) own target; (B) knockdown rows (K562 only)
    if kd is not None:
        S, sn = kd                                            # Replogle: genes (same order) x knockdowns
        ZS = unit_rows(S); RS = S - S.mean(1, keepdims=True); US = np.linalg.svd(RS, full_matrices=False)[0][:, :max(KS)]
        shidx = defaultdict(list)
        for k, g in enumerate(sn): shidx[g].append(k)
        s_trg = [k for k, g in enumerate(sn) if g in row]; ZS_tr = ZS[[row[sn[k]] for k in s_trg]]
    for j in test:
        T = TGT[drugs[j]]; keep = np.ones(len(genes), bool); keep[[row[t] for t in T]] = False
        y = Y[:, j]
        for t in T:
            o = {"drug": drugs[j], "target": t, "act": int(act[j]), "own_drug": float(y[row[t]] / (y.std() + 1e-9))}
            if kd is not None and t in shidx:
                sim = ZS @ ZS[row[t]]; sim[[row[x] for x in T]] = -np.inf; mod = np.argsort(-sim)[:30]
                kdp = S[:, shidx[t]].mean(1)
                z = lambda v: (v[mod].mean() - v[keep].mean()) / (v[keep].std() + 1e-9)
                o.update(own_kd=float(kdp[row[t]] / (kdp.std() + 1e-9)), mod_drug=float(z(y)), mod_kd=float(z(kdp)))
            res["C"].append(o)
        if kd is not None:
            trow = ZS[[row[t] for t in T]].mean(0); ok = np.array([sn[k] not in set(T) for k in s_trg])
            s = ZS_tr[ok] @ trow; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
            cols = np.array(s_trg)[ok][idx]
            p = (RS[:, cols] * w).sum(1) / w.sum(); pr = RS[:, rng.choice(S.shape[1], 150, replace=False)].mean(1)
            kdc = [k for t in T for k in shidx.get(t, [])]
            o = {"drug": drugs[j], "act": int(act[j])}
            for K in KS:
                P = projector(US, K, keep); o[f"pc{K}"], o[f"rand{K}"] = cor(P(y[keep]), P(p[keep])), cor(P(y[keep]), P(pr[keep]))
                if kdc: o[f"conn{K}"] = cor(P(y[keep]), P(RS[:, kdc].mean(1)[keep]))
            res["B"].append(o)

    A = res["A"]; Aa = [r for r in A if r["act"] >= 100]
    m = lambda rr, k: np.nanmean([r[k] for r in rr if k in r]) if rr else np.nan
    print(f"{lab}: {Y.shape[1]} drugs, {len(test)} with a measured target, {sum(act[j] >= 100 for j in test)} active (>= 100 genes |z| > 3)")
    print("   (P) same-target pairs vs others: " + "; ".join(f"K={K} {res['P'][K]['same']:+.3f} vs {res['P'][K]['other']:+.3f}" for K in KS)
          + f"  (n same {res['P'][0]['n_same']})")
    print(f"   (A) drug->drug n={len(A)}: " + "  ".join(f"K={K} {m(A, f'pc{K}'):+.3f} (rand {m(A, f'rand{K}'):+.3f})" for K in KS)
          + f" | active n={len(Aa)}: K=0 {m(Aa, 'pc0'):+.3f} (rand {m(Aa, 'rand0'):+.3f}), K=10 {m(Aa, 'pc10'):+.3f} (rand {m(Aa, 'rand10'):+.3f})")
    if res["B"]:
        B = res["B"]; Ba = [r for r in B if r["act"] >= 100]
        print(f"   (B) knockdown rows->drug n={len(B)}: " + "  ".join(f"K={K} {m(B, f'pc{K}'):+.3f} (rand {m(B, f'rand{K}'):+.3f}, conn {m(B, f'conn{K}'):+.3f})" for K in KS)
              + f" | active: K=10 {m(Ba, 'pc10'):+.3f}, conn {m(Ba, 'conn10'):+.3f}")
    Cr = res["C"]; od = np.array([r["own_drug"] for r in Cr]); a = np.array([r["act"] >= 100 for r in Cr])
    print(f"   (C) {len(Cr)} drug-target pairs: own target median {np.median(od):+.2f} SD (active {np.median(od[a]) if a.any() else np.nan:+.2f}); "
          f"active pairs > +2 SD {np.mean(od[a] > 2) if a.any() else np.nan:.0%}, < -2 SD {np.mean(od[a] < -2) if a.any() else np.nan:.0%}")
    if kd is not None:
        cc = [r for r in Cr if "mod_kd" in r and r["act"] >= 100]
        if len(cc) > 5:
            md, mk = np.array([r["mod_drug"] for r in cc]), np.array([r["mod_kd"] for r in cc])
            both = (np.abs(md) > .5) & (np.abs(mk) > .5)
            print(f"       module shift, drug vs knockdown (active, n={len(cc)}): Spearman {spearmanr(md, mk)[0]:+.2f}; same sign {np.mean(np.sign(md[both]) == np.sign(mk[both])) if both.any() else np.nan:.0%} of {both.sum()}")
    top = sorted([r for r in Cr if r["act"] >= 100], key=lambda r: -abs(r["own_drug"]))[:12]
    print("       largest own-target changes:", ", ".join(f"{r['drug'][:18]}->{r['target']}({r['own_drug']:+.1f})" for r in top))
    return res


out = {}
# ---------------------------------------------------------------- Replogle K562 (for sci-Plex K562)
rp = np.load(HERE / "data/processed/replogle_K562ess.npz", allow_pickle=True)
RY = np.nan_to_num(rp["Y"].astype(float)).T; rsym = list(rp["gene_symbols"]); rpert = list(rp["perts"])

# ---------------------------------------------------------------- sci-Plex
sx = np.load(HERE / "data/processed/sciplex.npz")
sg = list(sx["gene_symbols"])
for line in ("A549", "K562", "MCF7"):
    for dose in (10000.0, 1000.0):
        m = (sx["cell_line"] == line) & (sx["dose_nM"] == dose)
        Y = standardise(np.nan_to_num(sx["Y"][m].astype(float)).T); drugs = list(sx["drug"][m])
        kd = None; genes = sg
        if line == "K562":                                        # restrict to genes in both readouts
            common = [g for g in sg if g in set(rsym)]; gi = [sg.index(g) for g in common]; ri = [rsym.index(g) for g in common]
            Y = Y[gi]; genes = common; kd = (RY[ri], rpert)
        gset = set(genes)
        TGT = {d: [t for t in hub_targets(d) if t in gset] for d in drugs}
        out[f"sciplex_{line}_{int(dose)}nM"] = run(f"sci-Plex {line} {dose / 1000:g} uM", Y, genes, drugs, TGT, kd=kd, nn=20)

# ---------------------------------------------------------------- Tahoe
tf = HERE / "data/processed/tahoe_5uM.npz"
if tf.exists():
    t = np.load(tf); meta = pd.read_parquet(HERE / "data/raw/tahoe/metadata/drug_metadata.parquet")
    TT = {r.drug: [x.strip() for x in str(r.targets).replace(";", ",").split(",") if x.strip() and r.targets is not None] for r in meta.itertuples()}
    for line in t["lines"]:
        k = str(line).replace("/", "_").replace(" ", "_").replace("-", "_")
        S = np.nan_to_num(t[f"{k}__stat"].astype(float)); genes = list(t[f"{k}__genes"]); drugs = list(t[f"{k}__drugs"])
        ok = (np.abs(S) > 0).mean(1) > 0.9                         # genes tested in nearly every drug
        S, genes = S[ok], [g for g, o in zip(genes, ok) if o]
        Y = standardise(S); gset = set(genes)
        TGT = {d: [x for x in (TT.get(d) or hub_targets(d)) if x in gset] for d in drugs}
        out[f"tahoe_{k}"] = run(f"Tahoe {line} 5 uM ({len(genes):,} genes)", Y, genes, drugs, TGT, nn=30)

json.dump(out, open(HERE / "results/drugs_screens_pilot.json", "w"), default=float)
