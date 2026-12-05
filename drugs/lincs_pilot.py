"""does reciprocity carry over from gene knockdowns to drugs? LINCS L1000.

Data: LINCS L1000 level-5 consensus signatures (GSE92742; 978 landmark genes; compounds at 10 uM, 24 h;
shRNA consensus gene signatures), as prepared in data/processed/lincs.npz. Drug targets: Broad
Drug Repurposing Hub (2020-03-24). A compound is testable if one of its annotated targets is a landmark gene;
its "target row" is the mean of its landmark targets' normalised rows.

Per core cell line with both compounds and shRNAs:
  (R) reference: shRNA -> shRNA reciprocity in L1000 (10 folds; the 150 most similar training targets).
  (A) drug -> drug: a held-out compound's profile predicted from the compounds whose target rows (over
      training compounds) are most like its target row; every training compound sharing a target or a
      name with the held-out compound is excluded. Scored outside its target genes.
  (B) knockdown -> drug: the compound's profile predicted from shRNA profiles of genes whose rows (over all
      shRNAs) are most like its target row, the target's own shRNA excluded. Baseline (column to column):
      correlation of the compound's profile with its target's own shRNA profile (connectivity).
  (C) direction: the target's own transcript in the drug profile; and the module shift (30 genes whose
      rows over shRNAs are most like the target's) in the drug profile against the same in the target's
      own shRNA profile.
Shared axes (top SVD components of the training residual) removed at K = 0, 3, 10; random predictor =
mean of as many random training columns.   -> results/drugs_lincs_pilot.json
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parent
l = np.load(HERE / "data/processed/lincs.npz", allow_pickle=True)
Yall = np.nan_to_num(l["Y"].astype(float)); sym = list(l["gene_symbols"]); row = {g: i for i, g in enumerate(sym)}
names, ptype, cells = l["pert_iname"], l["pert_type"], l["cell_id"]
TGT = {}
for r in csv.DictReader((x for x in open(HERE / "data/raw/drug_targets/repurposing_drugs_20200324.txt") if not x.startswith("!")), delimiter="\t"):
    TGT[r["pert_iname"].lower()] = [t for t in r["target"].split("|") if t in row]
rng = np.random.default_rng(0); KS = (0, 3, 10); out = {}


def cor(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def unit_rows(M):
    Z = M - M.mean(1, keepdims=True)
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


def axes(R):
    return np.linalg.svd(R, full_matrices=False)[0][:, :max(KS)]      # once per training set


def projector(U, K, keep):
    if not K: return lambda v: v
    Uk = np.linalg.qr(U[keep, :K])[0]
    return lambda v: v - Uk @ (Uk.T @ v)


def summarize(lab, recs, keys):
    if not recs: return {}
    s = {}
    for k in keys:
        v = np.array([r[k] for r in recs if k in r], float); s[k] = float(np.nanmean(v))
    return s


for cell in ("MCF7", "PC3", "VCAP", "A549", "HA1E", "HCC515", "A375", "HT29"):
    m_cp = (ptype == "trt_cp") & (cells == cell); m_sh = (ptype == "trt_sh.cgs") & (cells == cell)
    # knockdowns of landmark genes only: they were profiled as their own batch, and mixing them with other
    # knockdowns makes any landmark knockdown resemble any other (see lincs_kd.py)
    m_sh = m_sh & np.isin(names, list(row))
    C = Yall[m_cp].T; S = Yall[m_sh].T                                  # genes x columns
    cn = [n.lower() for n in names[m_cp]]; sn = list(names[m_sh])
    act = (np.abs(C) > 2).sum(0)                                          # compound activity: genes |z| > 2
    test = [j for j, n in enumerate(cn) if TGT.get(n)]
    res = {"R": [], "A": [], "B": [], "C": []}

    # (R) shRNA -> shRNA reference
    st = [j for j, g in enumerate(sn) if g in row]
    for f in np.array_split(rng.permutation(st), 10):
        fs = set(f); tr = [j for j in range(S.shape[1]) if j not in fs]
        mean = S[:, tr].mean(1); Rr = S[:, tr] - mean[:, None]; Zr = unit_rows(S[:, tr])
        trg = [c for c, j in enumerate(tr) if sn[j] in row]; Ztr = Zr[[row[sn[tr[c]]] for c in trg]]; Ur = axes(Rr)
        for j in f:
            keep = np.ones(len(sym), bool); keep[row[sn[j]]] = False
            s = Ztr @ Zr[row[sn[j]]]
            s[np.array([sn[tr[c]] == sn[j] for c in trg])] = -np.inf          # the same gene at another time point
            idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
            p = (Rr[:, trg][:, idx] * w).sum(1) / w.sum(); pr = Rr[:, rng.choice(len(tr), 150, replace=False)].mean(1)
            y = S[:, j] - mean; o = {}
            for K in KS:
                P = projector(Ur, K, keep); o[f"pc{K}"], o[f"rand{K}"] = cor(P(y[keep]), P(p[keep])), cor(P(y[keep]), P(pr[keep]))
            res["R"].append(o)

    # shRNA rows over all shRNAs, used by (B) and (C)
    ZS = unit_rows(S); meanS = S.mean(1); RS = S - meanS[:, None]; US = axes(RS)
    shidx = defaultdict(list)
    for j, g in enumerate(sn): shidx[g].append(j)
    s_trg = [j for j, g in enumerate(sn) if g in row]; ZS_tr = ZS[[row[sn[j]] for j in s_trg]]

    for f in np.array_split(rng.permutation(test), 10):
        fs = set(f); tr = [j for j in range(C.shape[1]) if j not in fs]
        mean = C[:, tr].mean(1); Rc = C[:, tr] - mean[:, None]; Zc = unit_rows(C[:, tr]); Uc = axes(Rc)
        for j in f:
            T = TGT[cn[j]]; tset = set(T); keep = np.ones(len(sym), bool); keep[[row[t] for t in T]] = False
            y = C[:, j] - mean
            # (A) drug -> drug, excluding same-target and same-name compounds
            cand = [c for c, k in enumerate(tr) if TGT.get(cn[k]) and cn[k] != cn[j] and not (tset & set(TGT[cn[k]]))]
            if len(cand) >= 60:
                trow = Zc[[row[t] for t in T]].mean(0)
                crow = np.array([Zc[[row[t] for t in TGT[cn[tr[c]]]]].mean(0) for c in cand])
                s = crow @ trow / (np.linalg.norm(crow, axis=1) * np.linalg.norm(trow) + 1e-9)
                idx = np.argsort(-s)[:50]; w = np.clip(s[idx], 0, None) + 1e-3
                p = (Rc[:, cand][:, idx] * w).sum(1) / w.sum(); pr = Rc[:, rng.choice(cand, 50, replace=False)].mean(1)
                o = {"drug": cn[j], "act": int(act[j])}
                for K in KS:
                    P = projector(Uc, K, keep); o[f"pc{K}"], o[f"rand{K}"] = cor(P(y[keep]), P(p[keep])), cor(P(y[keep]), P(pr[keep]))
                res["A"].append(o)
            # (B) knockdown rows -> drug; (C) direction
            trow = ZS[[row[t] for t in T]].mean(0)
            ok = np.array([sn[k] not in tset for k in s_trg])
            s = ZS_tr[ok] @ trow; idx = np.argsort(-s)[:150]; w = np.clip(s[idx], 0, None) + 1e-3
            cols = np.array(s_trg)[ok][idx]
            p = (RS[:, cols] * w).sum(1) / w.sum(); pr = RS[:, rng.choice(S.shape[1], 150, replace=False)].mean(1)
            yb = C[:, j] - meanS                                         # drug profile relative to the shRNA mean
            o = {"drug": cn[j], "act": int(act[j])}
            for K in KS:
                P = projector(US, K, keep); o[f"pc{K}"], o[f"rand{K}"] = cor(P(yb[keep]), P(p[keep])), cor(P(yb[keep]), P(pr[keep]))
                kd = [k for t in T for k in shidx.get(t, [])]
                if kd: o[f"conn{K}"] = cor(P(yb[keep]), P(RS[:, kd].mean(1)[keep]))
            res["B"].append(o)
            for t in T:                                                    # (C) per target
                if t not in shidx: continue
                sim = ZS @ ZS[row[t]]; sim[[row[x] for x in T]] = -np.inf; mod = np.argsort(-sim)[:30]
                kdp = S[:, shidx[t]].mean(1)
                z = lambda v: (v[mod].mean() - v[keep].mean()) / (v[keep].std() + 1e-9)
                res["C"].append({"drug": cn[j], "target": t, "act": int(act[j]),
                                 "own_drug": float(C[row[t], j] / (C[:, j].std() + 1e-9)), "own_kd": float(kdp[row[t]] / (kdp.std() + 1e-9)),
                                 "mod_drug": float(z(C[:, j])), "mod_kd": float(z(kdp))})
    out[cell] = res
    R = summarize("R", res["R"], [f"{x}{K}" for x in ("pc", "rand") for K in KS])
    A = summarize("A", res["A"], [f"{x}{K}" for x in ("pc", "rand") for K in KS])
    Aa = summarize("A", [r for r in res["A"] if r["act"] >= 100], [f"{x}{K}" for x in ("pc", "rand") for K in KS])
    B = summarize("B", res["B"], [f"{x}{K}" for x in ("pc", "rand", "conn") for K in KS])
    Ba = summarize("B", [r for r in res["B"] if r["act"] >= 100], [f"{x}{K}" for x in ("pc", "rand", "conn") for K in KS])
    print(f"{cell}: {m_cp.sum()} compounds, {m_sh.sum()} shRNAs; testable compounds {len(test)} "
          f"({sum(act[j] >= 100 for j in test)} active: >= 100 genes |z| > 2)")
    print(f"   (R) shRNA->shRNA   0/10 axes {R['pc0']:+.3f}/{R['pc10']:+.3f}  random {R['rand0']:+.3f}/{R['rand10']:+.3f}")
    if A: print(f"   (A) drug->drug     0/10 axes {A['pc0']:+.3f}/{A['pc10']:+.3f}  random {A['rand0']:+.3f}/{A['rand10']:+.3f}   active only {Aa.get('pc0', np.nan):+.3f}/{Aa.get('pc10', np.nan):+.3f} (random {Aa.get('rand10', np.nan):+.3f})  n={len(res['A'])}")
    print(f"   (B) shRNA->drug    0/10 axes {B['pc0']:+.3f}/{B['pc10']:+.3f}  random {B['rand0']:+.3f}/{B['rand10']:+.3f}   "
          f"connectivity {B.get('conn0', np.nan):+.3f}/{B.get('conn10', np.nan):+.3f};  active only {Ba.get('pc0', np.nan):+.3f}/{Ba.get('pc10', np.nan):+.3f}, connectivity {Ba.get('conn10', np.nan):+.3f}")
json.dump(out, open(HERE / "results/drugs_lincs_pilot.json", "w"))

# pooled summaries
print("\npooled over cell lines (mean of per-signature r):")
for k, lab in (("R", "shRNA->shRNA"), ("A", "drug->drug"), ("B", "shRNA->drug")):
    recs = [r for c in out for r in out[c][k]]
    for sub, rr in (("all", recs), ("active", [r for r in recs if r.get("act", 999) >= 100])):
        if not rr: continue
        line = "  ".join(f"K={K}: {np.nanmean([r[f'pc{K}'] for r in rr]):+.3f} (rand {np.nanmean([r[f'rand{K}'] for r in rr]):+.3f}"
                         + (f", conn {np.nanmean([r.get(f'conn{K}', np.nan) for r in rr]):+.3f}" if k == "B" else "") + ")" for K in KS)
        print(f"  {lab:13s} {sub:6s} n={len(rr):5d}  {line}")
Cr = [r for c in out for r in out[c]["C"]]
od, ok_, md, mk = (np.array([r[x] for r in Cr]) for x in ("own_drug", "own_kd", "mod_drug", "mod_kd"))
a = np.array([r["act"] for r in Cr]) >= 100
from scipy.stats import spearmanr
print(f"\n(C) {len(Cr)} drug-target pairs ({a.sum()} active). Target's own transcript: in its shRNA median {np.median(ok_):+.2f} SD; "
      f"in the drug median {np.median(od):+.2f} (active {np.median(od[a]):+.2f}); drug raises its target > +2 SD in {np.mean(od[a] > 2):.0%} of active pairs, lowers < -2 SD in {np.mean(od[a] < -2):.0%}")
print(f"    module shift, drug vs target's knockdown: Spearman {spearmanr(md, mk)[0]:+.2f} (active {spearmanr(md[a], mk[a])[0]:+.2f}); "
      f"same sign where both |shift| > 0.5: {np.mean(np.sign(md[a & (np.abs(md) > .5) & (np.abs(mk) > .5)]) == np.sign(mk[a & (np.abs(md) > .5) & (np.abs(mk) > .5)])):.0%}")
top = sorted([r for r in Cr if r["act"] >= 100], key=lambda r: -r["own_drug"])[:15]
print("    drugs raising their own target most:", ", ".join(f"{r['drug']}->{r['target']}({r['own_drug']:+.1f})" for r in top))
