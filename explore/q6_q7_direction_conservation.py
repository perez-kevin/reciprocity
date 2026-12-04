"""Q6: is the direction of the module shift conserved across species (one-to-one orthologues, Ensembl
Compara)? Q7: which genes flip direction between K562 and RPE1, and are the flips about p53 (intact in
RPE1, lost in K562)?   -> results/explore_q6_q7.json
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]; D = HERE / "data/raw/ensembl_homology"
J = lambda f: json.load(open(HERE / "results" / f))
DIR = {"yeast": {o["id"]: o["module_shift"] for o in J("direction_yeast.json")},
       "K562": {o["id"]: o["module_shift"] for o in J("direction_replogle_K562ess.json")},
       "RPE1": {o["id"]: o["module_shift"] for o in J("direction_replogle_RPE1.json")},
       "worm": {o["id"]: o["module_shift"] for o in J("direction_worm.json")}}
SYM = {o["id"]: o["g"] for f in ("direction_replogle_K562ess.json", "direction_replogle_RPE1.json", "direction_yeast.json", "direction_worm.json") for o in J(f)}


def o2o(f, a, b, t):
    out = {}
    for r in csv.reader(open(D / f), delimiter="\t"):
        if r[0].startswith("Gene stable") or not r[a] or r[t] != "ortholog_one2one": continue
        out[r[0]] = r[a] if a != 0 else r[0]; out[r[0]] = r[b] if False else out[r[0]]
    return out


def pairs(f, col_other, col_type):
    m = {}
    for r in csv.reader(open(D / f), delimiter="\t"):
        if r[0].startswith("Gene stable") or not r[col_other] or r[col_type] != "ortholog_one2one": continue
        m[r[0]] = r[col_other]
    return m


HY = pairs("human_yeast_orthologs.tsv", 2, 3); HW = pairs("human_worm_orthologs.tsv", 2, 3); YW = pairs("yeast_worm_orthologs.tsv", 1, 2)
res = {}


def compare(lab, A, B, M):
    ks = [(a, M[a]) for a in A if a in M and M[a] in B]
    if len(ks) < 10: print(f"{lab}: {len(ks)} orthologue pairs, too few"); return
    x = np.array([A[a] for a, _ in ks]); y = np.array([B[b] for _, b in ks])
    big = (np.abs(x) > 0.5) & (np.abs(y) > 0.5)
    rho = spearmanr(x, y)[0]
    print(f"{lab}: {len(ks)} one-to-one orthologues perturbed in both; Spearman {rho:+.2f}; among |shift| > 0.5 in both "
          f"(n={big.sum()}): same sign {np.mean(np.sign(x[big]) == np.sign(y[big])):.0%}")
    agree = sorted(ks, key=lambda k: -min(abs(A[k[0]]), abs(B[k[1]])) * (np.sign(A[k[0]]) == np.sign(B[k[1]])))[:10]
    print("   agree:", ", ".join(f"{SYM.get(a, a)}/{SYM.get(b, b)}({A[a]:+.1f},{B[b]:+.1f})" for a, b in agree))
    res[lab] = dict(n=len(ks), spearman=float(rho), pairs=[(SYM.get(a, a), SYM.get(b, b), A[a], B[b]) for a, b in ks])


for h in ("K562", "RPE1"):
    compare(f"{h} vs yeast", DIR[h], DIR["yeast"], HY); compare(f"{h} vs worm", DIR[h], DIR["worm"], HW)
compare("yeast vs worm", DIR["yeast"], DIR["worm"], YW)
ident = {g: g for g in DIR["K562"]}
compare("K562 vs RPE1 (same genes)", DIR["K562"], DIR["RPE1"], ident)

# Q7: flips between the lines, and the p53 programme
k = [g for g in DIR["K562"] if g in DIR["RPE1"]]
x = np.array([DIR["K562"][g] for g in k]); y = np.array([DIR["RPE1"][g] for g in k])
flip = [(g, DIR["K562"][g], DIR["RPE1"][g]) for g in k if abs(DIR["K562"][g]) > 1 and abs(DIR["RPE1"][g]) > 1 and np.sign(DIR["K562"][g]) != np.sign(DIR["RPE1"][g])]
onlyR = sorted([(g, DIR["K562"][g], DIR["RPE1"][g]) for g in k if DIR["RPE1"][g] < -1.5 and DIR["K562"][g] > -0.25], key=lambda t: t[2])
onlyK = sorted([(g, DIR["K562"][g], DIR["RPE1"][g]) for g in k if DIR["K562"][g] < -1.5 and DIR["RPE1"][g] > -0.25], key=lambda t: t[1])
print(f"K562 vs RPE1: {len(flip)} genes with |shift| > 1 in both and opposite signs:", ", ".join(f"{SYM[g]}({a:+.1f},{b:+.1f})" for g, a, b in flip[:25]))
print(f"  co-loss only in RPE1 ({len(onlyR)}):", ", ".join(f"{SYM[g]}({a:+.1f},{b:+.1f})" for g, a, b in onlyR[:25]))
print(f"  co-loss only in K562 ({len(onlyK)}):", ", ".join(f"{SYM[g]}({a:+.1f},{b:+.1f})" for g, a, b in onlyK[:25]))
# p53 targets in each line's profile: does the knockdown induce p53 targets (RPE1 only, if p53 drives line differences)?
P53 = "CDKN1A MDM2 BAX BBC3 FAS GADD45A SESN1 SESN2 TP53I3 RRM2B ZMAT3 TNFRSF10B AEN PLK3 FDXR DDB2 XPC TRIAP1 RPS27L SPATA18 PHLDA3 BTG2 TIGAR APAF1 POLH".split()
ROOT = HERE
for which, lab in (("replogle_K562ess", "K562"), ("replogle_RPE1", "RPE1")):
    d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
    idx = [i for i, s in enumerate(d["gene_symbols"]) if s in P53]
    sc = dict(zip(d["pert_ensg"], d["Y"][:, idx].mean(1)))
    res[f"p53_{lab}"] = {g: float(v) for g, v in sc.items()}
    print(f"  {lab}: {len(idx)} p53 targets measured; mean p53-target score over knockdowns {np.mean(list(sc.values())):+.3f}, 95th pct {np.percentile(list(sc.values()), 95):+.3f}")
pr = res["p53_RPE1"]; s = np.array([pr.get(g, np.nan) for g in k])
ok = np.isfinite(s); dd = (y - x)[ok]
print(f"  RPE1 - K562 direction difference vs the knockdown's RPE1 p53-target score: Spearman {spearmanr(s[ok], dd)[0]:+.2f} (n={ok.sum()})")
hi = ok & (s > np.nanpercentile(s, 90))
print(f"  knockdowns in the top 10% of RPE1 p53 induction: mean direction K562 {x[hi].mean():+.2f}, RPE1 {y[hi].mean():+.2f}; others K562 {x[ok & ~hi].mean():+.2f}, RPE1 {y[ok & ~hi].mean():+.2f}")
json.dump(res, open(HERE / "results/explore_q6_q7.json", "w"))
