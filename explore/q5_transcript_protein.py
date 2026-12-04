"""Q5: do complexes move the same way in transcripts and proteins after the same deletion?

(1) Complex level: Complex Portal complexes tested in both yeast readouts (complexes.py): their specific
shifts compared. (2) Deletion level: for deletions profiled in both (Kemmeren transcripts, Messner proteins),
and each complex containing the deleted gene, the other members' mean shift (column-SD units, outside the
deleted gene's locus) in transcripts and in proteins.   -> results/explore_q5.json
"""
import json, re
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parents[1]
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
src = open(HERE / "complexes.py").read(); exec(src.split("def run(")[0], g0)
T = {r["complex"]: r for r in json.load(open(HERE / "results/complexes_yeast.json"))}
P = {r["complex"]: r for r in json.load(open(HERE / "results/complexes_yeast_proteome.json"))}
both = sorted(set(T) & set(P))
a = np.array([T[c]["specific"] for c in both]); b = np.array([P[c]["specific"] for c in both])
print(f"complexes tested in both readouts: {len(both)}; Spearman of specific shifts {spearmanr(a, b)[0]:+.2f}; "
      f"same sign {np.mean(np.sign(a) == np.sign(b)):.0%}")
for c in sorted(both, key=lambda c: P[c]["specific"] - T[c]["specific"])[:8] + sorted(both, key=lambda c: P[c]["specific"] - T[c]["specific"])[-5:]:
    print(f"   transcripts {T[c]['specific']:+.2f}  proteins {P[c]['specific']:+.2f}   {c[:70]}")

CPX = g0["complexes"]("yeast")
Xt, gt, pt, nt = g0["load"]("yeast"); Xp, gp, pp, np_ = g0["load"]("yeast protein")
Xt, Xp = np.asarray(Xt, float), np.asarray(Xp, float)
rt, rp = {g: i for i, g in enumerate(gt)}, {g: i for i, g in enumerate(gp)}
jt = {g: j for j, g in enumerate(pt)}; jp = {}
for j, g in enumerate(pp): jp.setdefault(g, j)
pairs = []
for cname, mem in CPX.items():
    for g in mem:
        if g not in jt or g not in jp: continue
        J1, J2 = jt[g], jp[g]
        m1 = set(nt(J1)); m2 = set(np_(J2))
        others = [x for x in mem if x != g and x in rt and x in rp and rt[x] not in m1]
        if len(others) < 2: continue
        c1 = Xt[:, J1]; c2 = Xp[:, J2]
        s1 = (np.mean([c1[rt[x]] for x in others]) - c1.mean()) / c1.std()
        s2 = (np.mean([c2[rp[x]] for x in others]) - c2.mean()) / c2.std()
        pairs.append(dict(complex=cname, deleted=g, n=len(others), transcript=float(s1), protein=float(s2)))
s1 = np.array([p["transcript"] for p in pairs]); s2 = np.array([p["protein"] for p in pairs])
print(f"(deletion, complex) pairs measured in both: {len(pairs)}; Spearman {spearmanr(s1, s2)[0]:+.2f}; "
      f"mean transcript {s1.mean():+.2f}, protein {s2.mean():+.2f} SD (Wilcoxon p {wilcoxon(s1, s2).pvalue:.1e})")
mito = np.array([bool(re.search(r"mitochond|respirat|ATP synth|cytochrome|ubiquinol|ribosom", p["complex"], re.I)) for p in pairs])
for lab, k in (("mitochondrial/ribosomal", mito), ("other", ~mito)):
    print(f"   {lab:24s} n={k.sum():4d} transcript {s1[k].mean():+.2f}  protein {s2[k].mean():+.2f}; "
          f"protein falls while transcript does not (protein < -1, transcript > -0.5): {np.sum(k & (s2 < -1) & (s1 > -0.5))}")
json.dump(dict(complex_level=[dict(complex=c, transcript=T[c]["specific"], protein=P[c]["specific"]) for c in both], pairs=pairs),
          open(HERE / "results/explore_q5.json", "w"))
