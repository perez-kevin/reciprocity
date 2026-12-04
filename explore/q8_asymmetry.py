"""Q8: which way does influence run between two perturbed genes?

For genes A and B that were both perturbed and both measured: e(A->B) = B's value in A's perturbation
(column-z). Pairs with a strong effect in at least one direction (|e| > 3) are classed as reciprocal
(|e| > 3 both ways), one-way (the other |e| < 1), or intermediate. Each gene gets an out-strength (how
many measured perturbed genes it moves) and an in-strength (how many perturbations move it); a single
ordering by (out - in) is checked against the one-way pairs (does the source rank above the target?).
    -> results/explore_q8.json
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)
out = {}
for which, lab in (("yeast", "yeast"), ("replogle_K562ess", "K562"), ("replogle_RPE1", "RPE1"), ("worm", "worm")):
    X, genes, perts, near = g0["load"](which); X = np.asarray(X, float)
    row = {g: i for i, g in enumerate(genes)}; jj = {}
    for j, g in enumerate(perts): jj.setdefault(g, j)
    S = [g for g in jj if g in row]; n = len(S)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    E = np.array([[Z[row[b], jj[a]] for b in S] for a in S])          # E[a, b] = effect of perturbing a on b
    for a in range(n):                                                 # mask each perturbation's own locus
        for i in near(jj[S[a]]):
            if genes[i] in row and genes[i] in jj and genes[i] in S: E[a, S.index(genes[i])] = np.nan
    np.fill_diagonal(E, np.nan)
    iu = np.triu_indices(n, 1); ab, ba = E[iu], E.T[iu]; ok = np.isfinite(ab) & np.isfinite(ba)
    ab, ba, I, K = ab[ok], ba[ok], iu[0][ok], iu[1][ok]
    strong = (np.abs(ab) > 3) | (np.abs(ba) > 3)
    both = (np.abs(ab) > 3) & (np.abs(ba) > 3); one = strong & ((np.abs(ab) < 1) | (np.abs(ba) < 1))
    outs = np.nansum(np.abs(E) > 3, 1); ins = np.nansum(np.abs(E) > 3, 0); score = outs - ins
    src = np.where(np.abs(ab[one]) > np.abs(ba[one]), I[one], K[one]); tgt = np.where(np.abs(ab[one]) > np.abs(ba[one]), K[one], I[one])
    consistent = np.mean(score[src] > score[tgt])
    exp_both = np.mean(np.abs(ab) > 3) * np.mean(np.abs(ba) > 3) * len(ab)
    print(f"{lab}: {n} genes perturbed and measured, {len(ab)} pairs; strong in >= 1 direction {strong.sum()}; "
          f"reciprocal {both.sum()} (expected if independent {exp_both:.0f}); one-way {one.sum()}; "
          f"one-way pairs consistent with a single source-to-sink ordering {consistent:.0%}; "
          f"Spearman(e(A->B), e(B->A)) over strong pairs {spearmanr(ab[strong], ba[strong])[0]:+.2f}; "
          f"Spearman(out-, in-strength) {spearmanr(outs, ins)[0]:+.2f}")
    o = np.argsort(-score)
    print("   sources:", ", ".join(f"{S[i]}({outs[i]}/{ins[i]})" for i in o[:12]))
    print("   sinks:  ", ", ".join(f"{S[i]}({outs[i]}/{ins[i]})" for i in o[::-1][:12]))
    out[lab] = dict(n=n, pairs=int(len(ab)), strong=int(strong.sum()), reciprocal=int(both.sum()), expected=float(exp_both),
                    one_way=int(one.sum()), consistent=float(consistent),
                    genes={S[i]: (int(outs[i]), int(ins[i])) for i in range(n)})
json.dump(out, open(HERE / "results/explore_q8.json", "w"))
