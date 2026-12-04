"""QC: how much does each perturbation lower its own target's transcript (or protein)?

For every perturbation whose target is measured: the target's value in its own column, in units of that
column's SD over all measured genes (so datasets on different scales are comparable), and its rank
within the column. In the yeast proteome a deleted protein is often simply not detected; those are
counted separately (missing values are otherwise set to zero in the analyses).

    python3 -I qc_own_effect.py   -> results/qc_own_effect.json
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
g0 = {"__file__": str(HERE / "complexes.py"), "__name__": "loader"}
exec(open(HERE / "complexes.py").read().split("def complexes(")[0], g0)

out = {}
for which, lab in (("yeast", "yeast"), ("yeast protein", "yeast protein"), ("replogle_K562ess", "K562"),
                   ("replogle_RPE1", "RPE1"), ("worm", "worm")):
    X, genes, perts, near = g0["load"](which)
    X = np.asarray(X, float)
    missing = None
    if which == "yeast protein":                       # recover which own-protein values were not detected
        F = str(HERE / "yeast_proteome.py"); gp = {"__file__": F}
        exec(open(F).read().split("# ---- Kemmeren")[0].replace("M = np.nan_to_num(df.values)", "M = df.values"), gp)
        raw = np.asarray(gp["M"], float)
    row = {g: i for i, g in enumerate(genes)}
    z, rk, miss = [], [], 0
    for j, p in enumerate(perts):
        if p not in row: continue
        col = X[:, j]; v = col[row[p]]
        if which == "yeast protein" and not np.isfinite(raw[row[p], j]):
            miss += 1; continue
        sd = np.nanstd(col)
        z.append(float(v / sd) if sd > 0 else np.nan)
        rk.append(float((col < v).mean()))
    z = np.array(z); rk = np.array(rk)
    out[lab] = dict(z=z.round(3).tolist(), rank=rk.round(4).tolist(), not_detected=miss)
    if which.startswith("replogle"):                   # the authors' own estimate: remaining target expression
        d = np.load(HERE / f"data/processed/{which}.npz", allow_pickle=True)
        gs = set(d["genes"]); m = np.array([e in gs for e in d["pert_ensg"]])
        out[lab]["fold_expr"] = d["fold_expr"][m].round(4).tolist()
    print(f"{lab:14s} n={len(z):5d}  median own effect {np.nanmedian(z):+6.2f} SD; below -2 SD {np.mean(z < -2):.0%}; "
          f"in the bottom 1% of its column {np.mean(rk < 0.01):.0%}" + (f"; own protein not detected in {miss}" if miss else ""))
json.dump(out, open(HERE / "results/qc_own_effect.json", "w"))
