"""Does a drug look like the knockdown of its own target? (Fig. S4b)

For each compound with an annotated target that was also knocked down in the same cells, the compound's
profile is correlated with every knockdown profile (both centred on their screen means), and the
target's knockdown is ranked among all knockdowns. If drugs acted mainly through their annotated target,
the target's knockdown would rank near the top; with no relation the percentile is uniform.

  LINCS L1000: compounds at 10 uM and shRNA consensus knockdowns, same cell line, 978 landmark genes; knockdowns
  of landmark genes form their own batch, so a target's knockdown is ranked within its batch.
  sci-Plex K562 (10 uM) against Replogle K562 genome-wide CRISPRi, on shared genes.
   -> results/drugs_target_connectivity.json
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parent
src = open(HERE / "drugs/drug_screens_pilot.py").read().split("\nout = {}")[0]
g = {"__file__": str(HERE / "drugs/drug_screens_pilot.py"), "__name__": "loader"}; exec(src, g)
hub_targets = g["hub_targets"]


def unit_cols(M):
    Z = M - M.mean(1, keepdims=True)
    return Z / (np.linalg.norm(Z, axis=0, keepdims=True) + 1e-9)


def ranks(D, K, dnames, knames, batch=None):
    """D genes x drugs, K genes x knockdowns -> per (drug, target): percentile, r(own), median r(all).
    batch: optional label per knockdown; the target's knockdown is ranked only among knockdowns of its batch."""
    Dz, Kz = unit_cols(D), unit_cols(K); C = Dz.T @ Kz                 # drugs x knockdowns
    batch = np.zeros(len(knames)) if batch is None else np.asarray(batch)
    kidx = {}
    for k, n in enumerate(knames): kidx.setdefault(n, []).append(k)
    out = []
    for j, d in enumerate(dnames):
        for t in hub_targets(d):
            if t not in kidx: continue
            own = C[j, kidx[t]].max(); same = batch == batch[kidx[t][0]]
            out.append(dict(drug=d, target=t, pct=float((C[j][same] < own).mean()), r_own=float(own),
                            r_med=float(np.median(C[j][same]))))
    return out


res = {}
l = np.load(HERE / "data/processed/lincs.npz", allow_pickle=True)
Y = np.nan_to_num(l["Y"].astype(float)); names, ptype, cells = l["pert_iname"], l["pert_type"], l["cell_id"]
rows = []
for cell in ("MCF7", "PC3", "VCAP", "A549", "HA1E", "HCC515", "A375", "HT29"):
    mc = (ptype == "trt_cp") & (cells == cell); ms = (ptype == "trt_sh.cgs") & (cells == cell)
    lm = set(str(x) for x in l["gene_symbols"])                       # knockdowns of landmark genes are their own batch
    kn = [str(x) for x in names[ms]]
    rows += [dict(o, cell=cell) for o in ranks(Y[mc].T, Y[ms].T, [str(x) for x in names[mc]], kn, [k in lm for k in kn])]
res["LINCS"] = rows

sx = np.load(HERE / "data/processed/sciplex.npz")
rp = np.load(HERE / "data/processed/replogle_K562.npz", allow_pickle=True)
rs = list(rp["gene_symbols"]); common = [x for x in sx["gene_symbols"] if x in set(rs)]
si = [list(sx["gene_symbols"]).index(x) for x in common]; ri = [rs.index(x) for x in common]
m = (sx["cell_line"] == "K562") & (sx["dose_nM"] == 10000)
res["sci-Plex K562"] = ranks(sx["Y"][m][:, si].T.astype(float), np.nan_to_num(rp["Y"][:, ri].astype(float)).T,
                             [str(x) for x in sx["drug"][m]], [str(x) for x in rp["perts"]])

for k, rr in res.items():
    p = np.array([o["pct"] for o in rr])
    print(f"{k}: {len(rr)} drug-target pairs; target's knockdown in the top 5% for {np.mean(p >= .95):.1%} "
          f"(5% expected), top 1% for {np.mean(p >= .99):.1%}; median percentile {np.median(p):.2f}; "
          f"median r with own target's knockdown {np.median([o['r_own'] for o in rr]):+.3f}")
    top = sorted(rr, key=lambda o: -o["pct"])[:10]
    print("   best matches:", ", ".join(f"{o['drug'][:16]}->{o['target']}({o['r_own']:+.2f})" for o in top))
json.dump(res, open(HERE / "results/drugs_target_connectivity.json", "w"))
