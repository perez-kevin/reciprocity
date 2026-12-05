"""reciprocity with drugs at the protein level.

Data: Mitchell et al. 2023 (Nat Biotechnol 41:845), 875 compounds in HCT116, 24 h, 10 uM (28 at 1 uM),
TMT proteomics; supplementary table 1 (MOESM3: log2 fold change against DMSO, 9,960 proteins) and table 2
(MOESM4: primary and secondary targets). Proteins quantified in >= 80% of compounds are kept; missing
values are set to 0; duplicate gene symbols are averaged.

Tests (P), (A) and (C) of drugs/drug_screens_pilot.py. In addition, for compounds also in Tahoe-100M, the
target's own change as protein (HCT116) is compared with its change as transcript (Tahoe, six lines, median).
   -> results/drugs_proteome_pilot.json
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[1]
src = open(HERE / "drugs/drug_screens_pilot.py").read().split("\nout = {}")[0]
g = {"__file__": str(HERE / "drugs/drug_screens_pilot.py"), "__name__": "loader"}; exec(src, g)
run, norm, standardise = g["run"], g["norm"], g["standardise"]

D = HERE / "data/raw/drug_proteome/extracted"
d = pd.read_csv(D / "41587_2022_1539_MOESM3_ESM.csv", encoding="latin-1")
meta = pd.read_excel(D / "41587_2022_1539_MOESM4_ESM.xlsx")
cols = d.columns[2:]
X = d[cols].astype(float); X.index = d["Gene Name"].astype(str)
X = X[X.notna().mean(1) >= 0.8]
X = X.groupby(level=0).mean()
names = [c.rsplit("_", 1)[0] for c in cols]
TG = {}
for r in meta.itertuples():
    t = [x.strip() for f in (r[2], r[3]) if isinstance(f, str) for x in f.split(";") if x.strip()]
    TG[str(r[1]).strip()] = t
genes = list(X.index); gset = set(genes)
drugs = [f"{n}|{i}" for i, n in enumerate(names)]                  # unique labels (one name occurs twice)
TGT = {lab: [t for t in TG.get(n.strip(), []) if t in gset] for lab, n in zip(drugs, names)}
Y = standardise(np.nan_to_num(X.values))
print(f"Mitchell 2023: {Y.shape[0]:,} proteins x {Y.shape[1]} compounds; {sum(1 for v in TGT.values() if v)} with a measured target")
res = run("Mitchell HCT116 proteome", Y, genes, drugs, TGT, nn=30)

# ---- transcript (Tahoe) against protein (Mitchell) for the target's own change
t = np.load(HERE / "data/processed/tahoe_5uM.npz")
tah = {}
for line in t["lines"]:
    k = str(line).replace("/", "_").replace(" ", "_").replace("-", "_")
    S = t[f"{k}__stat"]; gi = {x: i for i, x in enumerate(t[f"{k}__genes"])}
    for j, dn in enumerate(t[f"{k}__drugs"]):
        col = np.nan_to_num(S[:, j].astype(float)); sd = col.std() + 1e-9
        for tg in set(x for v in TGT.values() for x in v):
            if tg in gi: tah.setdefault((norm(str(dn)), tg), []).append(col[gi[tg]] / sd)
pairs = []
for o in res["C"]:
    key = (norm(o["drug"].split("|")[0]), o["target"])
    if key in tah: pairs.append(dict(drug=o["drug"].split("|")[0], target=o["target"], protein=o["own_drug"],
                                     transcript=float(np.median(tah[key])), act=o["act"]))
if pairs:
    from scipy.stats import spearmanr
    pr, tr = np.array([p["protein"] for p in pairs]), np.array([p["transcript"] for p in pairs])
    print(f"   transcript (Tahoe, median of lines) vs protein (HCT116) for the target, {len(pairs)} drug-target pairs: "
          f"Spearman {spearmanr(pr, tr)[0]:+.2f}")
    for p in sorted(pairs, key=lambda p: -max(abs(p["protein"]), abs(p["transcript"])))[:15]:
        print(f"     {p['drug'][:22]:22s} -> {p['target']:8s} transcript {p['transcript']:+5.1f}  protein {p['protein']:+5.1f}")
json.dump(dict(screen=res, transcript_vs_protein=pairs), open(HERE / "results/drugs_proteome_pilot.json", "w"), default=float)
