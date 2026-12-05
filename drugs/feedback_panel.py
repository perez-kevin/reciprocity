"""Drug classes against their target genes, in four drug screens: does the target's own transcript or
protein rise or fall under the drug? (Fig. S4d)

For each class (name pattern -> target genes), every matching compound at the top dose in every cell line:
the mean of the target genes' values in that profile, in units of the profile's SD over all genes. Reported
per screen as the median over compounds x lines, with n.   -> results/drugs_feedback_panel.json
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[1]; ROOT = HERE.parent
CLASSES = [
    ("statins", r"statin", ["HMGCR"]),
    ("antifolates", r"methotrexate|pyrimethamine|iclaprim|pralatrexate|trimetrexate|aminopterin", ["DHFR"]),
    ("HSP90 inhibitors", r"geldanamycin|tanespimycin|17-aag|alvespimycin|17-dmag|luminespib|auy-?922|ganetespib|"
                         r"radicicol|bep800|pu-h71|snx-?2112|onalespib|at13387|xl888", ["HSP90AA1"]),
    ("proteasome inhibitors", r"bortezomib|ixazomib|carfilzomib|mg-132|epoxomicin|delanzomib|oprozomib", ["PSMB1", "PSMB2", "PSMB5"]),
    ("XPO1 inhibitors", r"selinexor|kpt-330|kpt-185|verdinexor", ["XPO1"]),
    ("cardiac glycosides", r"digoxin|digitoxin|ouabain|bufalin|cymarin|lanatoside|proscillaridin", ["ATP1A1"]),
    ("thioredoxin reductase inhibitors", r"auranofin|nitropiazthiole|px-12", ["TXNRD1"]),
    ("thymidylate synthase inhibitors", r"raltitrexed|nolatrexed|fluorouracil|5-fu\b|pemetrexed", ["TYMS"]),
    ("HDAC inhibitors", r"vorinostat|panobinostat|belinostat|dacinostat|quisinostat|givinostat|abexinostat|"
                        r"pracinostat|entinostat|mocetinostat|trichostatin|romidepsin|resminostat|tucidinostat|rgfp966", ["HDAC3"]),
    ("topoisomerase II poisons", r"doxorubicin|epirubicin|daunorubicin|idarubicin|mitoxantrone|etoposide|amsacrine", ["TOP2A"]),
]


def collect(name_iter):
    """name_iter yields (drug name, gene index dict, profile vector)."""
    res = {c: [] for c, _, _ in CLASSES}
    for name, gi, v in name_iter:
        sd = np.nanstd(v) + 1e-9
        for c, pat, genes in CLASSES:
            if re.search(pat, name.lower()):
                g = [gi[x] for x in genes if x in gi]
                if g: res[c].append(float(np.nanmean(v[g]) / sd))
    return res


def lincs():
    l = np.load(HERE / "data/processed/lincs.npz", allow_pickle=True)
    Y = np.nan_to_num(l["Y"].astype(float)); gi = {g: i for i, g in enumerate(l["gene_symbols"])}
    for j in np.where(l["pert_type"] == "trt_cp")[0]: yield str(l["pert_iname"][j]), gi, Y[j]


def sciplex():
    s = np.load(HERE / "data/processed/sciplex.npz"); gi = {g: i for i, g in enumerate(s["gene_symbols"])}
    for j in np.where(s["dose_nM"] == 10000)[0]: yield str(s["drug"][j]), gi, s["Y"][j].astype(float)


def tahoe():
    t = np.load(HERE / "data/processed/tahoe_5uM.npz")
    for line in t["lines"]:
        k = str(line).replace("/", "_").replace(" ", "_").replace("-", "_")
        S = t[f"{k}__stat"]; gi = {g: i for i, g in enumerate(t[f"{k}__genes"])}
        for j, d in enumerate(t[f"{k}__drugs"]): yield str(d), gi, np.nan_to_num(S[:, j].astype(float))


def mitchell():
    d = pd.read_csv(HERE / "data/raw/drug_proteome/extracted/41587_2022_1539_MOESM3_ESM.csv", encoding="latin-1")
    gi = {}
    for i, g in enumerate(d["Gene Name"].astype(str)): gi.setdefault(g, i)
    for c in d.columns[2:]: yield c.rsplit("_", 1)[0], gi, d[c].astype(float).values


out = {}
for lab, f in (("LINCS (transcripts)", lincs), ("sci-Plex (transcripts)", sciplex),
               ("Tahoe-100M (transcripts)", tahoe), ("HCT116 proteomes", mitchell)):
    r = collect(f()); out[lab] = {c: dict(median=float(np.median(v)) if v else None, n=len(v)) for c, v in r.items()}
    print(lab); [print(f"   {c:34s} n={len(v):3d}  median {np.median(v):+.2f}" if v else f"   {c:34s} -") for c, v in r.items()]
json.dump(dict(classes=[(c, g) for c, _, g in CLASSES], values=out), open(HERE / "results/drugs_feedback_panel.json", "w"))
