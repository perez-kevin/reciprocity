"""Worm Perturb-Seq (Zhang et al. 2025, Nat Commun; metabolic-gene library, Zenodo 10.5281/zenodo.15223779)
-> one profile per RNAi knockdown, in the same form as the other datasets.

Input: readCounts_full_dataset.csv (genes x samples, read counts after the authors' sample QC), extracted
from MetabolicLibrary.zip; gene and operon coordinates from WormBase WS283.

Steps:
  - samples are named x.<RNAi>_rep<r>_<batch>_<lib>; one sequencing library = batch + lib.
  - drop clones the authors flagged (VECTORLIKE, NOSIGNAL, SHORT, MULTIPLE, RCBVECTOR prefixes) and
    conditions whose name does not map to one WormBase gene.
  - log2 CPM per sample; readout genes = mean CPM >= 10 across samples.
  - per library, subtract the mean of that library's empty-vector samples (log2 fold change).
  - per gene, divide by the SD of vector samples around their library mean (z against control noise,
    as in the Replogle pseudobulk).
  - a knockdown's profile is the mean of its replicates; replicates are kept for the replicate ceiling.
  - mask sets per target: the gene itself, every gene in the same operon, and genes within 1 kb.

Writes data/processed/worm_wps.npz and prints a summary.
"""
import csv, re
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE / "data/raw/worm"
FLAG = re.compile(r"^(VECTORLIKE|NOSIGNAL|SHORT|MULTIPLE|RCBVECTOR)_")
PAT = re.compile(r"^x\.(.+)_rep(\d+)_((?:extra_)?met\w*?\d+)_(lib\d+)$")
WIN = 1000

# ---- names
pub, seq = {}, {}
for r in csv.DictReader(open(W / "met/WBIDtbl.txt"), delimiter="\t"):
    pub[r["Public Name"]] = r["WormBase Gene ID"]; seq[r["Sequence Name"]] = r["WormBase Gene ID"]
name_of = {v: k for k, v in pub.items()}


def to_wb(name):
    base = re.sub(r"_L\d+$", "", name)
    return pub.get(base.replace("_", "-")) or seq.get(base) or pub.get(base)


# ---- counts
f = open(W / "met/readCounts_full_dataset.csv")
rd = csv.reader(f)
cols = next(rd)[1:]
genes, rows = [], []
for r in rd:
    genes.append(r[0]); rows.append(np.array(r[1:], dtype=np.float32))
X = np.vstack(rows)                                    # genes x samples
lib, cond, rep = [], [], []
for c in cols:
    m = PAT.match(c)
    name, rp, b, lb = m.groups()
    lib.append(f"{b}_{lb}"); cond.append(name); rep.append(int(rp))
lib, cond = np.array(lib), np.array(cond)
isvec = np.array([c.startswith("vector") for c in cond])
cpm = X / X.sum(0, keepdims=True) * 1e6
keep_g = cpm.mean(1) >= 10
L = np.log2(cpm[keep_g] + 1)
genes = np.array(genes)[keep_g]
print(f"samples {X.shape[1]}, median reads/sample {np.median(X.sum(0)):.0f}; readout genes {keep_g.sum()} of {len(keep_g)}")

# ---- per-library vector baseline and control noise
FC = np.empty_like(L)
resid = []
for lb in np.unique(lib):
    s = lib == lb; v = s & isvec
    if v.sum() < 2:
        FC[:, s] = np.nan; continue
    base = L[:, v].mean(1, keepdims=True)
    FC[:, s] = L[:, s] - base
    resid.append((L[:, v] - base) * np.sqrt(v.sum() / (v.sum() - 1)))
sd = np.concatenate(resid, 1).std(1)
Z = FC / np.maximum(sd, 0.05)[:, None]

# ---- one profile per knockdown
groups = defaultdict(list)
skipped = defaultdict(int)
for j, c in enumerate(cond):
    if isvec[j] or np.isnan(Z[0, j]): continue
    if FLAG.match(c): skipped["flagged clone"] += 1; continue
    g = to_wb(c)
    if not g: skipped["unmapped"] += 1; continue
    groups[g].append(j)
perts = sorted(groups)
Y = np.vstack([Z[:, groups[g]].mean(1) for g in perts])            # perts x genes
nrep = np.array([len(groups[g]) for g in perts])
R1 = np.vstack([Z[:, groups[g][0]] for g in perts])                # one replicate
Rrest = np.vstack([Z[:, groups[g][1:]].mean(1) if len(groups[g]) > 1 else np.full(len(genes), np.nan) for g in perts])
print(f"knockdowns {len(perts)} (replicates: median {np.median(nrep):.0f}); samples skipped {dict(skipped)}")

# ---- coordinates and operons (WormBase WS283)
pos, operon_of = {}, {}
ops = []
for line in open(W / "ws283_genes_operons.gff3"):
    t = line.rstrip("\n").split("\t")
    attr = dict(a.split("=", 1) for a in t[8].split(";") if "=" in a)
    if t[2] == "gene":
        gid = attr.get("ID", "").replace("Gene:", "")
        if gid.startswith("WBGene"): pos[gid] = (t[0], int(t[3]), int(t[4]))
    else:                                             # operon, with its member genes listed
        ops.append((attr["Name"], attr.get("genes", "").split(",")))
bychr = defaultdict(list)
for g, (c, a, b) in pos.items(): bychr[c].append((a, b, g))
members = defaultdict(set)
for oid, gs in ops:
    for g in gs:
        if g: operon_of.setdefault(g, set()).add(oid); members[oid].add(g)
row = {g: i for i, g in enumerate(genes)}


def near(g):
    s = {g}
    for o in operon_of.get(g, ()): s |= members[o]
    if g in pos:
        c, a, b = pos[g]
        s |= {x for x0, y0, x in bychr[c] if y0 > a - WIN and x0 < b + WIN}
    return sorted(row[x] for x in s if x in row)


NEAR = [near(g) for g in perts]
in_op = sum(1 for g in perts if g in operon_of)
print(f"targets in an operon {in_op}; mask size median {np.median([len(n) for n in NEAR]):.0f}, max {max(len(n) for n in NEAR)}")
own = np.array([Y[i, row[g]] for i, g in enumerate(perts) if g in row])
print(f"targets measured {len(own)}; own transcript z: median {np.median(own):+.2f}, <-2 in {np.mean(own < -2):.0%}")

lens = np.array([len(n) for n in NEAR]); flat = np.concatenate([np.array(n, int) for n in NEAR]) if len(NEAR) else np.array([], int)
(HERE / "data/processed").mkdir(parents=True, exist_ok=True)
np.savez_compressed(HERE / "data/processed/worm_wps.npz", Y=Y.astype(np.float32), R1=R1.astype(np.float32),
                    Rrest=Rrest.astype(np.float32), nrep=nrep, genes=genes, pert_wb=np.array(perts),
                    perts=np.array([name_of.get(g, g) for g in perts]),
                    gene_symbols=np.array([name_of.get(g, g) for g in genes]), near_len=lens, near_flat=flat,
                    pos_chr=np.array([pos.get(g, ("", 0, 0))[0] for g in genes]),
                    pos_start=np.array([pos.get(g, ("", 0, 0))[1] for g in genes]))
