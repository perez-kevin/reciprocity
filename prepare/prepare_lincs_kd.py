"""LINCS L1000 shRNA knockdowns (GSE92742, Subramanian et al. 2017) for the reciprocity test.

From the level-5 matrix (MODZ z-scores against each plate's population), on the 978 directly measured
landmark genes, in the nine core cell lines, at 96 h:
  trt_sh.cgs   consensus signature over a gene's hairpins (the knockdown profile)
  trt_sh       individual hairpin signatures (independent reagents, for the replicate ceiling)
  ctl_vector   empty-vector signatures (control noise, for the effect size)
Genes and knockdown targets are mapped to Ensembl (BioMart archive table, by Entrez id, else by symbol)
for locus masks.

    python3 prepare/prepare_lincs_kd.py      -> data/processed/lincs_kd.npz
(after fetch.py --drugs; the 21 GB level-5 .gctx.gz is decompressed temporarily, needing ~23 GB free)
"""
import gzip, shutil
from pathlib import Path
import numpy as np, pandas as pd, h5py

HERE = Path(__file__).resolve().parents[1]
L = HERE / "data/raw/lincs"
LEVEL5 = L / "GSE92742_Level5_COMPZ.MODZ_n473647x12328.gctx.gz"
CORE = ("A375", "A549", "HA1E", "HCC515", "HEPG2", "HT29", "MCF7", "PC3", "VCAP")

s = pd.read_csv(L / "GSE92742_Broad_LINCS_sig_info.txt.gz", sep="\t", low_memory=False)
s = s[s.cell_id.isin(CORE) & (s.pert_itime == "96 h") & s.pert_type.isin(["trt_sh.cgs", "trt_sh", "ctl_vector"])]
g = pd.read_csv(L / "GSE92742_Broad_LINCS_gene_info.txt.gz", sep="\t", low_memory=False)
g = g[g.pr_is_lm == 1]; gid = g.pr_gene_id.astype(str).tolist(); gsym = g.pr_gene_symbol.astype(str).tolist()

E = pd.read_csv(HERE / "data/raw/ensembl_homology/human_genes_coords.tsv", sep="\t", dtype=str)
E.columns = ["ensg", "sym", "entrez", "chr", "start", "end", "strand"]
E = E[E.chr.str.fullmatch(r"\d+|X|Y|MT")]                       # primary assembly only
by_entrez = E.dropna(subset=["entrez"]).drop_duplicates("entrez").set_index("entrez").ensg.to_dict()
by_sym = E.drop_duplicates("sym").set_index("sym").ensg.to_dict()
gensg = [by_entrez.get(e) or by_sym.get(x) or f"entrez:{e}" for e, x in zip(gid, gsym)]
print(f"{len(gid)} landmark genes, {sum(not x.startswith('entrez') for x in gensg)} mapped to Ensembl")

tmp = L / LEVEL5.name[:-3]
if not tmp.exists():
    with gzip.open(LEVEL5, "rb") as fh, open(tmp, "wb") as o: shutil.copyfileobj(fh, o, length=1 << 24)
with h5py.File(tmp, "r") as h5:
    dset = h5["0/DATA/0/matrix"]
    rows = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["0/META/ROW/id"][:]]
    cols = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["0/META/COL/id"][:]]
    genes_first = dset.shape == (len(rows), len(cols))
    gpos = pd.Index(rows).get_indexer(gid); assert (gpos >= 0).all()
    spos = pd.Index(cols).get_indexer(s.sig_id.tolist())
    s = s[spos >= 0].copy(); s["pos"] = spos[spos >= 0]; s = s.sort_values("pos").reset_index(drop=True)
    out = np.empty((len(s), len(gid)), np.float32); P = s.pos.to_numpy()
    for a in range(0, len(P), 500):
        idx = P[a:a + 500]; lo, hi = int(idx[0]), int(idx[-1]) + 1
        out[a:a + len(idx)] = dset[:, lo:hi][gpos][:, idx - lo].T if genes_first else dset[lo:hi, :][idx - lo][:, gpos]
        if a % 20000 == 0: print(f"  {a:,}/{len(P):,}", flush=True)

tmp.unlink()
tens = [by_sym.get(x, "") for x in s.pert_iname.astype(str)]
coords = E.drop_duplicates("ensg").set_index("ensg")[["chr", "start", "end"]]
want = sorted(set(gensg) | set(t for t in tens if t))
C = coords.reindex([w for w in want if w in coords.index])
np.savez_compressed(HERE / "data/processed/lincs_kd.npz", Y=out, genes=np.array(gensg), gene_symbols=np.array(gsym),
                    entrez=np.array(gid), sig_id=s.sig_id.to_numpy(str), pert_type=s.pert_type.to_numpy(str),
                    pert_iname=s.pert_iname.to_numpy(str), pert_id=s.pert_id.to_numpy(str), cell_id=s.cell_id.to_numpy(str),
                    pert_ensg=np.array(tens), coord_ensg=C.index.to_numpy(str), coord_chr=C.chr.to_numpy(str),
                    coord_start=C.start.astype(int).to_numpy(), coord_end=C.end.astype(int).to_numpy())
print(s.groupby(["cell_id", "pert_type"]).size().unstack())
