"""Inputs for the drug analyses (Fig. S4), after `python3 prepare/fetch.py --drugs`.

    python3 prepare/prepare_drugs.py      -> data/processed/lincs.npz, sciplex.npz; unpacks the Mitchell tables

LINCS L1000 (GSE92742, Subramanian et al. 2017): level-5 consensus signatures on the 978 landmark genes,
  shRNA consensus knockdowns (trt_sh.cgs) and compounds at 10 uM / 24 h in the nine core lines (plus all
  compounds in nine blood lines, unused here). The 21 GB .gctx.gz is decompressed temporarily and sliced
  with h5py.
sci-Plex 3 (Srivatsan et al. 2020; scPerturb h5ad): counts summed per (cell line, compound, dose) on the
  Replogle K562 readout genes, log1p(CP10k), minus the same line's vehicle mean; groups of >= 25 cells.
Mitchell et al. 2023 HCT116 drug proteomes: the supplementary-table zip (downloaded by hand; see
  MANIFEST_drugs.json) is unpacked to data/raw/drug_proteome/extracted/.
Tahoe-100M is read remotely by drugs/tahoe_prepare.py.
"""
import gzip, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"

# ---------------------------------------------------------------- LINCS
L = RAW / "lincs"
LEVEL5 = L / "GSE92742_Level5_COMPZ.MODZ_n473647x12328.gctx.gz"
CORE = ("A375", "A549", "HA1E", "HCC515", "HEPG2", "HT29", "MCF7", "PC3", "VCAP")
BLOOD = ("U937", "THP1", "NOMO1", "PL21", "SKM1", "WSUDLCL2", "HL60", "JURKAT", "CD34")


def lincs(block=500):
    import h5py
    s = pd.read_csv(L / "GSE92742_Broad_LINCS_sig_info.txt.gz", sep="\t", low_memory=False)
    kd = s[(s.pert_type == "trt_sh.cgs") & s.cell_id.isin(CORE)].copy()
    cp = s[(s.pert_type == "trt_cp") & s.cell_id.isin(CORE) & s.pert_idose.eq("10 µM") & s.pert_itime.eq("24 h")].copy()
    bl = s[(s.pert_type == "trt_cp") & s.cell_id.isin(BLOOD)].copy()
    kd["subset"], cp["subset"], bl["subset"] = "knockdown", "compound_core", "compound_blood"
    sel = pd.concat([kd, cp, bl], ignore_index=True).drop_duplicates("sig_id")
    g = pd.read_csv(L / "GSE92742_Broad_LINCS_gene_info.txt.gz", sep="\t", low_memory=False)
    g = g[g.pr_is_lm == 1]; gid = g.pr_gene_id.astype(str).tolist(); gsym = g.pr_gene_symbol.tolist()
    tmp = L / LEVEL5.name[:-3]
    if not tmp.exists():
        with gzip.open(LEVEL5, "rb") as fh, open(tmp, "wb") as o: shutil.copyfileobj(fh, o, length=1 << 24)
    with h5py.File(tmp, "r") as h5:
        dset = h5["0/DATA/0/matrix"]
        rows = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["0/META/ROW/id"][:]]
        cols = [x.decode() if isinstance(x, bytes) else str(x) for x in h5["0/META/COL/id"][:]]
        genes_first = dset.shape == (len(rows), len(cols))
        gpos = pd.Index(rows).get_indexer(gid); spos = pd.Index(cols).get_indexer(sel.sig_id.tolist())
        assert (gpos >= 0).all()
        keep = spos >= 0; sel = sel[keep].reset_index(drop=True); spos = spos[keep]
        order = np.argsort(spos); sel = sel.iloc[order].reset_index(drop=True); spos = spos[order]
        out = np.empty((len(spos), len(gpos)), np.float32)
        for a in range(0, len(spos), block):
            idx = spos[a:a + block]; lo, hi = int(idx[0]), int(idx[-1]) + 1
            out[a:a + len(idx)] = (dset[:, lo:hi][gpos][:, idx - lo].T if genes_first else dset[lo:hi, :][idx - lo][:, gpos])
    tmp.unlink()
    np.savez_compressed(PROC / "lincs.npz", Y=out, genes=np.array(gid), gene_symbols=np.array(gsym),
                        sig_id=sel.sig_id.to_numpy(str), subset=sel.subset.to_numpy(str),
                        pert_iname=sel.pert_iname.to_numpy(str), pert_id=sel.pert_id.to_numpy(str),
                        pert_type=sel.pert_type.to_numpy(str), cell_id=sel.cell_id.to_numpy(str),
                        pert_idose=sel.pert_idose.to_numpy(str), pert_itime=sel.pert_itime.to_numpy(str))
    print(f"lincs.npz: {out.shape[0]:,} signatures x {out.shape[1]} landmark genes")


# ---------------------------------------------------------------- sci-Plex 3
def sciplex(min_cells=25, chunk=40_000):
    import anndata as ad
    r = np.load(PROC / "replogle_K562.npz", allow_pickle=True)
    a = ad.read_h5ad(RAW / "sciplex/SrivatsanTrapnell2020_sciplex3.h5ad", backed="r")
    pos = pd.Index(a.var.index.astype(str)).get_indexer(pd.Index(r["gene_symbols"]))
    found = pos >= 0; ci = pos[found]
    obs = a.obs
    grp = pd.Series(np.where(obs.dose_value.to_numpy() == 0, "control", obs.perturbation.astype(str)), index=obs.index)
    lab = obs.cell_line.astype(str) + "|" + grp + "|" + np.where(grp == "control", "0", obs.dose_value.astype(str))
    valid = obs.cell_line.notna().to_numpy() & obs.perturbation.notna().to_numpy()
    codes, levels = pd.factorize(lab.where(valid))
    sums = np.zeros((len(levels), len(ci))); depth = np.zeros(len(levels)); cells = np.zeros(len(levels), int)
    tot = obs.ncounts.to_numpy(float)
    for a0 in range(0, a.n_obs, chunk):
        a1 = min(a0 + chunk, a.n_obs); X = a[a0:a1].to_memory().X
        X = np.asarray(X[:, ci].todense()) if hasattr(X, "todense") else X[:, ci]
        c = codes[a0:a1]; ok = c >= 0
        np.add.at(sums, c[ok], X[ok]); np.add.at(depth, c[ok], tot[a0:a1][ok]); np.add.at(cells, c[ok], 1)
    parts = pd.DataFrame([x.split("|") for x in levels], columns=["cell_line", "drug", "dose"])
    expr = np.log1p(sums / np.maximum(depth, 1)[:, None] * 1e4)
    Y, meta = [], []
    for line, idx in parts.groupby("cell_line").groups.items():
        idx = np.asarray(idx); ctrl = idx[(parts.loc[idx, "drug"] == "control").to_numpy()]
        if len(ctrl) == 0 or cells[ctrl].sum() < min_cells: continue
        base = expr[ctrl].mean(0)
        for i in idx:
            if parts.at[i, "drug"] == "control" or cells[i] < min_cells: continue
            Y.append(expr[i] - base)
            meta.append((line, parts.at[i, "drug"], float(parts.at[i, "dose"]), int(cells[i]), int(cells[ctrl].sum())))
    m = pd.DataFrame(meta, columns=["cell_line", "drug", "dose_nM", "n_cells", "n_control_cells"])
    ann = (obs[["perturbation", "target", "pathway", "pathway_level_1"]].dropna(subset=["perturbation"]).astype(str)
           .drop_duplicates("perturbation").set_index("perturbation").reindex(m.drug.values))
    np.savez_compressed(PROC / "sciplex.npz", Y=np.asarray(Y, np.float32), genes=r["genes"][found],
                        gene_symbols=r["gene_symbols"][found], drug=m.drug.to_numpy(str), cell_line=m.cell_line.to_numpy(str),
                        dose_nM=m.dose_nM.to_numpy(float), n_cells=m.n_cells.to_numpy(int),
                        n_control_cells=m.n_control_cells.to_numpy(int), drug_target=ann["target"].to_numpy(str),
                        drug_pathway=ann["pathway"].to_numpy(str), drug_pathway_l1=ann["pathway_level_1"].to_numpy(str))
    print(f"sciplex.npz: {len(m):,} conditions x {found.sum():,} genes")


# ---------------------------------------------------------------- Mitchell 2023
def mitchell():
    z = RAW / "drug_proteome/NIHMS1986441-supplement-supplementary_tables_all.zip"
    if not z.exists():
        print(f"missing {z.relative_to(ROOT)}: download it by hand (see prepare/MANIFEST_drugs.json)"); return
    with zipfile.ZipFile(z) as f: f.extractall(z.parent / "extracted")
    print("Mitchell 2023 tables unpacked")


if __name__ == "__main__":
    lincs(); sciplex(); mitchell()
