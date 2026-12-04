"""Turn the raw downloads in data/raw/ into the matrices the analyses read, in data/processed/.

    python3 prepare/prepare.py

  kemmeren2014.npz       yeast deletion transcriptomes (Kemmeren et al. 2014): M = log2(mutant / wild type)
  costanzo2016_nxn.npz   yeast NxN genetic interactions at 30 C (Costanzo et al. 2016), one value per pair
  replogle_{K562ess,RPE1,K562}.npz   Replogle et al. 2022 pseudobulk CRISPRi screens, shared readout genes
  depmap.npz             64-d SVD embedding of DepMap 24Q4 Chronos gene effects
  worm/met/*, worm/ws283_genes_operons.gff3   inputs of worm_prepare.py (Worm Perturb-Seq), extracted
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, PROCESSED = ROOT / "data/raw", ROOT / "data/processed"


# ---------------------------------------------------------------- yeast names (SGD)
def sym2orf():
    df = pd.read_csv(RAW / "sgd/SGD_features.tab", sep="\t", header=None, dtype=str).fillna("")
    df = df[df[1] == "ORF"]
    m = {}
    for _, r in df.iterrows():
        m.setdefault(r[3].upper(), r[3])
        if r[4]:
            m[r[4].upper()] = r[3]
    for _, r in df.iterrows():          # aliases only where they don't clash with a standard name
        for a in r[5].split("|"):
            if a and a.upper() not in m:
                m[a.upper()] = r[3]
    return m


# ---------------------------------------------------------------- Kemmeren 2014
def kemmeren():
    f = RAW / "kemmeren2014/deleteome_all_mutants_ex_wt_var_controls.txt"
    head = pd.read_csv(f, sep="\t", nrows=2, header=None, low_memory=False)
    names, types = head.iloc[0].tolist(), head.iloc[1].tolist()
    body = pd.read_csv(f, sep="\t", skiprows=2, header=None, low_memory=False)
    transcripts = body[1].astype(str).tolist()
    s2o = sym2orf()
    cols_of, order = {}, []
    for j in range(3, len(names)):
        if names[j] not in cols_of:
            cols_of[names[j]] = {}
            order.append(names[j])
        cols_of[names[j]][types[j]] = j
    m_cols, p_cols, a_cols, mutants, orfs, seen = [], [], [], [], [], set()
    for exp in order:
        c = cols_of[exp]
        if "-del" not in exp:
            continue                       # three control experiments (mating type, medium, ploidy)
        orf = s2o.get(exp.split("-del")[0].upper(), "")
        if not orf or orf in seen:         # unmapped, or profiled in both mating types: keep the first
            continue
        seen.add(orf)
        m_cols.append(c["M"]); p_cols.append(c["p_value"]); a_cols.append(c["A"])
        mutants.append(exp); orfs.append(orf)
    M = body[m_cols].to_numpy(dtype=np.float32)
    P = body[p_cols].to_numpy(dtype=np.float32)
    A = np.nanmedian(body[a_cols].to_numpy(dtype=np.float32), axis=1)
    t = pd.Series(transcripts)
    if t.duplicated().any():               # duplicate reporters for one ORF: average
        Mdf = pd.DataFrame(M).groupby(t.values).mean()
        Pdf = pd.DataFrame(P).groupby(t.values).min()
        Adf = pd.Series(A).groupby(t.values).mean()
        transcripts, M, P = Mdf.index.tolist(), Mdf.to_numpy(np.float32), Pdf.loc[Mdf.index].to_numpy(np.float32)
        A = Adf.loc[Mdf.index].to_numpy(np.float32)
    np.savez_compressed(PROCESSED / "kemmeren2014.npz", M=M, P=P, A=A, transcripts=np.array(transcripts),
                        mutants=np.array(orfs), experiment=np.array(mutants))
    print("kemmeren2014:", M.shape)


# ---------------------------------------------------------------- Costanzo 2016
def costanzo():
    z = zipfile.ZipFile(RAW / "costanzo2016/DataFileS1_pairwise.zip")
    name = next(n for n in z.namelist() if n.endswith("/SGA_NxN.txt"))
    cols = ["Query Strain ID", "Array Strain ID", "Arraytype/Temp", "Genetic interaction score (ε)", "P-value"]
    parts = []
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, sep="\t", usecols=cols, chunksize=2_000_000):
            ch = ch[ch["Arraytype/Temp"] == "DMA30"]
            parts.append(pd.DataFrame({"q": ch["Query Strain ID"].str.split("_").str[0].values,
                                       "a": ch["Array Strain ID"].str.split("_").str[0].values,
                                       "eps": ch["Genetic interaction score (ε)"].astype(np.float32).values,
                                       "p": ch["P-value"].astype(np.float32).values}))
    df = pd.concat(parts, ignore_index=True)
    df = df[df.q != df.a]
    g1 = np.where(df.q < df.a, df.q, df.a)
    g2 = np.where(df.q < df.a, df.a, df.q)
    df = df.assign(g1=g1, g2=g2).groupby(["g1", "g2"], as_index=False).agg(eps=("eps", "mean"), p=("p", "min"))
    genes = np.array(sorted(set(df.g1) | set(df.g2)))
    idx = {g: i for i, g in enumerate(genes)}
    np.savez_compressed(PROCESSED / "costanzo2016_nxn.npz", genes=genes, i=df.g1.map(idx).to_numpy(np.int32),
                        j=df.g2.map(idx).to_numpy(np.int32), eps=df.eps.to_numpy(np.float32), p=df.p.to_numpy(np.float32))
    print("costanzo2016_nxn:", len(df), "pairs")


# ---------------------------------------------------------------- Replogle 2022
SCREENS = {"K562": "K562_gwps_normalized_bulk_01.h5ad",          # genome-wide, day 8 (replicate)
           "K562ess": "K562_essential_normalized_bulk_01.h5ad",  # essential genes, day 6
           "RPE1": "rpe1_normalized_bulk_01.h5ad"}               # essential genes, day 7


def _read(screen):
    import anndata as ad
    a = ad.read_h5ad(RAW / "replogle2022" / SCREENS[screen])
    parts = a.obs.index.to_series().str.split("_", expand=True)
    obs = a.obs.copy()
    obs["target"], obs["target_ensg"] = parts[1].values, parts[3].values
    return np.asarray(a.X, dtype=np.float32), obs, a.var.copy()


def replogle():
    ids, sym = None, {}
    for s in SCREENS:                      # readout genes measured in all three screens
        _, _, var = _read(s)
        ids = set(var.index) if ids is None else ids & set(var.index)
        sym.update(dict(zip(var.index, var["gene_name"])))
    ids = sorted(ids)
    for s in SCREENS:
        X, obs, var = _read(s)
        X = X[:, pd.Index(var.index).get_indexer(ids)]
        bad = ~np.isfinite(X)
        X = np.where(bad, 0.0, X).astype(np.float32)
        ctrl = obs["target"].eq("non-targeting").values
        p = obs[~ctrl].copy()
        p["row"] = np.flatnonzero(~ctrl)
        p["kd"] = p["fold_expr"].fillna(np.inf)  # remaining target expression: smaller = stronger knockdown
        p = (p.sort_values(["target", "kd"], kind="mergesort").drop_duplicates("target", keep="first")
              .sort_values("target", kind="mergesort"))
        np.savez_compressed(PROCESSED / f"replogle_{s}.npz", Y=X[p["row"].values], ctrl=X[ctrl],
                            perts=p["target"].to_numpy(str), pert_ensg=p["target_ensg"].to_numpy(str),
                            genes=np.array(ids), gene_symbols=np.array([sym[i] for i in ids]),
                            n_cells=p["num_cells_filtered"].to_numpy(float), fold_expr=p["fold_expr"].to_numpy(float),
                            energy_p=p["energy_test_p_value"].to_numpy(float),
                            ad_counts=p["anderson_darling_counts"].to_numpy(float),
                            frac_nonfinite_gene=bad.mean(0).astype(np.float32))
        print(f"replogle_{s}:", len(p), "knockdowns x", len(ids), "genes")


# ---------------------------------------------------------------- DepMap 24Q4
def depmap(n=64):
    ge = pd.read_csv(RAW / "depmap/CRISPRGeneEffect.csv", index_col=0)
    ge.columns = [c.split(" (")[0] for c in ge.columns]
    ge = ge.loc[:, ~ge.columns.duplicated()]
    ge = ge.loc[:, ge.notna().mean(0) >= 0.8]          # genes scored in >= 80% of lines
    M = ge.to_numpy(dtype=np.float64)
    M = np.where(np.isnan(M), np.nanmean(M, axis=0), M)
    G = M.T
    G = G - G.mean(axis=1, keepdims=True)
    sd = G.std(axis=1, keepdims=True)
    G = G / np.where(sd == 0, 1.0, sd)
    G = G - G.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(G, full_matrices=False)
    np.savez_compressed(PROCESSED / "depmap.npz", genes=ge.columns.to_numpy(str),
                        emb=(U[:, :n] * S[:n]).astype(np.float32))
    print("depmap:", ge.shape[1], "genes")


# ---------------------------------------------------------------- Worm Perturb-Seq inputs
def worm():
    import gzip
    W = RAW / "worm"; (W / "met").mkdir(exist_ok=True)
    z = zipfile.ZipFile(W / "MetabolicLibrary.zip")
    for m in ("1_QC_dataCleaning/outputs/readCounts_full_dataset.csv", "input_data/otherTbls/WBIDtbl.txt",
              "input_data/otherTbls/WB_GO_FULL/c_elegans.PRJNA13758.WS289.gene_association.wb"):
        with z.open("MetabolicLibrary_no_bulk/" + m) as src, open(W / "met" / m.split("/")[-1], "wb") as dst:
            while b := src.read(1 << 20): dst.write(b)
    with gzip.open(W / "c_elegans.WS283.annotations.gff3.gz", "rt") as f, open(W / "ws283_genes_operons.gff3", "w") as out:
        for line in f:
            t = line.split("\t")
            if len(t) > 8 and ((t[1] == "WormBase" and t[2] == "gene") or (t[1] == "operon" and t[2] == "operon")):
                out.write(line)
    print("worm inputs extracted")


if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    kemmeren(); costanzo(); replogle(); depmap(); worm()
