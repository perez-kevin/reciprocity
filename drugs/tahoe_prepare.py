"""Tahoe-100M pseudobulk differential expression (tahoebio/Tahoe-100M on Hugging Face, config
pseudobulk_differential_expression; DESeq2, drug vs DMSO per cell line, plate and dose).

Reads only the needed columns, and only the 5 µM rows, of the shards that hold the chosen cell lines
(shard index from the first and last row groups' footer statistics; shards are sorted by cell line). Writes one matrix of DESeq2 Wald statistics per line.

    python3 -I drugs/tahoe_prepare.py   -> data/processed/tahoe_5uM.npz
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fsspec, numpy as np, pandas as pd, pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent.parent
LINES = ["A549", "HT-29", "HepG2/C3A", "PANC-1", "NCI-H460", "SK-MEL-2"]
URL = ("https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/metadata/"
       "pseudobulk_differential_expression/train-%05d-of-01026.parquet")
COLS = ["gene_name", "log2FoldChange", "stat", "drug", "concentration", "Cell_Name_Vevo", "n_cells_trt"]
fs = fsspec.filesystem("https")


def stats(i):
    with fs.open(URL % i, block_size=4 * 2**20) as fh:
        md = pq.ParquetFile(fh).metadata
        names = [md.schema.column(j).name for j in range(md.num_columns)]
        out = {}
        for c in ("Cell_Name_Vevo", "concentration"):
            j = names.index(c); v = set()
            for rg in (0, md.num_row_groups - 1):
                st = md.row_group(rg).column(j).statistics; v.update([st.min, st.max])
            out[c] = sorted(map(str, v))
        return i, out


idx_file = HERE / "data/raw/tahoe/shard_index.json"
if not idx_file.exists():
    with ThreadPoolExecutor(8) as ex: json.dump(dict(ex.map(stats, range(1026))), open(idx_file, "w"))
index = json.load(open(idx_file))
todo = [int(k) for k, v in index.items() if set(v["Cell_Name_Vevo"]) & set(LINES)]   # row groups pruned on read
print(f"{len(todo)} shards hold {LINES}")


def read(i):
    """One shard -> {line: (stat DataFrame genes x drugs, lfc DataFrame, n_cells Series)}, 5 µM only."""
    for _ in range(4):
        try:
            with fs.open(URL % i, block_size=16 * 2**20) as fh:
                d = pq.read_table(fh, columns=COLS, filters=[("concentration", "==", 5.0),
                                                             ("Cell_Name_Vevo", "in", LINES)]).to_pandas()
            break
        except Exception as e:
            err = e
    else:
        raise err
    res = {}
    for line, x in d.groupby("Cell_Name_Vevo"):
        res[line] = (x.pivot_table(index="gene_name", columns="drug", values="stat", aggfunc="mean").astype(np.float32),
                     x.pivot_table(index="gene_name", columns="drug", values="log2FoldChange", aggfunc="mean").astype(np.float32),
                     x.groupby("drug")["n_cells_trt"].first())
    print(f"  shard {i}: {len(d):,} rows", flush=True)
    return res


parts = {l: [] for l in LINES}
with ThreadPoolExecutor(4) as ex:
    for res in ex.map(read, todo):
        for l, v in res.items(): parts[l].append(v)
out = {}
for line in LINES:
    S = pd.concat([v[0] for v in parts[line]], axis=1); L = pd.concat([v[1] for v in parts[line]], axis=1)
    n = pd.concat([v[2] for v in parts[line]])
    S = S.T.groupby(level=0).mean().T; L = L.T.groupby(level=0).mean().T.reindex_like(S)   # drug on two plates: mean
    n = n.groupby(level=0).sum().reindex(S.columns)
    k = line.replace("/", "_").replace(" ", "_").replace("-", "_")
    out[f"{k}__stat"] = S.values.astype(np.float32); out[f"{k}__lfc"] = L.values.astype(np.float32)
    out[f"{k}__genes"] = S.index.values.astype(str); out[f"{k}__drugs"] = S.columns.values.astype(str)
    out[f"{k}__ncells"] = n.values.astype(float)
    print(f"  {line}: {S.shape[0]:,} genes x {S.shape[1]} drugs")
np.savez_compressed(HERE / "data/processed/tahoe_5uM.npz", lines=np.array(LINES), **out)
