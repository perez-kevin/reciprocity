# Reciprocity in perturbation atlases

Code and results for Perez K., *Perturbing a member moves its programme: compensation and co-loss
from yeast to human* (preprint).

In a perturbation atlas most genes appear twice: as a row (how the gene's transcript responds when
other genes are perturbed) and as a column (what perturbing the gene does to every transcript). This
repository tests whether the row predicts the column, in yeast deletion transcriptomes (Kemmeren et
al. 2014), human CRISPRi Perturb-seq in K562 and RPE1 (Replogle et al. 2022), whole-animal RNAi in
*C. elegans* (Worm Perturb-Seq, Zhang et al. 2025) and yeast deletion proteomes (Messner et al. 2023). It also contains the direction analyses on curated complexes (CORUM,
Complex Portal) and a benchmark of perturbation-prediction baselines stratified by programme coherence.

## Reproduce

```sh
pip install -r requirements.txt
python3 prepare/fetch.py      # ~5 GB of public downloads into data/raw/, checked against SHA-256
python3 prepare/prepare.py    # matrices into data/processed/
./run_all.sh                  # every analysis, then the figures
```

`prepare/MANIFEST.json` lists the URL, size and checksum of every input. GO, SGD, CORUM, Complex
Portal and UniProt serve only their current release; `fetch.py` warns if a newer release differs from
the copy used for the manuscript. `data/raw/ensembl_coords.json` (gene coordinates from the Ensembl
REST API) is included.

## Contents

| script | what it does | output |
|---|---|---|
| `yeast_deleteome.py`, `human_perturbseq.py`, `yeast_proteome.py` | the reciprocity test (Fig. 1) | `results/yeast_deleteome.json`, `human_*.json`, `yeast_proteome.json` |
| `worm_prepare.py`, `worm_wps.py` | Worm Perturb-Seq matrix (operon-aware masks); reciprocity and within-screen replicate ceiling | `worm_wps.json` |
| `ceiling_k562.py` | replicate ceiling from the K562 genome-wide screen (Fig. 2) | `ceiling_k562.json` |
| `example.py`, `pairs.py` | own-module share and pairwise row/column similarity | `example_*.json`, `pairs_*.json` |
| `direction.py`, `enrichment.py` | module direction and GO coherence (Figs. 2, 3a) | `direction_*.json`, `enrichment_*.json` |
| `complexes.py` | curated complexes against strength-matched knockdowns (Fig. 3b–e) | `complexes_*.json` |
| `composition.py` | cell-cycle composition control (Fig. S1) | `composition_*.json` |
| `shared_axes.py` | shared axes and their GO enrichment (Fig. 1e) | `shared_axes.json` |
| `leak_check.py` | neighbour-leak control | `leak_check.json` |
| `qc_own_effect.py` | each perturbation's effect on its own target (Fig. S2) | `qc_own_effect.json` |
| `effect_size.py` | genes changed per perturbation against control noise (Fig. S3) | `effect_size.json` |
| `explore/q*.py` | follow-up questions (worm stage control used in the paper; others in `explore/FINDINGS.md`) | `explore_q*.json` |
| `benchmark.py` | six prediction models by coherence tertile (Fig. 4) | `benchmark_*.json` |
| `make_figures.py` | all figures | `figures/` |

`results/` holds the outputs used for the manuscript, with the console logs (`*_log.txt`).

## License

Code: MIT. The input data keep the licences of their sources (see `prepare/MANIFEST.json`).
