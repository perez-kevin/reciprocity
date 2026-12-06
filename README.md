# Reciprocity in perturbation atlases

Code and results for Perez K., *A gene's responses predict the effect of its own loss, from yeast to
human* (preprint).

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

The drug analyses (Fig. S4) need a further ~24 GB, most of it the LINCS level-5 matrix:
`python3 prepare/fetch.py --drugs`, then `python3 prepare/prepare_drugs.py`. One input, the Mitchell et
al. 2023 supplementary tables, is served by PMC only after a browser check and must be downloaded by
hand (the URL is in `prepare/MANIFEST_drugs.json`). Tahoe-100M is read remotely, 5 µM rows only.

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
| `composition.py` | cell-cycle composition control (Fig. S3) | `composition_*.json` |
| `shared_axes.py` | shared axes and their GO enrichment (Fig. 1d) | `shared_axes.json` |
| `leak_check.py` | neighbour-leak control | `leak_check.json` |
| `lincs_kd.py` | reciprocity, hairpin replicate ceiling and effect size in LINCS L1000 shRNA knockdowns (Results, supplementary note); input from `prepare/prepare_lincs_kd.py` after `fetch.py --drugs` | `lincs_kd.json` |
| `drugs/*.py` | drugs: reciprocity, target-knockdown connectivity and target direction in LINCS, sci-Plex, Tahoe-100M and HCT116 proteomes (Fig. S4); inputs from `fetch.py --drugs` and `prepare/prepare_drugs.py` | `drugs_*.json` |
| `qc_own_effect.py` | each perturbation's effect on its own target (Fig. S1a,b) | `qc_own_effect.json` |
| `effect_size.py` | genes changed per perturbation against control noise (Fig. S1c) | `effect_size.json` |
| `explore/q*.py` | follow-up analyses (Fig. S2; worm stage control; details in `explore/FINDINGS.md`) | `explore_q*.json` |
| `benchmark.py` | six prediction models by coherence tertile (Fig. 4) | `benchmark_*.json` |
| `make_figures.py` | all figures | `figures/` |

`results/` holds the outputs used for the manuscript, with the console logs (`*_log.txt`).

## License

Code: MIT. The input data keep the licences of their sources (see `prepare/MANIFEST.json`).
