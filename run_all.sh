#!/bin/sh
# Reproduce every result and figure, in dependency order (run prepare/fetch.py and prepare/prepare.py first).
# Several steps take tens of minutes on a laptop; the benchmark takes a few hours in total.
set -e
cd "$(dirname "$0")"
P="python3 -I"
$P yeast_deleteome.py
for w in replogle_K562ess replogle_RPE1; do $P human_perturbseq.py $w; done
$P yeast_proteome.py
$P worm_prepare.py
$P worm_wps.py
$P ceiling_k562.py
for w in yeast replogle_K562ess replogle_RPE1; do $P direction.py $w; $P enrichment.py $w; done
$P enrichment.py worm
$P direction.py worm
for w in replogle_K562ess replogle_RPE1; do $P composition.py $w; done
$P example.py
$P complexes.py
$P complexes.py worm
$P qc_own_effect.py
$P effect_size.py
$P pairs.py
$P shared_axes.py
$P leak_check.py
for w in replogle_K562ess replogle_RPE1 yeast yeast_proteome worm; do $P benchmark.py $w; done
for w in replogle_K562ess yeast worm; do $P benchmark.py $w shuffled; done
# drug analyses (Fig. S4): need fetch.py --drugs and prepare/prepare_drugs.py; results/ already holds their output
if [ -f data/processed/lincs.npz ] && [ -f data/processed/sciplex.npz ]; then
  [ -f data/processed/tahoe_5uM.npz ] || $P drugs/tahoe_prepare.py
  for s in lincs_pilot drug_screens_pilot mitchell_proteome_pilot feedback_panel target_connectivity; do $P drugs/$s.py; done
fi
# LINCS shRNA knockdowns (supplementary note): need prepare/prepare_lincs_kd.py
[ -f data/processed/lincs_kd.npz ] && $P lincs_kd.py
$P make_figures.py
$P graphical_abstract.py
