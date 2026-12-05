# Follow-up questions on the reciprocity datasets (2026-12-04)

Each script is in `explore/` and writes `results/explore_q*.json`. Numbers are means of per-perturbation
Pearson r unless stated; "10 axes" = ten shared axes removed, as in the paper.

## Q1. Is reciprocity confined to strong perturbations? (`q1_effect_size.py`) — No.

Perturbations binned into fifths by genes changed beyond noise (Fig. S1c rules), and for CRISPRi by knockdown
strength (Replogle fold_expr).

| | weakest fifth, 10 axes | strongest fifth, 10 axes | random | Spearman(size, recip − random) |
|---|---|---|---|---|
| yeast (by genes changed) | +0.029 | +0.043 | ≈ 0 | +0.01 |
| K562 | +0.003 | +0.066 | ≈ 0 | +0.18 |
| RPE1 | +0.023 | +0.033 | ≈ 0 | +0.03 |
| worm | +0.027 | +0.057 | ≈ 0.01 | +0.08 |

- Yeast deletions that change 0–1 transcripts still show reciprocity (+0.029 at 10 axes; +0.23 raw).
- Knockdown strength does not matter (Spearman −0.04 in K562, −0.03 in RPE1).
- Exception: the weakest fifth of K562 knockdowns show none (+0.003).
- Without axis removal, strong perturbations score higher in human and worm, but so does the random
  predictor (the shared axes).

## Q2. Is worm reciprocity a developmental-stage shift? (`q2_worm_development.py`) — Reciprocity no; direction partly yes.

Three stage axes (yolk: vit-1..6; cuticle/molting: 39 collagens; germline: 36 genes) carry 25% of the
variance of worm profiles.

- **Reciprocity barely changes:** 0.087 → 0.078 with the stage axes removed (random 0.009).
- **Direction changes.** Agreement with the uncorrected test is r = 0.69.
  - Fatty-acid synthesis/elongation survives (median +0.72 → +0.45; pod-2 +1.8, elo-2 +2.4).
  - These shifts do not survive: respiratory chain +0.47 → −0.09; aminoacyl-tRNA synthetases −0.22 → +0.18;
    SAM/one-carbon −0.58 → −0.09 (pmt-2 −3.3 → −0.1).
- **Already applied:** the worm direction paragraph is corrected, the Methods describe the stage control,
  and the SAM class is dropped from Fig. 3a.

## Q3. Can reciprocity predict knockdowns never made in the training screen? (`q3_unperturbed.py`) — Essentially no.

- **Setup:** train on all K562 essential-screen knockdowns. Predict the 4,967 genes that screen measured but
  did not perturb, and score against their K562 genome-wide knockdowns.
- **Unperturbed genes:** +0.003 at 10 axes (random 0.000); +0.017 raw (random −0.023). Strong genome-wide
  knockdowns (≥ 500 genes changed) are no better (+0.005).
- **Positive control:** essential-screen genes, own column left out, scored on the same genome-wide screen:
  +0.023 at 10 axes (random 0.001), +0.121 raw. So the transfer between screens works.
- **Not just coverage:** at matched similarity to training rows, unperturbed genes still score far lower
  (top similarity bin +0.008, against +0.029–0.052 for essential genes).
- **Best predicted:** ER and mitochondrial genes (SEL1L 0.30, TMED10, CALR, PDIA6, MRPS/MRPL).
- **Reading:** a gene's row predicts its own knockdown when losing that gene perturbs its programme, as for
  essential genes. Being co-regulated with the programme is not enough.
- **Implication for the paper:** this is a limit on the general claim, and the paper should state it.

## Q4. Paralog compensation (`q4_paralogs.py`; Ensembl Compara paralogues) — Yes in human and yeast proteins; artefacts in two readouts.

Each perturbed gene's closest measured paralog outside its locus. The paralog's shift in that
perturbation is compared with its shift in 20 strength-matched other perturbations.

| | close paralogs (≥ 60% identity): mean specific shift | > +1 SD | < −1 SD |
|---|---|---|---|
| K562 | +0.72 SD (n = 100) | 29% | 15% |
| RPE1 | +0.52 (121) | 25% | 16% |
| yeast proteins | **+0.89** (213) | 38% | 8% |
| yeast transcripts | +0.02 (76) | 21% | 22% |
| worm | **−1.77** (69) | 7% | 48% |

- **Human:** ACTB→ACTG1 (+25 SD), TUBB→TUBB4B, EIF1→EIF1B, DDX5→DDX17. (HSPA8→HSPA1A and the proteasome
  pairs are stress and feedback responses rather than paralog-specific.)
- **Yeast:** compensation appears in proteins, not in transcripts. This agrees with protein-level paralog
  buffering reported in the literature.
- **Worm:** close paralogs fall, almost certainly because feeding RNAi also silences near-identical paralogs.
  Yeast transcripts' "down" half may be microarray cross-hybridisation.
- **Caveat for worm masks:** they include operons and neighbours but not close paralogs. The effect on
  reciprocity is at most one gene per profile.

## Q5. Transcripts against proteins for the same complexes (`q5_transcript_protein.py`) — Transcriptional compensation mostly does not reach protein.

- **Deletion level:** 256 (deletion, complex) pairs are measured in both readouts. The rest of the complex
  rises in transcripts (+0.29 SD) but not in proteins (−0.01; Wilcoxon p = 1e-5); Spearman between the two
  readouts is +0.37.
- **Complex level:** only 16 complexes were tested in both readouts, and they agree poorly (same sign 31%).
  - LSM1-7: transcripts +1.06, proteins −0.72, as expected if unpaired subunits are degraded.
  - The 26S proteasome is the exception, rising in both (+1.37 transcripts, +2.75 proteins).

## Q6. Is the direction conserved across species? (`q6_q7_direction_conservation.py`) — Not in general.

- **Across species,** one-to-one orthologues perturbed in both readouts (about 80–120 per pair) give
  Spearman −0.06 to +0.08. Among strong shifts, the sign agrees only 43–62% of the time (chance is 50%).
- **Agreeing cases are mostly the proteasome:** PSMA4/PRE9, PSMD4/RPN10, plus a few in the worm (EPRS/ears-1,
  POLR1B/rpoa-2).
- **Within human,** K562 against RPE1 on the same genes: Spearman +0.30, with 72% the same sign among strong
  shifts. So the direction depends on the cell, not only on the gene.

## Q7. Where do K562 and RPE1 differ? — Ribosome biogenesis and centrosome in RPE1; ribosomal proteins in K562; tracks p53.

- **Co-loss only in RPE1 (220 genes):** ribosome biogenesis (UTP20, TSR1, DKC1, WDR12, NOP14, NOL9) and
  centrosome/γ-tubulin (TUBG1, HAUS1/4/8, TUBGCP3/4, PLK4).
- **Co-loss only in K562 (27 genes):** cytoplasmic ribosomal proteins (RPS19, RPS27, RPS12, RPL5, RPL11 and
  others), EEF2, MYC.
- **p53:** RPE1 knockdowns induce p53 targets far more than K562 knockdowns do (mean score +0.40 against
  +0.03). The line difference in direction tracks the RPE1 p53 induction (Spearman −0.26).
- **Consistent with nucleolar stress → p53 → arrest in RPE1 (p53 intact) but not K562 (p53 lost).** In K562,
  ribosomal-protein loss instead co-lowers the ribosome module.

## Q8. Which way does influence run between two perturbed genes? (`q8_asymmetry.py`) — Pairwise effects are one-way.

- **Mutual strong pairs** (|z| > 3 both ways) are no more common than chance: yeast 93 against 94 expected,
  RPE1 461 against 506, worm 48 against 35. K562 is the exception (766 against 314).
- **The two directions are uncorrelated** (Spearman −0.12 to +0.03).
- **Sources** are ribosome-biogenesis and spliceosome genes (WDR3, AATF, RIOK1/2, PRPF6, SNRNP200).
- **Sinks** are generic responders:
  - human: ribosomal proteins, PTMA, TPT1, EEF1A1, histones, tubulins;
  - yeast: stress genes;
  - worm: β-oxidation genes.
- **Reading:** reciprocity is a programme-level relation (rows predict columns through shared programmes),
  not mutual regulation between gene pairs.
- **Caveat:** that 90–94% of one-way pairs fit a single source-to-sink order is partly circular. The order is
  built from the same pairs.

## Q9. Dose response — Not answerable with these data.

- **Setup:** Replogle targets with two guide sets (alternative promoters; 159 / 38 / 60 targets) were
  compared.
- **Result:** the two guide sets' profiles of the same target are no more alike than different targets, even
  when both knock down strongly.
- **Why:** the second guide sets mostly come from 50–70 cells, and their changed-gene counts sit at the
  non-targeting noise level.
- **What would answer it:** a dedicated titration, such as the CRISPRi dosage series of Jost et al. 2020.

## What this changes in the manuscript

- **Applied:** worm direction corrected for developmental stage (Q2); SAM class dropped from Fig. 3a.
- **Candidates to add:**
  - Q1 as a robustness sentence: reciprocity holds at every effect size.
  - Q3 as a stated limit: it does not extend to genes outside the perturbed (essential) set.
  - Q4–Q5 as a short section: paralog compensation at protein level, with artefacts flagged; transcriptional
    compensation absorbed at protein level.
  - Q7 as an explanation of the K562/RPE1 differences (p53).
  - Q8 in the Discussion: reciprocity is not pairwise feedback.
