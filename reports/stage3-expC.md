# Stage 3, Experiment C: the selected methods under all six splits (quick profile)

Date: 2026-11-26. **Exploratory:** quick profile, one repeat. The same code runs the full protocol (`scripts/run_stage2_3.sh`, default `PROFILE=full`). Tables: `results/tables/metrics_summary.csv`, `pairwise.csv`, `contrasts.csv`, `per_unit.csv`. Figure: `results/figures/expC_degradation.png`.

## Methods

These are the four stage-2 cells chosen by the pre-stated criterion (`config/selected.yaml`):
- ligand RDKit descriptors · LightGBM
- ligand RDKit descriptors · RF
- ligand ECFP4 + metal descriptors · LightGBM
- ELECTRUM · LightGBM

Each one is re-tuned inside every outer fold of every split with the same quick protocol (4 trials, inner grouped 2-fold).

Statistical units: compound (S0), article component (S1, S4), scaffold (S2), held-out metal (S3, n = 18) and held-out periodic group (S5, n = 8). S0 and S4 use provisional definitions.

## Degradation curve

![degradation](../results/figures/expC_degradation.png)

MAE, scope-full; the 95% cluster-bootstrap CI is in `metrics_summary.csv`:

| | S0 random* | S2 scaffolds | S1 articles | S4 time* | S5 LOGO | S3 LOMO |
|---|---|---|---|---|---|---|
| rdkit2d_ligands · LightGBM | 0.495 | **0.661** | **0.734** | 0.776 | 0.894 | **0.828** |
| rdkit2d_ligands · RF | 0.546 | 0.693 | 0.736 | **0.757** | 0.886 | 0.837 |
| ecfp4_ligands + metal_desc · LightGBM | **0.485** | 0.675 | 0.747 | 0.782 | **0.868** | 0.840 |
| electrum · LightGBM | 0.508 | 0.696 | 0.775 | 0.810 | 0.924 | 0.885 |
| per-metal mean (B1) | 0.942 | 0.954 | 0.963 | 0.936 | 0.998 | 0.999 |
| ligand Crippen, calibrated (B3) | 0.929 | 0.932 | 0.939 | 0.899 | 0.966 | 0.959 |
| article-mean oracle (B2) | 0.605 | 0.605 | 0.605 | 0.594 | 0.603 | 0.605 |

\* provisional split definition.

Noise floor: 0.56 published / 0.565 re-estimated; 0.40 implied for a perfect model.

## Findings

1. **Error rises steadily with distance from the training data:** about 0.49 random → 0.66–0.70 unseen scaffolds → 0.73–0.78 unseen articles → 0.76–0.81 later years → 0.83–0.92 unseen metal or periodic group. The baselines are flat (0.90–1.00) across all six splits, so all of the structural models' advantage shrinks with distance. At unseen metals it is only 0.11–0.17 below the per-metal mean.

2. **On S0 every selected cell is below the noise floor (0.485–0.546).** This is expected, not leakage:
   - S0 groups by compound, so no complex appears on both sides (asserted by the tests).
   - Other complexes from the *same article* are in training, so the model learns each lab's and series' level.
   - The 0.56 floor is an *inter-article* quantity, so it doesn't bound this split.
   - The authors' random-ligand split gives the same picture (LightGBM 0.509).

   S0 is the optimistic number a random split would report. S1 is the realistic one for a new study.

3. **The metal-aware representation never wins, including where it should help most.** ELECTRUM · LightGBM vs ligand descriptors · LightGBM, paired, scope-full, ΔMAE = ELECTRUM − rdkit2d:

   | Split | ΔMAE [95% CI] |
   |---|---|
   | S0 | +0.014 [−0.002, 0.033] (unresolved) |
   | S1 | +0.042 [0.021, 0.066] |
   | S2 | +0.036 [0.012, 0.061] |
   | S3 (unseen metal, n = 18 metals) | **+0.056 [0.029, 0.096]** |

   On S4 and S5 the organic cell that was run is the RF variant: +0.053 [0.011, 0.094] and +0.038 [0.016, 0.067]. An explicit electron-configuration vector for the metal does not help generalise to a metal never seen in training.

4. **Adding metal descriptors to ligand ECFP4 (hybrid) is on par with the best organic cell everywhere.** Best organic − hybrid is −0.025 to +0.017, every CI including 0. The hybrid is nominally best on S0 and S5, the organic cell on S1, S2, S3 and S4.

5. **Per held-out metal (S3, ligand descriptors · LightGBM vs B1):**
   - Gains are large for Os (0.77 vs 1.23), Re (0.64 vs 0.90), Rh (0.67 vs 0.88) and Ir (0.79 vs 1.04).
   - They are small for Cu (0.96 vs 1.08), Pt (0.91 vs 1.07) and Fe (0.55 vs 0.62).
   - **Tc is the worst for every method** (1.23; B1 1.54). It is 57% logD and mostly radiotracer measurements.
   - Small cells are flagged, not hidden: Mn (27 rows, 13 articles) and V (23 rows, 6 articles; B1 is already 0.53 there).
   - Per periodic group (S5): group 7 (Mn/Tc/Re) is the hardest at 1.11–1.22. Group 5 (V only) is a small cell.

## Not done here

- The full protocol (5 repeats, 8 trials × 3 inner folds).
- GNN cells (need a GPU).
- Per-block LOMO (degenerate by decision D8: p-block has 50 rows, f-block 3, s-block none; periodic group is used instead).
