# Stage 3, Experiment D: series calibration with k anchors (quick profile)

Date: 2026-11-26. **Exploratory:** base models come from the quick-profile S1 run (repeat 0). Raw per-row predictions: `results/predictions/expD/expD_S1.parquet`. Tables: `results/tables/expD_summary.csv`, `expD_vs_offset.csv`. Figures: `results/figures/expD_*.png`.

## Design

The method definitions are provisional; the design document was unavailable.

**Base models.** The four selected cells' S1 out-of-fold predictions. Every series (article) is entirely in a test fold.

**Anchors and scoring.**
- Per article, 20 random orders of its rows, shared by all bases and methods. The first k rows are anchors, with their true values revealed.
- Only rows from position k_max on are scored, so **every k is evaluated on identical rows** (the authors' scheme).

**Populations.**
- **P4:** articles with ≥ 4 rows, k ≤ 3; comparable with the published anchoring.
- **P6:** articles with ≥ 6 rows, k ≤ 5.
- 38 articles are dropped from both because ELECTRUM can't predict some of their rows (heterometallic) and all bases are compared on the same articles. That leaves **P4 = 578 articles**, against 593 in the paper, and P6 = 272.

**Methods.** No test label other than the k anchors is used anywhere.

| Method | Definition |
|---|---|
| anchor offset | ŷ + mean anchor residual |
| empirical-Bayes intercept | ŷ + w · mean anchor residual, w = kτ² / (kτ² + σ²). τ² (between-article) and σ² (within) are moment estimates from the **training fold's inner out-of-fold residuals**. Per fold: τ² ≈ 0.58–0.70, σ² ≈ 0.35–0.47. |
| Δ-learning | ŷ + g(·). g is a fixed small LightGBM (not tuned) that predicts a row's residual from anchor-residual statistics (mean, SD, similarity-weighted mean, nearest anchor's residual) and the row's ligand-Tanimoto similarity to the anchors. It is trained on anchor draws **simulated inside training-fold articles** using inner out-of-fold residuals. |
| residual kNN | ŷ + similarity-weighted mean of anchor residuals (ligand Tanimoto); identical to offset at k = 1 by construction, which is verified. |
| GNN fine-tune | **not run** (GPU) |

**Statistics.** Unit = article: one MAE per article over its scored rows and 20 draws. 95% cluster-bootstrap CI. Paired comparisons vs anchor offset at the same k (Wilcoxon over articles, Holm within base × population).

## Results: best base (ligand RDKit descriptors · LightGBM)

![expD](../results/figures/expD_rdkit2d_ligands__lgbm__quick.png)

MAE on non-anchor rows:

| P4 (578 articles) | k = 0 | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|
| no anchoring | 0.715 | | | |
| anchor offset | | 0.604 | 0.534 | 0.509 |
| empirical-Bayes intercept | | 0.558 | 0.518 | 0.500 |
| residual kNN | | 0.604 | 0.519 | 0.487 |
| **Δ-learning** | | **0.549** | **0.501** | **0.475** [0.445, 0.506] |
| article-mean oracle (B2, all other rows) | 0.586 | | | |

| P6 (272 articles) | k = 0 | k = 1 | k = 2 | k = 3 | k = 5 |
|---|---|---|---|---|---|
| no anchoring | 0.720 | | | | |
| anchor offset | | 0.625 | 0.557 | 0.532 | 0.509 |
| empirical-Bayes intercept | | 0.573 | 0.537 | 0.520 | 0.504 |
| residual kNN | | 0.625 | 0.541 | 0.509 | 0.481 |
| **Δ-learning** | | **0.565** | **0.519** | **0.492** | **0.462** [0.421, 0.506] |
| article-mean oracle (B2) | 0.603 | | | | |

**Comparison with the paper:** no anchoring 0.715 (paper 0.73); offset with 3 anchors 0.509 (paper 0.51). The anchoring baseline is reproduced.

## Answers to the two questions

**1. Does any principled method beat naive offset subtraction at equal k? Yes, at every k and for every base model.**

Δ-learning − offset, P6, best base:

| k | ΔMAE [95% CI] |
|---|---|
| 1 | −0.060 [−0.078, −0.042] |
| 2 | −0.037 [−0.052, −0.022] |
| 3 | −0.040 [−0.053, −0.026] |
| 5 | −0.047 [−0.062, −0.033] |

Holm p < 0.001 throughout. The other three bases give −0.033 to −0.069, with every CI excluding 0.

- **The empirical-Bayes intercept wins mostly at k = 1** (−0.052 [−0.068, −0.037]), where shrinking a single noisy anchor toward zero matters. Its advantage shrinks to −0.006 [−0.008, −0.003] at k = 5, as expected since w → 1.
- **Residual kNN equals offset at k = 1** and improves with k: −0.028 [−0.036, −0.022] at k = 5. Similar anchors carry more information about a row's residual than dissimilar ones.
- **Δ-learning is best at every k and offset worst at every k ≥ 2.** In between, empirical-Bayes is second at k = 1–2 and residual kNN second from k = 3 (P6 k = 5: kNN 0.481 vs empirical-Bayes 0.504).

**2. Does anything reach below 0.56?** Yes, with the CI's upper bound below 0.56:
- Δ-learning reaches it from **k = 2** (P4: 0.501 [0.470, 0.532]);
- empirical-Bayes and residual kNN from k = 2–3;
- offset only at k = 3 (P4: 0.509 [0.476, 0.543]).

This holds for all four bases (full list: `expD_summary.csv`, column `ci_hi_below_floor`). The weakest base, ELECTRUM, needs one more anchor than the others.

**How to read "below the floor" here:** 0.56 is the spread between *different* articles measuring the same complex. Anchoring removes exactly that article-level component, so going below it is the expected effect of calibration, not an inconsistency. The relevant lower bound after anchoring is within-article scatter, which is much smaller (median reported uncertainty 0.05). **Every anchored method is also below the article-mean oracle** (0.586 in P4) from k = 2 on. Structure-aware calibration with 2 anchors therefore already does better than knowing a series' exact mean level without a structure model.

## Caveats

- One repeat, quick profile, provisional method definitions. Δ-learning's model is fixed a priori, not tuned.
- Articles are the unit, but articles inside one S1 article component are not independent. The cluster run can redo the bootstrap at component level with one config change.
- 38 heterometallic-containing articles are outside this comparison (ELECTRUM's coverage). The three non-ELECTRUM bases could be evaluated on all 593 by dropping ELECTRUM from the base list.
