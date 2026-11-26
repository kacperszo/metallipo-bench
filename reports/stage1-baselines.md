# Stage 1: infrastructure and baselines (gate report)

Date: 2026-11-25. Status: **stopped at gate.** Stage 2 has not started.

All stage-0 recommendations were accepted (D1–D13). Every number below is regenerated from stored per-row predictions by `src/eval/make_tables.py`. Its output is in `results/tables/`, and the auto-generated digest is `results/tables/summary.md`.

## 0. Still open from stage 0: the design documents (D0)

I still don't have `metallipo-benchmark.md` / `metallipo-experiments.md`. Two schemes therefore use **provisional definitions**, marked `provisional: true` in `config/splits.yaml` and in every results table:

- **S0 (random):** 10-fold, grouped by `smiles_complex`. A purely row-level split would put the same complex, measured in several articles or under several conditions, on both sides of a fold.
- **S4 (time):** train on articles published ≤ 2023, test on 2024–2026. This mirrors the authors' `time_split.py`.

S1, S2, S3 and S5 follow decisions D6–D8. The three scopes follow the prompt's description of §5. If the design document defines S0/S4 differently, only `config/splits.yaml` changes; no evaluation code does.

## 1. What was built

| Component | Location | Notes |
|---|---|---|
| Cleaning pipeline | `src/data/clean.py` → `data/processed/` | `metallipo_clean.parquet` holds every raw row plus `included` / `exclusion_reason`, conditions, flags and group keys |
| Exclusion log | `data/processed/exclusion_log.csv` | broken down by reason × metal / nuclearity / charge / label |
| Parse-failure table (deliverable) | `data/processed/parse_failures.csv`, `parse_failure_reasons.csv` | 4 pipelines × metal / nuclearity / charge |
| Splits S0–S5 | `src/data/splits.py` → `data/splits/*.parquet`, `manifest.json` (sha256 per file) | train/test membership per (repeat, fold), long format |
| Representation API | `src/repr/base.py` | `defined_mask` / `fit_transform` / `transform` |
| Model API | `src/models/base.py` | `fit` / `predict`, NaN where undefined, explicit `is_oracle` |
| Baselines B0–B3 | `src/models/baselines.py`, driver `src/experiments/run_baselines.py` | raw predictions in `results/predictions/baselines__S*.parquet` |
| Chemprop wrapper | `src/models/chemprop_mpnn.py` | `v1` / `v2` atom featurizer (D11); used only for timing so far |
| Evaluation layer | `src/eval/` | metrics, three scopes, grouped statistics (cluster bootstrap, Friedman, Wilcoxon + Holm), noise-floor labels |
| Tests | `tests/` | 36 tests, all pass (§6) |

## 2. Cleaning

| | rows |
|---|---|
| raw | 5,158 |
| **included** | **5,079** |
| excluded: censored `>` / `<` / approximate `~` (D9) | 41 / 36 / 2 |

- Excluded rows by metal: Ru 46, Fe 15, Co 4, Cu 4, Ir 3, Zn 2, Au, Rh, Mn, Co–Ru, Fe–Ru 1 each. By label: 52 logP, 27 logD.
- **Censoring is not uniform across nuclearity:** 6.6% of homo-multinuclear rows are excluded, against 1.0% of mononuclear and 2.0% of heterometallic. Dropping bounds therefore slightly under-represents poorly soluble multinuclear complexes, which is worth stating in any multinuclear claim.

Other cleaning facts:

- **Pooled logP/logD (D4):** conditions are kept as explicit columns: `pH_value` + `pH_reported`, `buffer_class`, `medium_class`, `halide_type`, halide concentration, cosolvent, and charge.
- **Measured-species flags (D10):** attached as metadata; no row is dropped for them. Included rows flagged: aquation-prone 839, charged without counterion 103, cosolvent 467.
- **Ligands:** the curated `smiles_ligands` where given; otherwise derived by deleting metal atoms from `smiles_complex` (549 multinuclear rows). I validated the derivation on rows that have both:
  - Mononuclear: 4,566 / 4,602 identical. In the mismatches I inspected, the only difference is the E/Z label of imines next to the removed metal, which is irrelevant for 2D representations.
  - **Heterometallic: 0 / 7 identical.** Curators keep ferrocenyl Fe *inside* the ligand, but deletion breaks it into Cp rings. This affects the *ligand-only* view (B3, ligand fingerprints) of the 92 heterometallic rows without curated ligands. The complex-level views are unaffected.
- **Group keys:**
  - `compound_key` (S0): 4,645 groups.
  - `article_component` (S1): 1,021 groups, the largest 431 rows (the cisplatin family).
  - `scaffold_key` (S2): 1,036 groups. The largest are bipyridine 238, phenanthroline 219 and benzene 180; the acyclic-only group has 176 rows.

## 3. Splits

| Scheme | Definition | Folds | Test rows / fold | Train rows / fold |
|---|---|---|---|---|
| S0 *(provisional)* | compound-grouped 10-fold | 5 repeats × 10 | 507–510 | 4,569–4,572 |
| S1 | article components (D6), 10-fold | 5 × 10 | 502–528 | 4,551–4,577 |
| S2 | largest-ligand Murcko (D7), 10-fold | 5 × 10 | 493–560 | 4,519–4,586 |
| S3 | LOMO, 18 metals with ≥ 20 single-metal rows (D8) | 18 | 23 (V) – 1,689 (Ru) | 2,717 (Ru) – 5,056 |
| S4 *(provisional)* | time: ≤ 2023 → 2024–26 | 1 | 1,335 (333 articles) | 3,744 |
| S5 | LOGO, 8 periodic groups with ≥ 20 rows (D8) | 8 | 23 (group 5) – 2,024 (group 8) | 2,427 – 5,056 |

How the grouped folds are built: groups are shuffled by seed, large groups are placed first, and each group goes to the currently smallest fold.

In S3 and S5 the training fold drops every row containing the held-out unit, including heterometallic rows, **and** every article component that has a test row. That is the authors' rule, extended from articles to components. The pooled LOMO/LOGO row counts (4,950 / 5,007) match the authors' exactly.

**S4 caveat:** 48 of the 1,335 test rows (3.6%) are complexes already measured before 2024. A time split allows this by design; it is a diagnostic, not leakage.

## 4. Baselines

### 4.1 Definitions

| | Method | Learned from |
|---|---|---|
| B0 | training-fold mean | training fold |
| B1 | training-fold mean per `metal` string; unseen metal → training mean. Also the scope-full fallback for every method. | training fold |
| B2 | **oracle:** mean of the *other* measurements in the same article (leave-one-out). Undefined for single-row articles. | **test labels, by design** (`is_oracle = True`) |
| B3 | y ≈ a + b · Crippen logP of the neutralised ligand set | training fold |

### 4.2 MAE, scope-full

Cells show MAE with a 95% cluster-bootstrap CI over the statistical unit (5,000 draws), then the across-fold SD. For S0–S2 the MAE is the mean over 5 repeats.

| | S0 random* | S1 articles | S2 scaffolds | S3 LOMO | S4 time* | S5 LOGO |
|---|---|---|---|---|---|---|
| unit (n) | compound (4,645) | component (1,021) | scaffold (1,036) | metal (18) | component (301) | group (8) |
| B0 global mean | 0.988 [0.956, 1.026] ± 0.057 | 0.992 [0.933, 1.047] ± 0.088 | 0.991 [0.931, 1.053] ± 0.102 | 0.999 [0.913, 1.075] ± 0.236 | 0.958 [0.889, 1.029] | 0.998 [0.952, 1.091] ± 0.218 |
| B1 per-metal mean | 0.942 [0.913, 0.975] ± 0.050 | 0.963 [0.908, 1.016] ± 0.082 | 0.954 [0.897, 1.012] ± 0.095 | 0.999 (= B0) | 0.936 [0.860, 1.009] | 0.998 (= B0) |
| **B2 article-mean oracle** | **0.605** [0.575, 0.644] | **0.605** [0.538, 0.673] | **0.605** [0.558, 0.656] | **0.605** [0.533, 0.656] | **0.595** [0.511, 0.682] | **0.603** [0.538, 0.665] |
| B3 ligand Crippen, calibrated | 0.929 [0.901, 0.962] ± 0.048 | 0.939 [0.876, 1.014] ± 0.109 | 0.932 [0.876, 0.987] ± 0.091 | 0.959 [0.852, 1.029] ± 0.215 | 0.899 [0.826, 0.976] | 0.967 [0.900, 1.045] ± 0.169 |

\* provisional scheme.

- Under scope-full, B2's 121 single-article rows per repeat are filled with B1. On B2's own scope (4,958 rows) it is **0.599**.
- Scope-own and scope-common tables are in `results/tables/summary.md`. B0, B1 and B3 are defined on every row, so their own = full. The common scope (rows that B2 also defines) shifts them by ≤ 0.008.

**Noise floor:** 0.56 published; 0.565 [0.448, 0.688] re-estimated; ≈ 0.40 implied for a perfect model (D5). **Every baseline cell is above the noise floor.** B2 is the closest: 0.60 against 0.56, and their CIs overlap.

**Check against the authors' published baselines.** This validates the cleaning, the splits and the metrics independently:

| | authors (SMILES / DOI / LOMO / LOGO) | here (S0 / S1 / S3 / S5) |
|---|---|---|
| per-metal mean | 0.942 / 0.965 / 1.004 / 1.003 | 0.942 / 0.963 / 0.999 / 0.998 |
| Crippen, calibrated | 0.930 / 0.942 / 0.962 / 0.969 | 0.929 / 0.939 / 0.959 / 0.967 |

The authors' SMILES split groups by ligand set and mine by complex, and their DOI folds differ from my S1 folds. Agreement to within 0.005 is therefore the expected level.

### 4.3 What the B2 oracle says about series calibration

- **Knowing an article's level exactly, with no structure model at all, gives MAE ≈ 0.60 on every split.** This is the within-article scatter around the article mean. Because B2 never uses the training fold, it is split-invariant by construction; the small differences across splits are row-subset effects.
- The gap from B1 (0.94–1.00) to B2 (0.60) is **0.35–0.40 log units, all of it attributable to article/series level.** Paired ΔMAE B1 − B2 on scope-common is 0.346 (S0) to 0.404 (S5), and every CI excludes 0.
- That is the share of error that "series calibration" can remove. To get *below* 0.60, a method has to explain within-series variation from structure. The authors' published anchored LightGBM (0.51 with 3 anchors) does that, so B2 is **the ceiling of calibration alone, not a lower bound for calibrated models**. For Experiment D this means:
  - anchor-offset methods should be compared with B2 at k = all, not only with each other;
  - "below 0.56" requires a structure model that beats the article mean within series.

### 4.4 Paired comparisons (scope-common, grouped; `pairwise.csv`)

Group counts per scheme: S0 4,526 compounds; S1 902 components; S2 979 scaffolds; S3 18 metals; S4 259 components; S5 8 groups.

- **B1 vs B0:** per-metal identity is worth 0.047 [0.035, 0.059] on S0 and 0.029 [0.010, 0.046] on S1, so metal identity alone carries little.
- **B3 vs B1:** the ligand Crippen gain is small:

  | scheme | ΔMAE [95% CI] | Wilcoxon p (Holm) |
  |---|---|---|
  | S0 | 0.014 [0.001, 0.026] | 0.001 |
  | S1 | 0.025 [−0.015, 0.058] | 0.050 |
  | S2 | 0.023 [0.002, 0.046] | 0.38 |
  | S3 | 0.042 [−0.004, 0.100] | 0.047 |
  | S4 | 0.038 [−0.005, 0.081] | 0.071 |

  On S1 the bootstrap CI includes 0 while the Holm-adjusted Wilcoxon p is 0.050. Per D5, ΔMAE is judged by the CI, so this is **not** a resolved difference on S1.
- **Friedman** (4 methods, scope-common) rejects equality on every scheme, driven by B2. All p ≤ 0.001; for S5, with 8 groups, p = 0.0009.

### 4.5 Per held-out metal and group (`per_unit.csv`, scope-full)

| LOMO metal | n test (articles) | B1 | B3 | B2 oracle |
|---|---|---|---|---|
| Ru | 1,689 (349) | 0.995 | 1.029 | 0.625 |
| Pt | 742 (127) | 1.066 | 0.930 | 0.752 |
| Ir | 732 (194) | 1.041 | 0.939 | 0.558 |
| Cu | 349 (98) | 1.076 | 1.016 | 0.474 |
| Au | 347 (66) | 0.830 | 0.803 | 0.604 |
| Fe | 206 (38) | 0.621 | 0.554 | 0.548 |
| Tc | 182 (61) | **1.542** | 1.507 | 0.669 |
| Rh | 120 (30) | 0.881 | 0.766 | 0.568 |
| Re | 110 (32) | 0.896 | 0.925 | 0.513 |
| Os | 88 (21) | 1.226 | 1.160 | 0.700 |
| Ag | 87 (24) | 0.682 | 0.594 | 0.399 |
| Co | 83 (28) | 0.988 | 0.955 | 0.397 |
| Pd | 53 (23) | 0.834 | 0.815 | 0.464 |
| Ni | 41 (16) | 0.830 | 0.801 | 0.480 |
| Ga | 39 (10) | 0.856 | 0.879 | 0.632 |
| Zn | 32 (16) | 0.902 | 0.804 | 0.595 |
| Mn | 27 (13) | 1.192 | 1.066 | 0.722 | **small cell** |
| V | 23 (6) | 0.525 | 0.758 | 0.206 | **small cell** |

- **Tc is the hardest metal for every baseline** (B1 1.54). It is 57% logD and mostly radiotracer measurements, so its values sit far from the global mean.
- **V (n = 23, 6 articles) looks easy only because it is small.** It is flagged, not hidden.
- LOGO per group, with CIs, is in `per_unit.csv`. Group 5 is V again (small cell).

## 5. Is any split leaking, or any target degenerate?

**No split shows the signs.** The checks:

1. No trivial baseline approaches the noise floor. B0, B1 and B3 range from 0.90 to 1.00, all R² ≤ 0.094.
2. **B0 ≈ the mean absolute deviation of y around its mean** (about 0.99) on every split, as expected when train and test are drawn from one distribution.
   - The exception is S4: B0 = 0.958 and B3 = 0.899. The 2024–26 test values are shifted *up* (mean 0.59 vs 0.32 in training) but are *less dispersed* (mean absolute deviation 0.91 vs 1.01), and the narrower spread dominates. That is a real distribution shift, not leakage. Train and test articles and years are disjoint (asserted).
3. **B1 = B0 exactly on S3/S5.** This is correct by construction (an unseen metal falls back to the global mean) and confirms that no held-out metal reaches training.
4. B2 is the same on all splits. It doesn't use training data, so any split-dependence would indicate a bug.
5. The leakage tests (§6) have a negative control: run against S0, which by design does not group articles, the same overlap check finds 15,583 straddling article components across the 50 folds. The assertion can therefore fail when leakage exists.

## 6. Tests (`tests/`, 36 passed, 5 s)

| File | Asserts |
|---|---|
| `test_splits.py` | zero group overlap in every fold of S0/S1/S2 on the scheme's key; each row tested once per repeat; S1 also shares no DOI and no complex; S3/S5 have no training row containing the held-out unit and no shared article component, with ≥ 20 test rows; S4 has disjoint years and DOIs; every serialised split is rebuilt byte-identically from config and seed; the grouped-k-fold helper keeps groups intact, is balanced and is seed-deterministic |
| `test_metrics.py` | MAE/RMSE/R²/Spearman equal sklearn/scipy and hand values; Spearman is NaN (not 0) for constant predictions; the cluster bootstrap is row-weighted; the paired Δ has correct sign and magnitude; Holm matches reference values; noise-floor labels |
| `test_scopes.py` | common ⊆ own for each method; full covers every row; full = own where defined and = the same-fold B1 where not |
| `test_baselines.py` | corrupting test labels leaves B0/B1/B3 predictions unchanged (fold-local); B1 falls back to the global mean for unseen metals; B2 is exactly leave-one-out within the article and flagged as an oracle |
| `test_reproducibility.py` | re-running the baselines reproduces the stored predictions exactly (S1, S3) |
| `test_no_fit_outside_models.py` | `.fit(` appears only in `src/models` / `src/repr`. It caught my first GNN timing script, which called `trainer.fit` directly; that is now behind the model API. |

## 7. Compute budget for stage 2 (D13): decision needed

Measured on this machine (4 CPU cores, no GPU): Chemprop D-MPNN, defaults, one S1 training fold of 4,569 complexes, **9–11 s per epoch** for either featurizer, across two runs (`results/tables/timing_chemprop.json`).

At 50 epochs, one fit takes ≈ 8 min. Per GNN cell (one representation × one GNN):

| Protocol (applied identically to every model family) | Wall time per GNN cell |
|---|---|
| A. Rule-literal: 5 repeats × 10 folds; 10 trials × inner 3-fold GroupKFold | ≈ 147 h |
| B. 1 repeat × 10 folds; 10 trials × inner 3-fold | ≈ 29 h |
| C. 5 × 10; 5 trials × one inner grouped hold-out (20% of training groups) | ≈ 35 h |
| **D. 1 × 10; 5 trials × one inner grouped hold-out** | **≈ 7 h** |
| E. 5 × 10; fixed a-priori hyperparameters (no tuning) for every family | ≈ 7 h |

Tree models and fingerprints cost seconds per fit under any option.

**My recommendation:**
- Use the same **5-trial random search with one inner grouped hold-out** for *all* families, so the trial budget is identical.
- Run cheap families at 5 repeats × 10 folds and GNN cells at 1 repeat × 10 folds.
- Compute the critical-difference diagram and headline contrasts over the 10 folds of repeat 0, which every cell shares.
- Extend the 3–4 stage-3 finalists to 5 repeats.

This needs your explicit approval, because a single inner hold-out is weaker than the inner `GroupKFold` that rule 2 names. Two other things matter here:

- **The cloud container is reclaimed after inactivity.** Multi-hour runs should checkpoint per fold, which I will build in. A GPU environment would change these numbers by roughly an order of magnitude.
- The number of GNN cells depends on the R list in the design document (D0).

## 8. Decisions I need before stage 2

1. **The design documents (D0).** I need the R1–R16 and M lists for the stage-2 factorial, confirmation or replacement of the provisional S0 and S4, and the §6 ablations. Without them, stage 2 would be my own invention of the grid, and I won't do that silently.
2. **The compute protocol in §7.** I recommend D for GNNs plus the matching budget for the other families.
3. **Heterometallic ligand-only views.** For the 92 heterometallic rows without curated ligands, either accept "metals removed" (ferrocene → Cp) or derive ligands that keep ferrocenyl Fe the way the curators do. *Recommend:* keep ferrocenyl Fe, by deleting only the bonds to the metal centre(s) that are not part of an η⁵-sandwich unit, and validate on the 7 curated heterometallic rows.

## Reproduce

```
.venv/bin/python -I src/data/clean.py
.venv/bin/python -I src/data/splits.py
.venv/bin/python -I src/experiments/run_baselines.py
.venv/bin/python -I src/eval/make_tables.py
.venv/bin/python -m pytest -q tests
.venv/bin/python -I src/experiments/timing_chemprop.py 5
```

Seeds are in `config/base.yaml`; split definitions and statistical units in `config/splits.yaml`. The environment is locked in `config/requirements-lock.txt` (RDKit 2026.03.5, scikit-fingerprints 2.1.0, torch 2.15.0, Chemprop 2.3.1, LightGBM 4.7.0), and the versions are also recorded per run in `results/predictions/baselines__run.json`.
