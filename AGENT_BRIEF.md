# Brief for the agent running metallipo-bench on the cluster

You are taking over the **execution** of a benchmark that was designed and built in another Claude Code session (the "design session"). Your job is to run it at full scale, check that it behaves as expected, and report back so that the user and the design session can agree on the next step. **You run and report; you do not redesign.** When a decision is needed, stop and ask (see "When to stop").

## Context in one paragraph

The benchmark predicts experimental logP/logD of **metal complexes** (MetalLipoDB: 5,158 measurements, 23 metals, 1,192 articles). It compares molecular representations (organic fingerprints and descriptors vs metal-aware ones: RACs, ELECTRUM, metal descriptors) and model families (ridge, SVR, RF, LightGBM) under six splits (S0 random, S1 unseen articles, S2 unseen scaffolds, S3 leave-one-metal-out, S4 time, S5 leave-one-periodic-group-out), then studies series calibration with k anchor measurements (Experiment D).

Read these, in this order, before running anything:
1. `README.md`: layout and commands.
2. `reports/stage0-data.md` and `reports/stage1-baselines.md`: the data facts and the decisions (D0–D13) already taken.
3. `reports/stage2-sweep.md`, `reports/stage3-expC.md`, `reports/stage3-expD.md`: results of a **quick exploratory pass**. Your full run is meant to confirm or overturn them.
4. `config/splits.yaml`, `config/models.yaml`: the protocol. S0 and S4 are marked `provisional`.

## Non-negotiable rules (inherited; violating any one invalidates the benchmark)

- **No leakage.** All tuning uses inner grouped CV on training groups only. Anything learned from data is fitted inside the training fold; `tests/test_no_fit_outside_models.py` enforces this. Never call `.fit` outside `src/models` or `src/repr`.
- **Do not change splits, seeds, search spaces or the representation and model lists** without asking. Splits must be byte-identical to the reference hashes below.
- **Never fabricate or extrapolate a number.** If something fails, times out or will not install, report it as a failure with the exact error. An empty cell is fine; a plausible invented value is not.
- **Every reported metric states its split, scope (own / common / full), n, and its relation to the noise floor (0.56).** Tables come only from `src/eval/make_tables.py` reading stored predictions.

## What to run

```bash
git pull                       # main; contains this brief
scripts/setup.sh               # .venv from config/requirements-lock.txt, in one pip resolve
scripts/run_all.sh             # data fetch (MD5-checked) -> stage 0 -> cleaning -> features -> splits -> baselines -> tables -> tests
```

**Checkpoint 1: verify before going further.** Every item must hold:

| Check | Expected |
|---|---|
| tests | `53 passed` |
| `data/raw/MetalLipoDB.csv` MD5 | `1e059644c5e16c42fe9b60cb293b9d55` |
| split sha256 prefixes (`data/splits/manifest.json`) | S0 `a52b4e778cb1bde8`, S1 `a5381fec29462d5d`, S2 `13653ed353a65445`, S3 `ae9a9809313513c0`, S4 `3e8b3e7d26b1ce5c`, S5 `1274eb8ee37f5dc4` |
| baselines, MAE scope-full (`results/tables/metrics_summary.csv`) | B1 per-metal mean: S0 0.942, S1 0.963, S2 0.954, S3 0.999, S4 0.936, S5 0.998. B3 ligand Crippen: S0 0.929, S1 0.939, S2 0.932, S3 0.959, S4 0.899, S5 0.966. B2 oracle: 0.605 (S4 0.594, S5 0.603). |

If a split hash or a baseline differs, **stop and report**. The usual cause is a different RDKit version (the lock pins 2026.3.5); canonical SMILES then differ, and so do the groups.

Then the full protocol (the default profile `full`: 8 trials × 3 inner folds, SVR on every representation):

```bash
REPEATS="0 1 2 3 4" WORKERS=<number of cores> scripts/run_stage2_3.sh
```

Practicalities:
- Each task is single-threaded, so set `WORKERS` to the core count. Run inside `tmux`/`screen`, or as a batch job.
- Every (cell, repeat, fold) is checkpointed under `results/predictions/sweep/`. **Re-running the same command resumes**; never delete checkpoints to "restart clean" unless asked.
- Cost reference, measured on 4 cores: SVR on 2,048-bit fingerprints is about 6 min per task (single core) and dominates. The S1 grid is about 3–4 h per repeat on 4 cores, so 5 repeats are roughly 60–80 core-hours. Experiment C and D add a few core-hours.
- The script re-selects the stage-3 cells from **your** S1 results (`src/experiments/select_cells.py`; the criterion is in its docstring). Do not hand-pick.
- Log each phase's wall time.

**Checkpoint 2: sanity of the full run.**
- `results/logs` and console output contain no `Traceback`.
- `select_cells.py` printed its table and `config/selected.yaml` was rewritten with `profile: full`.
- `results/figures/` contains `cd_S1`, `mae_grid_S*`, `expC_degradation`, `expD_*`.
- Ridge on fingerprints: the alpha range was widened to 1e6 after the quick pass. Check the chosen alphas in `results/predictions/sweep/S1/*ridge*/*.json`. If they still pile up at the bound, report it; do not widen it yourself.

## What NOT to do without agreement

- Do not implement GNN cells, Experiment E (organic pretraining) or the §6 ablations, even if a GPU is available. These need design decisions; describe what the hardware allows and ask.
- Do not change `.gitignore`, the split definitions or the cleaning rules.
- Do not push to `main`.

## How to report back (so the design session can pick it up)

1. Create a branch `cluster/<YYYY-MM-DD>-full-run` from `main`.
2. Write `reports/cluster-run.md` with:
   - **environment**: CPU model and cores, GPU if any, Python, and the versions of RDKit, scikit-fingerprints, torch, chemprop and LightGBM (`results/predictions/baselines__run.json` lists them);
   - **commands run**, wall time per phase, and how many tasks were resumed after interruptions;
   - **Checkpoint 1 and 2 results**, item by item: pass or fail, with values;
   - **headline numbers vs the quick pass:**
     - S1 top-5 cells with MAE and 95% CI (scope-common);
     - the three contrasts (best organic vs metal-aware vs hybrid) from `results/tables/contrasts.csv`;
     - the selected cells;
     - Experiment C degradation table;
     - Experiment D: Δ-learning vs offset at k = 1, 2, 3, 5, and which methods have a CI upper bound below 0.56.

     Say plainly where the full run **agrees** with the quick pass and where it **differs**.
   - **open questions or anomalies**, each with the evidence.
3. Commit the report plus the small outputs. `/results` is git-ignored, so use `git add -f`:
   - `results/tables/*.csv`, `results/tables/summary.md`
   - `results/figures/*.png`
   - `config/selected.yaml`, `data/splits/manifest.json`
   - `results/predictions/*.json`
   - the logs

   **Do not commit predictions parquet files, data or environments.**
4. Push the branch and tell the user its name. The user will relay it to the design session, which will fetch the branch and continue from there.

## When to stop and ask instead of improvising

- any Checkpoint 1 item fails;
- a dependency will not install from the lock (report the exact error and the nearest alternative; do not loosen versions silently);
- a test fails;
- a phase fails repeatedly at the same task;
- a result looks too good: any S1–S5 MAE ≤ 0.40 (the implied perfect-model floor) almost certainly means leakage;
- anything requires changing code beyond a trivial environment fix. If you do make a trivial fix, put it in its own commit on your branch and explain it in the report.
