# metallipo-bench

Benchmark of representations and models for experimental lipophilicity (logP/logD) of metal
complexes, on MetalLipoDB (Krasnov et al., *J. Chem. Inf. Model.* 2026; data CC BY 4.0,
Zenodo 10.5281/zenodo.23084573).

Status: stages 0-1 complete; stage 2 (CPU part) and stage 3 Experiments C and D (CPU part) implemented.
Graph neural networks (stage-2 GNN cells, Experiment D GNN fine-tuning, Experiment E) are not run here.
See `reports/`.

## Run

```bash
scripts/setup.sh          # .venv from config/requirements-lock.txt (one pip resolve)
scripts/run_all.sh        # fetch data if missing, rebuild every table and prediction, run tests
```

Then, for stages 2-3 on CPU (checkpointed and resumable; the S1 grid is about 3 h per repeat on 4 cores):

```bash
REPEATS="0 1 2 3 4" scripts/run_stage2_3.sh
```

Options for `run_all.sh`: `FEASIBILITY=1` (stage-0 3D/ELECTRUM/fingerprint probe, ~10 min),
`RAC=1` (needs `scripts/setup.sh --molsimplify`), `TIMING=1` (Chemprop timing on one fold).
Data only: `scripts/fetch_data.sh`. Every downloaded file is MD5-verified, and Zenodo is tried
before the authors' GitHub commit.

## Layout

| Path | Content |
|---|---|
| `config/base.yaml` | seeds, paths, published noise floor |
| `config/splits.yaml` | S0-S5 definitions, folds/repeats, statistical unit per scheme (S0 and S4 are provisional) |
| `config/models.yaml` | model families, search spaces, identical trial budget, representation list, Experiment D settings (provisional) |
| `config/selected.yaml` | generated: the stage-2 cells carried into stage 3, with the selection criterion |
| `config/data/rac_elements.csv` | element constants for RACs (exported from molSimplify) |
| `config/requirements*.txt` | exact lock, loose top-level list, isolated molSimplify env |
| `src/data/` | loading (`load.py`), parse pipelines (`chem.py`), cleaning (`clean.py`), splits (`splits.py`) |
| `src/repr/` | representation API (`base.py`), feature caches (`featurize.py`), representations with fold-local state (`representations.py`), RACs (`rac.py`, validated against molSimplify), ligand Crippen |
| `src/models/` | model API (`base.py`), baselines B0-B3, tabular families + nested grouped tuning (`tabular.py`), series calibration (`calibration.py`), Chemprop wrapper |
| `src/eval/` | metrics, scopes (own / common / full), grouped statistics, noise floor, `make_tables.py` |
| `src/experiments/` | stage-0 drivers, `run_baselines.py`, `sweep.py` (stage 2 and Experiment C), `select_cells.py`, `exp_d.py`, `validate_rac.py`, `timing_chemprop.py` |
| `tests/` | leakage, scopes, metrics, baselines, reproducibility, and a guard that allows `.fit(` only in models and representations |
| `reports/` | stage gate reports |

Generated (not shipped; `run_all.sh` rebuilds them): `data/raw`, `data/processed`, `data/splits`,
`results/predictions` (raw per-row predictions, the single source of every table), `results/tables`.

## Conventions

- Every experiment writes raw per-row predictions. Tables come only from `src/eval/make_tables.py`.
- Each split is written to `data/splits/` with a sha256 in `manifest.json`. The tests rebuild every split from its seed and check that the result is identical.
- Every metric carries its scheme, scope, n and noise-floor label.
