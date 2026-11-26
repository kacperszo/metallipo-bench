#!/usr/bin/env bash
# Stages 2-3 on CPU (no GNNs): features -> S1 sweep -> cell selection -> Experiment C -> Experiment D.
# Requires scripts/run_all.sh to have run (cleaned data, splits, baselines).
#   REPEATS="0 1 2 3 4"  S1 sweep repeats (default: all 5; repeat 0 alone is ~3 h on 4 cores)
#   REPEATS_C="0"        repeats for S0/S2 in Experiment C (S3/S4/S5 have one)
#   WORKERS=4            parallel tasks; every task is checkpointed, so a rerun resumes
#   PROFILE=full         full = benchmark protocol (8 trials x 3 inner folds; use on the cluster)
#                        quick = exploration (4 trials x 2 inner folds, SVR only on <= 300 features)
#   RAC_VALIDATE=1       check src/repr/rac.py against molSimplify (needs scripts/setup.sh --molsimplify)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
W="${WORKERS:-4}"
P="${PROFILE:-full}"
step() { echo; echo "== $*"; }

step "features (stateless caches)"
"$PY" -I src/repr/featurize.py
"$PY" -I -c "import pandas as pd; d=pd.read_parquet('data/processed/metallipo_clean.parquet').drop_duplicates('smiles_complex'); open('data/features/unique_complexes.smi','w').write('\n'.join(d.smiles_complex))"
if [ "${RAC_VALIDATE:-0}" = 1 ]; then
  step "RAC reference (molSimplify) and validation"
  .venv-molsimplify/bin/python -I src/repr/rac_reference.py dump data/features/unique_complexes.smi data/features/rac_molsimplify_reference.csv
  "$PY" -I src/experiments/validate_rac.py
else
  "$PY" -I -c "
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from src.repr.rac import rac_vector, column_names
s=[l.strip() for l in open('data/features/unique_complexes.smi') if l.strip()]
d=pd.DataFrame(np.vstack([rac_vector(x) for x in s]), columns=column_names()); d.insert(0,'smiles_complex',s)
d.to_parquet('data/features/rac.parquet', index=False); print('rac:', d.shape)"
fi

step "stage 2: S1 sweep, repeats ${REPEATS:-0 1 2 3 4}"
"$PY" -I src/experiments/sweep.py --scheme S1 --repeats ${REPEATS:-0 1 2 3 4} --profile "$P" --workers "$W" | grep -v "skipped" | tail -3
"$PY" -I src/eval/make_tables.py > /dev/null
step "stage 3: select cells"
"$PY" -I src/experiments/select_cells.py "$P"

step "Experiment C: selected cells on S0, S2 (repeats ${REPEATS_C:-0}), S3, S4, S5"
for S in S0 S2; do "$PY" -I src/experiments/sweep.py --scheme $S --selected --repeats ${REPEATS_C:-0} --profile "$P" --workers "$W" | tail -1; done
for S in S3 S4 S5; do "$PY" -I src/experiments/sweep.py --scheme $S --selected --repeats 0 --profile "$P" --workers "$W" | tail -1; done

step "Experiment D: series calibration on the selected cells"
"$PY" -I -c "import yaml; print(' '.join(repr(c) for c in yaml.safe_load(open('config/selected.yaml'))['cells']))"
"$PY" -I -c "import yaml,subprocess,sys; c=yaml.safe_load(open('config/selected.yaml'))['cells']; sys.exit(subprocess.call([sys.argv[1],'-I','src/experiments/exp_d.py',*c]))" "$PY"

step "tables and figures"
"$PY" -I src/eval/make_tables.py > /dev/null && echo "results/tables/summary.md, results/figures/"
step "tests"
"$PY" -m pytest -q tests
