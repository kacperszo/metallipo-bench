#!/usr/bin/env bash
# Rebuild everything from the raw data: stage-0 reconnaissance, cleaning, splits,
# baselines, all tables, tests. About a minute without the optional steps.
#   FEASIBILITY=1  also run the stage-0 representation feasibility probe (3D embedding of all
#                  complexes: ~10 min on 4 cores)
#   RAC=1          also run the RAC probe (needs scripts/setup.sh --molsimplify)
#   TIMING=1       also time Chemprop on one S1 fold (~2 min)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
RAW=data/raw/MetalLipoDB.csv
S0=results/tables/stage0
[ -f "$RAW" ] || scripts/fetch_data.sh
mkdir -p "$S0"
step() { echo; echo "== $*"; }

step "stage 0: reconnaissance";        "$PY" -I src/experiments/stage0_recon.py  "$RAW" "$S0" > "$S0.log" 2>&1 || { tail -20 "$S0.log"; exit 1; }
step "stage 0: grouping keys";         "$PY" -I src/experiments/stage0_groups.py "$RAW" "$S0" > /dev/null
if [ "${FEASIBILITY:-0}" = 1 ]; then
  step "stage 0: feasibility (ELECTRUM, fingerprints, 3D)"; "$PY" -I src/experiments/stage0_feasibility.py "$RAW" "$S0" > "$S0/feasibility_full.log" 2>&1
fi
if [ "${RAC:-0}" = 1 ]; then
  step "stage 0: RAC probe (isolated molSimplify env)"
  "$PY" -I -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1],dtype=str,keep_default_na=False,na_values=['']).drop_duplicates('smiles_complex'); open(sys.argv[2],'w').write('\n'.join(d.smiles_complex))" "$RAW" "$S0/unique_complexes.smi"
  .venv-molsimplify/bin/python -I src/repr/rac_probe.py "$S0/unique_complexes.smi" "$S0/feas_rac.csv" > "$S0/feas_rac.log" 2>&1
fi
step "stage 1: cleaning";               "$PY" -I src/data/clean.py
step "features (stateless caches)";     "$PY" -I src/repr/featurize.py
step "stage 1: splits S0-S5";           "$PY" -I src/data/splits.py | cut -c1-120
step "stage 1: baselines B0-B3";        "$PY" -I src/experiments/run_baselines.py | cut -c1-120
step "tables (from stored predictions)"; "$PY" -I src/eval/make_tables.py > /dev/null && echo "results/tables/summary.md"
if [ "${TIMING:-0}" = 1 ]; then
  step "Chemprop timing"; "$PY" -I src/experiments/timing_chemprop.py 5 2>&1 | grep '^chemprop'
fi
step "tests";                            "$PY" -m pytest -q tests
