#!/usr/bin/env bash
# Create the Python environment(s).
#   scripts/setup.sh                 main env (.venv) from the exact lock file
#   scripts/setup.sh --loose         main env from unpinned top-level requirements
#   scripts/setup.sh --molsimplify   also the isolated RAC-probe env (.venv-molsimplify, Python 3.12 recommended)
# PYTHON=python3.12 scripts/setup.sh to choose the interpreter (results were produced with 3.13).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
REQ=config/requirements-lock.txt
WITH_MS=0
for a in "$@"; do
  case "$a" in
    --loose) REQ=config/requirements.txt ;;
    --molsimplify) WITH_MS=1 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
# One resolve for everything: chemprop's compiled extension is linked against a specific
# RDKit build, and installing packages one at a time can leave RDKit broken.
.venv/bin/pip install -r "$REQ"
.venv/bin/python -I -c "from rdkit import Chem; import chemprop, skfp, lightgbm, electrum; assert Chem.MolFromSmiles('[NH3]->[Pt+2](<-[NH3])(<-[Cl-])<-[Cl-]'); print('main env OK')"
if [ "$WITH_MS" = 1 ]; then
  MSPY="${MS_PYTHON:-python3.12}"
  "$MSPY" -m venv .venv-molsimplify
  .venv-molsimplify/bin/pip install --upgrade pip
  .venv-molsimplify/bin/pip install -r config/requirements-molsimplify.txt
  .venv-molsimplify/bin/python -I -c "from molSimplify.Informatics import autocorrelation; print('molSimplify env OK')"
fi
