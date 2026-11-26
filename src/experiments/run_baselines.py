"""Run baselines B0-B3 on every serialised split; write raw per-row predictions.

Output: results/predictions/baselines__<scheme>.parquet with columns
  scheme, repeat, fold, method, record_id, y_true, y_pred, defined, fallback_used
and results/predictions/baselines__run.json (versions, split hashes, timings).
Usage: python -I src/experiments/run_baselines.py [S0 S1 ...]
"""
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.splits import iter_folds, load_clean, load_config, sha256  # noqa: E402
from src.models.baselines import (ArticleMeanOracle, CrippenCalibrated,  # noqa: E402
                                  GlobalMean, PerMetalMean)
from src.repr.base import NoFeatures  # noqa: E402
from src.repr.ligand_crippen import LigandCrippen  # noqa: E402


def methods(full_df):
    """(representation, predictor factory) pairs. A new baseline is one more line here."""
    return [(NoFeatures(), GlobalMean),
            (NoFeatures(), PerMetalMean),
            (NoFeatures(), lambda: ArticleMeanOracle(full_df)),
            (LigandCrippen(), CrippenCalibrated)]


def run_fold(df, train_ids, test_ids, full_df, scheme, repeat, fold):
    tr = df.loc[train_ids]
    te = df.loc[test_ids]
    rows = []
    for rep, make in methods(full_df):
        model = make()
        Xtr = rep.fit_transform(tr)
        Xte = rep.transform(te)
        model.fit(tr, Xtr, tr["y"].to_numpy())
        pred = model.predict(te, Xte)
        defined = rep.defined_mask(te) & ~np.isnan(pred)
        fb = model.fallback_used(te) if hasattr(model, "fallback_used") else np.zeros(len(te), bool)
        rows.append(pd.DataFrame({
            "scheme": scheme, "repeat": repeat, "fold": fold, "method": model.name,
            "record_id": te.index.to_numpy(), "y_true": te["y"].to_numpy(),
            "y_pred": np.where(defined, pred, np.nan), "defined": defined, "fallback_used": fb}))
    return rows


def run_scheme(scheme, df=None):
    df = load_clean() if df is None else df
    full = df.copy()
    indexed = df.set_index("record_id", drop=False)
    parts = []
    for r, f, train_ids, test_ids in iter_folds(scheme):
        parts += run_fold(indexed, train_ids, test_ids, full, scheme, r, f)
    return pd.concat(parts, ignore_index=True)


def main(schemes):
    base, splits = load_config()
    df = load_clean(base)
    out = ROOT / base["paths"]["predictions"]
    out.mkdir(parents=True, exist_ok=True)
    meta = {"python": platform.python_version(),
            "versions": {p: version(p) for p in ["rdkit", "scikit-fingerprints", "torch", "chemprop",
                                          "lightgbm", "numpy", "pandas", "scikit-learn", "scipy"]},
            "seeds": base["seeds"], "schemes": {}}
    for s in schemes:
        t = time.time()
        pred = run_scheme(s, df)
        path = out / f"baselines__{s}.parquet"
        pred.to_parquet(path, index=False)
        meta["schemes"][s] = {"split_sha256": sha256(ROOT / base["paths"]["splits"] / f"{s}.parquet"),
                              "predictions_sha256": sha256(path), "n_prediction_rows": len(pred),
                              "seconds": round(time.time() - t, 1)}
        print(s, meta["schemes"][s])
    (out / "baselines__run.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(load_config()[1]["schemes"]))
