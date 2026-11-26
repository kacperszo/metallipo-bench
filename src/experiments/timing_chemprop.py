"""Compute-budget probe (stage-0 decision D13): wall time of Chemprop D-MPNN training on one
S1 fold on this CPU machine. Measures time only; no predictions are made or reported.

Usage: python -I src/experiments/timing_chemprop.py [epochs]
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.splits import iter_folds, load_clean, load_config  # noqa: E402
from src.models.chemprop_mpnn import ChempropMPNN  # noqa: E402


def main(epochs=5):
    base, _ = load_config()
    df = load_clean(base).set_index("record_id", drop=False)
    r, f, tr, te = next(iter(iter_folds("S1")))
    train = df.loc[tr]
    results = {}
    for feat in ("v2", "v1"):
        model = ChempropMPNN(atom_featurizer=feat, epochs=epochs, seed=base["seeds"]["global"])
        t = time.time()
        model.fit(train, None, train["y"].to_numpy())
        sec = time.time() - t
        results[model.name] = {"n_train": len(train), "epochs": epochs,
                               "fit_s_incl_featurize": round(sec, 1),
                               "s_per_epoch": round(sec / epochs, 2)}
        print(model.name, results[model.name], flush=True)
    out = ROOT / "results" / "tables" / "timing_chemprop.json"
    out.write_text(json.dumps({"torch": torch.__version__, "threads": torch.get_num_threads(),
                               "device": "cpu", "fold": f"S1 repeat {r} fold {f}", **results},
                              indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
