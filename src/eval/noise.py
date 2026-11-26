"""Noise floor: published value, stage-0 re-estimate and the implied perfect-model MAE.
Labelling rule (stage-0 decision D5): the label applies to *absolute* MAE; differences
between methods are judged by their paired group-bootstrap CI, not against the floor."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def floors():
    cfg = yaml.safe_load(open(ROOT / "config" / "base.yaml"))
    nf = pd.read_csv(ROOT / "results" / "tables" / "stage0" / "noise_floor.csv")
    row = nf.iloc[0]
    assert row["subset"].startswith("all pairs"), "stage-0 noise floor table changed"
    d = float(row["mean_abs_diff"])
    sigma = d * np.sqrt(np.pi) / 2  # E|X-Y| = 2 sigma / sqrt(pi) for iid N(0, sigma^2)
    return {"published": float(cfg["noise_floor"]["published"]),
            "reestimated": round(d, 3),
            "reestimated_ci": (round(float(row["ci_lo"]), 3), round(float(row["ci_hi"]), 3)),
            "perfect_model": round(float(sigma * np.sqrt(2 / np.pi)), 3)}


def label(mae_value, f=None):
    f = f or floors()
    if not np.isfinite(mae_value):
        return ""
    if mae_value <= f["perfect_model"]:
        return "below perfect-model floor (implausible: check for leakage)"
    if mae_value <= f["published"]:
        return "at/below the noise floor"
    return "above the noise floor"
