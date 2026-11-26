"""Choose the stage-2 cells carried into stage 3 (Experiments C and D); writes config/selected.yaml.

Criterion (stated in advance, applied mechanically):
  1. rank sweep cells by MAE on S1, scope-common, over the repeats every cell completed;
  2. take the 3 best;
  3. if a representation family (organic / metal-aware / hybrid) has no cell among them, add its best
     cell, so each family's strongest cell is carried forward; never more than 4 cells.
Usage: python -I src/experiments/select_cells.py [full|quick]
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main(profile="full", n_top=3, max_cells=4):
    S = pd.read_csv(ROOT / "results" / "tables" / "metrics_summary.csv")
    c = S[(S.scheme == "S1") & (S.scope == "common") & S.method.str.contains(r"\|", regex=True)]
    is_quick = c.method.str.endswith("|quick")
    c = c[is_quick] if profile == "quick" else c[~is_quick]
    c = c.sort_values("MAE")
    chosen = list(c.method.head(n_top))
    for fam in ["organic", "metal-aware", "hybrid"]:
        f = c[c.family == fam]
        if len(f) and not set(chosen) & set(f.method) and len(chosen) < max_cells:
            chosen.append(f.method.iloc[0])
    rows = c[c.method.isin(chosen)][["method", "family", "MAE", "MAE_ci_lo", "MAE_ci_hi", "n_rows_per_repeat"]]
    out = {"criterion": "3 best S1 scope-common MAE + best cell of any family not represented (max 4)",
           "profile": profile,
           "cells": chosen, "table": rows.round(4).to_dict(orient="records")}
    (ROOT / "config" / "selected.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
    print(rows.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full")
