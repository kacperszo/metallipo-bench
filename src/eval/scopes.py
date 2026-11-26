"""The three scopes (rule 4).

scope-own    rows the method itself defines
scope-common rows defined by every method in the comparison set (per scheme/repeat/fold/record)
scope-full   all rows; undefined predictions replaced by the per-metal-mean fallback (B1)
             fitted on the same training fold
"""
import numpy as np
import pandas as pd

FALLBACK = "B1_per_metal_mean"
KEY = ["scheme", "repeat", "fold", "record_id"]


def with_scopes(pred, methods=None, exclude_from_common=()):
    """Return long frame with a `scope` column and `y_hat` (prediction used in that scope).
    `exclude_from_common`: methods that do not restrict the common set (e.g. the B2 oracle,
    whose coverage depends on article size, not on representation)."""
    methods = list(methods or pred["method"].unique())
    pred = pred[pred["method"].isin(methods)]
    fb = pred[pred["method"].eq(FALLBACK)].set_index(KEY)["y_pred"]
    restricting = [m for m in methods if m not in exclude_from_common]
    common = (pred[pred["method"].isin(restricting)].groupby(KEY)["defined"]
              .agg(["all", "count"]))
    common = common[(common["all"]) & (common["count"] == len(restricting))].index

    own = pred[pred["defined"]].assign(scope="own", y_hat=lambda d: d["y_pred"])
    idx = pred.set_index(KEY).index
    com = pred[idx.isin(common) & pred["defined"].to_numpy()].assign(
        scope="common", y_hat=lambda d: d["y_pred"])
    full = pred.copy()
    fill = fb.reindex(full.set_index(KEY).index).to_numpy()
    full["y_hat"] = np.where(full["defined"], full["y_pred"], fill)
    full["scope"] = "full"
    full["imputed"] = ~full["defined"]
    out = pd.concat([own, com, full], ignore_index=True)
    out["imputed"] = out["imputed"].fillna(False).astype(bool)
    return out
