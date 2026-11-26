"""Grouped statistics: the unit of analysis is the group (rule 3), never the row."""
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests


def group_abs_errors(df, group_col):
    """Per group: sum and count of absolute errors pooled over repeats, and the group MAE."""
    e = df.assign(ae=(df["y_true"] - df["y_hat"]).abs())
    g = e.groupby(group_col)["ae"].agg(["sum", "count"])
    g["mae"] = g["sum"] / g["count"]
    return g


def cluster_bootstrap_mae(g, n_boot, seed):
    """Row-weighted MAE with a percentile CI from resampling whole groups."""
    rng = np.random.default_rng(seed)
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_delta(ga, gb, n_boot, seed):
    """MAE(a) - MAE(b) on the same groups (same rows), cluster-bootstrap CI, Wilcoxon on group MAEs."""
    common = ga.index.intersection(gb.index)
    ga, gb = ga.loc[common], gb.loc[common]
    rng = np.random.default_rng(seed)
    sa, sb, n = ga["sum"].to_numpy(), gb["sum"].to_numpy(), ga["count"].to_numpy()
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    boot = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    d = ga["mae"].to_numpy() - gb["mae"].to_numpy()
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) and len(d) >= 6 else float("nan")
    return {"n_groups": len(common), "delta_mae": float((sa.sum() - sb.sum()) / n.sum()),
            "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
            "wilcoxon_p": p}


def friedman(group_tables):
    """group_tables: {method: group table}; blocks are the groups common to all methods."""
    common = None
    for g in group_tables.values():
        common = g.index if common is None else common.intersection(g.index)
    if len(group_tables) < 3 or len(common) < 3:
        return {"n_groups": len(common) if common is not None else 0, "chi2": np.nan, "p": np.nan}
    res = friedmanchisquare(*[g.loc[common, "mae"].to_numpy() for g in group_tables.values()])
    return {"n_groups": len(common), "chi2": float(res.statistic), "p": float(res.pvalue)}


def holm(pvalues):
    p = np.asarray(pvalues, float)
    ok = ~np.isnan(p)
    out = np.full(len(p), np.nan)
    if ok.any():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out
