"""Point metrics. Inputs are 1-D arrays without NaN (callers select the scope first)."""
import numpy as np
from scipy.stats import spearmanr


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def spearman(y, p):
    if len(y) < 3 or np.ptp(p) == 0 or np.ptp(y) == 0:
        return float("nan")  # undefined for constant predictions (e.g. B0 within one fold)
    return float(spearmanr(y, p).statistic)


def all_metrics(y, p):
    return {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p), "Spearman": spearman(y, p)}
