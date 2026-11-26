"""Metric and statistics correctness on synthetic data."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.eval import metrics as M
from src.eval.stats import cluster_bootstrap_mae, group_abs_errors, holm, paired_delta


def test_point_metrics_match_reference():
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    p = y + rng.normal(scale=0.5, size=500)
    assert M.mae(y, p) == pytest.approx(mean_absolute_error(y, p))
    assert M.rmse(y, p) == pytest.approx(mean_squared_error(y, p) ** 0.5)
    assert M.r2(y, p) == pytest.approx(r2_score(y, p))
    assert M.spearman(y, p) == pytest.approx(spearmanr(y, p).statistic)


def test_hand_computed():
    y, p = np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0, 1.0])
    assert M.mae(y, p) == pytest.approx(1.0)
    assert M.rmse(y, p) == pytest.approx(np.sqrt(1.5))
    assert np.isnan(M.spearman(y, p))  # constant prediction: undefined, not 0


def test_cluster_bootstrap_is_row_weighted_and_brackets_point():
    d = pd.DataFrame({"g": ["a"] * 9 + ["b"], "y_true": [0.0] * 10, "y_hat": [1.0] * 9 + [11.0]})
    g = group_abs_errors(d, "g")
    point, lo, hi = cluster_bootstrap_mae(g, 2000, 0)
    assert point == pytest.approx((9 + 11) / 10)  # row-weighted, not mean of group MAEs (6.0)
    assert lo <= point <= hi


def test_paired_delta_sign_and_zero():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"g": np.repeat(np.arange(40), 5), "y_true": rng.normal(size=200)})
    a = d.assign(y_hat=d.y_true + 1.0)
    b = d.assign(y_hat=d.y_true + 0.5)
    r = paired_delta(group_abs_errors(a, "g"), group_abs_errors(b, "g"), 1000, 0)
    assert r["delta_mae"] == pytest.approx(0.5)
    assert r["ci_lo"] > 0 and r["wilcoxon_p"] < 0.01
    same = paired_delta(group_abs_errors(a, "g"), group_abs_errors(a, "g"), 200, 0)
    assert same["delta_mae"] == 0 and np.isnan(same["wilcoxon_p"])


def test_holm_reference():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert adj[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_noise_label_thresholds():
    from src.eval.noise import floors, label
    f = floors()
    assert f["reestimated"] == pytest.approx(0.565, abs=1e-3)
    assert label(0.3, f).startswith("below perfect-model")
    assert label(0.5, f) == "at/below the noise floor"
    assert label(0.7, f) == "above the noise floor"
