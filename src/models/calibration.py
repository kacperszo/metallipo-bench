"""Series-calibration methods for Experiment D (provisional definitions; design doc unavailable).

All methods correct a base model's prediction for the non-anchor rows of one article (series),
given k anchors from the same article whose labels are revealed:
  offset      y_hat + mean(anchor residual)
  eb          y_hat + w * mean(anchor residual), w = k tau2 / (k tau2 + sigma2); tau2/sigma2 are
              one-way random-effects moment estimates from training-fold inner-OOF residuals
  delta       y_hat + g(features), g a fixed small LightGBM trained on anchor draws simulated in
              training-fold articles (inner-OOF residuals); features describe anchor residuals and
              the structural similarity of the row to its anchors
  res_knn     y_hat + similarity-weighted mean of anchor residuals (ligand Tanimoto); falls back
              to the plain mean when every similarity is 0
GNN fine-tuning (the fifth method of the design) needs a GPU budget and is not implemented here.
"""
import numpy as np


def tanimoto(A, B):
    """Binary Tanimoto between rows of A (n x d) and B (m x d), boolean arrays."""
    A, B = A.astype(np.float32), B.astype(np.float32)
    inter = A @ B.T
    union = A.sum(1)[:, None] + B.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def variance_components(resid, groups):
    """One-way random-effects ANOVA moment estimators (tau2 between, sigma2 within)."""
    import pandas as pd
    d = pd.DataFrame({"r": resid, "g": groups}).dropna()
    g = d.groupby("g")["r"]
    n_i, means = g.size(), g.mean()
    d = d[d.g.isin(n_i[n_i >= 2].index)]
    g = d.groupby("g")["r"]
    n_i, means = g.size(), g.mean()
    N, a = n_i.sum(), len(n_i)
    ssw = ((d["r"] - d["g"].map(means)) ** 2).sum()
    msw = ssw / (N - a)
    grand = d["r"].mean()
    msb = (n_i * (means - grand) ** 2).sum() / (a - 1)
    n0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    tau2 = max((msb - msw) / n0, 0.0)
    return float(tau2), float(msw)


def delta_features(k, anchor_resid, sim_to_anchors, yhat_row, yhat_anchors):
    """Features for the delta model; sim_to_anchors: (n_rows x k)."""
    m = anchor_resid.mean()
    sd = anchor_resid.std() if k > 1 else 0.0
    w = sim_to_anchors
    wsum = w.sum(1)
    wmean = np.where(wsum > 0, (w * anchor_resid[None, :]).sum(1) / np.maximum(wsum, 1e-9), m)
    nearest = anchor_resid[np.argmax(w, axis=1)]
    return np.column_stack([
        np.full(len(yhat_row), k), np.full(len(yhat_row), m), np.full(len(yhat_row), sd), wmean,
        nearest, w.max(1), w.mean(1), yhat_row - yhat_anchors.mean()])


class DeltaModel:
    def __init__(self, params, seed):
        self.params, self.seed = params, seed

    def fit(self, X, y):
        from lightgbm import LGBMRegressor
        self.m_ = LGBMRegressor(**self.params, random_state=self.seed, n_jobs=1, verbose=-1).fit(X, y)
        return self

    def predict(self, X):
        return self.m_.predict(X)


def simulate_delta_training(resid, yhat, fps, groups, ks, n_draws, rng):
    """Anchor draws inside training articles -> (features, target residual) pairs."""
    X, y = [], []
    idx_by_group = {}
    for i, g in enumerate(groups):
        idx_by_group.setdefault(g, []).append(i)
    for g, idx in idx_by_group.items():
        idx = np.array(idx)
        idx = idx[~np.isnan(resid[idx])]
        for k in ks:
            if len(idx) < k + 1:
                continue
            for _ in range(n_draws):
                perm = rng.permutation(idx)
                a, rest = perm[:k], perm[k:]
                sim = tanimoto(fps[rest], fps[a])
                X.append(delta_features(k, resid[a], sim, yhat[rest], yhat[a]))
                y.append(resid[rest])
    return np.vstack(X), np.concatenate(y)


def train_delta_model(resid, yhat, fps, groups, ks, n_draws, params, seed):
    """Delta model from anchor draws simulated in training-fold articles (inner-OOF residuals)."""
    rng = np.random.default_rng(seed)
    X, y = simulate_delta_training(resid, yhat, fps, groups, ks, n_draws, rng)
    return DeltaModel(params, seed).fit(X, y)


def calibrate(method, k, yhat_rest, yhat_anchor, y_anchor, sim, eb_w=None, delta=None):
    r = y_anchor - yhat_anchor
    if method == "none":
        return yhat_rest
    if method == "offset":
        return yhat_rest + r.mean()
    if method == "eb":
        return yhat_rest + eb_w * r.mean()
    if method == "res_knn":
        wsum = sim.sum(1)
        corr = np.where(wsum > 0, (sim * r[None, :]).sum(1) / np.maximum(wsum, 1e-9), r.mean())
        return yhat_rest + corr
    if method == "delta":
        return yhat_rest + delta.predict(delta_features(k, r, sim, yhat_rest, yhat_anchor))
    raise ValueError(method)
