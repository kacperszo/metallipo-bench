"""Baselines B0-B3. All learned state comes from the training fold only, except B2, which is
an oracle by definition (it reads other labels of the test row's own article)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.models.base import Predictor


class GlobalMean(Predictor):
    """B0: training-fold mean."""
    name = "B0_global_mean"

    def fit(self, train_df, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, df, X):
        return np.full(len(df), self.mean_)


class PerMetalMean(Predictor):
    """B1: training-fold mean of rows with the same `metal` string (heterometallic
    strings such as 'Fe-Ru' are their own key, as in the authors' baseline); metals
    absent from training fall back to the training-fold global mean. Also the
    scope-full fallback for every other method."""
    name = "B1_per_metal_mean"

    def fit(self, train_df, X, y):
        self.means_ = pd.Series(y, index=train_df.index).groupby(train_df["metal"].to_numpy()).mean()
        self.global_ = float(np.mean(y))
        return self

    def predict(self, df, X):
        return df["metal"].map(self.means_).fillna(self.global_).to_numpy(dtype=float)

    def fallback_used(self, df):
        return ~df["metal"].isin(self.means_.index).to_numpy()


class ArticleMeanOracle(Predictor):
    """B2 (oracle): mean of the *other* included measurements of the same article.
    Reads test labels by design: it is the ceiling of what knowing an article's level
    (series calibration with all other members as anchors, no structure model) can reach.
    Undefined for rows that are alone in their article."""
    name = "B2_article_mean_oracle"
    is_oracle = True

    def __init__(self, full_df):
        g = full_df.groupby("doi")["y"]
        s, n = g.transform("sum"), g.transform("count")
        loo = (s - full_df["y"]) / (n - 1)
        self.loo_ = pd.Series(np.where(n > 1, loo, np.nan), index=full_df["record_id"].to_numpy())

    def fit(self, train_df, X, y):
        return self

    def predict(self, df, X):
        return self.loo_.reindex(df["record_id"].to_numpy()).to_numpy(dtype=float)


class CrippenCalibrated(Predictor):
    """B3: y ~ a + b * (ligand-only neutral Crippen logP), least squares on the training fold."""
    name = "B3_ligand_crippen_calibrated"

    def fit(self, train_df, X, y):
        ok = ~np.isnan(X).any(axis=1)
        self.lr_ = LinearRegression().fit(X[ok], np.asarray(y)[ok])
        return self

    def predict(self, df, X):
        out = np.full(len(df), np.nan)
        ok = ~np.isnan(X).any(axis=1)
        if ok.any():
            out[ok] = self.lr_.predict(X[ok])
        return out
