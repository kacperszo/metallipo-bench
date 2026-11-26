"""Uniform representation API. Adding a representation touches no evaluation code.

A representation maps a dataframe of cleaned rows to a feature matrix. Anything learned
from data (scalers, bit selection, imputation) is learned in fit_transform on the
training rows only and re-used by transform. Rows the representation cannot encode are
reported by defined_mask and carry NaN features; they are never silently dropped.
"""
from abc import ABC, abstractmethod

import numpy as np


class Representation(ABC):
    name: str = "abstract"

    @abstractmethod
    def defined_mask(self, df) -> np.ndarray:
        """Boolean array: True where this representation can encode the row."""

    @abstractmethod
    def fit_transform(self, train_df) -> np.ndarray:
        """Learn any data-dependent state on training rows only; return their features."""

    @abstractmethod
    def transform(self, df) -> np.ndarray:
        """Features for new rows using only state learned in fit_transform."""


class NoFeatures(Representation):
    """For baselines that read metadata columns directly (B0, B1, B2)."""
    name = "none"

    def defined_mask(self, df):
        return np.ones(len(df), dtype=bool)

    def fit_transform(self, train_df):
        return np.zeros((len(train_df), 0))

    def transform(self, df):
        return np.zeros((len(df), 0))
