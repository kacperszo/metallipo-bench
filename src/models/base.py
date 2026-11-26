"""Uniform model API: fit(train_df, X, y) / predict(df, X) -> predictions with NaN where undefined."""
from abc import ABC, abstractmethod

import numpy as np


class Predictor(ABC):
    name: str = "abstract"
    is_oracle: bool = False  # True only for methods that read test labels by design (B2)

    @abstractmethod
    def fit(self, train_df, X, y):
        ...

    @abstractmethod
    def predict(self, df, X) -> np.ndarray:
        ...

    def defined_mask(self, df, X) -> np.ndarray:
        return ~np.isnan(self.predict(df, X))
