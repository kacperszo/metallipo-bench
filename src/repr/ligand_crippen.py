"""Ligand-only Crippen logP: sum over the neutral forms of the ligand set (authors' B3 input).
Computed in cleaning (stateless, nothing learned from data)."""
import numpy as np

from src.repr.base import Representation


class LigandCrippen(Representation):
    name = "ligand_neutral_crippen"

    def defined_mask(self, df):
        return df["ligand_neutral_crippen"].notna().to_numpy()

    def fit_transform(self, train_df):
        return self.transform(train_df)

    def transform(self, df):
        return df[["ligand_neutral_crippen"]].to_numpy(dtype=float)
