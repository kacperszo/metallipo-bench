"""Representations used in the stage-2 sweep (provisional list: the design document's R1-R16
was not available). Every representation is combined with the shared measurement-context block
(stage-0 decision D4: logP and logD pooled, with conditions as explicit inputs).

Families
  context    context block only (conditions, complex charge, counterion): reference
  organic    ecfp4_ligands, ecfp4_complex, rdkit2d_ligands
  metal      rac (R9, graph-only), electrum (R11; undefined for heterometallic), metal_desc
  hybrid     ecfp4_ligands+metal_desc (the authors' style), rac+ecfp4_ligands
All data-dependent steps (median imputation, one-hot vocabularies, all-NaN column removal) are
learned in fit_transform on training rows only.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.repr.base import Representation

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT / "data" / "features"


@lru_cache(maxsize=None)
def _cache(name, key):
    t = pd.read_parquet(FEAT / f"{name}.parquet")
    keys = t[key].to_numpy()
    X = t.drop(columns=[key]).to_numpy(dtype=np.float32)
    return {k: i for i, k in enumerate(keys)}, X, list(t.columns[1:])


class Cached(Representation):
    """Lookup of a stateless feature cache, with fold-local median imputation."""

    def __init__(self, name, key, mask_fn=None):
        self.name, self.key, self.mask_fn = name, key, mask_fn

    def _raw(self, df):
        index, X, _ = _cache(self.name, self.key)
        return X[np.array([index[k] for k in df[self.key]])]

    def defined_mask(self, df):
        return np.ones(len(df), bool) if self.mask_fn is None else self.mask_fn(df)

    def fit_transform(self, train_df):
        X = self._raw(train_df)
        self.keep_ = ~np.isnan(X).all(axis=0)
        self.med_ = np.nanmedian(X[:, self.keep_], axis=0) if np.isnan(X).any() else None
        return self._impute(X)

    def transform(self, df):
        return self._impute(self._raw(df))

    def _impute(self, X):
        X = X[:, self.keep_]
        if self.med_ is not None:
            r, c = np.where(np.isnan(X))
            X = X.copy()
            X[r, c] = self.med_[c]
        return X


class Context(Representation):
    """Measurement context shared by every representation."""
    name = "context"
    NUMERIC = ["complex_charge", "pH_value", "halide_conc_log"]
    FLAGS = ["pH_reported", "halide_conc_reported", "cosolvent_present"]
    CATEGORICAL = ["medium_class", "buffer_class", "halide_type"]

    def _frame(self, df):
        f = pd.DataFrame(index=df.index)
        f["complex_charge"] = df["complex_charge"].astype(float)
        f["pH_value"] = df["pH_value"]
        f["halide_conc_log"] = np.log1p(df["halide_conc_value"])
        f["pH_reported"] = df["pH_value"].notna().astype(float)
        f["halide_conc_reported"] = df["halide_conc_value"].notna().astype(float)
        f["cosolvent_present"] = df["cosolvent_present"].astype(float)
        index, X, cols = _cache("counterion_desc", "counterion")
        ci = np.array([X[index[c]] if isinstance(c, str) else np.zeros(X.shape[1])
                       for c in df["counterion"]], dtype=float)
        for j, c in enumerate(cols):
            f[c] = ci[:, j]
        return f

    def defined_mask(self, df):
        return np.ones(len(df), bool)

    def fit_transform(self, train_df):
        f = self._frame(train_df)
        self.med_ = f[self.NUMERIC].median()
        self.vocab_ = {c: sorted(train_df[c].fillna("missing").unique()) for c in self.CATEGORICAL}
        return self._encode(f, train_df)

    def transform(self, df):
        return self._encode(self._frame(df), df)

    def _encode(self, f, df):
        f = f.copy()
        f[self.NUMERIC] = f[self.NUMERIC].fillna(self.med_)
        onehot = [(df[c].fillna("missing") == v).astype(float).to_numpy()[:, None]
                  for c in self.CATEGORICAL for v in self.vocab_[c]]
        return np.hstack([f.to_numpy(dtype=float)] + onehot).astype(np.float32)


class Concat(Representation):
    def __init__(self, parts, name=None):
        self.parts = parts
        self.name = name or "+".join(p.name for p in parts)

    def defined_mask(self, df):
        m = np.ones(len(df), bool)
        for p in self.parts:
            m &= p.defined_mask(df)
        return m

    def fit_transform(self, train_df):
        return np.hstack([p.fit_transform(train_df) for p in self.parts])

    def transform(self, df):
        return np.hstack([p.transform(df) for p in self.parts])


def _not_heterometallic(df):
    return ~df["heterometallic"].to_numpy(bool)


def build(name):
    """Representation by name; always concatenated with the context block."""
    parts = {
        "ecfp4_ligands": lambda: Cached("ecfp4_ligands", "ligands"),
        "ecfp4_complex": lambda: Cached("ecfp4_complex", "smiles_complex"),
        "rdkit2d_ligands": lambda: Cached("rdkit2d_ligands", "ligands"),
        "rac": lambda: Cached("rac", "smiles_complex"),
        "electrum": lambda: Cached("electrum", "smiles_complex", mask_fn=_not_heterometallic),
        "metal_desc": lambda: Cached("metal_desc", "smiles_complex"),
    }
    if name == "context_only":
        return Concat([Context()], name="context_only")
    comps = [parts[p]() for p in name.split("+")]
    return Concat(comps + [Context()], name=name)


FAMILY = {"context_only": "context", "ecfp4_ligands": "organic", "ecfp4_complex": "organic",
          "rdkit2d_ligands": "organic", "rac": "metal-aware", "electrum": "metal-aware",
          "metal_desc": "metal-aware", "ecfp4_ligands+metal_desc": "hybrid",
          "rac+ecfp4_ligands": "hybrid"}


def feature_dim(name, sample_df):
    """Number of features of a representation (fitted on a throwaway sample; used only to decide
    which model families are affordable, never for modelling)."""
    return build(name).fit_transform(sample_df).shape[1]
