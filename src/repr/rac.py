"""Graph-only revised autocorrelations (RACs; Janet & Kulik 2017), computed on the RDKit dative
graph with explicit hydrogens. Stage-0 decision D11 (option ii): own implementation, validated
against molSimplify 2.0.0 on every complex both can compute (src/experiments/validate_rac.py).

Families (depth 0..3, properties chi, Z, I, T, S as in molSimplify):
  f     full-complex product autocorrelation: sum over ordered atom pairs at graph distance d
  mc    metal-centred product autocorrelation, averaged over metal centres
  D_mc  metal-centred deltametric (P_metal - P_j), averaged over metal centres
Property constants: config/data/rac_elements.csv, exported from molSimplify's globals.

Deliberate extension: every metal atom is a centre, including Ga, In (p-block) and Gd (f-block).
molSimplify counts only transition metals, so it is undefined for those 53 rows; here they are
defined. Validation is restricted to complexes whose metal-centre sets agree.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.sparse.csgraph import shortest_path

from src.data.chem import is_metal_atom
from src.repr.base import Representation

ROOT = Path(__file__).resolve().parents[2]
PROPS = ["chi", "Z", "I", "T", "S"]
DEPTH = 3


@lru_cache(maxsize=1)
def _table():
    t = pd.read_csv(ROOT / "config" / "data" / "rac_elements.csv").set_index("symbol")
    return {"chi": t["electronegativity"].to_dict(), "Z": t["Z"].to_dict(),
            "S": t["covalent_radius"].to_dict()}


def column_names(depth=DEPTH):
    return [f"{fam}-{p}-{d}" for fam in ("f", "mc", "D_mc") for p in PROPS for d in range(depth + 1)]


def rac_vector(smiles, depth=DEPTH):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    tab = _table()
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    adj = Chem.GetAdjacencyMatrix(mol)
    P = {"chi": np.array([tab["chi"][s] for s in sym], float),
         "Z": np.array([tab["Z"][s] for s in sym], float),
         "I": np.ones(len(sym)),
         "T": adj.sum(axis=1).astype(float),
         "S": np.array([tab["S"][s] for s in sym], float)}
    D = shortest_path(adj, method="D", unweighted=True)
    metals = [a.GetIdx() for a in mol.GetAtoms() if is_metal_atom(a)]
    shells = [(D == d) for d in range(depth + 1)]
    out = []
    for p in PROPS:  # full complex
        v = P[p]
        out += [float(v @ shells[d] @ v) for d in range(depth + 1)]
    for p in PROPS:  # metal-centred products
        v = P[p]
        out += [float(np.mean([v[m] * v[shells[d][m]].sum() for m in metals])) for d in range(depth + 1)]
    for p in PROPS:  # metal-centred deltametrics
        v = P[p]
        out += [float(np.mean([(v[m] - v[shells[d][m]]).sum() for m in metals])) for d in range(depth + 1)]
    return np.array(out)


class RAC(Representation):
    """Stateless features; defined for every complex with at least one metal centre."""
    name = "rac"

    def __init__(self, cache=None):
        self.cache = cache  # {smiles: vector}

    def _vec(self, s):
        if self.cache is not None and s in self.cache:
            return self.cache[s]
        return rac_vector(s)

    def defined_mask(self, df):
        return np.ones(len(df), dtype=bool)

    def fit_transform(self, train_df):
        return self.transform(train_df)

    def transform(self, df):
        return np.vstack([self._vec(s) for s in df["smiles_complex"]])
