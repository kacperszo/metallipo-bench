"""Validate src/repr/rac.py against molSimplify reference vectors and cache the features.

Inputs : data/features/rac_molsimplify_reference.csv (src/repr/rac_reference.py dump)
Outputs: data/features/rac.parquet (one row per unique complex), results/tables/rac_validation.csv
Usage: python -I src/experiments/validate_rac.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.chem import is_metal_atom  # noqa: E402
from src.repr.rac import column_names, rac_vector  # noqa: E402

TRANSITION = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81)) | {57}  # molSimplify's set


def main():
    feat = ROOT / "data" / "features"
    smiles = [s.rstrip("\n") for s in open(feat / "unique_complexes.smi") if s.strip()]
    cols = column_names()
    own = pd.DataFrame(np.vstack([rac_vector(s) for s in smiles]), columns=cols)
    own.insert(0, "smiles_complex", smiles)
    own.to_parquet(feat / "rac.parquet", index=False)

    ref = pd.read_csv(feat / "rac_molsimplify_reference.csv")
    # the probe's column labels are molSimplify's nested name lists; the order is
    # family (f, mc, D_mc) x property (chi, Z, I, T, S) x depth 0..3, the same as column_names()
    value_cols = [c for c in ref.columns if c not in ("smiles_complex", "error")]
    assert len(value_cols) == len(cols)
    assert all(v.startswith(c.split("-")[0] + "-['" + c.split("-")[1] + "-0'") and v.endswith("-" + c.split("-")[-1])
               for v, c in zip(value_cols, cols)), "reference column order differs"
    ref = ref.rename(columns=dict(zip(value_cols, cols)))
    ok = ref["error"].isna() if "error" in ref else pd.Series(True, index=ref.index)

    def same_centres(s):
        m = Chem.MolFromSmiles(s)
        mine = {a.GetIdx() for a in m.GetAtoms() if is_metal_atom(a)}
        ms = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() in TRANSITION}
        return mine == ms
    comparable = ok & ref["smiles_complex"].map(same_centres)
    r = ref[comparable].set_index("smiles_complex")
    # molSimplify column names: f-chi-0 ... ; align by our naming convention
    o = own.set_index("smiles_complex").loc[r.index, cols]
    rv = r[cols].to_numpy(float)
    ov = o.to_numpy(float)
    absdiff = np.abs(ov - rv)
    rel = absdiff / np.maximum(np.abs(rv), 1e-9)
    tol = (absdiff <= 1e-6) | (rel <= 1e-9)
    per_col = pd.DataFrame({"feature": cols, "n_compared": len(r),
                            "max_abs_diff": absdiff.max(axis=0),
                            "n_mismatch": (~tol).sum(axis=0)})
    per_col.to_csv(ROOT / "results" / "tables" / "rac_validation.csv", index=False)
    print(f"unique complexes: {len(smiles)}; molSimplify ok: {int(ok.sum())}; "
          f"comparable (same metal centres): {int(comparable.sum())}")
    print(f"complexes with any mismatch: {int((~tol).any(axis=1).sum())}; "
          f"max abs diff overall: {absdiff.max():.3g}")
    if (~tol).any():
        bad = per_col[per_col.n_mismatch > 0]
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
