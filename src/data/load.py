"""Load the raw MetalLipoDB CSV exactly as DATASET.md prescribes (all text, only '' missing)."""
import hashlib
from pathlib import Path

import pandas as pd

EXPECTED_MD5 = "1e059644c5e16c42fe9b60cb293b9d55"
NUMERIC = ["value", "std", "complex_charge", "pH", "temperature_C",
           "buffer_conc_mM", "halide_conc_mM", "year"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_raw(path, verify=True):
    if verify and md5(path) != EXPECTED_MD5:
        raise ValueError(f"MD5 mismatch for {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    return df


def with_numeric(df):
    out = df.copy()
    for c in NUMERIC:
        out[c + "_num"] = pd.to_numeric(out[c], errors="coerce")
    return out
