"""A fixed-seed run reproduces the stored predictions exactly."""
import pandas as pd
import pytest

from src.data.splits import load_config, ROOT
from src.experiments.run_baselines import run_scheme


@pytest.mark.parametrize("sid", ["S1", "S3"])
def test_baselines_rerun_identical(sid, clean):
    base, _ = load_config()
    stored = pd.read_parquet(ROOT / base["paths"]["predictions"] / f"baselines__{sid}.parquet")
    rerun = run_scheme(sid, clean)
    pd.testing.assert_frame_equal(stored, rerun, check_dtype=False)
