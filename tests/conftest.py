import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def clean():
    from src.data.splits import load_clean
    return load_clean()


@pytest.fixture(scope="session")
def cfg():
    from src.data.splits import load_config
    return load_config()
