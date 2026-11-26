"""No-leakage assertions on the serialised splits (rule 2)."""
import numpy as np
import pandas as pd
import pytest

from src.data.splits import build_scheme, load_split, unit_sets

GROUPED = ["S0", "S1", "S2"]


@pytest.mark.parametrize("sid", ["S0", "S1", "S2", "S3", "S4", "S5"])
def test_train_test_disjoint_and_known_rows(sid, clean):
    s = load_split(sid)
    assert set(s["record_id"]) <= set(clean["record_id"])
    dup = s.groupby(["repeat", "fold", "record_id"]).size()
    assert (dup == 1).all(), "a record has two roles in one fold"


@pytest.mark.parametrize("sid", GROUPED)
def test_zero_group_overlap(sid, clean, cfg):
    key = cfg[1]["schemes"][sid]["group_key"]
    g = clean.set_index("record_id")[key]
    s = load_split(sid)
    for (r, f), d in s.groupby(["repeat", "fold"]):
        tr = set(g.loc[d.loc[d.role.eq("train"), "record_id"]])
        te = set(g.loc[d.loc[d.role.eq("test"), "record_id"]])
        assert not tr & te, f"{sid} r{r} f{f}: {len(tr & te)} groups straddle"


@pytest.mark.parametrize("sid", GROUPED)
def test_each_row_tested_once_per_repeat(sid, clean, cfg):
    s = load_split(sid)
    t = s[s.role.eq("test")].groupby(["repeat", "record_id"]).size()
    assert (t == 1).all()
    assert t.groupby("repeat").size().eq(len(clean)).all()
    assert s["repeat"].nunique() == cfg[1]["n_repeats"]


def test_S1_no_shared_complex_or_article(clean):
    m = clean.set_index("record_id")
    s = load_split("S1")
    for (r, f), d in s.groupby(["repeat", "fold"]):
        tr, te = d.loc[d.role.eq("train"), "record_id"], d.loc[d.role.eq("test"), "record_id"]
        assert not set(m.loc[tr, "doi"]) & set(m.loc[te, "doi"])
        assert not set(m.loc[tr, "smiles_complex"]) & set(m.loc[te, "smiles_complex"])


@pytest.mark.parametrize("sid,unit", [("S3", "metal"), ("S5", "periodic_group")])
def test_leave_unit_out(sid, unit, clean):
    m = clean.set_index("record_id")
    units = unit_sets(clean, unit)
    units.index = clean["record_id"]
    s = load_split(sid)
    for fold, d in s.groupby("fold"):
        tr, te = d.loc[d.role.eq("train"), "record_id"], d.loc[d.role.eq("test"), "record_id"]
        assert units.loc[te].map(lambda x: x == frozenset([fold])).all()
        assert not units.loc[tr].map(lambda x: fold in x).any(), f"{fold} leaks into training"
        assert not set(m.loc[tr, "article_component"]) & set(m.loc[te, "article_component"])
        assert len(te) >= 20


def test_time_split(clean):
    m = clean.set_index("record_id")
    d = load_split("S4")
    tr, te = d.loc[d.role.eq("train"), "record_id"], d.loc[d.role.eq("test"), "record_id"]
    assert m.loc[tr, "year"].max() <= 2023 < m.loc[te, "year"].min()
    assert not set(m.loc[tr, "doi"]) & set(m.loc[te, "doi"])
    assert len(tr) + len(te) == len(clean)


@pytest.mark.parametrize("sid", ["S0", "S1", "S2", "S3", "S4", "S5"])
def test_serialised_split_is_reproducible(sid, clean, cfg):
    base, splits = cfg
    rebuilt = build_scheme(clean, sid, splits["schemes"][sid], dict(base, _splits=splits))
    stored = load_split(sid)
    pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), stored.reset_index(drop=True),
                                  check_dtype=False)


def test_grouped_kfold_balance_and_determinism():
    from src.data.splits import grouped_kfold
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 300, 3000)
    a, b = grouped_kfold(groups, 10, 1), grouped_kfold(groups, 10, 1)
    assert (a == b).all()
    assert not (a == grouped_kfold(groups, 10, 2)).all()
    sizes = np.bincount(a)
    assert sizes.max() - sizes.min() <= 30
    for g in np.unique(groups):
        assert len(set(a[groups == g])) == 1
