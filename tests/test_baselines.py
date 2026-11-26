"""Baselines learn only from the training fold; oracle status is explicit."""
import numpy as np

from src.data.splits import iter_folds
from src.models.baselines import ArticleMeanOracle, CrippenCalibrated, GlobalMean, PerMetalMean
from src.repr.ligand_crippen import LigandCrippen


def _fold(clean, sid="S1"):
    r, f, tr, te = next(iter(iter_folds(sid)))
    m = clean.set_index("record_id", drop=False)
    return m.loc[tr], m.loc[te]


def test_test_labels_do_not_affect_fold_local_baselines(clean):
    tr, te = _fold(clean)
    rep = LigandCrippen()
    for Model, X in [(GlobalMean, None), (PerMetalMean, None), (CrippenCalibrated, rep)]:
        Xtr = rep.fit_transform(tr) if X else np.zeros((len(tr), 0))
        Xte = rep.transform(te) if X else np.zeros((len(te), 0))
        p1 = Model().fit(tr, Xtr, tr["y"].to_numpy()).predict(te, Xte)
        te2 = te.assign(y=te["y"] + 100.0)  # corrupt test labels
        p2 = Model().fit(tr, Xtr, tr["y"].to_numpy()).predict(te2, Xte)
        assert np.allclose(p1, p2, equal_nan=True), Model.name
        assert not Model.is_oracle


def test_per_metal_mean_unseen_metal_falls_back_to_global(clean):
    r, f, tr, te = next(iter(iter_folds("S3")))
    m = clean.set_index("record_id", drop=False)
    tr, te = m.loc[tr], m.loc[te]
    model = PerMetalMean().fit(tr, None, tr["y"].to_numpy())
    p = model.predict(te, None)
    assert np.allclose(p, tr["y"].mean())
    assert model.fallback_used(te).all()


def test_oracle_is_leave_one_out_within_article(clean):
    o = ArticleMeanOracle(clean)
    assert o.is_oracle
    p = o.predict(clean, None)
    n = clean.groupby("doi")["y"].transform("count").to_numpy()
    assert np.isnan(p[n == 1]).all() and not np.isnan(p[n > 1]).any()
    i = int(np.flatnonzero(n == 3)[0])
    others = clean[(clean.doi == clean.doi.iloc[i]) & (clean.index != clean.index[i])]["y"]
    assert p[i] == others.mean()
