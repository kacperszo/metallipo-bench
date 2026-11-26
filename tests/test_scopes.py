"""Scope-mask consistency (rule 4)."""
import numpy as np
import pandas as pd

from src.eval.scopes import FALLBACK, KEY, with_scopes


def _toy():
    rows = []
    for rid in range(6):
        y = float(rid)
        rows.append(dict(method=FALLBACK, defined=True, y_pred=10.0 + rid))
        rows.append(dict(method="A", defined=rid != 0, y_pred=np.nan if rid == 0 else y + 0.1))
        rows.append(dict(method="B", defined=rid != 5, y_pred=np.nan if rid == 5 else y - 0.1))
        for r in rows[-3:]:
            r.update(scheme="S1", repeat=0, fold="0", record_id=rid, y_true=y)
    return pd.DataFrame(rows)


def test_scopes():
    sc = with_scopes(_toy())
    own = sc[sc.scope.eq("own")]
    com = sc[sc.scope.eq("common")]
    full = sc[sc.scope.eq("full")]
    # common is the intersection, and a subset of own for every method
    assert set(com.record_id) == {1, 2, 3, 4}
    for m in ["A", "B", FALLBACK]:
        assert set(com[com.method.eq(m)].record_id) <= set(own[own.method.eq(m)].record_id)
    # full covers every row for every method
    assert full.groupby("method").size().eq(6).all()
    # full equals own where defined, fallback (B1, same fold) where not
    a = full[full.method.eq("A")].set_index("record_id")
    assert a.loc[0, "y_hat"] == 10.0 and a.loc[0, "imputed"]
    assert a.loc[3, "y_hat"] == 3.1 and not a.loc[3, "imputed"]
    assert not full[full.method.eq(FALLBACK)]["imputed"].any()
    assert not sc[sc.scope.ne("full")]["y_hat"].isna().any()
