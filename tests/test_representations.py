"""RACs, representations and nested tuning: correctness and fold-locality."""
import numpy as np
import pandas as pd
import pytest

from src.repr.rac import column_names, rac_vector
from src.repr.representations import Context, build

CISPLATIN = "[NH3]->[Pt+2](<-[NH3])(<-[Cl-])<-[Cl-]"


def test_rac_hand_values_cisplatin():
    v = dict(zip(column_names(), rac_vector(CISPLATIN)))
    n_atoms = 1 + 2 * 4 + 2  # Pt, 2 x NH3 (with H), 2 x Cl
    assert v["f-I-0"] == n_atoms
    assert v["mc-I-1"] == 4          # four donor atoms at distance 1
    assert v["mc-I-2"] == 6          # six H at distance 2
    assert v["mc-Z-0"] == 78 ** 2
    assert all(v[f"D_mc-I-{d}"] == 0 for d in range(4))
    assert v["D_mc-Z-1"] == pytest.approx(4 * 78 - (2 * 7 + 2 * 17))


def test_rac_defined_for_p_and_f_block_centres():
    ga = "[CH3-]->[Ga+3](<-[CH3-])(<-[OH2])<-[OH-]"
    assert np.isfinite(rac_vector(ga)).all()


@pytest.mark.parametrize("name", ["context_only", "ecfp4_ligands", "rdkit2d_ligands", "rac", "electrum",
                                  "metal_desc", "ecfp4_ligands+metal_desc"])
def test_representation_is_fold_local_and_rowwise(name, clean):
    rep = build(name)
    tr, te = clean.iloc[:3000], clean.iloc[3000:3200]
    Xtr = rep.fit_transform(tr)
    X1 = rep.transform(te)
    # transforming other rows must not change a row's features (no test-set statistics)
    X2 = rep.transform(pd.concat([te, clean.iloc[3200:3600]]))[: len(te)]
    assert np.array_equal(X1, X2, equal_nan=True)
    assert Xtr.shape[1] == X1.shape[1] and not np.isnan(Xtr).any() and not np.isnan(X1).any()


def test_context_imputation_uses_training_median(clean):
    c = Context()
    tr = clean.iloc[:2000]
    c.fit_transform(tr)
    assert c.med_["pH_value"] == tr["pH_value"].median()


def test_electrum_masks_heterometallic(clean):
    rep = build("electrum")
    m = rep.defined_mask(clean)
    assert (~m == clean["heterometallic"].to_numpy()).all()


def test_tuning_ignores_test_labels(clean):
    import yaml
    from src.models.tabular import tune_fit_predict
    from src.data.splits import inner_group_folds
    spec = yaml.safe_load(open("config/models.yaml"))["families"]["ridge"]
    tr, te = clean.iloc[:1500], clean.iloc[1500:1700]
    inner = inner_group_folds(tr, "S1", 3, 0)
    a = tune_fit_predict(build("metal_desc"), "ridge", spec, 3, tr, te, inner, 0)
    b = tune_fit_predict(build("metal_desc"), "ridge", spec, 3, tr, te.assign(y=te.y + 50), inner, 0)
    assert np.allclose(a["test_pred"], b["test_pred"])
    assert a["best_config"] == b["best_config"]
