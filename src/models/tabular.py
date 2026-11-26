"""Tabular model families and nested grouped tuning.

tune_fit_predict() is the only entry point the experiment drivers use:
  * the representation is re-fitted inside every inner training fold, then on the full outer
    training fold, so no preprocessing ever sees validation or test rows (rule 2);
  * every family gets the same number of random-search trials and the same inner folds;
  * the best configuration (lowest inner MAE) is refitted on the outer training fold;
  * inner out-of-fold predictions of the chosen configuration are returned too: Experiment D
    estimates its variance components from them, never from test rows.
Rows a representation cannot encode are not used for training and get NaN predictions.
"""
import zlib

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def stable_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2**31 - 1)


def sample_configs(spec, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        cfg = dict(spec.get("fixed", {}))
        for k, dist in spec["space"].items():
            (kind, arg), = dist.items()
            if kind == "log_uniform":
                cfg[k] = float(np.exp(rng.uniform(np.log(arg[0]), np.log(arg[1]))))
            elif kind == "uniform":
                cfg[k] = float(rng.uniform(*arg))
            elif kind == "int_uniform":
                cfg[k] = int(rng.integers(arg[0], arg[1] + 1))
            elif kind == "choice":
                cfg[k] = arg[int(rng.integers(len(arg)))]
            else:
                raise ValueError(kind)
        out.append(cfg)
    return out


def make_estimator(family, cfg, n_features, seed, n_jobs=1):
    if family == "ridge":
        est = Ridge(alpha=cfg["alpha"])
    elif family == "svr":
        est = SVR(C=cfg["C"], epsilon=cfg["epsilon"], gamma=cfg["gamma_mult"] / max(n_features, 1))
    elif family == "rf":
        est = RandomForestRegressor(n_estimators=cfg["n_estimators"], max_features=cfg["max_features"],
                                    min_samples_leaf=cfg["min_samples_leaf"], n_jobs=n_jobs,
                                    random_state=seed)
    elif family == "lgbm":
        from lightgbm import LGBMRegressor
        est = LGBMRegressor(n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"],
                            num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
                            subsample=cfg["subsample"], subsample_freq=1,
                            colsample_bytree=cfg["colsample_bytree"], reg_lambda=cfg["reg_lambda"],
                            n_jobs=n_jobs, random_state=seed, verbose=-1)
    else:
        raise ValueError(family)
    return est


def _fit_predict(rep, family, spec, cfg, train_df, pred_dfs, seed):
    Xtr = rep.fit_transform(train_df)
    est = make_estimator(family, cfg, Xtr.shape[1], seed)
    if spec.get("scale"):
        est = make_pipeline(StandardScaler(), est)
    est.fit(Xtr, train_df["y"].to_numpy())
    return [est.predict(rep.transform(d)) if len(d) else np.zeros(0) for d in pred_dfs]


def tune_fit_predict(rep, family, spec, n_trials, train_df, test_df, inner_fold, seed):
    """inner_fold: fold id per training row (grouped, from src.data.splits.inner_group_folds)."""
    tr_ok = rep.defined_mask(train_df)
    te_ok = rep.defined_mask(test_df)
    tr, te, inner = train_df[tr_ok], test_df[te_ok], np.asarray(inner_fold)[tr_ok]
    configs = sample_configs(spec, n_trials, seed)
    trial_mae, trial_oof = [], []
    for k, cfg in enumerate(configs):
        oof = np.full(len(tr), np.nan)
        for f in np.unique(inner):
            fit_idx, val_idx = inner != f, inner == f
            oof[val_idx] = _fit_predict(rep, family, spec, cfg, tr[fit_idx], [tr[val_idx]],
                                        stable_seed(seed, k, f))[0]
        trial_mae.append(float(np.mean(np.abs(oof - tr["y"].to_numpy()))))
        trial_oof.append(oof)
    best = int(np.argmin(trial_mae))
    test_pred = np.full(len(test_df), np.nan)
    test_pred[te_ok] = _fit_predict(rep, family, spec, configs[best], tr, [te], seed)[0]
    inner_oof = np.full(len(train_df), np.nan)
    inner_oof[tr_ok] = trial_oof[best]
    return {"test_pred": test_pred, "test_defined": te_ok, "inner_oof": inner_oof,
            "best_config": configs[best], "trial_mae": trial_mae, "n_train_used": int(tr_ok.sum())}
