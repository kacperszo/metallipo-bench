"""Experiment D: series calibration with k anchors on top of S1 out-of-fold predictions.

For every base model (a stage-2 cell), every S1 outer fold of repeat 0 and every test article with
enough rows: 20 random orders of the article's rows are drawn (shared by all bases and methods);
the first k rows are anchors and the rows from position k_max on are scored, so every k is
evaluated on the same rows. Variance components (EB) and the delta model are estimated from the
training fold's inner out-of-fold residuals only: no test label other than the k anchors is used.
The B2 article-mean oracle (all other rows of the article) is stored on the same rows as reference.

Output: results/predictions/expD/expD_S1.parquet (raw per-row calibrated predictions)
Usage: python -I src/experiments/exp_d.py "<rep>|<family>" ["<rep>|<family>" ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.splits import load_clean  # noqa: E402
from src.models.calibration import (calibrate, tanimoto, train_delta_model,  # noqa: E402
                                    variance_components)
from src.models.tabular import stable_seed  # noqa: E402
from src.repr.representations import _cache  # noqa: E402

METHODS = ["none", "offset", "eb", "delta", "res_knn"]


def ligand_bits(df):
    index, X, _ = _cache("ecfp4_ligands", "ligands")
    return X[np.array([index[k] for k in df["ligands"]])] > 0


def main(bases):
    cfg = yaml.safe_load(open(ROOT / "config" / "models.yaml"))["expD"]
    seeds = yaml.safe_load(open(ROOT / "config" / "base.yaml"))["seeds"]
    scheme = cfg["scheme"]
    meta = load_clean().set_index("record_id", drop=False)
    pdir = ROOT / "results" / "predictions"
    test = pd.concat([pd.read_parquet(f) for f in pdir.glob(f"sweep*__{scheme}.parquet")])
    inner = pd.concat([pd.read_parquet(f) for f in (pdir / "inner_oof").glob(f"sweep*__{scheme}.parquet")])
    test, inner = test[test.repeat.eq(0) & test.method.isin(bases)], inner[inner.repeat.eq(0) & inner.method.isin(bases)]
    missing = set(bases) - set(test.method)
    if missing:
        raise SystemExit(f"no S1 repeat-0 predictions for {missing}")
    wide = test.pivot_table(index=["fold", "record_id"], columns="method", values="y_pred").reset_index()
    wide["doi"] = meta.loc[wide.record_id, "doi"].to_numpy()
    wide["y"] = meta.loc[wide.record_id, "y"].to_numpy()
    # common scope: drop articles where any base cannot predict a row (counted)
    bad = wide[bases].isna().any(axis=1).groupby(wide["doi"]).transform("any")
    print(f"articles dropped (a base undefined on some row): {wide.loc[bad, 'doi'].nunique()}")
    wide = wide[~bad]
    fps_all = pd.Series(list(ligand_bits(meta)), index=meta.index)
    cols = {c: [] for c in ["population", "fold", "doi", "draw", "base", "method", "k",
                            "record_id", "y_true", "y_pred"]}

    def emit(pop, fold, doi, draw, base, method, k, rid, y, p):
        n = len(rid)
        for c, v in (("population", pop), ("fold", fold), ("doi", doi), ("draw", draw),
                     ("base", base), ("method", method), ("k", k)):
            cols[c].append(np.repeat(np.array([v], dtype=object if isinstance(v, str) else None), n))
        cols["record_id"].append(rid)
        cols["y_true"].append(np.asarray(y, float))
        cols["y_pred"].append(np.asarray(p, float))
    for fold, ft in wide.groupby("fold"):
        models = {}
        for b in bases:
            tr = inner[inner.method.eq(b) & inner.fold.eq(fold) & inner.y_pred.notna()]
            resid = (tr.y_true - tr.y_pred).to_numpy()
            groups = meta.loc[tr.record_id, "doi"].to_numpy()
            tau2, sigma2 = variance_components(resid, groups)
            delta = train_delta_model(resid, tr.y_pred.to_numpy(),
                                      np.vstack(fps_all.loc[tr.record_id].to_numpy()), groups,
                                      cfg["ks"], cfg["delta_training_draws"], cfg["delta_model"],
                                      stable_seed("delta", seeds["anchors"], b, fold))
            models[b] = (tau2, sigma2, delta)
        for doi, art in ft.groupby("doi"):
            n = len(art)
            fps = np.vstack(fps_all.loc[art.record_id].to_numpy())
            yv = art["y"].to_numpy()
            rid = art.record_id.to_numpy()
            for pop, pc in cfg["populations"].items():
                if n < pc["min_rows"]:
                    continue
                b2 = (yv.sum() - yv) / (n - 1)
                for d in range(cfg["n_draws"]):
                    perm = np.random.default_rng(stable_seed("anchors", seeds["anchors"], doi, d)).permutation(n)
                    ev = perm[pc["k_max"]:]
                    emit(pop, fold, doi, d, "-", "B2_oracle", -1, rid[ev], yv[ev], b2[ev])
                    for b in bases:
                        tau2, sigma2, delta = models[b]
                        yh = art[b].to_numpy()
                        emit(pop, fold, doi, d, b, "none", 0, rid[ev], yv[ev], yh[ev])
                        for k in [k for k in cfg["ks"] if k <= pc["k_max"]]:
                            a = perm[:k]
                            sim = tanimoto(fps[ev], fps[a])
                            w = k * tau2 / (k * tau2 + sigma2) if tau2 + sigma2 > 0 else 0.0
                            for m in METHODS[1:]:
                                p = calibrate(m, k, yh[ev], yh[a], yv[a], sim, eb_w=w, delta=delta)
                                emit(pop, fold, doi, d, b, m, k, rid[ev], yv[ev], p)
        print(f"fold {fold} done; " + ", ".join(f"{b}: tau2={models[b][0]:.3f} sigma2={models[b][1]:.3f}"
                                                for b in bases), flush=True)
    out = ROOT / "results" / "predictions" / "expD"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame({c: np.concatenate(v) for c, v in cols.items()})
    res.to_parquet(out / f"expD_{scheme}.parquet", index=False)
    print(f"{len(res)} rows; articles per population:",
          res.groupby("population")["doi"].nunique().to_dict())


if __name__ == "__main__":
    main(sys.argv[1:])
