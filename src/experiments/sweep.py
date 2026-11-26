"""Stage-2 sweep: representation x model family on a split, nested grouped tuning, checkpointed.

One task = (representation, family, repeat, outer fold). Each finished task writes
  results/predictions/sweep/<scheme>/<rep>__<family>/r<repeat>_f<fold>.parquet   (test + inner OOF rows)
  results/predictions/sweep/<scheme>/<rep>__<family>/r<repeat>_f<fold>.json      (chosen config, trial MAEs, time)
and is skipped on restart. `--consolidate` merges finished tasks into
  results/predictions/sweep__<scheme>.parquet            (test predictions, read by make_tables.py)
  results/predictions/inner_oof/sweep__<scheme>.parquet  (inner OOF of the chosen config; used by Exp. D)

Usage:
  python -I src/experiments/sweep.py --scheme S1 --repeats 0 [--reps a b] [--families x y] [--workers 4]
                                      [--profile full|quick]
  python -I src/experiments/sweep.py --scheme S3 --selected       (Experiment C: selected cells)
  python -I src/experiments/sweep.py --scheme S1 --consolidate
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker; parallelism is across tasks

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.splits import inner_group_folds, load_clean, load_split  # noqa: E402
from src.models.tabular import stable_seed, tune_fit_predict  # noqa: E402
from src.repr.representations import build, feature_dim  # noqa: E402

OUT = ROOT / "results" / "predictions"
_DF = None


def _data():
    global _DF
    if _DF is None:
        _DF = load_clean().set_index("record_id", drop=False)
    return _DF


def suffix(profile):
    return "" if profile == "full" else f"|{profile}"


def task_path(scheme, rep, fam, r, f, profile="full"):
    sub = OUT / "sweep" / scheme if profile == "full" else OUT / "sweep" / scheme / profile
    return sub / f"{rep}__{fam}" / f"r{r}_f{f}"


def run_task(scheme, rep_name, fam, r, f, train_ids, test_ids, mcfg, base_seed, profile="full"):
    p = task_path(scheme, rep_name, fam, r, f, profile)
    prof = mcfg["profiles"][profile]
    if p.with_suffix(".parquet").exists():
        return "skipped"
    t = time.time()
    df = _data()
    tr, te = df.loc[train_ids], df.loc[test_ids]
    inner = inner_group_folds(tr, scheme, prof["inner_folds"], stable_seed("inner", base_seed, scheme, r, f))
    res = tune_fit_predict(build(rep_name), fam, mcfg["families"][fam], prof["n_trials"], tr, te, inner,
                           stable_seed("trials", base_seed, rep_name, fam, scheme, r, f))
    method = f"{rep_name}|{fam}{suffix(profile)}"
    test = pd.DataFrame({"scheme": scheme, "repeat": r, "fold": str(f), "method": method,
                         "record_id": te.index.to_numpy(), "y_true": te["y"].to_numpy(),
                         "y_pred": res["test_pred"], "defined": res["test_defined"],
                         "fallback_used": False, "role": "test"})
    oof = pd.DataFrame({"scheme": scheme, "repeat": r, "fold": str(f), "method": method,
                        "record_id": tr.index.to_numpy(), "y_true": tr["y"].to_numpy(),
                        "y_pred": res["inner_oof"], "defined": ~np.isnan(res["inner_oof"]),
                        "fallback_used": False, "role": "inner_oof"})
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {"best_config": res["best_config"], "trial_mae": res["trial_mae"],
            "n_train_used": res["n_train_used"], "seconds": round(time.time() - t, 1)}
    p.with_suffix(".json").write_text(json.dumps(meta, default=str))
    tmp = p.with_suffix(".tmp.parquet")
    pd.concat([test, oof]).to_parquet(tmp, index=False)
    tmp.rename(p.with_suffix(".parquet"))  # atomic: a half-written task is never "finished"
    return f"{method} r{r} f{f}: {meta['seconds']}s"


def consolidate(scheme, profile="full"):
    base = OUT / "sweep" / scheme if profile == "full" else OUT / "sweep" / scheme / profile
    files = sorted(base.glob("*__*/*.parquet"))
    files = [f for f in files if not f.name.endswith(".tmp.parquet")]
    allp = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    test = allp[allp.role.eq("test")].drop(columns="role")
    # keep only (method, repeat) combinations whose every outer fold finished
    n_folds = load_split(scheme).groupby("repeat")["fold"].nunique()
    done = test.groupby(["method", "repeat"])["fold"].nunique()
    complete = done[done.eq(done.index.get_level_values("repeat").map(n_folds))].index
    keep = test.set_index(["method", "repeat"]).index.isin(complete)
    name = "sweep" if profile == "full" else f"sweep-{profile}"
    test[keep].to_parquet(OUT / f"{name}__{scheme}.parquet", index=False)
    (OUT / "inner_oof").mkdir(exist_ok=True)
    allp[allp.role.eq("inner_oof")].drop(columns="role").to_parquet(
        OUT / "inner_oof" / f"{name}__{scheme}.parquet", index=False)
    print(f"{scheme}: {len(complete)} complete (method, repeat) cells; "
          f"{int((~keep).sum())} test rows from incomplete cells left out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="S1")
    ap.add_argument("--repeats", type=int, nargs="*", default=[0])
    ap.add_argument("--reps", nargs="*")
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--cells", nargs="*", help="explicit rep|family pairs (overrides --reps/--families)")
    ap.add_argument("--selected", action="store_true", help="use the cells in config/selected.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--profile", default="full", help="full (benchmark protocol) or quick (exploration)")
    a = ap.parse_args()
    if a.consolidate:
        return consolidate(a.scheme, a.profile)
    from joblib import Parallel, delayed
    mcfg = yaml.safe_load(open(ROOT / "config" / "models.yaml"))
    base_seed = yaml.safe_load(open(ROOT / "config" / "base.yaml"))["seeds"]["global"]
    reps = a.reps or mcfg["representations"]
    fams = a.families or list(mcfg["families"])
    split = load_split(a.scheme)
    folds = [(r, f, g.loc[g.role.eq("train"), "record_id"].to_numpy(),
              g.loc[g.role.eq("test"), "record_id"].to_numpy())
             for (r, f), g in split.groupby(["repeat", "fold"], sort=False) if r in a.repeats]
    # slow families first so the tail of the run is short tasks
    order = {"svr": 0, "rf": 1, "lgbm": 2, "ridge": 3}
    if a.selected:
        a.cells = yaml.safe_load(open(ROOT / "config" / "selected.yaml"))["cells"]
    pairs = ([tuple(c.split("|")[:2]) for c in a.cells] if a.cells
             else [(rep, fam) for fam in fams for rep in reps])
    cap = mcfg["profiles"][a.profile]["svr_max_features"]
    if cap:
        sample = load_clean().head(200)
        wide = {rep for rep, fam in pairs if fam == "svr" and feature_dim(rep, sample) > cap}
        if wide:
            print(f"profile {a.profile}: SVR skipped on {sorted(wide)} (> {cap} features)", flush=True)
        pairs = [(rep, fam) for rep, fam in pairs if not (fam == "svr" and rep in wide)]
    pairs.sort(key=lambda p: order.get(p[1], 9))
    tasks = [(rep, fam, r, f, tr, te) for rep, fam in pairs for (r, f, tr, te) in folds]
    print(f"{len(tasks)} tasks on {a.workers} workers", flush=True)
    for msg in Parallel(n_jobs=a.workers, return_as="generator_unordered")(
            delayed(run_task)(a.scheme, rep, fam, r, f, tr, te, mcfg, base_seed, a.profile)
            for rep, fam, r, f, tr, te in tasks):
        print(msg, flush=True)
    consolidate(a.scheme, a.profile)


if __name__ == "__main__":
    main()
