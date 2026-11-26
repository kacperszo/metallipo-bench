"""Split generation (S0-S5), serialised to data/splits/ so every experiment uses identical folds.

File format (one parquet per scheme, long form):
    scheme, repeat, fold, record_id, role   with role in {"train", "test"}
A record absent from a (repeat, fold) is excluded from that fold (S3/S5/S4 drop rows from
training to prevent leakage). `manifest.json` stores sha256 of every file plus fold sizes.

Usage: python -I src/data/splits.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# grouping key used for *inner* (tuning) CV inside each scheme's training part
INNER_GROUP_KEY = {"S0": "compound_key", "S1": "article_component", "S2": "scaffold_key",
                   "S3": "article_component", "S4": "article_component", "S5": "article_component"}


def load_config():
    base = yaml.safe_load(open(ROOT / "config" / "base.yaml"))
    splits = yaml.safe_load(open(ROOT / "config" / "splits.yaml"))
    return base, splits


def load_clean(base=None):
    base = base or load_config()[0]
    df = pd.read_parquet(ROOT / base["paths"]["processed"] / "metallipo_clean.parquet")
    return df[df["included"]].reset_index(drop=True)


def grouped_kfold(groups, k, seed):
    """Fold id per row. Groups never straddle folds. Groups are visited in random order
    (large groups first, so they spread over folds) and each goes to the currently
    smallest fold, which keeps fold sizes balanced."""
    rng = np.random.default_rng(seed)
    keys, inverse, sizes = np.unique(np.asarray(groups, dtype=str), return_inverse=True,
                                     return_counts=True)
    order = rng.permutation(len(keys))
    big = sizes[order] > len(groups) / (4 * k)
    order = np.concatenate([order[big][np.argsort(-sizes[order][big], kind="stable")], order[~big]])
    fold_of_group = np.empty(len(keys), dtype=int)
    load = np.zeros(k, dtype=int)
    for g in order:
        f = int(np.argmin(load))
        fold_of_group[g] = f
        load[f] += sizes[g]
    return fold_of_group[inverse]


def unit_sets(df, unit):
    if unit == "metal":
        return df["metal"].str.split("-").map(frozenset)
    if unit == "periodic_group":
        return df["periodic_groups"].str.split("+").map(frozenset)
    raise ValueError(unit)


def leave_unit_out(df, unit, min_rows):
    """Yield (unit, train_mask, test_mask)."""
    units = unit_sets(df, unit)
    single = units.map(len).eq(1)
    counts = units[single].map(lambda s: next(iter(s))).value_counts()
    for u in sorted(counts[counts >= min_rows].index, key=lambda x: (-counts[x], x)):
        contains = units.map(lambda s, u=u: u in s).to_numpy()
        test = contains & single.to_numpy()
        test_components = set(df.loc[test, "article_component"])
        linked = df["article_component"].isin(test_components).to_numpy()
        train = ~contains & ~linked
        yield u, train, test


def build_scheme(df, sid, spec, cfg):
    rec = df["record_id"].to_numpy()
    parts = []
    if spec["kind"] == "grouped_kfold":
        base_seed = cfg["seeds"]["splits"]
        for r in range(cfg["_splits"]["n_repeats"]):
            fold = grouped_kfold(df[spec["group_key"]].to_numpy(), cfg["_splits"]["n_folds"],
                                 seed=base_seed + 1000 * int(sid[1]) + r)
            for f in range(cfg["_splits"]["n_folds"]):
                test = fold == f
                parts.append(pd.DataFrame({"repeat": r, "fold": str(f), "record_id": rec,
                                           "role": np.where(test, "test", "train")}))
    elif spec["kind"] == "leave_unit_out":
        for u, train, test in leave_unit_out(df, spec["unit"], cfg["_splits"]["min_held_out_rows"]):
            keep = train | test
            parts.append(pd.DataFrame({"repeat": 0, "fold": str(u), "record_id": rec[keep],
                                       "role": np.where(test[keep], "test", "train")}))
    elif spec["kind"] == "time":
        test = df["year"].to_numpy() > spec["train_max_year"]
        parts.append(pd.DataFrame({"repeat": 0, "fold": f"<= {spec['train_max_year']}",
                                   "record_id": rec, "role": np.where(test, "test", "train")}))
    else:
        raise ValueError(spec["kind"])
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "scheme", sid)
    return out


def load_split(sid):
    base, _ = load_config()
    return pd.read_parquet(ROOT / base["paths"]["splits"] / f"{sid}.parquet")


def iter_folds(sid):
    """Yield (repeat, fold, train_record_ids, test_record_ids) from the serialised split."""
    s = load_split(sid)
    for (r, f), g in s.groupby(["repeat", "fold"], sort=False):
        yield r, f, g.loc[g["role"].eq("train"), "record_id"].to_numpy(), \
            g.loc[g["role"].eq("test"), "record_id"].to_numpy()


def inner_group_folds(train_df, sid, k, seed):
    """Inner grouped folds for tuning, computed on training rows only."""
    return grouped_kfold(train_df[INNER_GROUP_KEY[sid]].astype(str).to_numpy(), k, seed)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    base, splits = load_config()
    cfg = dict(base, _splits=splits)
    df = load_clean(base)
    out = ROOT / base["paths"]["splits"]
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"n_rows": len(df), "config": splits, "seed": base["seeds"]["splits"], "schemes": {}}
    for sid, spec in splits["schemes"].items():
        s = build_scheme(df, sid, spec, cfg)
        path = out / f"{sid}.parquet"
        s.to_parquet(path, index=False)
        sizes = (s[s["role"].eq("test")].groupby(["repeat", "fold"], sort=False).size())
        train_sizes = (s[s["role"].eq("train")].groupby(["repeat", "fold"], sort=False).size())
        manifest["schemes"][sid] = {
            "name": spec["name"], "provisional": spec.get("provisional", False),
            "sha256": sha256(path), "n_folds_total": int(sizes.size),
            "test_size_min": int(sizes.min()), "test_size_max": int(sizes.max()),
            "train_size_min": int(train_sizes.min()), "train_size_max": int(train_sizes.max()),
            "folds": {f"{r}/{f}": [int(train_sizes[(r, f)]), int(n)] for (r, f), n in sizes.items()}
            if spec["kind"] != "grouped_kfold" else "see parquet",
        }
        print(sid, spec["name"], {k: v for k, v in manifest["schemes"][sid].items() if k != "folds"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


if __name__ == "__main__":
    main()
