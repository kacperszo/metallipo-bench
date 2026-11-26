"""Regenerate every results table and figure from stored raw predictions (the single source).

Reads  results/predictions/<family>__<scheme>.parquet   (baselines, sweep, expC, ...)
Writes results/tables/
  metrics_summary.csv  scheme x method x scope: MAE (+cluster-bootstrap CI over the statistical unit),
                       fold mean/SD, RMSE, R2, Spearman, coverage, noise-floor label
  pairwise.csv         curated paired comparisons on row-aligned data: dMAE + cluster-bootstrap CI,
                       Wilcoxon over groups, Holm within (scheme, scope)
  contrasts.csv        headline contrasts: best organic vs best metal-aware vs best hybrid (vs context-only)
  friedman.csv         Friedman over groups, all non-oracle methods, rows common to all
  cd_ranks.csv         average ranks over groups (sweep cells) and the Nemenyi critical difference
  per_unit.csv         S3/S5 per held-out metal/group, small cells flagged
  summary.md           digest quoted by the stage reports
       results/figures/  cd_<scheme>.png/.svg, mae_grid_<scheme>.png/.svg
Scopes: own = rows the method defines; common = rows every non-oracle method defines (in the
repeats they all ran); full = all rows, undefined rows filled with the same-fold B1 prediction.
Usage: python -I src/eval/make_tables.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.splits import load_clean, load_config  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.noise import floors, label  # noqa: E402
from src.eval.scopes import KEY, with_scopes  # noqa: E402
from src.eval.stats import (cluster_bootstrap_mae, friedman, group_abs_errors,  # noqa: E402
                            holm, paired_delta)

SCOPES = ["own", "common", "full"]
ORACLES = {"B2_article_mean_oracle"}
BASELINES = {"B0_global_mean", "B1_per_metal_mean", "B2_article_mean_oracle",
             "B3_ligand_crippen_calibrated"}
FAMILY_COLOR = {"organic": "#257de0", "metal-aware": "#f47230", "hybrid": "#00b894",
                "context": "#666666", "baseline": "#191919"}  # validated categorical slots 1-3


def family_of(method):
    if method in BASELINES:
        return "baseline"
    from src.repr.representations import FAMILY
    return FAMILY.get(method.split("|")[0], "other")


def load_predictions(pred_dir):
    files = sorted(Path(pred_dir).glob("*__S*.parquet"))
    if not files:
        raise FileNotFoundError(f"no predictions in {pred_dir}")
    cols = ["scheme", "repeat", "fold", "method", "record_id", "y_true", "y_pred", "defined", "fallback_used"]
    return pd.concat([pd.read_parquet(f)[cols] for f in files], ignore_index=True)


def summarise(d, unit, n_boot, seed, fl):
    rep = d.groupby("repeat").apply(lambda g: pd.Series(
        {"MAE": M.mae(g.y_true, g.y_hat), "RMSE": M.rmse(g.y_true, g.y_hat),
         "R2": M.r2(g.y_true, g.y_hat), "n": len(g)}), include_groups=False)
    fold = d.groupby(["repeat", "fold"]).apply(lambda g: pd.Series(
        {"MAE": M.mae(g.y_true, g.y_hat), "Spearman": M.spearman(g.y_true, g.y_hat)}),
        include_groups=False)
    g = group_abs_errors(d, unit)
    _, lo, hi = cluster_bootstrap_mae(g, n_boot, seed)
    n = rep["n"].astype(int)
    out = {"n_rows_per_repeat": int(n.iloc[0]) if n.nunique() == 1 else f"{n.min()}-{n.max()}",
           "n_groups": len(g), "n_repeats": int(d["repeat"].nunique()),
           "MAE": rep["MAE"].mean(), "MAE_ci_lo": lo, "MAE_ci_hi": hi,
           "MAE_repeat_sd": rep["MAE"].std(ddof=1) if len(rep) > 1 else np.nan,
           "MAE_fold_mean": fold["MAE"].mean(), "MAE_fold_sd": fold["MAE"].std(ddof=1),
           "RMSE": rep["RMSE"].mean(), "R2": rep["R2"].mean(),
           "Spearman_fold_mean": fold["Spearman"].mean(),
           "n_imputed_per_repeat": int(d["imputed"].sum() / d["repeat"].nunique())}
    out["noise_label"] = label(out["MAE"], fl)
    return out


def aligned_pair(sc, a, b, scope, unit):
    """Group tables of a and b on exactly the rows both have in this scope."""
    src = "own" if scope == "pair-common" else "full"
    da = sc[(sc.method == a) & (sc.scope == src)]
    db = sc[(sc.method == b) & (sc.scope == src)]
    keys = da[KEY].merge(db[KEY], on=KEY)
    da, db = da.merge(keys, on=KEY), db.merge(keys, on=KEY)
    return group_abs_errors(da, unit), group_abs_errors(db, unit), len(keys)


def cd_analysis(sc, methods, unit):
    """Average ranks over groups on rows every method in `methods` defines."""
    d = sc[sc.method.isin(methods) & sc.scope.eq("own")]
    keys = d.groupby(KEY)["method"].nunique()
    keys = keys[keys.eq(len(methods))].reset_index()[KEY]
    d = d.merge(keys, on=KEY)
    mat = pd.DataFrame({m: group_abs_errors(x, unit)["mae"] for m, x in d.groupby("method")})
    ranks = mat.rank(axis=1, method="average").mean()
    from scipy.stats import friedmanchisquare, studentized_range
    k, n = mat.shape[1], mat.shape[0]
    q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * n))
    fr = friedmanchisquare(*[mat[c].to_numpy() for c in mat])
    return ranks.sort_values(), cd, n, float(fr.pvalue), len(keys)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors="#666666", labelcolor="#191919")


def figure_cd(ranks, cd, n, scheme, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(ranks) + 1.4))
    y = np.arange(len(ranks))[::-1]
    for yi, (m, r) in zip(y, ranks.items()):
        fam = family_of(m)
        ax.plot([r], [yi], "o", ms=8, color=FAMILY_COLOR[fam], mec="white", mew=2)
        ax.text(r + 0.25, yi, m.replace("|", " · "), va="center", fontsize=8, color="#191919")
    best = ranks.iloc[0]
    ax.axvspan(best, best + cd, color="#257de0", alpha=0.08, lw=0)
    ax.set_ylim(-0.8, len(ranks) - 0.2)
    ax.set_yticks([])
    ax.set_xlabel(f"average rank over groups (lower is better). Shaded: within the Nemenyi CD of the best "
                  f"({cd:.2f} ranks, n = {n} groups)", color="#191919", fontsize=8)
    ax.set_xlim(ranks.min() - 1, ranks.max() + 9)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    for fam in ["organic", "metal-aware", "hybrid", "context"]:
        ax.plot([], [], "o", color=FAMILY_COLOR[fam], label=fam, ms=7)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"{scheme}: critical-difference ranking (scope-common)", loc="left", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"cd_{scheme}.{ext}", dpi=200)
    plt.close(fig)


def figure_grid(S, scheme, fl, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    t = S[(S.scheme == scheme) & (S.scope == "common") & S.method.str.contains(r"\|")].copy()
    if t.empty:
        return
    t["rep"] = t.method.str.split("|").str[0]
    t["model"] = t.method.str.split("|").str[1:].str.join("|")
    grid = t.pivot(index="rep", columns="model", values="MAE")
    grid = grid.loc[grid.min(axis=1).sort_values().index]
    cmap = LinearSegmentedColormap.from_list("blue", ["#e6f0fb", "#0f4c8a"])  # single hue, light->dark
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(grid) + 1.3))
    v = grid.to_numpy()
    im = ax.imshow(-v, cmap=cmap, aspect="auto")  # darker = lower MAE (better)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                dark = (-v[i, j] - np.nanmin(-v)) / (np.nanmax(-v) - np.nanmin(-v) + 1e-9) > 0.55
                ax.text(j, i, f"{v[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if dark else "#191919")
            else:
                ax.text(j, i, "not run", ha="center", va="center", fontsize=7, color="#999999")
    ax.set_xticks(range(v.shape[1]), grid.columns)
    ax.set_yticks(range(v.shape[0]), grid.index)
    ax.tick_params(length=0, labelcolor="#191919")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"{scheme}: MAE (log units), scope-common; darker = lower. "
                 f"Noise floor {fl['published']}", loc="left", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"mae_grid_{scheme}.{ext}", dpi=200)
    plt.close(fig)


def repel(values, gap):
    """Spread label y-positions so neighbours are at least `gap` apart (order preserved)."""
    order = np.argsort(values)
    pos = np.asarray(values, float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


SHORT = {"S0": "random*", "S1": "unseen\narticles", "S2": "unseen\nscaffolds", "S3": "leave-one-\nmetal-out",
         "S4": "time*", "S5": "leave-one-\ngroup-out"}


def figure_degradation(S, splits, fl, out):
    """Experiment C: MAE (scope-full) of the selected cells and baselines across S0-S5."""
    sel = ROOT / "config" / "selected.yaml"
    if not sel.exists():
        return
    import yaml
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = yaml.safe_load(open(sel))["cells"]
    order = ["S0", "S2", "S1", "S4", "S5", "S3"]  # roughly increasing distance from training data
    order = [s for s in order if s in set(S.scheme)]
    t = S[S.scope.eq("full")]
    have = t.groupby("method")["scheme"].nunique()
    cells = [c for c in cells if have.get(c, 0) == len(order)]
    if not cells:
        return
    series = [(c, ["#257de0", "#f47230", "#00b894", "#f2a600"][i], "o") for i, c in enumerate(cells)]
    series += [("B1_per_metal_mean", "#666666", "s"), ("B3_ligand_crippen_calibrated", "#999999", "^"),
               ("B2_article_mean_oracle", "#191919", "D")]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(order))
    last = []
    for i, (m, col, mk) in enumerate(series):
        r = t[t.method.eq(m)].set_index("scheme").reindex(order)
        off = (i - len(series) / 2) * 0.05
        ax.errorbar(x + off, r.MAE, yerr=[r.MAE - r.MAE_ci_lo, r.MAE_ci_hi - r.MAE], color=col, lw=2,
                    marker=mk, ms=7, mec="white", mew=1.5, capsize=0, elinewidth=1)
        last.append(r.MAE.iloc[-1])
    for (m, col, mk), y in zip(series, repel(last, 0.022)):
        ax.plot([x[-1] + 0.32], [y], mk, color=col, ms=6, mec="white", mew=1, clip_on=False)
        ax.text(x[-1] + 0.45, y, m.replace("|quick", "").replace("|", " · "), fontsize=7.5,
                va="center", color="#191919")
    ax.axhline(fl["published"], color="#666666", lw=1, ls="--")
    ax.text(x[1] + 0.5, fl["published"] - 0.01, f"noise floor {fl['published']}", fontsize=8,
            color="#666666", va="top")
    ax.set_xticks(x, [f"{s}\n{SHORT.get(s, s)}" for s in order], fontsize=8)
    ax.set_xlim(-0.5, len(order) + 2.2)
    ax.set_ylabel("MAE, scope-full (log units); bars: 95% cluster-bootstrap CI", fontsize=8)
    ax.set_title("Experiment C: degradation across splits, quick profile (* provisional split definition)",
                 loc="left", fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"expC_degradation.{ext}", dpi=200)
    plt.close(fig)


def main():
    base, splits = load_config()
    n_boot, seed = base["n_bootstrap"], base["seeds"]["bootstrap"]
    fl = floors()
    meta = load_clean(base).set_index("record_id")
    pred = load_predictions(ROOT / base["paths"]["predictions"])
    out = ROOT / "results" / "tables"
    figs = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    for old in list(figs.glob("*.png")) + list(figs.glob("*.svg")):
        old.unlink()  # every figure is regenerated below; nothing stale survives

    summ, pair, fried, unit_rows, contrasts, cds = [], [], [], [], [], []
    for scheme, ps in pred.groupby("scheme", sort=True):
        unit = splits["stat_unit"][scheme]
        sc = with_scopes(ps, exclude_from_common=ORACLES)
        if unit != "fold":
            sc[unit] = meta.loc[sc["record_id"], unit].to_numpy()
        for (method, scope), d in sc.groupby(["method", "scope"], sort=True):
            if not d.empty:
                summ.append({"scheme": scheme, "scheme_name": splits["schemes"][scheme]["name"],
                             "provisional": splits["schemes"][scheme].get("provisional", False),
                             "method": method, "family": family_of(method), "scope": scope,
                             "stat_unit": unit, **summarise(d, unit, n_boot, seed, fl)})
        S_s = pd.DataFrame([r for r in summ if r["scheme"] == scheme])
        methods = sorted(ps["method"].unique())
        cells = [m for m in methods if "|" in m]
        # ---- curated comparison family
        pairs = list(itertools.combinations(sorted(BASELINES & set(methods)), 2))
        pairs += [(c, b) for c in cells for b in ("B1_per_metal_mean", "B3_ligand_crippen_calibrated")
                  if b in methods]
        best = {}
        com = S_s[S_s.scope.eq("common") & S_s.method.isin(cells)]
        for fam in ["organic", "metal-aware", "hybrid", "context"]:
            f = com[com.family.eq(fam)]
            if len(f):
                best[fam] = f.sort_values("MAE").iloc[0]["method"]
        heads = [(best[a], best[b], f"best {a} vs best {b}") for a, b in
                 [("organic", "metal-aware"), ("organic", "hybrid"), ("metal-aware", "hybrid"),
                  ("organic", "context"), ("metal-aware", "context"), ("hybrid", "context")]
                 if a in best and b in best]
        for scope in ["pair-common", "full"]:
            fam_rows = []
            for a, b in pairs + [(x, y) for x, y, _ in heads]:
                ga, gb, n_rows = aligned_pair(sc, a, b, scope, unit)
                fam_rows.append({"scheme": scheme, "scope": scope, "method_a": a, "method_b": b,
                                 "n_rows": n_rows, **paired_delta(ga, gb, n_boot, seed)})
            fam_rows = pd.DataFrame(fam_rows).drop_duplicates(["method_a", "method_b"])
            fam_rows["p_holm"] = holm(fam_rows["wilcoxon_p"].to_numpy())
            fam_rows["ci_excludes_0"] = ~((fam_rows.ci_lo <= 0) & (0 <= fam_rows.ci_hi))
            pair.append(fam_rows)
            for a, b, name in heads:
                r = fam_rows[(fam_rows.method_a == a) & (fam_rows.method_b == b)].iloc[0].to_dict()
                contrasts.append({"contrast": name, **r})
        # ---- Friedman over all non-oracle methods on rows common to all
        for scope in ["common", "full"]:
            d = sc[sc.scope.eq(scope) & ~sc.method.isin(ORACLES)]
            keys = d.groupby(KEY)["method"].nunique()
            keys = keys[keys.eq(d.method.nunique())].reset_index()[KEY]
            d = d.merge(keys, on=KEY)
            gts = {m: group_abs_errors(x, unit) for m, x in d.groupby("method")}
            fried.append({"scheme": scheme, "scope": scope, "methods": len(gts), "n_rows": len(keys),
                          **friedman(gts)})
        # ---- critical-difference ranking of the sweep cells
        if len(cells) >= 3 and unit != "fold":
            ranks, cd, n, p, n_rows = cd_analysis(sc, cells, unit)
            cds.append(pd.DataFrame({"scheme": scheme, "method": ranks.index, "family":
                                     [family_of(m) for m in ranks.index], "avg_rank": ranks.values,
                                     "cd_nemenyi": cd, "n_groups": n, "n_rows": n_rows,
                                     "friedman_p": p}))
            figure_cd(ranks, cd, n, scheme, figs)
        # ---- per held-out unit
        if scheme in ("S3", "S5"):
            inner = splits["within_unit_bootstrap"]
            full = sc[sc["scope"].eq("full")].copy()
            full[inner] = meta.loc[full["record_id"], inner].to_numpy()
            for (fold, method), d in full.groupby(["fold", "method"]):
                g = group_abs_errors(d, inner)
                point, lo, hi = cluster_bootstrap_mae(g, n_boot, seed)
                own = d["defined"]
                unit_rows.append({
                    "scheme": scheme, "held_out": fold, "method": method, "n_test": len(d),
                    "n_test_articles": len(g), "MAE_full": point, "ci_lo": lo, "ci_hi": hi,
                    "n_imputed": int((~own).sum()),
                    "MAE_own": M.mae(d.y_true[own], d.y_hat[own]) if own.any() else np.nan,
                    "small_cell": len(d) < splits["small_cell_rows"] or len(g) < 5,
                    "noise_label": label(point, fl)})

    S = pd.DataFrame(summ)
    for k in ("published", "reestimated", "perfect_model"):
        S[f"floor_{k}"] = fl[k]
    S.round(4).to_csv(out / "metrics_summary.csv", index=False)
    P = pd.concat(pair, ignore_index=True)
    P.round(4).to_csv(out / "pairwise.csv", index=False)
    C = pd.DataFrame(contrasts, columns=["contrast", "scheme", "scope", "method_a", "method_b", "n_rows",
                                         "n_groups", "delta_mae", "ci_lo", "ci_hi", "wilcoxon_p",
                                         "p_holm", "ci_excludes_0"])
    C.round(4).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(fried).round(5).to_csv(out / "friedman.csv", index=False)
    CD = pd.concat(cds, ignore_index=True) if cds else pd.DataFrame()
    CD.round(4).to_csv(out / "cd_ranks.csv", index=False)
    pd.DataFrame(unit_rows).round(4).to_csv(out / "per_unit.csv", index=False)
    for scheme in S.scheme.unique():
        figure_grid(S, scheme, fl, figs)
    figure_degradation(S, splits, fl, figs)

    # ---- Experiment D (series calibration), if run
    D = None
    for f in sorted((ROOT / base["paths"]["predictions"] / "expD").glob("expD_*.parquet")):
        from src.eval.expd_tables import run as run_expd
        D, _ = run_expd(f, out, figs, fl, n_boot, seed)

    # ---- digest
    lines = ["# Results digest (generated by src/eval/make_tables.py; do not edit)", "",
             f"Noise floor: published {fl['published']}; re-estimated {fl['reestimated']} "
             f"(95% CI {fl['reestimated_ci'][0]}-{fl['reestimated_ci'][1]}); implied perfect-model MAE "
             f"{fl['perfect_model']}.", ""]
    for scope in SCOPES:
        t = S[S["scope"].eq(scope)].pivot_table(index="method", columns="scheme", values="MAE")
        lines += [f"## MAE, scope-{scope}", "", t.round(3).to_markdown(), ""]
    if len(C):
        lines += ["## Headline contrasts", "", C[["scheme", "scope", "contrast", "method_a", "method_b",
                                                 "n_groups", "delta_mae", "ci_lo", "ci_hi", "p_holm"]]
                  .round(3).to_markdown(index=False), ""]
    if D is not None:
        t = D[D.population.eq("P4")].pivot_table(index=["base", "method"], columns="k", values="MAE",
                                                  aggfunc="first")
        lines += ["## Experiment D, P4 (articles with >= 4 rows), MAE on non-anchor rows", "",
                  t.round(3).to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
