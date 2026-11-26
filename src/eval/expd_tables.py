"""Experiment D tables and figure from results/predictions/expD/expD_<scheme>.parquet.
Called by src/eval/make_tables.py. Statistical unit: the article (series); one MAE per article,
averaged over its scored rows and the 20 anchor draws.
Writes results/tables/expD_summary.csv, expD_vs_offset.csv; results/figures/expD_<base>.png/.svg
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.noise import label
from src.eval.stats import cluster_bootstrap_mae, holm, paired_delta

COLORS = {"offset": "#257de0", "eb": "#f47230", "delta": "#00b894", "res_knn": "#ee7fac"}
MARKERS = {"offset": "o", "eb": "s", "delta": "D", "res_knn": "^"}
NAMES = {"offset": "anchor offset", "eb": "empirical-Bayes intercept", "delta": "Δ-learning",
         "res_knn": "residual kNN", "none": "no anchoring"}


def _groups(d):
    e = d.assign(ae=(d.y_true - d.y_pred).abs())
    g = e.groupby("doi")["ae"].agg(["sum", "count"])
    g["mae"] = g["sum"] / g["count"]
    return g


def run(pred_path, tables, figs, fl, n_boot, seed):
    d = pd.read_parquet(pred_path)
    summ, comp = [], []
    for (pop, base), x in d[d.base.ne("-")].groupby(["population", "base"]):
        ref = d[(d.population == pop) & (d.method == "B2_oracle")]
        g_ref = _groups(ref)
        pt, lo, hi = cluster_bootstrap_mae(g_ref, n_boot, seed)
        summ.append({"population": pop, "base": base, "method": "B2_oracle (all other rows)", "k": "all",
                     "n_articles": len(g_ref), "n_scored_rows_per_draw": int(len(ref) / ref.draw.nunique()),
                     "MAE": pt, "ci_lo": lo, "ci_hi": hi, "noise_label": label(pt, fl),
                     "ci_hi_below_floor": hi < fl["published"]})
        fam = []
        for (m, k), y in x.groupby(["method", "k"]):
            g = _groups(y)
            pt, lo, hi = cluster_bootstrap_mae(g, n_boot, seed)
            summ.append({"population": pop, "base": base, "method": m, "k": k, "n_articles": len(g),
                         "n_scored_rows_per_draw": int(len(y) / y.draw.nunique()), "MAE": pt,
                         "ci_lo": lo, "ci_hi": hi, "noise_label": label(pt, fl),
                         "ci_hi_below_floor": hi < fl["published"]})
            if m not in ("offset", "none"):
                off = _groups(x[(x.method == "offset") & (x.k == k)])
                fam.append({"population": pop, "base": base, "k": k, "method": m, "vs": "offset",
                            **paired_delta(g, off, n_boot, seed)})
        fam = pd.DataFrame(fam)
        if len(fam):
            fam["p_holm"] = holm(fam["wilcoxon_p"].to_numpy())
            fam["ci_excludes_0"] = ~((fam.ci_lo <= 0) & (0 <= fam.ci_hi))
            comp.append(fam)
    S = pd.DataFrame(summ)
    S.round(4).to_csv(tables / "expD_summary.csv", index=False)
    C = pd.concat(comp, ignore_index=True) if comp else pd.DataFrame()
    C.round(4).to_csv(tables / "expD_vs_offset.csv", index=False)
    for base in S.base.unique():
        _figure(S[(S.base == base) & (S.population == "P6")], base, fl, figs)
    return S, C


def _figure(S, base, fl, figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if S.empty:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    none = S[S.method.eq("none")]["MAE"].iloc[0]
    ref = S[S.method.str.startswith("B2")]["MAE"].iloc[0]
    ends = []
    for m in ["offset", "eb", "delta", "res_knn"]:
        t = S[S.method.eq(m)].copy()
        t["k"] = t["k"].astype(int)
        t = t.sort_values("k")
        xs, ys = [0] + t.k.tolist(), [none] + t.MAE.tolist()
        ax.plot(xs, ys, "-", color=COLORS[m], lw=2, marker=MARKERS[m], ms=8, mec="white", mew=2)
        ends.append((m, xs[-1], ys[-1]))
    from src.eval.make_tables import repel
    for (m, xe, _), y in zip(ends, repel([e[2] for e in ends], 0.012)):
        ax.text(xe + 0.15, y, NAMES[m], va="center", fontsize=8, color="#191919")
    ax.axhline(fl["published"], color="#666666", lw=1, ls="--")
    ax.text(0, fl["published"] - 0.012, f"noise floor {fl['published']}", fontsize=8, color="#666666", va="top")
    ax.axhline(ref, color="#191919", lw=1, ls=":")
    ax.text(0, ref + 0.006, f"article-mean oracle {ref:.3f}", fontsize=8, color="#666666", va="bottom")
    ax.set_xticks([0, 1, 2, 3, 5])
    ax.set_xlim(-0.2, 7.3)
    ax.set_xlabel("anchors per series, k", color="#191919")
    ax.set_ylabel("MAE on non-anchor rows (log units)", color="#191919")
    ax.set_title(f"Series calibration on {base}\n(P6: articles with ≥ 6 rows, same scored rows for every k)",
                 loc="left", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    safe = base.replace("|", "__").replace("+", "_")
    for ext in ("png", "svg"):
        fig.savefig(Path(figs) / f"expD_{safe}.{ext}", dpi=200)
    plt.close(fig)
