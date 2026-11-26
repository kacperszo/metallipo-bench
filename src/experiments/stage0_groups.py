"""Stage 0: grouping keys, coordination numbers and threshold candidates.

Usage: python -I src/experiments/stage0_groups.py data/raw/MetalLipoDB.csv results/tables/stage0
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.chem import is_metal_atom  # noqa: E402
from src.data.load import load_raw  # noqa: E402


def components(keys_list):
    """Union-find over rows: rows sharing any key in any of the key columns are joined."""
    n = len(keys_list[0])
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for keys in keys_list:
        first = {}
        for i, k in enumerate(keys):
            if k in first:
                ra, rb = find(i), find(first[k])
                if ra != rb:
                    parent[rb] = ra
            else:
                first[k] = i
    roots = [find(i) for i in range(n)]
    ids = {r: j for j, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def size_stats(groups, label):
    s = pd.Series(groups).value_counts()
    return dict(key=label, n_groups=int(s.size), largest=int(s.iloc[0]),
                second=int(s.iloc[1]), top5_share_pct=round(100 * s.head(5).sum() / s.sum(), 1),
                singletons=int((s == 1).sum()))


def main(csv, out):
    out = Path(out)
    df = load_raw(csv)
    st = pd.read_parquet(out / "stage0_entries.parquet")
    df = df.merge(st, on=["record_id", "metal", "complex_charge", "type_authors", "doi"])
    summary = {}

    # ---- article grouping variants
    ci = df["counterion"].fillna("none")
    g_doi = df["doi"].to_numpy()
    g_comp_complex = components([g_doi, df["smiles_complex"].to_numpy()])
    g_comp_pair = components([g_doi, (df["smiles_complex"] + "|" + ci).to_numpy()])
    rows = [size_stats(g_doi, "doi"),
            size_stats(g_comp_complex, "doi components via shared smiles_complex (authors)"),
            size_stats(g_comp_pair, "doi components via shared complex+counterion"),
            size_stats(df["scaffold_key"].to_numpy(), "ligand-set Murcko key"),
            size_stats(df["scaffold_key_largest"].to_numpy(), "largest-ligand Murcko key")]
    pd.DataFrame(rows).to_csv(out / "group_keys.csv", index=False)
    comp = pd.Series(g_comp_complex)
    big = comp.value_counts().index[0]
    summary["largest_component_dois"] = int(df.loc[comp.eq(big).to_numpy(), "doi"].nunique())
    summary["largest_component_metals"] = df.loc[comp.eq(big).to_numpy(), "metal"].value_counts().head(5).to_dict()
    # how many test rows in a DOI-only split share an identical complex with training data
    summary["rows_whose_complex_appears_in_another_article"] = int(
        df.groupby("smiles_complex")["doi"].transform("nunique").gt(1).sum())

    # ---- coordination numbers (metal centres in mononuclear entries)
    cn_rows = []
    for smi, metal, ncls in df.drop_duplicates("smiles_complex")[["smiles_complex", "metal", "nuclearity_class"]].itertuples(index=False):
        m = Chem.MolFromSmiles(smi)
        for a in m.GetAtoms():
            if is_metal_atom(a):
                donors = [n for n in a.GetNeighbors() if not is_metal_atom(n)]
                # hapticity: donors that are bonded to each other (eta-rings) count as one site
                sites = len(donors)
                donor_idx = {n.GetIdx() for n in donors}
                adj = {i: {n.GetIdx() for n in m.GetAtomWithIdx(i).GetNeighbors()} & donor_idx for i in donor_idx}
                seen, n_sites = set(), 0
                for i in donor_idx:
                    if i in seen:
                        continue
                    n_sites += 1
                    stack = [i]
                    while stack:
                        j = stack.pop()
                        if j in seen:
                            continue
                        seen.add(j)
                        stack.extend(adj[j] - seen)
                cn_rows.append(dict(metal=a.GetSymbol(), ox=a.GetFormalCharge(),
                                    n_donor_atoms=sites, n_sites=n_sites,
                                    hapto=sites != n_sites, nuclearity_class=ncls))
    cn = pd.DataFrame(cn_rows)
    cn.to_csv(out / "coordination_centres.csv", index=False)
    mono = cn[cn["nuclearity_class"].eq("mononuclear")]
    summary["mono_centres"] = len(mono)
    summary["mono_n_sites_distribution"] = mono["n_sites"].value_counts().sort_index().to_dict()
    summary["mono_hapto_centres"] = int(mono["hapto"].sum())
    summary["mono_octahedral_like_6_sites_no_hapto"] = int((mono["n_sites"].eq(6) & ~mono["hapto"]).sum())
    ox = cn.groupby("metal")["ox"].agg(lambda s: dict(s.value_counts().sort_index()))
    ox.rename("formal_charge_counts").reset_index().to_csv(out / "oxidation_states_by_metal.csv", index=False)

    # ---- LOMO / block thresholds
    single = df[~df["metal"].str.contains("-")]
    cnt = single["metal"].value_counts()
    for t in (10, 20, 30, 50):
        summary[f"metals_with_>={t}_single_metal_rows"] = int((cnt >= t).sum())
    summary["metals_below_20"] = cnt[cnt < 20].to_dict()

    # ---- censored values
    summary["censored_by_relation"] = df["value_relation"].value_counts().to_dict()

    # ---- noise floor: pairwise vs. single-measurement scale (Gaussian assumption)
    nf = pd.read_csv(out / "noise_floor.csv")
    d = float(nf.loc[0, "mean_abs_diff"])
    sigma = d * np.sqrt(np.pi) / 2  # E|X-Y| = 2*sigma/sqrt(pi) for iid N(0, sigma^2)
    summary["noise_pairwise_mean_abs_diff"] = round(d, 3)
    summary["noise_implied_sigma_single"] = round(sigma, 3)
    summary["noise_implied_MAE_of_perfect_model"] = round(sigma * np.sqrt(2 / np.pi), 3)

    # ---- labelled logP vs condition-derived classes
    pH = pd.to_numeric(df["pH"], errors="coerce")
    charged = df["complex_charge"].ne("0")
    buffered = ~df["buffer_class"].isin(["absent"]) & df["buffer_class"].notna()
    cls = np.select([~charged & ~buffered & pH.isna(), ~charged & (buffered | pH.notna()),
                     charged & ~buffered & pH.isna(), charged],
                    ["neutral/unbuffered", "neutral/buffered-or-pH", "charged/unbuffered",
                     "charged/buffered-or-pH"], "other")
    df["condition_class"] = cls
    pd.crosstab(df["condition_class"], df["type_authors"], margins=True).to_csv(
        out / "type_vs_condition_class.csv")
    # metals where logD dominates
    pd.crosstab(df["metal"], df["type_authors"]).assign(
        logD_share=lambda t: (t["logD"] / t.sum(axis=1)).round(2)).sort_values(
        "logD_share", ascending=False).to_csv(out / "type_by_metal.csv")

    (out / "groups_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.crosstab(df["condition_class"], df["type_authors"], margins=True))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
