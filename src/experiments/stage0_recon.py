"""Stage 0 reconnaissance: characterise MetalLipoDB as it actually is.

Usage: python -I -m src.experiments.stage0_recon data/raw/MetalLipoDB.csv results/tables/stage0
(run from the project root; the CSV path is an argument, never imported from).
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.chem import (PIPELINES, block_of, disconnected_fidelity,  # noqa: E402
                           is_metal_atom, metal_atoms, murcko_set, parse_default, strip_metals)
from src.data.load import load_raw, with_numeric  # noqa: E402

SEED = 0
N_BOOT = 5000


def save(df, out, name, index=False):
    df.to_csv(out / f"{name}.csv", index=index)
    return df


def schema(df):
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")
        numeric_share = num.notna().sum() / max(s.notna().sum(), 1)
        rows.append(dict(column=c, n_missing=int(s.isna().sum()),
                         pct_missing=round(100 * s.isna().mean(), 1),
                         n_unique=int(s.nunique()),
                         parses_as_number=f"{100 * numeric_share:.0f}%",
                         n_absent=int((s == "absent").sum())))
    return pd.DataFrame(rows)


def structural(df):
    """Per-entry facts derived from smiles_complex (P1 parse)."""
    recs = []
    for smi in df["smiles_complex"]:
        r = parse_default(smi)
        if not r.ok:
            recs.append(dict(p1_ok=False))
            continue
        m = r.mol
        metals = metal_atoms(m)
        lig = strip_metals(m)
        recs.append(dict(
            p1_ok=True,
            n_metal_atoms=len(metals),
            metal_elements_smiles="-".join(sorted({a.GetSymbol() for a in metals})),
            formal_charge_sum=Chem.GetFormalCharge(m),
            n_dative=sum(b.GetBondType() == Chem.BondType.DATIVE for b in m.GetBonds()),
            n_metal_metal=sum(1 for b in m.GetBonds()
                              if is_metal_atom(b.GetBeginAtom()) and is_metal_atom(b.GetEndAtom())),
            n_heavy=m.GetNumHeavyAtoms(),
            n_fragments=len(Chem.GetMolFrags(m)),
            ligand_from_complex=Chem.MolToSmiles(lig),
            metal_formal_charges=",".join(str(a.GetFormalCharge()) for a in metals),
        ))
    return pd.DataFrame(recs, index=df.index)


def noise_floor(df, rng):
    """Re-implementation of the inter-article reproducibility estimate:
    (smiles_complex, counterion) measured in >1 article; censored rows out;
    article means compared pairwise; each complex weighted equally."""
    d = df[df["value_relation"].isin(["=", "~"])].copy()
    d["ci"] = d["counterion"].fillna("none")
    art = d.groupby(["smiles_complex", "ci", "doi"]).agg(
        v=("value_num", "mean"), med=("medium_class", "first"),
        typ=("type_authors", "first"), metal=("metal", "first")).reset_index()
    rows = []
    for key, g in art.groupby(["smiles_complex", "ci"]):
        for (_, p), (_, q) in itertools.combinations(g.iterrows(), 2):
            rows.append(dict(key=key, metal=p.metal, d=abs(p.v - q.v),
                             same_medium=bool(pd.notna(p.med) and p.med == q.med),
                             both_logP=p.typ == q.typ == "logP",
                             same_type=p.typ == q.typ))
    pairs = pd.DataFrame(rows)

    def summarise(sel, label):
        per = pairs[sel].groupby("key")["d"].mean().to_numpy()
        if len(per) == 0:
            return dict(subset=label, n_pairs=0, n_complexes=0)
        boot = [rng.choice(per, len(per)).mean() for _ in range(N_BOOT)]
        return dict(subset=label, n_pairs=int(sel.sum()), n_complexes=len(per),
                    mean_abs_diff=per.mean(), ci_lo=np.percentile(boot, 2.5),
                    ci_hi=np.percentile(boot, 97.5), median=np.median(per),
                    pair_weighted_mean=pairs[sel]["d"].mean())
    out = [summarise(pairs["d"].notna(), "all pairs (published definition)"),
           summarise(pairs["same_medium"], "same medium_class"),
           summarise(~pairs["same_medium"], "different medium_class"),
           summarise(pairs["both_logP"], "both labelled logP"),
           summarise(pairs["same_type"], "same type_authors")]
    # equal-weight alternative: drop cisplatin-like hubs by capping pairs per complex is
    # what the per-complex mean already does; report also the RMS-type spread.
    per_metal = (pairs.groupby(["metal", "key"])["d"].mean().groupby("metal")
                 .agg(["count", "mean"]).rename(columns={"count": "n_complexes",
                                                         "mean": "mean_abs_diff"}))
    return pd.DataFrame(out), per_metal.reset_index(), pairs


def main(csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    raw = load_raw(csv)
    df = with_numeric(raw)
    summary = {"n_rows": len(df), "n_columns": raw.shape[1]}

    # ---- schema
    save(schema(raw), out, "schema")

    # ---- structure-derived facts
    st = structural(df)
    df = df.join(st)
    summary["p1_parse_ok"] = int(df["p1_ok"].sum())

    # ---- metals
    df["metal_list"] = df["metal"].str.split("-")
    df["heterometallic"] = df["metal_list"].map(lambda l: len(set(l)) > 1)
    df["is_multi_flag"] = df["multinuclear"].eq("YES")
    all_metals = sorted({m for l in df["metal_list"] for m in l})
    summary["metals_in_column"] = all_metals
    summary["n_metals"] = len(all_metals)
    mrows = []
    for m in all_metals:
        contains = df["metal_list"].map(lambda l, m=m: m in l)
        only = df["metal"].eq(m)
        mrows.append(dict(metal=m, block=block_of(m),
                          n_entries_containing=int(contains.sum()),
                          n_single_metal_entries=int(only.sum()),
                          n_single_metal_mononuclear=int((only & ~df["is_multi_flag"]).sum()),
                          n_unique_complexes_single=int(df.loc[only, "smiles_complex"].nunique()),
                          n_articles_single=int(df.loc[only, "doi"].nunique()),
                          n_logD_single=int((only & df["type_authors"].eq("logD")).sum())))
    metals = pd.DataFrame(mrows).sort_values("n_entries_containing", ascending=False)
    save(metals, out, "metals")
    df["block"] = df["metal_list"].map(lambda l: "+".join(sorted({block_of(m) for m in l})))
    save(df["block"].value_counts().rename_axis("block").reset_index(name="n"), out, "blocks")
    save(df.loc[df["heterometallic"], "metal"].value_counts().rename_axis("metal_combo")
         .reset_index(name="n"), out, "heterometallic_combos")

    # ---- consistency of metal column vs SMILES metals
    df["metal_set_col"] = df["metal_list"].map(lambda l: "-".join(sorted(set(l))))
    mismatch = df["p1_ok"] & df["metal_set_col"].ne(df["metal_elements_smiles"])
    save(df.loc[mismatch, ["record_id", "metal", "metal_elements_smiles", "smiles_complex"]],
         out, "metal_column_vs_smiles_mismatch")
    summary["metal_col_vs_smiles_mismatch"] = int(mismatch.sum())

    # ---- nuclearity: flag vs. structure
    df["nuclearity_struct"] = np.select(
        [df["n_metal_atoms"].eq(1), df["n_metal_atoms"].gt(1)], ["mono", "multi"], "none")
    df["nuclearity_flag"] = np.where(df["is_multi_flag"], "multi", "mono")
    save(pd.crosstab(df["nuclearity_flag"], df["n_metal_atoms"]).reset_index(), out,
         "nuclearity_flag_vs_metal_atom_count")
    df["nuclearity_class"] = np.select(
        [df["heterometallic"], df["is_multi_flag"]], ["heterometallic", "homo-multinuclear"],
        "mononuclear")
    save(df["nuclearity_class"].value_counts().rename_axis("class").reset_index(name="n"),
         out, "nuclearity")
    summary["nuclearity"] = df["nuclearity_class"].value_counts().to_dict()

    # ---- logP / logD and pH
    save(pd.crosstab(df["type_authors"], df["pH"].notna().map({True: "pH reported", False: "no pH"}),
                     margins=True).reset_index(), out, "type_vs_pH_reported")
    save(df.groupby("type_authors")["pH_num"].describe().reset_index(), out, "pH_by_type")
    save(pd.crosstab(df["pH"].fillna("(missing)"), df["type_authors"]).reset_index(), out,
         "pH_values_by_type")
    save(pd.crosstab([df["type_authors"], df["medium_class"].fillna("(missing)")],
                     df["complex_charge"].astype(int).clip(-2, 3).astype(str)).reset_index(),
         out, "type_medium_charge")
    strict = (df["medium_class"].notna() & df["pH"].isna() & df["buffer_class"].isin(["absent"])
              & df["complex_charge"].eq("0"))
    summary["strict_logP_rows (DATASET.md recipe)"] = int(strict.sum())
    summary["strict_logP_rows_by_type"] = df.loc[strict, "type_authors"].value_counts().to_dict()
    save(df.groupby("type_authors")["value_num"].describe().reset_index(), out, "value_by_type")
    save(df["value_relation"].value_counts().rename_axis("relation").reset_index(name="n"),
         out, "value_relation")

    # ---- charge, counterions
    save(pd.crosstab(df["complex_charge"].astype(int),
                     df["counterion"].notna().map({True: "counterion given",
                                                  False: "no counterion"})).reset_index(),
         out, "charge_vs_counterion")
    df["charge_consistent"] = df["formal_charge_sum"].eq(df["complex_charge_num"])
    summary["complex_charge_equals_smiles_formal_charge"] = int(df["charge_consistent"].sum())
    save(df.loc[df["p1_ok"] & ~df["charge_consistent"],
                ["record_id", "metal", "complex_charge", "formal_charge_sum", "smiles_complex"]],
         out, "charge_mismatch")
    save(df["counterion"].fillna("(none)").value_counts().rename_axis("counterion")
         .reset_index(name="n"), out, "counterions")

    # ---- measurement annotations
    for col in ["method", "detection", "medium_class", "buffer_class", "halide_type",
                "temperature_C", "cosolvent"]:
        save(df[col].fillna("(missing)").value_counts().rename_axis(col).reset_index(name="n"),
             out, f"values_{col}")

    # ---- articles
    per_art = df.groupby("doi").size()
    per_art_eq = df[df["value_relation"].eq("=")].groupby("doi").size()
    summary["n_articles"] = int(per_art.size)
    summary["entries_per_article"] = per_art.describe().round(2).to_dict()
    summary["articles_ge4"] = int((per_art >= 4).sum())
    summary["entries_in_articles_ge4"] = int(per_art[per_art >= 4].sum())
    summary["articles_ge4_uncensored"] = int((per_art_eq >= 4).sum())
    summary["largest_article"] = int(per_art.max())
    bins = pd.cut(per_art, [0, 1, 2, 3, 5, 10, 20, 50, 1000],
                  labels=["1", "2", "3", "4-5", "6-10", "11-20", "21-50", ">50"])
    save(bins.value_counts().sort_index().rename_axis("entries_per_article")
         .reset_index(name="n_articles"), out, "entries_per_article")
    # articles mixing metals / mixing logP and logD
    summary["articles_with_>1_metal"] = int((df.groupby("doi")["metal"].nunique() > 1).sum())
    summary["articles_with_logP_and_logD"] = int((df.groupby("doi")["type_authors"].nunique() > 1).sum())
    summary["complexes_in_>1_article"] = int((df.groupby(["smiles_complex"])["doi"].nunique() > 1).sum())
    yr = df.groupby("doi")["year_num"].first()
    save(yr.value_counts().sort_index().rename_axis("year").reset_index(name="n_articles"),
         out, "articles_by_year")

    # ---- replicate structure and noise floor
    nf, nf_metal, pairs = noise_floor(df, rng)
    save(nf.round(3), out, "noise_floor")
    save(nf_metal.round(3), out, "noise_floor_by_metal")
    pairs.assign(key=pairs["key"].astype(str)).to_csv(out / "noise_floor_pairs.csv", index=False)
    # within-article reported uncertainty, as a repeatability reference
    summary["reported_std_median"] = float(df["std_num"].median())
    summary["reported_std_n"] = int(df["std_num"].notna().sum())
    # same complex+counterion measured more than once in the SAME article (other conditions)
    dup_in_article = df.groupby(["doi", "smiles_complex", df["counterion"].fillna("none")]).size()
    summary["same_compound_repeated_within_article_groups"] = int((dup_in_article > 1).sum())

    # ---- structure representations available
    summary["ccdc_given"] = int(df["ccdc"].notna().sum())
    summary["ccdc_unique"] = int(df["ccdc"].nunique())
    summary["smiles_ligands_missing_by_nuclearity"] = (
        df.loc[df["smiles_ligands"].isna(), "nuclearity_class"].value_counts().to_dict())

    # ---- parse pipelines (Experiment A survival table)
    uniq = df["smiles_complex"].unique()
    res = {}
    for name, fn in PIPELINES.items():
        out_map = {}
        for s in uniq:
            r = fn(s)
            fid = None
            if name == "P3_metal_disconnected" and r.ok:
                fid = disconnected_fidelity(r.mol)
            out_map[s] = (r.ok, r.reason, fid)
        res[name] = out_map
        df[name] = df["smiles_complex"].map(lambda s, m=out_map: m[s][0])
        df[name + "_reason"] = df["smiles_complex"].map(lambda s, m=out_map: m[s][1])
    df["P3_fully_disconnected"] = df["smiles_complex"].map(
        lambda s: bool(res["P3_metal_disconnected"][s][2]))
    pipes = list(PIPELINES) + ["P3_fully_disconnected"]
    df["charge_bin"] = df["complex_charge_num"].astype(int).clip(-2, 3).map(
        lambda c: {-2: "<=-2", 3: ">=3"}.get(c, f"{c:+d}" if c else "0"))
    parts = []
    for by in ["metal", "nuclearity_class", "charge_bin", "block"]:
        g = df.groupby(by)[pipes].agg(["sum", "count"])
        t = pd.DataFrame({"stratum": by, "level": g.index, "n": g[(pipes[0], "count")].values})
        for p in pipes:
            t[p + "_pct"] = (100 * g[(p, "sum")] / g[(p, "count")]).round(1).values
        parts.append(t)
    tot = pd.DataFrame({"stratum": ["all"], "level": ["all"], "n": [len(df)]})
    for p in pipes:
        tot[p + "_pct"] = round(100 * df[p].mean(), 1)
    survival = pd.concat([tot] + parts, ignore_index=True)
    save(survival, out, "expA_survival")
    # metal x nuclearity x charge full crosstab
    save(df.groupby(["metal", "nuclearity_class", "charge_bin"])[pipes].mean().mul(100).round(1)
         .join(df.groupby(["metal", "nuclearity_class", "charge_bin"]).size().rename("n"))
         .reset_index(), out, "expA_survival_metal_x_nuclearity_x_charge")
    reasons = []
    for p in PIPELINES:
        r = df.loc[~df[p], p + "_reason"].value_counts()
        for k, v in r.items():
            reasons.append(dict(pipeline=p, reason=k, n_entries=v))
    save(pd.DataFrame(reasons, columns=["pipeline", "reason", "n_entries"]), out, "expA_failure_reasons")
    summary["P3_not_fully_disconnected_by_metal"] = (
        df.loc[df["P3_metal_disconnected"] & ~df["P3_fully_disconnected"], "metal"]
        .value_counts().to_dict())
    # which donor elements remain attached after disconnection
    remaining = Counter()
    for s, (ok, _, fid) in res["P3_metal_disconnected"].items():
        if ok and not fid:
            m = PIPELINES["P3_metal_disconnected"](s).mol
            for b in m.GetBonds():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                for x, y in ((a1, a2), (a2, a1)):
                    if x.GetSymbol() in all_metals and y.GetSymbol() not in all_metals:
                        remaining[y.GetSymbol()] += 1
    summary["P3_remaining_metal_bonds_by_donor_element(unique complexes)"] = dict(remaining)

    # ---- ligand fidelity: smiles_ligands vs ligands obtained by stripping metals
    def canon_set(s):
        if not isinstance(s, str):
            return None
        out_ = []
        for f in s.split("."):
            m = Chem.MolFromSmiles(f)
            out_.append(Chem.MolToSmiles(m) if m is not None else f"!{f}")
        return ".".join(sorted(out_))
    df["lig_curated_canon"] = df["smiles_ligands"].map(canon_set)
    summary["smiles_ligands_parse_all_fragments"] = int(
        df["lig_curated_canon"].dropna().map(lambda s: "!" not in s).sum())

    # ---- scaffold key feasibility for S2
    lig_source = df["smiles_ligands"].fillna(df["ligand_from_complex"])
    scaf = lig_source.map(murcko_set)
    df["scaffold_key"] = scaf.map(lambda l: ".".join(sorted({s for s in l if s})))
    df["scaffold_empty"] = df["scaffold_key"].eq("")
    summary["scaffold_empty_entries"] = int(df["scaffold_empty"].sum())
    summary["scaffold_unique_keys"] = int(df["scaffold_key"].nunique())
    sk = df.groupby("scaffold_key").size().sort_values(ascending=False)
    summary["scaffold_largest_groups"] = {(k if k else "<empty>"): int(v) for k, v in sk.head(8).items()}
    summary["scaffold_empty_by_metal"] = df.loc[df["scaffold_empty"], "metal"].value_counts().head(10).to_dict()
    # per-ligand largest-scaffold key (alternative)
    df["scaffold_key_largest"] = scaf.map(
        lambda l: max((s for s in l if s), key=lambda s: (Chem.MolFromSmiles(s).GetNumAtoms()
                                                         if Chem.MolFromSmiles(s) else 0, s), default=""))
    summary["scaffold_largest_ligand_unique_keys"] = int(df["scaffold_key_largest"].nunique())
    # how many scaffold groups span >1 article, and how many articles span >1 scaffold
    summary["scaffold_groups_spanning_>1_article"] = int((df.groupby("scaffold_key")["doi"].nunique() > 1).sum())
    summary["articles_spanning_>1_scaffold"] = int((df.groupby("doi")["scaffold_key"].nunique() > 1).sum())

    # ---- measured species may differ from drawn structure: heuristic flags
    def labile_halide(row):
        if not row["p1_ok"]:
            return False
        m = Chem.MolFromSmiles(row["smiles_complex"])
        for a in m.GetAtoms():
            if a.GetSymbol() in ("Pt", "Pd", "Ru", "Os", "Rh", "Ir", "Au"):
                if any(n.GetSymbol() in ("Cl", "Br", "I") for n in a.GetNeighbors()):
                    return True
        return False
    df["has_MX_bond"] = df.apply(labile_halide, axis=1)
    no_halide_aq = df["halide_type"].eq("absent") | df["halide_conc_mM_num"].eq(0)
    summary["flag_M-halide_in_halide-free_aqueous_phase"] = int((df["has_MX_bond"] & no_halide_aq).sum())
    summary["flag_M-halide_total"] = int(df["has_MX_bond"].sum())
    summary["flag_charged_without_counterion"] = int((df["complex_charge_num"].ne(0) & df["counterion"].isna()).sum())
    summary["flag_censored_value"] = int(df["value_relation"].ne("=").sum())
    summary["flag_cosolvent"] = int(df["cosolvent"].notna().sum())

    # persist the per-entry stage-0 table (input to stage 1 cleaning decisions)
    keep = ["record_id", "metal", "block", "nuclearity_class", "n_metal_atoms", "complex_charge",
            "formal_charge_sum", "type_authors", "doi", "scaffold_key", "scaffold_key_largest",
            "has_MX_bond"] + pipes + [p + "_reason" for p in PIPELINES]
    df[keep].to_parquet(out / "stage0_entries.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    print(survival.to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
