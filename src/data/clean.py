"""Cleaning pipeline: raw MetalLipoDB -> data/processed/.

Writes
  metallipo_clean.parquet   every raw row, with `included` and `exclusion_reason`
  exclusion_log.csv         counts by reason x metal / nuclearity / charge
  parse_failures.csv        parse-pipeline survival (deliverable, Experiment A input)
  ligand_derivation_check.csv  derived-vs-curated ligand agreement (mononuclear rows)

Decisions applied (stage-0 gate, all accepted):
  D3  all nuclearities kept
  D4  logP and logD pooled; conditions kept as explicit columns (pH value + reported flag)
  D9  censored ('>', '<') and approximate ('~') values excluded, counted
  D10 measured-species flags attached, nothing dropped for them
Usage: python -I src/data/clean.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import Crippen
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.chem import (PIPELINES, block_of, disconnected_fidelity,  # noqa: E402
                           fragment_formulas, is_metal_atom, metal_atoms, murcko_set,
                           parse_default, strip_metals, strip_metals_keep_metallocenes)
from src.data.load import load_raw  # noqa: E402

PT = Chem.GetPeriodicTable()
_UNCHARGER = rdMolStandardize.Uncharger()


def periodic_group(symbol):
    """IUPAC group 1-18; lanthanides/actinides assigned to group 3 (as in the authors' LOGO)."""
    z = PT.GetAtomicNumber(symbol)
    if 57 <= z <= 71 or 89 <= z <= 103:
        return 3
    if z <= 2:
        return 1 if z == 1 else 18
    if z <= 18:                       # periods 2-3: s-block then p-block (groups 13-18)
        start = 3 if z <= 10 else 11
        pos = z - start + 1
        return pos if pos <= 2 else pos + 10
    if z <= 54:                       # periods 4-5: 18 columns in order
        start = 19 if z <= 36 else 37
        return z - start + 1
    start = 55 if z <= 86 else 87     # periods 6-7: lanthanide/actinide gap of 14
    pos = z - start + 1
    return pos if pos <= 2 else pos - 14


def canon_fragments(smiles):
    out = []
    for f in smiles.split("."):
        m = Chem.MolFromSmiles(f)
        out.append(Chem.MolToSmiles(m) if m is not None else "!" + f)
    return ".".join(sorted(out))


def neutral_crippen(ligand_smiles):
    """Crippen logP of the neutral forms of the ligand set (authors' B3 definition)."""
    m = Chem.MolFromSmiles(ligand_smiles)
    if m is None:
        return np.nan
    try:
        m = _UNCHARGER.uncharge(m)
        Chem.SanitizeMol(m)
        return Crippen.MolLogP(m)
    except Exception:  # noqa: BLE001 - becomes an undefined entry, counted
        return np.nan


def _n_atoms(smiles):
    # scaffolds with charged aromatic donors ([c-], [n-]) need not re-sanitize; atom count does not need it
    return Chem.MolFromSmiles(smiles, sanitize=False).GetNumAtoms()


def largest_scaffold(scafs):
    """Scaffold of the largest ring-containing ligand; '' when every ligand is acyclic.
    Ties broken by SMILES string so the key is deterministic."""
    cands = [s for s in scafs if s and not s.startswith("<")]
    return max(cands, key=lambda s: (_n_atoms(s), s)) if cands else ""


def components(*key_columns):
    """Union-find over rows: rows sharing a value in any key column are joined."""
    n = len(key_columns[0])
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for keys in key_columns:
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


def structural(smiles, heterometallic=False):
    """Ligands are derived by deleting metal atoms. For heterometallic complexes the
    curated convention is followed: metallocene units (ferrocenyl Fe) stay in the ligand."""
    r = parse_default(smiles)
    m = r.mol
    metals = metal_atoms(m)
    lig = strip_metals_keep_metallocenes(m) if heterometallic else strip_metals(m)
    return dict(
        n_metal_atoms=len(metals),
        metal_ox_mean=float(np.mean([a.GetFormalCharge() for a in metals])),
        ligands_derived=Chem.MolToSmiles(lig),
    )


def main(cfg_path=ROOT / "config" / "base.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    out = ROOT / cfg["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    raw = load_raw(ROOT / cfg["paths"]["raw_csv"])
    df = raw.copy()

    # ---- targets and relations
    df["y"] = df["value"].astype(float)
    df["included"] = df["value_relation"].eq("=")
    df["exclusion_reason"] = np.where(df["included"], "",
                                      "censored/approximate value (" + df["value_relation"] + ")")

    # ---- metal, nuclearity, charge
    df["metal_list"] = df["metal"].str.split("-")
    df["heterometallic"] = df["metal_list"].map(lambda l: len(set(l)) > 1)
    df["nuclearity_class"] = np.select(
        [df["heterometallic"], df["multinuclear"].eq("YES")],
        ["heterometallic", "homo-multinuclear"], "mononuclear")
    df["block"] = df["metal_list"].map(lambda l: "+".join(sorted({block_of(m) for m in l})))
    df["periodic_groups"] = df["metal_list"].map(
        lambda l: "+".join(str(g) for g in sorted({periodic_group(m) for m in l})))
    df["complex_charge"] = df["complex_charge"].astype(int)
    df["charge_bin"] = df["complex_charge"].clip(-2, 3).map(
        lambda c: {-2: "<=-2", 3: ">=3"}.get(c, f"{c:+d}" if c else "0"))
    st = pd.DataFrame([structural(s, h) for s, h in zip(df["smiles_complex"], df["heterometallic"])],
                      index=df.index)
    df = df.join(st)

    # ---- ligands: curated where given, derived by removing metal atoms otherwise
    df["ligands"] = df["smiles_ligands"].fillna(df["ligands_derived"])
    df["ligands_source"] = np.where(df["smiles_ligands"].notna(), "curated", "derived (metals removed)")
    both = df["smiles_ligands"].notna()
    agree = (df.loc[both, "smiles_ligands"].map(canon_fragments)
             == df.loc[both, "ligands_derived"].map(canon_fragments))
    # notation-independent check: same heavy-atom formula per fragment (the curators write
    # kept Cp rings in Kekule form, so identical chemistry need not give identical SMILES)
    agree_formula = (df.loc[both, "smiles_ligands"].map(fragment_formulas)
                     == df.loc[both, "ligands_derived"].map(fragment_formulas))
    chk = pd.DataFrame({"nuclearity_class": df.loc[both, "nuclearity_class"],
                        "identical_smiles": agree, "same_fragment_formulas": agree_formula})
    chk.groupby("nuclearity_class")[["identical_smiles", "same_fragment_formulas"]].agg(
        ["sum", "count"]).to_csv(out / "ligand_derivation_check.csv")
    crip = {s: neutral_crippen(s) for s in df["ligands"].unique()}
    df["ligand_neutral_crippen"] = df["ligands"].map(crip)

    # ---- grouping keys
    df["compound_key"] = df["smiles_complex"]
    df["scaffold_key"] = df["ligands"].map(murcko_set).map(largest_scaffold)  # '' = acyclic only (one group)
    inc = df["included"].to_numpy()
    comp = np.full(len(df), -1)
    comp[inc] = components(df.loc[inc, "doi"].to_numpy(), df.loc[inc, "smiles_complex"].to_numpy())
    df["article_component"] = comp

    # ---- conditions (explicit model inputs per D4)
    df["pH_value"] = pd.to_numeric(df["pH"], errors="coerce")
    df["pH_reported"] = df["pH_value"].notna()
    df["temperature_value"] = pd.to_numeric(df["temperature_C"], errors="coerce")
    df["halide_conc_value"] = pd.to_numeric(df["halide_conc_mM"], errors="coerce")
    df["buffer_conc_value"] = pd.to_numeric(df["buffer_conc_mM"], errors="coerce")
    df["cosolvent_present"] = df["cosolvent"].notna()
    df["year"] = df["year"].astype(int)

    # ---- measured-species flags (D10): metadata only
    def mx(smiles):
        m = Chem.MolFromSmiles(smiles)
        return any(a.GetSymbol() in ("Pt", "Pd", "Ru", "Os", "Rh", "Ir", "Au")
                   and any(n.GetSymbol() in ("Cl", "Br", "I") for n in a.GetNeighbors())
                   for a in m.GetAtoms())
    has_mx = df["smiles_complex"].map(mx)
    halide_free = df["halide_type"].eq("absent") | df["halide_conc_value"].eq(0)
    df["flag_aquation_prone"] = has_mx & halide_free
    df["flag_charged_no_counterion"] = df["complex_charge"].ne(0) & df["counterion"].isna()
    df["flag_cosolvent"] = df["cosolvent_present"]

    # ---- parse pipelines (deliverable)
    uniq = df["smiles_complex"].unique()
    pres = {}
    for name, fn in PIPELINES.items():
        res = {s: fn(s) for s in uniq}
        df[name] = df["smiles_complex"].map(lambda s, r=res: r[s].ok)
        df[name + "_reason"] = df["smiles_complex"].map(lambda s, r=res: r[s].reason)
        pres[name] = res
    df["P3_metal_free"] = df["smiles_complex"].map(
        lambda s: pres["P3_metal_disconnected"][s].ok and disconnected_fidelity(pres["P3_metal_disconnected"][s].mol))

    pipes = list(PIPELINES) + ["P3_metal_free"]
    rows = []
    for by in ["metal", "nuclearity_class", "charge_bin"]:
        for lvl, g in df.groupby(by):
            for p in pipes:
                rows.append(dict(stratum=by, level=lvl, pipeline=p, n=len(g),
                                 n_fail=int((~g[p]).sum()), pct_survive=round(100 * g[p].mean(), 1)))
    for p in pipes:
        rows.append(dict(stratum="all", level="all", pipeline=p, n=len(df),
                         n_fail=int((~df[p]).sum()), pct_survive=round(100 * df[p].mean(), 1)))
    pd.DataFrame(rows).to_csv(out / "parse_failures.csv", index=False)
    reasons = []
    for p in PIPELINES:
        r = df.loc[~df[p], p + "_reason"].str.replace(r"(# )+", "# ", regex=True).value_counts()
        reasons += [dict(pipeline=p, reason=k, n_rows=v) for k, v in r.items()]
    pd.DataFrame(reasons, columns=["pipeline", "reason", "n_rows"]).to_csv(
        out / "parse_failure_reasons.csv", index=False)

    # ---- exclusion log (nothing dropped without being counted)
    ex = df[~df["included"]]
    log = []
    for by in ["metal", "nuclearity_class", "charge_bin", "type_authors"]:
        for (reason, lvl), n in ex.groupby(["exclusion_reason", by]).size().items():
            log.append(dict(reason=reason, stratum=by, level=lvl, n_rows=n))
    for reason, n in ex["exclusion_reason"].value_counts().items():
        log.append(dict(reason=reason, stratum="all", level="all", n_rows=n))
    pd.DataFrame(log).to_csv(out / "exclusion_log.csv", index=False)

    keep = ["record_id", "included", "exclusion_reason", "y", "value_relation", "type_authors",
            "metal", "block", "periodic_groups", "nuclearity_class", "n_metal_atoms",
            "heterometallic", "metal_ox_mean", "complex_charge", "charge_bin", "counterion",
            "smiles_complex", "ligands", "ligands_source", "ligand_neutral_crippen",
            "doi", "year", "compound_key", "scaffold_key", "article_component",
            "medium_class", "buffer_class", "halide_type", "halide_conc_value",
            "buffer_conc_value", "pH_value", "pH_reported", "temperature_value",
            "cosolvent_present", "detection",
            "flag_aquation_prone", "flag_charged_no_counterion", "flag_cosolvent"] + pipes
    df[keep].to_parquet(out / "metallipo_clean.parquet", index=False)
    print(f"rows {len(df)}; included {int(df['included'].sum())}; excluded {int((~df['included']).sum())}")
    print(pd.read_csv(out / "ligand_derivation_check.csv").to_string(index=False))
    print("crippen undefined:", int(df["ligand_neutral_crippen"].isna().sum()))
    print("article components (included):", df.loc[inc, "article_component"].nunique())


if __name__ == "__main__":
    main()
