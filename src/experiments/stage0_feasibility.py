"""Stage 0 feasibility of the partially-defined representations on THIS dataset.

Usage: python -I src/experiments/stage0_feasibility.py data/raw/MetalLipoDB.csv results/tables/stage0 [n3d]
n3d: number of unique complexes for the 3D check (default: all).
"""
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdDistGeom
from rdkit.Chem import rdForceFieldHelpers as FF

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.chem import is_metal_atom  # noqa: E402
from src.data.load import load_raw  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
SEED = 0
EMBED_TIMEOUT_S = 20


def electrum_check(df):
    import electrum
    from electrum.fingerprint import _detect_metal, _mol_from_smiles
    from electrum import legacy
    rows = []
    for _, r in df.drop_duplicates("smiles_complex").iterrows():
        rec = dict(smiles_complex=r.smiles_complex, metal=r.metal,
                   nuclearity_class=r.nuclearity_class)
        try:
            electrum.calculate_fingerprint(r.smiles_complex, radius=2, n_bits=1024)
            det = _detect_metal(_mol_from_smiles(r.smiles_complex))
            rec["connected_ok"] = True
            rec["detected_metal"] = det
            rec["detected_metal_covers_all"] = set(r.metal.split("-")) == {det}
        except Exception as e:  # noqa: BLE001
            rec["connected_ok"] = False
            rec["connected_err"] = str(e)[:100]
        if isinstance(r.smiles_ligands, str) and "-" not in r.metal:
            try:
                legacy.calculate_fingerprint(r.smiles_ligands, r.metal, radius=2, n_bits=1024)
                rec["legacy_ok"] = True
            except Exception as e:  # noqa: BLE001
                rec["legacy_ok"] = False
                rec["legacy_err"] = str(e)[:100]
        else:
            rec["legacy_ok"] = False
            rec["legacy_err"] = "no curated ligands or >1 metal (legacy API takes one metal)"
        rows.append(rec)
    return pd.DataFrame(rows)


def skfp_check(df):
    from skfp.fingerprints import (ECFPFingerprint, MACCSFingerprint,
                                   RDKit2DDescriptorsFingerprint, AtomPairFingerprint)
    uniq = df.drop_duplicates("smiles_complex")
    mols = [Chem.MolFromSmiles(s) for s in uniq["smiles_complex"]]
    out = {}
    for name, fp in [("ECFP4_count", ECFPFingerprint(count=True)), ("MACCS", MACCSFingerprint()),
                     ("AtomPair", AtomPairFingerprint()),
                     ("RDKit2DDescriptors", RDKit2DDescriptorsFingerprint())]:
        t = time.time()
        try:
            X = np.asarray(fp.transform(mols), dtype=float)
            nan_rows = np.isnan(X).any(axis=1)
            out[name] = dict(ok=True, n=len(mols), n_rows_with_nan=int(nan_rows.sum()),
                             n_cols_with_nan=int(np.isnan(X).any(axis=0).sum()),
                             seconds=round(time.time() - t, 1))
        except Exception as e:  # noqa: BLE001
            out[name] = dict(ok=False, error=str(e)[:200])
    # RDKit Crippen and Gasteiger on the complex (do metal atoms get parameters?)
    crip_metal_zero = 0
    gast_nan = 0
    from rdkit.Chem import rdMolDescriptors
    for m in mols:
        contribs = rdMolDescriptors._CalcCrippenContribs(m)
        if any(is_metal_atom(a) and contribs[a.GetIdx()][0] == 0 for a in m.GetAtoms()):
            crip_metal_zero += 1
        mm = Chem.Mol(m)
        AllChem.ComputeGasteigerCharges(mm)
        if any(np.isnan(a.GetDoubleProp("_GasteigerCharge")) for a in mm.GetAtoms()):
            gast_nan += 1
    out["Crippen_metal_atom_contrib_zero"] = dict(n=len(mols), n_affected=crip_metal_zero)
    out["Gasteiger_any_nan"] = dict(n=len(mols), n_affected=gast_nan)
    return out


def _geometry_quality(mol, conf_id=0):
    """For each metal: coordination number and the largest L-M-L angle pattern."""
    conf = mol.GetConformer(conf_id)
    res = []
    for a in mol.GetAtoms():
        if not is_metal_atom(a):
            continue
        nb = [n.GetIdx() for n in a.GetNeighbors() if not is_metal_atom(n)]
        p0 = np.array(conf.GetAtomPosition(a.GetIdx()))
        vecs = [np.array(conf.GetAtomPosition(i)) - p0 for i in nb]
        angles = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                c = np.dot(vecs[i], vecs[j]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j]))
                angles.append(np.degrees(np.arccos(np.clip(c, -1, 1))))
        res.append(dict(symbol=a.GetSymbol(), charge=a.GetFormalCharge(), cn=len(nb),
                        n_trans=int(sum(x > 160 for x in angles)),
                        min_angle=float(min(angles)) if angles else np.nan))
    return res


def _embed_one(smiles):
    t = time.time()
    out = dict(smiles_complex=smiles)
    try:
        m = Chem.AddHs(Chem.MolFromSmiles(smiles))
        out["n_atoms_H"] = m.GetNumAtoms()
        p = rdDistGeom.ETKDGv3()
        p.randomSeed = SEED
        p.timeout = EMBED_TIMEOUT_S
        cid = rdDistGeom.EmbedMolecule(m, p)
        out["embed_ok"] = cid >= 0
        if cid < 0:
            p.useRandomCoords = True
            cid = rdDistGeom.EmbedMolecule(m, p)
            out["embed_ok_random_coords"] = cid >= 0
        out["uff_has_params"] = bool(FF.UFFHasAllMoleculeParams(m))
        out["mmff_has_params"] = bool(FF.MMFFHasAllMoleculeParams(m))
        if cid >= 0:
            out["geom"] = json.dumps(_geometry_quality(m, cid))
    except Exception as e:  # noqa: BLE001
        out["embed_ok"] = False
        out["error"] = str(e)[:100]
    out["seconds"] = round(time.time() - t, 2)
    return out


def embed_check(df, n=None):
    uniq = df.drop_duplicates("smiles_complex")
    if n:
        uniq = uniq.sample(n=min(n, len(uniq)), random_state=SEED)
    with mp.Pool(4) as pool:
        recs = []
        for i, r in enumerate(pool.imap_unordered(_embed_one, uniq["smiles_complex"], chunksize=4)):
            recs.append(r)
            if i % 500 == 0:
                print(f"  3D: {i}/{len(uniq)}", flush=True)
    res = pd.DataFrame(recs)
    return res.merge(uniq[["smiles_complex", "metal", "nuclearity_class"]], on="smiles_complex")


def main(csv, out, n3d=None):
    out = Path(out)
    df = load_raw(csv)
    st = pd.read_parquet(out / "stage0_entries.parquet")
    df = df.merge(st[["record_id", "nuclearity_class"]], on="record_id")
    summary = {}

    el = electrum_check(df)
    el.to_csv(out / "feas_electrum.csv", index=False)
    ent = df[["smiles_complex"]].merge(el, on="smiles_complex", how="left")
    summary["electrum_connected_ok_entries"] = int(ent["connected_ok"].sum())
    summary["electrum_connected_metal_correct_entries"] = int(ent["detected_metal_covers_all"].fillna(False).sum())
    summary["electrum_heterometallic_collapsed_to_one_metal_entries"] = int(
        (ent["connected_ok"] & ~ent["detected_metal_covers_all"].fillna(False)).sum())
    summary["electrum_legacy_ok_entries"] = int(ent["legacy_ok"].sum())
    summary["electrum_legacy_errors"] = el.loc[~el["legacy_ok"], "legacy_err"].value_counts().head(5).to_dict()
    print(json.dumps(summary, indent=1))

    summary["skfp_and_rdkit"] = skfp_check(df)
    print(json.dumps(summary["skfp_and_rdkit"], indent=1))

    t = time.time()
    em = embed_check(df, n3d)
    em.to_csv(out / "feas_3d.csv", index=False)
    summary["3d_n_unique"] = len(em)
    summary["3d_embed_ok"] = int(em["embed_ok"].sum())
    summary["3d_embed_ok_incl_random_coords"] = int((em["embed_ok"] | em.get("embed_ok_random_coords", False).fillna(False)).sum())
    summary["3d_uff_has_params"] = int(em["uff_has_params"].fillna(False).sum())
    summary["3d_mmff_has_params"] = int(em["mmff_has_params"].fillna(False).sum())
    summary["3d_seconds_total"] = round(time.time() - t)
    # geometry sanity for d8 square-planar candidates (CN4 Pt(II), Pd(II), Au(III))
    geo = []
    for _, r in em.dropna(subset=["geom"]).iterrows():
        for g in json.loads(r["geom"]):
            geo.append(dict(metal=g["symbol"], charge=g["charge"], cn=g["cn"], n_trans=g["n_trans"]))
    geo = pd.DataFrame(geo)
    sq = geo[geo["cn"].eq(4) & ((geo["metal"].isin(["Pt", "Pd"]) & geo["charge"].eq(2))
                                | (geo["metal"].eq("Au") & geo["charge"].eq(3)))]
    oc = geo[geo["cn"].eq(6)]
    summary["3d_sqplanar_candidates"] = len(sq)
    summary["3d_sqplanar_with_2_trans_pairs"] = int(sq["n_trans"].eq(2).sum())
    summary["3d_octahedral_CN6_centres"] = len(oc)
    summary["3d_octahedral_with_3_trans_pairs"] = int(oc["n_trans"].eq(3).sum())
    summary["3d_ok_by_metal"] = em.groupby("metal")["embed_ok"].mean().round(3).to_dict()
    (out / "feasibility_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("3d")}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
