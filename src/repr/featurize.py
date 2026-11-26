"""Stateless per-structure features, computed once and cached in data/features/<name>.parquet.
Nothing here is learned from data; fold-local steps (imputation, scaling, one-hot) live in
src/repr/representations.py.

Usage: python -I src/repr/featurize.py      (builds every cache, RACs included; ~1 min on 4 cores)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.chem import hapto_groups, is_metal_atom  # noqa: E402
from src.data.clean import periodic_group  # noqa: E402

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
FEAT = ROOT / "data" / "features"
PT = Chem.GetPeriodicTable()
N_BITS = 2048


def ecfp4_counts(smiles):
    # generators are created per call: RDKit C++ objects cannot be sent to worker processes
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    return gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(smiles)).astype(np.float32)


def rdkit2d(ligand_smiles):
    m = rdMolStandardize.Uncharger().uncharge(Chem.MolFromSmiles(ligand_smiles))
    Chem.SanitizeMol(m)
    d = Descriptors.CalcMolDescriptors(m, missingVal=np.nan)
    v = np.array(list(d.values()), dtype=float)
    v[~np.isfinite(v)] = np.nan
    v[np.abs(v) > 1e6] = np.nan  # a few charge-based descriptors explode on ions
    return v, list(d.keys())


def electrum_fp(smiles):
    import electrum
    return np.asarray(electrum.calculate_fingerprint(smiles, radius=2, n_bits=1024), dtype=np.float32)


DONOR_CLASSES = ["N", "O", "S", "P", "C", "halogen", "H", "other"]


def metal_descriptors(smiles):
    """Metal and coordination descriptors of the complex (oxidation state = metal formal
    charge in the dative SMILES; d-electron count = group - oxidation state)."""
    m = Chem.MolFromSmiles(smiles)
    metals = [a for a in m.GetAtoms() if is_metal_atom(a)]
    ox = np.array([a.GetFormalCharge() for a in metals], float)
    grp = np.array([periodic_group(a.GetSymbol()) for a in metals], float)
    per = np.array([PT.GetRow(a.GetAtomicNum()) for a in metals], float)
    sites, donors, hapto = [], [], []
    donor_counts = dict.fromkeys(DONOR_CLASSES, 0)
    for a in metals:
        groups = hapto_groups(m, a)
        sites.append(len(groups))
        hapto.append(sum(len(g) > 1 for g in groups))
        nb = [n for n in a.GetNeighbors() if not is_metal_atom(n)]
        donors.append(len(nb))
        for n in nb:
            s = n.GetSymbol()
            k = s if s in DONOR_CLASSES else ("halogen" if s in ("F", "Cl", "Br", "I") else "other")
            donor_counts[k] += 1
    bridging = sum(1 for a in m.GetAtoms() if not is_metal_atom(a)
                   and sum(is_metal_atom(n) for n in a.GetNeighbors()) > 1)
    mm = sum(1 for b in m.GetBonds() if is_metal_atom(b.GetBeginAtom()) and is_metal_atom(b.GetEndAtom()))
    out = {"n_metal_centres": len(metals), "heterometallic": float(len({a.GetSymbol() for a in metals}) > 1),
           "ox_mean": ox.mean(), "ox_min": ox.min(), "ox_max": ox.max(),
           "group_mean": grp.mean(), "period_mean": per.mean(), "d_electrons_mean": (grp - ox).mean(),
           "sites_mean": np.mean(sites), "donor_atoms_mean": np.mean(donors),
           "hapto_units_mean": np.mean(hapto), "n_bridging_donors": bridging, "n_metal_metal_bonds": mm}
    out.update({f"donor_{k}": v for k, v in donor_counts.items()})
    return out


def counterion_descriptors(ci):
    if not isinstance(ci, str):
        return {"ci_present": 0.0, "ci_n_fragments": 0.0, "ci_crippen_sum": 0.0,
                "ci_mw_sum": 0.0, "ci_abs_charge_sum": 0.0}
    m = Chem.MolFromSmiles(ci)
    frags = Chem.GetMolFrags(m, asMols=True)
    return {"ci_present": 1.0, "ci_n_fragments": float(len(frags)),
            "ci_crippen_sum": float(sum(Crippen.MolLogP(f) for f in frags)),
            "ci_mw_sum": float(sum(Descriptors.MolWt(f) for f in frags)),
            "ci_abs_charge_sum": float(sum(abs(a.GetFormalCharge()) for a in m.GetAtoms()))}


def _save(rows, keys, key_name, cols, name):
    df = pd.DataFrame(np.vstack(rows), columns=cols)
    df.insert(0, key_name, keys)
    df.to_parquet(FEAT / f"{name}.parquet", index=False)
    print(f"{name}: {df.shape}")


def main():
    from joblib import Parallel, delayed
    FEAT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(ROOT / "data" / "processed" / "metallipo_clean.parquet")
    cplx = sorted(d["smiles_complex"].unique())
    ligs = sorted(d["ligands"].unique())
    cis = sorted(d["counterion"].dropna().unique())
    par = Parallel(n_jobs=4)

    _save(par(delayed(ecfp4_counts)(s) for s in cplx), cplx, "smiles_complex",
          [f"ecfp_{i}" for i in range(N_BITS)], "ecfp4_complex")
    _save(par(delayed(ecfp4_counts)(s) for s in ligs), ligs, "ligands",
          [f"ecfp_{i}" for i in range(N_BITS)], "ecfp4_ligands")
    res = par(delayed(rdkit2d)(s) for s in ligs)
    _save([r[0] for r in res], ligs, "ligands", [f"rd_{n}" for n in res[0][1]], "rdkit2d_ligands")
    _save(par(delayed(electrum_fp)(s) for s in cplx), cplx, "smiles_complex",
          [f"el_{i}" for i in range(1024 + 86)], "electrum")
    md = [metal_descriptors(s) for s in cplx]
    _save([list(r.values()) for r in md], cplx, "smiles_complex", list(md[0]), "metal_desc")
    cd = [counterion_descriptors(c) for c in cis]
    _save([list(r.values()) for r in cd], cis, "counterion", list(cd[0]), "counterion_desc")
    from src.repr.rac import column_names, rac_vector
    _save(par(delayed(rac_vector)(s) for s in cplx), cplx, "smiles_complex", column_names(), "rac")
    # input for the optional molSimplify cross-check (src/repr/rac_reference.py, validate_rac.py)
    (FEAT / "unique_complexes.smi").write_text("\n".join(cplx))


if __name__ == "__main__":
    main()
