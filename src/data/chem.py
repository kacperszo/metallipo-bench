"""Structure handling for MetalLipoDB: parse pipelines and structural derivations.

Every pipeline returns a ParseResult(ok, mol, reason) and never raises, so failures
can be counted and tabulated instead of silently dropped.
"""
from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()

# Element classes used only for structural bookkeeping. The *dataset* metals are
# read from the `metal` column at run time; this set is only used to recognise
# metal atoms inside SMILES, and is checked against the column in stage 0.
NONMETALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54, 85, 86}


def is_metal_atom(atom):
    return atom.GetAtomicNum() not in NONMETALS


def block_of(symbol):
    """Periodic-table block from the element's position (IUPAC convention:
    groups 3-12 are d-block, including Zn/Cd/Hg; lanthanides/actinides f-block)."""
    z = PT.GetAtomicNumber(symbol)
    if 57 <= z <= 71 or 89 <= z <= 103:
        return "f"
    if z in (1, 2, 3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88):
        return "s"
    d_ranges = [(21, 30), (39, 48), (72, 80), (104, 112)]
    if any(lo <= z <= hi for lo, hi in d_ranges):
        return "d"
    return "p"


@dataclass
class ParseResult:
    ok: bool
    mol: object = None
    reason: str = ""


def _err(e):
    msg = str(e).split("\n")[0]
    # collapse atom indices so reasons aggregate
    import re
    return re.sub(r"\d+", "#", msg)[:120]


def parse_default(smiles):
    """P1: RDKit defaults (full sanitization, dative bonds as written)."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return ParseResult(False, None, "SMILES syntax")
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001 - we tabulate the reason
        return ParseResult(False, None, _err(e))
    return ParseResult(True, mol)


def parse_covalent_strict(smiles):
    """P1b (extra, not in the design doc's three): dative bonds rewritten as
    ordinary single bonds, then full sanitization. This is what organic tooling
    sees when a metal-ligand bond is drawn as a covalent bond."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return ParseResult(False, None, "SMILES syntax")
    rw = Chem.RWMol(mol)
    for b in rw.GetBonds():
        if b.GetBondType() == Chem.BondType.DATIVE:
            b.SetBondType(Chem.BondType.SINGLE)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        return ParseResult(False, None, _err(e))
    return ParseResult(True, mol)


def parse_dative_relaxed(smiles):
    """P2: dative-aware with relaxed valence (all sanitization except the
    valence/property check)."""
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    if mol is None:
        return ParseResult(False, None, "SMILES syntax")
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    except Exception as e:  # noqa: BLE001
        return ParseResult(False, None, _err(e))
    return ParseResult(True, mol)


_DISCONNECTOR = rdMolStandardize.MetalDisconnector()


def parse_metal_disconnected(smiles):
    """P3: parse (relaxed), apply MolStandardize MetalDisconnector, then require
    the disconnected molecule to pass full sanitization."""
    pre = parse_dative_relaxed(smiles)
    if not pre.ok:
        return ParseResult(False, None, "pre-parse: " + pre.reason)
    try:
        mol = _DISCONNECTOR.Disconnect(pre.mol)
        Chem.SanitizeMol(mol)
    except Exception as e:  # noqa: BLE001
        return ParseResult(False, None, _err(e))
    return ParseResult(True, mol)


PIPELINES = {
    "P1_default": parse_default,
    "P1b_covalent_strict": parse_covalent_strict,
    "P2_dative_relaxed": parse_dative_relaxed,
    "P3_metal_disconnected": parse_metal_disconnected,
}


def disconnected_fidelity(mol_disc):
    """After P3: does any fragment still contain a metal bonded to a non-metal?"""
    for frag in Chem.GetMolFrags(mol_disc, asMols=True, sanitizeFrags=False):
        if frag.GetNumAtoms() > 1 and any(is_metal_atom(a) for a in frag.GetAtoms()):
            return False
    return True


def metal_atoms(mol):
    return [a for a in mol.GetAtoms() if is_metal_atom(a)]


def strip_metals(mol):
    """Remove every metal atom; return ligand mol (unsanitized property cache)."""
    rw = Chem.RWMol(mol)
    for idx in sorted((a.GetIdx() for a in metal_atoms(mol)), reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def hapto_groups(mol, metal):
    """Donor atoms of `metal` grouped into eta-bonded units (donors bonded to each other)."""
    donors = {n.GetIdx() for n in metal.GetNeighbors() if not is_metal_atom(n)}
    seen, groups = set(), []
    for i in donors:
        if i in seen:
            continue
        stack, grp = [i], set()
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            grp.add(j)
            stack.extend({n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()} & donors - seen)
        groups.append(grp)
    return groups


def is_metallocene_centre(mol, atom):
    """Metal bound only through exactly two eta-bonded carbocyclic units, each lying in a
    five-membered ring (ferrocene-type). Tolerates Cp rings drawn eta4 (a curator variant)."""
    if not is_metal_atom(atom):
        return False
    if any(is_metal_atom(n) for n in atom.GetNeighbors()):
        return False
    groups = hapto_groups(mol, atom)
    if len(groups) != 2 or any(len(g) < 3 for g in groups):
        return False
    if any(mol.GetAtomWithIdx(i).GetSymbol() != "C" for g in groups for i in g):
        return False
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if len(r) == 5
             and all(not is_metal_atom(mol.GetAtomWithIdx(i)) for i in r)]
    return all(any(g <= r for r in rings) for g in groups)


def strip_metals_keep_metallocenes(mol):
    """Heterometallic convention of the curated `smiles_ligands`: metallocene units
    (e.g. ferrocenyl Fe) stay inside the ligand; every other metal centre is removed."""
    rw = Chem.RWMol(mol)
    drop = [a.GetIdx() for a in mol.GetAtoms() if is_metal_atom(a) and not is_metallocene_centre(mol, a)]
    for idx in sorted(drop, reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def fragment_formulas(smiles):
    """Sorted heavy-atom formulas of the dot-separated fragments (notation-independent)."""
    from collections import Counter
    out = []
    for f in smiles.split("."):
        m = Chem.MolFromSmiles(f, sanitize=False)
        c = Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() > 1)
        out.append("".join(f"{k}{c[k]}" for k in sorted(c)))
    return tuple(sorted(out))


def murcko_set(ligand_smiles):
    """Bemis-Murcko scaffolds of each dot-separated ligand; '' for acyclic ones."""
    scafs = []
    for frag in ligand_smiles.split("."):
        m = Chem.MolFromSmiles(frag)
        if m is None:
            m = Chem.MolFromSmiles(frag, sanitize=False)
            if m is None:
                scafs.append("<unparsable>")
                continue
            m.UpdatePropertyCache(strict=False)
        try:
            s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        except Exception:  # noqa: BLE001
            s = "<error>"
        scafs.append(s)
    return scafs
