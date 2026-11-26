"""Feasibility probe: graph-only RACs via molSimplify from an RDKit dative graph.

Runs in the isolated molSimplify env. Each molecule is computed in a forked child
process that is killed after LIMIT_S seconds, so a hang (or runaway memory) inside
compiled code is recorded as a failure instead of stalling the run.

Usage: python -I rac_probe.py <smiles-file> <out.csv>
"""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
from molSimplify.Classes.atom3D import atom3D  # noqa: E402
from molSimplify.Classes.mol3D import mol3D  # noqa: E402
from molSimplify.Informatics import autocorrelation as AC  # noqa: E402

LIMIT_S = 30


def to_mol3d(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    # Graph-only RACs do not read coordinates; atoms get distinct dummy positions.
    m3 = mol3D()
    for a in m.GetAtoms():
        m3.addAtom(atom3D(a.GetSymbol(), [float(a.GetIdx()), 0.0, 0.0]))
    m3.graph = Chem.GetAdjacencyMatrix(m).astype(float)
    return m3


def racs(m3):
    out = {}
    for prefix, fn in (("f", AC.generate_full_complex_autocorrelations),
                       ("mc", AC.generate_metal_autocorrelations),
                       ("D_mc", AC.generate_metal_deltametrics)):
        r = fn(m3, depth=3)
        out.update({f"{prefix}-{n}-{i}": v for n, row in zip(r["colnames"], r["results"])
                    for i, v in enumerate(row)})
    return out


def _child(smiles, conn):
    try:
        r = racs(to_mol3d(smiles))
        vals = np.array(list(r.values()), float)
        conn.send(dict(ok=True, n_feat=len(r), n_nan=int(np.isnan(vals).sum())))
    except Exception as e:  # noqa: BLE001 - tabulated
        conn.send(dict(ok=False, error=(type(e).__name__ + ": " + str(e))[:150]))
    conn.close()


def run_one(smiles):
    rec = {"smiles_complex": smiles,
           "n_atoms_H": Chem.AddHs(Chem.MolFromSmiles(smiles)).GetNumAtoms()}
    t = time.time()
    parent, child = mp.Pipe(duplex=False)
    p = mp.Process(target=_child, args=(smiles, child))
    p.start()
    if parent.poll(LIMIT_S):
        rec.update(parent.recv())
    else:
        rec.update(ok=False, error=f"killed: no result within {LIMIT_S}s")
    p.kill()
    p.join()
    rec["sec"] = round(time.time() - t, 3)
    return rec


def main(src, dst):
    smiles = [line.rstrip("\n") for line in open(src)]
    rows = []
    for k, s in enumerate(smiles):
        if k % 250 == 0:
            print(f"{k}/{len(smiles)}", flush=True)
        rows.append(run_one(s))
    df = pd.DataFrame(rows)
    df.to_csv(dst, index=False)
    print("ok share:", df["ok"].mean())
    print(df.loc[~df["ok"], "error"].value_counts().head(10))


if __name__ == "__main__":
    mp.set_start_method("fork")
    main(sys.argv[1], sys.argv[2])
