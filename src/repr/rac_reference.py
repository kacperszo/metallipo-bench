"""Run in the isolated molSimplify env.
  table  <out.csv>             element property table (chi, Z, covalent radius) from molSimplify globals
  dump   <smiles> <out.csv>    reference f/mc/D_mc RAC vectors (depth 3) for validation of src/repr/rac.py
Usage: .venv-molsimplify/bin/python -I src/repr/rac_reference.py table config/data/rac_elements.csv
"""
import sys

import pandas as pd


def table(out):
    from molSimplify.Classes.globalvars import globalvars
    g = globalvars()
    am, en = g.amass(), g.endict()
    rows = [{"symbol": s, "Z": am[s][1], "covalent_radius": am[s][2],
             "electronegativity": en.get(s, float("nan"))} for s in am]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(len(rows), "elements")


def dump(src, out):
    sys.path.insert(0, ".")
    from src.repr.rac_probe import racs, to_mol3d
    rows = []
    for s in [line.rstrip("\n") for line in open(src)]:
        try:
            rows.append({"smiles_complex": s, **racs(to_mol3d(s))})
        except Exception as e:  # noqa: BLE001
            rows.append({"smiles_complex": s, "error": str(e)[:80]})
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    {"table": lambda: table(sys.argv[2]), "dump": lambda: dump(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
