"""Step 4 - baseline attributes computed directly from each molecule.

These are the "classical" propositional attributes: one row per molecule, one
column per numeric property.  They are the baseline that the subgraph
attributes built by graph mining are compared against, and they follow the
tool suggested in class (RDKit, see CPDBAS_semGspan/ToolsSuggested.txt).

Inputs  : W3/data/molecules.sdf
Outputs : W3/data/descriptors.csv
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED

import common

DESCRIPTORS = {
    "molecular_weight": Descriptors.MolWt,
    "logp": Descriptors.MolLogP,
    "tpsa": Descriptors.TPSA,
    "h_bond_donors": Lipinski.NumHDonors,
    "h_bond_acceptors": Lipinski.NumHAcceptors,
    "rotatable_bonds": Lipinski.NumRotatableBonds,
    "ring_count": Lipinski.RingCount,
    "aromatic_rings": Lipinski.NumAromaticRings,
    "heteroatoms": Lipinski.NumHeteroatoms,
    "heavy_atoms": Lipinski.HeavyAtomCount,
    "fraction_csp3": Descriptors.FractionCSP3,
    "valence_electrons": Descriptors.NumValenceElectrons,
    "molar_refractivity": Descriptors.MolMR,
    "balaban_j": Descriptors.BalabanJ,
    "qed": QED.qed,
}

#: attributes of the graph itself, independent of any chemistry library
GRAPH_FEATURES = ("n_vertices", "n_edges", "mean_degree", "cyclomatic_number")


def main() -> None:
    common.ensure_dirs()
    path = os.path.join(common.DATA_DIR, "molecules.sdf")
    supplier = Chem.SDMolSupplier(path, sanitize=True, removeHs=True)

    columns = ["regid", "label", *GRAPH_FEATURES, *DESCRIPTORS]
    rows = []
    failures = 0

    for mol in supplier:
        if mol is None:
            continue
        n_vertices = mol.GetNumAtoms()
        n_edges = mol.GetNumBonds()
        row = {
            "regid": mol.GetProp("W3_REGID"),
            "label": int(mol.GetProp("W3_LABEL")),
            "n_vertices": n_vertices,
            "n_edges": n_edges,
            "mean_degree": round(2 * n_edges / n_vertices, 4),
            # edges - vertices + components: number of independent rings
            "cyclomatic_number": n_edges - n_vertices + len(
                Chem.GetMolFrags(mol)
            ),
        }
        for name, function in DESCRIPTORS.items():
            try:
                value = float(function(mol))
            except Exception:
                value = float("nan")
                failures += 1
            row[name] = round(value, 6)
        rows.append(row)

    out_path = os.path.join(common.DATA_DIR, "descriptors.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} molecules x {len(columns) - 2} attributes")
    print(f"descriptor failures: {failures}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
