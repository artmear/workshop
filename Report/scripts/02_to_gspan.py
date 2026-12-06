"""Step 2 - write the graph transaction files that gSpan can read.

This is the task stated explicitly in the assignment: produce one file with
the positive examples and one file with the negative examples, in the format
of the example file supplied in class (``48414472.gspan``).

Vertices are heavy atoms, numbered from 1 in the order they appear in the SDF
and labelled with the element symbol.  Edges are bonds, labelled with the bond
order (1 single, 2 double, 3 triple, 4 aromatic).  The ``M  CHG`` records of
the SDF are formal-charge information, not bonds; the example file supplied in
class ends with a spurious ``e M CHG 2`` line because that record was read as
if it were an edge, and that line is deliberately not reproduced here.

Inputs  : W3/data/molecules.sdf
Outputs : W3/data/positives.gspan, W3/data/negatives.gspan   (deliverable)
          W3/data/all.gspan, W3/data/all_index.csv           (mining input)
          W3/results/02_graph_stats.csv
"""

from __future__ import annotations

import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem

import common

HEADER = """#
# begin section with input graph (or transaction)
#
"""


def graph_block(name: str, mol: Chem.Mol) -> str:
    """Render one molecule as a gSpan transaction block."""
    lines = [f"t {name}"]
    index = {}
    for position, atom in enumerate(mol.GetAtoms(), start=1):
        index[atom.GetIdx()] = position
        lines.append(f"v {position}  {atom.GetSymbol()}")
    lines.append("")
    for bond in mol.GetBonds():
        code = common.BOND_CODE.get(bond.GetBondType(), 1)
        begin = index[bond.GetBeginAtomIdx()]
        end = index[bond.GetEndAtomIdx()]
        lines.append(f"e {begin} {end} {code}")
    return "\n".join(lines) + "\n"


def write_transactions(path: str, items, names) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(HEADER)
        for name, mol in zip(names, items):
            handle.write("\n")
            handle.write(graph_block(name, mol))


def parse_transactions(path: str) -> list[tuple[str, int, int]]:
    """Re-read a transaction file, for validation: (name, n_vertices, n_edges)."""
    blocks: list[tuple[str, int, int]] = []
    name, vertices, edges = None, 0, 0
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            cols = raw.split()
            if not cols or cols[0] == "#":
                continue
            if cols[0] == "t":
                if name is not None:
                    blocks.append((name, vertices, edges))
                name, vertices, edges = cols[-1], 0, 0
            elif cols[0] == "v":
                vertices += 1
            elif cols[0] == "e":
                edges += 1
    if name is not None:
        blocks.append((name, vertices, edges))
    return blocks


def main() -> None:
    common.ensure_dirs()

    sdf_path = os.path.join(common.DATA_DIR, "molecules.sdf")
    supplier = Chem.SDMolSupplier(sdf_path, sanitize=True, removeHs=True)

    records = []
    for mol in supplier:
        if mol is None:
            continue
        records.append((mol.GetProp("W3_REGID"), int(mol.GetProp("W3_LABEL")), mol))

    positives = [r for r in records if r[1] == 1]
    negatives = [r for r in records if r[1] == 0]

    pos_path = os.path.join(common.DATA_DIR, "positives.gspan")
    neg_path = os.path.join(common.DATA_DIR, "negatives.gspan")
    write_transactions(pos_path, [r[2] for r in positives], [r[0] for r in positives])
    write_transactions(neg_path, [r[2] for r in negatives], [r[0] for r in negatives])

    # Mining input: both classes in one file, graphs identified by position,
    # because gSpan numbers the transactions in the order it reads them.
    all_path = os.path.join(common.DATA_DIR, "all.gspan")
    with open(all_path, "w", encoding="utf-8") as handle:
        handle.write(HEADER)
        for position, (regid, _label, mol) in enumerate(records):
            handle.write("\n")
            handle.write(graph_block(f"# {position}", mol))
        handle.write("\nt # -1\n")

    index_path = os.path.join(common.DATA_DIR, "all_index.csv")
    with open(index_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["graph_id", "regid", "label"])
        for position, (regid, label, _mol) in enumerate(records):
            writer.writerow([position, regid, label])

    # --- validation: the written files must agree with RDKit ---
    problems = []
    for path, subset in ((pos_path, positives), (neg_path, negatives)):
        parsed = parse_transactions(path)
        if len(parsed) != len(subset):
            problems.append(f"{path}: {len(parsed)} blocks for {len(subset)} molecules")
            continue
        for (name, n_v, n_e), (regid, _label, mol) in zip(parsed, subset):
            if name != regid:
                problems.append(f"{path}: block named {name}, expected {regid}")
            if n_v != mol.GetNumAtoms() or n_e != mol.GetNumBonds():
                problems.append(
                    f"{path}: {regid} has {n_v}/{n_e} vertices/edges, "
                    f"RDKit says {mol.GetNumAtoms()}/{mol.GetNumBonds()}"
                )

    atom_counts = [mol.GetNumAtoms() for _r, _l, mol in records]
    bond_counts = [mol.GetNumBonds() for _r, _l, mol in records]
    elements = Counter(
        atom.GetSymbol() for _r, _l, mol in records for atom in mol.GetAtoms()
    )
    bonds = Counter(
        common.BOND_NAME[common.BOND_CODE.get(bond.GetBondType(), 1)]
        for _r, _l, mol in records
        for bond in mol.GetBonds()
    )

    stats = [
        ("transactions written", len(records)),
        ("positive transactions", len(positives)),
        ("negative transactions", len(negatives)),
        ("distinct element labels", len(elements)),
        ("total vertices", sum(atom_counts)),
        ("total edges", sum(bond_counts)),
        ("mean vertices per graph", round(sum(atom_counts) / len(atom_counts), 2)),
        ("mean edges per graph", round(sum(bond_counts) / len(bond_counts), 2)),
        ("min vertices per graph", min(atom_counts)),
        ("max vertices per graph", max(atom_counts)),
        ("validation problems", len(problems)),
    ]
    for element, count in elements.most_common(12):
        stats.append((f"atoms labelled {element}", count))
    for bond_name, count in bonds.most_common():
        stats.append((f"bonds of order {bond_name}", count))

    stats_path = os.path.join(common.RESULTS_DIR, "02_graph_stats.csv")
    with open(stats_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        writer.writerows(stats)

    for name, value in stats:
        print(f"{str(value):>9}  {name}")
    if problems:
        print("\nVALIDATION PROBLEMS:")
        for problem in problems[:20]:
            print(" ", problem)
        raise SystemExit(1)
    print(f"\nwrote {pos_path}\nwrote {neg_path}\nwrote {all_path}\nwrote {index_path}")


if __name__ == "__main__":
    main()
