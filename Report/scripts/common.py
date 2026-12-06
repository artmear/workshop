"""Shared helpers for the W3 graph-mining pipeline.

The pipeline turns the CPDBAS molecular dataset into graph transactions,
mines frequent subgraphs with gSpan, and uses those subgraphs as binary
attributes for standard (propositional) classifiers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import networkx as nx
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W3_DIR = os.path.join(REPO_ROOT, "W3")
RAW_DIR = os.path.join(REPO_ROOT, "CPDBAS_semGspan")
DATA_DIR = os.path.join(W3_DIR, "data")
RESULTS_DIR = os.path.join(W3_DIR, "results")
FIG_DIR = os.path.join(W3_DIR, "report", "figures")

SDF_PATH = os.path.join(RAW_DIR, "20210130_CPDBAS.sdf")
POS_LIST_PATH = os.path.join(RAW_DIR, "cpdbas.f")
NEG_LIST_PATH = os.path.join(RAW_DIR, "cpdbas.n")

#: field of the SDF that carries the identifier used by cpdbas.f / cpdbas.n
REGID_FIELD = "PUBCHEM_EXT_DATASOURCE_REGID"

#: RDKit bond type -> small integer used as the gSpan edge label
BOND_CODE = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
BOND_NAME = {1: "single", 2: "double", 3: "triple", 4: "aromatic"}


@dataclass
class LabelFile:
    """Result of parsing one of the cpdbas.f / cpdbas.n example lists."""

    path: str
    ids: list[str]           # unique, uncommented identifiers, in file order
    n_lines: int             # non-empty lines
    n_commented: int         # lines starting with '%'
    n_duplicates: int        # repeated identifiers that were collapsed


def read_label_file(path: str) -> LabelFile:
    """Parse a list of example identifiers.

    Lines starting with ``%`` are commented out in the files supplied with the
    assignment and are therefore ignored.  Identifiers may appear more than
    once; each is kept a single time.
    """
    n_lines = 0
    n_commented = 0
    seen: dict[str, None] = {}
    n_duplicates = 0

    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            token = raw.strip()
            if not token:
                continue
            n_lines += 1
            if token.startswith("%"):
                n_commented += 1
                continue
            token = token.split()[0]
            if token in seen:
                n_duplicates += 1
                continue
            seen[token] = None

    return LabelFile(
        path=path,
        ids=list(seen),
        n_lines=n_lines,
        n_commented=n_commented,
        n_duplicates=n_duplicates,
    )


def read_sdf(path: str = SDF_PATH) -> tuple[dict[str, Chem.Mol], int, int]:
    """Read the SDF and index the molecules by their REGID field.

    Returns ``(molecules, n_records, n_unparsed)``.  Records that RDKit cannot
    sanitise, or that carry no REGID, are skipped and counted.
    """
    molecules: dict[str, Chem.Mol] = {}
    n_records = 0
    n_unparsed = 0

    supplier = Chem.ForwardSDMolSupplier(path, sanitize=True, removeHs=True)
    for mol in supplier:
        n_records += 1
        if mol is None:
            n_unparsed += 1
            continue
        if not mol.HasProp(REGID_FIELD):
            n_unparsed += 1
            continue
        regid = mol.GetProp(REGID_FIELD).strip()
        if not regid or regid in molecules:
            continue
        molecules[regid] = mol

    return molecules, n_records, n_unparsed


def mol_to_graph(mol: Chem.Mol) -> nx.Graph:
    """Convert a molecule into an undirected labelled graph.

    Vertices are heavy atoms labelled with the element symbol; edges are bonds
    labelled with the bond order.  Hydrogens are implicit, as in the example
    file supplied with the assignment.
    """
    graph = nx.Graph()
    for atom in mol.GetAtoms():
        graph.add_node(atom.GetIdx(), label=atom.GetSymbol())
    for bond in mol.GetBonds():
        code = BOND_CODE.get(bond.GetBondType())
        if code is None:          # dative/unspecified bonds are treated as single
            code = 1
        graph.add_edge(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), label=code)
    return graph


def ensure_dirs() -> None:
    for directory in (DATA_DIR, RESULTS_DIR, FIG_DIR):
        os.makedirs(directory, exist_ok=True)
