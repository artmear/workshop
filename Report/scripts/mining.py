"""gSpan wrapper: mine frequent subgraphs and match them against molecules.

The ``gspan-mining`` package on PyPI reports its patterns by printing them and
by calling ``DataFrame.append``, which was removed in pandas 2.x.  ``Miner``
therefore subclasses it and overrides the reporting hooks so that patterns are
collected as objects instead of being printed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import networkx as nx
from gspan_mining.gspan import gSpan
from networkx.algorithms import isomorphism
from rdkit import Chem

import common

BOND_FROM_CODE = {code: bond for bond, code in common.BOND_CODE.items()}


@dataclass
class Pattern:
    """A frequent subgraph and the transactions it occurs in."""

    graph: nx.Graph
    gids: set[int]
    key: str = field(default="", compare=False)

    @property
    def n_vertices(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def n_edges(self) -> int:
        return self.graph.number_of_edges()

    @property
    def support(self) -> int:
        return len(self.gids)


class Miner(gSpan):
    """gSpan that collects its patterns instead of printing them."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.patterns: list[Pattern] = []

    def _report_size1(self, g, support):   # single-vertex patterns: not used
        return

    def _report(self, projected):
        self._frequent_subgraphs.append(self._DFScode.copy())
        if self._DFScode.get_num_vertices() < self._min_num_vertices:
            return
        graph = nx.Graph()
        for edge in self._DFScode:
            frm_label, edge_label, to_label = edge.vevlb
            if frm_label != -1:
                graph.add_node(edge.frm, label=frm_label)
            if to_label != -1:
                graph.add_node(edge.to, label=to_label)
            # gSpan reads every label as text; bond orders are kept as integers
            # so that patterns compare equal to the graphs built from RDKit.
            graph.add_edge(edge.frm, edge.to, label=int(edge_label))
        self.patterns.append(
            Pattern(graph=graph, gids={p.gid for p in projected}, key=pattern_key(graph))
        )


def pattern_key(graph: nx.Graph) -> str:
    """Canonical identifier of a labelled graph, used to deduplicate patterns."""
    return nx.weisfeiler_lehman_graph_hash(
        graph, node_attr="label", edge_attr="label", iterations=4
    )


def mine(
    transactions_path: str,
    min_support: int,
    max_vertices: int = 6,
    min_vertices: int = 2,
) -> list[Pattern]:
    """Run gSpan over a transaction file and return its frequent subgraphs."""
    miner = Miner(
        database_file_name=transactions_path,
        min_support=min_support,
        min_num_vertices=min_vertices,
        max_num_vertices=max_vertices,
        is_undirected=True,
        verbose=False,
        visualize=False,
        where=False,
    )
    miner.run()
    unique: dict[str, Pattern] = {}
    for pattern in miner.patterns:
        kept = unique.get(pattern.key)
        if kept is None or len(pattern.gids) > len(kept.gids):
            unique[pattern.key] = pattern
    return list(unique.values())


def write_transactions(path: str, graphs: list[nx.Graph]) -> None:
    """Write labelled graphs as a gSpan transaction file, numbered by position."""
    with open(path, "w", encoding="utf-8") as handle:
        for position, graph in enumerate(graphs):
            handle.write(f"t # {position}\n")
            for node, data in graph.nodes(data=True):
                handle.write(f"v {node} {data['label']}\n")
            for frm, to, data in graph.edges(data=True):
                handle.write(f"e {frm} {to} {data['label']}\n")
        handle.write("t # -1\n")


def occurs_in(pattern: nx.Graph, host: nx.Graph) -> bool:
    """True if `pattern` occurs in `host` as a (not necessarily induced) subgraph.

    This is the same notion of occurrence that gSpan counts: the pattern's
    vertices map injectively into the host and every pattern edge is present,
    while the host may carry further edges between the matched vertices.
    """
    if pattern.number_of_nodes() > host.number_of_nodes():
        return False
    matcher = isomorphism.GraphMatcher(
        host,
        pattern,
        node_match=lambda a, b: str(a["label"]) == str(b["label"]),
        edge_match=lambda a, b: str(a["label"]) == str(b["label"]),
    )
    return matcher.subgraph_is_monomorphic()


def pattern_to_smiles(graph: nx.Graph) -> str:
    """Best-effort SMILES for a pattern, for presentation in the report."""
    mol = Chem.RWMol()
    position = {}
    try:
        for node, data in graph.nodes(data=True):
            atom = Chem.Atom(str(data["label"]))
            atom.SetNoImplicit(True)
            position[node] = mol.AddAtom(atom)
        for frm, to, data in graph.edges(data=True):
            bond = BOND_FROM_CODE.get(int(data["label"]), Chem.BondType.SINGLE)
            mol.AddBond(position[frm], position[to], bond)
        molecule = mol.GetMol()
        Chem.SanitizeMol(
            molecule,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_SYMMRINGS
            | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY,
            catchErrors=True,
        )
        smiles = Chem.MolToSmiles(molecule)
        return smiles or pattern_to_text(graph)
    except Exception:
        return pattern_to_text(graph)


def pattern_to_text(graph: nx.Graph) -> str:
    """Plain edge-list rendering, used when SMILES cannot be produced."""
    parts = []
    for frm, to, data in sorted(graph.edges(data=True)):
        parts.append(
            f"{graph.nodes[frm]['label']}-[{data['label']}]-{graph.nodes[to]['label']}"
        )
    return " ".join(parts)


def load_molecule_graphs() -> tuple[list[str], list[int], list[nx.Graph]]:
    """Load the prepared dataset as labelled graphs."""
    path = os.path.join(common.DATA_DIR, "molecules.sdf")
    supplier = Chem.SDMolSupplier(path, sanitize=True, removeHs=True)
    regids, labels, graphs = [], [], []
    for mol in supplier:
        if mol is None:
            continue
        regids.append(mol.GetProp("W3_REGID"))
        labels.append(int(mol.GetProp("W3_LABEL")))
        graphs.append(common.mol_to_graph(mol))
    return regids, labels, graphs
