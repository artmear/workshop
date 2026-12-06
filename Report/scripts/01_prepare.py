"""Step 1 - build a clean, labelled dataset out of the files given in class.

Inputs  : CPDBAS_semGspan/20210130_CPDBAS.sdf, cpdbas.f (positives),
          cpdbas.n (negatives)
Outputs : W3/data/labels.csv, W3/data/molecules.sdf,
          W3/results/01_dataset_counts.csv
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rdkit import Chem

import common


def main() -> None:
    common.ensure_dirs()

    positives = common.read_label_file(common.POS_LIST_PATH)
    negatives = common.read_label_file(common.NEG_LIST_PATH)
    molecules, n_records, n_unparsed = common.read_sdf()

    pos_ids = set(positives.ids)
    neg_ids = set(negatives.ids)

    # An identifier listed as both positive and negative is contradictory and
    # cannot be used; the same holds for identifiers with no structure in the SDF.
    contradictory = pos_ids & neg_ids
    pos_ids -= contradictory
    neg_ids -= contradictory

    pos_missing = sorted(i for i in pos_ids if i not in molecules)
    neg_missing = sorted(i for i in neg_ids if i not in molecules)
    pos_kept = [i for i in positives.ids if i in pos_ids and i in molecules]
    neg_kept = [i for i in negatives.ids if i in neg_ids and i in molecules]

    # Discard graphs that carry no edge: a single-atom transaction cannot
    # support any subgraph pattern and only adds noise to the mining step.
    def has_edges(regid: str) -> bool:
        return molecules[regid].GetNumBonds() > 0

    pos_no_edge = [i for i in pos_kept if not has_edges(i)]
    neg_no_edge = [i for i in neg_kept if not has_edges(i)]
    pos_kept = [i for i in pos_kept if has_edges(i)]
    neg_kept = [i for i in neg_kept if has_edges(i)]

    labels_path = os.path.join(common.DATA_DIR, "labels.csv")
    with open(labels_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["regid", "label"])
        for regid in pos_kept:
            writer.writerow([regid, 1])
        for regid in neg_kept:
            writer.writerow([regid, 0])

    sdf_path = os.path.join(common.DATA_DIR, "molecules.sdf")
    writer = Chem.SDWriter(sdf_path)
    for label, ids in ((1, pos_kept), (0, neg_kept)):
        for regid in ids:
            mol = Chem.Mol(molecules[regid])
            mol.SetProp("_Name", regid)
            mol.SetProp("W3_REGID", regid)
            mol.SetProp("W3_LABEL", str(label))
            writer.write(mol)
    writer.close()

    rows = [
        ("SDF records read", n_records),
        ("SDF records without structure or REGID", n_unparsed),
        ("molecules indexed by REGID", len(molecules)),
        ("cpdbas.f lines", positives.n_lines),
        ("cpdbas.f lines commented out (%)", positives.n_commented),
        ("cpdbas.f duplicate identifiers", positives.n_duplicates),
        ("cpdbas.f unique active identifiers", len(positives.ids)),
        ("cpdbas.n lines", negatives.n_lines),
        ("cpdbas.n lines commented out (%)", negatives.n_commented),
        ("cpdbas.n duplicate identifiers", negatives.n_duplicates),
        ("cpdbas.n unique active identifiers", len(negatives.ids)),
        ("identifiers listed in both lists (discarded)", len(contradictory)),
        ("positives with no structure in the SDF", len(pos_missing)),
        ("negatives with no structure in the SDF", len(neg_missing)),
        ("positives discarded for having no bond", len(pos_no_edge)),
        ("negatives discarded for having no bond", len(neg_no_edge)),
        ("positive examples kept", len(pos_kept)),
        ("negative examples kept", len(neg_kept)),
        ("total examples kept", len(pos_kept) + len(neg_kept)),
    ]

    counts_path = os.path.join(common.RESULTS_DIR, "01_dataset_counts.csv")
    with open(counts_path, "w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["quantity", "value"])
        out.writerows(rows)

    for name, value in rows:
        print(f"{value:>7}  {name}")
    print(f"\nwrote {labels_path}\nwrote {sdf_path}\nwrote {counts_path}")


if __name__ == "__main__":
    main()
