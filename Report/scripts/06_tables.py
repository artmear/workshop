"""Step 6 - turn the result CSVs into LaTeX table fragments.

Every number printed in the report comes from here, so the report cannot drift
away from the results actually produced by the pipeline.

Inputs  : W3/results/*.csv
Outputs : W3/report/tables/*.tex
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import common

TABLE_DIR = os.path.join(common.W3_DIR, "report", "tables")

SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape(value) -> str:
    text = str(value)
    return "".join(SPECIALS.get(char, char) for char in text)


def code(value) -> str:
    return r"\texttt{" + escape(value) + "}"


def tabular(rows, header, alignment, label, caption, note=None) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        rf"  \begin{{tabular}}{{{alignment}}}",
        r"    \toprule",
        "    " + " & ".join(header) + r" \\",
        r"    \midrule",
    ]
    for row in rows:
        # a row given as a single string is already a complete LaTeX row body
        # (used for the \multicolumn group headings)
        body = row if isinstance(row, str) else " & ".join(row)
        lines.append("    " + body + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}"]
    if note:
        lines.append(rf"  \par\vspace{{2pt}}\footnotesize {note}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def write(name: str, content: str) -> None:
    os.makedirs(TABLE_DIR, exist_ok=True)
    path = os.path.join(TABLE_DIR, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    print(f"wrote {path}")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(common.RESULTS_DIR, name))


def table_dataset() -> None:
    frame = read("01_dataset_counts.csv")
    rows = [[escape(r["quantity"]), f"{int(r['value']):,}".replace(",", "\\,")]
            for _, r in frame.iterrows()]
    write(
        "dataset_counts.tex",
        tabular(
            rows,
            header=["Quantity", "Value"],
            alignment="lr",
            label="tab:dataset",
            caption="Construction of the labelled dataset from the files supplied in class.",
        ),
    )


def table_graph_stats() -> None:
    frame = read("02_graph_stats.csv")
    keep = [
        "transactions written",
        "positive transactions",
        "negative transactions",
        "distinct element labels",
        "total vertices",
        "total edges",
        "mean vertices per graph",
        "mean edges per graph",
        "min vertices per graph",
        "max vertices per graph",
    ]
    frame = frame[frame["quantity"].isin(keep)]
    rows = [[escape(r["quantity"]), escape(r["value"])] for _, r in frame.iterrows()]
    write(
        "graph_stats.tex",
        tabular(
            rows,
            header=["Quantity", "Value"],
            alignment="lr",
            label="tab:graphstats",
            caption="The graph transactions written for gSpan.",
        ),
    )


def table_pattern_counts() -> None:
    frame = read("03_pattern_counts.csv")
    rows = []
    for _, r in frame.iterrows():
        rows.append(
            [
                f"{r['min_support_fraction']:.0%}".replace("%", r"\%"),
                str(int(r["min_support_absolute"])),
                str(int(r["n_patterns"])),
                str(int(r["n_patterns_2_vertices"])),
                str(int(r["n_patterns_3_vertices"])),
                str(int(r["n_patterns_4_vertices"])),
                str(int(r["n_patterns_5_or_more"])),
                f"{r['mining_seconds']:.1f}",
            ]
        )
    write(
        "pattern_counts.tex",
        tabular(
            rows,
            header=[
                "Min.\\ support",
                "Graphs",
                "Patterns",
                "2 vert.",
                "3 vert.",
                "4 vert.",
                r"$\geq$5 vert.",
                "Time (s)",
            ],
            alignment="lrrrrrrr",
            label="tab:patterncounts",
            caption=(
                "Frequent subgraphs found over all 979 graphs, by minimum support "
                "(at most 7 vertices per pattern)."
            ),
        ),
    )


def table_top_patterns() -> None:
    frame = read("03_top_patterns.csv").head(8)
    rows = []
    for _, r in frame.iterrows():
        rows.append(
            [
                code(r["pattern"]),
                str(int(r["n_vertices"])),
                str(int(r["support_positive"])),
                str(int(r["support_negative"])),
                f"{r['frequency_positive']:.3f}",
                f"{r['frequency_negative']:.3f}",
                f"{r['difference']:+.3f}",
            ]
        )
    write(
        "top_patterns.tex",
        tabular(
            rows,
            header=[
                "Subgraph",
                "Vert.",
                "$n^{+}$",
                "$n^{-}$",
                "$f^{+}$",
                "$f^{-}$",
                "$f^{+}-f^{-}$",
            ],
            alignment="lrrrrrr",
            label="tab:toppatterns",
            caption=(
                "The 8 most discriminative frequent subgraphs over the whole "
                "dataset (minimum support 2\\%), ranked by $|f^{+}-f^{-}|$."
            ),
            note=(
                "$n^{+}$, $n^{-}$: molecules of each class containing the subgraph. "
                "$f^{+}$, $f^{-}$: the same as a fraction of the class. "
                "Subgraphs are shown in SMILES notation; lower case means an aromatic bond."
            ),
        ),
    )


def table_summary() -> None:
    frame = read("05_summary.csv").sort_values("model")
    rows = []
    for attribute_set in ("descriptors", "subgraphs", "combined"):
        block = frame[frame["attribute_set"] == attribute_set]
        if block.empty:
            continue
        n_attributes = int(block["n_attributes"].iloc[0])
        rows.append(
            r"\multicolumn{6}{l}{\itshape "
            + f"{escape(attribute_set)} ({n_attributes} attributes)"
            + "}"
        )
        for _, r in block.iterrows():
            rows.append(
                [
                    r"\quad " + escape(r["model"]),
                    f"{r['accuracy_mean']:.3f} $\\pm$ {r['accuracy_std']:.3f}",
                    f"{r['precision_mean']:.3f}",
                    f"{r['recall_mean']:.3f}",
                    f"{r['f1_mean']:.3f} $\\pm$ {r['f1_std']:.3f}",
                    f"{r['auc_mean']:.3f}",
                ]
            )
    write(
        "summary.tex",
        tabular(
            rows,
            header=["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"],
            alignment="lccccc",
            label="tab:summary",
            caption=(
                "Three-fold cross-validation, mean over the 3 runs "
                "(subgraph attributes mined at 5\\% minimum support inside each fold)."
            ),
        ),
    )


def table_sweep() -> None:
    frame = read("05_support_sweep.csv")
    frame = frame[frame["attribute_set"] != "descriptors"]
    pivot = frame.pivot_table(
        index=["model"],
        columns=["attribute_set", "min_support_fraction"],
        values="accuracy",
    )
    fractions = sorted(frame["min_support_fraction"].unique(), reverse=True)
    rows = []
    for model in pivot.index:
        row = [escape(model)]
        for attribute_set in ("subgraphs", "combined"):
            for fraction in fractions:
                try:
                    row.append(f"{pivot.loc[model, (attribute_set, fraction)]:.3f}")
                except KeyError:
                    row.append("--")
        rows.append(row)

    header = ["Model"] + [
        f"{fraction:.0%}".replace("%", r"\%")
        for _set in ("subgraphs", "combined")
        for fraction in fractions
    ]
    group = (
        r"& \multicolumn{"
        + str(len(fractions))
        + r"}{c}{subgraphs} & \multicolumn{"
        + str(len(fractions))
        + r"}{c}{combined} \\"
    )
    body = tabular(
        rows,
        header=header,
        alignment="l" + "c" * (2 * len(fractions)),
        label="tab:sweep",
        caption=(
            "Mean cross-validated accuracy as a function of the minimum support "
            "used by gSpan inside each fold."
        ),
    )
    body = body.replace(r"    \toprule", "    \\toprule\n    " + group, 1)
    write("sweep.tex", body)


def table_importance() -> None:
    frame = read("05_feature_importance.csv")
    rows = []
    for kind, heading in (("descriptor", "descriptors"), ("subgraph", "subgraph attributes")):
        block = frame[frame["kind"] == kind].head(8)
        if block.empty:
            continue
        rows.append(r"\multicolumn{2}{l}{\itshape " + heading + "}")
        for _, r in block.iterrows():
            rows.append([r"\quad " + code(r["attribute"]), f"{r['mean_importance']:.4f}"])
    write(
        "importance.tex",
        tabular(
            rows,
            header=["Attribute", "Mean importance"],
            alignment="lr",
            label="tab:importance",
            caption=(
                "Random Forest attribute importance on the combined attribute set, "
                "averaged over the 3 folds; the 8 highest of each kind."
            ),
            note=(
                "Importance is computed from the decrease in Gini impurity, which "
                "favours attributes with many possible split points, so the "
                "continuous descriptors are not directly comparable with the "
                "binary subgraph attributes."
            ),
        ),
    )


def table_selected() -> None:
    frame = read("05_selected_patterns.csv")
    frame = frame[frame["fold"] == 1].head(12)
    rows = []
    for _, r in frame.iterrows():
        rows.append(
            [
                str(int(r["rank"])),
                code(r["pattern"]),
                str(int(r["n_vertices"])),
                f"{r['train_frequency_positive']:.3f}",
                f"{r['train_frequency_negative']:.3f}",
                f"{r['difference']:+.3f}",
            ]
        )
    write(
        "selected.tex",
        tabular(
            rows,
            header=["Rank", "Subgraph", "Vert.", "$f^{+}$", "$f^{-}$", "Difference"],
            alignment="rlrrrr",
            label="tab:selected",
            caption=(
                "The 12 highest ranked subgraph attributes selected inside fold 1, "
                "using the training molecules of that fold only."
            ),
        ),
    )


def main() -> None:
    table_dataset()
    table_graph_stats()
    table_pattern_counts()
    table_top_patterns()
    table_summary()
    table_sweep()
    table_importance()
    table_selected()


if __name__ == "__main__":
    main()
