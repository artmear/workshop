"""Step 7 - the figures of the report, as vector PDFs.

Inputs  : W3/results/*.csv
Outputs : W3/report/figures/*.pdf
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

import common

# Validated categorical palette (light surface); see report for the table view
# that satisfies the contrast relief required for the third hue.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#dcdbd6"
SERIES = {
    "descriptors": "#2a78d6",
    "subgraphs": "#eb6834",
    "combined": "#1baf7a",
}
MAIN_FRACTION = 0.05
REFERENCE_MODEL = "Random Forest"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(common.RESULTS_DIR, name))


def recessive(axes, axis: str = "x") -> None:
    axes.grid(axis=axis, color=GRID, linewidth=0.6, alpha=0.9)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def figure_models() -> None:
    """Accuracy per learner, grouped by attribute set."""
    summary = read("05_summary.csv")
    labels = read("01_dataset_counts.csv").set_index("quantity")["value"]
    n_pos = int(labels["positive examples kept"])
    n_neg = int(labels["negative examples kept"])
    baseline = max(n_pos, n_neg) / (n_pos + n_neg)

    models = list(dict.fromkeys(summary["model"]))
    sets = ["descriptors", "subgraphs", "combined"]
    height = 0.26

    fig, axes = plt.subplots(figsize=(6.3, 3.4))
    for offset, attribute_set in enumerate(sets):
        block = summary[summary["attribute_set"] == attribute_set].set_index("model")
        values = [block.loc[m, "accuracy_mean"] if m in block.index else 0 for m in models]
        errors = [block.loc[m, "accuracy_std"] if m in block.index else 0 for m in models]
        positions = [i + (offset - 1) * height for i in range(len(models))]
        axes.barh(
            positions,
            values,
            height=height * 0.88,          # the gap keeps adjacent fills apart
            color=SERIES[attribute_set],
            label=attribute_set,
            xerr=errors,
            error_kw={"ecolor": INK_SECONDARY, "elinewidth": 0.8, "capsize": 2},
        )
        for position, value, error in zip(positions, values, errors):
            axes.text(
                value + error + 0.014,
                position,
                f"{value:.3f}",
                va="center",
                fontsize=7.5,
                color=INK_SECONDARY,
            )

    axes.axvline(baseline, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
    axes.text(
        baseline - 0.008,
        -0.72,
        f"majority class ({baseline:.3f})",
        ha="right",
        va="center",
        fontsize=7.5,
        color=INK_SECONDARY,
    )

    axes.set_yticks(range(len(models)))
    axes.set_yticklabels(models)
    axes.set_xlabel("accuracy (mean of 3 folds)")
    axes.set_xlim(0.40, 0.90)
    axes.set_ylim(len(models) - 0.5, -0.95)
    recessive(axes, "x")
    axes.legend(
        loc="lower left", fontsize=8, ncol=3, bbox_to_anchor=(0.0, 1.0), handlelength=1.4
    )
    fig.tight_layout()
    save(fig, "accuracy_by_model.pdf")


def figure_support() -> None:
    """How the minimum support of gSpan changes the result."""
    sweep = read("05_support_sweep.csv")
    sweep = sweep[sweep["model"] == REFERENCE_MODEL]
    fractions = sorted(sweep["min_support_fraction"].unique(), reverse=True)
    positions = range(len(fractions))

    fig, axes = plt.subplots(figsize=(5.0, 3.0))
    for attribute_set in ("subgraphs", "combined"):
        block = sweep[sweep["attribute_set"] == attribute_set].set_index(
            "min_support_fraction"
        )
        values = [block.loc[f, "accuracy"] for f in fractions]
        axes.plot(
            positions,
            values,
            color=SERIES[attribute_set],
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1,
            label=attribute_set,
        )
        axes.annotate(
            attribute_set,
            (list(positions)[-1], values[-1]),
            textcoords="offset points",
            xytext=(-4, 9 if attribute_set == "combined" else -17),
            ha="right",
            fontsize=8,
            color=SERIES[attribute_set],
        )

    reference = sweep[sweep["attribute_set"] == "descriptors"]["accuracy"]
    if not reference.empty:
        level = reference.mean()
        axes.axhline(level, color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
        axes.text(
            0,
            level + 0.004,
            f"descriptors only ({level:.3f})",
            fontsize=7.5,
            color=INK_SECONDARY,
        )

    axes.set_xticks(list(positions))
    axes.set_xticklabels([f"{f:.0%}" for f in fractions])
    axes.set_xlabel("minimum support used by gSpan inside each fold")
    axes.set_ylabel(f"accuracy, {REFERENCE_MODEL}")
    recessive(axes, "y")
    axes.legend(
        loc="lower left", fontsize=8, ncol=2, bbox_to_anchor=(0.0, 1.0), handlelength=1.6
    )
    fig.tight_layout()
    save(fig, "accuracy_by_support.pdf")


def figure_patterns() -> None:
    """Size of the pattern space as the support threshold is lowered."""
    counts = read("03_pattern_counts.csv").sort_values(
        "min_support_fraction", ascending=False
    )
    positions = range(len(counts))
    values = list(counts["n_patterns"])

    fig, axes = plt.subplots(figsize=(5.0, 2.6))
    axes.plot(
        positions,
        values,
        color=SERIES["descriptors"],
        linewidth=2,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,
        markeredgewidth=1,
    )
    for position, value in zip(positions, values):
        axes.annotate(
            f"{value:,}",
            (position, value),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=7.5,
            color=INK_SECONDARY,
        )

    axes.set_yscale("log")
    axes.set_xticks(list(positions))
    axes.set_xticklabels([f"{f:.0%}" for f in counts["min_support_fraction"]])
    axes.set_xlabel("minimum support")
    axes.set_ylabel("frequent subgraphs (log)")
    axes.set_ylim(min(values) * 0.55, max(values) * 2.4)
    recessive(axes, "y")
    fig.tight_layout()
    save(fig, "patterns_by_support.pdf")


def save(fig, name: str) -> None:
    os.makedirs(common.FIG_DIR, exist_ok=True)
    path = os.path.join(common.FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    figure_models()
    figure_support()
    figure_patterns()


if __name__ == "__main__":
    main()
