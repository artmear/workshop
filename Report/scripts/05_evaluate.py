"""Step 5 - 3-fold cross-validation with and without the subgraph attributes.

The evaluation protocol is the one stated in the assignment: the examples are
split into 3 groups; each run trains on 2 groups and tests on the remaining
one, so every fold is used for testing exactly once. Equivalent molecular
graphs remain in the same fold.

The subgraph attributes are rebuilt from scratch inside every fold: gSpan is
run on the training graphs only and the patterns are ranked using the training
labels only.  The test molecules take part only when the chosen patterns are
matched against them to fill in their columns.  Mining over the whole dataset
and then cross-validating would let the test examples influence which
attributes exist, and the reported accuracies would be optimistic.

Three attribute sets are compared:
  descriptors - the numeric molecular properties of step 4
  subgraphs   - one binary attribute per selected frequent subgraph
  combined    - both

Inputs  : W3/data/molecules.sdf, W3/data/descriptors.csv
Outputs : W3/results/05_cv_detail.csv, W3/results/05_summary.csv,
          W3/results/05_support_sweep.csv, W3/results/05_feature_importance.csv,
          W3/results/05_selected_patterns.csv, W3/results/05_folds.csv
"""

from __future__ import annotations

import csv
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import common
import mining

SEED = 42
N_FOLDS = 3
MAX_VERTICES = 7
TOP_K = 100                       # subgraph attributes kept per fold
SUPPORT_FRACTIONS = (0.20, 0.10, 0.05, 0.02)
MAIN_FRACTION = 0.05
SCRATCH = os.path.join(common.DATA_DIR, "folds")


def build_models() -> dict[str, object]:
    """Construct the five learners used to compare M3 feature sets."""
    return {
        # Entropy is an alternative split criterion in scikit-learn's CART tree.
        "CART (entropy tree)": DecisionTreeClassifier(
            criterion="entropy", random_state=SEED
        ),
        "CART (gini tree)": DecisionTreeClassifier(
            criterion="gini", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=SEED, n_jobs=-1
        ),
        "SVM (RBF)": Pipeline(
            [("scale", StandardScaler()), ("svm", SVC(kernel="rbf", random_state=SEED))]
        ),
        "k-NN (k=5)": Pipeline(
            [("scale", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=5))]
        ),
    }


class SubgraphFeatures:
    """Builds the binary subgraph attribute matrix, caching every match."""

    def __init__(self, graphs):
        self.graphs = graphs
        self._cache: dict[tuple[str, int], bool] = {}
        self.matches = 0
        self.cached = 0

    def column(self, pattern: mining.Pattern) -> np.ndarray:
        values = np.zeros(len(self.graphs), dtype=np.int8)
        for index, graph in enumerate(self.graphs):
            key = (pattern.key, index)
            hit = self._cache.get(key)
            if hit is None:
                hit = mining.occurs_in(pattern.graph, graph)
                self._cache[key] = hit
                self.matches += 1
            else:
                self.cached += 1
            values[index] = 1 if hit else 0
        return values

    def matrix(self, patterns: list[mining.Pattern]) -> np.ndarray:
        if not patterns:
            return np.zeros((len(self.graphs), 0), dtype=np.int8)
        return np.column_stack([self.column(p) for p in patterns])


def select_patterns(
    patterns: list[mining.Pattern],
    train_index: np.ndarray,
    y: np.ndarray,
    top_k: int,
) -> list[tuple[mining.Pattern, float, float]]:
    """Rank patterns by how differently they occur in the two training classes.

    gSpan returns the patterns that are frequent, not the ones that separate
    the classes, so a selection step is needed.  The score is the difference
    between the fraction of positive and of negative training molecules the
    pattern occurs in, which is the growth-rate criterion used for emerging
    patterns, expressed as a difference instead of a ratio.
    """
    train_positions = {graph_id: i for i, graph_id in enumerate(train_index)}
    y_train = y[train_index]
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos

    scored = []
    for pattern in patterns:
        hits_pos = 0
        hits_neg = 0
        for gid in pattern.gids:
            position = train_positions.get(gid)
            if position is None:
                continue
            if y_train[position] == 1:
                hits_pos += 1
            else:
                hits_neg += 1
        freq_pos = hits_pos / n_pos if n_pos else 0.0
        freq_neg = hits_neg / n_neg if n_neg else 0.0
        scored.append((pattern, freq_pos, freq_neg))

    scored.sort(key=lambda item: (abs(item[1] - item[2]), item[0].support), reverse=True)
    return scored[:top_k]


def evaluate(name, model, x_train, y_train, x_test, y_test) -> dict:
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(x_test)
    else:
        scores = predicted

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "auc": roc_auc_score(y_test, scores),
    }


def equivalent_graph_groups(graphs) -> np.ndarray:
    """Keep isomorphic atom/bond-labelled graphs together during cross-validation."""
    by_hash = defaultdict(list)
    node_match = nx.algorithms.isomorphism.categorical_node_match("label", None)
    edge_match = nx.algorithms.isomorphism.categorical_edge_match("label", None)
    groups = []
    for i, graph in enumerate(graphs):
        digest = nx.weisfeiler_lehman_graph_hash(graph, node_attr="label", edge_attr="label")
        for representative in by_hash[digest]:
            if nx.is_isomorphic(graph, graphs[representative], node_match, edge_match):
                groups.append(representative)
                break
        else:
            by_hash[digest].append(i)
            groups.append(i)
    return np.array(groups)


def main() -> None:
    common.ensure_dirs()
    os.makedirs(SCRATCH, exist_ok=True)

    regids, labels, graphs = mining.load_molecule_graphs()
    y = np.array(labels)

    descriptors = pd.read_csv(os.path.join(common.DATA_DIR, "descriptors.csv"))
    descriptors["regid"] = descriptors["regid"].astype(str)
    descriptors = descriptors.set_index("regid").loc[regids]
    assert list(descriptors["label"]) == labels, "descriptor rows out of order"
    descriptor_names = [c for c in descriptors.columns if c != "label"]
    x_descriptors = descriptors[descriptor_names].to_numpy(dtype=float)

    features = SubgraphFeatures(graphs)
    groups = equivalent_graph_groups(graphs)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(x_descriptors, y, groups))
    assigned = np.zeros(len(y), dtype=int)
    for fold, (train, test) in enumerate(folds, start=1):
        if set(groups[train]).intersection(groups[test]):
            raise RuntimeError("Equivalent molecular graphs crossed train and test folds")
        if set(y[test]) != set(y) or assigned[test].any():
            raise RuntimeError("Invalid held-out fold")
        assigned[test] = fold
    if not assigned.all():
        raise RuntimeError("At least one molecule is missing a held-out fold")
    pd.DataFrame({"regid": regids, "label": labels, "fold": assigned,
                  "graph_group": groups}).to_csv(
        os.path.join(common.RESULTS_DIR, "05_folds.csv"), index=False
    )

    detail_rows = []
    selected_rows = []
    importance = defaultdict(list)

    for fraction in SUPPORT_FRACTIONS:
        for fold, (train_index, test_index) in enumerate(folds, start=1):
            train_graphs = [graphs[i] for i in train_index]
            threshold = max(2, int(round(fraction * len(train_graphs))))

            path = os.path.join(SCRATCH, f"train_f{fraction}_fold{fold}.gspan")
            mining.write_transactions(path, train_graphs)

            started = time.time()
            mined = mining.mine(path, min_support=threshold, max_vertices=MAX_VERTICES)
            mining_seconds = time.time() - started

            # gSpan numbers graphs by their position in the file it read, so
            # translate those positions back to dataset indices.
            for pattern in mined:
                pattern.gids = {int(train_index[gid]) for gid in pattern.gids}

            started = time.time()
            chosen = select_patterns(mined, train_index, y, TOP_K)
            x_subgraphs = features.matrix([item[0] for item in chosen])
            matching_seconds = time.time() - started

            if abs(fraction - MAIN_FRACTION) < 1e-9:
                for rank, (pattern, freq_pos, freq_neg) in enumerate(chosen[:20], 1):
                    selected_rows.append(
                        {
                            "fold": fold,
                            "rank": rank,
                            "pattern": mining.pattern_to_smiles(pattern.graph),
                            "n_vertices": pattern.n_vertices,
                            "train_frequency_positive": round(freq_pos, 4),
                            "train_frequency_negative": round(freq_neg, 4),
                            "difference": round(freq_pos - freq_neg, 4),
                        }
                    )

            attribute_sets = {
                "descriptors": x_descriptors,
                "subgraphs": x_subgraphs.astype(float),
                "combined": np.hstack([x_descriptors, x_subgraphs.astype(float)]),
            }

            for set_name, matrix in attribute_sets.items():
                if matrix.shape[1] == 0:
                    continue
                for model_name, model in build_models().items():
                    result = evaluate(
                        model_name,
                        model,
                        matrix[train_index],
                        y[train_index],
                        matrix[test_index],
                        y[test_index],
                    )
                    result.update(
                        {
                            "min_support_fraction": fraction,
                            "min_support_absolute": threshold,
                            "fold": fold,
                            "attribute_set": set_name,
                            "n_attributes": matrix.shape[1],
                            "n_patterns_mined": len(mined),
                            "n_patterns_kept": len(chosen),
                            "mining_seconds": round(mining_seconds, 2),
                            "matching_seconds": round(matching_seconds, 2),
                        }
                    )
                    detail_rows.append(result)

                    if (
                        set_name == "combined"
                        and model_name == "Random Forest"
                        and abs(fraction - MAIN_FRACTION) < 1e-9
                    ):
                        names = descriptor_names + [
                            mining.pattern_to_smiles(item[0].graph) for item in chosen
                        ]
                        for name, value in zip(names, model.feature_importances_):
                            importance[name].append(value)

            print(
                f"support={fraction:.0%} fold={fold}: "
                f"{len(mined):>5} mined, {len(chosen):>3} kept, "
                f"mining {mining_seconds:5.1f}s, matching {matching_seconds:5.1f}s"
            )

    detail = pd.DataFrame(detail_rows)
    detail_path = os.path.join(common.RESULTS_DIR, "05_cv_detail.csv")
    detail.to_csv(detail_path, index=False)

    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    summary = (
        detail[detail["min_support_fraction"] == MAIN_FRACTION]
        .groupby(["attribute_set", "model"])[metrics]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    attributes = (
        detail[detail["min_support_fraction"] == MAIN_FRACTION]
        .groupby(["attribute_set"])["n_attributes"]
        .max()
    )
    summary["n_attributes"] = summary["attribute_set"].map(attributes)
    summary_path = os.path.join(common.RESULTS_DIR, "05_summary.csv")
    summary.to_csv(summary_path, index=False)

    sweep = (
        detail.groupby(["min_support_fraction", "attribute_set", "model"])[
            ["accuracy", "f1", "auc"]
        ]
        .mean()
        .round(4)
        .reset_index()
    )
    sweep_path = os.path.join(common.RESULTS_DIR, "05_support_sweep.csv")
    sweep.to_csv(sweep_path, index=False)

    importance_rows = [
        {
            "attribute": name,
            "mean_importance": round(float(np.mean(values)), 6),
            "folds_present": len(values),
            "kind": "descriptor" if name in descriptor_names else "subgraph",
        }
        for name, values in importance.items()
    ]
    importance_rows.sort(key=lambda row: row["mean_importance"], reverse=True)
    importance_path = os.path.join(common.RESULTS_DIR, "05_feature_importance.csv")
    with open(importance_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["attribute", "kind", "mean_importance", "folds_present"]
        )
        writer.writeheader()
        writer.writerows(importance_rows[:40])

    selected_path = os.path.join(common.RESULTS_DIR, "05_selected_patterns.csv")
    with open(selected_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected_rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)

    print(f"\nsubgraph matches computed: {features.matches}, from cache: {features.cached}")
    print(f"\nmean over {N_FOLDS} folds at min_support={MAIN_FRACTION:.0%}\n")
    print(
        summary[["attribute_set", "model", "accuracy_mean", "f1_mean", "auc_mean"]]
        .to_string(index=False)
    )
    print(f"\nwrote {detail_path}\nwrote {summary_path}\nwrote {sweep_path}")
    print(f"wrote {importance_path}\nwrote {selected_path}")


if __name__ == "__main__":
    main()
