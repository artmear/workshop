"""Step 3 - mine frequent subgraphs over the whole dataset (descriptive).

This step characterises the pattern space: how many frequent subgraphs exist
at each minimum support, how large they are, and which ones are the most
discriminative between the two classes.

These numbers describe the data; they are NOT the features used for the
reported accuracies.  Choosing patterns with the labels of every molecule and
then testing on those same molecules would leak information, so step 5 repeats
the mining inside each cross-validation fold, using the training part only.

Inputs  : W3/data/molecules.sdf
Outputs : W3/results/03_pattern_counts.csv, W3/results/03_top_patterns.csv,
          W3/data/patterns_full.json
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import mining

SUPPORT_FRACTIONS = (0.20, 0.10, 0.05, 0.02)
MAX_VERTICES = 7
TOP_N = 25
N_VERIFY = 40          # patterns re-checked against our own subgraph matcher


def main() -> None:
    common.ensure_dirs()
    regids, labels, graphs = mining.load_molecule_graphs()
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    print(f"{len(graphs)} graphs: {n_pos} positive, {n_neg} negative")

    transactions = os.path.join(common.DATA_DIR, "mining_all.gspan")
    mining.write_transactions(transactions, graphs)

    count_rows = []
    all_patterns: dict[float, list[mining.Pattern]] = {}

    for fraction in SUPPORT_FRACTIONS:
        threshold = max(2, int(round(fraction * len(graphs))))
        started = time.time()
        patterns = mining.mine(
            transactions, min_support=threshold, max_vertices=MAX_VERTICES
        )
        elapsed = time.time() - started
        all_patterns[fraction] = patterns

        sizes = [p.n_vertices for p in patterns]
        count_rows.append(
            {
                "min_support_fraction": fraction,
                "min_support_absolute": threshold,
                "n_patterns": len(patterns),
                "max_pattern_vertices": max(sizes) if sizes else 0,
                "mean_pattern_vertices": round(sum(sizes) / len(sizes), 2) if sizes else 0,
                "n_patterns_2_vertices": sum(1 for s in sizes if s == 2),
                "n_patterns_3_vertices": sum(1 for s in sizes if s == 3),
                "n_patterns_4_vertices": sum(1 for s in sizes if s == 4),
                "n_patterns_5_or_more": sum(1 for s in sizes if s >= 5),
                "mining_seconds": round(elapsed, 2),
            }
        )
        print(
            f"min_support={fraction:.0%} ({threshold:>3} graphs): "
            f"{len(patterns):>4} patterns in {elapsed:5.1f}s"
        )

    # --- does our own occurrence test agree with gSpan's support? ---
    # The attributes are built with a subgraph matcher of our own, while the
    # patterns come from gSpan; if the two used a different notion of
    # occurrence, the attribute columns would not mean what the mining meant.
    sample = all_patterns[min(SUPPORT_FRACTIONS)]
    sample = sorted(sample, key=lambda p: p.support, reverse=True)[:N_VERIFY]
    mismatches = 0
    for pattern in sample:
        ours = {i for i, graph in enumerate(graphs) if mining.occurs_in(pattern.graph, graph)}
        if ours != pattern.gids:
            mismatches += 1
    print(
        f"\noccurrence check: {len(sample) - mismatches}/{len(sample)} patterns "
        f"match gSpan's support exactly"
    )
    check_path = os.path.join(common.RESULTS_DIR, "03_occurrence_check.csv")
    with open(check_path, "w", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle)
        out.writerow(["quantity", "value"])
        out.writerow(["patterns checked", len(sample)])
        out.writerow(["patterns agreeing with gSpan support", len(sample) - mismatches])
        out.writerow(["mismatches", mismatches])

    counts_path = os.path.join(common.RESULTS_DIR, "03_pattern_counts.csv")
    with open(counts_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(count_rows[0]))
        writer.writeheader()
        writer.writerows(count_rows)

    # --- discriminative power of each pattern at the lowest support ---
    fraction = min(SUPPORT_FRACTIONS)
    patterns = all_patterns[fraction]
    positives = {i for i, label in enumerate(labels) if label == 1}

    scored = []
    for pattern in patterns:
        hits_pos = len(pattern.gids & positives)
        hits_neg = pattern.support - hits_pos
        freq_pos = hits_pos / n_pos
        freq_neg = hits_neg / n_neg
        scored.append(
            {
                "pattern": mining.pattern_to_smiles(pattern.graph),
                "edges": mining.pattern_to_text(pattern.graph),
                "n_vertices": pattern.n_vertices,
                "n_edges": pattern.n_edges,
                "support": pattern.support,
                "support_positive": hits_pos,
                "support_negative": hits_neg,
                "frequency_positive": round(freq_pos, 4),
                "frequency_negative": round(freq_neg, 4),
                "difference": round(freq_pos - freq_neg, 4),
                "growth_rate": round((freq_pos + 1e-6) / (freq_neg + 1e-6), 3),
            }
        )

    scored.sort(key=lambda row: abs(row["difference"]), reverse=True)
    top_path = os.path.join(common.RESULTS_DIR, "03_top_patterns.csv")
    with open(top_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored[:TOP_N])

    patterns_path = os.path.join(common.DATA_DIR, "patterns_full.json")
    with open(patterns_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "min_support_fraction": fraction,
                "min_support_absolute": max(2, int(round(fraction * len(graphs)))),
                "max_vertices": MAX_VERTICES,
                "n_patterns": len(patterns),
                "patterns": scored,
            },
            handle,
            indent=1,
        )

    print(f"\nmost discriminative patterns at min_support={fraction:.0%}:")
    print(f"{'pattern':<22}{'freq+':>8}{'freq-':>8}{'diff':>8}")
    for row in scored[:12]:
        print(
            f"{row['pattern'][:21]:<22}{row['frequency_positive']:>8.3f}"
            f"{row['frequency_negative']:>8.3f}{row['difference']:>8.3f}"
        )
    print(f"\nwrote {counts_path}\nwrote {top_path}\nwrote {patterns_path}")


if __name__ == "__main__":
    main()
