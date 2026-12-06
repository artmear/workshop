# W3: Graph mining in data pre-processing

Seminars S1a, Explainable AI within Data Mining. M.EIC 2026/27, FEUP.

Molecules from the CPDBAS files given in class are converted into graph
transactions, mined with gSpan, and the frequent subgraphs are turned into
binary attributes for ordinary propositional learners.

## Build everything

```bash
cd W3
make venv      # once: creates .venv with rdkit, gspan-mining, scikit-learn, ...
make report    # runs the pipeline (if needed) and builds report/report.pdf
```

`make pipeline` runs only the data/mining/evaluation steps.
The full run takes a few minutes; the evaluation step is the slow one.

## Layout

| Path | What it holds |
|---|---|
| `scripts/01_prepare.py` | cleans `cpdbas.f` / `cpdbas.n`, indexes the SDF, writes the labelled dataset |
| `scripts/02_to_gspan.py` | **the deliverable**: writes and validates `data/positives.gspan` and `data/negatives.gspan` |
| `scripts/03_mine.py` | descriptive mining over the whole dataset |
| `scripts/04_features.py` | baseline RDKit descriptors |
| `scripts/05_evaluate.py` | 3-fold cross-validation, mining repeated inside each fold |
| `scripts/06_tables.py`, `07_figures.py` | generate every table and figure of the report |
| `scripts/mining.py` | gSpan wrapper, pattern matching, SMILES rendering |
| `data/` | generated dataset and transaction files |
| `results/` | all result CSVs |
| `report/` | `main.tex` plus generated `tables/` and `figures/` → `report/report.pdf` |

## Before handing it in

Replace the placeholder names in `report/main.tex` (`\authorsplaceholder`,
near the top) with the group members, then run `make report` again.

## Headline result

3-fold cross-validation over 979 molecules (475 positive, 504 negative);
majority-class baseline 0.515.

| Attribute set | Random Forest accuracy |
|---|---|
| descriptors only (19) | 0.650 |
| subgraphs only (100) | 0.639 |
| combined (119) | **0.707** |
