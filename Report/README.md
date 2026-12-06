# Workshop report and M3 graph mining

Seminars S1a, Explainable AI within Data Mining. M.EIC 2026/27, FEUP.

Molecules from the CPDBAS files given in class are converted into graph
transactions, mined with gSpan, and the frequent subgraphs are turned into
binary attributes for ordinary propositional learners.

The report covers M1 (Aleph), M2 (the Weka benchmark in [M2](../../M2/README.md)),
and M3 (the CPDBAS pipeline in this folder).

## Rebuild the PDF from the saved results

From `workshop/Report/report`, run `latexmk -pdf -jobname=report main.tex`.
With Tectonic, run `tectonic -X compile main.tex` in the same folder to produce
`main.pdf`.

## Rerun the M3 pipeline

```bash
cd workshop/Report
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

The verification run used Python 3.13 and the versions in `requirements.txt`.
On Windows, run the following in PowerShell from `workshop/Report`.

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
foreach ($script in (Get-ChildItem scripts -Filter '0*.py' | Sort-Object Name)) {
    & ./.venv/Scripts/python.exe $script.FullName
    if ($LASTEXITCODE -ne 0) { break }
}
```

Each molecule's test fold and equivalent graph group are recorded in
`results/05_folds.csv`.

## Headline result

3-fold cross-validation over 979 molecules (475 positive, 504 negative);
majority-class baseline 0.515.

| Attribute set | Random Forest accuracy |
|---|---|
| descriptors only (19) | 0.654 |
| subgraphs only (100) | 0.660 |
| combined (119) | **0.713** |
