# W3 / Module M3 - Graph Mining in data pre-processing
#
#   make            run the whole pipeline and build the report
#   make pipeline   run the data/mining/evaluation steps only
#   make report     rebuild report/report.pdf from the current results
#   make clean      remove generated files (keeps the virtual environment)

PY      := .venv/bin/python
SCRIPTS := scripts
RESULTS := results
DATA    := data
REPORT  := report

.PHONY: all pipeline report clean distclean venv

all: report

venv:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

pipeline: $(RESULTS)/03_top_patterns.csv $(RESULTS)/05_summary.csv

$(DATA)/labels.csv: $(SCRIPTS)/01_prepare.py $(SCRIPTS)/common.py ../CPDBAS_semGspan/20210130_CPDBAS.sdf ../CPDBAS_semGspan/cpdbas.f ../CPDBAS_semGspan/cpdbas.n
	$(PY) $<

$(DATA)/positives.gspan: $(SCRIPTS)/02_to_gspan.py $(DATA)/labels.csv
	$(PY) $<

$(RESULTS)/03_top_patterns.csv: $(SCRIPTS)/03_mine.py $(DATA)/positives.gspan
	$(PY) $<

$(DATA)/descriptors.csv: $(SCRIPTS)/04_features.py $(DATA)/labels.csv
	$(PY) $<

$(RESULTS)/05_summary.csv: $(SCRIPTS)/05_evaluate.py $(SCRIPTS)/mining.py $(DATA)/descriptors.csv $(DATA)/positives.gspan
	$(PY) $<

$(REPORT)/tables/summary.tex: $(SCRIPTS)/06_tables.py $(RESULTS)/05_summary.csv $(RESULTS)/03_top_patterns.csv
	$(PY) $<

$(REPORT)/figures/accuracy_by_model.pdf: $(SCRIPTS)/07_figures.py $(RESULTS)/05_summary.csv
	$(PY) $<

report: $(REPORT)/tables/summary.tex $(REPORT)/figures/accuracy_by_model.pdf
	cd $(REPORT) && latexmk -pdf -silent -jobname=report main.tex
	@echo "built $(CURDIR)/$(REPORT)/report.pdf"

clean:
	cd $(REPORT) && latexmk -C -jobname=report main.tex 2>/dev/null || true
	rm -rf $(DATA)/folds

distclean: clean
	rm -rf $(DATA) $(RESULTS) $(REPORT)/tables $(REPORT)/figures
