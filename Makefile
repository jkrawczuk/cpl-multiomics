POETRY ?= poetry

.PHONY: tests smoke prepare-data run analyze check-results manuscript
tests:
	MPLCONFIGDIR=/tmp/cpl-matplotlib $(POETRY) run python -m unittest discover -s tests -v

smoke:
	$(POETRY) run cpl-smoke --output results/software-checks/smoke.json

prepare-data:
	$(POETRY) run python scripts/data/bootstrap.py
	$(POETRY) run python scripts/data/prepare.py

run:
	$(POETRY) run python scripts/paper/run.py

analyze:
	$(POETRY) run python scripts/paper/analyze.py

check-results:
	$(POETRY) run python scripts/paper/check_published_results.py

manuscript:
	latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build manuscript/mdpi/main.tex
