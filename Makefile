.PHONY: test quick all figures
test:
	python -m pytest -q tests
quick:
	QUICK=1 ./run_all.sh
all:
	./run_all.sh
figures:
	python experiments/make_figures.py
