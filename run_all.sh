#!/usr/bin/env bash
# Reproduce every number and figure of the paper's Appendices A and B (the CIFAR-10 benchmark of Appendix C is ./run_cifar.sh).  Single-threaded BLAS keeps runs reproducible across machines.
# Full run: about 2 hours on 2 CPU cores (the large-training-set experiments e12-e14 take most of it).  Smoke test: QUICK=1 ./run_all.sh (a few minutes, writes quick_* files only).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/logs
python -m pytest -q tests
for e in experiments/e0[0-9]_*.py experiments/e1[0-4]_*.py; do   # e15 (CIFAR-10) needs data, see run_cifar.sh
  echo "=== $e"; python "$e" | tee "results/logs/$(basename "$e" .py).log"
done
python experiments/make_figures.py
python experiments/aggregate.py
