#!/usr/bin/env bash
# Repeat the data-dependent experiments on MNIST (needs data/mnist/train-*-idx*-ubyte, see README). About 20 to 30 minutes on 2 cores
# when the two halves run in parallel; run sequentially here for simplicity (about 1.5 hours).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DATASET=mnist
mkdir -p results/logs
for e in e02_recursion e03_scaling e05_ntk_recursion e06_ntk_drift e08_ensemble e09_prediction_gap e11_ensemble_bias e12_large_drift e13_large_gap e14_large_bias; do
  echo "=== $e"; python "experiments/$e.py" | tee "results/logs/${e}_mnist.log"
done
python experiments/make_figures.py
python experiments/aggregate.py
