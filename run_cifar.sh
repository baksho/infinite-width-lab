#!/usr/bin/env bash
# Reduced CIFAR-10 benchmark on CPU (5000 training images, 10000 test images, 5 seeds; about 1 hour on 2 cores).
# Needs the CIFAR-10 python batches (cifar-10-batches-py/) under data/cifar10/ or in $NNGP_CIFAR_DIR, see README.
# The full benchmark with larger training sets and wider networks is gpu/cifar_benchmark_gpu.py (GPU or Colab).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs
python experiments/e15_cifar_bench.py | tee results/logs/e15_cifar_bench.log
python experiments/make_figures.py
python experiments/aggregate.py
