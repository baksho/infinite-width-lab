# nngp-survey-code

Numerical verification code for the survey

> **Neural Networks as Gaussian Processes: A Survey of the Infinite-Width Correspondence, the Neural Tangent Kernel, and Finite-Width Corrections**
> (authors to be added; arXiv link to be added)

The code reproduces every number and figure that the paper reports as "computed for this survey" (Appendix A): the closed-form Gaussian expectations behind the NNGP and NTK recursions, the kernel recursions themselves, the $1/N$ scaling of kernel fluctuations, NTK drift during training, the NNGP-posterior / NTK-ensemble comparison, a reproduction of the NTK-dispersion experiment of Seleznova & Kutyniok (ICML 2022), and a check of how far a trained finite network is from its infinite-width NTK prediction. It uses only NumPy and SciPy (no deep-learning framework), runs on a CPU, and takes about one hour in total on two cores.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
pip install -e .                                      # makes `nngp_survey` importable
python -m pytest -q tests                             # 9 unit tests, a few seconds
QUICK=1 ./run_all.sh                                  # smoke test: tiny sizes, 2 seeds, writes quick_* files only
./run_all.sh                                          # full reproduction, about 1 hour, writes results/ and figures/
```

`run_all.sh` sets single-threaded BLAS, runs the tests, then every `experiments/eNN_*.py`, then the figures and the summary. Individual experiments can be run alone, e.g. `python experiments/e09_prediction_gap.py`. Each writes one JSON file to `results/`; `experiments/aggregate.py` turns them into `results/summary.md`; `experiments/make_figures.py` writes PDF and PNG figures to `figures/`.

## Setup used for the reported results

- **Networks.** Fully connected, NTK parameterization $z=(\sigma_w/\sqrt{\text{fan-in}})\,h W^\top+\sigma_b b$, 1 to 16 equal-width hidden layers, widths 32 to 2500; ReLU with $(\sigma_w^2,\sigma_b^2)=(2,0.1)$ unless stated, erf and tanh where stated. Backpropagation for the NTK is hand-written and tested against finite differences.
- **Data.** scikit-learn handwritten digits (1797 real images, $8\times8$, $d=64$): pixels in $[0,1]$, centred per feature, rescaled to mean $\|x\|^2/d=1$. Binary labels are $+1$ for even and $-1$ for odd digits. Subsets (2 to 200 images for most experiments, 1200 for `e12`-`e14`) are drawn anew for every seed from the whole set.
- **Seeds.** Every stochastic experiment is repeated for seeds 0 to 4; tables report mean $\pm$ sample standard deviation over seeds. Seeds are derived per experiment (`experiments/common.py`), so reruns reproduce the stored numbers on the same library versions (exact digits can differ across BLAS builds).
- **MNIST replication.** The data-dependent experiments (e02, e03, e05, e06, e08, e09, e11) were also run on the MNIST training set (60000 images, d=784, same preprocessing and labels, same hyperparameters, 5 seeds); results are in `results/*_mnist.json`, `results/summary_mnist.md` and `figures/*_mnist.*`. The MNIST files are not redistributed: download them and put the uncompressed `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte` and `t10k-labels-idx1-ubyte` into `data/mnist/` (or set `NNGP_MNIST_DIR`), then run `./run_mnist.sh`.
- **Reduced CIFAR-10 benchmark (`e15_cifar_bench`, `./run_cifar.sh`).** One protocol for kernels and finite networks: 5000 class-balanced training images, the 10000 official test images, 5 seeds; NNGP/NTK ridge regression (ridge chosen on a held-out fifth of the training set) versus untuned fully connected networks trained for 100 steps. Needs the CIFAR-10 python batches (`cifar-10-batches-py/`) under `data/cifar10/` or in `NNGP_CIFAR_DIR`; not redistributed. Results: kernel ridge 44.5 to 47.0 %, networks 38.0 % (N=256) and 39.6 % (N=1024); these networks were trained for only 100 steps and not tuned, so this is not a statement that finite networks are worse than kernels (see the longer GPU run below).
- **Larger benchmark on a GPU (`gpu/cifar_benchmark_gpu.py`, results in `results/cifar_gpu_results.json`).** Same protocol with 10000 training images, depths 1, 2, 4, 8 and network widths 256, 1024, 4096, in PyTorch (run on a Colab GPU; usage in the script header; peak memory about 4 GB at 10000 images, an estimate). Kernel ridge 48.6 to 50.5 %, untuned networks 38.4 to 40.2 %; the gap to the NTK prediction falls from 0.22 to 0.07 as N goes from 256 to 4096.
- **Longer training on a GPU (`gpu/cifar_convergence_gpu.py`, results in `results/cifar_convergence_results.json`, figure `fig_cifar_conv`).** 10000 training images, 5 seeds, depth-two networks of width 256 and 1024 trained for up to 7000 full-batch steps with step sizes m/sigma_max for m = 1.0, 1.5, 1.9; records test accuracy, gap to the NTK gradient-descent prediction and training loss at 100, 300, 1000, 3000, 5000 and 7000 steps (run on a Colab GPU). In our run the NTK dynamics reach the NTK ridge accuracy (about 50 %) but the networks plateau at about 44 % (N=256) and 46 % (N=1024), and their gap to the NTK prediction grows with training length. The best network setting is read off the test set (no validation split), so it is optimistic; no weight decay, squared loss only.
- **Not run.** The full MNIST training set (60000 images) is not used for training (its kernel matrices do not fit in 8 GB of memory): training sets have at most 1200 images. Convolutional or attention models are not included; the paper quotes them from the literature.

## Experiments and main results

| Script | What it checks | Result (mean ± s.d. over 5 seeds unless stated) |
|---|---|---|
| `e01_closed_forms` | Table of Gaussian expectations: quadrature and Monte Carlo (4e6 samples) | erf, erf', bump agree with quadrature to 1.4e-15; ReLU 5e-4, ReLU' 1.9e-2 (quadrature of non-smooth integrands); Monte Carlo max abs z about 1 to 2 for the correct formulas, about 2100 for a deliberately wrong bump formula |
| `e02_recursion` | NNGP recursion vs width-2500 networks (20 averaged, 4 layers) | max abs error / max entry: 1.0 to 2.4 % (ReLU), 1.0 to 1.7 % (erf) |
| `e03_scaling` | $N\cdot\mathrm{Var}[\hat K]$ vs width 64 to 1024 (300 networks) | no trend in N; log-log slope of Var vs N: -0.97 ± 0.03, -1.00 ± 0.02, -1.00 ± 0.02, -0.99 ± 0.04 (layers 1 to 4) |
| `e04_signal_prop` | $\chi_1$ vs finite-difference slope (tanh) | agreement to 4 digits (deterministic) |
| `e05_ntk_recursion` | NTK recursion vs empirical NTK (3 layers) | error 0.102 ± 0.018 (N=500, 8 nets) down to 0.015 ± 0.005 (N=2000, 32 nets); finite-difference gradient check 3.9e-11 |
| `e06_ntk_drift` | relative NTK change after 200 GD steps, N = 50 to 1600 | 1.16 → 0.081; log-log slope -0.78 ± 0.04 (local slopes -0.53 to -0.89): between 1/√N and 1/N, neither established |
| `e07_gp_ode` | GP posterior and NTK ODE solutions | 0 and about 4e-12 |
| `e08_ensemble` | ensemble law vs Monte Carlo (2e6 draws); Θ=K reduction | MC deviation at the MC error scale; reduction exact to 5e-16 |
| `e09_prediction_gap` | single trained network vs infinite-width NTK prediction, L = 1 to 16, N = 32 to 512 | gap 0.10 to 1.25; falls with N (exponent -0.43 to -0.27), grows with L (+0.48 to +0.64); **no collapse in L/N** |
| `e10_seleznova_repro` | NTK dispersion vs λ = L/M, three phases, M = 100, 200, 500 | ordered phase 1.00; chaotic phase follows Eq. (8) of Seleznova & Kutyniok within scatter for λ ≤ 0.3; heavy-tailed for larger λ |
| `e12_large_drift`, `e13_large_gap`, `e14_large_bias` | drift, prediction gap and ensemble-mean bias with **1200 training images**; test sets: 200 held-out images and a large test set (MNIST: official 10000 test images; digits: the 597 unused images); reduced grids for cost (see script docstrings) | gap 0.10–0.60 (digits), 0.17–0.80 (MNIST), again no collapse in L/N; with 1200 images the ensemble-mean bias **is resolved**: squared bias grows monotonically with L/N (digits 0.0008 to 0.083, MNIST 0.0026 to 0.231), consistent with a correction controlled by L/N but not proportional to it; drift 0.77 → 0.157 (digits), 0.95 → 0.33 (MNIST) for N = 50 to 800, local slopes still steepening, no asymptotic rate claimed |
| `e11_ensemble_bias` | ensemble-mean bias of the prediction gap (12 networks per cell) | estimated squared bias consistent with zero; the gap is fluctuation-dominated, so the L/N statement for the mean is neither confirmed nor contradicted |

On MNIST the same conclusions hold (1/N slopes -1.01 to -0.99; drift slope -0.72 ± 0.06; prediction gap 0.16 to 1.71 without collapse in L/N; ensemble-mean bias consistent with zero); see `results/summary_mnist.md`.

The complete tables are in `results/summary.md`; raw per-seed values are in `results/*.json`; console logs are in `results/logs/`.

## Notes on what these checks do and do not show

- `e09` and `e11` verify a claim quoted from the literature (finite-width corrections controlled by $L/N$); they are not presented as new results, and a literature search did not find an earlier measurement of exactly this quantity, which does not imply that none exists.
- `e10` uses a split-sample estimator for the dispersion ratio, which need not coincide with the estimator of the original paper, and does not overlay the original paper's edge-of-chaos formula (its transcription could not be verified).
- At 100 training images the ensemble-mean bias is below the resolution of `e11`; at 1200 images (`e14`) it is resolved. Both are reported in the paper.
- With 5 seeds the reported standard deviations are rough.

## Repository layout

```
src/nngp_survey/   kernels.py (closed forms, recursions), networks.py (MLP, NTK, SP sampler), data.py, stats.py, plotting.py
experiments/       e01 ... e11, aggregate.py, make_figures.py, common.py
tests/             unit tests (closed forms, gradients, recursions, samplers)
results/           JSON results, summary.md, logs/
data/mnist/        (empty; place MNIST IDX files here, see above)
data/cifar10/      (empty; place cifar-10-batches-py/ here, see above)
gpu/               cifar_benchmark_gpu.py, cifar_convergence_gpu.py (PyTorch, GPU/Colab)
figures/           all paper figures (PDF + PNG; serif fonts, centred bold titles)
paper/             LaTeX source, bibliography, figures and compiled PDF of the survey
```

## License and citation

MIT License (see `LICENSE`; the copyright holder is a placeholder). If you use this code, please cite the survey; machine-readable metadata is in `CITATION.cff` (placeholders to be completed).
