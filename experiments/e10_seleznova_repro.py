"""Reproduction of the NTK-dispersion experiment of Seleznova & Kutyniok (ICML 2022, their Figure 1) for ReLU networks in
standard parametrisation with zero-initialised trainable biases and input dimension n0 = M: the ratio
E[Theta^2(x,x)] / E^2[Theta(x,x)] at initialisation versus lambda = L/M in the ordered, edge-of-chaos and chaotic phases.
Independent replicates: each seed repeats the whole experiment (fresh initialisations, one fixed unit-norm input per seed)."""
import numpy as np
from common import *
from nngp_survey.networks import sp_ntk_multi
from nngp_survey.stats import summarize

WIDTHS = [40, 60] if QUICK else [100, 200, 500]; NINIT = 100 if QUICK else 500
LAMS = [0.1, 0.3] if QUICK else [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]; SIGMAS = [0.8, 2.0, 3.5]


def ratio(logs, r):
    """Split-sample estimator: mu2 from one half, an unbiased mu1^2 from the other half (independent numerator and
    denominator); the common scale is removed in log space, which leaves the ratio unchanged."""
    t = np.exp(logs - logs.max()); r.shuffle(t); h = len(t) // 2; a, b = t[:h], t[h:]
    mu2 = np.mean(a ** 2); m1b = b.mean(); mu1sq = len(b) / (len(b) - 1) * (m1b ** 2 - np.mean(b ** 2) / len(b))
    return mu2 / mu1sq


res = {"setup": dict(widths=WIDTHS, n_init=NINIT, lambdas=LAMS, sigma_w2=SIGMAS, seeds=SEEDS, estimator="split-sample unbiased ratio"), "ratio": {}}
for M in WIDTHS:
    Ls = sorted({max(1, int(round(l * M))) for l in LAMS})
    acc = {(L, s, k): [] for L in Ls for s in SIGMAS for k in ("total", "W", "b")}
    for seed in SEEDS:
        r = rng(seed, 10); x0 = r.standard_normal(M); x0 /= np.linalg.norm(x0)
        samples = {(L, s): [] for L in Ls for s in SIGMAS}
        for i in range(NINIT):
            o = sp_ntk_multi(r, M, Ls, SIGMAS, x0)
            for key, v in o.items(): samples[key].append(v)
        for (L, s), v in samples.items():
            v = np.array(v)
            for j, k in enumerate(("total", "W", "b")): acc[(L, s, k)].append(ratio(v[:, j], r))
        print(f"M={M} seed {seed} done", flush=True)
    res["ratio"][str(M)] = {f"L={L},sw2={s},{k}": dict(lam=L / M, **summarize(acc[(L, s, k)])) for (L, s, k) in acc}
save_json("e10_seleznova_repro.json", res)
