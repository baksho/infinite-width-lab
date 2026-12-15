"""Companion to e09. e09 measures the gap of ONE trained network to the infinite-width NTK prediction; that gap contains the
initialisation-to-initialisation fluctuation, which the literature puts at order sqrt(L/N) (std) rather than L/N (mean correction).
Here K networks per cell are trained and their ensemble-mean prediction is compared with the NTK prediction; the squared bias is
estimated without the finite-K noise term:  bias^2 = |fbar - f_ker|^2 - (1/(K(K-1))) sum_i |f_i - fbar|^2   (can be negative by noise).
Also reports the single-network fluctuation std.  A check of a quoted claim (Table 6, row 4), not a new result."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.data import subset
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

X_all, y_all = load_data(); NTR, NTE, T = (40, 60, 60) if QUICK else (100, 200, 300)
WIDTHS = [32, 64] if QUICK else [32, 64, 128, 256]; DEPTHS = [1, 4] if QUICK else [1, 2, 4, 8, 16]; KENS = 4 if QUICK else 12
SW2, SB2 = 2.0, 0.1
cells = {(N, L): dict(bias2=[], fluct=[], single=[], ndiv=0) for N in WIDTHS for L in DEPTHS}
for seed in SEEDS:
    r = rng(seed, 11)
    X, y, _ = subset(r, X_all, y_all, NTR + NTE); Xtr, ytr, Xte = X[:NTR], y[:NTR], X[NTR:]
    for L in DEPTHS:
        Ths, Thx = K.ntk_joint(Xtr, Xte, L, SW2, SB2, "relu")
        w, V = np.linalg.eigh(Thx); lr = 1.0 / w[-1]; wc = np.clip(w, 1e-12, None)
        with np.errstate(divide='ignore'):
            g = -np.expm1(T * np.log1p(-lr * wc)) / wc
        f_ker = Ths @ (V @ (g * (V.T @ ytr))); nk = np.linalg.norm(f_ker)
        for N in WIDTHS:
            fs = []
            for _k in range(KENS):
                net = MLP(r, X.shape[1], N, L, SW2, SB2, "relu"); f0tr = net.forward(Xtr)[0]; f0te = net.forward(Xte)[0]; ok = True
                for _ in range(T):
                    loss = net.gd_step(Xtr, ytr, f0tr, lr)
                    if not np.isfinite(loss) or loss > 1e8: ok = False; break
                if ok: fs.append(net.forward(Xte)[0] - f0te)
                else: cells[(N, L)]["ndiv"] += 1
            if len(fs) < 4: continue
            fs = np.array(fs); k = len(fs); fb = fs.mean(0)
            var_term = np.sum((fs - fb) ** 2) / (k * (k - 1))
            c = cells[(N, L)]
            c["bias2"].append((np.sum((fb - f_ker) ** 2) - var_term) / nk ** 2)      # relative squared bias estimate (signed)
            c["fluct"].append(np.sqrt(np.sum((fs - fb) ** 2) / (k - 1) / k * k) / nk)  # sqrt(mean_i |f_i - fbar|^2 * k/(k-1)) / |f_ker|
            c["single"].append(np.mean([np.linalg.norm(f - f_ker) / nk for f in fs]))
    print("seed", seed, "done", flush=True)
res = {"setup": dict(n_train=NTR, n_test=NTE, steps=T, ensemble=KENS, sw2=SW2, sb2=SB2, widths=WIDTHS, depths=DEPTHS), "cells": {}}
for (N, L), c in cells.items():
    if not c["bias2"]: continue
    res["cells"][f"N={N},L={L}"] = dict(lam=L / N, n_diverged=c["ndiv"], bias2=summarize(c["bias2"]), fluct=summarize(c["fluct"]), single=summarize(c["single"]))
    b = np.array(c["bias2"]); print(f"N={N:4d} L={L:2d} L/N={L/N:7.4f} bias^2(rel) {b.mean():+.4f} ± {b.std(ddof=1):.4f}  fluct {np.mean(c['fluct']):.4f}  single {np.mean(c['single']):.4f}  div {c['ndiv']}", flush=True)
save_json("e11_ensemble_bias.json", res)
