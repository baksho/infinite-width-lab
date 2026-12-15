"""Verification of the claim that finite-width deviations at the edge of chaos are controlled by L/N: the gap between the
test predictions of a trained finite ReLU network (centred, f - f_0, NTK parametrisation) and the infinite-width NTK
prediction, after the same number of full-batch gradient steps with the same learning rate.
This is a check of a claim quoted from the literature (Table 6, row 4), not offered as a new result."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.data import subset
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

X_all, y_all = load_data(); NTR, NTE, T = (40, 60, 60) if QUICK else (100, 200, 300)
WIDTHS = [32, 64] if QUICK else [32, 64, 128, 256, 512]; DEPTHS = [1, 2, 4] if QUICK else [1, 2, 4, 8, 16]
SW2, SB2 = 2.0, 0.1                                                   # ReLU edge of chaos: sw2 = 2
cells = {(N, L): dict(gap=[], mse_net=[], mse_ker=[], diverged=0) for N in WIDTHS for L in DEPTHS}
for seed in SEEDS:
    r = rng(seed, 9)
    X, y, _ = subset(r, X_all, y_all, NTR + NTE); Xtr, ytr, Xte, yte = X[:NTR], y[:NTR], X[NTR:], y[NTR:]
    for L in DEPTHS:
        Ths, Thx = K.ntk_joint(Xtr, Xte, L, SW2, SB2, "relu")         # Theta(Xte,Xtr), Theta(Xtr,Xtr)
        w, V = np.linalg.eigh(Thx); lr = 1.0 / w[-1]
        # infinite-width, f_0 = 0 (centred), after T discrete GD steps: f_T(X) = (I - (I - lr*Theta)^T) y
        wc = np.clip(w, 1e-12, None)
        with np.errstate(divide='ignore'):
            g = -np.expm1(T * np.log1p(-lr * wc)) / wc            # (1-(1-lr w)^T)/w; the top mode has lr*w = 1 exactly
        f_ker = Ths @ (V @ (g * (V.T @ ytr)))
        for N in WIDTHS:
            net = MLP(r, X.shape[1], N, L, SW2, SB2, "relu")
            f0_tr = net.forward(Xtr)[0]; f0_te = net.forward(Xte)[0]
            ok = True
            for _ in range(T):
                loss = net.gd_step(Xtr, ytr, f0_tr, lr)
                if not np.isfinite(loss) or loss > 1e8: ok = False; break
            c = cells[(N, L)]
            if not ok: c["diverged"] += 1; continue
            f_net = net.forward(Xte)[0] - f0_te
            c["gap"].append(np.linalg.norm(f_net - f_ker) / np.linalg.norm(f_ker))
            c["mse_net"].append(np.mean((f_net - yte) ** 2)); c["mse_ker"].append(np.mean((f_ker - yte) ** 2))
    print("seed", seed, "done", flush=True)
res = {"setup": dict(n_train=NTR, n_test=NTE, steps=T, sw2=SW2, sb2=SB2, lr="1/sigma_max(Theta_inf(X,X))", widths=WIDTHS, depths=DEPTHS), "cells": {}}
for (N, L), c in cells.items():
    res["cells"][f"N={N},L={L}"] = dict(lam=L / N, n_converged=len(c["gap"]), n_diverged=c["diverged"],
        gap=summarize(c["gap"]) if c["gap"] else None, mse_net=summarize(c["mse_net"]) if c["gap"] else None, mse_kernel=summarize(c["mse_ker"]) if c["gap"] else None)
    if c["gap"]: print(f"N={N:4d} L={L:2d} L/N={L/N:7.4f}  gap {np.mean(c['gap']):.4f} ± {np.std(c['gap'], ddof=1) if len(c['gap'])>1 else 0:.4f}  (diverged {c['diverged']})")
save_json("e09_prediction_gap.json", res)
