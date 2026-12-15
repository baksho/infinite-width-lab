"""Prediction gap (as e09) with 1200 training images and two test sets: 200 held-out images and the large test set
(MNIST: official 10000 test images; digits: all 597 images not used for training)."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

NTR, T = (100, 30) if QUICK else (1200, 300)
WIDTHS = [32, 64] if QUICK else [32, 64, 128, 256]; DEPTHS = [1, 2] if QUICK else [1, 2, 4, 8, 16]
SW2, SB2 = 2.0, 0.1
SETS = ("t200", "full")
cells = {(N, L): {k: [] for k in ("gap_t200", "gap_full", "err_net_full", "err_ker_full", "mse_net_full", "mse_ker_full")} | {"diverged": 0} for N in WIDTHS for L in DEPTHS}
for seed in SEEDS:
    r = rng(seed, 13); (Xtr, ytr), (X2, y2), (Xf, yf) = large_split(r, NTR)
    Xte = np.vstack([X2, Xf]); n2 = len(X2)
    for L in DEPTHS:
        Ths, Thx = K.ntk_cross(Xtr, Xte, L, SW2, SB2, "relu")
        w, V = np.linalg.eigh(Thx); lr = 1.0 / w[-1]; wc = np.clip(w, 1e-12, None)
        with np.errstate(divide='ignore'):
            g = -np.expm1(T * np.log1p(-lr * wc)) / wc
        f_ker = Ths @ (V @ (g * (V.T @ ytr)))
        for N in WIDTHS:
            net = MLP(r, Xtr.shape[1], N, L, SW2, SB2, "relu")
            f0_tr = net.forward(Xtr)[0]; f0_te = net.forward(Xte)[0]; ok = True
            for _ in range(T):
                loss = net.gd_step(Xtr, ytr, f0_tr, lr)
                if not np.isfinite(loss) or loss > 1e12: ok = False; break
            c = cells[(N, L)]
            if not ok: c["diverged"] += 1; continue
            f_net = net.forward(Xte)[0] - f0_te
            rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
            c["gap_t200"].append(rel(f_net[:n2], f_ker[:n2])); c["gap_full"].append(rel(f_net[n2:], f_ker[n2:]))
            c["err_net_full"].append(np.mean(np.sign(f_net[n2:]) != yf)); c["err_ker_full"].append(np.mean(np.sign(f_ker[n2:]) != yf))
            c["mse_net_full"].append(np.mean((f_net[n2:] - yf) ** 2)); c["mse_ker_full"].append(np.mean((f_ker[n2:] - yf) ** 2))
    print("seed", seed, "done", flush=True)
res = {"setup": dict(n_train=NTR, n_test_small=200, n_test_full=len(Xf), steps=T, sw2=SW2, sb2=SB2, lr="1/sigma_max(Theta_inf(X,X))", widths=WIDTHS, depths=DEPTHS), "cells": {}}
for (N, L), c in cells.items():
    if not c["gap_full"]: continue
    res["cells"][f"N={N},L={L}"] = dict(lam=L / N, n_diverged=c["diverged"], **{k: summarize(v) for k, v in c.items() if k != "diverged"})
    print(f"N={N:4d} L={L:2d} L/N={L/N:7.4f}  gap200 {np.mean(c['gap_t200']):.4f}  gapfull {np.mean(c['gap_full']):.4f} ± {np.std(c['gap_full'], ddof=1):.4f}  err net/ker {np.mean(c['err_net_full']):.3f}/{np.mean(c['err_ker_full']):.3f}  (diverged {c['diverged']})", flush=True)
save_json("e13_large_gap.json", res)
