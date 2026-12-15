"""Ensemble-mean bias (as e11) with 1200 training images; reduced grid because of cost: widths 32, 64; depths 1, 4, 16;
8 networks per cell and seed. Squared relative bias of the ensemble mean with the finite-ensemble noise subtracted, on the
200-image and the large test set."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

NTR, T = (100, 30) if QUICK else (1200, 300)
WIDTHS = [32] if QUICK else [32, 64]; DEPTHS = [1, 4] if QUICK else [1, 4, 16]; KENS = 4 if QUICK else 8
SW2, SB2 = 2.0, 0.1
cells = {(N, L): dict(b200=[], bfull=[], fl_full=[], single_full=[], ndiv=0) for N in WIDTHS for L in DEPTHS}
for seed in SEEDS:
    r = rng(seed, 14); (Xtr, ytr), (X2, y2), (Xf, yf) = large_split(r, NTR)
    Xte = np.vstack([X2, Xf]); n2 = len(X2)
    for L in DEPTHS:
        Ths, Thx = K.ntk_cross(Xtr, Xte, L, SW2, SB2, "relu")
        w, V = np.linalg.eigh(Thx); lr = 1.0 / w[-1]; wc = np.clip(w, 1e-12, None)
        with np.errstate(divide='ignore'):
            g = -np.expm1(T * np.log1p(-lr * wc)) / wc
        f_ker = Ths @ (V @ (g * (V.T @ ytr)))
        for N in WIDTHS:
            fs = []
            for _k in range(KENS):
                net = MLP(r, Xtr.shape[1], N, L, SW2, SB2, "relu"); f0tr = net.forward(Xtr)[0]; f0te = net.forward(Xte)[0]; ok = True
                for _ in range(T):
                    loss = net.gd_step(Xtr, ytr, f0tr, lr)
                    if not np.isfinite(loss) or loss > 1e12: ok = False; break
                if ok: fs.append(net.forward(Xte)[0] - f0te)
                else: cells[(N, L)]["ndiv"] += 1
            if len(fs) < 4: continue
            fs = np.array(fs); k = len(fs); fb = fs.mean(0); c = cells[(N, L)]
            for sl, key in ((slice(0, n2), "b200"), (slice(n2, None), "bfull")):
                nk = np.linalg.norm(f_ker[sl]); var_term = np.sum((fs[:, sl] - fb[sl]) ** 2) / (k * (k - 1))
                c[key].append((np.sum((fb[sl] - f_ker[sl]) ** 2) - var_term) / nk ** 2)
            nk = np.linalg.norm(f_ker[n2:])
            c["fl_full"].append(np.sqrt(np.sum((fs[:, n2:] - fb[n2:]) ** 2) / (k - 1)) / nk)
            c["single_full"].append(np.mean([np.linalg.norm(f[n2:] - f_ker[n2:]) / nk for f in fs]))
    print("seed", seed, "done", flush=True)
res = {"setup": dict(n_train=NTR, steps=T, ensemble=KENS, sw2=SW2, sb2=SB2, widths=WIDTHS, depths=DEPTHS, n_test_full=len(Xf)), "cells": {}}
for (N, L), c in cells.items():
    if not c["bfull"]: continue
    res["cells"][f"N={N},L={L}"] = dict(lam=L / N, n_diverged=c["ndiv"], bias2_t200=summarize(c["b200"]), bias2_full=summarize(c["bfull"]), fluct_full=summarize(c["fl_full"]), single_full=summarize(c["single_full"]))
    print(f"N={N:4d} L={L:2d} bias2 full {np.mean(c['bfull']):+.4f} ± {np.std(c['bfull'], ddof=1):.4f}  fluct {np.mean(c['fl_full']):.4f} single {np.mean(c['single_full']):.4f} div {c['ndiv']}", flush=True)
save_json("e14_large_bias.json", res)
