"""Harmonised, reduced CIFAR-10 benchmark: NNGP and NTK kernel regression versus gradient-descent-trained finite-width fully
connected ReLU networks, one protocol for all methods.

Protocol (identical for every method): 5000 class-balanced random training images (a different subset for each seed), the full
10000-image official test set, per-channel standardisation with training-subset statistics, no augmentation, flattened 3072-dim
input, squared loss on one-hot targets, NTK parametrisation with sw2=2, sb2=0.1. Kernel ridge strength is chosen on a held-out
block of 1000 of the training images from {1e-4,...,1} x mean(diag K) and the kernel is then refit on all 5000; the
networks are not tuned (lr = 1/sigma_max of the infinite-width NTK Gram matrix, T full-batch steps), so they are an UNTUNED
reference, not a best-case finite-network result. Test data are never used for any choice."""
import numpy as np
from common import *
from nngp_survey import data, kernels as K
from nngp_survey.networks import MLPMulti
from nngp_survey.stats import summarize

NTR = 500 if QUICK else 5000; NTE = 1000 if QUICK else 10000
T = 20 if QUICK else 100
KDEPTHS = [1, 2] if QUICK else [1, 2, 4]; LNET = 2
WIDTHS = [64] if QUICK else [256, 1024]
SW2, SB2 = 2.0, 0.1
RIDGES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
acc = lambda F, y: float(np.mean(F.argmax(1) == y))
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
out = {}


def ridge_select(Kxx, Y, y):
    nv = len(Y) // 5; tr, va = slice(0, len(Y) - nv), slice(len(Y) - nv, len(Y)); m = np.mean(np.diag(Kxx)); best = None
    w, V = np.linalg.eigh(Kxx[tr, tr]); P = V.T @ Y[tr]
    for lr_ in RIDGES:
        A = Kxx[va, tr] @ (V @ (P / (w + lr_ * m)[:, None])); a = acc(A, y[va])
        if best is None or a > best[0]: best = (a, lr_)
    return best[1]


def ridge_pred(Ksx, Kxx, Y, rl):
    m = np.mean(np.diag(Kxx)); w, V = np.linalg.eigh(Kxx)
    return Ksx @ (V @ ((V.T @ Y) / (w + rl * m)[:, None]))


for seed in SEEDS:
    r = rng(seed, 15)
    Xtr, ytr, Xte, yte = data.cifar10(n_train=NTR, rng=r); Xte, yte = Xte[:NTE], yte[:NTE]
    Y = np.eye(10)[ytr]
    for L in KDEPTHS:
        Ths, Thx, Ks, Kx = K.ntk_cross(Xtr, Xte, L, SW2, SB2, "relu", return_k=True)
        for name, (Gs, Gx) in {"NNGP": (Ks, Kx), "NTK": (Ths, Thx)}.items():
            rl = ridge_select(Gx, Y, ytr); F = ridge_pred(Gs, Gx, Y, rl)
            out.setdefault(f"{name} ridge, L={L}", []).append(acc(F, yte)); out.setdefault(f"{name} ridge, L={L} [ridge]", []).append(rl)
        if L == LNET:
            w, V = np.linalg.eigh(Thx); lr = 1.0 / w[-1]; wc = np.clip(w, 1e-12, None)
            with np.errstate(divide="ignore"):
                g = -np.expm1(T * np.log1p(-lr * wc)) / wc
            F_ker = Ths @ (V @ (g[:, None] * (V.T @ Y)))
            out.setdefault(f"NTK GD {T} steps, L={L}", []).append(acc(F_ker, yte))
        del Ths, Thx, Ks, Kx
    for N in WIDTHS:
        net = MLPMulti(r, Xtr.shape[1], N, LNET, SW2, SB2, "relu", 10)
        f0_tr = net.forward(Xtr)[0]; f0_te = net.forward(Xte)[0]; ok = True
        for _ in range(T):
            loss = net.gd_step(Xtr, Y, f0_tr, lr)
            if not np.isfinite(loss) or loss > 1e12: ok = False; break
        if not ok: out.setdefault(f"net N={N} diverged", []).append(1); continue
        f_te = net.forward(Xte)[0] - f0_te
        out.setdefault(f"net N={N} (centred), L={LNET}, {T} steps", []).append(acc(f_te, yte))
        out.setdefault(f"net N={N} gap to NTK GD", []).append(rel(f_te, F_ker))
        out.setdefault(f"net N={N} train loss", []).append(loss / len(Xtr))
    print("seed", seed, "done", {k: round(v[-1], 4) for k, v in out.items() if "ridge]" not in k}, flush=True)
res = {"setup": dict(n_train=NTR, n_test=len(Xte), steps=T, sw2=SW2, sb2=SB2, widths=WIDTHS, kernel_depths=KDEPTHS, net_depth=LNET, ridges=RIDGES, seeds=SEEDS), "results": {k: summarize(v) for k, v in out.items()}}
for k, v in res["results"].items(): print(f"{k:45s} {v}")
save_json("e15_cifar_bench.json", res)
