#!/usr/bin/env python3
"""Full harmonised CIFAR-10 benchmark (GPU/Colab version of experiments/e15_cifar_bench.py).

Same protocol as the CPU version, with a larger training set and (optionally) wider networks:
  * class-balanced random training subset of --n-train images (a different subset per seed), the full 10000-image test set,
  * per-channel standardisation with training-subset statistics, no augmentation, 3072-dim flattened input,
  * squared loss on one-hot targets, NTK parametrisation (sw2=2, sb2=0.1), ReLU,
  * kernels (NNGP, NTK) of depth L in --depths: kernel ridge regression, ridge chosen on a held-out fifth of the training
    subset from {1e-4,1e-3,1e-2,1e-1,1} x mean(diag K), then refit on the whole subset,
  * finite networks: depth --net-depth, widths --widths, full-batch gradient descent for --steps steps with lr = 1/sigma_max(Theta_inf(X,X))
    (untuned), centred at the initial output (f - f_0), via torch autograd in float32.
Memory (float32 kernels, float64 Cholesky solves, no eigendecomposition). My estimate of the peak, not measured on a GPU:
about 4 GB for --n-train 10000 (the default, safe on a 15 GB Colab T4) and about 12 GB for 20000 (may or may not fit); larger sets need an A100.
If you get an out-of-memory error, lower --n-train.

Usage (Colab): upload cifar-10-python.tar.gz, `!tar xzf cifar-10-python.tar.gz`, then
  !python cifar_benchmark_gpu.py --data-dir cifar-10-batches-py --n-train 10000 --out cifar_gpu_results.json
and send cifar_gpu_results.json back. Quick self-test on CPU: add --quick.
"""
import argparse, json, math, pickle, time
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="cifar-10-batches-py"); p.add_argument("--out", default="cifar_gpu_results.json")
p.add_argument("--n-train", type=int, default=10000); p.add_argument("--n-test", type=int, default=10000)
p.add_argument("--seeds", type=int, default=5); p.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4, 8])
p.add_argument("--net-depth", type=int, default=2); p.add_argument("--widths", type=int, nargs="+", default=[256, 1024, 4096])
p.add_argument("--steps", type=int, default=100); p.add_argument("--sw2", type=float, default=2.0); p.add_argument("--sb2", type=float, default=0.1)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--quick", action="store_true")
a = p.parse_args()
if a.quick: a.n_train, a.n_test, a.seeds, a.depths, a.net_depth, a.widths, a.steps = 500, 1000, 2, [1, 2], 2, [64], 20
dev = torch.device(a.device); RIDGES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
print("device", dev, "n_train", a.n_train, "n_test", a.n_test, flush=True)


def load_cifar(root):
    root = Path(root); base = root / "cifar-10-batches-py" if (root / "cifar-10-batches-py").exists() else root
    def ld(f):
        d = pickle.load(open(base / f, "rb"), encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0, np.array(d[b"labels"])
    parts = [ld(f"data_batch_{i}") for i in range(1, 6)]
    return np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]), *ld("test_batch")


XA, YA, XB, YB = load_cifar(a.data_dir)


def make_split(seed):
    r = np.random.default_rng([seed, 15]); per = a.n_train // 10
    idx = r.permutation(np.concatenate([r.choice(np.flatnonzero(YA == c), per, replace=False) for c in range(10)]))
    Xa, ya = XA[idx], YA[idx]; mu = Xa.mean(axis=(0, 2, 3), keepdims=True); sd = Xa.std(axis=(0, 2, 3), keepdims=True)
    f = lambda X: torch.tensor(((X - mu) / sd).reshape(len(X), -1), dtype=torch.float32, device=dev)
    return f(Xa), torch.tensor(ya, device=dev), f(XB[:a.n_test]), torch.tensor(YB[:a.n_test], device=dev)


# ---- kernels: same recursions as nngp_survey.kernels (Eqs. (6)-(7) of the survey), ReLU closed forms ------------------
def cf(av, b, cv):
    t = torch.arccos(torch.clamp(b / torch.sqrt(av * cv), -1.0, 1.0))
    return torch.sqrt(av * cv) / (2 * math.pi) * (torch.sin(t) + (math.pi - t) * torch.cos(t)), (math.pi - t) / (2 * math.pi)


def kernels(X, Xs, L, sw2, sb2, chunk=4096):
    """Theta(Xs,X), Theta(X,X), K(Xs,X), K(X,X) for L hidden layers (only the needed blocks are propagated)."""
    d = X.shape[1]; Kxx = sb2 + sw2 * X @ X.T / d; Ksx = sb2 + sw2 * Xs @ X.T / d; ks = sb2 + sw2 * (Xs ** 2).sum(1) / d
    Txx, Tsx = Kxx.clone(), Ksx.clone()
    for _ in range(L):
        dx = torch.diagonal(Kxx); c, dc = cf(dx[:, None], Kxx, dx[None, :]); Kn = sb2 + sw2 * c; Tn = Kn + sw2 * dc * Txx
        Kns, Tns = torch.empty_like(Ksx), torch.empty_like(Ksx)
        for s in range(0, len(Xs), chunk):
            sl = slice(s, s + chunk); c, dc = cf(ks[sl, None], Ksx[sl], dx[None, :]); Kns[sl] = sb2 + sw2 * c; Tns[sl] = Kns[sl] + sw2 * dc * Tsx[sl]
        c, _ = cf(ks, ks, ks); ks = sb2 + sw2 * c
        Kxx, Ksx, Txx, Tsx = Kn, Kns, Tn, Tns
    return Tsx, Txx, Ksx, Kxx


def acc(F, y): return float((F.argmax(1) == y).float().mean())


def chol_solve(G, Y, rl, m):
    """(G + rl*m*I)^-1 Y in float64 by Cholesky, freeing the factor immediately (no eigendecomposition: much less memory)."""
    A = G.double(); A.diagonal().add_(rl * m)
    Lc = torch.linalg.cholesky(A); del A
    out = torch.cholesky_solve(Y.double(), Lc); del Lc
    return out


def ridge_fit(Gs, Gx, Y, y):
    """Choose the ridge on the last fifth of the training set, then refit on all of it; returns test scores and the ridge."""
    n = len(Y); nv = n // 5; m = float(torch.diagonal(Gx).mean()); best = None
    for rl in RIDGES:
        C = chol_solve(Gx[: n - nv, : n - nv], Y[: n - nv], rl, m)
        s = acc((Gx[n - nv:, : n - nv].double() @ C).float(), y[n - nv:]); del C
        if best is None or s > best[0]: best = (s, rl)
    rl = best[1]; C = chol_solve(Gx, Y, rl, m)
    F = (Gs.double() @ C).float(); del C
    return F, rl


def top_eig(G, iters=100):
    v = torch.randn(G.shape[0], device=G.device, dtype=G.dtype); v /= v.norm()
    for _ in range(iters):
        v = G @ v; lam = float(v.norm()); v /= lam
    return lam


def ntk_gd_predict(Ths, Thx, Y, lr, steps):
    """Test predictions after `steps` full-batch GD steps of the linear (kernel) dynamics f <- f - lr * Theta (f_train - Y) from f=0."""
    ftr = torch.zeros_like(Y); fte = torch.zeros(Ths.shape[0], Y.shape[1], device=Y.device)
    for _ in range(steps):
        r = ftr - Y; fte = fte - lr * (Ths @ r); ftr = ftr - lr * (Thx @ r)
    return fte


class Net(torch.nn.Module):
    def __init__(s, d, N, L, sw2, sb2, K=10):
        super().__init__(); s.sw, s.sb, s.L, s.N = math.sqrt(sw2), math.sqrt(sb2), L, N
        s.W = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(N, d if l == 0 else N)) for l in range(L)])
        s.b = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(N)) for _ in range(L)])
        s.w = torch.nn.Parameter(torch.randn(K, N)); s.bo = torch.nn.Parameter(torch.randn(K))

    def forward(s, X):
        h = X
        for l in range(s.L): h = torch.relu(s.sw / math.sqrt(h.shape[1]) * h @ s.W[l].T + s.sb * s.b[l])
        return s.sw / math.sqrt(s.N) * h @ s.w.T + s.sb * s.bo


out = {}
add = lambda k, v: out.setdefault(k, []).append(v)
for seed in range(a.seeds):
    t0 = time.time(); torch.manual_seed(seed); X, y, Xs, ys = make_split(seed); Y = torch.nn.functional.one_hot(y, 10).float()
    for L in a.depths:
        Ths, Thx, Ks, Kx = kernels(X, Xs, L, a.sw2, a.sb2)
        for name, (Gs, Gx) in {"NNGP": (Ks, Kx), "NTK": (Ths, Thx)}.items():
            F, rl = ridge_fit(Gs, Gx, Y, y); add(f"{name} ridge, L={L}", acc(F, ys)); add(f"{name} ridge, L={L} [ridge]", rl)
            if name == "NTK" and L == a.net_depth:
                lr = 1.0 / top_eig(Gx); F_ker = ntk_gd_predict(Gs, Gx, Y, lr, a.steps); add(f"NTK GD {a.steps} steps, L={L}", acc(F_ker, ys))
        del Ths, Thx, Ks, Kx; torch.cuda.empty_cache() if dev.type == "cuda" else None
    for N in a.widths:
        net = Net(X.shape[1], N, a.net_depth, a.sw2, a.sb2).to(dev)
        with torch.no_grad(): f0, f0s = net(X), net(Xs)
        ok = True
        for _ in range(a.steps):
            net.zero_grad(); loss = 0.5 * ((net(X) - f0 - Y) ** 2).sum(); loss.backward()
            with torch.no_grad():
                for q in net.parameters(): q -= lr * q.grad
            if not torch.isfinite(loss) or loss > 1e12: ok = False; break
        if not ok: add(f"net N={N} diverged", 1); continue
        with torch.no_grad(): fs = net(Xs) - f0s
        add(f"net N={N} (centred), L={a.net_depth}, {a.steps} steps", acc(fs, ys)); add(f"net N={N} gap to NTK GD", float(torch.linalg.norm(fs - F_ker) / torch.linalg.norm(F_ker)))
        add(f"net N={N} train loss", float(loss.detach()) / len(X)); del net
    print(f"seed {seed} done in {time.time() - t0:.0f}s:", {k: round(v[-1], 4) for k, v in out.items() if "ridge]" not in k}, flush=True)
summ = {k: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v), values=v) for k, v in out.items()}
json.dump({"setup": vars(a) | {"device": str(dev)}, "results": summ}, open(a.out, "w"), indent=2)
for k, v in summ.items(): print(f"{k:45s} mean {v['mean']:.4f} sd {v['std']:.4f} n {v['n']}")
