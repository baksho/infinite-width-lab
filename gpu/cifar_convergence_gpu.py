#!/usr/bin/env python3
"""Convergence and step-size study for the CIFAR-10 benchmark (companion of cifar_benchmark_gpu.py).

Question: are the finite networks of the benchmark below the converged kernel regression only because they were trained for 100
steps at step size 1/sigma_max? Same data, preprocessing, parameterization (NTK, ReLU, depth --net-depth, sw2=2, sb2=0.1) and
centring (f - f_0) as cifar_benchmark_gpu.py. For each step-size multiplier m in --lr-mults (step size lr = m / sigma_max(Theta_inf(X,X)))
and each width in --widths, a network is trained by full-batch gradient descent up to --steps-max steps; test accuracy, relative gap to
the NTK prediction (same step size, same number of steps, linear dynamics f <- f - lr Theta (f_train - Y)), and training loss per example
are recorded at the checkpoints --checkpoints. The linear NTK dynamics is stable for m < 2; larger m is allowed for the networks and any
divergence is recorded (not hidden). The ridge-regression references (NNGP/NTK, ridge chosen on a held-out fifth) are recomputed for the same
splits. No choice uses test data, but the best (m, steps) are of course read off the test accuracy in the results: report them as such.

Colab:  !python cifar_convergence_gpu.py --data-dir cifar-10-batches-py --out cifar_convergence_results.json
The JSON is rewritten after every seed, so an interrupted run still leaves usable partial results (--seeds 5 by default).
Time (my estimate, not measured): per seed roughly 20-45 minutes on a T4 at the default --steps-max 7000 (6 network runs per seed); to shorten use --lr-mults 1.0 1.9, fewer --widths, --steps-max or --seeds.
Note: the network "train loss" at a checkpoint is the loss measured at the start of that step (one step before the NTK value).
Quick self-test on CPU: add --quick.
"""
import argparse, json, math, pickle, time
from pathlib import Path
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="cifar-10-batches-py"); p.add_argument("--out", default="cifar_convergence_results.json")
p.add_argument("--n-train", type=int, default=10000); p.add_argument("--n-test", type=int, default=10000)
p.add_argument("--seeds", type=int, default=5); p.add_argument("--net-depth", type=int, default=2)
p.add_argument("--widths", type=int, nargs="+", default=[256, 1024])
p.add_argument("--lr-mults", type=float, nargs="+", default=[1.0, 1.5, 1.9])
p.add_argument("--steps-max", type=int, default=7000)
p.add_argument("--checkpoints", type=int, nargs="+", default=[100, 300, 1000, 3000, 5000, 7000])
p.add_argument("--sw2", type=float, default=2.0); p.add_argument("--sb2", type=float, default=0.1)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--quick", action="store_true")
a = p.parse_args()
if a.quick: a.n_train, a.n_test, a.seeds, a.widths, a.lr_mults, a.steps_max, a.checkpoints = 500, 1000, 2, [64], [1.0, 1.9], 60, [10, 30, 60]
a.checkpoints = sorted(c for c in a.checkpoints if c <= a.steps_max)
dev = torch.device(a.device); RIDGES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
print("device", dev, vars(a), flush=True)


def load_cifar(root):
    root = Path(root); base = root / "cifar-10-batches-py" if (root / "cifar-10-batches-py").exists() else root
    def ld(f):
        d = pickle.load(open(base / f, "rb"), encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0, np.array(d[b"labels"])
    parts = [ld(f"data_batch_{i}") for i in range(1, 6)]
    return np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]), *ld("test_batch")


XA, YA, XB, YB = load_cifar(a.data_dir)


def make_split(seed):  # identical to cifar_benchmark_gpu.py
    r = np.random.default_rng([seed, 15]); per = a.n_train // 10
    idx = r.permutation(np.concatenate([r.choice(np.flatnonzero(YA == c), per, replace=False) for c in range(10)]))
    Xa, ya = XA[idx], YA[idx]; mu = Xa.mean(axis=(0, 2, 3), keepdims=True); sd = Xa.std(axis=(0, 2, 3), keepdims=True)
    f = lambda X: torch.tensor(((X - mu) / sd).reshape(len(X), -1), dtype=torch.float32, device=dev)
    return f(Xa), torch.tensor(ya, device=dev), f(XB[:a.n_test]), torch.tensor(YB[:a.n_test], device=dev)


def cf(av, b, cv):
    t = torch.arccos(torch.clamp(b / torch.sqrt(av * cv), -1.0, 1.0))
    return torch.sqrt(av * cv) / (2 * math.pi) * (torch.sin(t) + (math.pi - t) * torch.cos(t)), (math.pi - t) / (2 * math.pi)


def kernels(X, Xs, L, sw2, sb2, chunk=4096):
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
    A = G.double(); A.diagonal().add_(rl * m); Lc = torch.linalg.cholesky(A); del A
    out = torch.cholesky_solve(Y.double(), Lc); del Lc
    return out


def ridge_fit(Gs, Gx, Y, y):
    n = len(Y); nv = n // 5; m = float(torch.diagonal(Gx).mean()); best = None
    for rl in RIDGES:
        C = chol_solve(Gx[: n - nv, : n - nv], Y[: n - nv], rl, m)
        s = acc((Gx[n - nv:, : n - nv].double() @ C).float(), y[n - nv:]); del C
        if best is None or s > best[0]: best = (s, rl)
    rl = best[1]; C = chol_solve(Gx, Y, rl, m); F = (Gs.double() @ C).float(); del C
    return F, rl


def top_eig(G, iters=100):
    v = torch.randn(G.shape[0], device=G.device, dtype=G.dtype); v /= v.norm()
    for _ in range(iters):
        v = G @ v; lam = float(v.norm()); v /= lam
    return lam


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


def ntk_gd_traj(Ths, Thx, Y, lr, ckpts):
    """Linear NTK dynamics from f=0; returns {step: (test scores, train loss per example)} at the checkpoints."""
    ftr = torch.zeros_like(Y); fte = torch.zeros(Ths.shape[0], Y.shape[1], device=Y.device); out = {}
    for t in range(1, ckpts[-1] + 1):
        r = ftr - Y; fte = fte - lr * (Ths @ r); ftr = ftr - lr * (Thx @ r)
        if t in ckpts:
            out[t] = (fte.clone(), float(0.5 * ((ftr - Y) ** 2).sum()) / len(Y) if torch.isfinite(ftr).all() else float("inf"))
    return out


res = {}
def put(key, val): res.setdefault(key, []).append(val)


def dump():
    summ = {k: dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v), values=v) for k, v in res.items()}
    json.dump({"setup": vars(a) | {"device": str(dev)}, "results": summ}, open(a.out, "w"), indent=2)


for seed in range(a.seeds):
    t0 = time.time(); torch.manual_seed(seed); X, y, Xs, ys = make_split(seed); Y = torch.nn.functional.one_hot(y, 10).float()
    Ths, Thx, Ks, Kx = kernels(X, Xs, a.net_depth, a.sw2, a.sb2)
    for name, (Gs, Gx) in {"NNGP": (Ks, Kx), "NTK": (Ths, Thx)}.items():
        F, rl = ridge_fit(Gs, Gx, Y, y); put(f"{name} ridge, L={a.net_depth}", acc(F, ys)); put(f"{name} ridge, L={a.net_depth} [ridge]", rl)
    sig = top_eig(Thx); print(f"seed {seed}: sigma_max(Theta)={sig:.4g}", flush=True)
    ntk = {}
    for m in a.lr_mults:
        ntk[m] = ntk_gd_traj(Ths, Thx, Y, m / sig, a.checkpoints)
        for t, (F, ls) in ntk[m].items():
            put(f"NTK GD m={m} t={t} acc", acc(F, ys) if torch.isfinite(F).all() else float("nan")); put(f"NTK GD m={m} t={t} train loss", ls)
    del Ks, Kx, Ths, Thx
    if dev.type == "cuda": torch.cuda.empty_cache()
    for N in a.widths:
        for m in a.lr_mults:
            torch.manual_seed(1000 * seed + N)
            net = Net(X.shape[1], N, a.net_depth, a.sw2, a.sb2).to(dev)
            with torch.no_grad(): f0, f0s = net(X), net(Xs)
            lr = m / sig; diverged = False
            for t in range(1, a.steps_max + 1):
                net.zero_grad(); loss = 0.5 * ((net(X) - f0 - Y) ** 2).sum(); loss.backward()
                with torch.no_grad():
                    for q in net.parameters(): q -= lr * q.grad
                lv = float(loss.detach())
                if not math.isfinite(lv) or lv > 1e12: diverged = True
                if t in a.checkpoints or diverged:
                    ck = [t] if not diverged else [c for c in a.checkpoints if c >= t]
                    for c in ck:
                        if diverged:
                            put(f"net N={N} m={m} t={c} acc", float("nan")); put(f"net N={N} m={m} t={c} gap", float("nan")); put(f"net N={N} m={m} t={c} train loss", float("inf"))
                        else:
                            with torch.no_grad(): fs = net(Xs) - f0s
                            Fk = ntk[m][c][0]; gap = float(torch.linalg.norm(fs - Fk) / torch.linalg.norm(Fk)) if torch.isfinite(Fk).all() else float("nan")
                            put(f"net N={N} m={m} t={c} acc", acc(fs, ys)); put(f"net N={N} m={m} t={c} gap", gap); put(f"net N={N} m={m} t={c} train loss", lv / len(X))
                    if diverged: break
            print(f"seed {seed} N={N} m={m}: " + ("DIVERGED" if diverged else f"final acc {res[f'net N={N} m={m} t={a.checkpoints[-1]} acc'][-1]:.4f}, loss {lv/len(X):.4f}") + f"  [{time.time()-t0:.0f}s]", flush=True)
            del net
    dump()
dump()
best = max(((k, float(np.nanmean(v))) for k, v in res.items() if k.startswith("net") and k.endswith("acc")), key=lambda z: z[1])
print("best network setting by mean test accuracy (read off the test set):", best)
