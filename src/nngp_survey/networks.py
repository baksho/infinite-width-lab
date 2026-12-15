"""Finite-width fully connected networks in the NTK parametrisation, with hand-written backpropagation.

f(x) = (sw/sqrt(N)) h_L . w + sb b_out,  h_l = phi(z_l),  z_l = (sw/sqrt(fan_in)) h_{l-1} W_l^T + sb b_l.
All parameters are N(0,1) at initialisation, L hidden layers of equal width N, scalar output.
"""
import numpy as np
from .kernels import ACTS


class MLP:
    def __init__(self, rng, d, N, L, sw2, sb2, act):
        self.d, self.N, self.L = d, N, L
        self.sw, self.sb = np.sqrt(sw2), np.sqrt(sb2)
        self.phi, self.dphi = ACTS[act]["phi"], ACTS[act]["dphi"]
        self.W = [rng.standard_normal((N, d))] + [rng.standard_normal((N, N)) for _ in range(L - 1)]
        self.b = [rng.standard_normal(N) for _ in range(L)]
        self.w = rng.standard_normal(N)
        self.b_out = rng.standard_normal()

    def forward(self, X):
        sw, sb = self.sw, self.sb
        Hs, Zs = [X], []
        for l in range(self.L):
            Z = sw / np.sqrt(Hs[-1].shape[1]) * Hs[-1] @ self.W[l].T + sb * self.b[l]
            Zs.append(Z)
            Hs.append(self.phi(Z))
        f = sw / np.sqrt(self.N) * Hs[-1] @ self.w + sb * self.b_out
        return f, Zs, Hs

    def _D(self, Zs):
        """D[l] = df/dz_{l+1} (0-based list), shape (n, N)."""
        sw, N, L = self.sw, self.N, self.L
        D = [None] * L
        D[L - 1] = sw / np.sqrt(N) * self.w[None, :] * self.dphi(Zs[L - 1])
        for l in range(L - 2, -1, -1):
            D[l] = sw / np.sqrt(N) * (D[l + 1] @ self.W[l + 1]) * self.dphi(Zs[l])
        return D

    def ntk(self, X):
        """Empirical NTK Gram matrix on X (all parameters, including biases)."""
        sw, sb = self.sw, self.sb
        f, Zs, Hs = self.forward(X)
        D = self._D(Zs)
        Th = sw ** 2 / self.N * Hs[-1] @ Hs[-1].T + sb ** 2
        for l in range(self.L):
            Th = Th + (D[l] @ D[l].T) * (sw ** 2 / Hs[l].shape[1] * Hs[l] @ Hs[l].T + sb ** 2)
        return Th

    def gd_step(self, X, y, f_offset, lr):
        """One gradient step on 0.5 * sum((f(X) - f_offset - y)^2); f_offset = 0 for ordinary training and the
        initial outputs f_0(X) for the 'centred' network f - f_0 used in lazy-training experiments."""
        sw, sb = self.sw, self.sb
        f, Zs, Hs = self.forward(X)
        D = self._D(Zs)
        r = f - f_offset - y
        self.w -= lr * sw / np.sqrt(self.N) * Hs[-1].T @ r
        self.b_out -= lr * sb * r.sum()
        for l in range(self.L):
            G = D[l] * r[:, None]
            self.W[l] -= lr * sw / np.sqrt(Hs[l].shape[1]) * G.T @ Hs[l]
            self.b[l] -= lr * sb * G.sum(0)
        return 0.5 * float(r @ r)

    def param_arrays(self):
        """Mutable views of all parameter arrays (the scalar output bias is wrapped in a 1-element array)."""
        return self.W + self.b + [self.w]


class MLPMulti:
    """Same network and NTK parametrisation as MLP but with K outputs (shared hidden layers, output weights w of shape (K, N)).
    Used for the 10-class CIFAR-10 benchmark with squared loss on one-hot targets."""

    def __init__(self, rng, d, N, L, sw2, sb2, act, K):
        self.d, self.N, self.L, self.K = d, N, L, K
        self.sw, self.sb = np.sqrt(sw2), np.sqrt(sb2)
        self.phi, self.dphi = ACTS[act]["phi"], ACTS[act]["dphi"]
        self.W = [rng.standard_normal((N, d))] + [rng.standard_normal((N, N)) for _ in range(L - 1)]
        self.b = [rng.standard_normal(N) for _ in range(L)]
        self.w = rng.standard_normal((K, N))
        self.b_out = rng.standard_normal(K)

    def forward(self, X):
        sw, sb = self.sw, self.sb
        Hs, Zs = [X], []
        for l in range(self.L):
            Z = sw / np.sqrt(Hs[-1].shape[1]) * Hs[-1] @ self.W[l].T + sb * self.b[l]
            Zs.append(Z); Hs.append(self.phi(Z))
        f = sw / np.sqrt(self.N) * Hs[-1] @ self.w.T + sb * self.b_out
        return f, Zs, Hs

    def gd_step(self, X, Y, f_offset, lr):
        """One gradient step on 0.5 * sum((f(X) - f_offset - Y)^2) (sum over samples and outputs)."""
        sw, sb, L, N = self.sw, self.sb, self.L, self.N
        f, Zs, Hs = self.forward(X)
        r = f - f_offset - Y                                   # (n, K)
        loss = 0.5 * float((r * r).sum())
        D = (sw / np.sqrt(N)) * (r @ self.w) * self.dphi(Zs[L - 1])   # df/dz_L contracted with the residual, (n, N)
        gw = sw / np.sqrt(N) * r.T @ Hs[-1]; gbo = sb * r.sum(0)
        gW, gb = [None] * L, [None] * L
        for l in range(L - 1, -1, -1):
            gW[l] = sw / np.sqrt(Hs[l].shape[1]) * D.T @ Hs[l]; gb[l] = sb * D.sum(0)
            if l > 0:
                D = (sw / np.sqrt(Hs[l].shape[1])) * (D @ self.W[l]) * self.dphi(Zs[l - 1])
        self.w -= lr * gw; self.b_out -= lr * gbo
        for l in range(L):
            self.W[l] -= lr * gW[l]; self.b[l] -= lr * gb[l]
        return loss


def sp_diag_ntk_log(rng, M, L, sigma_w2, x0):
    """log of Theta(x,x), Theta_W(x,x), Theta_b(x,x) at initialisation for the standard-parametrisation ReLU network
    of Seleznova & Kutyniok (ICML 2022): L weight layers (L-1 hidden layers of width M, scalar linear output), input
    x0 (fixed, unit norm, dimension n0), W ~ N(0, sigma_w^2/fan_in), biases initialised at zero but trainable, so that
    Theta = Theta_W + Theta_b = sum_l ||delta^l||^2 (||x^{l-1}||^2 + 1)  (their Eq. (19)).
    Everything is tracked in log space so that exponentially large values in the chaotic phase cannot overflow."""
    n0 = len(x0)
    sw = np.sqrt(sigma_w2)
    lognx = [np.log(x0 @ x0)]                      # lognx[k] = log ||x^k||^2, k = 0..L-1
    u = x0 / np.linalg.norm(x0)
    Gs, masks = [], []
    fan = n0
    for _ in range(L - 1):
        G = rng.standard_normal((M, fan)).astype(np.float32)
        hu = (sw / np.sqrt(fan)) * (G @ u.astype(np.float32)).astype(np.float64)
        m = hu > 0
        xr = np.where(m, hu, 0.0)
        nr = np.linalg.norm(xr)
        lognx.append(lognx[-1] + 2 * np.log(nr))
        u = xr / nr
        Gs.append(G); masks.append(m); fan = M
    g_out = rng.standard_normal(M)
    logd = [0.0]                                   # log ||delta^l||^2 for l = L (delta^L = 1)
    if L > 1:
        v = masks[-1] * (sw / np.sqrt(M)) * g_out  # delta^{L-1} = mask * W^L^T delta^L
        nv = np.linalg.norm(v); ld = 2 * np.log(nv); v = v / nv
        logd.append(ld)
        for l in range(L - 2, 0, -1):              # delta^l from delta^{l+1}; Gs[l] is the matrix of weight layer l+1
            back = (sw / np.sqrt(Gs[l].shape[1])) * (Gs[l].T @ v.astype(np.float32)).astype(np.float64)
            v = masks[l - 1] * back
            nv = np.linalg.norm(v); ld += 2 * np.log(nv); v = v / nv
            logd.append(ld)
    logd = np.array(logd)                          # entries for l = L, L-1, ..., 1
    lx = np.array([lognx[l - 1] for l in range(L, 0, -1)])   # log ||x^{l-1}||^2 for the same l
    lse = lambda t: t.max() + np.log(np.exp(t - t.max()).sum())
    return lse(logd + np.logaddexp(lx, 0.0)), lse(logd + lx), lse(logd)


def sp_ntk_multi(rng, M, Ls, sigma_w2s, x0):
    """Like sp_diag_ntk_log but for several depths and several sigma_w^2 from ONE draw of hidden layers.

    For zero-bias ReLU networks the activation masks and the *directions* of x^l and delta^l do not depend on sigma_w,
    while the squared norms scale deterministically: ||x^k||^2 ~ sigma_w^{2k}, ||delta^l||^2 ~ sigma_w^{2(L-l)}.
    The hidden layers (up to depth max(Ls)-1) are shared between depths; every depth gets its own fresh output vector.
    Returns {(L, sigma_w2): (logTheta, logTheta_W, logTheta_b)}."""
    n0 = len(x0)
    Lmax = max(Ls)
    lognx = [np.log(x0 @ x0)]
    u = x0 / np.linalg.norm(x0)
    Gs, masks = [], []
    fan = n0
    for _ in range(Lmax - 1):
        G = rng.standard_normal((M, fan)).astype(np.float32)
        hu = (1.0 / np.sqrt(fan)) * (G @ u.astype(np.float32)).astype(np.float64)     # sigma_w = 1
        m = hu > 0
        xr = np.where(m, hu, 0.0)
        nr = np.linalg.norm(xr)
        lognx.append(lognx[-1] + 2 * np.log(nr))
        u = xr / nr
        Gs.append(G); masks.append(m); fan = M
    out = {}
    lse = lambda t: t.max() + np.log(np.exp(t - t.max()).sum())
    for L in Ls:
        g_out = rng.standard_normal(M)
        logd = [0.0]
        if L > 1:
            v = masks[L - 2] * (1.0 / np.sqrt(M)) * g_out
            nv = np.linalg.norm(v); ld = 2 * np.log(nv); v = v / nv
            logd.append(ld)
            for l in range(L - 2, 0, -1):
                back = (1.0 / np.sqrt(Gs[l].shape[1])) * (Gs[l].T @ v.astype(np.float32)).astype(np.float64)
                v = masks[l - 1] * back
                nv = np.linalg.norm(v); ld += 2 * np.log(nv); v = v / nv
                logd.append(ld)
        logd = np.array(logd)                                   # l = L, L-1, ..., 1 (sigma_w = 1)
        ls = np.arange(L, 0, -1)
        lx = np.array([lognx[l - 1] for l in ls])
        for s2 in sigma_w2s:
            lg = np.log(s2)
            ld_s = logd + (L - ls) * lg                         # ||delta^l||^2 ~ sigma^{2(L-l)}
            lx_s = lx + (ls - 1) * lg                           # ||x^{l-1}||^2 ~ sigma^{2(l-1)}
            out[(L, s2)] = (lse(ld_s + np.logaddexp(lx_s, 0.0)), lse(ld_s + lx_s), lse(ld_s))
    return out
