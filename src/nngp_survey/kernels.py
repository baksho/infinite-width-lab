"""Infinite-width kernels: closed-form Gaussian expectations and the NNGP / NTK recursions.

Conventions (as in the survey): a hidden layer has pre-activation z = (sw / sqrt(fan_in)) h W^T + sb b with
W, b standard normal ("NTK parametrisation"); the NNGP recursion is K^(l+1) = sb2 + sw2 * E[phi(u) phi(v)],
(u, v) ~ N(0, K^(l)), and the NTK recursion is Theta^(l+1) = K^(l+1) + sw2 * E[phi'(u) phi'(v)] * Theta^(l).
"""
import numpy as np
from scipy import special

_Z, _W = np.polynomial.hermite_e.hermegauss(120)
_W = _W / np.sqrt(2 * np.pi)


def relu(u):
    return np.maximum(u, 0.0)


def drelu(u):
    return (u > 0) * 1.0


def derf(u):
    return 2 / np.sqrt(np.pi) * np.exp(-u ** 2)


def dtanh(u):
    return 1 - np.tanh(u) ** 2


def _angle(a, b, c):
    return np.arccos(np.clip(b / np.sqrt(a * c), -1.0, 1.0))


# ---- closed forms E[phi(u)phi(v)] for (u,v) ~ N(0, [[a,b],[b,c]]) ------------------------------------------
def relu_cf(a, b, c):
    t = _angle(a, b, c)
    return np.sqrt(a * c) / (2 * np.pi) * (np.sin(t) + (np.pi - t) * np.cos(t))


def drelu_cf(a, b, c):
    return (np.pi - _angle(a, b, c)) / (2 * np.pi)


def erf_cf(a, b, c):
    return 2 / np.pi * np.arcsin(2 * b / np.sqrt((1 + 2 * a) * (1 + 2 * c)))


def derf_cf(a, b, c):
    return 4 / (np.pi * np.sqrt((1 + 2 * a) * (1 + 2 * c) - 4 * b * b))


def bump_cf(a, b, c):
    """phi(u) = exp(-u^2/2)."""
    return ((1 + a) * (1 + c) - b * b) ** -0.5


def bump_cf_wrong(a, b, c):
    """A plausible but incorrect alternative, kept to show that the check can fail."""
    return np.exp(-a / 2 - c / 2 + b)


def gauss_expect2(phi, a, b, c):
    """E[phi(u) phi(v)] by 120x120 Gauss-Hermite quadrature; a, b, c broadcastable arrays."""
    a, b, c = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(c, float))
    shp = a.shape
    a, b, c = a.ravel(), b.ravel(), c.ravel()
    l11 = np.sqrt(a)
    l21 = b / l11
    l22 = np.sqrt(np.maximum(c - l21 ** 2, 1e-300))
    u = phi(l11[:, None] * _Z[None, :])                                     # (m, 120)
    out = np.empty_like(a)
    for s in range(0, len(a), 256):                                         # chunk to bound memory
        sl = slice(s, s + 256)
        v = phi(l21[sl, None, None] * _Z[None, :, None] + l22[sl, None, None] * _Z[None, None, :])
        out[sl] = np.einsum("i,mi,j,mij->m", _W, u[sl], _W, v)
    return out.reshape(shp)


ACTS = {
    "relu": dict(phi=relu, dphi=drelu, cf=relu_cf, dcf=drelu_cf),
    "erf": dict(phi=special.erf, dphi=derf, cf=erf_cf, dcf=derf_cf),
    "tanh": dict(phi=np.tanh, dphi=dtanh,
                 cf=lambda a, b, c: gauss_expect2(np.tanh, a, b, c),
                 dcf=lambda a, b, c: gauss_expect2(dtanh, a, b, c)),
}


def _pairwise(F, K):
    d = np.diag(K)
    return F(d[:, None], K, d[None, :])


def nngp_layers(X, L, sw2, sb2, act):
    """[K^(1), ..., K^(L+1)] for L hidden layers; the last one is the covariance of the scalar output."""
    n, d = X.shape
    K = sb2 + sw2 * X @ X.T / d
    Ks = [K]
    for _ in range(L):
        K = sb2 + sw2 * _pairwise(ACTS[act]["cf"], K)
        Ks.append(K)
    return Ks


def nngp_cross(X, Xs, L, sw2, sb2, act):
    """Output kernels K(Xs, X), K(X, X), K(Xs, Xs) of L-hidden-layer network, computed jointly."""
    Z = np.vstack([X, Xs])
    K = nngp_layers(Z, L, sw2, sb2, act)[-1]
    n = len(X)
    return K[n:, :n], K[:n, :n], K[n:, n:]


def ntk_layers(X, L, sw2, sb2, act):
    """(K, Theta) output kernels of the L-hidden-layer network (Eq. (7) of the survey)."""
    n, d = X.shape
    a = ACTS[act]
    K = sb2 + sw2 * X @ X.T / d
    Th = K.copy()
    for _ in range(L):
        Kn = sb2 + sw2 * _pairwise(a["cf"], K)
        Th = Kn + sw2 * _pairwise(a["dcf"], K) * Th
        K = Kn
    return K, Th


def ntk_joint(X, Xs, L, sw2, sb2, act):
    """NTK blocks Theta(Xs, X), Theta(X, X) for train inputs X and test inputs Xs."""
    Z = np.vstack([X, Xs])
    _, Th = ntk_layers(Z, L, sw2, sb2, act)
    n = len(X)
    return Th[n:, :n], Th[:n, :n]


# ---- signal propagation (tanh / general) -----------------------------------------------------------------
def q_star(sw2, sb2, act="tanh", iters=5000):
    q = 1.0
    phi = ACTS[act]["phi"]
    for _ in range(iters):
        q = sb2 + sw2 * np.sum(_W * phi(np.sqrt(q) * _Z) ** 2)
    return q


def chi1(sw2, sb2, act="tanh"):
    q = q_star(sw2, sb2, act)
    return sw2 * np.sum(_W * ACTS[act]["dphi"](np.sqrt(q) * _Z) ** 2)


def corr_map(c, q, sw2, sb2, act="tanh"):
    phi = ACTS[act]["phi"]
    if c >= 1 - 1e-12:
        return (sb2 + sw2 * np.sum(_W * phi(np.sqrt(q) * _Z) ** 2)) / q
    return (sb2 + sw2 * gauss_expect2(phi, q, c * q, q)) / q


def ntk_cross(X, Xs, L, sw2, sb2, act, chunk=2000, return_k=False):
    """Theta(Xs, X) and Theta(X, X) for L hidden layers without forming the (n+m)x(n+m) matrix: only the blocks
    K(X,X), K(Xs,X) and the diagonal of K(Xs,Xs) are propagated (memory O((n+m) n) instead of O((n+m)^2))."""
    a = ACTS[act]; n, d = X.shape
    Kxx = sb2 + sw2 * X @ X.T / d; Ksx = sb2 + sw2 * Xs @ X.T / d; ks = sb2 + sw2 * (Xs ** 2).sum(1) / d
    Txx, Tsx = Kxx.copy(), Ksx.copy()
    for _ in range(L):
        dx = np.diag(Kxx)
        Kn_xx = sb2 + sw2 * a["cf"](dx[:, None], Kxx, dx[None, :]); Tn_xx = Kn_xx + sw2 * a["dcf"](dx[:, None], Kxx, dx[None, :]) * Txx
        Kn_sx = np.empty_like(Ksx); Tn_sx = np.empty_like(Ksx)
        for s in range(0, len(Xs), chunk):
            sl = slice(s, s + chunk); dsl = ks[sl, None]
            Kn_sx[sl] = sb2 + sw2 * a["cf"](dsl, Ksx[sl], dx[None, :])
            Tn_sx[sl] = Kn_sx[sl] + sw2 * a["dcf"](dsl, Ksx[sl], dx[None, :]) * Tsx[sl]
        ks = sb2 + sw2 * a["cf"](ks, ks, ks)
        Kxx, Ksx, Txx, Tsx = Kn_xx, Kn_sx, Tn_xx, Tn_sx
    if return_k:
        return Tsx, Txx, Ksx, Kxx      # NTK blocks and the NNGP (output-layer) kernel blocks K(Xs,X), K(X,X)
    return Tsx, Txx
