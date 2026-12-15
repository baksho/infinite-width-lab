"""Table 2 closed forms: quadrature check (deterministic) and Monte Carlo check with independent seeds."""
import numpy as np
from scipy import special
from common import *
from nngp_survey import kernels as K
from nngp_survey.stats import summarize

bump = lambda u: np.exp(-u ** 2 / 2)
FUNCS = {
    "ReLU": (K.relu, K.relu_cf), "ReLU'": (K.drelu, K.drelu_cf), "erf": (special.erf, K.erf_cf),
    "erf'": (K.derf, K.derf_cf), "bump": (bump, K.bump_cf), "bump (wrong alternative)": (bump, K.bump_cf_wrong),
}
tests = [(1.0, 0.3, 1.0), (2.0, -0.7, 0.5), (0.8, 0.79, 1.5), (1.3, 0.9, 0.9)]
out = {"quadrature_max_abs_error": {}, "monte_carlo_max_abs_z": {}, "n_samples": 10 ** 6 if QUICK else 4 * 10 ** 6}
for name, (phi, cf) in FUNCS.items():
    out["quadrature_max_abs_error"][name] = float(max(abs(K.gauss_expect2(phi, *s) - cf(*s)) for s in tests))
# Monte Carlo: per seed draw 3 random covariances, estimate E[phi(u)phi(v)] and compare with the closed form in units
# of the Monte Carlo standard error; |z| of order 1-3 means agreement.
zs = {n: [] for n in FUNCS}
cs_ratio = []
for seed in SEEDS:
    r = rng(seed, 1)
    for _ in range(3):
        a, c = r.uniform(0.5, 2.0, 2); rho = r.uniform(-0.9, 0.9); b = rho * np.sqrt(a * c)
        Z = r.multivariate_normal([0, 0], [[a, b], [b, c]], size=out["n_samples"])
        for name, (phi, cf) in FUNCS.items():
            p = phi(Z[:, 0]) * phi(Z[:, 1]); zs[name].append(abs(p.mean() - cf(a, b, c)) / (p.std() / np.sqrt(len(p))))
    # Cho-Saul arc-cosine kernel k1 vs the ReLU Gaussian expectation: ratio should be exactly 2
    t = K._angle(1.0, 0.3, 1.0); k1 = (np.sin(t) + (np.pi - t) * np.cos(t)) / np.pi
    cs_ratio.append(k1 / K.relu_cf(1.0, 0.3, 1.0))
zs_seed = {n: [max(v[i * 3:(i + 1) * 3]) for i in range(len(SEEDS))] for n, v in zs.items()}
out["monte_carlo_max_abs_z"] = {n: summarize(v) for n, v in zs_seed.items()}
out["cho_saul_ratio"] = summarize(cs_ratio)
print(json.dumps({k: v for k, v in out.items() if k != "monte_carlo_max_abs_z"}, indent=1))
for n, v in out["monte_carlo_max_abs_z"].items(): print(f"{n:28s} max|z| per seed: mean {v['mean']:.2f}  std {v['std']:.2f}")
save_json("e01_closed_forms.json", out)
