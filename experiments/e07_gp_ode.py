"""Eq. (1) GP posterior, the linear-ODE solution and Eq. (8): exact identities, checked on random instances."""
import numpy as np, scipy.linalg as sl
from scipy.integrate import solve_ivp
from common import *
from nngp_survey.stats import summarize

d1, d2, d3, d4 = [], [], [], []
for seed in SEEDS:
    r = rng(seed, 7); A = r.standard_normal((9, 9)); Kf = A @ A.T + .1 * np.eye(9); n = 6; sn2 = .05; y = r.standard_normal(n)
    Kxx, ks, kss = Kf[:n, :n], Kf[n:, :n], Kf[n:, n:]
    mu = ks @ np.linalg.solve(Kxx + sn2 * np.eye(n), y); var = kss - ks @ np.linalg.solve(Kxx + sn2 * np.eye(n), ks.T)
    J = np.block([[Kxx + sn2 * np.eye(n), ks.T], [ks, kss]])
    mu2 = J[n:, :n] @ np.linalg.solve(J[:n, :n], y); V2 = J[n:, n:] - J[n:, :n] @ np.linalg.solve(J[:n, :n], J[:n, n:])
    d1.append(max(np.abs(mu - mu2).max(), np.abs(var - V2).max()))
    f0 = r.standard_normal(n); t = .7; ft = (np.eye(n) - sl.expm(-Kxx * t)) @ y + sl.expm(-Kxx * t) @ f0
    d2.append(np.abs(solve_ivp(lambda s, f: -Kxx @ (f - y), [0, t], f0, rtol=1e-10, atol=1e-12).y[:, -1] - ft).max())
    fj = r.standard_normal(9)
    sol = solve_ivp(lambda s, F: np.concatenate([-Kf[:n, :n] @ (F[:n] - y), -Kf[n:, :n] @ (F[:n] - y)]), [0, 80], fj, rtol=1e-10, atol=1e-12)
    d3.append(np.abs(sol.y[n:, -1] - (fj[n:] + Kf[n:, :n] @ np.linalg.solve(Kf[:n, :n], y - fj[:n]))).max())
res = {"posterior_vs_conditioning": summarize(d1), "closed_form_vs_ode": summarize(d2), "eq8_vs_joint_ode_t80": summarize(d3)}
for k, v in res.items(): print(k, f"max over seeds {max(v['values']):.2e}")
save_json("e07_gp_ode.json", res)
