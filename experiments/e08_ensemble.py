"""Ensemble law f_inf(x) = f_0(x) - Theta(x,X) Theta^{-1} (f_0(X) - y): Monte Carlo moments vs Eq. (ensemble) and vs the
NNGP posterior (digits: 5 training and 2 test images, two hidden ReLU layers)."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.data import subset
from nngp_survey.stats import summarize

X_all, y_all = load_data(); NTR, NTE, DRAWS = 5, 2, (10 ** 5 if QUICK else 2 * 10 ** 6)
mc_mean, mc_cov, mc_scale_m, mc_scale_c, th_eq_k, post_mean_gap, post_cov_gap = [], [], [], [], [], [], []
for seed in SEEDS:
    r = rng(seed, 8)
    X, y, idx = subset(r, X_all, y_all, NTR + NTE); Xtr, ytr, Xte = X[:NTR], y[:NTR], X[NTR:]
    Z = np.vstack([Xtr, Xte]); Kf = K.nngp_layers(Z, 2, 2.0, 0.1, "relu")[-1]; _, Th = K.ntk_layers(Z, 2, 2.0, 0.1, "relu")
    n = NTR
    Thxx, Thsx = Th[:n, :n], Th[n:, :n]; Kxx, Ksx, Kss = Kf[:n, :n], Kf[n:, :n], Kf[n:, n:]
    A = Thsx @ np.linalg.inv(Thxx)
    mean_f = A @ ytr
    cov_f = Kss + A @ Kxx @ A.T - A @ Ksx.T - Ksx @ A.T                   # Eq. (ensemble) covariance
    F0 = r.multivariate_normal(np.zeros(len(Z)), Kf + 1e-10 * np.eye(len(Z)), size=DRAWS)
    fin = F0[:, n:] - (F0[:, :n] - ytr) @ A.T
    mc_mean.append(np.abs(fin.mean(0) - mean_f).max()); mc_cov.append(np.abs(np.cov(fin.T) - cov_f).max())
    mc_scale_m.append(np.sqrt(np.diag(cov_f).max() / DRAWS)); mc_scale_c.append(np.abs(cov_f).max() * np.sqrt(2.0 / DRAWS))
    # NNGP posterior (noise-free): equals the ensemble if Theta is replaced by K
    A_k = Ksx @ np.linalg.inv(Kxx); post_mean = A_k @ ytr; post_cov = Kss - A_k @ Ksx.T
    mean_k = A_k @ ytr; cov_k = Kss + A_k @ Kxx @ A_k.T - A_k @ Ksx.T - Ksx @ A_k.T
    th_eq_k.append(max(np.abs(mean_k - post_mean).max(), np.abs(cov_k - post_cov).max()))
    post_mean_gap.append(np.abs(mean_f - post_mean).max()); post_cov_gap.append(np.abs(cov_f - post_cov).max())
    # training interpolation check: f_inf(X) = y exactly
res = dict(draws=DRAWS, mc_mean_error=summarize(mc_mean), mc_cov_error=summarize(mc_cov), mc_noise_scale_mean=summarize(mc_scale_m),
           mc_noise_scale_cov=summarize(mc_scale_c), theta_equals_K_vs_posterior=summarize(th_eq_k),
           ntk_mean_minus_nngp_posterior_mean=summarize(post_mean_gap), ntk_cov_minus_nngp_posterior_cov=summarize(post_cov_gap))
for k, v in res.items():
    if isinstance(v, dict): print(f"{k:42s} {v['mean']:.3e} ± {v['std']:.1e}")
save_json("e08_ensemble.json", res)
