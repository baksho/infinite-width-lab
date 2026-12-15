"""Eq. (7): NTK recursion vs the empirical NTK of wide random networks (real digits), with a Monte Carlo noise grid."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.data import subset
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

X_all, _ = load_data(); L = 3; NIMG = 6 if QUICK else 12
GRID = [(300, 4), (600, 4)] if QUICK else [(500, 8), (1000, 8), (2000, 8), (2000, 32)]
res = {"grid": {}, "setup": dict(hidden_layers=L, n_images=NIMG, act="ReLU", sw2=2.0, sb2=0.1, metric="max abs error / max abs recursion entry")}
for (N, nets) in GRID:
    errs, kdiff = [], []
    for seed in SEEDS:
        r = rng(seed, 5)
        X, _, _ = subset(r, X_all, X_all[:, 0], NIMG)
        Kinf, Th = K.ntk_layers(X, L, 2.0, 0.1, "relu")
        est = np.mean([MLP(r, X.shape[1], N, L, 2.0, 0.1, "relu").ntk(X) for _ in range(nets)], axis=0)
        errs.append(np.abs(est - Th).max() / np.abs(Th).max())
        kdiff.append(np.abs(Kinf - Th).max() / np.abs(Th).max())
    res["grid"][f"N={N},nets={nets}"] = dict(ntk_error=summarize(errs), readout_kernel_vs_ntk=summarize(kdiff))
    print(N, nets, f"NTK err {np.mean(errs):.4f}±{np.std(errs, ddof=1):.4f}   |K-Theta|/|Theta| {np.mean(kdiff):.3f}")
# deterministic finite-difference gradient check (tiny tanh network)
rg = rng(0, 55); X = rg.standard_normal((3, 4)); net = MLP(rg, 4, 5, 3, 1.3, 0.2, "tanh"); th = net.ntk(X); J = []
for a in net.param_arrays():
    fl = a.reshape(-1)
    for i in range(fl.size):
        o = fl[i]; fl[i] = o + 1e-6; fp = net.forward(X)[0]; fl[i] = o - 1e-6; fm = net.forward(X)[0]; fl[i] = o; J.append((fp - fm) / 2e-6)
o = net.b_out; net.b_out = o + 1e-6; fp = net.forward(X)[0]; net.b_out = o - 1e-6; fm = net.forward(X)[0]; net.b_out = o; J.append((fp - fm) / 2e-6)
J = np.array(J).T; res["finite_difference_max_abs_diff"] = float(np.abs(J @ J.T - th).max()); print("finite-difference NTK check:", res["finite_difference_max_abs_diff"])
save_json("e05_ntk_recursion.json", res)
