"""Eq. (3): layerwise empirical covariance of wide random networks vs the NNGP recursion, on real digit images."""
import numpy as np
from common import *
from nngp_survey import kernels as K
from nngp_survey.data import subset
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

X_all, _ = load_data(); NIMG, L, N, NETS = (6, 3, 800, 6) if QUICK else (12, 4, 2500, 20)
res = {}
for name, act, sw2, sb2 in [("ReLU", "relu", 2.0, 0.1), ("erf", "erf", 1.5, 0.3)]:
    errs = []
    for seed in SEEDS:
        r = rng(seed, 2)
        X, _, _ = subset(r, X_all, X_all[:, 0], NIMG)
        Kr = K.nngp_layers(X, L - 1, sw2, sb2, act)                      # L hidden layers -> K^(1..L)
        emp = [np.zeros((NIMG, NIMG)) for _ in range(L)]
        for _ in range(NETS):
            net = MLP(r, X.shape[1], N, L, sw2, sb2, act)
            _, Zs, _ = net.forward(X)
            for l in range(L):
                emp[l] += Zs[l] @ Zs[l].T / Zs[l].shape[1] / NETS
        errs.append([float(np.abs(emp[l] - Kr[l]).max() / np.abs(Kr[l]).max()) for l in range(L)])
    errs = np.array(errs)
    res[name] = {f"layer{l + 1}": summarize(errs[:, l]) for l in range(L)}
    print(name, [f"{res[name][f'layer{l+1}']['mean']:.4f}±{res[name][f'layer{l+1}']['std']:.4f}" for l in range(L)])
res["setup"] = dict(n_images=NIMG, hidden_layers=L, width=N, networks_averaged=NETS, metric="max abs error / max abs recursion entry")
save_json("e02_recursion.json", res)
