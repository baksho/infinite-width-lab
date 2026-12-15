"""1/N scaling of the variance of the empirical layer kernel (ReLU) on real digit images."""
import numpy as np
from common import *
from nngp_survey.data import subset
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

X_all, _ = load_data(); WIDTHS = [32, 64, 128] if QUICK else [64, 128, 256, 512, 1024]; NETS = 60 if QUICK else 300; L = 4
res = {"widths": WIDTHS, "nets": NETS, "N_times_var": {}, "slope": {}}
nv = {l: {N: [] for N in WIDTHS} for l in range(L)}
slopes = {l: [] for l in range(L)}
for seed in SEEDS:
    r = rng(seed, 3)
    X, _, _ = subset(r, X_all, X_all[:, 0], 2)
    for N in WIDTHS:
        S = np.empty((NETS, L))
        for i in range(NETS):
            net = MLP(r, X.shape[1], N, L, 2.0, 0.1, "relu")
            _, Zs, _ = net.forward(X)
            for l in range(L): S[i, l] = Zs[l][0] @ Zs[l][1] / N
        for l in range(L): nv[l][N].append(N * S[:, l].var(ddof=1))
    for l in range(L):
        slopes[l].append(np.polyfit(np.log(WIDTHS), np.log([np.mean(nv[l][N][-1:]) / N for N in WIDTHS]), 1)[0])
for l in range(L):
    res["N_times_var"][f"layer{l + 1}"] = {str(N): summarize(nv[l][N]) for N in WIDTHS}
    res["slope"][f"layer{l + 1}"] = summarize(slopes[l])
    print(f"layer {l+1}: N*Var", [f"{np.mean(nv[l][N]):.2f}" for N in WIDTHS], " log-log slope of Var vs N: %.2f ± %.2f" % (np.mean(slopes[l]), np.std(slopes[l], ddof=1)))
save_json("e03_scaling.json", res)
