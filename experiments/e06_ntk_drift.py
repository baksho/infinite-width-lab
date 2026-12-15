"""NTK drift during training vs width (tanh, 2 hidden layers, 100 real digit images, +-1 even/odd labels)."""
import numpy as np
from common import *
from nngp_survey.data import subset
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

X_all, y_all = load_data(); NTR, STEPS = (40, 60) if QUICK else (100, 200)
WIDTHS = [50, 100, 200] if QUICK else [50, 100, 200, 400, 800, 1600]
ch = {N: [] for N in WIDTHS}; slopes = []
for seed in SEEDS:
    r = rng(seed, 6)
    X, y, _ = subset(r, X_all, y_all, NTR)
    for N in WIDTHS:
        net = MLP(r, X.shape[1], N, 2, 1.0, 0.01, "tanh"); T0 = net.ntk(X); lr = 1.0 / np.linalg.eigvalsh(T0)[-1]
        for _ in range(STEPS): net.gd_step(X, y, 0.0, lr)
        ch[N].append(np.linalg.norm(net.ntk(X) - T0) / np.linalg.norm(T0))
    slopes.append(np.polyfit(np.log(WIDTHS), np.log([ch[N][-1] for N in WIDTHS]), 1)[0])
res = {"widths": WIDTHS, "steps": STEPS, "n_train": NTR, "relative_change": {str(N): summarize(ch[N]) for N in WIDTHS}, "loglog_slope": summarize(slopes),
       "setup": "tanh, L=2, sw2=1.0, sb2=0.01, lr = 1/sigma_max(Theta_0), full-batch GD on 0.5*sum of squares"}
for N in WIDTHS: print(f"N={N:5d} change {np.mean(ch[N]):.4f} ± {np.std(ch[N], ddof=1):.4f}")
print("log-log slope: %.3f ± %.3f" % (np.mean(slopes), np.std(slopes, ddof=1)))
save_json("e06_ntk_drift.json", res)
