"""NTK drift (as e06) with a large training set: 1200 training images, tanh, 2 hidden layers."""
import numpy as np
from common import *
from nngp_survey.networks import MLP
from nngp_survey.stats import summarize

NTR, STEPS = (100, 30) if QUICK else (1200, 200)
WIDTHS = [50, 100] if QUICK else [50, 100, 200, 400, 800]
ch = {N: [] for N in WIDTHS}; slopes = []
for seed in SEEDS:
    r = rng(seed, 12); (X, y), _, _ = large_split(r, NTR)
    for N in WIDTHS:
        net = MLP(r, X.shape[1], N, 2, 1.0, 0.01, "tanh"); T0 = net.ntk(X); lr = 1.0 / np.linalg.eigvalsh(T0)[-1]
        for _ in range(STEPS): net.gd_step(X, y, 0.0, lr)
        ch[N].append(np.linalg.norm(net.ntk(X) - T0) / np.linalg.norm(T0))
    slopes.append(np.polyfit(np.log(WIDTHS), np.log([ch[N][-1] for N in WIDTHS]), 1)[0]); print("seed", seed, "done", flush=True)
res = {"widths": WIDTHS, "steps": STEPS, "n_train": NTR, "relative_change": {str(N): summarize(ch[N]) for N in WIDTHS}, "loglog_slope": summarize(slopes),
       "setup": "tanh, L=2, sw2=1.0, sb2=0.01, lr = 1/sigma_max(Theta_0), full-batch GD on 0.5*sum of squares"}
for N in WIDTHS: print(f"N={N:5d} change {np.mean(ch[N]):.4f} ± {np.std(ch[N], ddof=1):.4f}")
print("log-log slope: %.3f ± %.3f" % (np.mean(slopes), np.std(slopes, ddof=1)))
save_json("e12_large_drift.json", res)
