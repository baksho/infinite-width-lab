"""Shared helpers for the experiment scripts."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
FIG = ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
QUICK = os.environ.get("QUICK", "0") == "1"          # QUICK=1: tiny sizes, 2 seeds, for smoke tests only
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3, 4]
DATASET = os.environ.get("DATASET", "digits")        # "digits" (default, ships with scikit-learn) or "mnist" (needs data/mnist/)
SUFFIX = "" if DATASET == "digits" else "_" + DATASET


def load_data():
    from nngp_survey import data
    return data.digits() if DATASET == "digits" else data.mnist()


def rng(seed, stream=0):
    return np.random.default_rng([seed, stream])


def save_json(name, obj):
    name = name.replace(".json", SUFFIX + ".json")
    out = RES / ("quick_" + name if QUICK else name)
    out.write_text(json.dumps(obj, indent=2))
    return out


def fig_path(name):
    return str(FIG / (("quick_" + name) if QUICK else name))


class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        print(f"[{time.time() - self.t:.1f}s]")


def large_split(r, ntr, nval=200):
    """Training subset of ntr images and two test sets, each with the same preprocessing as the training pool.
    Returns (Xtr, ytr), (X200, y200), (Xfull, yfull). digits: 200 held-out images, and ALL images not used for training
    (the digits set has no official test split). mnist: 200 held-out images of the training set, and the official 10000-image test set."""
    from nngp_survey import data
    if DATASET == "digits":
        X, y = data.digits(); p = r.permutation(len(X)); tr, rest = p[:ntr], p[ntr:]
        return (X[tr], y[tr]), (X[rest[:nval]], y[rest[:nval]]), (X[rest], y[rest])
    Xa, ya, Xb, yb = data.mnist_split(); p = r.choice(len(Xa), ntr + nval, replace=False); tr, va = p[:ntr], p[ntr:]
    return (Xa[tr], ya[tr]), (Xa[va], ya[va]), (Xb, yb)
