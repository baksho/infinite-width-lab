"""Datasets. The scikit-learn digits set (1797 images, 8x8, 10 classes) ships with scikit-learn: no download."""
import os
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits


def digits(binary=True):
    """Return (X, y). Pixels are scaled to [0,1], centred per feature, and rescaled so that mean ||x||^2 / d = 1.
    y is +-1 (even vs odd digit) if binary else the integer class."""
    d = load_digits()
    X = d.data / 16.0
    X = X - X.mean(0)
    X = X / np.sqrt((X ** 2).sum(1).mean() / X.shape[1])
    y = np.where(d.target % 2 == 0, 1.0, -1.0) if binary else d.target
    return X, y


def subset(rng, X, y, n):
    idx = rng.choice(len(X), n, replace=False)
    return X[idx], y[idx], idx


def _idx(path):
    """Read an IDX file (the MNIST distribution format), uncompressed."""
    b = Path(path).read_bytes()
    nd = b[3]
    shape = tuple(int.from_bytes(b[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd))
    return np.frombuffer(b, dtype=np.uint8, offset=4 + 4 * nd).reshape(shape)


def mnist(binary=True, root=None):
    """MNIST training set (60000 images, 28x28, d=784), read from uncompressed IDX files that are NOT shipped with this
    repository: put train-images-idx3-ubyte and train-labels-idx1-ubyte (or the .idx3-ubyte spelling) into data/mnist/
    or point the environment variable NNGP_MNIST_DIR to the folder. Same preprocessing as digits()."""
    root = Path(root or os.environ.get("NNGP_MNIST_DIR", Path(__file__).resolve().parents[2] / "data" / "mnist"))
    def find(*names):
        for n in names:
            for p in (root / n, root / n / n):
                if p.is_file(): return p
        raise FileNotFoundError(f"MNIST file not found in {root}: tried {names}")
    X = _idx(find("train-images-idx3-ubyte", "train-images.idx3-ubyte")).reshape(-1, 784).astype(np.float64) / 255.0
    t = _idx(find("train-labels-idx1-ubyte", "train-labels.idx1-ubyte"))
    X = X - X.mean(0)
    X = X / np.sqrt((X ** 2).sum(1).mean() / X.shape[1])
    y = np.where(t % 2 == 0, 1.0, -1.0) if binary else t
    return X, y


def mnist_split(binary=True, root=None):
    """(X_train_pool, y_train_pool, X_test, y_test): the 60000 training and 10000 official test images of MNIST. Both are
    centred and rescaled with the statistics of the TRAINING set."""
    root = Path(root or os.environ.get("NNGP_MNIST_DIR", Path(__file__).resolve().parents[2] / "data" / "mnist"))
    def find(*names):
        for n in names:
            for p in (root / n, root / n / n):
                if p.is_file(): return p
        raise FileNotFoundError(f"MNIST file not found in {root}: tried {names}")
    ld = lambda im, lb: (_idx(find(*im)).reshape(-1, 784).astype(np.float64) / 255.0, _idx(find(*lb)))
    Xa, ta = ld(("train-images-idx3-ubyte", "train-images.idx3-ubyte"), ("train-labels-idx1-ubyte", "train-labels.idx1-ubyte"))
    Xb, tb = ld(("t10k-images-idx3-ubyte", "t10k-images.idx3-ubyte"), ("t10k-labels-idx1-ubyte", "t10k-labels.idx1-ubyte"))
    mu = Xa.mean(0); Xa = Xa - mu; Xb = Xb - mu
    sc = np.sqrt((Xa ** 2).sum(1).mean() / Xa.shape[1]); Xa /= sc; Xb /= sc
    f = (lambda t: np.where(t % 2 == 0, 1.0, -1.0)) if binary else (lambda t: t)
    return Xa, f(ta), Xb, f(tb)


def cifar10(root=None, n_train=None, rng=None):
    """CIFAR-10 from the python-version batches (cifar-10-batches-py/ with data_batch_1..5 and test_batch; set
    NNGP_CIFAR_DIR or put the folder under data/cifar10/). Returns Xtr, ytr, Xte, yte with X flattened to 3072 features,
    standardised per colour channel with the TRAINING (sub)set statistics, y in 0..9. If n_train is given, a class-balanced
    random subset of that size (needs rng) is used for training; the test set is always the full 10000 official test images."""
    import pickle
    root = Path(root or os.environ.get("NNGP_CIFAR_DIR", Path(__file__).resolve().parents[2] / "data" / "cifar10"))
    cand = [root / "cifar-10-batches-py", root]
    base = next((c for c in cand if (c / "test_batch").exists()), None)
    if base is None:
        raise FileNotFoundError(f"CIFAR-10 python batches not found under {root} (see README)")
    def load(f):
        with open(base / f, "rb") as fh:
            dd = pickle.load(fh, encoding="bytes")
        return dd[b"data"].reshape(-1, 3, 32, 32).astype(np.float64) / 255.0, np.array(dd[b"labels"])
    parts = [load(f"data_batch_{i}") for i in range(1, 6)]
    Xa = np.concatenate([p[0] for p in parts]); ya = np.concatenate([p[1] for p in parts])
    Xb, yb = load("test_batch")
    if n_train is not None:
        per = n_train // 10
        idx = np.concatenate([rng.choice(np.flatnonzero(ya == c), per, replace=False) for c in range(10)])
        idx = rng.permutation(idx); Xa, ya = Xa[idx], ya[idx]
    mu = Xa.mean(axis=(0, 2, 3), keepdims=True); sd = Xa.std(axis=(0, 2, 3), keepdims=True)
    return ((Xa - mu) / sd).reshape(len(Xa), -1), ya, ((Xb - mu) / sd).reshape(len(Xb), -1), yb
