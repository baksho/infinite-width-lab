import numpy as np
from nngp_survey.data import _idx, mnist, digits


def _write_idx(path, arr):
    arr = np.asarray(arr, dtype=np.uint8)
    path.write_bytes(bytes([0, 0, 8, arr.ndim]) + b"".join(int(s).to_bytes(4, "big") for s in arr.shape) + arr.tobytes())


def test_idx_roundtrip_and_mnist_preprocessing(tmp_path):
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (30, 28, 28)); lab = rng.integers(0, 10, 30)
    _write_idx(tmp_path / "train-images-idx3-ubyte", imgs); _write_idx(tmp_path / "train-labels-idx1-ubyte", lab)
    assert np.array_equal(_idx(tmp_path / "train-images-idx3-ubyte"), imgs)
    X, y = mnist(root=tmp_path)
    assert X.shape == (30, 784) and np.allclose((X ** 2).sum(1).mean() / 784, 1.0) and np.allclose(X.mean(0), 0, atol=1e-12)
    assert np.array_equal(y, np.where(lab % 2 == 0, 1.0, -1.0))


def test_digits_preprocessing():
    X, y = digits()
    assert X.shape == (1797, 64) and np.allclose((X ** 2).sum(1).mean() / 64, 1.0) and set(np.unique(y)) == {-1.0, 1.0}


def test_cifar10_loader(tmp_path):
    import pickle
    import numpy as np
    from nngp_survey import data
    base = tmp_path / "cifar-10-batches-py"; base.mkdir(); r = np.random.default_rng(0)
    def batch(n): return {b"data": r.integers(0, 256, (n, 3072), dtype=np.uint8), b"labels": list(np.arange(n) % 10)}
    for i in range(1, 6): pickle.dump(batch(100), open(base / f"data_batch_{i}", "wb"))
    pickle.dump(batch(40), open(base / "test_batch", "wb"))
    Xa, ya, Xb, yb = data.cifar10(root=tmp_path, n_train=50, rng=np.random.default_rng(1))
    assert Xa.shape == (50, 3072) and Xb.shape == (40, 3072) and set(np.bincount(ya)) == {5}
    # per-channel standardisation with training-subset statistics
    ch = Xa.reshape(50, 3, 1024).transpose(1, 0, 2).reshape(3, -1)
    assert np.allclose(ch.mean(1), 0, atol=1e-8) and np.allclose(ch.std(1), 1, atol=1e-8)
