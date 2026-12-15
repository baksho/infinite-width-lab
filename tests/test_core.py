import numpy as np
import pytest
from nngp_survey import kernels as K
from nngp_survey.networks import MLP, sp_diag_ntk_log


def test_closed_forms_match_quadrature():
    for s in [(1.0, 0.3, 1.0), (2.0, -0.7, 0.5), (0.8, 0.79, 1.5)]:
        assert abs(K.gauss_expect2(K.derf, *s) - K.derf_cf(*s)) < 1e-12
        assert abs(K.gauss_expect2(np.vectorize(lambda u: np.exp(-u * u / 2)), *s) - K.bump_cf(*s)) < 1e-12
        from scipy.special import erf
        assert abs(K.gauss_expect2(erf, *s) - K.erf_cf(*s)) < 1e-12
        assert abs(K.gauss_expect2(K.relu, *s) - K.relu_cf(*s)) < 2e-3      # kink limits the quadrature
    assert abs(K.bump_cf_wrong(2.0, -0.7, 0.5) - K.bump_cf(2.0, -0.7, 0.5)) > 0.05


def test_ntk_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 4))
    net = MLP(rng, 4, 5, 3, 1.3, 0.2, "tanh")
    th = net.ntk(X)
    arrs = net.param_arrays()
    J = []
    for a in arrs:                      # central differences over every entry of every array
        flat = a.reshape(-1)
        for i in range(flat.size):
            old = flat[i]; flat[i] = old + 1e-6; fp = net.forward(X)[0]
            flat[i] = old - 1e-6; fm = net.forward(X)[0]; flat[i] = old
            J.append((fp - fm) / 2e-6)
    g0 = net.b_out; net.b_out = g0 + 1e-6; fp = net.forward(X)[0]; net.b_out = g0 - 1e-6; fm = net.forward(X)[0]; net.b_out = g0
    J.append((fp - fm) / 2e-6)
    J = np.array(J).T
    assert np.abs(J @ J.T - th).max() < 1e-7


def test_gd_step_decreases_loss_and_matches_gradient():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((6, 4)); y = rng.standard_normal(6)
    net = MLP(rng, 4, 8, 2, 1.0, 0.1, "erf")
    f0 = net.forward(X)[0]
    l1 = net.gd_step(X, y, 0.0, 1e-3)
    l2 = net.gd_step(X, y, 0.0, 1e-3)
    assert l2 < l1
    # first-order prediction: df = -lr * Theta r
    net2 = MLP(np.random.default_rng(1), 4, 8, 2, 1.0, 0.1, "erf")
    X2 = np.random.default_rng(1).standard_normal((6, 4))
    # (same rng stream is not reproduced here; check the linear-response identity on a fresh net)
    rng = np.random.default_rng(5); net = MLP(rng, 4, 8, 2, 1.0, 0.1, "erf")
    f = net.forward(X)[0]; Th = net.ntk(X); lr = 1e-6
    net.gd_step(X, y, 0.0, lr)
    assert np.abs((net.forward(X)[0] - f) + lr * Th @ (f - y)).max() < 1e-8


def test_ntk_recursion_matches_wide_network():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((3, 6))
    _, Th = K.ntk_layers(X, 2, 2.0, 0.1, "relu")
    est = np.mean([MLP(rng, 6, 2000, 2, 2.0, 0.1, "relu").ntk(X) for _ in range(6)], axis=0)
    assert np.abs(est - Th).max() / np.abs(Th).max() < 0.08


def test_sp_ntk_matches_dense_computation():
    """The log-space routine must equal a dense autodiff-free computation of sum_l ||delta^l||^2 (||x^{l-1}||^2 + 1)."""
    M, L, sw2 = 7, 4, 1.7
    x0 = np.random.default_rng(0).standard_normal(5); x0 /= np.linalg.norm(x0)
    lt, ltw, ltb = sp_diag_ntk_log(np.random.default_rng(11), M, L, sw2, x0)
    # replay the same random stream densely
    rng = np.random.default_rng(11); sw = np.sqrt(sw2)
    Gs = []; fan = 5
    for _ in range(L - 1):
        Gs.append(rng.standard_normal((M, fan)).astype(np.float32).astype(np.float64)); fan = M
    g = rng.standard_normal(M)
    xs = [x0]; hs = []
    for l in range(L - 1):
        h = sw / np.sqrt(xs[-1].shape[0]) * Gs[l] @ xs[-1]; hs.append(h); xs.append(np.maximum(h, 0))
    deltas = {L: np.ones(1)}
    d = (sw / np.sqrt(M)) * g * (hs[L - 2] > 0); deltas[L - 1] = d
    for l in range(L - 2, 0, -1):
        deltas[l] = (hs[l - 1] > 0) * ((sw / np.sqrt(M)) * (Gs[l].T @ deltas[l + 1]))
    th = sum((deltas[l] @ deltas[l]) * (xs[l - 1] @ xs[l - 1] + 1) for l in range(1, L + 1))
    thw = sum((deltas[l] @ deltas[l]) * (xs[l - 1] @ xs[l - 1]) for l in range(1, L + 1))
    thb = sum(deltas[l] @ deltas[l] for l in range(1, L + 1))
    assert np.allclose([lt, ltw, ltb], np.log([th, thw, thb]), rtol=1e-4)


def test_sp_ntk_matches_finite_difference_gradient_norm():
    """Theta(x,x) = ||d f / d theta||^2 over ALL parameters (weights and zero-initialised biases)."""
    M, L, sw2, n0 = 5, 3, 1.3, 4
    x0 = np.random.default_rng(1).standard_normal(n0); x0 /= np.linalg.norm(x0)
    rng = np.random.default_rng(21); sw = np.sqrt(sw2)
    G1 = rng.standard_normal((M, n0)).astype(np.float32).astype(np.float64)
    G2 = rng.standard_normal((M, M)).astype(np.float32).astype(np.float64)
    g3 = rng.standard_normal(M)
    P = [sw / np.sqrt(n0) * G1, sw / np.sqrt(M) * G2, (sw / np.sqrt(M) * g3)[None, :]]
    B = [np.zeros(M), np.zeros(M), np.zeros(1)]
    def f():
        h = np.maximum(P[0] @ x0 + B[0], 0); h = np.maximum(P[1] @ h + B[1], 0); return (P[2] @ h + B[2])[0]
    grads = []
    for arr in P + B:
        flat = arr.reshape(-1)
        for i in range(flat.size):
            o = flat[i]; flat[i] = o + 1e-6; a = f(); flat[i] = o - 1e-6; b = f(); flat[i] = o
            grads.append((a - b) / 2e-6)
    th_fd = float(np.sum(np.square(grads)))
    lt, _, _ = sp_diag_ntk_log(np.random.default_rng(21), M, L, sw2, x0)
    assert np.exp(lt) == pytest.approx(th_fd, rel=1e-4)


def test_multi_sampler_matches_single_sampler():
    from nngp_survey.networks import sp_ntk_multi
    M, n0 = 9, 6
    x0 = np.random.default_rng(4).standard_normal(n0); x0 /= np.linalg.norm(x0)
    for L in (1, 2, 5):
        multi = sp_ntk_multi(np.random.default_rng(77), M, [L], [0.8, 2.0, 3.5], x0)
        for s2 in (0.8, 2.0, 3.5):
            single = sp_diag_ntk_log(np.random.default_rng(77), M, L, s2, x0)
            assert np.allclose(multi[(L, s2)], single, rtol=1e-6, atol=1e-6), (L, s2)


def test_mlpmulti_matches_mlp_and_gradients():
    import numpy as np
    from nngp_survey.networks import MLP, MLPMulti
    r = np.random.default_rng(0); X = r.standard_normal((7, 5)); Y = r.standard_normal((7, 3))
    # K=1 agrees with the scalar network when both are built from the same random draws
    a = MLP(np.random.default_rng(1), 5, 6, 2, 1.5, 0.2, "relu"); b = MLPMulti(np.random.default_rng(1), 5, 6, 2, 1.5, 0.2, "relu", 1)
    assert np.allclose(a.forward(X)[0], b.forward(X)[0][:, 0])
    # finite-difference check of the analytic gradient step (lr -> parameters move by -lr*grad)
    net = MLPMulti(np.random.default_rng(2), 5, 6, 3, 1.5, 0.2, "tanh", 3)
    def loss(n):
        f = n.forward(X)[0]; return 0.5 * float(((f - Y) ** 2).sum())
    import copy
    n0 = copy.deepcopy(net); lr = 1e-6; net.gd_step(X, Y, 0.0, lr)
    params0 = n0.W + n0.b + [n0.w, n0.b_out]; params1 = net.W + net.b + [net.w, net.b_out]
    eps = 1e-6
    for p0, p1 in zip(params0, params1):
        g_an = (p0 - p1) / lr
        g_fd = np.zeros_like(p0); it = np.nditer(p0, flags=["multi_index"])
        for _ in it:
            i = it.multi_index; old = p0[i]
            p0[i] = old + eps; lp = loss(n0); p0[i] = old - eps; lm = loss(n0); p0[i] = old
            g_fd[i] = (lp - lm) / (2 * eps)
        assert np.allclose(g_an, g_fd, rtol=1e-3, atol=1e-5)
