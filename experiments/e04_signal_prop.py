"""chi_1 (Eq. 5) vs a finite-difference slope of the correlation map at c = 1 (deterministic; no randomness)."""
import numpy as np
from common import *
from nngp_survey import kernels as K

res = {"tanh": []}
for sw2, sb2 in [(1.5, 0.3), (0.8, 0.1), (2.5, 0.05)]:
    q = K.q_star(sw2, sb2); h = 1e-3
    slope = (K.corr_map(1.0, q, sw2, sb2) - K.corr_map(1 - h, q, sw2, sb2)) / h
    g = lambda qq: sb2 + sw2 * np.sum(K._W * np.tanh(np.sqrt(qq) * K._Z) ** 2)
    res["tanh"].append(dict(sw2=sw2, sb2=sb2, q_star=q, chi1=K.chi1(sw2, sb2), fd_slope=slope, dgamma_dq=(g(q + 1e-5) - g(q - 1e-5)) / 2e-5))
res["tanh_zero_bias_small_q"] = {str(s): float(s * np.sum(K._W * K.dtanh(1e-5 * K._Z) ** 2)) for s in (0.9, 1.0)}
res["relu_E_dphi2"] = float(K.gauss_expect2(K.drelu, 1.0, 1 - 1e-9, 1.0))
for r_ in res["tanh"]: print(r_)
print(res["tanh_zero_bias_small_q"], res["relu_E_dphi2"])
save_json("e04_signal_prop.json", res)
