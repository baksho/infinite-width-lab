"""All figures of the paper (serif STIX fonts, centred bold subplot titles, sentence-case labels).
Figure widths equal the printed widths (6.5 in = \\linewidth for two panels; 3.4 in for single-panel figures).
fig_corrmap, fig_phase and fig_posterior are analytic; fig_finite, fig_repro, fig_repro_parts and fig_gap read results/*.json."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nngp_survey import kernels as K
from nngp_survey.plotting import apply_style, save

import os
ROOT = Path(__file__).resolve().parents[1]
SUF = "" if os.environ.get("DATASET", "digits") == "digits" else "_" + os.environ["DATASET"]
RES, OUT = ROOT / "results", str(ROOT / "figures") + "/"
apply_style()
plt.rcParams.update({"font.size": 9})
load = lambda n: json.loads((RES / n.replace(".json", SUF + ".json")).read_text())


def fig_corrmap():
    cs = np.linspace(0, 0.999, 200)
    relu_map = lambda c: (np.sin(np.arccos(c)) + (np.pi - np.arccos(c)) * c) / np.pi
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    ax[0].plot(cs, relu_map(cs), color="C0", label=r"ReLU, $\sigma_w^2=2,\ \sigma_b^2=0$")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1, label="Identity")
    ax[0].set_xlabel(r"Input correlation $c^{(l)}$"); ax[0].set_ylabel(r"Output correlation $c^{(l+1)}$")
    ax[0].legend(loc="upper left"); ax[0].set_title("Correlation map (ReLU)")
    for sw2, sb2, col, lab in [(0.8, 0.1, "C2", "Ordered"), (1.5, 0.05, "C3", "Near critical"), (3.0, 0.05, "C1", "Chaotic")]:
        q = K.q_star(sw2, sb2); c = 0.8; traj = [c]
        for _ in range(30):
            c = K.corr_map(c, q, sw2, sb2); traj.append(c)
        ax[1].plot(range(31), traj, color=col, label=f"{lab} ($\\sigma_w^2$={sw2}), $\\chi_1$={K.chi1(sw2, sb2):.2f}")
    ax[1].set_xlabel("Layer $l$"); ax[1].set_ylabel(r"Correlation $c^{(l)}$"); ax[1].set_ylim(0.2, 1.05)
    ax[1].legend(fontsize=7); ax[1].set_title("Depth evolution (tanh)")
    save(fig, OUT + "fig_corrmap")


def fig_phase():
    sb = np.concatenate([np.linspace(0, 0.02, 11), np.linspace(0.03, 0.5, 25)]); crit = []
    for s in sb:
        lo, hi = 0.5, 6.0
        for _ in range(40):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if K.chi1(m, s) < 1 else (lo, m)
        crit.append((lo + hi) / 2)
    fig, ax = plt.subplots(figsize=(3.4, 2.8), constrained_layout=True)
    ax.plot(sb, crit, "k", lw=1.5); ax.fill_between(sb, crit, 6, color="C1", alpha=.25); ax.fill_between(sb, 0.4, crit, color="C2", alpha=.25)
    ax.text(0.27, 4.5, r"Chaotic ($\chi_1>1$)", ha="center"); ax.text(0.27, 0.8, r"Ordered ($\chi_1<1$)", ha="center")
    ax.plot([0], [1.0], "ro", ms=4); ax.annotate(r"$(\sigma_b^2,\sigma_w^2)=(0,1)$", (0.0, 1.0), (0.14, 2.2), arrowprops=dict(arrowstyle="-", lw=.6), fontsize=8)
    ax.set_xlabel(r"$\sigma_b^2$"); ax.set_ylabel(r"$\sigma_w^2$"); ax.set_xlim(0, 0.5); ax.set_ylim(0.4, 6)
    save(fig, OUT + "fig_phase")


def fig_posterior():
    rng = np.random.default_rng(3)
    Xtr = np.array([[-1.2], [-0.6], [0.1], [0.7], [1.1]]); ytr = np.sin(2.5 * Xtr[:, 0]) + 0.05 * rng.standard_normal(5)
    xs = np.linspace(-2.5, 2.5, 120)[:, None]; sn2 = 1e-3
    Z = np.vstack([Xtr, xs]); Kf = K.nngp_layers(Z, 1, 2.0, 0.1, "relu")[-1]
    Kxx, Ks, Kss = Kf[:5, :5], Kf[5:, :5], np.diag(Kf)[5:]
    mu = Ks @ np.linalg.solve(Kxx + sn2 * np.eye(5), ytr)
    var = Kss - np.einsum("ij,ji->i", Ks, np.linalg.solve(Kxx + sn2 * np.eye(5), Ks.T)); sd = np.sqrt(np.maximum(var, 0))
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    ax.fill_between(xs[:, 0], mu - 2 * sd, mu + 2 * sd, color="C0", alpha=.25, label=r"$\pm2\sigma$ (posterior)")
    ax.plot(xs[:, 0], mu, "C0", label="Posterior mean"); ax.plot(Xtr[:, 0], ytr, "ko", ms=4, label="Training data")
    ax.set_xlabel("$x$"); ax.set_ylabel("$f(x)$"); ax.legend(fontsize=7, loc="upper right"); ax.set_title("NNGP posterior (one hidden layer, ReLU)")
    save(fig, OUT + "fig_posterior")


def fig_finite():
    e3, e6 = load("e03_scaling.json"), load("e06_ntk_drift.json")
    W = e3["widths"]; N = np.array(e6["widths"], float)
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    for l in range(4):
        m = np.array([e3["N_times_var"][f"layer{l+1}"][str(w)]["mean"] for w in W]); s = np.array([e3["N_times_var"][f"layer{l+1}"][str(w)]["std"] for w in W])
        ax[0].errorbar(W, m, yerr=s, fmt="o-", ms=3, lw=1, capsize=2, label=f"Layer {l+1}")
    ax[0].set_xscale("log", base=2); ax[0].set_ylim(0, 85); ax[0].set_xlabel("Width $N$")
    ax[0].set_ylabel(r"$N\cdot\mathrm{Var}[\hat K^{(l)}(x,x')]$"); ax[0].legend(fontsize=7, loc="upper center", ncol=4, columnspacing=1.0, handlelength=1.2)
    ax[0].set_title(r"Kernel fluctuations scale as $\mathbf{1/N}$")
    m = np.array([e6["relative_change"][str(int(n))]["mean"] for n in N]); s = np.array([e6["relative_change"][str(int(n))]["std"] for n in N])
    ax[1].errorbar(N, m, yerr=s, fmt="ko-", ms=4, capsize=2, label="Measured (mean ± s.d., 5 seeds)")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].plot(N, m[0] * N[0] / N, "r--", lw=1, label=r"$\propto 1/N$"); ax[1].plot(N, m[0] * np.sqrt(N[0] / N), "b:", lw=1, label=r"$\propto 1/\sqrt{N}$")
    ax[1].set_xlabel("Width $N$"); ax[1].set_ylabel(r"$\|\hat\Theta_T-\hat\Theta_0\|_F/\|\hat\Theta_0\|_F$"); ax[1].legend(fontsize=7)
    ax[1].set_title("NTK drift during training")
    save(fig, OUT + "fig_finite" + SUF)


def lo_hi(m, sd):
    """Asymmetric error bars for log axes: the lower arm is truncated at 90 % of the mean (display only)."""
    m, sd = np.asarray(m, float), np.asarray(sd, float)
    return np.vstack([np.minimum(sd, 0.9 * m), sd])


def eq8(l):   # Seleznova & Kutyniok, Thm 3.1 (1): chaotic limit; also the weights-only limit for every phase
    return np.exp(5 * l) / (2 * l) * (1 - (1 - np.exp(-4 * l)) / (4 * l))


def eq34(l, a):   # their Eq. (34): bias part, a = sigma_w^2 / 2
    if a < 1: return np.ones_like(l)
    if a == 1: return 2 / (25 * l ** 2) * (np.exp(5 * l) - 1) - 2 / (5 * l)
    return np.exp(5 * l)


def fig_repro():
    d = load("e10_seleznova_repro.json"); R = d["ratio"]; sig = d["setup"]["sigma_w2"]
    cols = {0.8: "C2", 2.0: "C0", 3.5: "C3"}; labs = {0.8: r"Ordered ($\sigma_w^2=0.8$)", 2.0: r"Edge of chaos ($\sigma_w^2=2$)", 3.5: r"Chaotic ($\sigma_w^2=3.5$)"}
    fig, axs = plt.subplots(1, len(R), figsize=(6.5, 2.5), constrained_layout=True, sharey=True)
    lam_t = np.linspace(0.03, 0.5, 100)
    for ax, (M, v) in zip(np.atleast_1d(axs), R.items()):
        for s in sig:
            pts = sorted([(x["lam"], x["mean"], x["std"]) for k, x in v.items() if k.endswith(f"sw2={s},total")])
            lam, m, sd = map(np.array, zip(*pts)); ax.errorbar(lam, m, yerr=lo_hi(m, sd), fmt="o-", ms=3, lw=1, capsize=2, color=cols[s], label=labs[s])
        ax.plot(lam_t, eq8(lam_t), "k--", lw=1, label="Theory, chaotic limit (Eq. 8)"); ax.axhline(1, color="gray", lw=.6, ls=":")
        ax.set_yscale("log", base=2); ax.set_ylim(0.8, 45); ax.set_xlabel(r"Depth-to-width ratio $\lambda=L/M$"); ax.set_title(f"Width M = {M}")
    np.atleast_1d(axs)[0].set_ylabel(r"$\mathbb{E}[\Theta^2]/\mathbb{E}^2[\Theta]$"); np.atleast_1d(axs)[0].legend(fontsize=6.5, loc="upper left")
    save(fig, OUT + "fig_repro")


def fig_repro_parts():
    d = load("e10_seleznova_repro.json"); R = d["ratio"]; M = list(R)[-1]; v = R[M]; sig = d["setup"]["sigma_w2"]
    cols = {0.8: "C2", 2.0: "C0", 3.5: "C3"}
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
    lam_t = np.linspace(0.03, 0.5, 100)
    for j, (kind, title) in enumerate([("W", r"Weight part $\Theta_W$"), ("b", r"Bias part $\Theta_b$")]):
        for s in sig:
            pts = sorted([(x["lam"], x["mean"], x["std"]) for k, x in v.items() if k.endswith(f"sw2={s},{kind}")])
            lam, m, sd = map(np.array, zip(*pts)); ax[j].errorbar(lam, m, yerr=lo_hi(m, sd), fmt="o", ms=3, capsize=2, color=cols[s], label=f"$\\sigma_w^2={s}$")
            if kind == "b": ax[j].plot(lam_t, eq34(lam_t, s / 2), color=cols[s], lw=1, ls="--")
        if kind == "W": ax[j].plot(lam_t, eq8(lam_t), "k--", lw=1, label="Theory (Eq. 8), all phases")
        ax[j].set_yscale("log", base=2); ax[j].set_xlabel(rf"Depth-to-width ratio $\lambda=L/M$ ($M={M}$)"); ax[j].set_title(title); ax[j].legend(fontsize=7)
    ax[0].set_ylabel(r"$\mathbb{E}[\Theta_\bullet^2]/\mathbb{E}^2[\Theta_\bullet]$")
    save(fig, OUT + "fig_repro_parts")


def fig_gap():
    d = load("e09_prediction_gap.json"); c = d["cells"]; W = d["setup"]["widths"]; Ld = d["setup"]["depths"]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    cm = plt.get_cmap("viridis"); mk = dict(zip(Ld, "osD^v"))
    for i, N in enumerate(W):
        pts = [(c[f"N={N},L={L}"]["lam"], c[f"N={N},L={L}"]["gap"]["mean"], c[f"N={N},L={L}"]["gap"]["std"], L) for L in Ld if c[f"N={N},L={L}"]["gap"]]
        if not pts: continue
        lam, m, sd, _ = map(np.array, zip(*pts)); ax[0].errorbar(lam, m, yerr=sd, fmt="-", marker="o", ms=3, lw=1, capsize=2, color=cm(i / max(1, len(W) - 1)), label=f"$N={N}$")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"Depth-to-width ratio $L/N$"); ax[0].set_ylabel("Relative prediction gap"); ax[0].legend(fontsize=7)
    ax[0].set_title("Gap to the infinite-width NTK prediction")
    for L in Ld:
        pts = [(N, c[f"N={N},L={L}"]["gap"]["mean"], c[f"N={N},L={L}"]["gap"]["std"]) for N in W if c[f"N={N},L={L}"]["gap"]]
        if not pts: continue
        n_, m, sd = map(np.array, zip(*pts)); ax[1].errorbar(n_, m, yerr=sd, fmt="-", marker=mk[L], ms=3, lw=1, capsize=2, label=f"$L={L}$")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("Width $N$"); ax[1].set_ylabel("Relative prediction gap"); ax[1].legend(fontsize=7)
    ax[1].set_title("Gap versus width at fixed depth")
    save(fig, OUT + "fig_gap" + SUF)


def fig_gap_large():
    d = load("e13_large_gap.json"); c = d["cells"]; W = d["setup"]["widths"]; Ld = d["setup"]["depths"]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.7), constrained_layout=True)
    cm = plt.get_cmap("viridis"); mk = dict(zip(Ld, "osD^v"))
    for i, N in enumerate(W):
        lam = [c[f"N={N},L={L}"]["lam"] for L in Ld]; m = np.array([c[f"N={N},L={L}"]["gap_full"]["mean"] for L in Ld]); sd = np.array([c[f"N={N},L={L}"]["gap_full"]["std"] for L in Ld])
        ax[0].errorbar(lam, m, yerr=sd, marker="o", ms=3, lw=1, capsize=2, color=cm(i / max(1, len(W) - 1)), label=f"$N={N}$")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"Depth-to-width ratio $L/N$"); ax[0].set_ylabel("Relative prediction gap"); ax[0].legend(fontsize=7)
    ax[0].set_title("Gap to the NTK prediction (large test set)")
    for L in Ld:
        m = np.array([c[f"N={N},L={L}"]["gap_full"]["mean"] for N in W]); sd = np.array([c[f"N={N},L={L}"]["gap_full"]["std"] for N in W])
        ax[1].errorbar(W, m, yerr=sd, marker=mk[L], ms=3, lw=1, capsize=2, label=f"$L={L}$")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("Width $N$"); ax[1].set_ylabel("Relative prediction gap")
    lo, hi = ax[1].get_ylim(); ax[1].set_ylim(lo * 0.55, hi); ax[1].legend(fontsize=6.5, loc="lower left", ncol=3, columnspacing=0.8, handlelength=1.2)
    ax[1].set_title("Gap versus width at fixed depth")
    save(fig, OUT + "fig_gap_large" + SUF)


def fig_cifar(fname="e15_cifar_bench.json", outname="fig_cifar"):
    d = load(fname); r = d["results"]; st = d["setup"]; T = st["steps"]
    depths = st.get("kernel_depths", st.get("depths")); ntr = st.get("n_train")
    rows = [(f"NNGP ridge, $L={L}$", f"NNGP ridge, L={L}") for L in depths] + [(f"NTK ridge, $L={L}$", f"NTK ridge, L={L}") for L in depths]
    rows += [(f"NTK, {T} GD steps, $L={st['net_depth']}$", f"NTK GD {T} steps, L={st['net_depth']}")]
    rows += [(f"Network $N={N}$, {T} GD steps", f"net N={N} (centred), L={st['net_depth']}, {T} steps") for N in st["widths"]]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.1), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(rows))[::-1]
    col = ["C0"] * len(depths) + ["C1"] * len(depths) + ["C2"] + ["C3"] * len(st["widths"])
    for yi, (lab, key), c in zip(y, rows, col):
        ax[0].errorbar(100 * r[key]["mean"], yi, xerr=100 * r[key]["std"], marker="o", ms=3.5, capsize=2, color=c, lw=1)
    ax[0].set_yticks(y); ax[0].set_yticklabels([l for l, _ in rows], fontsize=7); ax[0].set_xlabel("Test accuracy (%)"); ax[0].set_title(f"CIFAR-10, {ntr} training images")
    W = st["widths"]; m = [r[f"net N={N} gap to NTK GD"]["mean"] for N in W]; sd = [r[f"net N={N} gap to NTK GD"]["std"] for N in W]
    ax[1].errorbar(W, m, yerr=sd, marker="o", ms=3.5, capsize=2, lw=1, color="C3")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("Width $N$"); ax[1].set_ylabel("Relative prediction gap"); ax[1].set_title("Gap to the NTK prediction")
    ax[1].set_xticks(W); ax[1].set_xticklabels([str(w) for w in W]); ax[1].margins(x=0.25, y=0.25)
    save(fig, OUT + outname)


def fig_cifar_gpu():
    fig_cifar("cifar_gpu_results.json", "fig_cifar_gpu")


def fig_cifar_conv():
    """Test accuracy and gap to the same-step-size NTK GD prediction versus the number of full-batch steps (results/cifar_convergence_results.json)."""
    d = load("cifar_convergence_results.json"); r = d["results"]; st = d["setup"]; cps = st["checkpoints"]; M = st["lr_mults"]
    ls = {1.0: "-", 1.5: "--", 1.9: ":"}
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.0), constrained_layout=True)
    def line(a, keys, color, m, label=None):
        mu = np.array([r[k]["mean"] for k in keys]); sd = np.array([r[k]["std"] for k in keys])
        a.errorbar(cps, mu if a is not ax[0] else 100 * mu, yerr=sd if a is not ax[0] else 100 * sd, color=color, ls=ls[m], marker="o", ms=2.5, lw=1, elinewidth=0.6, capsize=0, label=label)
    for m in M:
        line(ax[0], [f"NTK GD m={m} t={t} acc" for t in cps], "C2", m)
        for N, c in zip(st["widths"], ["#e8a09a", "C3"]):
            line(ax[0], [f"net N={N} m={m} t={t} acc" for t in cps], c, m)
            line(ax[1], [f"net N={N} m={m} t={t} gap" for t in cps], c, m)
    ref = r["NTK ridge, L=2"]; ax[0].axhspan(100 * (ref["mean"] - ref["std"]), 100 * (ref["mean"] + ref["std"]), color="0.85", lw=0)
    ax[0].axhline(100 * ref["mean"], color="0.4", lw=0.8)
    ax[0].text(cps[0], 100 * ref["mean"] + 0.5, "NTK ridge regression, $L=2$ (tuned ridge)", fontsize=7, color="0.3")
    for a in ax: a.set_xscale("log"); a.set_xlabel("Full-batch gradient steps")
    ax[0].set_ylabel("Test accuracy (%)"); ax[0].set_title("Accuracy versus training length")
    ax[1].set_ylabel("Relative prediction gap"); ax[1].set_title("Gap to the NTK prediction")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="C2", marker="o", ms=3, lw=1, label="NTK, gradient descent")] + [Line2D([], [], color=c, marker="o", ms=3, lw=1, label=f"Network, $N={N}$") for N, c in zip(st["widths"], ["#e8a09a", "C3"])]
    ax[0].legend(handles=h, fontsize=7, loc="lower right")
    h2 = [Line2D([], [], color="k", ls=ls[m], lw=1, label=f"Step size {m}/$\\sigma_{{\\max}}$") for m in M]
    ax[1].legend(handles=h2, fontsize=7, loc="lower right")
    ax[0].set_ylim(35.5, 52.5); ax[0].margins(x=0.04)
    save(fig, OUT + "fig_cifar_conv")


if __name__ == "__main__":
    funcs = (fig_finite, fig_gap, fig_gap_large)                      # data-dependent figures only for a non-default dataset
    if not SUF:
        fig_corrmap(); fig_phase(); fig_posterior(); funcs = (fig_finite, fig_repro, fig_repro_parts, fig_gap, fig_gap_large, fig_cifar, fig_cifar_gpu, fig_cifar_conv)
    for f in funcs:
        try: f()
        except FileNotFoundError as e: print("skipped", f.__name__, "- result file missing:", e.filename)
    print("figures written to", OUT)
