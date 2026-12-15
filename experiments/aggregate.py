"""Collects the numbers quoted in the paper's Appendix A from results/*.json into results/summary.md (mean ± s.d. over seeds)."""
import json
import os
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
SUF = "" if os.environ.get("DATASET", "digits") == "digits" else "_" + os.environ["DATASET"]   # DATASET=mnist -> *_mnist.json
_f = lambda n: RES / n.replace(".json", SUF + ".json")
load = lambda n: json.loads(_f(n).read_text()) if _f(n).exists() else None
ms = lambda s, p=4: f"{s['mean']:.{p}g} ± {s['std']:.{p-1 if p>1 else 1}g}"
out = ["# Summary of numerical results (mean ± s.d. over 5 seeds unless stated)\n"]

d = load("e01_closed_forms.json")
if d: out += ["## e01 closed forms", "```", json.dumps(d, indent=1)[:3000], "```"]
d = load("e02_recursion.json")
if d: out += ["## e02 kernel recursion (max abs error / max abs entry)", "```", json.dumps({k: v for k, v in d.items() if k != 'setup'}, indent=1)[:3000], "```"]
d = load("e03_scaling.json")
if d:
    out += ["## e03 N·Var[K] (300 nets)", "| layer | " + " | ".join(map(str, d["widths"])) + " | slope |", "|---|" + "---|" * (len(d["widths"]) + 1)]
    for l in range(1, 5):
        out.append(f"| {l} | " + " | ".join(f"{d['N_times_var'][f'layer{l}'][str(w)]['mean']:.2f}" for w in d["widths"]) + f" | {ms(d['slope'][f'layer{l}'], 3)} |")
d = load("e06_ntk_drift.json")
if d:
    W = d["widths"]; m = np.array([d["relative_change"][str(w)]["mean"] for w in W])
    out += ["## e06 NTK drift", "widths " + str(W), "mean " + str([round(x, 4) for x in m]), "local slopes " + str(np.round(np.diff(np.log(m)) / np.diff(np.log(W)), 3).tolist()), "fit slope " + ms(d["loglog_slope"], 3)]
d = load("e09_prediction_gap.json")
if d:
    out += ["## e09 single-network gap to NTK prediction", "| N | L | L/N | gap | diverged |", "|---|---|---|---|---|"]
    for k, v in d["cells"].items():
        if v["gap"]: out.append(f"| {k.split(',')[0][2:]} | {k.split(',')[1][2:]} | {v['lam']:.4f} | {ms(v['gap'], 3)} | {v['n_diverged']} |")
    c = d["cells"]; W = d["setup"]["widths"]; Ld = d["setup"]["depths"]
    fx = lambda L: np.polyfit(np.log(W), np.log([c[f"N={n},L={L}"]["gap"]["mean"] for n in W]), 1)[0]
    fl = lambda N: np.polyfit(np.log(Ld), np.log([c[f"N={N},L={l}"]["gap"]["mean"] for l in Ld]), 1)[0]
    out += ["slope d log gap / d log N at fixed L: " + str({L: round(fx(L), 3) for L in Ld}), "slope d log gap / d log L at fixed N: " + str({N: round(fl(N), 3) for N in W})]
d = load("e11_ensemble_bias.json")
if d:
    out += ["## e11 ensemble-mean bias (squared relative bias estimate, signed)", "| N | L | L/N | bias² | fluct | single |", "|---|---|---|---|---|---|"]
    for k, v in d["cells"].items():
        out.append(f"| {k.split(',')[0][2:]} | {k.split(',')[1][2:]} | {v['lam']:.4f} | {ms(v['bias2'], 3)} | {ms(v['fluct'], 3)} | {ms(v['single'], 3)} |")

d = load("e12_large_drift.json")
if d:
    W = d["widths"]; m = np.array([d["relative_change"][str(w)]["mean"] for w in W])
    out += ["## e12 NTK drift, %d training images" % d["n_train"], "widths " + str(W), "mean ± s.d. " + str([ms(d["relative_change"][str(w)], 3) for w in W]), "local slopes " + str(np.round(np.diff(np.log(m)) / np.diff(np.log(W)), 3).tolist()), "fit slope " + ms(d["loglog_slope"], 3)]
d = load("e13_large_gap.json")
if d:
    st = d["setup"]; out += ["## e13 prediction gap, %d training images; test sets: 200 held-out and %d (large)" % (st["n_train"], st["n_test_full"]), "| N | L | L/N | gap (200) | gap (large) | test error net | test error NTK | diverged |", "|---|---|---|---|---|---|---|---|"]
    for k, v in d["cells"].items():
        out.append(f"| {k.split(',')[0][2:]} | {k.split(',')[1][2:]} | {v['lam']:.4f} | {ms(v['gap_t200'], 3)} | {ms(v['gap_full'], 3)} | {ms(v['err_net_full'], 3)} | {ms(v['err_ker_full'], 3)} | {v['n_diverged']} |")
    c = d["cells"]; W = st["widths"]; Ld = st["depths"]
    fx = lambda L: np.polyfit(np.log(W), np.log([c[f"N={n},L={L}"]["gap_full"]["mean"] for n in W]), 1)[0]
    fl = lambda N: np.polyfit(np.log(Ld), np.log([c[f"N={N},L={l}"]["gap_full"]["mean"] for l in Ld]), 1)[0]
    out += ["slope d log gap / d log N at fixed L: " + str({L: round(float(fx(L)), 3) for L in Ld}), "slope d log gap / d log L at fixed N: " + str({N: round(float(fl(N)), 3) for N in W})]
d = load("e14_large_bias.json")
if d:
    out += ["## e14 ensemble-mean bias, %d training images (squared relative bias, signed)" % d["setup"]["n_train"], "| N | L | bias² (200) | bias² (large) | fluct | single |", "|---|---|---|---|---|---|"]
    for k, v in d["cells"].items():
        out.append(f"| {k.split(',')[0][2:]} | {k.split(',')[1][2:]} | {ms(v['bias2_t200'], 3)} | {ms(v['bias2_full'], 3)} | {ms(v['fluct_full'], 3)} | {ms(v['single_full'], 3)} |")
d = load("e10_seleznova_repro.json")
if d:
    out += ["## e10 Seleznova–Kutyniok reproduction (dispersion ratio)"]
    for M, v in d["ratio"].items():
        out.append(f"### M={M}"); out += ["| λ | σw² | total | W | b |", "|---|---|---|---|---|"]
        keys = sorted({(x["lam"], k.split(",")[1]) for k, x in v.items()})
        for lam, s in keys:
            row = {kind: next(x for k, x in v.items() if k.endswith(f"{s},{kind}") and abs(x["lam"] - lam) < 1e-12) for kind in ("total", "W", "b")}
            out.append(f"| {lam:.3f} | {s[4:]} | " + " | ".join(ms(row[k], 3) for k in ("total", "W", "b")) + " |")
d = load("e15_cifar_bench.json")
if d:
    out += ["## e15 reduced CIFAR-10 benchmark (%d train, %d test, %d seeds)" % (d["setup"]["n_train"], d["setup"]["n_test"], len(d["setup"]["seeds"])), "| quantity | mean ± s.d. |", "|---|---|"]
    for k, v in d["results"].items():
        if "[ridge]" in k: out.append(f"| {k} | values {v['values']} |")
        else: out.append(f"| {k} | {ms(v, 4)} |")
d = load("cifar_convergence_results.json")
if d:
    out += ["## CIFAR-10 convergence run (GPU; %d train, %d seeds, steps up to %d)" % (d["setup"]["n_train"], d["setup"]["seeds"], d["setup"]["steps_max"]), "| quantity | mean ± s.d. |", "|---|---|"]
    for k, v in d["results"].items():
        out.append(f"| {k} | values {v['values']} |" if "[ridge]" in k else f"| {k} | {ms(v, 4)} |")
(RES / f"summary{SUF}.md").write_text("\n".join(out) + "\n"); print("wrote", RES / f"summary{SUF}.md")
