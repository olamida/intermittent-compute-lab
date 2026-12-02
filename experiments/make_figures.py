import csv, os, sys, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataclasses import replace
from intermit.params import Params
from intermit import policies as pol, harvest as hv, runner as rn

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 100})
COL = {"no checkpoint": "#8c8c8c", "periodic k=4": "#d95f02", "periodic k=16": "#e6ab02",
       "just-in-time": "#1b9e77", "task-atomic": "#386cb0"}
MK = {"no checkpoint": "o", "periodic k=4": "s", "periodic k=16": "^", "just-in-time": "D", "task-atomic": "v"}


def rd(n):
    return list(csv.DictReader(open(os.path.join(R, n))))


def fig_hero():
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    # (a) correct-completion vs capacitor, solar
    agg = collections.defaultdict(lambda: [0, 0])
    for r in rd("e1_capacitor.csv"):
        if r["trace"] == "solar":
            k = (r["policy"], float(r["C_uF"]))
            agg[k][0] += int(r["correct"]); agg[k][1] += 1
    for p in COL:
        xs = sorted(c for (q, c) in agg if q == p)
        ms = {"no checkpoint": 9, "periodic k=4": 7, "periodic k=16": 5, "just-in-time": 8, "task-atomic": 4}[p]
        ax[0].plot(xs, [agg[(p, c)][0] / agg[(p, c)][1] for c in xs], marker=MK[p], color=COL[p], label=p, ms=ms, lw=1.4, alpha=.85, mfc="none" if p in ("just-in-time", "no checkpoint") else COL[p])
    ax[0].set_xscale("log"); ax[0].set_ylim(-.05, 1.08)
    ax[0].set_xlabel("capacitor (uF)"); ax[0].set_ylabel("fraction of runs finishing with the correct result")
    ax[0].set_title("(a) Reliable completion vs capacitor size", loc="left", fontsize=10.5)
    ax[0].legend(loc="lower right", fontsize=8, frameon=True)
    # (b) wrong fraction vs k
    rows = rd("e3_inject.csv")
    per = [(int(r["policy"].split("=")[1]), float(r["wrong_fraction"]) * 100) for r in rows if r["policy"].startswith("periodic")]
    ax[1].plot([k for k, _ in per], [w for _, w in per], "s-", color=COL["periodic k=4"], label="periodic checkpoint every k ops")
    ax[1].axhline(0, color=COL["task-atomic"], lw=2, label="task-atomic (0 wrong)")
    ax[1].set_xlabel("checkpoint interval k (ops)"); ax[1].set_ylabel("power-loss points giving a wrong result (%)")
    ax[1].set_title("(b) Naive checkpointing corrupts state", loc="left", fontsize=10.5)
    ax[1].legend(loc="center right", fontsize=8)
    # (c) cmin predicted vs empirical
    c = rd("e5_cmin.csv")
    x = np.arange(len(c)); w = .38
    ax[2].bar(x - w / 2, [float(r["predicted_Cmin_uF"]) for r in c], w, color="#386cb0", label="predicted (analytic)")
    ax[2].bar(x + w / 2, [float(r["empirical_Cmin_uF"]) for r in c], w, color="#7fc97f", label="empirical (simulated)")
    ax[2].set_yscale("log"); ax[2].set_ylim(3, 400); ax[2].set_xticks(x)
    ax[2].set_xticklabels([r["policy"].replace("no checkpoint", "none").replace("periodic ", "per. ").replace("just-in-time", "JIT").replace("task-atomic", "atomic") for r in c], rotation=30, ha="right")
    ax[2].set_ylabel("minimum capacitor for progress (uF)")
    ax[2].set_title("(c) Smallest capacitor that can finish", loc="left", fontsize=10.5)
    ax[2].legend(loc="upper right", fontsize=8)
    fig.suptitle("Intermittent computing: checkpoint policy decides whether a batteryless node finishes, and whether the result is right", fontsize=12)
    fig.savefig(os.path.join(F, "fig_hero.png"), dpi=170); plt.close(fig)


def fig_energy():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    rows = rd("e2_energy.csv")
    pols = [p for p in COL if p != "no checkpoint"]
    parts = [("op_uJ", "useful ops", "#386cb0"), ("ckpt_uJ", "checkpoints", "#d95f02"),
             ("restore_uJ", "restore", "#7570b3"), ("poll_uJ", "voltage polling", "#1b9e77")]
    bottom = np.zeros(len(pols))
    for key, lab, col in parts:
        v = np.array([np.mean([float(r[key]) for r in rows if r["policy"] == p]) for p in pols])
        ax[0].bar(pols, v, bottom=bottom, color=col, label=lab); bottom += v
    ff = float(rows[0]["failure_free_uJ"]) if rows[0]["failure_free_uJ"] else 0
    ax[0].axhline(rn.failure_free(Params(), pol.NONE)["energy"] * 1e6, color="k", ls="--", lw=1, label="failure-free run, no checkpoint")
    ax[0].set_ylabel("energy used to finish the job (uJ)"); ax[0].set_ylim(0, bottom.max() * 1.18)
    ax[0].set_title("(a) Where the energy goes (47 uF, solar 200 uW mean, 5 seeds)", loc="left", fontsize=10.5)
    ax[0].legend(loc="upper left", fontsize=8, ncol=2)
    ax[0].tick_params(axis="x", rotation=15)
    j = rd("e6_jit_noise.csv")
    for m, col in zip((0.0, 2.0, 6.0), ("#d95f02", "#386cb0", "#1b9e77")):
        s = [r for r in j if float(r["margin_uJ"]) == m]
        ax[1].plot([float(r["sigma_V"]) for r in s], [int(r["correct"]) / int(r["runs"]) for r in s], "o-", color=col, label=f"reserve {m:g} uJ")
    ax[1].set_xlabel("voltage-monitor noise sigma (V)"); ax[1].set_ylabel("fraction of runs correct")
    ax[1].set_ylim(0, 1.05); ax[1].set_title("(b) Just-in-time needs a reserve for sensor error (22 uF)", loc="left", fontsize=10.5)
    ax[1].legend(loc="lower left", fontsize=8)
    fig.savefig(os.path.join(F, "fig_energy.png"), dpi=170); plt.close(fig)


def fig_trace():
    P = replace(Params(), C=47e-6)
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True, constrained_layout=True)
    for a, p in zip(ax, (pol.periodic(4), pol.ATOMIC)):
        tr = hv.solar(200e-6, seed=0)
        r = rn.run(P, p, tr, seed=0, record=True)
        t = [x[0] for x in r["log"]]; v = [np.sqrt(2 * x[1] / P.C) for x in r["log"]]
        a.plot(t, v, lw=.8, color="#386cb0")
        a.axhline(P.von, color="#1b9e77", ls="--", lw=1); a.axhline(P.voff, color="#d95f02", ls="--", lw=1)
        a.text(t[-1], P.von + .04, "turn-on", ha="right", fontsize=8, color="#1b9e77")
        a.text(t[-1], P.voff - .16, "brown-out", ha="right", fontsize=8, color="#d95f02")
        a.set_ylim(1.4, 3.8); a.set_ylabel("capacitor (V)")
        a.set_title(f"{p.label}: {r['boots']} boots, final result {'CORRECT' if r['correct'] else 'WRONG'} "
                    f"(sum {r['nv_sum']} vs {(1 << P.n_iter) - 1})", loc="left", fontsize=10)
    ax[1].set_xlabel("time (s)")
    fig.savefig(os.path.join(F, "fig_trace.png"), dpi=170); plt.close(fig)


if __name__ == "__main__":
    fig_hero(); fig_energy(); fig_trace()
