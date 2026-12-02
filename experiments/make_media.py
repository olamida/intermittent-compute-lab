"""Infographic + animation for intermittent-compute-lab. Animation replays two real seeded runs (solar 200 uW, 33 uF, seed 1) from the repo's own simulator."""
import os, sys, csv
import numpy as np
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
from media_kit import *
from intermit.params import Params
from intermit import policies as pol, harvest as hv, runner as rn
FIG = os.path.join(HERE, "..", "figures"); RES = os.path.join(HERE, "..", "results")
rd = lambda n: list(csv.DictReader(open(os.path.join(RES, n))))


def info():
    inj = {r["policy"]: r for r in rd("e3_inject.csv")}; dbl = {r["policy"]: r for r in rd("e3b_double.csv")}; e3c = rd("e3c_energy_corruption.csv")
    k16 = [r for r in e3c if r["policy"] == "periodic k=16"]; comp = sum(int(r["completed"]) for r in k16); wrong = sum(int(r["completed_but_wrong"]) for r in k16)
    cm = {r["policy"]: r for r in rd("e5_cmin.csv")}
    ta = dbl["task-atomic"]
    infographic(os.path.join(FIG, "infographic.png"), kicker="intermittent-compute-lab  |  batteryless IoT",
        title="A sensor powered by a sunbeam dies and reboots dozens of times per job. Will it still add up correctly?",
        story="Imagine doing a sum on a whiteboard while someone keeps switching the lights off and wiping half of it. If you jot down your progress too rarely, you redo work forever; if you save at the wrong moment, "
              "you can add the same number twice and still announce an answer. This lab simulates that for energy-harvesting chips and compares four ways to save progress.",
        steps=[("Charge a tiny capacitor", "Solar or radio energy arrives in bursts. The node boots at 3.0 V and browns out at 1.8 V."),
               ("Save progress four ways", "Never, every k operations, just-in-time before brown-out, or as small atomic tasks that commit once."),
               ("Check the answer", "Samples are distinct powers of two, so any double-counted or skipped one changes the sum and is caught.")],
        stats=[(f"{wrong} of {comp}", "runs with a periodic k=16 checkpoint that finished and still gave the wrong sum, across 22, 33 and 47 uF"),
               (f"0 of {ta['double_fault_cases']}", "wrong results for task-atomic execution across every double power-failure tested"),
               (f"{float(cm['task-atomic']['empirical_Cmin_uF']):.1f} uF", f"smallest capacitor that lets task-atomic finish (analytic estimate {float(cm['task-atomic']['predicted_Cmin_uF']):.1f} uF)")],
        caveat="An abstract machine with one tiny program and two non-volatile variables, illustrative energy values and synthetic harvest traces. Hazard rates apply to this program only. It shows why correctness and progress are separate, not how a real MSP430 behaves.",
        accent="amber", repo="github.com/olamida/intermittent-compute-lab")


def anim():
    P = replace(Params(), C=33e-6); tr = hv.solar(200e-6, T=120, seed=1)
    runs = []
    for p, nm, c in ((pol.periodic(16), "Periodic checkpoint every 16 ops", ACC["coral"]), (pol.ATOMIC, "Task-atomic execution", ACC["teal"])):
        r = rn.run(P, p, tr, seed=1, record=True); log = np.array([(t, e) for t, e, _ in r["log"]]); kinds = [k for _, _, k in r["log"]]
        runs.append((nm, c, r, log, kinds))
    T = max(r["time"] for _, _, r, _, _ in runs) * 1.02; v = lambda e: np.sqrt(2 * np.maximum(e, 0) / P.C)
    fig, _, _ = stage(10.4, 5.6, "Same sunlight, same capacitor, two ways to save progress", "Replay of the repo's simulator: solar 200 uW mean, 33 uF, seed 1. Voltage sawtooth = charge, work, brown-out.")
    axs = [fig.add_axes([0.07, 0.55, 0.58, 0.22]), fig.add_axes([0.07, 0.17, 0.58, 0.22])]; lines = []
    for ax, (nm, c, r, log, kinds) in zip(axs, runs):
        ax.set_xlim(0, T); ax.set_ylim(0, 3.9); ax.set_ylabel("volts"); ax.axhline(P.von, color="#cbbfae", lw=0.8, ls="--"); ax.axhline(P.voff, color="#cbbfae", lw=0.8, ls="--"); ax.set_title(nm, loc="left", fontsize=10.5, color=c, fontweight="bold")
        (l,) = ax.plot([], [], color=c, lw=1.4); lines.append(l)
    axs[1].set_xlabel("time [s]")
    side = fig.add_axes([0.69, 0.17, 0.28, 0.60]); side.axis("off"); side.set_xlim(0, 1); side.set_ylim(0, 1); cards = []
    for k, (nm, c, r, log, kinds) in enumerate(runs):
        y = 0.52 - k * 0.52
        side.add_patch(FancyBboxPatch((0, y), 1, 0.46, boxstyle="round,pad=0,rounding_size=0.03", fc="white", ec=LINE)); side.add_patch(Rectangle((0, y), 0.03, 0.46, fc=c, ec="none"))
        side.text(0.08, y + 0.38, "boots", fontsize=9, color=MUTED, va="center"); cards.append((side.text(0.92, y + 0.38, "", ha="right", fontsize=12, fontweight="bold", va="center"), side.text(0.08, y + 0.17, "", fontsize=11.5, fontweight="bold", va="center", color=c)))
    ct = caption(fig, ""); n = 90
    def upd(i):
        t = min(i / 70, 1.0) * T
        for j, (nm, c, r, log, kinds) in enumerate(runs):
            m = log[:, 0] <= t; lines[j].set_data(log[m, 0], v(log[m, 1]))
            nb = sum(1 for k, mm in zip(kinds, m) if mm and k == "boot"); cards[j][0].set_text(str(nb)); done = t >= r["time"]
            cards[j][1].set_text(("RESULT CORRECT" if r["correct"] else "WRONG SUM") if done else "working...")
        ct.set_text("Both finish. Only one adds up correctly: re-running part of a task after a reboot can add a sample twice.")
    print("gif", render_gif(fig, upd, n, os.path.join(FIG, "anim_checkpoint.gif"), fps=14, colors=64, hold_last=20))
if __name__ == "__main__": info(); anim()
