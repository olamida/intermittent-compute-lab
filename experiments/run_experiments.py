"""All experiments. Deterministic (seeded). Usage: python experiments/run_experiments.py"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataclasses import replace
from intermit.params import Params
from intermit import policies as pol, harvest as hv, runner as rn

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
P0 = Params()
SEEDS = range(5)
POLS = [pol.NONE, pol.periodic(4), pol.periodic(16), pol.jit(), pol.ATOMIC]


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows")


def trace(kind, w, seed, T=120.0):
    return (hv.solar if kind == "solar" else hv.rf)(w, T=T, seed=seed)


def e1_capacitor():
    rows = []
    Cs = np.geomspace(10e-6, 1000e-6, 13)
    for kind in ("solar", "rf"):
        for C in Cs:
            P = replace(P0, C=float(C))
            for p in POLS:
                for s in SEEDS:
                    r = rn.run(P, p, trace(kind, 150e-6, s), seed=s)
                    rows.append(dict(trace=kind, policy=p.label, C_uF=round(C * 1e6, 2), seed=s,
                                     completed=int(r["completed"]), correct=int(r["correct"]),
                                     time_s=round(r["time"], 3), boots=r["boots"], torn=r["torn"]))
    write("e1_capacitor.csv", rows)


def e2_energy():
    rows = []
    P = replace(P0, C=47e-6)
    for p in POLS:
        base = None if p.kind == "jit" else rn.failure_free(P, p)["energy"]
        for s in SEEDS:
            r = rn.run(P, p, hv.solar(200e-6, seed=s), seed=s)
            used = r["op"] + r["ckpt"] + r["restore"] + r["poll"]
            rows.append(dict(policy=p.label, seed=s, completed=int(r["completed"]), correct=int(r["correct"]),
                             op_uJ=round(r["op"] * 1e6, 2), ckpt_uJ=round(r["ckpt"] * 1e6, 2),
                             restore_uJ=round(r["restore"] * 1e6, 2), poll_uJ=round(r["poll"] * 1e6, 2),
                             used_uJ=round(used * 1e6, 2), failure_free_uJ=("" if base is None else round(base * 1e6, 2)),
                             boots=r["boots"], time_s=round(r["time"], 3)))
    write("e2_energy.csv", rows)


def e3_inject():
    rows = []
    specs = [pol.NONE] + [pol.periodic(k) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24)] + [pol.ATOMIC]
    for p in specs:
        n = rn.failure_free(P0, p)["actions"]
        bad = 0
        for a in range(n):
            o = rn.run_inject(P0, p, (a,))
            bad += not o["correct"]
        rows.append(dict(policy=p.label, actions=n, single_fault_points=n, wrong_result=bad,
                         wrong_fraction=round(bad / n, 4)))
    write("e3_inject.csv", rows)
    # the same single faults, every pair of nearby faults for the correct designs (double faults)
    rows = []
    for p in (pol.periodic(1), pol.ATOMIC):
        n = rn.failure_free(P0, p)["actions"]
        bad = tot = 0
        for a in range(0, n, 3):
            for b in range(a, a + 40, 5):
                o = rn.run_inject(P0, p, (a, b))
                tot += 1
                bad += not o["correct"]
        rows.append(dict(policy=p.label, double_fault_cases=tot, wrong_result=bad))
    write("e3b_double.csv", rows)


def e3c_corrupt_energy():
    rows = []
    Cs = [10e-6, 15e-6, 22e-6, 33e-6, 47e-6, 68e-6]
    for p in (pol.periodic(4), pol.periodic(16), pol.NONE, pol.ATOMIC, pol.jit()):
        for C in Cs:
            P = replace(P0, C=C)
            done = wrong = 0
            for s in range(20):
                r = rn.run(P, p, hv.solar(100e-6, seed=s), seed=s)
                done += r["completed"]
                wrong += r["completed"] and not r["correct"]
            rows.append(dict(policy=p.label, C_uF=round(C * 1e6, 1), runs=20, completed=done, completed_but_wrong=wrong))
    write("e3c_energy_corruption.csv", rows)


def e4_harvest():
    rows = []
    P = replace(P0, C=100e-6)
    for kind in ("solar", "rf"):
        for w in (30e-6, 50e-6, 100e-6, 200e-6, 400e-6, 800e-6):
            for p in POLS:
                ts, ok = [], 0
                for s in SEEDS:
                    r = rn.run(P, p, trace(kind, w, s, T=240.0), seed=s)
                    ok += r["correct"]
                    if r["correct"]:
                        ts.append(r["time"])
                rows.append(dict(trace=kind, mean_uW=int(w * 1e6), policy=p.label, runs=len(SEEDS), correct=ok,
                                 median_time_s=(round(float(np.median(ts)), 3) if ts else "")))
    write("e4_harvest.csv", rows)


def e5_cmin():
    rows = []
    specs = [pol.NONE, pol.periodic(1), pol.periodic(4), pol.periodic(16), pol.jit(), pol.ATOMIC]
    grid = np.geomspace(4e-6, 400e-6, 140)
    for p in specs:
        pred = rn.c_min(P0, p)
        emp = None
        for C in grid:
            P = replace(P0, C=float(C))
            r = rn.run(P, p, hv.constant(20e-6, T=900.0), T=900.0)
            if r["correct"]:
                emp = float(C)
                break
        rows.append(dict(policy=p.label, predicted_Cmin_uF=round(pred * 1e6, 2),
                         empirical_Cmin_uF=("" if emp is None else round(emp * 1e6, 2))))
    write("e5_cmin.csv", rows)


def e6_jit_noise():
    rows = []
    P = replace(P0, C=22e-6)
    for margin in (0.0, 2e-6, 6e-6):
        for sig in (0.0, 0.02, 0.05, 0.1, 0.2):
            ok = done = torn = 0
            for s in range(30):
                r = rn.run(P, pol.jit(margin, sig), hv.solar(100e-6, seed=s), seed=s)
                ok += r["correct"]
                done += r["completed"]
                torn += r["torn"]
            rows.append(dict(margin_uJ=margin * 1e6, sigma_V=sig, runs=30, completed=done, correct=ok, torn_checkpoints=torn))
    write("e6_jit_noise.csv", rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (e1_capacitor, e2_energy, e3_inject, e3c_corrupt_energy, e4_harvest, e5_cmin, e6_jit_noise):
        f()
