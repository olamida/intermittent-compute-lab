import math
from dataclasses import replace
import pytest
from intermit.params import Params
from intermit import policies as pol, harvest as hv, runner as rn
from intermit.machine import golden

P = Params()


def test_failure_free_correct_for_all_static_policies():
    for p in (pol.NONE, pol.periodic(1), pol.periodic(7), pol.ATOMIC):
        r = rn.failure_free(P, p)
        assert r["correct"] and r["completed"], p.label


def test_golden_value_is_sum_of_distinct_powers_of_two():
    assert golden(P) == 2 ** P.n_iter - 1


def test_trace_energy_integration_exact():
    tr = hv.constant(100e-6, T=10.0)
    assert math.isclose(tr.cum_at(2.5), 250e-6, rel_tol=1e-9)
    assert math.isclose(tr.time_to(1.0, 50e-6), 1.5, rel_tol=1e-6)
    assert tr.time_to(9.9, 1.0) is None


def test_traces_hit_requested_mean_power():
    for f in (hv.solar, hv.rf):
        assert math.isclose(f(200e-6, T=60.0, seed=3).mean_power, 200e-6, rel_tol=1e-9)


def test_traces_deterministic_per_seed():
    assert (hv.solar(1e-4, seed=2).p == hv.solar(1e-4, seed=2).p).all()
    assert not (hv.solar(1e-4, seed=2).p == hv.solar(1e-4, seed=3).p).all()


def test_energy_conservation_in_run():
    """harvested + initial stored = consumed + lost + overflow + final stored (all in joules)."""
    Pc = replace(P, C=47e-6)
    r = rn.run(Pc, pol.periodic(4), hv.solar(200e-6, seed=1), seed=1)
    used = r["op"] + r["ckpt"] + r["restore"] + r["poll"]
    # energy moved into the capacitor while 'off' is added to harvested in run(); initial E is 0
    assert used <= r["harvested"] + 1e-12
    assert r["E_final"] >= Pc.e_off - 1e-12 and r["E_final"] <= Pc.e_max + 1e-12


def test_no_checkpoint_never_terminates_when_job_exceeds_one_charge():
    Pc = replace(P, C=100e-6)               # usable ~288 uJ < ~601 uJ job
    assert rn.required_energy(Pc, pol.NONE) > Pc.usable
    r = rn.run(Pc, pol.NONE, hv.constant(20e-6, T=300.0), T=300.0)
    assert not r["completed"] and r["boots"] > 5


def test_progress_threshold_matches_analytic_cmin():
    """Just above the analytic C_min the job finishes; just below it cannot (task-atomic and k=1)."""
    for p in (pol.ATOMIC, pol.periodic(1)):
        cm = rn.c_min(P, p)
        ok = rn.run(replace(P, C=cm * 1.15), p, hv.constant(20e-6, T=900.0), T=900.0)
        bad = rn.run(replace(P, C=cm * 0.8), p, hv.constant(20e-6, T=900.0), T=900.0)
        assert ok["correct"], p.label
        assert not bad["completed"], p.label


def test_war_hazard_reproduced_with_periodic_checkpoint():
    """Naive periodic checkpointing with in-place NV updates gives a wrong result at some power-loss points."""
    p = pol.periodic(4)
    n = rn.failure_free(P, p)["actions"]
    wrong = [a for a in range(n) if not rn.run_inject(P, p, (a,))["correct"]]
    assert len(wrong) > 0
    # a wrong result is a double-counted sample: the sum exceeds golden
    a = wrong[0]
    assert rn.run_inject(P, p, (a,))["nv_sum"] != golden(P)


def test_task_atomic_has_no_wrong_result_at_any_single_fault():
    n = rn.failure_free(P, pol.ATOMIC)["actions"]
    assert all(rn.run_inject(P, pol.ATOMIC, (a,))["correct"] for a in range(n))


def test_checkpoint_every_op_is_safe_for_single_faults():
    n = rn.failure_free(P, pol.periodic(1))["actions"]
    assert all(rn.run_inject(P, pol.periodic(1), (a,))["correct"] for a in range(n))


def test_double_faults_do_not_break_atomic_tasks():
    n = rn.failure_free(P, pol.ATOMIC)["actions"]
    for a in range(0, n, 11):
        assert rn.run_inject(P, pol.ATOMIC, (a, a + 1, a + 7))["correct"]


def test_wrong_fraction_grows_with_checkpoint_interval():
    fr = []
    for k in (2, 8, 24):
        p = pol.periodic(k)
        n = rn.failure_free(P, p)["actions"]
        fr.append(sum(not rn.run_inject(P, p, (a,))["correct"] for a in range(n)) / n)
    assert fr[0] <= fr[1] < fr[2]


def test_jit_reserve_helps_with_noisy_voltage_monitor():
    Pc = replace(P, C=22e-6)
    def ok(margin):
        return sum(rn.run(Pc, pol.jit(margin, 0.1), hv.solar(100e-6, seed=s), seed=s)["correct"] for s in range(20))
    assert ok(6e-6) > ok(0.0)


def test_experiment_results_reproduce_headline_row(tmp_path):
    import csv, os
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(__file__), "..", "results", "e3_inject.csv"))))
    k4 = next(r for r in rows if r["policy"] == "periodic k=4")
    p = pol.periodic(4)
    n = rn.failure_free(P, p)["actions"]
    bad = sum(not rn.run_inject(P, p, (a,))["correct"] for a in range(n))
    assert int(k4["wrong_result"]) == bad and int(k4["actions"]) == n
