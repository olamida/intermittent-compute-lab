"""Energy-driven and fault-injection runners for the same device model."""
import math
import numpy as np
from .machine import Device, build, op_cost, ckpt_cost, boot_cost, golden


def _dev(P, policy):
    return Device(P, build(P), atomic=(policy.kind == "atomic"))


def run(P, policy, trace, seed=0, T=None, max_boots=4000, record=False):
    """Run the job on a capacitor charged by `trace`. Returns a stats dict."""
    T = trace.T if T is None else min(T, trace.T)
    dev = _dev(P, policy)
    rng = np.random.default_rng(seed + 12345)
    E = 0.0
    t = 0.0
    S = dict(harvested=0.0, overflow=0.0, op=0.0, ckpt=0.0, restore=0.0, poll=0.0, lost=0.0,
             boots=0, ckpts=0, torn=0, brownouts=0)
    log = []

    def act(e, dt, kind):
        nonlocal E, t
        h = trace.cum_at(t + dt) - trace.cum_at(t)
        En = E + h - e
        S["harvested"] += h
        if En < P.e_off:
            S["lost"] += max(E + h - P.e_off, 0.0)
            S["brownouts"] += 1
            E = P.e_off
            t += dt
            return False
        S[kind] += e
        if En > P.e_max:
            S["overflow"] += En - P.e_max
            En = P.e_max
        E = En
        t += dt
        if record:
            log.append((t, E, kind))
        return True

    done = False
    while not done:
        # ---- off: charge to the turn-on threshold
        need = P.e_on - E
        tn = trace.time_to(t, need)
        if tn is None or tn > T:
            break
        if need > 0:
            S["harvested"] += need
            E = P.e_on
        t = tn
        S["boots"] += 1
        if S["boots"] > max_boots:
            break
        if record:
            log.append((t, E, "boot"))
        dev.reboot(policy.kind)
        be, bt = boot_cost(P, policy.kind, dev.ckpt is not None)
        if not act(be, bt, "restore"):
            continue
        # ---- on
        while True:
            if dev.halted:
                done = True
                break
            if t > T:
                break
            op = dev.prog[dev.pc]
            if policy.kind == "periodic" and dev.ops_since_ckpt >= policy.k:
                ce, cdt = ckpt_cost(P)
                if not act(ce, cdt, "ckpt"):
                    S["torn"] += 1
                    break
                dev.take_checkpoint()
                S["ckpts"] += 1
                continue
            e, dt = op_cost(op, P, dev.atomic, dev)
            if policy.kind == "jit":
                vt = math.sqrt(2 * E / P.C)
                vm = vt + (rng.normal(0, policy.sigma_v) if policy.sigma_v else 0.0)
                Em = 0.5 * P.C * vm * vm
                ce, cdt = ckpt_cost(P)
                if Em - P.e_off - e - P.e_poll < ce + policy.margin_j:
                    if not act(ce, cdt, "ckpt"):
                        S["torn"] += 1
                        break
                    dev.take_checkpoint()
                    S["ckpts"] += 1
                    break                     # hibernate until recharged
                e += P.e_poll
                S["poll"] += P.e_poll
                e_poll = P.e_poll
            if not act(e, dt, "op"):
                break
            if policy.kind == "jit":
                S["op"] -= P.e_poll           # keep polling energy separate from op energy
            dev.execute(op)
    S.update(time=t, completed=bool(dev.halted), correct=bool(dev.result_ok(P)),
             E_final=E, nv_sum=dev.nv["sum"], nv_i=dev.nv["i"], log=log)
    return S


def run_inject(P, policy, fail_at=(), max_actions=200000):
    """Infinite energy; power is cut *before* the listed (0-based) action numbers.
    Actions are ops and checkpoints, counted across reboots. JIT is not supported here."""
    assert policy.kind != "jit"
    dev = _dev(P, policy)
    fail_at = set(fail_at)
    n = 0
    energy = 0.0
    boots = 0
    while n < max_actions and not dev.halted:
        dev.reboot(policy.kind)
        boots += 1
        energy += boot_cost(P, policy.kind, dev.ckpt is not None)[0]
        while not dev.halted and n < max_actions:
            op = dev.prog[dev.pc]
            if policy.kind == "periodic" and dev.ops_since_ckpt >= policy.k:
                a, kind = n, "ckpt"
                n += 1
                if a in fail_at:
                    break
                energy += ckpt_cost(P)[0]
                dev.take_checkpoint()
                continue
            a = n
            n += 1
            if a in fail_at:
                break
            energy += op_cost(op, P, dev.atomic, dev)[0]
            dev.execute(op)
    return dict(completed=bool(dev.halted), correct=bool(dev.result_ok(P)), actions=n,
                energy=energy, boots=boots, nv_sum=dev.nv["sum"], nv_i=dev.nv["i"])


def failure_free(P, policy):
    return run_inject(P, policy, ())


# ------------------------------------------------------------------ analytic progress bounds
def required_energy(P, policy):
    """Smallest energy that must fit in one charge (above the brown-out level) for guaranteed progress."""
    dev = _dev(P, policy)
    seq = []                                   # energies of the failure-free action sequence
    kind = policy.kind
    be = boot_cost(P, kind, True)[0]
    while not dev.halted:
        op = dev.prog[dev.pc]
        if kind == "periodic" and dev.ops_since_ckpt >= policy.k:
            seq.append(("ckpt", ckpt_cost(P)[0]))
            dev.take_checkpoint()
            continue
        seq.append((op[0], op_cost(op, P, dev.atomic, dev)[0]))
        dev.execute(op)
    ops = [e for _, e in seq]
    if kind == "none":
        return be + sum(ops)
    if kind == "jit":
        return be + max(ops) + P.e_poll + ckpt_cost(P)[0] + policy.margin_j
    if kind == "atomic":
        best, cur = 0.0, 0.0
        for name, e in seq:
            cur += e
            if name == "TB":
                best, cur = max(best, cur), 0.0
        return be + max(best, cur)
    # periodic: worst window between two checkpoints = k ops + the checkpoint itself
    best = 0.0
    e_list = [e for name, e in seq if name != "ckpt"]
    for s in range(0, len(e_list)):
        best = max(best, sum(e_list[s:s + policy.k]))
    return be + best + ckpt_cost(P)[0]


def c_min(P, policy):
    return 2 * required_energy(P, policy) / (P.von ** 2 - P.voff ** 2)
