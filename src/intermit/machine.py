"""A tiny abstract machine whose non-volatile memory persists across power loss.

State
  volatile : pc, four registers          (lost on power loss, restored from a checkpoint if one exists)
  non-volatile : variables 'sum' and 'i'  (persist, are modified in place)  <- source of WAR hazards
Program (sense + accumulate loop)::

    0 STI sum,0 ; 1 STI i,0 ; 2 TB 3
    3 LDN r0,i ; 4 JGE r0,N,12 ; 5 SENSE r1 ; 6 COMP ; 7 LDN r2,sum ; 8 ADD r2,r1
    9 STN sum,r2 ; 10 ADDI r0,1 ; 11 STN i,r0 ; 12 TB 3 ; 13 HALT   (jump targets fixed in build())

The read-modify-write on `sum` (ops 7..9) and on `i` (3..11) is the classic write-after-read hazard:
if power fails after op 9 and execution resumes from a checkpoint taken before op 7, the sample is added twice.
"""
from dataclasses import dataclass, field


def sensor(i):
    """Distinct power-of-two sample values: any duplicated or skipped sample changes the sum."""
    return 1 << i


def build(P):
    N = P.n_iter
    prog = [
        ("STI", "sum", 0),          # 0
        ("STI", "i", 0),            # 1
        ("TB", 3),                  # 2  task boundary, next task starts at 3
        ("LDN", 0, "i"),            # 3
        ("JGE", 0, N, 13),          # 4  -> HALT
        ("SENSE", 1, 0),            # 5  r1 = sensor(r0)
        ("COMP", P.comp_cycles),    # 6
        ("LDN", 2, "sum"),          # 7
        ("ADD", 2, 1),              # 8
        ("STN", "sum", 2),          # 9
        ("ADDI", 0, 1),             # 10
        ("STN", "i", 0),            # 11
        ("TB", 3),                  # 12
        ("HALT",),                  # 13
    ]
    return prog


def golden(P):
    return (1 << P.n_iter) - 1


def op_cost(op, P, atomic, dev=None):
    """(energy J, time s) of one op. Under the atomic (task) policy NV writes are buffered in RAM."""
    k = op[0]
    cyc = {"LDN": 3, "ADD": 1, "ADDI": 1, "JGE": 2, "HALT": 1}.get(k)
    e_extra = 0.0
    if k in ("STN", "STI"):
        cyc = 2 if atomic else 5
        e_extra = 0.0 if atomic else 2 * P.e_nvw
    elif k == "LDN":
        e_extra = 2 * P.e_nvr
    elif k == "SENSE":
        cyc = P.sense_cycles
    elif k == "COMP":
        cyc = op[1]
    elif k == "TB":
        if atomic:
            nbuf = len(dev.buf) if dev is not None else 2
            cyc = 20
            e_extra = (nbuf * 2 + 2) * P.e_nvw   # buffered words + task pointer
        else:
            cyc = 1
    return cyc * P.e_cycle + e_extra, cyc * P.t_cycle


def ckpt_cost(P):
    return (P.ckpt_fixed_cycles * P.e_cycle + P.ckpt_bytes * P.e_nvw,
            P.ckpt_fixed_cycles * P.t_cycle)


def boot_cost(P, policy_kind, has_ckpt):
    e = P.boot_cycles * P.e_cycle
    if policy_kind in ("periodic", "jit") and has_ckpt:
        e += P.ckpt_bytes * P.e_nvr
    return e, P.boot_cycles * P.t_cycle


@dataclass
class Device:
    P: object
    prog: list
    atomic: bool = False
    nv: dict = field(default_factory=lambda: {"sum": 0, "i": 0})
    buf: dict = field(default_factory=dict)
    task_ptr: int = 0
    ckpt: tuple = None            # (pc, regs) stored in NVM
    pc: int = 0
    regs: list = field(default_factory=lambda: [0, 0, 0, 0])
    halted: bool = False
    ops_since_ckpt: int = 0

    def read(self, var):
        if self.atomic and var in self.buf:
            return self.buf[var]
        return self.nv[var]

    def write(self, var, v):
        if self.atomic:
            self.buf[var] = v
        else:
            self.nv[var] = v

    def reboot(self, kind):
        """Power came back: volatile state is gone; restore according to the policy."""
        self.buf.clear()
        self.halted = False
        self.ops_since_ckpt = 0
        if kind == "atomic":
            self.pc, self.regs = self.task_ptr, [0, 0, 0, 0]
        elif kind in ("periodic", "jit") and self.ckpt is not None:
            self.pc, self.regs = self.ckpt[0], list(self.ckpt[1])
        else:  # no checkpoint: start over (NV memory is NOT cleared)
            self.pc, self.regs = 0, [0, 0, 0, 0]

    def take_checkpoint(self):
        self.ckpt = (self.pc, tuple(self.regs))
        self.ops_since_ckpt = 0

    def execute(self, op):
        """Apply the effect of the op at self.pc (called only if the op completes)."""
        k, r = op[0], self.regs
        nxt = self.pc + 1
        if k == "LDN":
            r[op[1]] = self.read(op[2])
        elif k == "STN":
            self.write(op[1], r[op[2]])
        elif k == "STI":
            self.write(op[1], op[2])
        elif k == "ADD":
            r[op[1]] += r[op[2]]
        elif k == "ADDI":
            r[op[1]] += op[2]
        elif k == "SENSE":
            r[op[1]] = sensor(r[op[2]])
        elif k == "COMP":
            pass
        elif k == "JGE":
            if r[op[1]] >= op[2]:
                nxt = op[3]
        elif k == "TB":
            if self.atomic:
                self.nv.update(self.buf)
                self.buf.clear()
                self.task_ptr = op[1]
            nxt = op[1]
        elif k == "HALT":
            self.halted = True
            nxt = self.pc
        self.pc = nxt
        self.ops_since_ckpt += 1

    def result_ok(self, P):
        return self.halted and self.nv["sum"] == golden(P) and self.nv["i"] == P.n_iter
