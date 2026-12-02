from dataclasses import dataclass


@dataclass(frozen=True)
class Policy:
    kind: str                 # none | periodic | jit | atomic
    k: int = 0                # periodic: checkpoint every k ops
    margin_j: float = 0.0     # jit: extra reserve above the checkpoint cost (J)
    sigma_v: float = 0.0      # jit: voltage-monitor noise (V, 1 sigma)

    @property
    def label(self):
        if self.kind == "periodic":
            return f"periodic k={self.k}"
        if self.kind == "jit":
            return "just-in-time"
        return {"none": "no checkpoint", "atomic": "task-atomic"}[self.kind]


NONE = Policy("none")
ATOMIC = Policy("atomic")


def periodic(k):
    return Policy("periodic", k=k)


def jit(margin_j=2e-6, sigma_v=0.0):
    return Policy("jit", margin_j=margin_j, sigma_v=sigma_v)
