"""Synthetic harvested-power traces (1 ms resolution) with exact energy integration."""
import numpy as np

DT = 1e-3


class Trace:
    def __init__(self, p, name=""):
        self.p = np.asarray(p, float)
        self.name = name
        self.cum = np.concatenate([[0.0], np.cumsum(self.p) * DT])   # J, cum[k] = energy up to k*DT
        self.T = len(self.p) * DT

    def cum_at(self, t):
        x = t / DT
        k = int(x)
        n = len(self.cum) - 1
        if k >= n:
            return float(self.cum[n])
        return float(self.cum[k] + (self.cum[k + 1] - self.cum[k]) * (x - k))

    def time_to(self, t, need):
        """Earliest time >= t at which `need` joules have been harvested since t (None if never)."""
        if need <= 0:
            return t
        target = self.cum_at(t) + need
        if target > self.cum[-1]:
            return None
        i = int(np.searchsorted(self.cum, target, side="left"))
        i = max(i, 1)
        lo, hi = self.cum[i - 1], self.cum[i]
        frac = 0.0 if hi == lo else (target - lo) / (hi - lo)
        return max(t, (i - 1 + frac) * DT)

    @property
    def mean_power(self):
        return float(self.p.mean())


def _markov(rng, n, dwell_a, dwell_b, level_a, level_b):
    out = np.empty(n)
    i, state = 0, int(rng.integers(2))
    while i < n:
        d = max(1, int(rng.exponential((dwell_a, dwell_b)[state]) / DT))
        out[i:i + d] = (level_a, level_b)[state]
        i += d
        state ^= 1
    return out


def solar(mean_w, T=120.0, seed=0):
    """Sunlight with passing clouds: clear ~0.4 s, cloud ~0.25 s at 8% of clear power, mild flicker."""
    rng = np.random.default_rng(seed)
    n = int(T / DT)
    raw = _markov(rng, n, 0.4, 0.25, 1.0, 0.08) * (1 + 0.05 * rng.standard_normal(n))
    raw = np.clip(raw, 0, None)
    return Trace(raw * mean_w / raw.mean(), f"solar-{mean_w * 1e6:.0f}uW")


def rf(mean_w, T=120.0, seed=0):
    """Bursty RF: ~30 ms bursts separated by ~300 ms of (almost) nothing."""
    rng = np.random.default_rng(seed)
    n = int(T / DT)
    raw = _markov(rng, n, 0.3, 0.03, 0.02, 1.0)
    return Trace(raw * mean_w / raw.mean(), f"rf-{mean_w * 1e6:.0f}uW")


def constant(w, T=120.0):
    return Trace(np.full(int(T / DT), w), f"const-{w * 1e6:.0f}uW")
