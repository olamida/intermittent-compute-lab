"""Illustrative parameters (not a specific MCU or harvester datasheet)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    # storage capacitor and voltage thresholds
    C: float = 100e-6          # F
    von: float = 3.0           # V, device boots when the capacitor reaches this
    voff: float = 1.8          # V, brown-out threshold
    vmax: float = 3.6          # V, clamp (shunt regulator); energy above is lost
    # compute
    e_cycle: float = 1e-9      # J per active cycle (1 mW at 1 MHz)
    t_cycle: float = 1e-6      # s per cycle
    # non-volatile memory (FRAM-like)
    e_nvw: float = 8e-9        # J per byte written
    e_nvr: float = 1e-9        # J per byte read
    # job
    n_iter: int = 24           # samples to sense and accumulate
    sense_cycles: int = 15000  # ~15 uJ per sample
    comp_cycles: int = 10000   # ~10 uJ of processing per sample
    # checkpointing
    ckpt_bytes: int = 256      # registers + pc + live RAM saved per checkpoint
    ckpt_fixed_cycles: int = 200
    boot_cycles: int = 100
    e_poll: float = 20e-9      # J per voltage-monitor poll (JIT policy)

    def E(self, v):
        return 0.5 * self.C * v * v

    @property
    def e_on(self):
        return self.E(self.von)

    @property
    def e_off(self):
        return self.E(self.voff)

    @property
    def e_max(self):
        return self.E(self.vmax)

    @property
    def usable(self):
        return self.e_on - self.e_off
