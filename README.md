# intermittent-compute-lab

![ci](https://github.com/olamida/intermittent-compute-lab/actions/workflows/ci.yml/badge.svg)

**Question:** a batteryless, energy-harvesting sensor node loses power many times per job. Which checkpointing policy lets a sense-and-accumulate job finish on a small capacitor, what does it cost in energy, and, the part most often missed, which policies finish with a *wrong* answer? Pure Python and numpy, no hardware.

![Checkpoint policy decides whether the node finishes, and whether the result is right](figures/fig_hero.png)

## At a glance

![Infographic summarising the intermittent-compute-lab results](figures/infographic.png)

![Animation: Replay of the repo's simulator: periodic checkpoints versus task-atomic execution on the same harvested energy.](figures/anim_checkpoint.gif)

*Replay of the repo's simulator: periodic checkpoints versus task-atomic execution on the same harvested energy. Regenerate with `python experiments/make_media.py`.*

## Research context
Energy-harvesting nodes (solar, RF, piezo) remove batteries from remote sensing, which matters for maintenance-free deployments such as infrastructure and environmental monitoring. They run in bursts: the capacitor charges, the MCU boots, works until the voltage falls below brown-out, and everything volatile is lost. Two problems follow. **Progress:** if one charge cannot cover the work between two save points, the program restarts forever and never terminates. **Consistency:** if a program updates non-volatile memory (FRAM) in place and resumes from an older checkpoint, a write-after-read (WAR) update can run twice and silently corrupt the result.

This lab implements the families of designs discussed in the intermittent-computing literature on one abstract machine: no checkpoint, periodic checkpoint (compare Mementos), just-in-time checkpoint triggered by a voltage monitor (compare Hibernus), and task-atomic execution with buffered writes committed at task boundaries (the idea behind Chain and Alpaca). It then measures progress, energy and correctness with energy-driven runs and with exhaustive fault injection (the same mindset as `ota-power-loss-lab`).

**Tools this maps to (next steps, not used here):** a real FRAM MCU such as the MSP430FR family with an energy-harvesting kit, and the Alpaca/Chain toolchains. Silicon Labs EFR32 parts have no FRAM, so a port would use their flash or an external FRAM, with different write-energy numbers.

**Open research questions:** (1) make the checkpoint size depend on live state instead of a constant; (2) replace the synthetic harvest traces with measured ones; (3) add a hazard-aware compiler pass that finds WAR variables automatically.

## Method
* **Device model** (`src/intermit/`): capacitor `C` with turn-on 3.0 V, brown-out 1.8 V, clamp 3.6 V; 1 nJ per active cycle; FRAM-like write 8 nJ/byte, read 1 nJ/byte; 256-byte checkpoint. All values are illustrative, not from a datasheet.
* **Job:** 24 iterations of sense (15 uJ), process (10 uJ), then `sum += sample; i += 1` on non-volatile variables. Samples are distinct powers of two, so any double-counted or skipped sample changes the final sum. The failure-free job needs about 601 uJ.
* **Harvest traces** (1 ms resolution, exact energy integration): solar with passing clouds, and bursty RF, at a chosen mean power, seeded.
* **Policies:** none; periodic every k ops; just-in-time (checkpoint when the stored energy only just covers the checkpoint plus a reserve, optional voltage-monitor noise); task-atomic.
* **Experiments:** energy-driven runs (capacitor sweep, harvest-level sweep, energy breakdown, monitor noise); exhaustive single-fault and double-fault injection (power cut before every action); an analytic minimum capacitor `C_min` checked against simulation.

## Results (all numbers from `results/`)
| finding | numbers | file |
|---|---|---|
| **No checkpoint never finishes** unless one charge holds the whole job | 0 of 5 correct at every capacitor from 10 to 147 uF on solar 150 uW; predicted `C_min` 208.9 uF, empirical 206.2 uF | `e1_capacitor.csv`, `e5_cmin.csv` |
| **Naive periodic checkpointing corrupts results** | single power-loss points giving a wrong result: 0 of 491 at k=1, 12 of 307 (3.9%) at k=4, 92 of 261 (35.3%) at k=16, 103 of 256 (40.2%) at k=24 | `e3_inject.csv` |
| **Task-atomic is correct under every injected fault** | 0 of 246 single-fault points wrong; 0 of 656 double-fault cases wrong (periodic k=1: 0 of 1312) | `e3_inject.csv`, `e3b_double.csv` |
| **Corruption also occurs under real harvesting, silently** | periodic k=16 at 22, 33, 47 uF: 20 of 20 runs *completed* and all 20 were wrong; k=4 at 10 uF: 10 of 20 wrong | `e3c_energy_corruption.csv` |
| **Smallest capacitor** (predicted vs empirical) | k=1 6.11 vs 6.15 uF; k=4 9.59 vs 9.47; JIT 6.81 vs 7.03; task-atomic 8.75 vs 8.86; k=16 18.3 vs 14.6 (analytic bound is pessimistic) | `e5_cmin.csv` |
| **Energy overhead** (47 uF, solar 200 uW, 5 seeds; failure-free no-checkpoint job 601.5 uJ) | mean energy used: k=4 766 uJ, k=16 665 uJ, task-atomic 642 uJ, JIT 614 uJ | `e2_energy.csv` |
| **JIT needs a reserve for monitor error** (22 uF, 30 runs) | at sigma 0.1 V: 11 correct with no reserve, 23 with 2 uJ, 28 with 6 uJ | `e6_jit_noise.csv` |

Three observations. (1) Progress and correctness are separate properties: periodic k=16 needs a larger capacitor than k=4 to progress, and where it does progress it can still be wrong (e.g. 20 of 20 runs at 22, 33 and 47 uF). (2) Shorter checkpoint intervals fix the hazard in this program only because every read-modify-write pair then sits between two checkpoints; the energy cost of that safety is 1152 uJ failure-free at k=1 against 601 uJ with none (`failure_free`). (3) Task-atomic execution got both properties for roughly 7% extra energy over the failure-free job (642 vs 602 uJ for the same tasks) in this model.

![Capacitor voltage and outcome for two policies on the same trace](figures/fig_trace.png)
![Energy breakdown and just-in-time monitor noise](figures/fig_energy.png)

## Limitations
* An abstract machine with a handful of ops, not a real MCU: no instruction timing, interrupts, peripherals, or real FRAM/flash wear and write behaviour. One tiny program with two NV variables, so the hazard rates are for this program and not general.
* Energy numbers are illustrative placeholders, not datasheet values. Harvest traces are synthetic stochastic models, not measurements.
* Power is cut only before whole actions (an op or a checkpoint); a checkpoint torn midway is modelled in the energy runs only as "the checkpoint did not complete".
* The analytic `C_min` assumes the worst window and is pessimistic for periodic k=16.
* Task-atomic cost assumes write buffering in RAM and a commit cost per buffered word; real systems differ.

## Reproduce
```bash
pip install numpy matplotlib pytest
PYTHONPATH=src python -m pytest -q tests          # 15 passed
python experiments/run_experiments.py && python experiments/make_figures.py   # about 30 s
```

## How this connects
`ota-power-loss-lab` applies the same exhaustive fault-injection idea to firmware updates; `iot-energy-lab` studies the energy side of battery IoT nodes; `tinyml-edge-lab` shows the compute budget such a node has for on-device inference.

## References
* B. Ransford, J. Sorber, K. Fu. *Mementos: System support for long-running computation on RFID-scale devices.* ASPLOS 2011.
* D. Balsamo, A. S. Weddell, G. V. Merrett, B. M. Al-Hashimi, D. Brunelli, L. Benini. *Hibernus: Sustaining computation during intermittent supply for energy-harvesting systems.* IEEE Embedded Systems Letters, 2015.
* B. Lucia, B. Ransford. *A simpler, safer programming and execution model for intermittent systems.* PLDI 2015.
* A. Colin, B. Lucia. *Chain: Tasks and channels for reliable intermittent programs.* OOPSLA 2016.
* K. Maeng, A. Colin, B. Lucia. *Alpaca: Intermittent execution without checkpoints.* OOPSLA 2017.

The existence, titles and venues of these works were confirmed by web search; the lab does not reproduce their systems or results.

MIT licensed.
