"""Lower a ``Program`` to a Guppy program, for Selene emulation or Helios.

The Guppy program reports every raw measurement, in program order, as one
``"meas"`` result; the Pauli frame, detectors and observables are applied in
Python afterwards with ``Program.detector_bits`` / ``observable_bits``, as
the paper does in software. Slots are Python-side handles: a qubit is
allocated at its reset and consumed by its measurement, so the SWAP
relabelling costs nothing and Selene reuses freed qubits (the live count
never exceeds ``live_qubits(prog)``).
"""

import numpy as np
from guppylang import guppy
from guppylang.std.builtins import array
from guppylang.std.platform import output
from guppylang.std.quantum import collect_measurements, cx, cz, h, measure, qubit, s, sdg

from color_code.program import Program


def live_qubits(prog: Program) -> int:
    """Most qubits alive at once: what the emulator must provide."""
    live = peak = 0
    for op in prog.ops:
        if op.name in ("R", "RX"):
            live += len(op.targets)
            peak = max(peak, live)
        elif op.name in ("M", "MX"):
            live -= len(op.targets)
    return peak


def to_guppy(prog: Program):
    """A Guppy entry point (no arguments) running ``prog`` once."""
    ops = list(prog.ops)

    @guppy.comptime
    def main() -> None:
        qs = {}
        outcomes = []
        for op in ops:
            name, t = op.name, op.targets
            if name == "R" or name == "RX":
                for sl in t:
                    q = qubit()
                    if name == "RX":
                        h(q)
                    qs[sl] = q
            elif name == "H":
                for sl in t:
                    h(qs[sl])
            elif name == "S":
                for sl in t:
                    s(qs[sl])
            elif name == "S_DAG":
                for sl in t:
                    sdg(qs[sl])
            elif name == "CX":
                for i in range(0, len(t), 2):
                    cx(qs[t[i]], qs[t[i + 1]])
            elif name == "CZ":
                for i in range(0, len(t), 2):
                    cz(qs[t[i]], qs[t[i + 1]])
            elif name == "M" or name == "MX":
                for sl in t:
                    q = qs.pop(sl)
                    if name == "MX":
                        h(q)
                    outcomes.append(measure(q))
        output("meas", collect_measurements(array(*outcomes)))

    return main


def run_selene(prog: Program, shots: int, seed: int = 0, noise=None) -> np.ndarray:
    """Raw measurement bits, shape (shots, n_meas), from Selene's stim simulator.

    ``noise`` is a Selene error model (e.g. ``selene_sim.DepolarizingErrorModel``);
    default noiseless.
    """
    runner = to_guppy(prog).emulator(n_qubits=live_qubits(prog)).stabilizer_sim()
    runner = runner.with_shots(shots).with_seed(seed)
    if noise is not None:
        runner = runner.with_error_model(noise)
    rows = []
    for shot in runner.run().collated_shots():
        (vals,) = shot["meas"]
        rows.append([int(v) for v in vals])
    return np.array(rows, dtype=np.uint8)
