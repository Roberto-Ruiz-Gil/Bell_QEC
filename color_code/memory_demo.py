"""Steane memory experiment with Bell-flag prep and SWAP-superdense rounds.

    uv run python -m color_code.memory_demo

Builds the circuit, prints its size and circuit-level distance, estimates
the logical error rate per noise strength with the lookup decoder, and runs
a few noiseless shots of the same program through Guppy/Selene.
"""

import numpy as np

from color_code import Noise, memory, steane, to_stim
from color_code.decoder import LookupDecoder, logical_error_rate
from color_code.guppy_backend import live_qubits, run_selene


def main() -> None:
    code, rounds = steane(), 3
    for basis in "ZX":
        prog = memory(code, rounds, basis).compile()
        noisy = to_stim(prog, Noise.uniform(1e-3))
        d = len(noisy.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=4,
            dont_explore_edges_with_degree_above=4,
            dont_explore_edges_increasing_symptom_degree=False))
        print(f"|{'0' if basis == 'Z' else '+'}> memory, {rounds} rounds: {live_qubits(prog)} qubits, "
              f"{prog.n_meas} measurements, {len(prog.detectors)} detectors, circuit distance {d}")
        for p in (2e-3, 1e-3, 5e-4):
            c = to_stim(prog, Noise.uniform(p))
            ler, fails = logical_error_rate(c, 200_000, seed=1, decoder=LookupDecoder(c.detector_error_model()))
            print(f"   p = {p:.0e}: logical error {ler:.2e} ({fails} / 200000), per round ~{ler / (rounds + 0.5):.1e}")
    prog = memory(code, rounds, "Z").compile()
    raw = run_selene(prog, 5, seed=1)
    dets = np.array([prog.detector_bits(list(r)) for r in raw])
    print(f"Selene noiseless: {raw.shape[0]} shots, detectors fired {int(dets.sum())}, "
          f"logical flips = {[int(prog.observable_bits(list(r))[0]) for r in raw]}")


if __name__ == "__main__":
    main()
