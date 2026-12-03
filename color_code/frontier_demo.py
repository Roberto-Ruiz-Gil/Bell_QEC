"""Frontier against the lookup decoder on the same shots.

    uv run python -m color_code.frontier_demo [shots] [p]

For each circuit: DEM size, the widest active boundary of the column order,
both decoders' failures on identical shots (and on how many shots each one
alone is right), the frontier sizes actually kept, and the pure-Python time
per distinct syndrome. The numbers in docs/frontier.md come from this script.
"""

import sys
import time

import numpy as np

from color_code import LogicalCircuit, Noise, memory, steane, to_stim, triangular
from color_code.decoder import LookupDecoder
from color_code.frontier import FrontierDecoder, boundary_widths


def circuits() -> dict[str, LogicalCircuit]:
    S = steane()
    return {
        "Steane memory, 3 rounds": memory(S, 3),
        "Steane CNOT, 2 blocks": LogicalCircuit(S, 2).prepare(0, "Z").prepare(1, "Z").cx(0, 1)
                                  .syndrome(rounds=2).measure(0, "Z").measure(1, "Z"),
        "Steane GHZ, 3 blocks": LogicalCircuit(S, 3).prepare(0, "X").prepare(1, "Z").prepare(2, "Z")
                                .syndrome().cx(0, 1).syndrome().cx(1, 2).syndrome(rounds=2)
                                .measure(0, "Z").measure(1, "Z").measure(2, "Z"),
        "d=5 memory, 5 rounds": memory(triangular(5), 5),
    }


def main() -> None:
    shots = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    p = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-3
    print(f"p = {p:g}, uniform circuit-level noise\n")
    for name, lc in circuits().items():
        c = to_stim(lc.compile(), Noise.uniform(p))
        dem = c.detector_error_model()
        n = shots if "d=5" not in name else max(shots // 5, 1)
        dets, obs = c.compile_detector_sampler(seed=2026).sample(n, separate_observables=True)
        actual = (obs.astype(np.int64) << np.arange(obs.shape[1])).sum(axis=1)
        widths = boundary_widths(dem)
        print(f"{name}: {dem.num_detectors} detectors, {dem.num_errors} mechanisms, "
              f"{dem.num_observables} observable(s), widest boundary {max(widths)} detectors")
        frontier = FrontierDecoder(dem)
        t0 = time.perf_counter()
        f_pred = frontier.decode_batch(dets)
        dt = time.perf_counter() - t0
        results = [frontier.decode_syndrome(s) for s in list(frontier._cache)[:300]]
        f_ok = f_pred == actual
        line = f"   Frontier: {np.count_nonzero(~f_ok)} / {n} fail"
        if dem.num_errors <= 3000:
            lut = LookupDecoder(dem)
            l_ok = lut.decode_batch(dets) == actual
            line += (f"   lookup: {np.count_nonzero(~l_ok)} / {n} fail"
                     f"   (only Frontier right: {np.count_nonzero(f_ok & ~l_ok)},"
                     f" only lookup right: {np.count_nonzero(l_ok & ~f_ok)})")
        print(line)
        print(f"   kept states: mean over columns {np.mean([r.mean for r in results]):.1f},"
              f" peak median {np.median([r.peak for r in results]):.0f} max {max(r.peak for r in results)};"
              f" {1e3 * dt / len(frontier._cache):.1f} ms per distinct syndrome"
              f" ({len(frontier._cache)} distinct, pure Python)\n")


if __name__ == "__main__":
    main()
