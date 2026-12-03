"""A most-likely-error lookup decoder built from a stim detector error model.

Every single fault and every pair of faults in the DEM is tabulated by the
detectors it fires; for each syndrome the table keeps the most probable
logical flip. This is exact up to weight-2 fault configurations, which is
what a distance-3 code can promise to handle, and needs no extra
dependencies. For larger codes use a real decoder (the paper uses Tesseract,
``pip install tesseract-decoder``) on the same DEM.
"""

from itertools import combinations

import numpy as np
import stim


def dem_faults(dem: stim.DetectorErrorModel) -> dict[tuple[int, int], float]:
    """Independent fault mechanisms of a DEM: (detector bitset, observable bitset) -> probability.

    Mechanisms with the same effect are merged (their probabilities combine
    as independent XORs).
    """
    faults: dict[tuple[int, int], float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        det = obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                det ^= 1 << t.val
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        add_fault(faults, det, obs, p)
    return faults


def add_fault(faults: dict[tuple[int, int], float], det: int, obs: int, p: float) -> None:
    q = faults.get((det, obs), 0.0)
    faults[(det, obs)] = q * (1 - p) + p * (1 - q)


class LookupDecoder:
    def __init__(self, dem: stim.DetectorErrorModel | None = None, max_weight: int = 2,
                 faults: dict[tuple[int, int], float] | None = None):
        """Table from ``dem``, or from an explicit ``faults`` dict (see ``dem_faults``)."""
        if faults is None:
            faults = dem_faults(dem)
        best: dict[int, tuple[float, int]] = {0: (1.0, 0)}

        def offer(det, obs, p):
            if p > best.get(det, (0.0, 0))[0]:
                best[det] = (p, obs)

        items = list(faults.items())
        for (det, obs), p in items:
            offer(det, obs, p)
        if max_weight >= 2:
            for ((d1, o1), p1), ((d2, o2), p2) in combinations(items, 2):
                offer(d1 ^ d2, o1 ^ o2, p1 * p2)
        self.table = {det: obs for det, (_, obs) in best.items()}
        self.n_faults = len(items)

    def decode(self, dets: np.ndarray) -> int:
        """Predicted observable-flip mask for one shot's detector bits (0 if unknown)."""
        key = int.from_bytes(np.packbits(dets[::-1].astype(np.uint8)).tobytes(), "big")
        return self.table.get(key, 0)

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        weights = 1 << np.arange(dets.shape[1], dtype=object)
        keys = (dets.astype(object) * weights).sum(axis=1)
        return np.array([self.table.get(int(k), 0) for k in keys], dtype=np.int64)


def logical_error_rate(circuit: stim.Circuit, shots: int, seed: int | None = None,
                       decoder: LookupDecoder | None = None) -> tuple[float, int]:
    """(failure fraction, failures) of a noisy memory circuit under lookup decoding."""
    decoder = decoder or LookupDecoder(circuit.detector_error_model())
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    pred = decoder.decode_batch(dets)
    actual = (obs.astype(np.int64) * (1 << np.arange(obs.shape[1]))).sum(axis=1)
    fails = int(np.count_nonzero(pred != actual))
    return fails / shots, fails
