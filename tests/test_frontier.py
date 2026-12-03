"""Checks of the Frontier decoder: run with ``uv run pytest tests/test_frontier.py``."""

import math

import numpy as np
import pytest

from color_code import LogicalCircuit, Noise, memory, steane, to_stim, triangular
from color_code.decoder import LookupDecoder, dem_faults
from color_code.frontier import FrontierDecoder, boundary_widths


def _brute_force_classes(faults, syndrome):
    """Exact probability of each logical class given the syndrome, by enumeration."""
    items = list(faults.items())
    classes = {}
    for subset in range(1 << len(items)):
        det = obs = 0
        pr = 1.0
        for j, ((d, o), p) in enumerate(items):
            if subset >> j & 1:
                det, obs, pr = det ^ d, obs ^ o, pr * p
            else:
                pr *= 1 - p
        if det == syndrome:
            classes[obs] = classes.get(obs, 0.0) + pr
    return classes


def test_unpruned_frontier_is_exact_maximum_likelihood():
    rng = np.random.default_rng(1)
    for _ in range(6):
        faults = {}
        for _ in range(10):
            det = int(sum(1 << int(i) for i in rng.choice(5, rng.integers(1, 4), replace=False)))
            faults[(det, int(rng.integers(0, 4)))] = float(rng.uniform(0.01, 0.2))
        dec = FrontierDecoder(faults=faults, num_observables=2, delta=None)
        for syndrome in range(1 << 5):
            want = _brute_force_classes(faults, syndrome)
            got = dec.decode_syndrome(syndrome)
            if not want:
                assert got.empty
                continue
            assert set(got.class_log_mass) == set(want)
            for c, pr in want.items():
                assert math.isclose(got.class_log_mass[c], math.log(pr), abs_tol=1e-9)
            assert got.flips == max(want, key=want.get)


def _cx_circuit(code):
    return (LogicalCircuit(code, 2).prepare(0, "Z").prepare(1, "Z").cx(0, 1)
            .syndrome(rounds=2).measure(0, "Z").measure(1, "Z"))


@pytest.mark.parametrize("name", ["memory", "cx"])
def test_frontier_corrects_every_single_fault(name):
    lc = memory(steane(), 3) if name == "memory" else _cx_circuit(steane())
    dem = to_stim(lc.compile(), Noise.uniform(1e-3)).detector_error_model()
    dec = FrontierDecoder(dem)
    for (det, obs), _ in dem_faults(dem).items():
        assert dec.decode_syndrome(det).flips == obs


def test_frontier_corrects_sampled_single_faults_at_distance_five():
    dem = to_stim(memory(triangular(5), 1).compile(), Noise.uniform(1e-3)).detector_error_model()
    dec = FrontierDecoder(dem)
    faults = list(dem_faults(dem).items())
    rng = np.random.default_rng(5)
    for j in rng.choice(len(faults), 60, replace=False):
        (det, obs), _ = faults[j]
        assert dec.decode_syndrome(det).flips == obs


def test_frontier_beats_lookup_after_cnot():
    c = to_stim(_cx_circuit(steane()).compile(), Noise.uniform(2e-3))
    dem = c.detector_error_model()
    dets, obs = c.compile_detector_sampler(seed=3).sample(2000, separate_observables=True)
    actual = (obs.astype(np.int64) << np.arange(obs.shape[1])).sum(axis=1)
    f_fail = np.count_nonzero(FrontierDecoder(dem).decode_batch(dets) != actual)
    l_fail = np.count_nonzero(LookupDecoder(dem).decode_batch(dets) != actual)
    assert f_fail < l_fail, (f_fail, l_fail)


def test_decode_and_batch_agree():
    c = to_stim(_cx_circuit(steane()).compile(), Noise.uniform(2e-3))
    dec = FrontierDecoder(c.detector_error_model())
    dets, _ = c.compile_detector_sampler(seed=8).sample(100, separate_observables=True)
    assert [dec.decode(d) for d in dets] == list(dec.decode_batch(dets))


def test_unexplainable_syndrome_gives_empty_frontier():
    # Detector 1 is touched by no fault, so a syndrome on it has no explanation.
    dec = FrontierDecoder(faults={(0b001, 0): 0.1, (0b101, 1): 0.1}, num_observables=1, delta=None)
    assert dec.decode_syndrome(0b010).empty
    assert not dec.decode_syndrome(0b100).empty


def test_posterior_is_normalised_and_confident_on_trivial_syndrome():
    dem = to_stim(memory(steane(), 2).compile(), Noise.uniform(1e-3)).detector_error_model()
    post = FrontierDecoder(dem).decode_syndrome(0).posterior()
    assert math.isclose(sum(post.values()), 1.0)
    assert post[0] > 0.999


def test_deadline_order_keeps_steane_boundary_small():
    dem = to_stim(memory(steane(), 3).compile(), Noise.uniform(1e-3)).detector_error_model()
    widths = boundary_widths(dem)
    assert max(widths) <= 12
    # Rounds are what keep it small: more rounds must not widen the boundary.
    dem8 = to_stim(memory(steane(), 8).compile(), Noise.uniform(1e-3)).detector_error_model()
    assert max(boundary_widths(dem8)) <= 12
