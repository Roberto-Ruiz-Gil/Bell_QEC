"""Checks of the colour-code gadgets: run with ``uv run pytest tests``."""

import numpy as np
import pytest
import stim

from color_code import LogicalCircuit, Noise, memory, steane, to_stim, triangular
from color_code.decoder import LookupDecoder, logical_error_rate
from color_code.gadgets import SUPERDENSE_WIRES


def circuit_distance(circuit: stim.Circuit, d: int) -> int:
    errs = circuit.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=d + 1,
        dont_explore_edges_with_degree_above=d + 1,
        dont_explore_edges_increasing_symptom_degree=False,
    )
    return len(errs)


def test_steane_matches_notebook_faces():
    code = steane()
    assert [f.qubits for f in code.faces] == [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]
    assert code.stabilizers()[0] == "XXXXIII"


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_triangular_parameters(d):
    code = triangular(d)
    assert code.n == (3 * d * d + 1) // 4
    assert len(code.logical) == d


def test_superdense_wire_tables_cycle_each_sublattice():
    # c and d (the swapped wires) visit all three positions of their sublattice.
    for wire in "cd":
        positions = {next(p for p, w in t.items() if w == wire) for t in SUPERDENSE_WIRES}
        assert len(positions) == 3


@pytest.mark.parametrize("code", [steane(), triangular(3), triangular(5)], ids=lambda c: c.name)
@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("swap", [True, False])
def test_noiseless_memory_is_deterministic(code, basis, swap):
    for rounds in (0, 1, 2, 3, 4):
        c = to_stim(memory(code, rounds, basis).compile(swap=swap))
        # Raises if any detector or observable is not deterministic.
        c.detector_error_model()
        assert not c.compile_detector_sampler().sample(16, append_observables=True).any()


def test_qubit_budget_matches_paper():
    # Paper: d = 3, 5, 7 memory experiments use 13, 37, 73 qubits.
    for d, want in ((3, 13), (5, 37), (7, 73)):
        assert memory(triangular(d), 3).compile().n_slots == want


def test_swap_moves_every_data_qubit_within_three_rounds():
    from color_code.gadgets import prepare, syndrome_round
    from color_code.program import Program

    code = triangular(5)
    prog = Program()
    (block,) = prepare(prog, [code])
    start = list(block.data)
    moved = set()
    for _ in range(3):
        before = list(block.data)
        syndrome_round(prog, [block])
        moved |= {q for q in range(code.n) if block.data[q] != before[q]}
    assert moved == set(range(code.n)), start


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("swap", [True, False])
def test_steane_circuit_distance_is_three(basis, swap):
    for rounds in (1, 2, 3, 4):
        c = to_stim(memory(steane(), rounds, basis).compile(swap=swap), Noise.uniform(1e-3))
        assert circuit_distance(c, 3) == 3


def test_steane_logical_error_rate_is_quadratic():
    rates = []
    for p in (2e-3, 5e-4):
        c = to_stim(memory(steane(), 3).compile(), Noise.uniform(p))
        rates.append(logical_error_rate(c, 200_000, seed=11)[0])
    slope = np.log(rates[0] / rates[1]) / np.log(4)
    assert 1.7 < slope < 2.4, rates


def test_lookup_decoder_corrects_every_single_fault():
    c = to_stim(memory(steane(), 3).compile(), Noise.uniform(1e-3))
    dem = c.detector_error_model()
    dec = LookupDecoder(dem)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = np.zeros(dem.num_detectors, dtype=np.uint8)
        obs = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets[t.val] ^= 1
            elif t.is_logical_observable_id():
                obs ^= 1 << t.val
        assert dec.decode(dets) == obs


def test_two_blocks_share_syndrome_rounds():
    lc = LogicalCircuit(steane(), n_blocks=2)
    lc.prepare(0, "Z").prepare(1, "X").syndrome(rounds=2).measure(0, "Z").measure(1, "X")
    c = to_stim(lc.compile())
    assert c.num_observables == 2
    assert not c.compile_detector_sampler().sample(16, append_observables=True).any()


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_guppy_program_matches_detectors(basis):
    from color_code.guppy_backend import live_qubits, run_selene

    prog = memory(steane(), 3, basis).compile()
    assert live_qubits(prog) == 13
    raw = run_selene(prog, 10, seed=1)
    assert raw.shape == (10, prog.n_meas)
    assert raw.any()  # outcomes are random; only their parities are fixed
    for shot in raw:
        assert not any(prog.detector_bits(list(shot)))
        assert not any(prog.observable_bits(list(shot)))


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_d5_circuit_distance_is_five(basis):
    # Bell-flag preparation + SWAP-superdense keep the full code distance.
    c = to_stim(memory(triangular(5), 1, basis).compile(), Noise.uniform(1e-3))
    assert circuit_distance(c, 5) == 5
