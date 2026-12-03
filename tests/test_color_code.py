"""Checks of the colour-code gadgets: run with ``uv run pytest tests``."""

import numpy as np
import pytest
import stim

from color_code import LogicalCircuit, Noise, memory, steane, to_stim, triangular
from color_code.decoder import LookupDecoder, dem_faults, logical_error_rate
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


@pytest.mark.parametrize("n", [1, 7, 8, 9, 24, 36, 90])
def test_detector_key_is_bit_i_for_detector_i(n):
    from color_code.decoder import detector_key

    rng = np.random.default_rng(n)
    for _ in range(20):
        dets = rng.integers(0, 2, n, dtype=np.uint8)
        assert detector_key(dets) == sum(1 << int(i) for i in np.flatnonzero(dets))


def test_lookup_decode_matches_batch_when_detectors_not_byte_aligned():
    # 36 detectors: the old big-endian key was shifted by 4 bits here.
    c = to_stim(_gate_circuits(steane())["cx_00"].compile(), Noise.uniform(2e-3))
    assert c.num_detectors % 8 != 0
    dec = LookupDecoder(c.detector_error_model())
    dets, _ = c.compile_detector_sampler(seed=7).sample(500, separate_observables=True)
    assert [dec.decode(d) for d in dets] == list(dec.decode_batch(dets))
    # and every single fault is still decoded exactly
    for (det, obs), _ in dem_faults(c.detector_error_model()).items():
        bits = np.array([(det >> i) & 1 for i in range(c.num_detectors)], dtype=np.uint8)
        assert dec.decode(bits) == obs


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


# ----------------------------------------------------------------- logical gates

from itertools import product as _product

from color_code.gadgets import Block, transversal_cx, transversal_h, transversal_s
from color_code.program import Program

_GATES = {"h", "s", "sdg", "cx"}


def _lift(code, n_blocks, pauli: stim.PauliString) -> stim.PauliString:
    """A logical Pauli over blocks as a physical Pauli (Y = i X Z on each block)."""
    out = stim.PauliString(code.n * n_blocks) * pauli.sign
    for b in range(n_blocks):
        if pauli[b] == 0:
            continue
        xs, zs = stim.PauliString(code.n * n_blocks), stim.PauliString(code.n * n_blocks)
        for q in code.logical:
            xs[b * code.n + q] = "X"
            zs[b * code.n + q] = "Z"
        out *= {1: xs, 3: zs, 2: 1j * xs * zs}[pauli[b]]
    return out


def _physical_vs_logical(code, bases, gates):
    """Every logical Pauli has the same expectation physically as in a logical simulation."""
    nb, n = len(bases), code.n
    stabs = []
    for b, basis in enumerate(bases):
        for face in code.faces:
            for p in "XZ":
                s = stim.PauliString(n * nb)
                for q in face.qubits:
                    s[b * n + q] = p
                stabs.append(s)
        stabs.append(_lift(code, nb, stim.PauliString("_" * b + basis + "_" * (nb - b - 1))))
    phys = stim.TableauSimulator()
    phys.do(stim.Tableau.from_stabilizers(stabs).to_circuit())
    prog = Program()
    prog.alloc_many(n * nb)
    blocks = [Block(code, list(range(b * n, (b + 1) * n)), index=b) for b in range(nb)]
    logical = stim.TableauSimulator()
    for b, basis in enumerate(bases):
        if basis == "X":
            logical.h(b)
    for name, *targets in gates:
        if name == "h":
            transversal_h(prog, [blocks[t] for t in targets])
        elif name in ("s", "sdg"):
            transversal_s(prog, [blocks[t] for t in targets], dagger=name == "sdg")
        else:
            transversal_cx(prog, [(blocks[targets[0]], blocks[targets[1]])])
        logical.do(stim.Circuit(f"{ {'h': 'H', 's': 'S', 'sdg': 'S_DAG', 'cx': 'CX'}[name]} "
                                + " ".join(map(str, targets))))
    phys.do(to_stim(prog))
    for letters in _product("_XYZ", repeat=nb):
        p = stim.PauliString("".join(letters))
        assert phys.peek_observable_expectation(_lift(code, nb, p)) == \
            logical.peek_observable_expectation(p), (letters, gates)
    for b in range(nb):  # every check is still a +1 stabilizer
        for face in code.faces:
            for p in "XZ":
                s = stim.PauliString(n * nb)
                for q in face.qubits:
                    s[b * n + q] = p
                assert phys.peek_observable_expectation(s) == 1


def test_s_split_matches_notebook():
    assert steane().s_split == ((0, 2, 4, 6), (1, 3, 5))


@pytest.mark.parametrize("code", [steane(), triangular(5)], ids=lambda c: c.name)
@pytest.mark.parametrize("bases,gates", [
    ("Z", [("h", 0)]),
    ("X", [("h", 0)]),
    ("X", [("s", 0)]),
    ("X", [("sdg", 0)]),
    ("X", [("s", 0), ("h", 0), ("s", 0)]),
    ("XZ", [("cx", 0, 1)]),
    ("XX", [("s", 0), ("cx", 0, 1)]),
    ("XX", [("s", 1), ("cx", 0, 1), ("h", 0)]),
    ("XZZ", [("cx", 0, 1), ("cx", 1, 2), ("s", 2), ("h", 1)]),
], ids=str)
def test_transversal_gates_act_as_logical_gates(code, bases, gates):
    _physical_vs_logical(code, bases, gates)


def _gate_circuits(code):
    L = lambda n=1: LogicalCircuit(code, n)
    return {
        "h": L().prepare(0, "Z").syndrome().h(0).syndrome().measure(0, "X"),
        "ss": L().prepare(0, "X").syndrome().s(0).syndrome().s(0).syndrome().measure(0, "X"),
        "s_sdg": L().prepare(0, "X").s(0).syndrome().sdg(0).syndrome().measure(0, "X"),
        "bell_zz": L(2).prepare(0, "X").prepare(1, "Z").syndrome().cx(0, 1).syndrome()
                       .measure(0, "Z").measure(1, "Z"),
        "bell_xx": L(2).prepare(0, "X").prepare(1, "Z").syndrome().cx(0, 1).syndrome()
                       .measure(0, "X").measure(1, "X"),
        "cx_00": L(2).prepare(0, "Z").prepare(1, "Z").cx(0, 1).syndrome(rounds=2)
                     .measure(0, "Z").measure(1, "Z"),
    }


@pytest.mark.parametrize("code", [steane(), triangular(5)], ids=lambda c: c.name)
@pytest.mark.parametrize("name", list(_gate_circuits(steane())))
def test_gate_circuits_deterministic_with_correct_values(code, name):
    prog = _gate_circuits(code)[name].compile()
    c = to_stim(prog)
    c.detector_error_model()
    assert not c.compile_detector_sampler().sample(16, append_observables=True).any()
    # stim reports flips; check absolute values on a reference shot too
    assert not any(prog.observable_bits(list(c.reference_sample().astype(int))))
    assert prog.observables


def test_s_squared_reads_minus_one():
    prog = _gate_circuits(steane())["ss"].compile()
    assert prog.observable_expected == [1]


@pytest.mark.parametrize("name", list(_gate_circuits(steane())))
def test_gate_circuits_keep_distance_three(name):
    c = to_stim(_gate_circuits(steane())[name].compile(), Noise.uniform(1e-3))
    assert circuit_distance(c, 3) == 3


def test_joint_lookup_after_cnot_is_quadratic():
    rates = []
    for p in (2e-3, 5e-4):
        c = to_stim(_gate_circuits(steane())["cx_00"].compile(), Noise.uniform(p))
        rates.append(logical_error_rate(c, 200_000, seed=4)[0])
    slope = np.log(rates[0] / rates[1]) / np.log(4)
    assert 1.7 < slope < 2.5, rates


def test_guppy_runs_gate_circuits():
    from color_code.guppy_backend import run_selene

    for name in ("ss", "bell_xx"):
        prog = _gate_circuits(steane())[name].compile()
        for shot in run_selene(prog, 5, seed=3):
            assert not any(prog.detector_bits(list(shot)))
            assert not any(prog.observable_bits(list(shot)))
