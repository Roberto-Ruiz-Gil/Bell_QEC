"""Logical circuits on colour-code blocks.

A ``LogicalCircuit`` is a list of logical operations on numbered blocks; it
knows nothing about circuits. ``compile`` expands it into a ``Program`` of
physical gates with detectors and observables, which the stim and Guppy
backends lower::

    lc = LogicalCircuit(steane(), n_blocks=2)
    lc.prepare(0, "X").prepare(1, "Z")
    lc.syndrome(rounds=2)
    lc.cx(0, 1)                     # Bell pair
    lc.syndrome(rounds=2)
    lc.measure(0, "Z").measure(1, "Z")
    prog = lc.compile()             # one observable: Z0 Z1

Operations: encoded preparation of |0> or |+>, syndrome rounds, transversal
H, S, S-dagger and CNOT, and destructive readout in Z or X.

Observables
-----------
Detectors need only the check history, but observables need the *logical*
state: after a CNOT, Z0 alone is random while Z0 Z1 is fixed. ``compile``
tracks the stabilizers of the logical state (Pauli strings over blocks, as
``stim.PauliString``), each with the bitset of readouts it has absorbed and
its noiseless sign. A readout removes its block from every stabilizer; one
left with no blocks is a parity of readouts with a known value, and becomes
an observable. Every readout, deterministic or not, is also kept in
``Program.logical_readouts``.
"""

from dataclasses import dataclass, field

import stim

from color_code.code import ColorCode
from color_code.gadgets import (
    Block,
    measure,
    prepare,
    syndrome_round,
    transversal_cx,
    transversal_h,
    transversal_s,
)
from color_code.program import Program


@dataclass
class LogicalCircuit:
    code: ColorCode
    n_blocks: int = 1
    #: (kind, blocks, arg): prepare/measure carry a basis, the gates None.
    ops: list[tuple[str, tuple[int, ...], str | None]] = field(default_factory=list)

    def prepare(self, block: int, basis: str = "Z") -> "LogicalCircuit":
        """Logical |0> (``"Z"``) or |+> (``"X"``)."""
        self.ops.append(("prepare", (block,), basis))
        return self

    def syndrome(self, *blocks: int, rounds: int = 1) -> "LogicalCircuit":
        """``rounds`` rounds of X and Z syndrome extraction on ``blocks`` (default: all)."""
        blocks = blocks or tuple(range(self.n_blocks))
        self.ops += [("syndrome", blocks, None)] * rounds
        return self

    def h(self, *blocks: int) -> "LogicalCircuit":
        self.ops.append(("h", blocks, None))
        return self

    def s(self, *blocks: int) -> "LogicalCircuit":
        self.ops.append(("s", blocks, None))
        return self

    def sdg(self, *blocks: int) -> "LogicalCircuit":
        self.ops.append(("sdg", blocks, None))
        return self

    def cx(self, control: int, target: int) -> "LogicalCircuit":
        self.ops.append(("cx", (control, target), None))
        return self

    def measure(self, block: int, basis: str = "Z") -> "LogicalCircuit":
        """Destructive transversal readout of the logical in ``basis``."""
        self.ops.append(("measure", (block,), basis))
        return self

    def compile(self, swap: bool = True) -> Program:
        """The physical program; ``swap=False`` uses the plain superdense circuit."""
        prog, blocks = Program(), {}
        state = _LogicalState(self.n_blocks)
        for kind, which, arg in self.ops:
            if kind == "prepare":
                (i,) = which
                if i in blocks:
                    raise ValueError(f"block {i} prepared twice")
                (blocks[i],) = prepare(prog, [self.code], arg, indices=[i])
                state.prepare(i, arg)
            elif kind == "syndrome":
                syndrome_round(prog, [blocks[i] for i in which], swap=swap)
            elif kind == "h":
                transversal_h(prog, [blocks[i] for i in which])
                state.gate("H", which)
            elif kind in ("s", "sdg"):
                transversal_s(prog, [blocks[i] for i in which], dagger=kind == "sdg")
                state.gate("S" if kind == "s" else "S_DAG", which)
            elif kind == "cx":
                c, t = which
                transversal_cx(prog, [(blocks[c], blocks[t])])
                state.gate("CX", which)
            elif kind == "measure":
                (i,) = which
                (value,) = measure(prog, [blocks.pop(i)], arg)
                for mask, expected in state.measure(i, arg, value):
                    prog.observable(mask, expected)
            else:
                raise ValueError(kind)
        return prog


@dataclass
class _Stabilizer:
    pauli: stim.PauliString   # over blocks, sign always +1
    mask: int = 0             # readouts absorbed so far
    flip: int = 0             # 1 if the noiseless value of pauli * readouts is -1


class _LogicalState:
    """Stabilizers of the logical state, updated by gates and readouts."""

    def __init__(self, n: int):
        self.n = n
        self.gens: list[_Stabilizer] = []

    def prepare(self, i: int, basis: str) -> None:
        p = stim.PauliString(self.n)
        p[i] = basis
        self.gens.append(_Stabilizer(p))

    def gate(self, name: str, targets: tuple[int, ...]) -> None:
        circuit = stim.Circuit(f"{name} " + " ".join(map(str, targets)))
        for g in self.gens:
            g.pauli = g.pauli.after(circuit)
            _normalise(g)

    def measure(self, i: int, basis: str, value: int) -> list[tuple[int, int]]:
        """Absorb readout ``value`` of block ``i``; returns new (mask, expected) observables."""
        p = stim.PauliString(self.n)
        p[i] = basis
        anti = [g for g in self.gens if not g.pauli.commutes(p)]
        if anti:  # standard stabilizer update: keep the commuting combinations
            pivot = anti[0]
            for g in anti[1:]:
                g.pauli, g.mask, g.flip = g.pauli * pivot.pauli, g.mask ^ pivot.mask, g.flip ^ pivot.flip
                _normalise(g)
            self.gens.remove(pivot)
        observables, keep = [], []
        for g in self.gens:
            if g.pauli[i] != 0:  # the factor on block i is the measured Pauli
                g.pauli[i] = "_"
                g.mask ^= value
            if g.pauli.weight == 0:
                observables.append((g.mask, g.flip))
            else:
                keep.append(g)
        self.gens = keep
        return observables


def _normalise(g: _Stabilizer) -> None:
    if g.pauli.sign == -1:
        g.flip ^= 1
        g.pauli.sign = 1
    elif g.pauli.sign != 1:
        raise AssertionError("stabilizer with imaginary sign")


def memory(code: ColorCode, rounds: int, basis: str = "Z") -> LogicalCircuit:
    """Prepare, ``rounds`` syndrome rounds, measure: the paper's memory experiment."""
    return LogicalCircuit(code).prepare(0, basis).syndrome(rounds=rounds).measure(0, basis)
