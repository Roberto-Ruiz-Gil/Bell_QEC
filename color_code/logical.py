"""Logical circuits on colour-code blocks.

A ``LogicalCircuit`` is a list of logical operations on numbered blocks; it
knows nothing about circuits. ``compile`` expands it into a ``Program`` of
physical gates with detectors and observables, which the stim and Guppy
backends lower. For now the operations are the first two the paper needs,
encoded state preparation and syndrome extraction, plus the transversal
readout that ends every experiment::

    lc = LogicalCircuit(steane(), n_blocks=1)
    lc.prepare(0, "Z")
    lc.syndrome(rounds=3)
    lc.measure(0, "Z")
    prog = lc.compile()
"""

from dataclasses import dataclass, field

from color_code.code import ColorCode
from color_code.gadgets import measure, prepare, syndrome_round
from color_code.program import Program


@dataclass
class LogicalCircuit:
    code: ColorCode
    n_blocks: int = 1
    #: ("prepare", (block,), basis) | ("syndrome", blocks, None) | ("measure", (block,), basis)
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

    def measure(self, block: int, basis: str = "Z") -> "LogicalCircuit":
        """Destructive transversal readout of the logical in ``basis``."""
        self.ops.append(("measure", (block,), basis))
        return self

    def compile(self, swap: bool = True) -> Program:
        """The physical program; ``swap=False`` uses the plain superdense circuit.

        Observable k is the k-th logical readout, in circuit order.
        """
        prog, blocks = Program(), {}
        for kind, which, basis in self.ops:
            if kind == "prepare":
                (i,) = which
                if i in blocks:
                    raise ValueError(f"block {i} prepared twice")
                (blocks[i],) = prepare(prog, [self.code], basis)
            elif kind == "syndrome":
                syndrome_round(prog, [blocks[i] for i in which], swap=swap)
            elif kind == "measure":
                (i,) = which
                measure(prog, [blocks.pop(i)], basis)
            else:
                raise ValueError(kind)
        return prog


def memory(code: ColorCode, rounds: int, basis: str = "Z") -> LogicalCircuit:
    """Prepare, ``rounds`` syndrome rounds, measure: the paper's memory experiment."""
    return LogicalCircuit(code).prepare(0, basis).syndrome(rounds=rounds).measure(0, basis)
