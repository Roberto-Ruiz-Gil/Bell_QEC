"""Logical gadgets on colour-code blocks, after Lavasani et al. (Quantinuum 2026).

- ``prepare``: logical |0> (|+>) from a product state and one round of
  Bell-flag measurements of the X (Z) checks (paper Fig. 8a).
- ``syndrome_round``: every X and Z check measured at once with the
  SWAP-superdense circuit (paper Fig. 1b), or the plain superdense circuit it
  is derived from (Fig. 8b) with ``swap=False``.
- ``measure``: transversal destructive readout of every data qubit.

Each gadget acts on a list of blocks in parallel, appending to one
``Program``. A ``Block`` remembers where its data qubits currently live
(SWAP-superdense moves them onto former ancillas), how many superdense rounds
it has had (the wire assignment cycles with period 3), and the last known
value of every check, from which detectors are built.

Wire assignments (hexagon position -> circuit wire), read off the paper's
figures; a 4-qubit face simply has no qubit on two of the six wires.
"""

from dataclasses import dataclass, field
from typing import Sequence

from color_code.code import ColorCode
from color_code.program import Program

#: Fig. 1b, ``round % 3`` -> {position: wire}. Wires a, b, c talk to the
#: X-ancilla (A, prepared in |+>), d, e, f to the Z-ancilla (B, in |0>).
SUPERDENSE_WIRES = (
    {"TL": "c", "TR": "e", "R": "b", "BR": "f", "BL": "a", "L": "d"},
    {"TL": "b", "TR": "f", "R": "a", "BR": "d", "BL": "c", "L": "e"},
    {"TL": "a", "TR": "d", "R": "c", "BR": "e", "BL": "b", "L": "f"},
)
#: Fig. 8a. a, b, c couple to the syndrome qubit A, d, e, f to the flag B.
BELL_FLAG_WIRES = {"TL": "d", "TR": "b", "R": "f", "BR": "a", "BL": "e", "L": "c"}


@dataclass
class Block:
    code: ColorCode
    #: data qubit -> slot currently holding it.
    data: list[int]
    #: SWAP-superdense rounds so far; selects SUPERDENSE_WIRES[rounds % 3].
    rounds: int = 0
    #: (basis, face) -> bitset whose parity is the check's last value, or
    #: None if it has not been fixed yet (random until first measured).
    last: dict[tuple[str, int], int | None] = field(default_factory=dict)
    #: Time coordinate for detectors: increments with every check round.
    t: int = 0

    def wires(self, face: int, table: dict[str, str]) -> dict[str, int]:
        """Wire letter -> slot of the face's data qubit on that wire (now)."""
        return {table[pos]: self.data[q]
                for pos, q in self.code.face_positions[face].items()}

    def wire_qubits(self, face: int, table: dict[str, str]) -> dict[str, int]:
        """Wire letter -> the face's data qubit on that wire."""
        return {table[pos]: q for pos, q in self.code.face_positions[face].items()}

    def center(self, face: int) -> tuple[float, float]:
        return self.code.faces[face].center

    def record(self, prog: Program, basis: str, face: int, value: int, kind: str = "") -> None:
        """Note a new value of a check, emitting a detector if the old one is known."""
        old = self.last.get((basis, face))
        if old is not None:
            prog.detector(old ^ value, (*self.center(face), self.t), kind or basis)
        self.last[(basis, face)] = value


def prepare(prog: Program, codes: Sequence[ColorCode], basis: str = "Z") -> list[Block]:
    """Logical |0> (``basis="Z"``) or |+> (``"X"``) on one new block per code.

    All data qubits start in |0> (|+>), which fixes every Z (X) check to +1
    and the logical Z (X) to +1. One Bell-flag round then measures the other
    checks. Their outcomes are random: they become the reference that the
    first syndrome round is compared with (the "Pauli frame" of the paper).
    The flags are deterministic and each gives a detector.
    """
    blocks = []
    for code in codes:
        data = prog.alloc_many(code.n)
        b = Block(code, data)
        for f in range(code.n_faces):
            b.last[(basis, f)] = 0
        blocks.append(b)
    other = "X" if basis == "Z" else "Z"
    bell_flag_round(prog, blocks, other, reset_data=basis)
    return blocks


def bell_flag_round(prog: Program, blocks: Sequence[Block], check: str,
                    reset_data: str | None = None) -> None:
    """Measure every ``check``-type ("X" or "Z") face check with the Bell-flag circuit.

    Per face, with syndrome qubit A and flag B (Fig. 8a)::

        A, B <- |+>;  CZ(A,B);  H(A)                # A, B in a Bell state
        CZ(A,a) CZ(B,f);  CZ(A,b) CZ(B,e);  CZ(A,c) CZ(B,d)
        H(B);  CZ(A,B);  measure A, B in X

    A's outcome is the Z check; B's is a flag, deterministically 0. For X
    checks, every data qubit gets an H before and after (here in the layers
    of H(A) and H(B), when data are otherwise idle). ``reset_data`` resets
    the data in that basis in the first layer (for state preparation).
    """
    plan = []  # (block, face, A, B, wires)
    for b in blocks:
        for f in range(b.code.n_faces):
            a_, b_ = prog.alloc(), prog.alloc()
            plan.append((b, f, a_, b_, b.wires(f, BELL_FLAG_WIRES)))
    data = [s for b in blocks for s in b.data]
    hx = data if check == "X" else []

    if reset_data:
        prog.reset(*data, basis=reset_data)
    prog.reset(*[s for _, _, A, B, _ in plan for s in (A, B)], basis="X")
    prog.tick()
    prog.cz(*[(A, B) for _, _, A, B, _ in plan])
    prog.tick()
    prog.h(*[A for _, _, A, _, _ in plan], *hx)
    prog.tick()
    for wa, wb in (("a", "f"), ("b", "e"), ("c", "d")):
        pairs = []
        for _, _, A, B, w in plan:
            if wa in w:
                pairs.append((A, w[wa]))
            if wb in w:
                pairs.append((B, w[wb]))
        prog.cz(*pairs)
        prog.tick()
    prog.h(*[B for _, _, _, B, _ in plan], *hx)
    prog.tick()
    prog.cz(*[(A, B) for _, _, A, B, _ in plan])
    prog.tick()
    slots = [s for _, _, A, B, _ in plan for s in (A, B)]
    labels = [f"bellflag:{check}{f}:{r}" for _, f, _, _, _ in plan for r in ("syn", "flag")]
    out = prog.measure(*slots, basis="X", labels=tuple(labels))
    prog.tick()
    for i, (b, f, _, _, _) in enumerate(plan):
        syn, flag = out[2 * i], out[2 * i + 1]
        b.record(prog, check, f, syn)
        prog.detector(flag, (*b.center(f), b.t), "flag")
    for b in {id(b): b for b, *_ in plan}.values():
        b.t += 1


def syndrome_round(prog: Program, blocks: Sequence[Block], swap: bool = True) -> None:
    """Measure every X and Z check of ``blocks`` once with the superdense circuit.

    Per face, with ancillas A (X check) and B (Z check) (Figs. 1b, 8b)::

        A <- |+>, B <- |0>;  CX(A,B)                      # Bell pair
        CX(a,A) CX(f,B);  CX(b,A) CX(e,B)                 # data -> ancillas
        [CX(c,A) CX(d,B);]  CX(A,c) CX(B,d)               # swap=True: SWAP by relabelling
        CX(A,b) CX(B,e);  CX(A,a) CX(B,f)                 # ancillas -> data
        CX(A,B);  measure A in X (= X check), B in Z (= Z check)
        Pauli frame: X on d, e, f if B reads 1

    With ``swap=True`` the pair CX(c,A) CX(A,c) is replaced by CX(A,c)
    followed by a SWAP, and the SWAP is done in software: data qubit c now
    lives in A's slot, and c's old slot plays A for the rest of the round
    (likewise d and B). Each round, the qubits on wires c and d move onto
    fresh ancillas, and their old slots are measured and reset: a leakage
    reduction unit at no gate cost. The wire assignment cycles through three
    tables so every qubit is eventually on wire c or d.
    """
    # [block, face, A, B, wire -> data qubit]; A and B change slot at the swap.
    # Wires name data *qubits*, resolved to slots at each gate, because a
    # swap in one face moves a qubit that neighbouring faces also touch.
    plan = []
    for b in blocks:
        table = SUPERDENSE_WIRES[b.rounds % 3]
        for f in range(b.code.n_faces):
            plan.append([b, f, prog.alloc(), prog.alloc(), b.wire_qubits(f, table)])

    def layer(gates):
        prog.cx(*gates)
        prog.tick()

    prog.reset(*[p[2] for p in plan], basis="X")
    prog.reset(*[p[3] for p in plan], basis="Z")
    prog.tick()
    layer([(p[2], p[3]) for p in plan])

    def both(wa, wb, into_ancilla):
        pairs = []
        for b, _, A, B, w in plan:
            for anc, wire in ((A, wa), (B, wb)):
                if wire in w:
                    d = b.data[w[wire]]
                    pairs.append((d, anc) if into_ancilla else (anc, d))
        layer(pairs)

    both("a", "f", True)
    both("b", "e", True)
    if not swap:
        both("c", "d", True)
    both("c", "d", False)
    if swap:
        for p in plan:
            b, _, _, _, w = p
            for idx, wire in ((2, "c"), (3, "d")):
                if wire in w:
                    q = w[wire]
                    # data qubit q moves into the ancilla's slot; its old
                    # slot carries the ancilla for the rest of the round
                    b.data[q], p[idx] = p[idx], b.data[q]
    both("b", "e", False)
    both("a", "f", False)
    layer([(p[2], p[3]) for p in plan])

    xs = prog.measure(*[p[2] for p in plan], basis="X",
                      labels=tuple(f"sd:X{p[1]}" for p in plan))
    zs = prog.measure(*[p[3] for p in plan], basis="Z",
                      labels=tuple(f"sd:Z{p[1]}" for p in plan))
    prog.tick()
    for p, mx, mz in zip(plan, xs, zs):
        b, f, _, _, w = p
        b.record(prog, "X", f, mx)
        b.record(prog, "Z", f, mz)
        prog.frame_x(mz, *[b.data[w[x]] for x in "def" if x in w])
    for b in {id(p[0]): p[0] for p in plan}.values():
        b.rounds += 1
        b.t += 1


def measure(prog: Program, blocks: Sequence[Block], basis: str = "Z") -> list[int]:
    """Measure every data qubit in ``basis``; returns one observable index per block.

    The checks of that basis are recomputed from the data outcomes and
    compared with the last round (final detectors); the logical is the parity
    over ``code.logical``.
    """
    obs = []
    for b in blocks:
        out = prog.measure(*b.data, basis=basis,
                           labels=tuple(f"data:{basis}{q}" for q in range(b.code.n)))
        for f, face in enumerate(b.code.faces):
            v = 0
            for q in face.qubits:
                v ^= out[q]
            b.record(prog, basis, f, v)
        lg = 0
        for q in b.code.logical:
            lg ^= out[q]
        obs.append(prog.observable(lg))
        b.t += 1
    prog.tick()
    return obs
