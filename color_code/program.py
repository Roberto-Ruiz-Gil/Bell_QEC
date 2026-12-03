"""A backend-agnostic physical program: gates on qubit slots, plus the
parities of measurements that make up detectors and logical observables.

Gadgets append operations to a ``Program``; ``stim_backend`` and
``guppy_backend`` lower the same ``Program``, so the circuit that is
simulated and decoded is the circuit that runs.

Measurement parities are kept as Python ints used as bitsets over
measurement indices (bit k = the k-th measurement), so XOR of two parities is
``a ^ b``.

Pauli frame
-----------
The SWAP-superdense round ends with an X correction on half of the face's
data qubits, conditioned on the Z-ancilla outcome. As on Helios, it is never
applied as a gate: the program tracks it as a Pauli frame. Each slot carries
an X part and a Z part, each a bitset of measurements whose parity says
whether that Pauli is pending on the slot. The frame propagates through the
Clifford gates, and every recorded outcome is reported *frame-corrected*: a Z
measurement's value is the raw bit XOR the parity of the slot's X frame.
Detectors and observables are built from corrected values, so a backend only
has to report raw bits.
"""

from dataclasses import dataclass, field


def bits(mask: int) -> list[int]:
    """Indices of the set bits of ``mask``, ascending."""
    out, k = [], 0
    while mask:
        if mask & 1:
            out.append(k)
        mask >>= 1
        k += 1
    return out


@dataclass(frozen=True)
class Op:
    #: One of R, RX, H, S, S_DAG, CX, CZ, M, MX, TICK.
    name: str
    targets: tuple[int, ...] = ()


@dataclass(frozen=True)
class Detector:
    #: Bitset of raw measurement indices whose parity is 0 without faults.
    mask: int
    #: (x, y, t) for plotting / decoders; x, y the face centre, t the round.
    coords: tuple[float, ...] = ()
    #: e.g. "X", "Z", "flag".
    kind: str = ""
    #: Logical block whose check (or flag) this detector watches.
    block: int = 0


@dataclass
class Program:
    ops: list[Op] = field(default_factory=list)
    n_meas: int = 0
    detectors: list[Detector] = field(default_factory=list)
    #: Bitsets of raw measurements, one per logical observable: a parity of
    #: logical readouts that is deterministic without faults.
    observables: list[int] = field(default_factory=list)
    #: The noiseless value of each observable (a logical outcome can be -1).
    observable_expected: list[int] = field(default_factory=list)
    #: Every destructive logical readout, deterministic or not, in program
    #: order: (block, basis, bitset of raw measurements).
    logical_readouts: list[tuple[int, str, int]] = field(default_factory=list)
    #: Labels of each measurement, for reading Guppy output.
    meas_labels: list[str] = field(default_factory=list)
    #: Pauli frame per slot: slot -> [x_mask, z_mask].
    frame: dict[int, list[int]] = field(default_factory=dict)
    #: Slots currently holding a live qubit, and slots free for reuse.
    live: set[int] = field(default_factory=set)
    _next_slot: int = 0
    _free: list[int] = field(default_factory=list)

    # ----- slots -----------------------------------------------------------

    def alloc(self) -> int:
        """A free slot (lowest first). It holds no qubit until reset."""
        if self._free:
            self._free.sort()
            return self._free.pop(0)
        self._next_slot += 1
        return self._next_slot - 1

    def alloc_many(self, n: int) -> list[int]:
        return [self.alloc() for _ in range(n)]

    def _release(self, slot: int) -> None:
        self.live.discard(slot)
        self.frame.pop(slot, None)
        self._free.append(slot)

    @property
    def n_slots(self) -> int:
        return self._next_slot

    # ----- gates -----------------------------------------------------------

    def _fr(self, s: int) -> list[int]:
        return self.frame.setdefault(s, [0, 0])

    def reset(self, *slots: int, basis: str = "Z") -> None:
        for s in slots:
            if s in self.live:
                raise ValueError(f"slot {s} reset while live")
            self.live.add(s)
            self.frame[s] = [0, 0]
        self.ops.append(Op("R" if basis == "Z" else "RX", slots))

    def h(self, *slots: int) -> None:
        for s in slots:
            f = self._fr(s)
            f[0], f[1] = f[1], f[0]
        self.ops.append(Op("H", slots))

    def s(self, *slots: int, dagger: bool = False) -> None:
        """S (or S-dagger). Either maps a pending X to Y = XZ in the frame."""
        for sl in slots:
            f = self._fr(sl)
            f[1] ^= f[0]
        self.ops.append(Op("S_DAG" if dagger else "S", slots))

    def cx(self, *pairs: tuple[int, int]) -> None:
        flat = []
        for c, t in pairs:
            fc, ft = self._fr(c), self._fr(t)
            ft[0] ^= fc[0]
            fc[1] ^= ft[1]
            flat += [c, t]
        self.ops.append(Op("CX", tuple(flat)))

    def cz(self, *pairs: tuple[int, int]) -> None:
        flat = []
        for a, b in pairs:
            fa, fb = self._fr(a), self._fr(b)
            fa[1] ^= fb[0]
            fb[1] ^= fa[0]
            flat += [a, b]
        self.ops.append(Op("CZ", tuple(flat)))

    def measure(self, *slots: int, basis: str = "Z", labels: tuple[str, ...] = ()) -> list[int]:
        """Destructively measure ``slots``; returns each outcome's corrected-value bitset.

        The slots are freed for reuse.
        """
        out = []
        for i, s in enumerate(slots):
            fx, fz = self._fr(s)
            flip = fx if basis == "Z" else fz
            out.append((1 << self.n_meas) ^ flip)
            self.meas_labels.append(labels[i] if labels else f"m{self.n_meas}")
            self.n_meas += 1
            self._release(s)
        self.ops.append(Op("M" if basis == "Z" else "MX", slots))
        return out

    def frame_x(self, condition: int, *slots: int) -> None:
        """Virtually apply X on ``slots`` if the parity ``condition`` is 1."""
        for s in slots:
            self._fr(s)[0] ^= condition

    def frame_z(self, condition: int, *slots: int) -> None:
        for s in slots:
            self._fr(s)[1] ^= condition

    def tick(self) -> None:
        if self.ops and self.ops[-1].name != "TICK":
            self.ops.append(Op("TICK"))

    # ----- annotations -----------------------------------------------------

    def detector(self, mask: int, coords: tuple[float, ...] = (), kind: str = "",
                 block: int = 0) -> None:
        if mask == 0:
            raise ValueError("empty detector")
        self.detectors.append(Detector(mask, coords, kind, block))

    def observable(self, mask: int, expected: int = 0) -> int:
        self.observables.append(mask)
        self.observable_expected.append(expected)
        return len(self.observables) - 1

    # ----- post-processing of raw shots ------------------------------------

    def detector_bits(self, raw: list[int]) -> list[int]:
        """Detector outcomes of one shot of raw measurement bits."""
        return [_parity(d.mask, raw) for d in self.detectors]

    def observable_bits(self, raw: list[int]) -> list[int]:
        """Observable flips of one shot: 0 when the observable has its noiseless value.

        Same convention as detectors and as stim's samplers, so decoder
        predictions apply directly.
        """
        return [_parity(m, raw) ^ e for m, e in zip(self.observables, self.observable_expected)]

    def readout_values(self, raw: list[int]) -> list[int]:
        """Frame-corrected logical readout bits of one shot (1 = eigenvalue -1)."""
        return [_parity(m, raw) for _, _, m in self.logical_readouts]


def _parity(mask: int, raw: list[int]) -> int:
    return sum(raw[k] for k in bits(mask)) & 1
