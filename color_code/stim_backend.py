"""Lower a ``Program`` to a ``stim.Circuit`` with circuit-level Pauli noise."""

from dataclasses import dataclass

import stim

from color_code.program import Program, bits


@dataclass(frozen=True)
class Noise:
    """Uniform circuit-level depolarising noise.

    ``p2`` after every two-qubit gate, ``p1`` after every one-qubit gate,
    ``p_meas`` flips each outcome, ``p_reset`` flips each prepared state,
    ``p_idle`` depolarises every live qubit idle in a layer (memory error).
    """

    p1: float = 0.0
    p2: float = 0.0
    p_meas: float = 0.0
    p_reset: float = 0.0
    p_idle: float = 0.0

    @classmethod
    def uniform(cls, p: float, idle: float | None = None) -> "Noise":
        """Every location fails with probability ``p`` (idle ``p / 10`` by default)."""
        return cls(p, p, p, p, p / 10 if idle is None else idle)

    @property
    def noiseless(self) -> bool:
        return not any((self.p1, self.p2, self.p_meas, self.p_reset, self.p_idle))


def to_stim(prog: Program, noise: Noise = Noise()) -> stim.Circuit:
    c = stim.Circuit()
    live: set[int] = set()
    touched: set[int] = set()
    n_meas = 0
    # Annotations are placed after the measurement that completes them.
    det_at: dict[int, list] = {}
    for d in prog.detectors:
        det_at.setdefault(max(bits(d.mask)), []).append(d)
    obs_at: dict[int, list[tuple[int, int]]] = {}
    for i, m in enumerate(prog.observables):
        obs_at.setdefault(max(bits(m)), []).append((i, m))

    def rec(mask: int) -> list[stim.GateTarget]:
        return [stim.target_rec(k - n_meas) for k in bits(mask)]

    for op in prog.ops:
        t = list(op.targets)
        if op.name == "TICK":
            idle = sorted(live - touched)
            if noise.p_idle and idle:
                c.append("DEPOLARIZE1", idle, noise.p_idle)
            c.append("TICK")
            touched.clear()
            continue
        touched.update(t)
        if op.name in ("R", "RX"):
            c.append(op.name, t)
            live.update(t)
            if noise.p_reset:
                c.append("X_ERROR" if op.name == "R" else "Z_ERROR", t, noise.p_reset)
        elif op.name in ("H", "S", "S_DAG"):
            c.append(op.name, t)
            if noise.p1:
                c.append("DEPOLARIZE1", t, noise.p1)
        elif op.name in ("CX", "CZ"):
            c.append(op.name, t)
            if noise.p2:
                c.append("DEPOLARIZE2", t, noise.p2)
        elif op.name in ("M", "MX"):
            if noise.p_meas:
                c.append("X_ERROR" if op.name == "M" else "Z_ERROR", t, noise.p_meas)
            c.append(op.name, t)
            live.difference_update(t)
            first = n_meas
            n_meas += len(t)
            for k in range(first, n_meas):
                for d in det_at.get(k, ()):
                    c.append("DETECTOR", rec(d.mask), d.coords)
                for i, m in obs_at.get(k, ()):
                    c.append("OBSERVABLE_INCLUDE", rec(m), i)
        else:
            raise ValueError(op.name)
    return c
