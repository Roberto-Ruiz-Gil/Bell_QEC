"""Frontier decoding: a pruned ordered dynamic program over a detector error model.

After Leverrier and Urbanke, "Approximating optimal decoding of quantum LDPC
codes with narrow frontiers" (arXiv:2606.20513), which Quantinuum ran in
streaming form on the colour-code memory data of Lavasani et al. (2026). See
``docs/frontier.md`` for how it works and how it compares with the lookup
decoder.

The DEM is read as a list of independent fault columns ``(detectors,
observables, p)`` (``decoder.dem_faults``). They are visited one at a time in
a fixed order. After each column the decoder holds a *frontier*: a table
from boundary state to probability mass, where a boundary state is

* ``q``: the syndrome still to be explained, i.e. the observed detector bits
  XOR those flipped by the faults chosen so far, and
* ``lam``: the observable flips of the faults chosen so far.

Every state branches on "this fault happened / did not". A detector whose
last column has been visited is *completed*: a state that leaves it
unexplained is dropped. States with equal ``(q, lam)`` have the same possible
futures, so they are merged by adding their masses. Merging sums over
equivalent errors, so the decoder estimates the most likely logical *class*,
not the most likely error. Without pruning this is exact maximum-likelihood
decoding. With pruning it keeps the states whose mass, times a guess of how
easily the remaining columns can explain ``q``, is within ``delta`` (in log
units) of the best, and at most ``max_states`` of them.

Hyperedges (colour-code faults flipping three or more detectors) and
cross-block faults after transversal gates need no special handling: a
column is just a detector bitset.
"""

import math
from dataclasses import dataclass

import numpy as np
import stim

from color_code.decoder import dem_faults, detector_key


def _bits(mask: int) -> list[int]:
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


@dataclass
class FrontierResult:
    #: Predicted observable-flip mask (bit k = observable k).
    flips: int
    #: Retained log probability mass of each logical class reached, keyed by
    #: observable-flip mask. Unnormalised: compare classes, not shots.
    class_log_mass: dict[int, float]
    #: Largest and mean frontier size over the columns.
    peak: int
    mean: float
    #: True if pruning discarded every state consistent with the syndrome.
    empty: bool = False

    def posterior(self) -> dict[int, float]:
        """Normalised probability of each retained class."""
        top = max(self.class_log_mass.values())
        w = {c: math.exp(m - top) for c, m in self.class_log_mass.items()}
        z = sum(w.values())
        return {c: v / z for c, v in w.items()}


class _Order:
    """One column order with everything a decode pass needs, precomputed.

    Per step: the key XOR of the fault, its probability, the detectors it
    completes, the active detectors afterwards, the per-detector look-ahead
    ratios that change, and (``single_lookahead``) the table
    ``{pattern on the active detectors: total probability of the unvisited
    faults that flip exactly that pattern there}``.
    """

    def __init__(self, cols: list[tuple[int, int, float]], k: int, single_lookahead: bool = True):
        self.k = k
        self.steps = []
        started = done = 0
        last = {}
        touching: dict[int, list[int]] = {}
        for t, (det, _, _) in enumerate(cols):
            for i in _bits(det):
                last[i] = t
                touching.setdefault(i, []).append(t)
        completes = [0] * len(cols)
        for i, t in last.items():
            completes[t] |= 1 << i
        # eta_i = prod over the unvisited columns touching detector i of (1 - 2p):
        # the parity moment of what the rest of the DEM can still flip on row i.
        eta = {}
        for det, _, p in cols:
            for i in _bits(det):
                eta[i] = eta.get(i, 1.0) * (1.0 - 2.0 * p)
        for t, (det, obs, p) in enumerate(cols):
            started |= det
            done |= completes[t]
            active = started & ~done
            updates = []
            for i in _bits(det):
                eta[i] = eta[i] / (1.0 - 2.0 * p) if abs(1.0 - 2.0 * p) > 1e-12 else 1.0
                if not (completes[t] >> i) & 1:
                    e = min(max(eta[i], -1.0 + 1e-15), 1.0 - 1e-15)
                    # Pr(rest flips row i) / Pr(rest leaves it).
                    updates.append((i, (1.0 - e) / (1.0 + e)))
            single = {}
            if single_lookahead:
                future = {u for i in _bits(active) for u in touching[i] if u > t}
                for u in future:
                    pattern = cols[u][0] & active
                    single[pattern] = single.get(pattern, 0.0) + cols[u][2]
            self.steps.append((
                (det << k) | obs,          # what the fault XORs into a state key
                p,
                completes[t] << k,         # completed detectors, in key position
                active,
                tuple(updates),
                single,
            ))


class FrontierDecoder:
    """Approximate maximum-likelihood decoder for a stim detector error model.

    ``delta`` is the score gap kept (natural-log units; ``None`` disables
    pruning, which is exact and only practical for small circuits),
    ``max_states`` a hard cap on the frontier, ``alpha`` the weight of the
    look-ahead score.

    ``single_lookahead`` (on by default; not in the paper) makes the
    look-ahead also credit a residual that one unvisited fault explains by
    itself. The paper's per-detector score treats active detectors as
    independent, so a residual left for a fault that flips many detectors at
    once (six, for some SWAP-superdense faults) looks almost impossible and
    is pruned: a single fault is then misdecoded. See docs/frontier.md.

    ``committee=True`` also decodes in the backward deadline order and keeps
    the class with more retained mass, as in the paper's simulations.
    """

    def __init__(self, dem: stim.DetectorErrorModel | None = None, *, delta: float | None = 8.0,
                 max_states: int = 256, alpha: float = 0.8, single_lookahead: bool = True,
                 committee: bool = False, faults: dict[tuple[int, int], float] | None = None,
                 num_observables: int | None = None):
        if faults is None:
            faults = dem_faults(dem)
            num_observables = dem.num_observables
        if num_observables is None:
            num_observables = max((o.bit_length() for _, o in faults), default=0)
        self.k = num_observables
        self.delta, self.max_states, self.alpha = delta, max_states, alpha
        cols = [(det, obs, p) for (det, obs), p in faults.items() if 0.0 < p < 1.0]
        natural = natural_order(cols)
        lookahead = single_lookahead and delta is not None
        self.orders = [_Order(deadline_order(natural), self.k, lookahead)]
        if committee:
            backward = deadline_order(natural[::-1])
            self.orders.append(_Order(backward, self.k, lookahead))
        self.n_columns = len(cols)
        self._cache: dict[int, int] = {}

    # -- decoding -----------------------------------------------------------

    def decode(self, dets: np.ndarray) -> int:
        """Predicted observable-flip mask for one shot's detector bits."""
        return self.decode_syndrome(detector_key(dets)).flips

    def decode_batch(self, dets: np.ndarray) -> np.ndarray:
        """``decode`` for each row; repeated syndromes are decoded once."""
        out = np.empty(len(dets), dtype=np.int64)
        for n, row in enumerate(dets):
            key = detector_key(row)
            if key not in self._cache:
                self._cache[key] = self.decode_syndrome(key).flips
            out[n] = self._cache[key]
        return out

    def decode_syndrome(self, syndrome: int) -> FrontierResult:
        """Full result for a syndrome given as an int (bit i = detector i)."""
        results = [self._run(order, syndrome) for order in self.orders]
        best = max(results, key=lambda r: max(r.class_log_mass.values(), default=-math.inf))
        return best

    def _run(self, order: _Order, syndrome: int) -> FrontierResult:
        k, delta, cap, alpha = self.k, self.delta, self.max_states, self.alpha
        frontier = {syndrome << k: 1.0}
        log_scale = 0.0               # masses are stored divided by exp(log_scale)
        ratio: dict[int, float] = {}   # look-ahead ratio per active detector
        peak, total = 1, 0
        lam_mask = (1 << k) - 1
        for flip, p, completed, active, updates, single in order.steps:
            q0, q1 = 1.0 - p, p
            new: dict[int, float] = {}
            for key, mass in frontier.items():
                if not key & completed:
                    new[key] = new.get(key, 0.0) + mass * q0
                key ^= flip
                if not key & completed:
                    new[key] = new.get(key, 0.0) + mass * q1
            for i, r in updates:
                ratio[i] = r
            if not new:
                return FrontierResult(0, {}, peak, total / max(len(order.steps), 1), empty=True)
            if delta is not None and len(new) > 1:
                scored = []
                for key, mass in new.items():
                    residual = (key >> k) & active
                    if residual:
                        # Paper: rows independent. Plus: one future fault explains it all.
                        look = 1.0
                        for i in _bits(residual):
                            look *= ratio[i]
                        look = max(look, single.get(residual, 0.0))
                        scored.append((mass * look ** alpha, key, mass))
                    else:
                        scored.append((mass, key, mass))
                cut = max(s for s, _, _ in scored) * math.exp(-delta)
                kept = [x for x in scored if x[0] >= cut]
                if len(kept) > cap:
                    kept.sort(key=lambda x: -x[0])
                    kept = kept[:cap]
                new = {key: mass for _, key, mass in kept}
            top = max(new.values())
            if top < 1e-200 or top > 1e200:
                log_scale += math.log(top)
                new = {key: mass / top for key, mass in new.items()}
            frontier = new
            peak = max(peak, len(frontier))
            total += len(frontier)
        classes: dict[int, float] = {}
        for key, mass in frontier.items():
            # Every detector a column touches is completed by now; a residual
            # left on a detector no column touches cannot be explained.
            if key >> k == 0:
                classes[key & lam_mask] = classes.get(key & lam_mask, 0.0) + mass
        log_mass = {c: math.log(m) + log_scale for c, m in classes.items() if m > 0}
        mean = total / max(len(order.steps), 1)
        if not log_mass:
            return FrontierResult(0, {}, peak, mean, empty=True)
        return FrontierResult(max(log_mass, key=log_mass.get), log_mass, peak, mean)


# -- column orders --------------------------------------------------------------


def natural_order(cols: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """Columns in time order: by the last, then first, detector they touch.

    Detectors are numbered in the order the program records them, which is
    time order, so this stands in for "the order the faults happen". Columns
    touching no detector (undetectable flips) go last.
    """
    def key(c):
        b = _bits(c[0])
        return (b[-1], b[0]) if b else (math.inf, math.inf)
    return sorted(cols, key=key)


def deadline_order(cols: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """Leverrier-Urbanke deadline order (their Alg. 2) from a natural order.

    With f_i, d_i the first and last natural position touching detector i,
    columns are sorted by (min d_i, max d_i, min f_i, position) over their
    detectors: a column goes as early as the earliest detector it can help
    close, so detectors complete early and the boundary stays small.
    """
    first, last = {}, {}
    for r, (det, _, _) in enumerate(cols):
        for i in _bits(det):
            first.setdefault(i, r)
            last[i] = r

    def key(item):
        r, (det, _, _) = item
        rows = _bits(det)
        if not rows:
            return (math.inf, math.inf, math.inf, r)
        return (min(last[i] for i in rows), max(last[i] for i in rows), min(first[i] for i in rows), r)

    return [c for _, c in sorted(enumerate(cols), key=key)]


def boundary_widths(dem: stim.DetectorErrorModel) -> list[int]:
    """Number of active detectors after each column of the forward deadline order.

    The exact (unpruned) frontier has at most 2^(width + observables) states,
    so this bounds what exact decoding costs; pruning keeps far fewer.
    """
    cols = deadline_order(natural_order([(d, o, p) for (d, o), p in dem_faults(dem).items()]))
    last = {}
    for t, (det, _, _) in enumerate(cols):
        for i in _bits(det):
            last[i] = t
    widths, started, done = [], 0, 0
    for t, (det, _, _) in enumerate(cols):
        started |= det
        done |= sum(1 << i for i in _bits(det) if last[i] == t)
        widths.append(bin(started & ~done).count("1"))
    return widths
