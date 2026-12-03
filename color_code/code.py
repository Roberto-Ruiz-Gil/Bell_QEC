"""Triangular colour codes embedded in the honeycomb lattice.

The syndrome circuits of Lavasani et al. (Quantinuum 2026) assign each data
qubit of a face to one of the six vertex *positions* of a flat-top hexagon
(R, TR, TL, L, BL, BR), and the wire a qubit plays in the circuit is a fixed
function of that position. A code is therefore given here by data-qubit
coordinates on the honeycomb lattice plus, for each face, the centre of the
hexagon it was cut from. The position of a qubit in a face is the direction
from the hexagon centre to the qubit.

Boundary faces of a triangular code keep only 4 of the 6 vertices of their
hexagon; the circuits drop the wires of the two missing positions.
"""

from dataclasses import dataclass
from functools import cached_property
import math

#: Vertices of a flat-top hexagon, counter-clockwise from 0 degrees.
POSITIONS = ("R", "TR", "TL", "L", "BL", "BR")
#: The honeycomb is bipartite: R, TL and BL vertices of every hexagon lie on
#: one sublattice, L, TR and BR on the other. A qubit keeps its sublattice in
#: every face it belongs to, which is what makes the per-face schedules of all
#: faces run in parallel without two faces touching a qubit at once.
SUBLATTICE = {"R": 0, "TL": 0, "BL": 0, "L": 1, "TR": 1, "BR": 1}

H = math.sqrt(3) / 2


@dataclass(frozen=True)
class Face:
    #: Centre of the honeycomb hexagon this face was cut from.
    center: tuple[float, float]
    #: Data qubits of the face (4 on a boundary, 6 in the bulk).
    qubits: tuple[int, ...]


@dataclass(frozen=True)
class ColorCode:
    """A self-dual CSS colour code: every face carries an X and a Z check."""

    name: str
    distance: int
    coords: tuple[tuple[float, float], ...]
    faces: tuple[Face, ...]
    #: Support of a minimum-weight logical; X and Z logicals share it.
    logical: tuple[int, ...]

    def __post_init__(self) -> None:
        self.check()

    @property
    def n(self) -> int:
        return len(self.coords)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def position(self, face: int, qubit: int) -> str:
        """Hexagon position of ``qubit`` in ``face``."""
        (cx, cy), (x, y) = self.faces[face].center, self.coords[qubit]
        if abs(math.hypot(x - cx, y - cy) - 1) > 1e-9:
            raise ValueError(f"qubit {qubit} is not a vertex of face {face}'s hexagon")
        k = round(math.degrees(math.atan2(y - cy, x - cx)) / 60) % 6
        return POSITIONS[k]

    @cached_property
    def face_positions(self) -> tuple[dict[str, int], ...]:
        """For each face, hexagon position -> data qubit (missing positions absent)."""
        return tuple({self.position(f, q): q for q in face.qubits}
                     for f, face in enumerate(self.faces))

    @cached_property
    def s_split(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """(alpha, beta): S on alpha and S-dagger on beta is the logical S.

        alpha and beta 2-colour the qubits so that neighbours around every
        face's boundary differ, which puts half of every face on each side.
        Then each X check maps to +X_f Z_f (a stabilizer), and the logical X
        (support L) maps to i^(|L & alpha| - |L & beta|) X Z: logical S
        when that exponent is 1 mod 4. The colours are swapped to make it so.
        For the Steane code: alpha = {0, 2, 4, 6}, beta = {1, 3, 5}.
        """
        adj: dict[int, set[int]] = {q: set() for q in range(self.n)}
        for f, face in enumerate(self.faces):
            cx, cy = face.center
            ring = sorted(face.qubits, key=lambda q: math.atan2(self.coords[q][1] - cy,
                                                               self.coords[q][0] - cx))
            for a, b in zip(ring, ring[1:] + ring[:1]):
                adj[a].add(b)
                adj[b].add(a)
        colour: dict[int, int] = {}
        for start in range(self.n):
            if start in colour:
                continue
            colour[start], stack = 0, [start]
            while stack:
                q = stack.pop()
                for r in adj[q]:
                    if r not in colour:
                        colour[r] = 1 - colour[q]
                        stack.append(r)
                    elif colour[r] == colour[q]:
                        raise ValueError("face boundaries are not 2-colourable")
        alpha = tuple(q for q in range(self.n) if colour[q] == 0)
        beta = tuple(q for q in range(self.n) if colour[q] == 1)
        for f, face in enumerate(self.faces):
            if 2 * len(set(face.qubits) & set(alpha)) != len(face.qubits):
                raise ValueError(f"face {f} is not split evenly by the S colouring")
        k = (len(set(self.logical) & set(alpha)) - len(set(self.logical) & set(beta))) % 4
        if k == 3:
            alpha, beta = beta, alpha
        elif k != 1:
            raise ValueError("transversal S does not act as a logical phase gate")
        return alpha, beta

    def stabilizers(self) -> list[str]:
        """X checks then Z checks, as Pauli strings, in face order."""
        return [
            "".join(p if q in face.qubits else "I" for q in range(self.n))
            for p in "XZ" for face in self.faces
        ]

    def check(self) -> None:
        for f, face in enumerate(self.faces):
            positions = [self.position(f, q) for q in face.qubits]
            if len(set(positions)) != len(positions):
                raise ValueError(f"face {f} has two qubits at one position")
            if len(face.qubits) % 2:
                raise ValueError(f"face {f} has odd weight")
        for f, a in enumerate(self.faces):
            for b in self.faces[f + 1:]:
                if len(set(a.qubits) & set(b.qubits)) % 2:
                    raise ValueError("faces overlap on an odd number of qubits")
            if len(set(a.qubits) & set(self.logical)) % 2:
                raise ValueError(f"logical anticommutes with face {f}")
        if len(self.logical) % 2 == 0:
            raise ValueError("logical X and Z must anticommute (odd support)")
        for q in range(self.n):
            lattices = {SUBLATTICE[self.position(f, q)]
                        for f, face in enumerate(self.faces) if q in face.qubits}
            if len(lattices) > 1:
                raise ValueError(f"qubit {q} sits on both sublattices")


def triangular(d: int) -> ColorCode:
    """The distance-``d`` triangular colour code [[(3d^2 + 1) / 4, 1, d]].

    An upward triangle laid on the flat-top honeycomb, as in the paper's
    Fig. 1a: the base runs along a row of hexagon centres (so the bottom
    faces are half hexagons), and every hexagon keeping at least 4 vertices
    inside the triangle is a face. Qubits are numbered bottom row first, left
    to right; the logical is the bottom row (d qubits).
    """
    if d < 3 or d % 2 == 0:
        raise ValueError("d must be odd and >= 3")
    side = 1.5 * (d - 1) + 1
    a, b = (1.5, 0.0), (1.5 + side, 0.0)
    c = (1.5 + side / 2, side * math.sqrt(3) / 2)

    def inside(p: tuple[float, float]) -> bool:
        def cross(u, v):
            return (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0])
        return min(cross(a, b), cross(b, c), cross(c, a)) >= -1e-9

    def vertex(center, k):
        ang = math.radians(60 * k)
        return (round(center[0] + math.cos(ang), 9), round(center[1] + math.sin(ang), 9))

    reach = 2 * d + 2
    hexes = []
    for i in range(-2, reach):
        for j in range(-reach, reach):
            center = (1.5 * i, H * (2 * j + i))
            verts = [v for k in range(6) if inside(v := vertex(center, k))]
            if len(verts) >= 4:
                hexes.append((center, verts))
    coords = sorted({v for _, vs in hexes for v in vs}, key=lambda v: (v[1], v[0]))
    index = {v: q for q, v in enumerate(coords)}
    faces = tuple(Face(center, tuple(sorted(index[v] for v in vs)))
                  for center, vs in sorted(hexes, key=lambda h: (h[0][1], h[0][0])))
    logical = tuple(q for q, v in enumerate(coords) if abs(v[1]) < 1e-9)
    code = ColorCode(f"triangular_d{d}", d, tuple(coords), faces, logical)
    if code.n != (3 * d * d + 1) // 4 or len(logical) != d or 2 * code.n_faces != code.n - 1:
        raise AssertionError(f"bad triangle for d={d}")
    return code


def steane() -> ColorCode:
    """The [[7, 1, 3]] Steane code as the d = 3 triangular colour code.

    Qubit 2 is the centre, shared by all three faces; 1, 3, 5 sit on the
    triangle's edges and 0, 4, 6 at its corners, matching the face lists
    ``[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]`` used in the notebooks
    (connectivity only, not to scale)::

            1 ------ 4
          /   \\  f1  |
        0  f0  2 --- 5
          \\   /  f2  |
            3 ------ 6

    The three faces are the hexagons around qubit 2's vertex; each keeps the
    centre vertex, its two hexagon neighbours and the opposite corner vertex,
    so the triangle points left with corners 0, 4, 6. Positions per face:
    f0 = {L: 0, TR: 1, R: 2, BR: 3}, f1 = {L: 1, BL: 2, TR: 4, BR: 5},
    f2 = {L: 3, TL: 2, TR: 5, BR: 6}.
    """
    coords = (
        (-1.0, 0.0), (0.5, H), (1.0, 0.0), (0.5, -H),
        (2.0, 2 * H), (2.0, 0.0), (2.0, -2 * H),
    )
    faces = (
        Face((0.0, 0.0), (0, 1, 2, 3)),
        Face((1.5, H), (1, 2, 4, 5)),
        Face((1.5, -H), (2, 3, 5, 6)),
    )
    return ColorCode("steane", 3, coords, faces, logical=(0, 1, 4))
