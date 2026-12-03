"""Draw the SWAP-superdense figures of docs/swap_superdense.md from the compiled program.

    uv run python -m docs.figures.make_figures      # from the repository root

Nothing here is hand-placed except layout: which ancilla couples to which
data qubit, in which CNOT layer, and which ion holds which qubit are read off
the ``Program`` that ``color_code.gadgets`` builds, so the pictures follow
the code if the schedule changes.
"""

from dataclasses import dataclass, field
from pathlib import Path
import math

from color_code import steane
from color_code.code import ColorCode
from color_code.gadgets import prepare, syndrome_round
from color_code.program import Program

OUT = Path(__file__).parent

FACE_FILL = ("#f6d5d1", "#d3ebd4", "#d3d8f0")
FACE_EDGE = ("#c98a83", "#7fb183", "#8792c9")
DATA_FILL, DATA_EDGE = "#e3c565", "#5b4a12"
COL = {"A": "#d97706", "B": "#2563eb", "swap": "#7c3aed", "bell": "#6b7280", "ink": "#1f2937"}
FONT = "font-family='Helvetica, Arial, sans-serif'"


# ----------------------------------------------------------------- tracing


@dataclass
class Edge:
    face: int
    role: str      # "A" (X-check ancilla) or "B" (Z-check ancilla)
    qubit: int
    layer: int     # CNOT layer, 1..7
    kind: str      # "in" data -> ancilla, "out" ancilla -> data, "swap" out + relabel


@dataclass
class RoundTrace:
    r: int
    ion_before: list[int]                  # data qubit -> ion at start of round
    ion_after: list[int]                   # ... at end of round
    edges: list[Edge] = field(default_factory=list)
    bell_layers: list[int] = field(default_factory=list)
    anc_start: dict[tuple[int, str], int] = field(default_factory=dict)  # (face, role) -> ion
    anc_end: dict[tuple[int, str], int] = field(default_factory=dict)    # ion measured
    n_layers: int = 0

    def face_edges(self, f: int) -> list[Edge]:
        return [e for e in self.edges if e.face == f]


def trace_rounds(code: ColorCode, n_rounds: int, swap: bool = True) -> list[RoundTrace]:
    """Prepare, then run ``n_rounds`` superdense rounds, recording who couples to whom."""
    prog = Program()
    (block,) = prepare(prog, [code])
    traces = []
    for r in range(n_rounds):
        before, start = list(block.data), len(prog.ops)
        syndrome_round(prog, [block], swap=swap)
        after = list(block.data)
        layers = [op.targets for op in prog.ops[start:] if op.name == "CX"]
        tr = RoundTrace(r, before, after, n_layers=len(layers))
        role: dict[int, tuple[str, int]] = {s: ("data", q) for q, s in enumerate(before)}
        first = layers[0]  # CX(A, B) for every face, in face order
        for i in range(0, len(first), 2):
            f = i // 2
            role[first[i]], role[first[i + 1]] = ("A", f), ("B", f)
            tr.anc_start[(f, "A")], tr.anc_start[(f, "B")] = first[i], first[i + 1]
        moved = {q for q in range(code.n) if after[q] != before[q]}
        for k, t in enumerate(layers, 1):
            swaps = []
            for i in range(0, len(t), 2):
                c, g = t[i], t[i + 1]
                rc, rg = role[c], role[g]
                if rc[0] == "data" and rg[0] != "data":
                    tr.edges.append(Edge(rg[1], rg[0], rc[1], k, "in"))
                elif rg[0] == "data" and rc[0] != "data":
                    q, kind = rg[1], "out"
                    if q in moved and after[q] == c:
                        kind = "swap"
                        swaps.append((c, g))
                    tr.edges.append(Edge(rc[1], rc[0], q, k, kind))
                elif k not in tr.bell_layers:
                    tr.bell_layers.append(k)
            for anc, dat in swaps:  # the software SWAP after this layer
                role[anc], role[dat] = role[dat], role[anc]
        tr.anc_end = {(v[1], v[0]): s for s, v in role.items() if v[0] in "AB"}
        traces.append(tr)
    return traces


# ----------------------------------------------------------------- svg bits


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.parts = w, h, []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=13, color=COL["ink"], anchor="middle", weight="normal", style=""):
        self.add(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' text-anchor='{anchor}' "
                 f"dominant-baseline='central' font-weight='{weight}' {FONT} {style}>{s}</text>")

    def line(self, p, q, color, width=2.0, dash=None, marker=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        m = f" marker-end='url(#{marker})'" if marker else ""
        self.add(f"<line x1='{p[0]:.1f}' y1='{p[1]:.1f}' x2='{q[0]:.1f}' y2='{q[1]:.1f}' "
                 f"stroke='{color}' stroke-width='{width}' stroke-linecap='round'{d}{m}/>")

    def label(self, x, y, s, color, size=12):
        w = 7.2 * len(s) + 8
        self.add(f"<rect x='{x - w / 2:.1f}' y='{y - 9:.1f}' width='{w:.1f}' height='18' rx='5' "
                 f"fill='white' stroke='{color}' stroke-width='1.2'/>")
        self.text(x, y, s, size, color, weight="bold")

    def circle(self, x, y, r, fill, stroke, width=1.5):
        self.add(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r}' fill='{fill}' stroke='{stroke}' stroke-width='{width}'/>")

    def square(self, x, y, a, fill, stroke="none", rx=4):
        self.add(f"<rect x='{x - a / 2:.1f}' y='{y - a / 2:.1f}' width='{a}' height='{a}' rx='{rx}' "
                 f"fill='{fill}' stroke='{stroke}' stroke-width='1.5'/>")

    def save(self, path: Path) -> None:
        defs = "".join(
            f"<marker id='arr-{n}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
            f"orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{c}'/></marker>"
            for n, c in COL.items())
        body = "\n".join(self.parts)
        path.write_text(
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {self.w} {self.h}' "
            f"width='{self.w}' height='{self.h}'>\n<defs>{defs}</defs>\n"
            f"<rect width='100%' height='100%' fill='white'/>\n{body}\n</svg>\n")


class Frame:
    """Code coordinates -> pixels."""

    def __init__(self, code: ColorCode, scale: float, ox: float, oy: float):
        self.code, self.s, self.ox, self.oy = code, scale, ox, oy

    def __call__(self, p):
        return (self.ox + self.s * p[0], self.oy - self.s * p[1])

    def face_polygon(self, f: int) -> list[tuple[float, float]]:
        cx, cy = self.code.faces[f].center
        qs = sorted(self.code.faces[f].qubits,
                    key=lambda q: math.atan2(self.code.coords[q][1] - cy, self.code.coords[q][0] - cx))
        return [self(self.code.coords[q]) for q in qs]

    def ancillas(self, f: int, edges: list[Edge], offset: float = 0.3):
        """Pixel positions of A and B inside face f, A pulled towards its data."""
        cx, cy = self.code.faces[f].center
        a_side = sorted({e.qubit for e in edges if e.role == "A"})
        mx = sum(self.code.coords[q][0] for q in a_side) / len(a_side) - cx
        my = sum(self.code.coords[q][1] for q in a_side) / len(a_side) - cy
        n = math.hypot(mx, my) or 1.0
        ux, uy = (mx / n, my / n) if math.hypot(mx, my) > 1e-6 else (0.0, 1.0)
        return self((cx + offset * ux, cy + offset * uy)), self((cx - offset * ux, cy - offset * uy))


def draw_faces(svg: Svg, fr: Frame, labels=True, size=14):
    for f in range(fr.code.n_faces):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in fr.face_polygon(f))
        svg.add(f"<polygon points='{pts}' fill='{FACE_FILL[f % 3]}' stroke='{FACE_EDGE[f % 3]}' "
                f"stroke-width='2' stroke-linejoin='round'/>")
    if labels:
        for f, face in enumerate(fr.code.faces):
            x, y = fr(face.center)
            svg.text(x, y + 0.62 * fr.s, f"f{f}", size, FACE_EDGE[f % 3], weight="bold")


def along(p, q, t):
    return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))


# ----------------------------------------------------------------- figure 1


def figure_couplings(code: ColorCode, tr: RoundTrace, path: Path) -> None:
    svg = Svg(880, 700)
    fr = Frame(code, 150, 215, 380)
    svg.text(440, 28, f"SWAP-superdense round {tr.r} on the Steane code: who talks to whom",
             19, weight="bold")
    svg.text(440, 52, "every face gets its own Bell pair: A (X check) and B (Z check); "
             "numbers are CNOT layers 1–7", 13, "#4b5563")
    draw_faces(svg, fr)
    pos = {f: fr.ancillas(f, tr.face_edges(f)) for f in range(code.n_faces)}
    # Bell-pair links
    for f, (pa, pb) in pos.items():
        svg.line(pa, pb, COL["bell"], 2.5, "5,4")
    # data couplings: one line per (ancilla, qubit), labelled with its layers
    for f in range(code.n_faces):
        pa, pb = pos[f]
        by_pair: dict[tuple[str, int], list[Edge]] = {}
        for e in tr.face_edges(f):
            by_pair.setdefault((e.role, e.qubit), []).append(e)
        for (role, q), es in by_pair.items():
            pq = fr(code.coords[q])
            pa_ = pa if role == "A" else pb
            swapped = any(e.kind == "swap" for e in es)
            color = COL["swap"] if swapped else COL[role]
            svg.line(pa_, along(pa_, pq, 0.86), color, 4 if swapped else 2.6, "7,4" if swapped else None)
            layers = "·".join(str(e.layer) for e in sorted(es, key=lambda e: e.layer))
            lx, ly = along(pa_, pq, 0.56)
            svg.label(lx, ly, layers + (" ⇄" if swapped else ""), color)
    for f, (pa, pb) in pos.items():
        for p, role in ((pa, "A"), (pb, "B")):
            svg.square(*p, 26, COL[role])
            svg.text(p[0], p[1], role, 14, "white", weight="bold")
    for q, c in enumerate(code.coords):
        x, y = fr(c)
        svg.circle(x, y, 17, DATA_FILL, DATA_EDGE, 2)
        svg.text(x, y, f"q{q}", 13, DATA_EDGE, weight="bold")

    # legend
    lx, ly = 590, 110
    svg.text(lx, ly, "Legend", 15, anchor="start", weight="bold")
    rows = [
        ("sq", COL["A"], "A: X-check ancilla, starts in |+⟩"),
        ("sq", COL["B"], "B: Z-check ancilla, starts in |0⟩"),
        ("ln", COL["bell"], "CX(A,B) at layers 1 and 7 (Bell pair)"),
        ("ln", COL["A"], "data→A at layer k, A→data at 8−k"),
        ("ln", COL["B"], "data→B at layer k, B→data at 8−k"),
        ("sw", COL["swap"], "single CNOT ancilla→data at 4,"),
        (None, None, "then SWAP by relabelling (⇄)"),
    ]
    for i, (kind, color, s) in enumerate(rows):
        y = ly + 30 + 26 * i
        if kind == "sq":
            svg.square(lx + 10, y, 16, color)
        elif kind == "ln":
            svg.line((lx, y), (lx + 22, y), color, 2.6, "5,4" if color == COL["bell"] else None)
        elif kind == "sw":
            svg.line((lx, y), (lx + 22, y), color, 4, "7,4")
        svg.text(lx + 32, y, s, 12.5, anchor="start")
    notes = [
        "Every data qubit of a face couples to",
        "exactly one of its two ancillas.",
        "In the Steane code only the centre q2",
        "is on A's sublattice, so each face",
        "splits 1 (on A) + 3 (on B).",
        "",
        "Each face measures X⊗4 and Z⊗4 at once:",
        "Z parity → Z_A Z_B (layers 2–4),",
        "X parity → X_A X_B (layers 4–6),",
        "Bell measurement reads both (7, then M).",
    ]
    for i, s in enumerate(notes):
        svg.text(lx, ly + 230 + 20 * i, s, 12.5, "#374151", anchor="start")
    svg.save(path)


# ----------------------------------------------------------------- figure 2


def figure_movement(code: ColorCode, traces: list[RoundTrace], path: Path) -> None:
    W = 1060
    svg = Svg(W, 720)
    svg.text(W / 2, 28, "The SWAP trick moves data onto fresh ions: rounds 0, 1, 2", 19, weight="bold")
    svg.text(W / 2, 52, "small numbers are physical ion indices; purple ⇄: a data qubit and an ancilla "
             "exchange ions after the layer-4 CNOT", 13, "#4b5563")
    for i, tr in enumerate(traces):
        px = 30 + i * 345
        fr = Frame(code, 92, px + 110, 255)
        svg.text(px + 160, 92, f"round {tr.r}  (wire table {tr.r % 3})", 15, weight="bold")
        draw_faces(svg, fr, labels=False)
        movers = []
        for e in tr.edges:
            if e.kind == "swap":
                movers.append(e)
        moved_q = {e.qubit for e in movers}
        for e in movers:
            pa, pb = fr.ancillas(e.face, tr.face_edges(e.face), 0.3)
            pa_ = pa if e.role == "A" else pb
            pq = fr(code.coords[e.qubit])
            # curved two-way arrow between data qubit and the ancilla it trades places with
            mx, my = (pa_[0] + pq[0]) / 2, (pa_[1] + pq[1]) / 2
            nx, ny = -(pq[1] - pa_[1]), pq[0] - pa_[0]
            n = math.hypot(nx, ny) or 1
            c = (mx + 14 * nx / n, my + 14 * ny / n)
            s0, s1 = along(pq, c, 0.32), along(pa_, c, 0.42)
            svg.add(f"<path d='M{s0[0]:.1f},{s0[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {s1[0]:.1f},{s1[1]:.1f}' "
                    f"fill='none' stroke='{COL['swap']}' stroke-width='2.4' "
                    f"marker-start='url(#arr-swap)' marker-end='url(#arr-swap)'/>")
            svg.square(*pa_, 20, COL[e.role])
            svg.text(pa_[0], pa_[1], e.role, 11, "white", weight="bold")
            svg.text(pa_[0], pa_[1] + 19, f"ion {tr.anc_start[(e.face, e.role)]}", 10, COL[e.role],
                     weight="bold")
        for q, c in enumerate(code.coords):
            x, y = fr(c)
            ring = COL["swap"] if q in moved_q else DATA_EDGE
            svg.circle(x, y, 15, DATA_FILL, ring, 3.5 if q in moved_q else 1.5)
            svg.text(x, y, f"q{q}", 11.5, DATA_EDGE, weight="bold")
            svg.text(x, y - 24, f"ion {tr.ion_before[q]}", 10, "#4b5563")
        # caption lines: what moves where
        y0 = 430
        for k, e in enumerate(sorted(movers, key=lambda e: e.qubit)):
            new = tr.ion_after[e.qubit]
            old = tr.ion_before[e.qubit]
            svg.text(px + 10, y0 + 18 * k,
                     f"q{e.qubit} → ion {new};  ion {old} → {e.role} of f{e.face}, measured, reset",
                     11.5, COL["swap"], anchor="start")

    # table: which ion holds each data qubit, before and after each round
    ions = [traces[0].ion_before] + [t.ion_after for t in traces]
    cols = ["start"] + [f"after r{t.r}" for t in traces]
    kind = {}
    for q in range(code.n):
        n_faces = sum(q in f.qubits for f in code.faces)
        kind[q] = {1: "corner", 2: "edge", 3: "centre"}[n_faces]
    _table(svg, code, ions, cols, kind, top=530)
    svg.save(path)


def _table(svg: Svg, code: ColorCode, ions, cols, kind, top: float) -> None:
    x0, cw, rh = 330, 100, 23
    svg.text(x0 - 150, top, "data qubit", 12.5, anchor="start", weight="bold")
    for j, name in enumerate(cols):
        svg.text(x0 + cw * (j + 0.5), top, name, 12.5, weight="bold")
    xm = x0 + cw * len(cols) + 70
    svg.text(xm, top, "ion changes", 12.5, weight="bold")
    for q in range(code.n):
        y = top + 26 + rh * q
        svg.text(x0 - 150, y, f"q{q}  ({kind[q]})", 12, DATA_EDGE, anchor="start", weight="bold")
        for j in range(len(cols)):
            changed = j > 0 and ions[j][q] != ions[j - 1][q]
            cx = x0 + cw * (j + 0.5)
            if changed:
                svg.add(f"<rect x='{cx - 28:.1f}' y='{y - 10:.1f}' width='56' height='20' rx='5' "
                        f"fill='#ede9fe' stroke='{COL['swap']}' stroke-width='1.2'/>")
            svg.text(cx, y, f"ion {ions[j][q]}", 12, COL["swap"] if changed else COL["ink"],
                     weight="bold" if changed else "normal")
        moves = sum(ions[j][q] != ions[j - 1][q] for j in range(1, len(ions)))
        svg.text(xm, y, f"{moves} of {len(cols) - 1}", 12, COL["swap"], weight="bold")


# ----------------------------------------------------------------- figure 3


def figure_face_circuit(code: ColorCode, tr: RoundTrace, face: int, path: Path) -> None:
    es = tr.face_edges(face)
    a_side = sorted({e.qubit for e in es if e.role == "A"})
    b_side = sorted({e.qubit for e in es if e.role == "B"})
    rows = [("q", q) for q in a_side] + [("A", None), ("B", None)] + [("q", q) for q in b_side]
    ridx = {r: i for i, r in enumerate(rows)}
    n_l = tr.n_layers
    x0, dx, y0, dy = 190, 74, 110, 56
    W = int(x0 + dx * (n_l + 3.6) + 150)
    H = int(y0 + dy * len(rows) + 70)
    svg = Svg(W, H)
    svg.text(W / 2, 28, f"Face f{face}, round {tr.r}: one SWAP-superdense round, ion by ion", 18,
             weight="bold")
    svg.text(W / 2, 52, "rows are roles; the ion carrying each role is shown at both ends "
             "(the ⇄ step re-assigns ions, no gate)", 13, "#4b5563")
    wire_of = {}
    from color_code.gadgets import SUPERDENSE_WIRES
    for pos, q in code.face_positions[face].items():
        wire_of[q] = SUPERDENSE_WIRES[tr.r % 3][pos]
    ys = [y0 + dy * i for i in range(len(rows))]
    x_end = x0 + dx * (n_l + 2.6)
    swap_x = None
    for e in es:
        if e.kind == "swap":
            swap_x = x0 + dx * (e.layer + 0.5)
    for (kind, q), y in zip(rows, ys):
        if kind == "q":
            moved = tr.ion_after[q] != tr.ion_before[q]
            svg.text(x0 - 22, y, f"q{q}  [{wire_of[q]}]", 14, DATA_EDGE, anchor="end", weight="bold")
            svg.text(x0 - 22, y + 17, f"ion {tr.ion_before[q]}", 11, "#6b7280", anchor="end")
            svg.text(x_end + 12, y, f"ion {tr.ion_after[q]}", 12, COL["swap"] if moved else "#6b7280",
                     anchor="start", weight="bold" if moved else "normal")
            svg.line((x0 - 10, y), (x_end, y), "#9ca3af", 1.6)
        else:
            col = COL[kind]
            start, end = tr.anc_start[(face, kind)], tr.anc_end[(face, kind)]
            svg.text(x0 - 22, y, kind, 15, col, anchor="end", weight="bold")
            svg.text(x0 - 22, y + 17, f"ion {start}", 11, "#6b7280", anchor="end")
            svg.line((x0 - 10, y), (x0 + dx * (n_l + 1.2), y), col, 1.8)
            init = "|+⟩" if kind == "A" else "|0⟩"
            svg.add(f"<rect x='{x0 - 8:.1f}' y='{y - 13:.1f}' width='40' height='26' rx='6' fill='white' "
                    f"stroke='{col}' stroke-width='1.6'/>")
            svg.text(x0 + 12, y, init, 13, col, weight="bold")
            mx = x0 + dx * (n_l + 1.5)
            svg.add(f"<rect x='{mx - 24:.1f}' y='{y - 14:.1f}' width='48' height='28' rx='8' fill='white' "
                    f"stroke='{col}' stroke-width='1.8'/>")
            svg.text(mx, y, "M_X" if kind == "A" else "M_Z", 13, col, weight="bold")
            moved = start != end
            svg.text(x_end + 12, y, f"ion {end} measured", 12, COL["swap"] if moved else "#6b7280",
                     anchor="start", weight="bold" if moved else "normal")
    yr = {r: ys[i] for r, i in ridx.items()}

    def cnot(x, yc, yt, color):
        svg.line((x, yc), (x, yt), color, 2.2)
        svg.add(f"<circle cx='{x:.1f}' cy='{yc:.1f}' r='5.5' fill='{color}'/>")
        svg.add(f"<circle cx='{x:.1f}' cy='{yt:.1f}' r='11' fill='white' stroke='{color}' stroke-width='2.2'/>")
        svg.line((x - 11, yt), (x + 11, yt), color, 2.2)
        svg.line((x, yt - 11), (x, yt + 11), color, 2.2)

    for k in range(1, n_l + 1):
        x = x0 + dx * (k + 0.1)
        svg.text(x, y0 - 40, str(k), 12, "#6b7280", weight="bold")
        if k in tr.bell_layers:
            cnot(x, yr[("A", None)], yr[("B", None)], COL["bell"])
        for e in es:
            if e.layer != k:
                continue
            ya, yq = yr[(e.role, None)], yr[("q", e.qubit)]
            color = COL["swap"] if e.kind == "swap" else COL[e.role]
            if e.kind == "in":
                cnot(x, yq, ya, color)
            else:
                cnot(x, ya, yq, color)
    svg.text(x0 + dx * 0.1 - 46, y0 - 40, "layer", 12, "#6b7280", anchor="end")
    if swap_x is not None:
        for e in es:
            if e.kind != "swap":
                continue
            ya, yq = yr[(e.role, None)], yr[("q", e.qubit)]
            svg.add(f"<rect x='{swap_x - 15:.1f}' y='{min(ya, yq) - 14:.1f}' width='30' "
                    f"height='{abs(ya - yq) + 28:.1f}' rx='12' fill='#ede9fe' stroke='{COL['swap']}' "
                    f"stroke-width='1.6' stroke-dasharray='4,3' opacity='0.9'/>")
            svg.text(swap_x, (ya + yq) / 2, "⇄", 18, COL["swap"], weight="bold")
        svg.text(swap_x, ys[-1] + 40, "relabel: swap ions", 12, COL["swap"], weight="bold")
    # Pauli frame on the B side
    fx = x0 + dx * (n_l + 2.3)
    yb = yr[("B", None)]
    for q in b_side:
        yq = yr[("q", q)]
        svg.add(f"<rect x='{fx - 13:.1f}' y='{yq - 13:.1f}' width='26' height='26' rx='4' fill='white' "
                f"stroke='{COL['B']}' stroke-width='1.6' stroke-dasharray='3,2'/>")
        svg.text(fx, yq, "X", 13, COL["B"], weight="bold")
    svg.line((x0 + dx * (n_l + 1.5) + 24, yb - 2), (fx, yb - 2), COL["B"], 1.2)
    svg.line((x0 + dx * (n_l + 1.5) + 24, yb + 2), (fx, yb + 2), COL["B"], 1.2)
    svg.line((fx - 2, yb), (fx - 2, yr[("q", b_side[-1])] - 13), COL["B"], 1.2)
    svg.line((fx + 2, yb), (fx + 2, yr[("q", b_side[-1])] - 13), COL["B"], 1.2)
    svg.text(fx, ys[-1] + 40, "Pauli frame", 12, COL["B"], weight="bold")
    svg.save(path)


def main() -> None:
    code = steane()
    traces = trace_rounds(code, 3)
    figure_couplings(code, traces[0], OUT / "steane_couplings.svg")
    figure_movement(code, traces, OUT / "steane_swap_movement.svg")
    for f in (0, 2):
        figure_face_circuit(code, traces[0], f, OUT / f"steane_face_circuit_f{f}.svg")
    for tr in traces:
        print(f"round {tr.r}: bell layers {tr.bell_layers}, ions {tr.ion_before} -> {tr.ion_after}")


if __name__ == "__main__":
    main()
