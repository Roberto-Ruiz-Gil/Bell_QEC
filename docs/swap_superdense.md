# The SWAP-superdense syndrome circuit

Notes on the syndrome extraction of Lavasani *et al.*, "Quantum error
correction well below the color code threshold" (Quantinuum, 2026), Fig. 1b
and Supplement B, and how `color_code/` implements it. Everything stated as
a number below is checked in `tests/test_color_code.py`.

## 1. From cat states to one Bell pair per face

The older approaches use extra ancilla structure to stop one ancilla fault
from spreading into an uncorrectable data error:

| approach | ancillas per check | how hook errors are caught |
|---|---|---|
| Shor-style (cat states; Delfosse–Reichardt short sequences) | w-qubit cat, one qubit per data qubit | no spreading; cat must be prepared FT; repeat checks |
| Flag qubits (Chao–Reichardt; Poór–Rodatz–Kissinger flag-and-fallback) | 1 syndrome + 1 flag, X and Z separately | flag fires, switch to a fallback circuit / lookup |
| **Bell-flag** (Fig. 8a, used here for preparation) | 2 (a Bell pair), one check type | second Bell qubit is the flag |
| **Superdense / SWAP-superdense** (Figs. 8b, 1b) | 2 (a Bell pair), **both** check types | X and Z outcomes flag each other; circuit-level decoder |

Read the Bell pair as a **2-qubit cat state**. In Shor's scheme each cat
qubit touches one data qubit. Here each half of the cat touches *up to*
three data qubits (three each on a 6-qubit face; 1 + 3 or 2 + 2 on a 4-qubit
face). Every data qubit of the face is coupled to exactly one of the two
halves, so the face's parity is split across them. The Bell-flag
circuit uses this to measure one check with a built-in flag. The superdense
circuit uses the fact that a Bell pair has *two* stabilizers, `XX` and `ZZ`.
One Bell pair can therefore record one X parity and one Z parity at once (the
same reason superdense coding sends two bits with one qubit).

## 2. The superdense circuit (Fig. 8b), in the Heisenberg picture

Wires `a b c` couple to ancilla **A**, wires `d e f` to ancilla **B**:

```
A: |+>─●──X───X───X───●───●───●──●── M_X   (X check)
B: |0>─X──X───X───X───●───●───●──X── M_Z   (Z check)
          ↑ data a,b,c → A          ↑ A → data c,b,a
          ↑ data f,e,d → B          ↑ B → data d,e,f
layer:  1  2   3   4   5   6   7  8
```

Concretely: `CX(A,B)`; `CX(a,A) CX(f,B)`; `CX(b,A) CX(e,B)`;
`CX(c,A) CX(d,B)`; `CX(A,c) CX(B,d)`; `CX(A,b) CX(B,e)`; `CX(A,a) CX(B,f)`;
`CX(A,B)`; measure A in X, B in Z.

Trace the two measured operators backwards through the circuit:

* **M_X(A).** The final `CX(A,B)` turns it into `X_A X_B`. The
  ancilla→data CNOTs (ancilla is control) turn `X_A X_B` into
  `X_A X_B · X_abcdef`. The data→ancilla CNOTs (data is control) give each
  data X a copy on its ancilla, which cancels the ancilla part:
  `X_A X_B · (X_A)³(X_B)³ · X_abcdef = X_abcdef`. **M_X(A) is the X check.**
* **M_Z(B).** The final CNOT turns it into `Z_A Z_B`. The ancilla→data CNOTs
  leave Z on a control alone. The data→ancilla CNOTs (ancilla is target) give
  `Z_A Z_B · Z_abcdef`. The first `CX(A,B)` with A=|+>, B=|0> maps `Z_A Z_B`
  to `Z_B = +1`. **M_Z(B) is the Z check.**

Put differently, the first half writes the Z parity into the Bell pair's
`ZZ`, the second half writes the X parity into its `XX`, and the final CNOT
plus measurement is a Bell measurement that reads both out.

**On the Steane code.** Figure 1 places this on the 7-qubit code. Each face
holds its own pair (A, B), and every data qubit of a face is wired to
exactly one of them. A label on a line gives the CNOT layers on it. `2·6`
means data→ancilla at layer 2 and ancilla→data at layer 6 (the pair
`k, 8−k`). Purple `4 ⇄` marks a swapped wire (section 3).

![Figure 1: round 0 of SWAP-superdense on the Steane code](figures/steane_couplings.svg)

*Figure 1. Round 0 on the Steane code. Each face has its own Bell pair:
orange A measures X⊗4 and blue B measures Z⊗4. All three faces run at the
same time, and no qubit is in two CNOTs of one layer.*

**Why the X correction on d, e, f.** The circuit does not act as the
identity on data operators that commute with both checks. Tracing
`Z_a Z_d` forward gives `Z_a Z_d Z_B`. After B is measured, this becomes
`(−1)^{m_B} Z_a Z_d`. The d-e-f half of the data therefore picks up a
`Z`-sign flip whenever the Z check reads 1, and applying `X_d X_e X_f`
conditioned on `m_B` undoes it. Helios never applies this gate. It goes into
the software Pauli frame, and so does `color_code` (`Program.frame_x`). The
frame is pushed through all later gates, and every recorded outcome is
reported frame-corrected.

## 3. The SWAP trick (Fig. 1b)

The two middle CNOT pairs `CX(c,A) CX(A,c)` and `CX(d,B) CX(B,d)` are
replaced using

```
CX(A→c) · CX(c→A)  =  SWAP(A,c) · CX(A→c)      (time runs right to left)
```

That is, apply **one** CNOT `A→c` and then swap. The swap is done by
**relabelling**: data qubit c now lives on the ion that was ancilla A, and
the ion that held c becomes the ancilla. It is measured at the end of the
round and reset for reuse. The same happens for d and B.

![Figure 2: one face's round, ion by ion (face f2)](figures/steane_face_circuit_f2.svg)

*Figure 2. Face f2, round 0, with rows as roles. Both of this face's swapped
wires are used: c = q2 with A and d = q3 with B. Each takes a single CNOT at
layer 4 and then ⇄. The ion carrying a role is listed at both ends, so after
the round q2 sits on ion 11 (A's old ion) and ion 2 is measured as A. A has
no data→A CNOT here, because q2 is its only data qubit.*

![Figure 3: face f0, round 0](figures/steane_face_circuit_f0.svg)

*Figure 3. Face f0, round 0. A talks to q2 on wire b (layers 3 and 5); B
talks to q3, q1 and q0 (wires f, e, d), with q0 swapped. q1, q2 and q3 also
end on new ions, because faces f1 and f2 swap them in the same layer: a
qubit's ion can change through any face it belongs to.*

The result:

* **2 fewer CNOTs per face and 1 fewer layer**: depth 7 instead of 8
  (the paper quotes "CNOT-depth of 7"). For Steane: 26 CNOTs per round for
  all six checks (30 without the swap).
* **A free leakage-reduction unit.** Every round, the data on wires c and d
  moves to freshly reset ions, and their old ions are measured and reset.
  The position→wire map cycles through three tables (`SUPERDENSE_WIRES`,
  bottom of Fig. 1b), so wire c (and d) visits each position of its
  sublattice once. Every data qubit is therefore refreshed within three
  rounds (`test_swap_moves_every_data_qubit_within_three_rounds`). In
  Figure 4 the centre q2 moves every round, edge qubits move 2 rounds in 3,
  and corners 1 in 3, as the paper describes for bulk, boundary and corner
  qubits.
* **Same physics.** The circuit is the same unitary up to qubit labels, so
  the X/Z check outcomes and the frame rule are unchanged.

![Figure 4: data qubits moving between ions over rounds 0-2](figures/steane_swap_movement.svg)

*Figure 4. Which data qubits move in each of the first three rounds, and the
ion each data qubit lives on afterwards. A purple ⇄ joins a data qubit to
the ancilla whose ion it takes. That ancilla's role moves to the data
qubit's old ion, which is measured and reset.*

Parallel scheduling: positions `R, TL, BL` lie on one honeycomb sublattice
and `L, TR, BR` on the other. In each table, the three wires on each
sublattice use three different time slots, so all faces run in parallel and
no data qubit is touched twice in a layer.

## 4. Why it is fault-tolerant without flag qubits

An ancilla fault in the middle of the circuit spreads to two or three data
qubits of the face (a hook error), as it does for any single-ancilla circuit.
What is different is that the same fault also changes **this round's
outcomes** in a way a single data error cannot:

* `X` on A after the ancilla→data CNOTs have started spreads X onto the
  remaining a/b/c data qubits *and* propagates through the closing
  `CX(A,B)` onto B, flipping this round's **Z** check of the face. The
  X-type hook is flagged by the Z outcome, and in the same way the Z-type
  hook on B is flagged by the X outcome.
* A hook that lands on two data qubits has even overlap with its own face.
  The face's check therefore flips in this round only and returns next
  round, while the neighbouring faces change persistently. A single data
  error never makes this pattern in time. (A fault that spreads onto a whole
  half, say `X_abc`, equals `X_def` up to the face stabilizer, so it is no
  worse than an error on the three qubits of the other half.)

A decoder that sees the circuit's full detector error model (stim DEM →
Tesseract in the paper, `LookupDecoder` here for d = 3) tells these patterns
apart. Nothing is adaptive and nothing is post-selected. Checked here:

* Steane memory, prep + 1–4 rounds, both bases, SWAP and plain superdense:
  **circuit distance 3**. This holds for all 54 honeycomb embeddings of the
  Steane code. Logical error rate ∝ p² (fitted slope 2.05–2.07).
* d = 5 triangular code, prep + 1 and 3 rounds: **circuit distance 5**.
  Preparation and syndrome rounds keep the full code distance.
* SWAP-superdense has ≈ 15 % lower logical error than plain superdense at
  equal noise, in line with the paper's Fig. 2c ordering.

## 5. State preparation: Bell-flag (Fig. 8a)

Logical |0⟩: reset all data to |0⟩. This fixes every Z check and Z̄ to +1.
Then measure the X checks once with the Bell-flag circuit (A, B in a Bell
pair; A collects the parity, B is the flag; `H` on data before and after
for X checks). The X outcomes are random. They become the reference values
that round 1 is compared against (the "Pauli frame of the code state"), and
the flags go to the decoder as detectors. Only half the checks are needed,
which is why the paper uses this shallower circuit here. Logical |+⟩ is the
dual.

## 6. Steane-specific remark

In the Steane code the centre qubit (2) is the only qubit on the R/TL/BL
sublattice. Every face therefore has exactly **one** qubit on the A side and
three on the B side (`d e f`, or two of them plus c). The A half of the Bell
pair touches one data qubit (Figure 1). The circuit still measures both checks, since
the split only decides which ancilla carries which half of the parity.

## 7. Transversal logical gates: H, S, CNOT

The colour code is self-dual and its faces split evenly between two
colours, so H, S and CNOT are transversal: one physical gate per data
qubit, with no ancillas and no syndrome extraction needed in between
(`color_code/gadgets.py`).

| logical | physical | what happens to the checks |
|---|---|---|
| H̄ | H on every data qubit | X check ↔ Z check of each face |
| S̄ (S̄†) | S on α = {0, 2, 4, 6}, S† on β = {1, 3, 5} (swapped for S̄†) | X_f → +X_f Z_f; Z checks unchanged |
| CNOT̄ (c→t) | CX from data qubit q of c to qubit q of t | X_f^c → X_f^c X_f^t, Z_f^t → Z_f^c Z_f^t |

**The S split.** α and β 2-colour the boundary of every face, so each face
has half its qubits on each side. Then `S` on α and `S†` on β maps
`X_f → X_f Z_f` with sign +1. On the logical support L = (0, 1, 4) it gives
i^(|L∩α| − |L∩β|) = i¹: exactly S̄, not S̄†. `ColorCode.s_split` computes
the colouring for any triangular code and swaps the colours if needed. For
Steane it is your notebook's `gr_alpha` / `gr_beta`.

**What a gate does to the detectors.** The gate changes which operator the
next syndrome round measures, so `Block.last` (the value each check was
last seen to have) is updated with the same rule as the table:

* after H̄, the next X outcome of a face is compared with the face's old
  Z value, and vice versa;
* after S̄, the next X outcome is compared with old X ⊕ old Z;
* after CNOT̄, the control's next X outcome is compared with
  (control X ⊕ target X), and the target's next Z outcome with
  (target Z ⊕ control Z).

The last rule is the important one: **after a CNOT, a detector's
definition involves measurements from both blocks.** The detectors carry
the correlation, not the decoder.

**Observables.** After a CNOT, Z̄₀ alone may be random while Z̄₀Z̄₁ is
fixed (a Bell pair). `LogicalCircuit.compile` therefore tracks the
stabilizers of the *logical* state, as Pauli strings over the blocks
(`stim.PauliString`). The gates update them, and each readout strips its
block from every stabilizer. A stabilizer with no blocks left is a parity of
readouts with a known value, which becomes an observable together with its
noiseless sign (`observable_expected`; S̄S̄|+⟩ reads −1). Every readout,
deterministic or not, is also kept in `prog.logical_readouts`, and
`prog.readout_values(raw)` gives the frame-corrected logical bits.

**Checked** (in `tests/test_color_code.py`):

* For gate sequences on 1–3 blocks of the Steane code and the d=5 code,
  the physical state was compared with a logical-level simulation: every
  logical Pauli has the same expectation value, sign included, and every
  check is still +1.
* Circuits with gates are deterministic without noise, and the absolute
  logical values are right.
* Circuit distance stays 3 with H, S·S, S·S† and CNOT (with or without a
  syndrome round before the CNOT), and the logical error rate scales as p².
* The Guppy program runs on Selene, including S and S†.

## 8. Decoding the distance-3 case: the lookup decoder

The Steane lookup table you know maps a 6-bit syndrome to a single-qubit
correction. That works for one perfect syndrome round. Here the
measurements themselves can be faulty, the checks are repeated, and hook
errors spread. The table is therefore built over **detectors**, i.e. over
space and time, and it predicts **whether the logical readout flipped**
rather than a physical correction. That is all a memory experiment (or a
Pauli-frame computation) needs.

**Detectors.** For |0̄⟩ memory with r rounds there are 3 + 6r + 3 detectors
(24 for r = 3). Every one is a parity of frame-corrected outcomes that is 0
when nothing goes wrong:

| when | detectors | compared with |
|---|---|---|
| preparation | 3 Bell-flag flags | 0 |
| round 1 | 3 X checks, 3 Z checks | prep X outcomes; Z = +1 (data started in \|0⟩) |
| rounds 2…r | 3 X, 3 Z | the same check one round earlier |
| final readout | 3 Z checks recomputed from the data bits | round r's Z checks |

The **observable** is Z̄, the parity of the frame-corrected data readout on
qubits (0, 1, 4).

**Building the table** (`color_code/decoder.py`):

1. stim turns the noisy circuit into a detector error model (DEM). This is
   a list of independent fault mechanisms, each with a probability, the
   detectors it flips and whether it flips Z̄. For r = 3 at uniform p
   there are 531, and 117 of them flip Z̄.
2. Every single mechanism and every pair is tabulated as detector pattern
   (XOR), logical flip (XOR) and probability (product). For each pattern,
   the most probable logical flip is kept. This gives 77,543 patterns and
   takes 0.05 s.
3. To decode a shot, look up its detector pattern. The decoded logical is
   the raw Z̄ XOR the predicted flip. A pattern missing from the table
   (3 or more faults; 232 of 500,000 shots at p = 10⁻³) is decoded as "no
   flip".

**Why this suffices at d = 3.** The circuit distance is 3, so two single
faults with the same detector pattern have the same logical effect.
Every single fault is therefore decoded correctly; the test
`test_lookup_decoder_corrects_every_single_fault` checks all 531. The pairs
only settle which pattern to trust when two-fault events compete, and the
logical error still goes as p². The table depends on the circuit, i.e. on
the number of rounds, the basis and the noise model, so rebuild it from
each circuit's DEM. Singles plus pairs would in principle also correct
d = 5 (2 faults), but the number of pairs grows quadratically with the DEM.
For d ≥ 5 use a real decoder on the same DEM: `FrontierDecoder`
(`color_code/frontier.py`, explained in [frontier.md](frontier.md)), or
Tesseract, which the paper uses offline (`pip install tesseract-decoder`).

```python
import numpy as np
from color_code import Noise, memory, steane, to_stim
from color_code.decoder import LookupDecoder, logical_error_rate

prog = memory(steane(), rounds=3, basis="Z").compile()
circuit = to_stim(prog, Noise.uniform(1e-3))
dec = LookupDecoder(circuit.detector_error_model())
ler, fails = logical_error_rate(circuit, 100_000, decoder=dec)   # ≈ 1.3e-3

# Raw bits from Selene or hardware: same program, same decoder.
dets = np.array([prog.detector_bits(list(shot)) for shot in raw], dtype=np.uint8)
flip = np.array([prog.observable_bits(list(shot))[0] for shot in raw])
decoded = flip ^ dec.decode_batch(dets)        # 0 = logical |0> survived
```

`observable_bits` reports each observable relative to its noiseless value
(0 = as expected), the same convention as detectors and stim's samplers. A
decoder prediction can therefore be XORed straight in. For several
observables, `decode_batch` returns a bitmask (bit k = observable k).

### Decoding across a CNOT: both blocks at once

After a transversal CNOT, one fault can show up in both blocks. An X error
on the control before the gate is copied onto the target, and a measurement
error in the control's last Z check enters the target's next Z detector.
Because the detectors after the gate are defined across both blocks
(section 7), the DEM of the whole circuit already contains these
**cross-block fault mechanisms**. The lookup decoder is built from that one
DEM, so it decodes both blocks together without any special handling.

To see why this matters, compare it with decoding each block on its own.
Each block gets a table built from the same faults, restricted to its own
detectors and its own readout. Circuit: |0̄⟩|0̄⟩, one round, CNOT̄, two
rounds, Z̄ readout of both blocks. Of its 1,125 fault mechanisms, 849 touch
detectors in both blocks.

| p | joint lookup | each block separately |
|---|---|---|
| 2·10⁻³ | 2.2·10⁻² | 1.2·10⁻¹ |
| 10⁻³ | 4.6·10⁻³ | 6.6·10⁻² |
| 5·10⁻⁴ | 9.3·10⁻⁴ (×4.9 per halving: p²) | 3.6·10⁻² (×1.8: ≈ p) |

Joint decoding keeps circuit distance 3 and quadratic suppression. Separate
decoding fails at first order: restricted to one block, two different single
faults can show the same detector pattern but flip that block's readout
differently, and only the other block's detectors tell them apart. The |+̄⟩|+̄⟩
version with X readout gives the same picture (3.6·10⁻³ joint vs 5.7·10⁻²
separate at p = 10⁻³).

**Is the lookup table still feasible?** Yes for d = 3 circuits of modest
size. The table holds about (number of fault mechanisms)²/2 entries at
roughly 200 bytes each:

| circuit (Steane) | fault mechanisms | table entries | build | memory |
|---|---|---|---|---|
| memory, 1 block, 3 rounds | 531 | 78 k | 0.05 s | ~10 MiB |
| H̄, 1 block, 4 rounds | 677 | 147 k | 0.4 s | 28 MiB |
| CNOT̄, 2 blocks, 3 rounds | 1,125 | 501 k | 0.3 s | ~100 MiB |
| GHZ, 3 blocks, 4 rounds | 2,250 | 2.3 M | 6 s | 450 MiB |
| GHZ, 3 blocks, 8 rounds | 4,374 | 9.0 M | 26 s | 1.8 GiB |

Each table is built once per circuit and noise model and reused for every
shot. Past a few thousand mechanisms (around 3 blocks × 8 rounds) the
quadratic growth makes it impractical. At that point use a decoder that
scales on the same DEM: `FrontierDecoder` ([frontier.md](frontier.md)) needs no
table and is already more accurate than the lookup on these multi-block
circuits.

## 9. Using it

Setup, once, from the repository root:

```bash
uv sync
```

The package is not installed, so run scripts from the root with
`uv run python -m …` (or set `PYTHONPATH=.`).

**Write a logical circuit.** Blocks are numbered. Every operation acts on
whole blocks, and `syndrome` runs all the given blocks' faces in parallel.

```python
from color_code import LogicalCircuit, steane, triangular

lc = LogicalCircuit(steane(), n_blocks=2)
lc.prepare(0, "X")            # |+̄>: data in |+>, Bell-flag Z checks
lc.prepare(1, "Z")            # |0̄>: data in |0>, Bell-flag X checks
lc.syndrome(rounds=2)         # SWAP-superdense rounds on both blocks
lc.cx(0, 1)                   # transversal CNOT: Bell pair (X0 X1, Z0 Z1)
lc.h(0)                       # transversal H: now Z0 X1 and X0 Z1
lc.syndrome(rounds=2)
lc.measure(0, "Z")            # each readout is random on its own ...
lc.measure(1, "X")            # ... but Z0 X1 = +1: observable 0

prog = lc.compile()           # swap=False gives the plain superdense circuit
```

Gates: `h(*blocks)`, `s(*blocks)`, `sdg(*blocks)`, `cx(control, target)`.
Readouts are in Z or X. `compile` declares as observables exactly the
readout parities that are deterministic without faults (here one: Z̄₀X̄₁),
and lists every readout in `prog.logical_readouts`.

`memory(code, rounds, basis)` is shorthand for prepare → rounds → measure
on one block. Use `triangular(5)` or `triangular(7)` in place of `steane()`
for larger codes.

**Look at what was built.** `prog.ops` is the gate list on ion slots
(`R RX H S S_DAG CX CZ M MX TICK`). `prog.detectors` and `prog.observables` are
parities of raw measurement indices, with the Pauli frame folded in, and
`prog.meas_labels` names every measurement. For a picture of the whole
circuit:

```python
from color_code import to_stim
open("circuit.svg", "w").write(str(to_stim(prog).diagram("timeline-svg")))
```

**Simulate with noise and decode**: `to_stim(prog, Noise(...))`, then
section 7. `Noise.uniform(p)` puts p on every gate, measurement and reset,
and p/10 on idling.

**Run the same circuit as Guppy.**

```python
from color_code.guppy_backend import to_guppy, run_selene
entry = to_guppy(prog)                 # a Guppy entry point, outputs "meas"
raw = run_selene(prog, shots=100)      # (shots, n_meas) raw bits via Selene
```

The Guppy program only measures. It applies no corrections, and the frame,
detectors and observables are computed from `raw` in Python, as on Helios.
For noisy Selene runs, pass `noise=selene_sim.DepolarizingErrorModel(...)`.
Its one-qubit rate applies to every native gate that a CX or H compiles
into, so it is not directly comparable to `Noise.p1`.

**Check and redraw.**

```bash
uv run pytest                                   # 71 checks, ~15 s
uv run python -m color_code.memory_demo         # distance, error rates, Selene
uv run python -m docs.figures.make_figures      # regenerate Figures 1-4
```

## 10. Code map

| file | contents |
|---|---|
| `color_code/code.py` | `ColorCode` (coords, faces, hex positions), `steane()`, `triangular(d)` |
| `color_code/program.py` | backend-agnostic gate list + Pauli frame + detectors/observables |
| `color_code/gadgets.py` | `prepare` (Bell-flag), `syndrome_round` (SWAP-superdense), `transversal_h/_s/_cx`, `measure` |
| `color_code/logical.py` | `LogicalCircuit` → `Program`; tracks the logical state to declare observables |
| `color_code/stim_backend.py` | `to_stim(prog, Noise)` |
| `color_code/guppy_backend.py` | `to_guppy(prog)`, `run_selene(...)`; frame applied in Python |
| `color_code/decoder.py` | weight-≤2 most-likely-error lookup decoder from the DEM |
| `color_code/frontier.py` | Frontier decoder (approximate ML class), see [frontier.md](frontier.md) |
| `docs/figures/make_figures.py` | redraws Figures 1–4 from the compiled program |
