# Frontier decoding

Notes on the Frontier decoder of Leverrier and Urbanke, "Approximating
optimal decoding of quantum LDPC codes with narrow frontiers"
(arXiv:2606.20513, 2026), which Quantinuum ran in streaming form on the
colour-code data of Lavasani *et al.* (2026, Methods B.1), and how
`color_code/frontier.py` implements it. The last section is the proposed
next step: committing logical decisions mid-circuit, with a streaming
decoder and per-observable restriction. Numbers below come from
`uv run python -m color_code.frontier_demo` and `tests/test_frontier.py`.

## 1. Why replace the lookup table

`LookupDecoder` (`color_code/decoder.py`) tabulates every single fault and
every pair of faults in the circuit's detector error model (DEM) and keeps
the most likely logical flip for each detector pattern. That is exact up to
two faults, which is all a distance-3 code promises, but:

* the table grows as (number of fault mechanisms)², so a 3-block, 8-round
  Steane circuit already needs ~1.8 GiB (`docs/swap_superdense.md`, §8);
* a pattern with three or more faults is not in the table and is decoded as
  "no flip". In bigger circuits such shots are common;
* it keeps the most likely *error*, not the most likely *logical class*;
* it does not extend to d = 5, 7.

Frontier needs no table, decodes any pattern, sums over equivalent errors,
and has been run on hardware data at d = 3, 5, 7 with accuracy matching
Tesseract (Quantinuum: Λ ≈ 11 against 12 for Tesseract).

## 2. The decoding problem

stim's DEM is a list of independent fault mechanisms ("columns"): column
*j* happens with probability p_j, flips the detector set h_j and the
observable set ℓ_j. A shot gives the detector bits s. For each logical class
λ (an observable-flip mask) the decoder wants

  Z_λ(s) = Σ over fault sets x with ⊕h_j = s and ⊕ℓ_j = λ of Π_j p_j^{x_j} (1−p_j)^{1−x_j}

and outputs argmax_λ Z_λ(s). This is maximum-likelihood (ML) decoding of the
*class*. A most-likely-*error* decoder (MWPM, Tesseract, the lookup table)
instead finds the single most likely x. The two differ when many small
errors add up in one class. Columns may flip any number of detectors, so the
colour code's weight-3 faults and the cross-block faults after a transversal
CNOT need no special treatment.

## 3. The algorithm

### 3.1 Boundary states

Put the columns in an order. After visiting the first *t* of them, a
detector is

* **completed** if every column touching it has been visited. Its value can
  no longer change;
* **active** if some, but not all, of its columns have been visited;
* **untouched** otherwise.

A *partial explanation* chooses, for each visited column, whether that fault
happened. Its **boundary state** is the pair

* q = s ⊕ (detectors flipped by the chosen faults), the syndrome still to be
  explained, and
* λ = the observables flipped by the chosen faults.

Two partial explanations with the same (q, λ) can be completed in exactly the
same ways, so only the sum of their probabilities matters. The **frontier**
is the table (q, λ) → probability mass. Each column then does three things:

1. **Branch**: every state splits into "fault absent" (mass × (1−p)) and
   "fault present" (mass × p, q ^= h, λ ^= ℓ).
2. **Check**: a state that leaves a 1 on a detector completed by this column
   is impossible and is dropped.
3. **Merge**: children with equal (q, λ) are added.

At the end every detector is completed, q must be 0, and the frontier holds
Z_λ(s) for every class λ. Without pruning this is *exact* ML decoding
(`test_unpruned_frontier_is_exact_maximum_likelihood` checks it against
brute-force enumeration).

**Toy example.** Detectors D0, D1. Columns in order: *a* flips D0 and the
logical, *b* flips D0 and D1, *c* flips D1. Observed: D0 = 1, D1 = 0. The
explanations are {a} (logical flipped) and {b, c} (not flipped).

| after | frontier (q, λ) → mass | note |
|---|---|---|
| start | (D0, 0) → 1 | |
| *a* | (D0, 0) → 1−p_a; (∅, 1) → p_a | D0 still active (b touches it) |
| *b* | (D1, 0) → (1−p_a)p_b; (∅, 1) → p_a(1−p_b) | D0 completed: the two children with q ∋ D0 are dropped |
| *c* | (∅, 0) → (1−p_a)p_b p_c; (∅, 1) → p_a(1−p_b)(1−p_c) | D1 completed |

The decoder answers "flipped" unless p_b p_c > p_a (up to the (1−p)
factors). In a real DEM many different explanations reach the same (q, λ)
and are merged. That is where the sum over equivalent errors happens, and
also what keeps the frontier small.

### 3.2 Column order: the boundary width

The exact frontier can hold up to 2^(active detectors + observables)
states, so the order should keep few detectors active at once. The paper's
**deadline order** (their Alg. 2) starts from the natural, time order and
sorts each column by the earliest *deadline* (last natural position) among
the detectors it touches, so detectors complete as early as possible. Here
the natural order is "by the last, then first, detector touched", because
`Program` numbers detectors in time order (`natural_order`, `deadline_order`
in `frontier.py`).

Widest active boundary on our circuits (`boundary_widths`):

| circuit | detectors | mechanisms | widest boundary |
|---|---|---|---|
| Steane memory, 3 rounds | 24 | 531 | 12 |
| Steane memory, 8 rounds | | | ≤ 12 (does not grow with rounds) |
| Steane CNOT, 2 blocks, 2 rounds | 36 | 771 | 18 |
| Steane GHZ, 3 blocks, 4 rounds | 90 | 2250 | 27 |
| d = 5 memory, 5 rounds | 108 | 3166 | 29 |

The width is roughly "detectors in one or two rounds of all blocks that
share faults". It does not grow with the number of rounds, but it does grow
with the number of blocks a transversal gate couples. That growth is what
§7.4 addresses.

### 3.3 Pruning and the look-ahead score

Exact decoding at width 27 would mean up to 2²⁹ states, so the decoder
prunes. After each column every state gets a score

  S = mass × (look-ahead)^α

and only states with S ≥ S_max·e^(−Δ) are kept, at most K of them
(`delta`, `max_states`; α = 0.8 as in the paper). The look-ahead estimates
how likely the *unvisited* columns are to produce the remaining residual q
on the active detectors. Without it, a state that has postponed explaining a
detection event would look as good as one that has explained it.

**The paper's look-ahead** treats active detectors as independent. For
active detector i let η_i = Π (1 − 2p_j) over the unvisited columns touching
it. The rest of the DEM then flips detector i with probability (1 − η_i)/2,
and the score multiplies (1 − η_i)/(1 + η_i) over the residual's 1s.

**What goes wrong on our circuits.** Some SWAP-superdense faults flip six
detectors at once (an ancilla fault spreads to data and is seen in two
rounds). Before such a column is visited, the state that will use it carries
six residual 1s. The independent score prices them at about (Σp)^(6α) ≈
10⁻¹⁴, although the single fault explains them all with p ≈ 7·10⁻⁵. The
right explanation is pruned, and *a single fault is misdecoded*. That makes
the logical error rate linear in p.

**The fix** (`single_lookahead=True`, the default here, not in the paper):
for each step, precompute the table "residual pattern on the active
detectors → total probability of the unvisited columns that flip exactly
that pattern there". The look-ahead becomes
max(independent estimate, single-fault probability). The table depends only
on the column order, so it costs nothing per shot.

Single faults misdecoded at the default Δ = 8, K = 256 (every DEM column
decoded alone):

| circuit | columns | paper's look-ahead | with single-fault look-ahead |
|---|---|---|---|
| Steane memory, 3 rounds | 531 | 2 (faults flipping 6 detectors) | 0 |
| Steane CNOT, 2 blocks | 771 | 6 (6–12 detectors) | 0 |
| Steane GHZ, 3 blocks | 2250 | 19 (6–9 detectors) | 0 |
| d = 5 memory, 5 rounds | 3166 | 2 (8–9 detectors) | 0 |

The decode time is unchanged. A larger Δ also rescues these faults (Δ = 20
did, on the Steane memory) but costs several times more per shot.
`test_frontier_corrects_every_single_fault` checks the Steane memory and
CNOT circuits exhaustively.

### 3.4 Committee (optional)

`committee=True` also runs the backward deadline order and keeps the class
with the larger retained mass, as in the paper's simulations. It doubles the
cost. In a 3000-shot check on the three Steane circuits (run before the
single-fault look-ahead was added), it changed the failure count by only a
few shots in either direction. It has not been re-measured since.

## 4. Results on our circuits

Same shots for both decoders, uniform circuit-level noise p = 2·10⁻³:

| circuit | shots | Frontier fails | lookup fails | only Frontier right / only lookup right | kept states (mean, peak median, max) | ms per syndrome (Python) |
|---|---|---|---|---|---|---|
| Steane memory, 3 rounds | 20 000 | 106 | 119 | 31 / 18 | 4.9, 13, 88 | 7 |
| Steane CNOT, 2 blocks | 20 000 | 170 | 263 | 123 / 30 | 4.9, 12, 102 | 12 |
| Steane GHZ, 3 blocks | 20 000 | **307** | **1298** | 1088 / 97 | 3.3, 12, 102 | 24 |
| d = 5 memory, 5 rounds | 4 000 | 12 | — | — | 2.6, 10, 160 | 27 |

On the Steane memory the two decoders are close. The table is exact up to
two faults, which is all a distance-3 code promises, and Frontier gains
only from summing over equivalent errors. The gap opens with circuit size
because shots with three or more faults become common, and the table has no
entry for them (it answers "no flip"). In the GHZ circuit 3273 of the 20 000
shots have a syndrome missing from the table, and they cause 1184 of its
1298 failures. Frontier decodes those shots like any other.

The kept frontier is small: a few states on average, about a hundred at the
peak, out of the 2^27 an exact decoder would allow at this width. That is
why the pure-Python reference already runs in milliseconds per syndrome. A
compiled core should be two or more orders of magnitude faster. For scale,
the Quantinuum paper's Fig. 3 marks one Helios syndrome-extraction round at
about 200 ms. Their WebAssembly Frontier takes roughly 0.05–1 ms per round at
d = 3, with a d = 7 tail reaching a few tens of ms.

## 5. Using it

```python
from color_code import Noise, memory, steane, to_stim
from color_code.decoder import detector_key
from color_code.frontier import FrontierDecoder

circuit = to_stim(memory(steane(), 3).compile(), Noise.uniform(1e-3))
dec = FrontierDecoder(circuit.detector_error_model())   # delta=8, max_states=256
dets, obs = circuit.compile_detector_sampler().sample(10_000, separate_observables=True)
pred = dec.decode_batch(dets)          # bit k = observable k flipped; repeated syndromes cached

r = dec.decode_syndrome(detector_key(dets[0]))
r.flips, r.posterior(), r.peak, r.empty   # soft output: class probabilities, frontier size
```

`FrontierDecoder` is a drop-in for `LookupDecoder` (`decode`, `decode_batch`,
the same bit conventions), so `logical_error_rate(circuit, shots,
decoder=FrontierDecoder(dem))` works unchanged. `decode_syndrome` takes the
syndrome as an int (bit i = detector i, `decoder.detector_key`) and returns
the class log-masses, which is what §7 builds on.

Knobs: `delta` (larger is more accurate and slower; `None` means exact),
`max_states` (memory cap, rarely reached at Δ = 8), `alpha`,
`single_lookahead`, `committee`. A result with `empty=True` means pruning
lost every consistent explanation. It never happened in the runs above.

## 6. What Frontier is, and is not, in the papers

* **Leverrier–Urbanke**: offline. One pass over the whole experiment, with
  the decision at the end. Benchmarked on surface codes (circuit level, Λ ≈
  8.6 against 7.9 for correlated MWPM) and bivariate-bicycle codes (matches
  or beats Tesseract), and on colour codes only at code capacity. No latency
  measurements, no logical circuits.
* **Quantinuum**: streaming mode with a look-ahead of W rounds. The Frontier
  state carries everything seen so far, and W only delays processing. Rust
  compiled to WebAssembly, callable from Guppy on Helios. Timed on a laptop
  against recorded hardware syndromes; all decoding in the paper was still
  offline. Only memory experiments were decoded with it, so there are no
  mid-circuit decisions. W, K and Δ are not reported.
* The reference implementation is github.com/aleverrier/frontier (Python
  plus a C++ core, Apache-2.0).

## 7. Next step: committing decisions mid-circuit

### 7.1 When it is needed

A circuit of Clifford gates and Pauli measurements, such as the Mermin
experiment, never *needs* a decision before the end. The Pauli frame absorbs
everything, and decoding can be offline. A decision is needed mid-circuit
when a later *physical* operation depends on a logical outcome: magic-state
injection (apply S if the logical ZZ readout was −1), teleportation-based
gates, repeat-until-success, or post-selection with abort. The decoder must
then output that logical bit after a bounded delay, and everything decoded
afterwards must be consistent with what it said.

### 7.2 Streaming Frontier

The offline decoder needs the whole syndrome before the first column. A
streaming version needs three changes, all compatible with the current data
structures:

1. **Feed syndrome bits as they arrive.** Start with q = (bits known so far)
   and XOR a newly observed round's detector bits into *every* state's key.
   XOR commutes, so this gives the same keys as starting with the full s.
2. **Gate the column order on time.** A column may be visited only when every
   detector it completes, and every detector it leaves active, has been
   observed, plus W−1 rounds of look-ahead, as in Quantinuum's fixed-lag
   decoder. The deadline order is already almost time-ordered (§3.2), so this
   mostly turns it into a sequence of per-round batches. The precomputed
   per-step tables (`_Order`) are unchanged.
3. **Bound the work per round.** The cost per round is (columns per round) ×
   (kept states). Measure its distribution, since the tail sets latency, and
   cap it with K. The paper reports a 99.9th percentile only about 3× the
   median.

Check: with W = ∞, streaming must reproduce the offline decoder bit for bit.

### 7.3 The commit rule

Suppose logical readout *m* is needed for feed-forward, and let λ_m be its
bit in the class label (see §7.5 for which bit that is). No fault after the
readout can flip λ_m, so once every column touching λ_m has been visited, λ_m
is fixed inside each state. Its posterior still depends on the *future*
syndrome, because faults just before the readout show up in later
detectors. The proposed rule:

1. **Wait** W rounds after the readout (the look-ahead).
2. **Decide**: P(λ_m = b) ∝ Σ over states with λ_m = b of mass × look-ahead.
   This is the same score used for pruning, which estimates how well each
   state can still be completed. Commit b = argmax.
3. **Condition**: drop every state with λ_m ≠ b, then clear bit m from all
   keys and merge again. The decoder now carries the posterior *given* the
   committed value, which matches the physical frame that feed-forward
   applied. This is the soft analogue of a (w, c) window's hard correction:
   only one bit is fixed, not a correction chain, and all other uncertainty
   carries on.
4. **Report confidence**: the dropped fraction of mass, 1 − P(b), is a free
   per-decision error estimate. It can drive an adaptive W (commit early
   when P(b) > 1 − ε, wait otherwise, up to a deadline) or flag a shot for
   post-selection.

To validate: on circuits with no real feed-forward, commit early and
compare the final logical error rate with the offline decoder as a function
of W. The gap is the price of committing. Then run a circuit that really
uses the bit (e.g. one-bit teleportation of a logical state through a Bell
pair) and check the final logical fidelity.

Open questions, which are the research part:

* Is the look-ahead score good enough for the *decision* in step 2? It is
  tuned for ranking within a step, not for calibrated probabilities. If not,
  a few rounds of extra look-ahead or a per-decision exact sub-frontier may
  be needed.
* How large must W be? It depends on how far a fault can be seen after it
  happens. One round of SWAP-superdense extraction suggests W = 1–2.
* What happens to the frontier width when a committed bit is cleared? It
  should shrink, since there are fewer classes to keep apart.

### 7.4 Per-observable restriction (from QuEra's fast correlated decoding)

Cain *et al.*, "Fast correlated decoding of transversal logical algorithms"
(arXiv:2505.13587), decode each *reliable logical product* (a readout
parity that is deterministic without noise) separately. They use only the
stabilizer measurements, in the matching basis, along that operator's
back-propagation through the circuit. Their Lemma 5 shows that every fault
that can flip the product is seen by those detectors. In DEM terms: for
observable k,

1. trace the observable back through the gates to get, for each block and
   each round, which Pauli type it carries (X, Z or both after S);
2. keep the detectors of that type on those blocks and rounds;
3. project every column onto the kept detectors and observable k, drop
   columns that become empty, and merge identical columns.

Each restricted DEM is decoded by its own Frontier, in parallel. What it
buys:

* the boundary width depends on the blocks *in that product's light cone*,
  not on the whole circuit (§3.2's growth with the number of blocks);
* the cross-block weight-3 faults become weight-2 within each restricted
  problem (QuEra Fig. 2b);
* a natural unit for streaming: each pending feed-forward bit gets its own
  small decoder.

What it costs: the X–Z correlation from Y errors is lost (detectors of the
other type are discarded), so it is an approximation of the full ML. Measure
the gap against the joint Frontier on GHZ and Mermin circuits.

This repo already has QuEra's first step: `LogicalCircuit.compile` tracks
the logical stabilizer state and declares exactly the deterministic readout
parities as observables. QuEra also show that decoding each block alone and
copying error assignments across a CNOT is not fault-tolerant. The
joint-vs-separate study in `docs/swap_superdense.md` §8 shows the same thing
for the lookup table. What is missing is step 1 above, back-propagation to a
per-round Pauli type. `_LogicalState` can do it by running the same
`PauliString.after` updates in reverse over the recorded gates.

### 7.5 Program support needed

Today an observable is declared only at the *end* of the deterministic
parity it belongs to, and its value is reported relative to the noiseless
one. For feed-forward we also need:

* each mid-circuit logical readout's *corrected* value. If the readout is
  50/50 random (it anticommutes with the state), its raw frame-corrected
  value is used as is and recorded as committed. Otherwise it is "decoded
  reliable product ⊕ already committed readouts in that product" (QuEra's
  step 5);
* observables that may include committed readouts, so later decoding is
  conditioned on them;
* a backend hook: in Guppy, a call into the decoder (Quantinuum's
  WebAssembly route) that returns the bit, then a classically controlled
  logical Pauli or S.

### 7.6 Suggested order of work

1. Streaming Frontier in Python (§7.2), with the W = ∞ check against
   offline decoding.
2. Commit rule (§7.3), validated on circuits without real feed-forward.
3. Program support for committed readouts (§7.5), plus one feed-forward
   circuit end to end on stim, then on Selene.
4. Per-observable restriction (§7.4) on many-block circuits.
5. A compiled core (Rust to WebAssembly, or the reference C++) once the
   semantics are fixed, timed per round against Helios's round time.

## 8. Code map

| file | contents |
|---|---|
| `color_code/frontier.py` | `FrontierDecoder`, `FrontierResult`, `natural_order`, `deadline_order`, `boundary_widths` |
| `color_code/frontier_demo.py` | the comparison in §4 |
| `color_code/decoder.py` | `dem_faults` (DEM → columns), `detector_key`, `LookupDecoder` |
| `tests/test_frontier.py` | exactness against brute force, single faults, beats lookup after CNOT |
