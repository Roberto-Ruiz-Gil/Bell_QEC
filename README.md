# Bell_QEC
Realisation of the Bell inequalities with fault-tolerant quantum error correction

## `color_code/`: logical circuits on colour codes

Logical circuits on the Steane [[7,1,3]] code (and triangular colour codes
in general, `triangular(d)`), with the syndrome extraction of Lavasani et al.
(Quantinuum 2026): Bell-flag state preparation and SWAP-superdense syndrome
rounds, and transversal logical H, S and CNOT. See [docs/swap_superdense.md](docs/swap_superdense.md) for how the circuit works.

```python
from color_code import LogicalCircuit, Noise, steane, to_stim
from color_code.guppy_backend import to_guppy

lc = LogicalCircuit(steane(), n_blocks=2)
lc.prepare(0, "X").prepare(1, "Z").syndrome(rounds=2)
lc.cx(0, 1).syndrome(rounds=2)               # transversal H, S, S-dagger, CNOT
lc.measure(0, "Z").measure(1, "Z")           # observable: Z0 Z1
prog = lc.compile()                          # gates + Pauli frame + detectors
circuit = to_stim(prog, Noise.uniform(1e-3))  # simulate / build the DEM
program = to_guppy(prog)                     # same circuit for Selene / Helios
```

Decoding: `color_code.decoder.LookupDecoder` (distance 3, weight-≤2 table) and
`color_code.frontier.FrontierDecoder` (any distance, approximate
maximum-likelihood; see [docs/frontier.md](docs/frontier.md), which also lays out
the next step, committing logical decisions mid-circuit).

> **Note:** `FrontierDecoder` is still experimental, under test and a process of
> human understanding, and in active development. Its interface and defaults
> may change. Treat its results as preliminary, and cross-check them against
> `LookupDecoder` at distance 3.

```bash
uv run python -m color_code.memory_demo   # distance, logical error rates, Selene check
uv run python -m color_code.frontier_demo # Frontier vs lookup on the same shots
uv run pytest                              # 88 checks, ~30 s
```
