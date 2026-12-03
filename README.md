# Bell_QEC
Realisation of the Bell inequalities with fault-tolerant quantum error correction

## `color_code/`: logical circuits on colour codes

Logical circuits on the Steane [[7,1,3]] code (and triangular colour codes
in general, `triangular(d)`), with the syndrome extraction of Lavasani et al.
(Quantinuum 2026): Bell-flag state preparation and SWAP-superdense syndrome
rounds. See [docs/swap_superdense.md](docs/swap_superdense.md) for how the circuit works.

```python
from color_code import LogicalCircuit, Noise, steane, to_stim
from color_code.guppy_backend import to_guppy

lc = LogicalCircuit(steane()).prepare(0, "Z").syndrome(rounds=3).measure(0, "Z")
prog = lc.compile()                          # gates + Pauli frame + detectors
circuit = to_stim(prog, Noise.uniform(1e-3))  # simulate / build the DEM
program = to_guppy(prog)                     # same circuit for Selene / Helios
```

```bash
uv run python -m color_code.memory_demo   # distance, logical error rates, Selene check
uv run pytest                              # 31 checks, ~10 s
```
