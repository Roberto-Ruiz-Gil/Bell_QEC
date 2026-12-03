"""Logical circuits on colour codes, starting with the Steane [[7, 1, 3]] code.

Syndrome extraction follows Lavasani et al., "Quantum error correction well
below the color code threshold" (Quantinuum, 2026): Bell-flag state
preparation and SWAP-superdense syndrome rounds. See ``docs/swap_superdense.md``.
"""

from color_code.code import ColorCode, Face, steane, triangular
from color_code.logical import LogicalCircuit, memory
from color_code.program import Program
from color_code.stim_backend import Noise, to_stim

__all__ = ["ColorCode", "Face", "LogicalCircuit", "Noise", "Program", "memory", "steane", "to_stim", "triangular"]
