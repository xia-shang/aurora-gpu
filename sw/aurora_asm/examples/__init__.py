"""Example generators for the Aurora GPU software stack.

Currently this package contains :mod:`aurora_asm.examples.matmul_gen`, a
dependency-free helper that emits ``.s`` data sections or flat device images
for the INT8/FP32 matrix-multiply kernels in ``tests/programs``.
"""

from __future__ import annotations

__all__ = ["matmul_gen"]
