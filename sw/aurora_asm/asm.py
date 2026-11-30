"""Convenience CLI alias for :mod:`aurora_asm.assembler`.

``python3 -m aurora_asm.asm`` is equivalent to
``python3 -m aurora_asm.assembler``.
"""

from __future__ import annotations

from .assembler import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
