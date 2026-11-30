"""Aurora GPU AISA v1 toolchain: assembler and reference SIMT simulator.

Imports are lazy so that ``python3 -m aurora_asm.assembler`` (and
``python3 -m aurora_asm.asm``) do not pre-import the CLI module.

Typical use::

    from aurora_asm import assemble, run
    prog = assemble(open("tests/programs/vecadd.s").read())
    result = run(prog, grid=(1, 1, 1), block=(32, 1, 1))
    assert result.ok
"""

from __future__ import annotations

from . import isa

__version__ = "0.1.0"

__all__ = [
    "isa",
    "assemble",
    "assemble_file",
    "AssembledProgram",
    "AssemblyError",
    "InstructionRecord",
    "DEFAULT_DATA_BASE",
    "run",
    "Result",
    "Fault",
    "FaultCode",
    "load_program_words",
    "DEFAULT_MEMORY_BYTES",
    "DEFAULT_SMEM_BYTES",
    "DEFAULT_CONST_BYTES",
    "DEFAULT_MAX_STEPS",
]

_ASSEMBLER_NAMES = {
    "assemble", "assemble_file", "AssembledProgram", "AssemblyError",
    "InstructionRecord", "DEFAULT_DATA_BASE",
}
_EMU_NAMES = {
    "run", "Result", "Fault", "FaultCode", "load_program_words",
    "DEFAULT_MEMORY_BYTES", "DEFAULT_SMEM_BYTES", "DEFAULT_CONST_BYTES",
    "DEFAULT_MAX_STEPS",
}


def __getattr__(name: str):
    if name in _ASSEMBLER_NAMES:
        from . import assembler
        return getattr(assembler, name)
    if name in _EMU_NAMES:
        from . import emu
        return getattr(emu, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
