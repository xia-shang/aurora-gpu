"""AISA capability/ABI descriptor (docs/16-aisa-v2.md §3.4, §8.3).

The reference toolchain emits a small binary descriptor so that a loader or a
kernel launcher can select an ISA path without executing probe code:

* the ELF note ``.note.aurora.isa`` (this module), and
* the capability fields in the assembler's JSON metadata
  (``isa_version``/``isa_features``/``e_flags``).

The note payload is an ELF note (``namesz``, ``descsz``, ``type`` followed by
the padded name and descriptor)::

    name = b"Aurora\\0"                 (namesz 7, padded to 8)
    type = 1                            (AISA ISA capability)
    desc = u32 isa_version
           u32 isa_features
           u32 e_flags
           u32 reserved (must be zero)

``isa_version`` and ``isa_features`` are exactly what ``S2R %isa_version`` and
``S2R %isa_features`` return on the target machine, so a loader can compare
the descriptor with :func:`aurora_asm.isa.ISA_VERSION` /
:func:`aurora_asm.isa.ISA_FEATURES`.  ``e_flags`` bit 0 is the proposed ELF
flag for an AISA v2 image (the rest of ``e_flags`` is ELF-machine-specific and
reserved by this proposal).

The descriptor is a *toolchain* mechanism: no ELF loader, driver or hardware
consumes it yet (docs/16 §9.4).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from . import isa

__all__ = [
    "NOTE_SECTION", "NOTE_NAME", "NOTE_TYPE_ISA", "NOTE_DESCRIPTOR_SIZE",
    "ELF_EF_AURORA_V2", "IsaCapability", "build_note", "parse_note",
    "capability_for_target",
]

#: Section name of the ELF note.
NOTE_SECTION = ".note.aurora.isa"
#: ELF note name (the terminating NUL is part of ``namesz``).
NOTE_NAME = b"Aurora\0"
#: ELF note type for an AISA ISA capability descriptor.
NOTE_TYPE_ISA = 1
#: ``u32 isa_version, u32 isa_features, u32 e_flags, u32 reserved``.
NOTE_DESCRIPTOR_SIZE = 16
#: Proposed ELF ``e_flags`` bit 0: the image contains AISA v2 instructions.
ELF_EF_AURORA_V2 = 1

_NOTE_HEADER = struct.Struct("<III")
_DESCRIPTOR = struct.Struct("<IIII")


@dataclass(frozen=True)
class IsaCapability:
    """One parsed capability descriptor."""

    isa_version: int
    isa_features: int
    e_flags: int = 0

    @property
    def is_v2(self) -> bool:
        return (self.isa_version >> 16) >= 2

    @property
    def feature_names(self) -> list[str]:
        return [
            name for bit, name in enumerate(isa.ISA_FEATURE_NAMES)
            if self.isa_features & (1 << bit)
        ]

    def to_dict(self) -> dict[str, object]:
        return {
            "isa_version": f"0x{self.isa_version:08x}",
            "isa_features": f"0x{self.isa_features:08x}",
            "e_flags": self.e_flags,
            "is_v2": self.is_v2,
            "feature_names": self.feature_names,
        }


def capability_for_target(isa_mode: str) -> IsaCapability:
    """Return the descriptor a v1 or v2 target advertises."""
    if isa_mode == "v2":
        return IsaCapability(isa.ISA_VERSION, isa.ISA_FEATURES,
                             ELF_EF_AURORA_V2)
    if isa_mode == "v1":
        return IsaCapability(isa.ISA_VERSION_V1, 0, 0)
    raise ValueError(f"isa mode {isa_mode!r} is not v1 or v2")


def _padded(data: bytes, alignment: int = 4) -> bytes:
    remainder = len(data) % alignment
    return data if remainder == 0 else data + b"\0" * (alignment - remainder)


def build_note(*, isa_version: int, isa_features: int,
               e_flags: int = 0) -> bytes:
    """Build the ELF ``.note.aurora.isa`` note for an image."""
    for name, value in (("isa_version", isa_version),
                        ("isa_features", isa_features),
                        ("e_flags", e_flags)):
        if not 0 <= value <= 0xFFFF_FFFF:
            raise ValueError(f"{name} {value} does not fit in 32 bits")
    name = _padded(NOTE_NAME)
    desc = _DESCRIPTOR.pack(isa_version, isa_features, e_flags, 0)
    return _NOTE_HEADER.pack(len(NOTE_NAME), len(desc), NOTE_TYPE_ISA) + \
        name + desc


def parse_note(data: bytes) -> IsaCapability:
    """Parse and validate one ``.note.aurora.isa`` note.

    Raises :class:`ValueError` for a truncated/malformed note, a foreign note
    name or type, or a non-zero reserved descriptor word.
    """
    if len(data) < _NOTE_HEADER.size:
        raise ValueError("ELF note is truncated (header)")
    namesz, descsz, note_type = _NOTE_HEADER.unpack_from(data, 0)
    if note_type != NOTE_TYPE_ISA:
        raise ValueError(f"unexpected ELF note type {note_type}, "
                         f"expected {NOTE_TYPE_ISA}")
    if descsz != NOTE_DESCRIPTOR_SIZE:
        raise ValueError(f"unexpected note descriptor size {descsz}, "
                         f"expected {NOTE_DESCRIPTOR_SIZE}")
    offset = _NOTE_HEADER.size
    name_end = offset + namesz
    if len(data) < name_end + descsz:
        raise ValueError("ELF note is truncated (name/descriptor)")
    name = data[offset:name_end]
    if name != NOTE_NAME:
        raise ValueError(f"unexpected ELF note name {name!r}, "
                         f"expected {NOTE_NAME!r}")
    offset = (name_end + 3) & ~3
    if len(data) < offset + descsz:
        raise ValueError("ELF note is truncated (descriptor)")
    isa_version, isa_features, e_flags, reserved = _DESCRIPTOR.unpack_from(
        data, offset)
    if reserved:
        raise ValueError("ELF note reserved descriptor word is non-zero")
    return IsaCapability(isa_version, isa_features, e_flags)
