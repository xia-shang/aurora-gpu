"""AISA v1 instruction encoding -- the single source of truth.

Every AISA instruction is one 64-bit little-endian word.  This module owns the
field layout, the opcode tables, register parsing/formatting, :func:`encode`,
:func:`decode` and :func:`disasm`.  The assembler and the reference simulator
both import the definitions from here so that the encoding exists in exactly
one place.

Field layout (bits, MSB first)::

    63      60 59    54 53 52 51 49 48 47   43 42 41   37 36 35   31 30   26 25      8 7  5 4 3 2 1 0
    +----------+--------+--+--+-----+--+-------+--+-------+--+-------+--+------+--------+----+--+-+-+-+-+
    |  class   |  op    |PE|PI| pred|RU|  rd   |RU|  ra   |RU|  rb   |  rc     | imm18  |typ |S |A|N|A|N|
    +----------+--------+--+--+-----+--+-------+--+-------+--+-------+--+------+--------+----+--+-+-+-+-+

* ``PE``/``PI``/``pred`` select the per-lane predicate.
* ``RU`` bits mark an operand as a uniform register (UR0..UR15).
* ``imm18`` is an 18-bit payload: signed immediate, byte offset, special
  register id, LUT, selector or branch delta depending on the instruction.
  ``Instruction.imm18`` stores the raw 18-bit pattern; use
  ``Instruction.simm18`` for its sign-extended value.
* ``typ`` is the type/width field, ``S`` the FP saturate bit, and the four
  low bits are ``abs_a/neg_a/abs_b/neg_b`` (bit 3/2/1/0 respectively).

The encoding follows ``docs/01-isa.md`` (AISA v1).  Documented clarifications
(the ISA text is ambiguous in a few places) are listed in
``sw/aurora_asm/README.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

__all__ = [
    # field layout
    "SHIFT_CLASS", "SHIFT_OP", "SHIFT_PE", "SHIFT_PI", "SHIFT_PRED",
    "SHIFT_RD_UNI", "SHIFT_RD", "SHIFT_RA_UNI", "SHIFT_RA", "SHIFT_RB_UNI",
    "SHIFT_RB", "SHIFT_RC", "SHIFT_IMM18", "SHIFT_TYP", "SHIFT_SAT",
    "SHIFT_ABS_A", "SHIFT_NEG_A", "SHIFT_ABS_B", "SHIFT_NEG_B",
    # classes and types
    "CLS_ALU", "CLS_FP", "CLS_MEM", "CLS_CTRL", "CLS_MISC", "CLS_TEX",
    "CLS_MMA", "CLS_SYS", "CLASS_NAMES",
    "TYP_U8", "TYP_S8", "TYP_U16", "TYP_S16", "TYP_U32", "TYP_S32",
    "TYP_U64", "TYP_128", "TYP_F32", "TYP_F16", "TYP_BF16", "TYP_F64",
    # scoped-memory ordering (docs/16-aisa-v2.md §5.4, §7.3)
    "SCOPE_CTA", "SCOPE_GPU", "SCOPE_SYS", "SCOPE_NAMES",
    "ORDER_RELAXED", "ORDER_ACQ", "ORDER_REL", "ORDER_ACQ_REL",
    "ORDER_NAMES", "MEMBAR_ORDER_ACQ_REL", "MEMBAR_ORDER_RELAXED",
    "MEMBAR_ORDER_ACQ", "MEMBAR_ORDER_REL", "MEMBAR_ORDER_NAMES",
    "membar_imm18", "scoped_scope", "scoped_order",
    # ISA capability descriptor (docs/16-aisa-v2.md §3.4, §8.3)
    "ISA_VERSION_V1", "ISA_VERSION", "ISA_FEATURE_NAMES", "ISA_FEATURES",
    "ISA_FEATURE_V2C_NUMERICS", "ISA_FEATURE_V2C_ADDRESSING",
    "ISA_FEATURE_V2L", "ISA_FEATURE_DIVERGENCE",
    "ISA_FEATURE_SCOPED_MEMORY", "ISA_FEATURE_FP8", "ISA_FEATURE_TF32",
    "ISA_FEATURE_INT4", "ISA_FEATURE_SUBGROUP",
    # v2 subgroup/warp operations (docs/16-aisa-v2.md §4.5)
    "REDUX_SELECTOR_NAMES", "REDUX_ADD", "REDUX_MIN", "REDUX_MAX",
    "REDUX_AND", "REDUX_OR", "REDUX_XOR",
    "SUBGROUP_MISC_OPS",
    # instruction
    "Instruction", "encode", "decode", "sign_extend", "fits_signed",
    "wrap32", "wrap64",
    # v2-L 128-bit word (docs/16-aisa-v2.md §7.4)
    "V2L_MARKER", "V2L_CLASS_ESCAPE", "V2L_CLASS_NAMES",
    "V2L_CLASS_ALU", "V2L_CLASS_FP", "V2L_CLASS_MEM", "V2L_CLASS_CTRL",
    "V2L_CLASS_MISC", "V2L_CLASS_TEX", "V2L_CLASS_MMA", "V2L_CLASS_UNIFORM",
    "V2L_CLASS_SYSTEM", "V2L_CLASS_VECTOR",
    "SHIFT_L_CLASS", "SHIFT_L_OP", "SHIFT_L_RD", "SHIFT_L_RA", "SHIFT_L_RB",
    "SHIFT_L_RC", "SHIFT_L_TYP", "SHIFT_L_IMM32", "SHIFT_L_PE", "SHIFT_L_PI",
    "SHIFT_L_PRED", "SHIFT_L_SCOPE", "SHIFT_L_ROUND", "SHIFT_L_CACHEOP",
    "SHIFT_L_FLAGS", "SHIFT_L_ABSNEG", "SHIFT_L_AUX",
    "parse_gpr8", "parse_ur8", "LongInstruction", "encode_long", "decode_long", "is_long_word",
    "long_words", "LongOpInfo", "ALL_LONG_OP_INFOS", "LONG_MNEMONICS",
    "LONG_OPINFO_BY_KEY", "lookup_long_mnemonic",
    "long_opinfo_for_instruction", "disasm_long",
    # registers
    "MAX_GPR", "MAX_GPR_V1", "MAX_VREG",
    "parse_gpr", "parse_ur", "parse_pred", "parse_vreg", "parse_register",
    "format_gpr", "format_ur", "format_pred", "format_vreg",
    "parse_special_register", "format_special_register",
    "SPECIAL_REGISTER_NAMES", "SPECIAL_REGISTERS",
    # opcode metadata / disassembly
    "Operand", "OpInfo", "ALL_OP_INFOS", "MNEMONICS", "OPINFO_BY_KEY",
    "lookup_mnemonic", "opinfo_for_instruction", "disasm",
    "TEX_OPS", "MMA_OPS", "ATOM_SELECTOR_NAMES",
    # class-6 MMA fragment geometry (see docs/mma.md and aurora_asm.mma)
    "MMA_M", "MMA_N", "MMA_K", "MMA_A_BLOCK", "MMA_B_BLOCK", "MMA_D_BLOCK",
    "MMA_INT8_A_REGS", "MMA_INT8_B_REGS", "MMA_F16_A_REGS", "MMA_F16_B_REGS",
    "MMA_OPS_INT8", "MMA_OPS_F16",
]

# ---------------------------------------------------------------------------
# Field layout
# ---------------------------------------------------------------------------

SHIFT_CLASS = 60
SHIFT_OP = 54
SHIFT_PE = 53
SHIFT_PI = 52
SHIFT_PRED = 49
SHIFT_RD_UNI = 48
SHIFT_RD = 43
SHIFT_RA_UNI = 42
SHIFT_RA = 37
SHIFT_RB_UNI = 36
SHIFT_RB = 31
SHIFT_RC = 26
SHIFT_IMM18 = 8
SHIFT_TYP = 5
SHIFT_SAT = 4
SHIFT_ABS_A = 3
SHIFT_NEG_A = 2
SHIFT_ABS_B = 1
SHIFT_NEG_B = 0

OP_IMM_FORM = 0x20  # bit 5 of the 6-bit opcode field

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
MASK18 = (1 << 18) - 1

#: Number of addressable 32-bit GPRs in AISA v2 (v2-L 8-bit fields).
MAX_GPR = 64
#: A v1/v2-C 64-bit word has 5-bit register fields, so it reaches R0..R31.
MAX_GPR_V1 = 32
#: Number of 128-bit vector views ``V0..V15`` (docs/16-aisa-v2.md §3.2).
MAX_VREG = 16

# Instruction classes.
CLS_ALU = 0
CLS_FP = 1
CLS_MEM = 2
CLS_CTRL = 3
CLS_MISC = 4
CLS_TEX = 5
CLS_MMA = 6
CLS_SYS = 7

CLASS_NAMES = {
    CLS_ALU: "ALU",
    CLS_FP: "FP",
    CLS_MEM: "MEM",
    CLS_CTRL: "CTRL",
    CLS_MISC: "MISC",
    CLS_TEX: "TEX",
    CLS_MMA: "MMA",
    CLS_SYS: "SYS",
}

# Type / width encodings.  For ALU/MEM the three-bit ``typ`` field is the
# width/signedness code; for FP it is the operand format.
TYP_U8 = 0
TYP_S8 = 1
TYP_U16 = 2
TYP_S16 = 3
TYP_U32 = 4
TYP_S32 = 5
TYP_U64 = 6
TYP_128 = 7

TYP_F32 = 0
TYP_F16 = 1
TYP_BF16 = 2
TYP_F64 = 3

# ---------------------------------------------------------------------------
# ISA capability descriptor (docs/16-aisa-v2.md §3.4, §8.3)
#
# ``S2R %isa_version`` returns the major/minor version in bits [15:8]/[7:0];
# ``S2R %isa_features`` returns this feature bitmask.  The reference models
# implement every slice listed here, so a v2 reference machine reports
# ``ISA_FEATURES`` = 0x1ff.  A v1-only machine returns 0 from both registers.
# The constants are mirrored by ``kIsaVersion``/``kIsaFeatures`` in
# ``thirdparty/aurora-gem5/src/dev/aurora/aurora_isa.hh``.
# ---------------------------------------------------------------------------

ISA_VERSION_V1 = 0x0001_0000
ISA_VERSION = 0x0002_0000  # AISA v2.0

ISA_FEATURE_V2C_NUMERICS = 1 << 0
ISA_FEATURE_V2C_ADDRESSING = 1 << 1
ISA_FEATURE_V2L = 1 << 2
ISA_FEATURE_DIVERGENCE = 1 << 3
ISA_FEATURE_SCOPED_MEMORY = 1 << 4
ISA_FEATURE_FP8 = 1 << 5
ISA_FEATURE_TF32 = 1 << 6
ISA_FEATURE_INT4 = 1 << 7
ISA_FEATURE_SUBGROUP = 1 << 8

ISA_FEATURE_NAMES: tuple[str, ...] = (
    "v2c_numerics",
    "v2c_addressing",
    "v2l",
    "divergence",
    "scoped_memory",
    "fp8",
    "tf32",
    "int4",
    "subgroup",
)

#: Feature bitmask advertised by the v2 reference machine (all slices).
ISA_FEATURES = (1 << len(ISA_FEATURE_NAMES)) - 1

# ---------------------------------------------------------------------------
# v2-L: 128-bit words (AISA v2, docs/16-aisa-v2.md §7.4)
#
# A v2-L instruction is two little-endian 64-bit halves: ``lo`` at the
# instruction address and ``hi`` at address+8.  ``lo[63:60] = 7`` (the v1
# class-7 escape) and ``lo[59:54] = 0x3f`` (the v2-L marker) are checked by
# every decoder.  The remaining fields are:
#
#   lo: class[3:0] op[5:0] rd[7:0] ra[7:0] rb[7:0] rc[7:0] typ[7:0] 0
#   hi: imm32 PE PI pred[2:0] scope[2:0] round[2:0] cacheop[2:0]
#       flags[1:0] absneg[3:0] aux[3:0] 0
#
# The v2-L class is a *separate* namespace from the v1 4-bit ``CLS_*`` values:
# it is only meaningful once the two marker fields matched.
# ---------------------------------------------------------------------------

V2L_CLASS_ESCAPE = 7
V2L_MARKER = 0x3F

V2L_CLASS_ALU = 0
V2L_CLASS_FP = 1
V2L_CLASS_MEM = 2
V2L_CLASS_CTRL = 3
V2L_CLASS_MISC = 4
V2L_CLASS_TEX = 5
V2L_CLASS_MMA = 6
V2L_CLASS_UNIFORM = 7
V2L_CLASS_SYSTEM = 8
V2L_CLASS_VECTOR = 9

V2L_CLASS_NAMES = {
    V2L_CLASS_ALU: "ALU",
    V2L_CLASS_FP: "FP",
    V2L_CLASS_MEM: "MEM",
    V2L_CLASS_CTRL: "CTRL",
    V2L_CLASS_MISC: "MISC",
    V2L_CLASS_TEX: "TEX",
    V2L_CLASS_MMA: "MMA",
    V2L_CLASS_UNIFORM: "UNIFORM",
    V2L_CLASS_SYSTEM: "SYSTEM",
    V2L_CLASS_VECTOR: "VECTOR",
}

# lo shifts
SHIFT_L_CLASS = 50
SHIFT_L_OP = 44
SHIFT_L_RD = 36
SHIFT_L_RA = 28
SHIFT_L_RB = 20
SHIFT_L_RC = 12
SHIFT_L_TYP = 4

# hi shifts
SHIFT_L_IMM32 = 32
SHIFT_L_PE = 31
SHIFT_L_PI = 30
SHIFT_L_PRED = 27
SHIFT_L_SCOPE = 24
SHIFT_L_ROUND = 21
SHIFT_L_CACHEOP = 18
SHIFT_L_FLAGS = 16
SHIFT_L_ABSNEG = 12
SHIFT_L_AUX = 8

# ---------------------------------------------------------------------------
# Scoped-memory ordering (AISA v2, docs/16-aisa-v2.md §5.4)
#
# Scope inclusion is CTA (0) subset GPU (1) subset SYS (2).  The v2-C
# reference slice carries the scope and order of a scoped memory operation in
# the otherwise-reserved ``abs_a/neg_a`` (scope) and ``abs_b/neg_b`` (order)
# bits of the class-7 word (see docs/16-aisa-v2.md §7.3).
# ---------------------------------------------------------------------------

SCOPE_CTA = 0
SCOPE_GPU = 1
SCOPE_SYS = 2
SCOPE_NAMES = ("CTA", "GPU", "SYS")

ORDER_RELAXED = 0
ORDER_ACQ = 1
ORDER_REL = 2
ORDER_ACQ_REL = 3
ORDER_NAMES = ("RELAXED", "ACQ", "REL", "ACQ_REL")

#: ``MEMBAR``/``FENCE`` order codes.  They differ from :data:`ORDER_*`
#: because the legacy v1 encodings (``imm18`` 0/1/2) must remain
#: ``ACQ_REL.CTA/GPU/SYS``: order 0 is ACQ_REL, so the old words are unchanged.
MEMBAR_ORDER_ACQ_REL = 0
MEMBAR_ORDER_RELAXED = 1
MEMBAR_ORDER_ACQ = 2
MEMBAR_ORDER_REL = 3
MEMBAR_ORDER_NAMES = ("ACQ_REL", "RELAXED", "ACQ", "REL")


def membar_imm18(order: int, scope: int) -> int:
    """Pack a ``MEMBAR``/``FENCE`` order and scope into the v1 ``imm18`` field."""
    if not 0 <= order <= 3:
        raise ValueError(f"MEMBAR order code {order} does not fit in 2 bits")
    if not 0 <= scope <= 2:
        raise ValueError(f"scope {scope} is not CTA/GPU/SYS")
    return (order << 3) | scope


def scoped_scope(inst: "Instruction") -> int:
    """Decode the 2-bit scope of a scoped-memory class-7 instruction."""
    return (2 if inst.abs_a else 0) | (1 if inst.neg_a else 0)


def scoped_order(inst: "Instruction") -> int:
    """Decode the 2-bit order of a scoped-memory class-7 instruction."""
    return (2 if inst.abs_b else 0) | (1 if inst.neg_b else 0)


def sign_extend(value: int, bits: int) -> int:
    """Sign-extend ``value`` from ``bits`` to an arbitrary-width Python int."""
    mask = (1 << bits) - 1
    value &= mask
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def fits_signed(value: int, bits: int) -> bool:
    """True if ``value`` fits in a signed two's-complement field of ``bits``."""
    return -(1 << (bits - 1)) <= value < (1 << (bits - 1))


def wrap32(value: int) -> int:
    return value & MASK32


def wrap64(value: int) -> int:
    return value & MASK64


# ---------------------------------------------------------------------------
# Instruction dataclass, encode/decode
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Instruction:
    """A decoded AISA instruction.

    All fields mirror the bit fields of the 64-bit encoding.  ``imm18`` is the
    raw (unsigned) 18-bit payload; use :attr:`simm18` for the sign-extended
    interpretation.  ``op`` includes the immediate-form bit (bit 5).
    """

    cls: int = 0
    op: int = 0
    pe: bool = False
    pi: bool = False
    pred: int = 0
    rd_uni: bool = False
    rd: int = 0
    ra_uni: bool = False
    ra: int = 0
    rb_uni: bool = False
    rb: int = 0
    rc: int = 0
    imm18: int = 0
    typ: int = 0
    sat: bool = False
    abs_a: bool = False
    neg_a: bool = False
    abs_b: bool = False
    neg_b: bool = False

    # -- convenience ------------------------------------------------------
    @property
    def op_base(self) -> int:
        """Opcode with the immediate-form bit removed."""
        return self.op & 0x1F

    @property
    def imm_form(self) -> bool:
        """True when op bit 5 selects the immediate form."""
        return bool(self.op & OP_IMM_FORM)

    @property
    def simm18(self) -> int:
        """The sign-extended 18-bit immediate."""
        return sign_extend(self.imm18, 18)

    def encode(self) -> int:
        return encode(self)

    def replace(self, **changes: object) -> "Instruction":
        return replace(self, **changes)

    def mnemonic(self) -> str:
        """Canonical mnemonic (including type/sat suffixes) for this word."""
        info = opinfo_for_instruction(self)
        if info is None:
            return ".dword"
        return info.mnemonic + _mnemonic_suffix(self, info)


def _check_field(value: int, bits: int, name: str) -> int:
    value = int(value)
    if not 0 <= value < (1 << bits):
        raise ValueError(f"{name}={value} does not fit in {bits} bits")
    return value


def encode(inst: Instruction | None = None, /, **fields: object) -> int:
    """Encode an :class:`Instruction` (or keyword fields) into a 64-bit word.

    ``encode(inst)`` and ``encode(cls=..., op=..., rd=...)`` are both accepted.
    ``imm18`` may be given either as an unsigned 18-bit pattern or a negative
    Python int; it is masked to 18 bits.
    """
    if inst is None:
        inst = Instruction(**fields)  # type: ignore[arg-type]
    elif fields:
        inst = replace(inst, **fields)  # type: ignore[arg-type]
    if not isinstance(inst, Instruction):
        raise TypeError("encode() expects an Instruction or keyword fields")

    word = 0
    word |= _check_field(inst.cls, 4, "cls") << SHIFT_CLASS
    word |= _check_field(inst.op, 6, "op") << SHIFT_OP
    word |= (1 if inst.pe else 0) << SHIFT_PE
    word |= (1 if inst.pi else 0) << SHIFT_PI
    word |= _check_field(inst.pred, 3, "pred") << SHIFT_PRED
    word |= (1 if inst.rd_uni else 0) << SHIFT_RD_UNI
    word |= _check_field(inst.rd, 5, "rd") << SHIFT_RD
    word |= (1 if inst.ra_uni else 0) << SHIFT_RA_UNI
    word |= _check_field(inst.ra, 5, "ra") << SHIFT_RA
    word |= (1 if inst.rb_uni else 0) << SHIFT_RB_UNI
    word |= _check_field(inst.rb, 5, "rb") << SHIFT_RB
    word |= _check_field(inst.rc, 5, "rc") << SHIFT_RC
    imm = int(inst.imm18)
    if not -(1 << 17) <= imm <= MASK18:
        raise ValueError(f"imm18={imm} does not fit in 18 bits")
    word |= (imm & MASK18) << SHIFT_IMM18
    word |= _check_field(inst.typ, 3, "typ") << SHIFT_TYP
    word |= (1 if inst.sat else 0) << SHIFT_SAT
    word |= (1 if inst.abs_a else 0) << SHIFT_ABS_A
    word |= (1 if inst.neg_a else 0) << SHIFT_NEG_A
    word |= (1 if inst.abs_b else 0) << SHIFT_ABS_B
    word |= (1 if inst.neg_b else 0) << SHIFT_NEG_B
    return word


def decode(word: int) -> Instruction:
    """Decode a 64-bit AISA word into every field.

    Unknown/illegal opcodes are still decoded; :func:`disasm` reports them as
    ``.dword`` and the emulator raises an illegal-instruction fault.
    """
    word = int(word)
    if not 0 <= word <= MASK64:
        raise ValueError(f"instruction word 0x{word:x} does not fit in 64 bits")
    return Instruction(
        cls=(word >> SHIFT_CLASS) & 0xF,
        op=(word >> SHIFT_OP) & 0x3F,
        pe=bool((word >> SHIFT_PE) & 1),
        pi=bool((word >> SHIFT_PI) & 1),
        pred=(word >> SHIFT_PRED) & 0x7,
        rd_uni=bool((word >> SHIFT_RD_UNI) & 1),
        rd=(word >> SHIFT_RD) & 0x1F,
        ra_uni=bool((word >> SHIFT_RA_UNI) & 1),
        ra=(word >> SHIFT_RA) & 0x1F,
        rb_uni=bool((word >> SHIFT_RB_UNI) & 1),
        rb=(word >> SHIFT_RB) & 0x1F,
        rc=(word >> SHIFT_RC) & 0x1F,
        imm18=(word >> SHIFT_IMM18) & MASK18,
        typ=(word >> SHIFT_TYP) & 0x7,
        sat=bool((word >> SHIFT_SAT) & 1),
        abs_a=bool((word >> SHIFT_ABS_A) & 1),
        neg_a=bool((word >> SHIFT_NEG_A) & 1),
        abs_b=bool((word >> SHIFT_ABS_B) & 1),
        neg_b=bool((word >> SHIFT_NEG_B) & 1),
    )


@dataclass(frozen=True, slots=True)
class LongInstruction:
    """A decoded AISA v2-L 128-bit instruction (docs/16-aisa-v2.md §7.4).

    ``rd``/``ra``/``rb``/``rc`` are 8-bit register fields.  For vector
    instructions they hold the *base* GPR index ``4n`` of the ``Vn`` view, so a
    vector operand is written ``Vn`` and aliases ``R4n..R4n+3``.  ``typ`` is
    the 8-bit type/format selector.  ``imm32`` is stored as the raw 32-bit
    pattern; use :attr:`simm32` for its sign-extended value.

    ``flags[1:0]`` is the memory order (RELAXED/ACQ/REL/ACQ_REL) for the
    reference-slice loads/stores; ``scope[2:0]`` is CTA/GPU/SYS.
    """

    vcls: int = 0
    vop: int = 0
    rd: int = 0
    ra: int = 0
    rb: int = 0
    rc: int = 0
    typ: int = 0
    imm32: int = 0
    pe: bool = False
    pi: bool = False
    pred: int = 0
    scope: int = 0
    round: int = 0
    cacheop: int = 0
    flags: int = 0
    absneg: int = 0
    aux: int = 0

    @property
    def simm32(self) -> int:
        """The sign-extended 32-bit immediate."""
        return sign_extend(self.imm32, 32)

    def replace(self, **changes: object) -> "LongInstruction":
        return replace(self, **changes)

    def encode(self) -> tuple[int, int]:
        return encode_long(self)

    def mnemonic(self) -> str:
        info = long_opinfo_for_instruction(self)
        if info is None:
            return ".qword"
        return info.mnemonic


def is_long_word(word: int) -> bool:
    """True when a 64-bit word carries the v2-L escape and marker."""
    word = int(word)
    return ((word >> SHIFT_CLASS) & 0xF) == V2L_CLASS_ESCAPE and (
        (word >> SHIFT_OP) & 0x3F) == V2L_MARKER


def _check_long_field(value: int, bits: int, name: str) -> int:
    value = int(value)
    if not 0 <= value < (1 << bits):
        raise ValueError(f"{name}={value} does not fit in {bits} bits")
    return value


def encode_long(inst: LongInstruction | None = None, /,
                **fields: object) -> tuple[int, int]:
    """Encode a :class:`LongInstruction` into ``(lo, hi)`` 64-bit words.

    ``imm32`` may be given as a signed Python int; it is masked to 32 bits.
    ``lo[3:0]`` and ``hi[7:0]`` are always written as zero (reserved).
    """
    if inst is None:
        inst = LongInstruction(**fields)  # type: ignore[arg-type]
    elif fields:
        inst = replace(inst, **fields)  # type: ignore[arg-type]
    if not isinstance(inst, LongInstruction):
        raise TypeError("encode_long() expects a LongInstruction or keyword "
                        "fields")

    lo = 0
    lo |= _check_long_field(V2L_CLASS_ESCAPE, 4, "class escape") << SHIFT_CLASS
    lo |= _check_long_field(V2L_MARKER, 6, "v2-L marker") << SHIFT_OP
    lo |= _check_long_field(inst.vcls, 4, "vcls") << SHIFT_L_CLASS
    lo |= _check_long_field(inst.vop, 6, "vop") << SHIFT_L_OP
    lo |= _check_long_field(inst.rd, 8, "rd") << SHIFT_L_RD
    lo |= _check_long_field(inst.ra, 8, "ra") << SHIFT_L_RA
    lo |= _check_long_field(inst.rb, 8, "rb") << SHIFT_L_RB
    lo |= _check_long_field(inst.rc, 8, "rc") << SHIFT_L_RC
    lo |= _check_long_field(inst.typ, 8, "typ") << SHIFT_L_TYP

    imm = int(inst.imm32)
    if not -(1 << 31) <= imm <= MASK32:
        raise ValueError(f"imm32={imm} does not fit in 32 bits")

    hi = 0
    hi |= (imm & MASK32) << SHIFT_L_IMM32
    hi |= (1 if inst.pe else 0) << SHIFT_L_PE
    hi |= (1 if inst.pi else 0) << SHIFT_L_PI
    hi |= _check_long_field(inst.pred, 3, "pred") << SHIFT_L_PRED
    hi |= _check_long_field(inst.scope, 3, "scope") << SHIFT_L_SCOPE
    hi |= _check_long_field(inst.round, 3, "round") << SHIFT_L_ROUND
    hi |= _check_long_field(inst.cacheop, 3, "cacheop") << SHIFT_L_CACHEOP
    hi |= _check_long_field(inst.flags, 2, "flags") << SHIFT_L_FLAGS
    hi |= _check_long_field(inst.absneg, 4, "absneg") << SHIFT_L_ABSNEG
    hi |= _check_long_field(inst.aux, 4, "aux") << SHIFT_L_AUX
    return lo, hi


def long_words(inst: LongInstruction) -> list[int]:
    """Return the two 64-bit words of a v2-L instruction, low half first."""
    lo, hi = encode_long(inst)
    return [lo, hi]


def decode_long(lo: int, hi: int) -> LongInstruction:
    """Decode the two 64-bit halves of a v2-L word.

    Raises :class:`ValueError` for a missing marker or for a non-zero
    reserved field, so the emulator can turn it into an illegal-instruction
    fault.  Register/type range checks belong to the executor.
    """
    lo = int(lo)
    hi = int(hi)
    if not 0 <= lo <= MASK64 or not 0 <= hi <= MASK64:
        raise ValueError("v2-L half does not fit in 64 bits")
    if not is_long_word(lo):
        raise ValueError(f"0x{lo:016x} is not a v2-L prefix word")
    if lo & 0xF:
        raise ValueError("v2-L reserved lo[3:0] field is non-zero")
    if hi & 0xFF:
        raise ValueError("v2-L reserved hi[7:0] field is non-zero")
    return LongInstruction(
        vcls=(lo >> SHIFT_L_CLASS) & 0xF,
        vop=(lo >> SHIFT_L_OP) & 0x3F,
        rd=(lo >> SHIFT_L_RD) & 0xFF,
        ra=(lo >> SHIFT_L_RA) & 0xFF,
        rb=(lo >> SHIFT_L_RB) & 0xFF,
        rc=(lo >> SHIFT_L_RC) & 0xFF,
        typ=(lo >> SHIFT_L_TYP) & 0xFF,
        imm32=(hi >> SHIFT_L_IMM32) & MASK32,
        pe=bool((hi >> SHIFT_L_PE) & 1),
        pi=bool((hi >> SHIFT_L_PI) & 1),
        pred=(hi >> SHIFT_L_PRED) & 0x7,
        scope=(hi >> SHIFT_L_SCOPE) & 0x7,
        round=(hi >> SHIFT_L_ROUND) & 0x7,
        cacheop=(hi >> SHIFT_L_CACHEOP) & 0x7,
        flags=(hi >> SHIFT_L_FLAGS) & 0x3,
        absneg=(hi >> SHIFT_L_ABSNEG) & 0xF,
        aux=(hi >> SHIFT_L_AUX) & 0xF,
    )


# ---------------------------------------------------------------------------
# Register helpers
# ---------------------------------------------------------------------------

_GPR_RE = re.compile(r"^[Rr]([0-9]|[1-5][0-9]|6[0-3])$")
_GPR8_RE = re.compile(r"^[Rr](0|[1-9][0-9]?|1[01][0-9]|12[0-7])$")
_UR_RE = re.compile(r"^[Uu][Rr]([0-9]|1[0-5])$")
_UR8_RE = re.compile(r"^[Uu][Rr](0|[1-9][0-9]?|1[01][0-9]|12[0-7])$")
_PRED_RE = re.compile(r"^[Pp]([0-7])$")
_VREG_RE = re.compile(r"^[Vv]([0-9]|[12][0-9]|3[01])$")


def parse_gpr(text: str) -> int:
    """Parse ``R0``..``R63`` (case-insensitive) into a register index."""
    text = text.strip()
    m = _GPR_RE.match(text)
    if not m:
        raise ValueError(f"expected a GPR R0..R63, got {text!r}")
    return int(m.group(1))


def parse_gpr8(text: str) -> int:
    """Parse ``R0``..``R127`` for the 8-bit v2-L register fields."""
    text = text.strip()
    m = _GPR8_RE.match(text)
    if not m:
        raise ValueError(f"expected a GPR R0..R127, got {text!r}")
    return int(m.group(1))


def parse_vreg(text: str) -> int:
    """Parse ``V0``..``V31`` into the base GPR index ``4n``."""
    text = text.strip()
    m = _VREG_RE.match(text)
    if not m:
        raise ValueError(f"expected a vector register V0..V31, got {text!r}")
    return int(m.group(1)) * 4


def parse_ur(text: str) -> int:
    """Parse ``UR0``..``UR15`` into a uniform-register index."""
    text = text.strip()
    m = _UR_RE.match(text)
    if not m:
        raise ValueError(f"expected a uniform register UR0..UR15, got {text!r}")
    return int(m.group(1))


def parse_ur8(text: str) -> int:
    """Parse ``UR0``..``UR127`` into an 8-bit uniform-register index."""
    text = text.strip()
    m = _UR8_RE.match(text)
    if not m:
        raise ValueError(f"expected a uniform register UR0..UR127, got {text!r}")
    return int(m.group(1))


def parse_pred(text: str) -> int:
    """Parse ``P0``..``P7`` into a predicate index."""
    text = text.strip()
    m = _PRED_RE.match(text)
    if not m:
        raise ValueError(f"expected a predicate P0..P7, got {text!r}")
    return int(m.group(1))


def parse_register(text: str) -> tuple[str, int]:
    """Parse any register operand.

    Returns ``(kind, index)`` where ``kind`` is ``"gpr"``, ``"ur"``, ``"vreg"``
    or ``"pred"``.  A vector register is returned as its base GPR index
    (``Vn`` -> ``4n``).  Special registers are not parsed here; use
    :func:`parse_special_register`.
    """
    text = text.strip()
    try:
        return "gpr", parse_gpr(text)
    except ValueError:
        pass
    try:
        return "ur", parse_ur(text)
    except ValueError:
        pass
    try:
        return "vreg", parse_vreg(text)
    except ValueError:
        pass
    try:
        return "pred", parse_pred(text)
    except ValueError:
        raise ValueError(
            f"expected a register (R0..R63, V0..V15, UR0..UR15 or P0..P7), "
            f"got {text!r}"
        ) from None


def format_gpr(index: int) -> str:
    return f"R{index}"


def format_vreg(index: int) -> str:
    """Format a base GPR index as the corresponding ``Vn`` view."""
    return f"V{index // 4}"


def format_ur(index: int) -> str:
    return f"UR{index}"


def format_pred(index: int) -> str:
    return f"P{index}"


# Special registers (S2R / S2UR / S2R.64 ids from docs/01-isa.md section 2.4).
SPECIAL_REGISTER_NAMES: tuple[str, ...] = (
    "%laneid",
    "%warpgid",
    "%tid.x",
    "%tid.y",
    "%tid.z",
    "%ctaid.x",
    "%ctaid.y",
    "%ctaid.z",
    "%ntid.x",
    "%ntid.y",
    "%ntid.z",
    "%nctaid.x",
    "%nctaid.y",
    "%nctaid.z",
    "%clock_lo",
    "%clock_hi",
    "%gridid",
    "%vertexid",
    "%instanceid",
    "%primid",
    "%frag_x",
    "%frag_y",
    "%front_face",
    "%exitcode",
    "%lanemask",
    "%vmcnt",
    "%isa_version",
    "%isa_features",
    "%warps_per_cta",
)

SPECIAL_REGISTERS: dict[str, int] = {
    # canonical spellings
    "laneid": 0,
    "warpgid": 1,
    "tid.x": 2,
    "tid.y": 3,
    "tid.z": 4,
    "ctaid.x": 5,
    "ctaid.y": 6,
    "ctaid.z": 7,
    "ntid.x": 8,
    "ntid.y": 9,
    "ntid.z": 10,
    "nctaid.x": 11,
    "nctaid.y": 12,
    "nctaid.z": 13,
    "clock_lo": 14,
    "clock_hi": 15,
    "gridid": 16,
    "vertexid": 17,
    "instanceid": 18,
    "primid": 19,
    "frag_x": 20,
    "frag_y": 21,
    "front_face": 22,
    "exitcode": 23,
    "lanemask": 24,
    "vmcnt": 25,
    "isa_version": 26,
    "isa_features": 27,
    "warps_per_cta": 28,
    # friendly aliases
    "lane": 0,
    "warpid": 1,
    "warp": 1,
    "clock": 14,
    "grid": 16,
    "ctaid": 5,
    "tid": 2,
    "ntid": 8,
    "nctaid": 11,
    "fragx": 20,
    "fragy": 21,
    "frontface": 22,
    "lanemask_eq": 24,
    "isaversion": 26,
    "isafeatures": 27,
    "warpspercta": 28,
}


def parse_special_register(text: str) -> int:
    """Parse a special-register name (``%laneid``) or numeric id (0..28)."""
    raw = text.strip()
    if not raw:
        raise ValueError("expected a special register name, got an empty operand")
    name = raw.lower()
    if name.startswith("%"):
        name = name[1:]
    if name.startswith("$"):
        name = name[1:]
    if name.startswith("sr_"):
        name = name[3:]
    if name in SPECIAL_REGISTERS:
        return SPECIAL_REGISTERS[name]
    try:
        value = int(name, 0)
    except ValueError as exc:
        raise ValueError(
            f"unknown special register {raw!r} "
            f"(known: {', '.join(SPECIAL_REGISTER_NAMES)})"
        ) from exc
    if not 0 <= value <= MASK18:
        raise ValueError(f"special register id {value} does not fit in imm18")
    return value


def format_special_register(sr_id: int) -> str:
    if 0 <= sr_id < len(SPECIAL_REGISTER_NAMES):
        return SPECIAL_REGISTER_NAMES[sr_id]
    return str(sr_id)


# ---------------------------------------------------------------------------
# Opcode metadata
# ---------------------------------------------------------------------------

#: Operand kinds understood by the assembler/disassembler.
#:
#: ``gpr``             GPR operand (may carry a ``*_uni`` bit for sources)
#: ``gpr_pair``        even/aligned GPR pair, written as one register name
#: ``ur``              uniform register destination/source
#: ``ur_pair``         even uniform-register pair
#: ``pred``            predicate destination (encoded in the ``rd`` field)
#: ``pred_src``        predicate source (encoded in the ``pred`` field)
#: ``pred_branch``     predicate source that also sets PE=1 (``BRA.P``)
#: ``pred_sel``        predicate selector for FSEL (encoded in ``pred``)
#: ``gpr_or_imm``      GPR source or signed 18-bit immediate (sets op bit 5)
#: ``ur_or_imm``       uniform register source or immediate (sets op bit 5)
#: ``imm_raw``         unsigned value placed verbatim in ``imm18``
#: ``sr``              special-register id placed in ``imm18``
#: ``mem_g``           ``[Rpair+off]`` global address (64-bit pair)
#: ``mem_s``           ``[Rn+off]`` shared/local address (32-bit)
#: ``mem_g_atom``      global atomic address: ``[Rpair]``, offset must be zero
#: ``mem_s_atom``      shared atomic address: ``[Rn]``, offset must be zero
#: ``mem_c``           constant-bank offset ``[imm]``
#: ``cs2r``            CS2R selector (``%zero``/``%clock``/integer)
#: ``label_rel``       PC-relative branch target
#: ``label_abs``       absolute (word-indexed) jump target
#: ``exit_reg``        optional exit-code register


@dataclass(frozen=True, slots=True)
class Operand:
    kind: str
    role: str  # one of rd, ra, rb, rc, pred, imm18
    optional: bool = False
    absneg: bool = False


@dataclass(frozen=True, slots=True)
class OpInfo:
    """Static description of one opcode (one mnemonic)."""

    mnemonic: str
    cls: int
    op: int
    operands: tuple[Operand, ...] = ()
    typ_mode: str = "none"
    default_typ: int = 0
    fixed_rd: int | None = None
    fixed_imm18: int | None = None
    #: Fixed ``rc`` selector for opcode groups whose sub-operation lives in
    #: the reserved ``rc`` field (class-7 op 31, the 64-bit wide-binary group).
    fixed_rc: int | None = None
    #: True when ``fixed_rc`` selects the register form and ``fixed_rc | 0x10``
    #: selects the signed-18-bit immediate form.
    rc_imm_bit: bool = False
    #: Scoped-memory class-7 ops encode scope/order in the abs/neg bits.
    scope: int | None = None
    order: int | None = None
    branch: str | None = None  # "rel" or "abs"
    prefer_explicit_typ: bool = False
    aliases: tuple[str, ...] = ()
    notes: str = ""
    #: False for instructions that must execute for the whole (convergent)
    #: warp: the assembler rejects an ``@P`` prefix on them.
    predicable: bool = True
    #: True for instructions that are defined only by AISA v2 even though they
    #: use an AISA v1 word layout (e.g. reserved class-4 opcodes).  ``--isa v1``
    #: rejects them and the assembler records the image as a v2 image.
    v2_only: bool = False

    @property
    def allows_imm_form(self) -> bool:
        return any(o.kind in ("gpr_or_imm", "ur_or_imm", "pair_or_imm",
                              "scalar_or_imm") for o in self.operands)

    @property
    def writes_predicate(self) -> bool:
        return (
            any(o.kind == "pred" for o in self.operands)
            or self.fixed_rd is not None
        )

    @property
    def uses_pred_field(self) -> bool:
        return any(
            o.kind in ("pred_src", "pred_branch", "pred_sel")
            for o in self.operands
        )


# Operand shorthands ---------------------------------------------------------

def _o(kind: str, role: str, optional: bool = False,
       absneg: bool = False) -> Operand:
    return Operand(kind, role, optional, absneg)


RD = _o("gpr", "rd")
RD_PAIR = _o("gpr_pair", "rd")
RA = _o("gpr", "ra")
RA_PAIR = _o("gpr_pair", "ra")
RB = _o("gpr", "rb")
RB_PAIR = _o("gpr_pair", "rb")
# Class-7 64-bit ALU operands that accept a signed 18-bit immediate.  The
# pair_or_imm form uses the class-7 immediate-form opcode bit (op bit 5) for
# AND/OR/XOR; scalar_or_imm for the 64-bit shifts.  pair_or_imm_rc selects the
# immediate variant through rc[4] because op 31 | 0x20 is the v2-L prefix.
RB_PAIR_IMM = _o("pair_or_imm", "rb")
RB_SCALAR_IMM = _o("scalar_or_imm", "rb")
RB_PAIR_IMM_RC = _o("pair_or_imm_rc", "rb")
RC = _o("gpr", "rc")
RC_OPT = _o("gpr", "rc", optional=True)
RC_PAIR = _o("gpr_pair", "rc")
RA_IMM = _o("gpr_or_imm", "ra")
RB_IMM = _o("gpr_or_imm", "rb")
UR_RD = _o("ur", "rd")
UR_RA = _o("ur", "ra")
UR_RA_IMM = _o("ur_or_imm", "ra")
UR_RB_IMM = _o("ur_or_imm", "rb")
UR_RA_PAIR = _o("ur_pair", "ra")
P_RD = _o("pred", "rd")
P_SRC = _o("pred_src", "pred")
P_BRANCH = _o("pred_branch", "pred")
P_SEL = _o("pred_sel", "pred")
SR = _o("sr", "imm18")
CS2R_SEL = _o("cs2r", "imm18")
IMM_RAW = _o("imm_raw", "imm18")
MEM_G = _o("mem_g", "ra")
MEM_S = _o("mem_s", "ra")
MEM_GA = _o("mem_g_atom", "ra")
MEM_SA = _o("mem_s_atom", "ra")
MEM_C = _o("mem_c", "imm18")
EXIT_RD = _o("exit_reg", "rd", optional=True)
LABEL_REL = _o("label_rel", "imm18")
LABEL_ABS = _o("label_abs", "imm18")


def _fp(role: str) -> Operand:
    return _o("gpr", role, absneg=True)


FP_RA = _fp("ra")
FP_RB = _fp("rb")
FP_RC = _fp("rc")


# Type-suffix modes ---------------------------------------------------------
#: ``typ`` is ignored by the mnemonic; only explicit ``.T<n>`` is accepted.
TM_NONE = "none"
#: Load/store width: 0=U8 1=S8 2=U16 3=S16 4=U32 5=S32 6=U64 7=128.
TM_MEM = "mem"
#: SETP/MIN/MAX: typ[0] is the unsigned flag (0 signed, 1 unsigned).
TM_UNSIGNED = "alu_unsigned"
#: SEXT: typ[1:0] selects U8/S8/U16/S16.
TM_SEXT = "alu_sext"
#: FP data type; typ 0=F32, 1=F16, ...
TM_FP = "fp"
#: FSETP: typ[0]=0 ordered, typ[0]=1 unordered.
TM_FP_CMP = "fp_cmp"
#: No type suffix is legal (v2 subgroup ops leave typ reserved and zero).
TM_FIXED = "fixed"

_ALU_INFOS: list[OpInfo] = [
    OpInfo("IADD", CLS_ALU, 0, (RD, RA, RB_IMM)),
    OpInfo("ISUB", CLS_ALU, 1, (RD, RA, RB_IMM)),
    OpInfo("IMUL", CLS_ALU, 2, (RD, RA, RB_IMM)),
    OpInfo("IMAD", CLS_ALU, 3, (RD, RA, RB_IMM, RC)),
    OpInfo("AND", CLS_ALU, 4, (RD, RA, RB_IMM)),
    OpInfo("OR", CLS_ALU, 5, (RD, RA, RB_IMM)),
    OpInfo("XOR", CLS_ALU, 6, (RD, RA, RB_IMM)),
    OpInfo("SHL", CLS_ALU, 7, (RD, RA, RB_IMM)),
    OpInfo("SHR", CLS_ALU, 8, (RD, RA, RB_IMM)),
    OpInfo("SAR", CLS_ALU, 9, (RD, RA, RB_IMM)),
    OpInfo("SETP.EQ", CLS_ALU, 10, (P_RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("SETP.LT", CLS_ALU, 11, (P_RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("SETP.LE", CLS_ALU, 12, (P_RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("SETP.GT", CLS_ALU, 13, (P_RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("SETP.NE", CLS_ALU, 14, (P_RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("SETP.GE", CLS_ALU, 15, (P_RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("MIN", CLS_ALU, 16, (RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("MAX", CLS_ALU, 17, (RD, RA, RB_IMM), typ_mode=TM_UNSIGNED),
    OpInfo("IABS", CLS_ALU, 18, (RD, RA)),
    OpInfo("POPC", CLS_ALU, 19, (RD, RA)),
    OpInfo("CLZ", CLS_ALU, 20, (RD, RA)),
    OpInfo("BREV", CLS_ALU, 21, (RD, RA)),
    OpInfo("SEXT", CLS_ALU, 22, (RD, RA), typ_mode=TM_SEXT,
           prefer_explicit_typ=True),
    OpInfo("SHF", CLS_ALU, 23, (RD, RA, RB_IMM, RC)),
    OpInfo("LOP3", CLS_ALU, 24, (RD, RA, RB, RC, IMM_RAW)),
    OpInfo("IMAD.WIDE", CLS_ALU, 25, (RD_PAIR, RA, RB, RC_PAIR)),
    OpInfo("IADD64", CLS_ALU, 26, (RD_PAIR, RA_PAIR, RB_PAIR)),
    OpInfo("ISUB64", CLS_ALU, 27, (RD_PAIR, RA_PAIR, RB_PAIR)),
    OpInfo("SETP.EQ64", CLS_ALU, 28, (P_RD, RA_PAIR, RB_PAIR)),
    OpInfo("NOT", CLS_ALU, 29, (RD, RA)),
    OpInfo("BMSK", CLS_ALU, 30, (RD, RA)),
    OpInfo("NOP.ALU", CLS_ALU, 31, ()),
]

_FP_INFOS: list[OpInfo] = [
    OpInfo("FADD", CLS_FP, 0, (RD, FP_RA, FP_RB), typ_mode=TM_FP),
    OpInfo("FSUB", CLS_FP, 1, (RD, FP_RA, FP_RB), typ_mode=TM_FP),
    OpInfo("FMUL", CLS_FP, 2, (RD, FP_RA, FP_RB), typ_mode=TM_FP),
    OpInfo("FFMA", CLS_FP, 3, (RD, FP_RA, FP_RB, FP_RC), typ_mode=TM_FP),
    OpInfo("FMIN", CLS_FP, 4, (RD, FP_RA, FP_RB), typ_mode=TM_FP),
    OpInfo("FMAX", CLS_FP, 5, (RD, FP_RA, FP_RB), typ_mode=TM_FP),
    OpInfo("FDIV", CLS_FP, 6, (RD, FP_RA, FP_RB), typ_mode=TM_FP),
    OpInfo("FSQRT", CLS_FP, 7, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("F2I.S32", CLS_FP, 8, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("F2I.U32", CLS_FP, 9, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("I2F.S32", CLS_FP, 10, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("I2F.U32", CLS_FP, 11, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("F2F.F16", CLS_FP, 12, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("F2F.F32", CLS_FP, 13, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("FSETP.LT", CLS_FP, 14, (P_RD, FP_RA, FP_RB), typ_mode=TM_FP_CMP),
    OpInfo("FSETP.LE", CLS_FP, 15, (P_RD, FP_RA, FP_RB), typ_mode=TM_FP_CMP),
    OpInfo("FSETP.GT", CLS_FP, 16, (P_RD, FP_RA, FP_RB), typ_mode=TM_FP_CMP),
    OpInfo("FSETP.EQ", CLS_FP, 17, (P_RD, FP_RA, FP_RB), typ_mode=TM_FP_CMP),
    OpInfo("FSETP.NE", CLS_FP, 18, (P_RD, FP_RA, FP_RB), typ_mode=TM_FP_CMP),
    OpInfo("FSETP.GE", CLS_FP, 19, (P_RD, FP_RA, FP_RB), typ_mode=TM_FP_CMP),
    OpInfo("FRCP", CLS_FP, 20, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("FRSQ", CLS_FP, 21, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("FSEL", CLS_FP, 22, (RD, FP_RA, FP_RB, P_SEL), typ_mode=TM_FP),
    OpInfo("FABS", CLS_FP, 23, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("FNEG", CLS_FP, 24, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("F2F.BF16", CLS_FP, 25, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("F2I64", CLS_FP, 26, (RD_PAIR, FP_RA), typ_mode=TM_FP),
    OpInfo("I2F64", CLS_FP, 27, (RD, RA_PAIR), typ_mode=TM_FP),
    OpInfo("FCHK", CLS_FP, 28, (FP_RA,), typ_mode=TM_FP, fixed_rd=7),
    OpInfo("FLO", CLS_FP, 29, (RD, FP_RA), typ_mode=TM_FP),
    OpInfo("FADD.F16", CLS_FP, 30, (RD, FP_RA, FP_RB), typ_mode=TM_FP,
           default_typ=TYP_F16),
    OpInfo("FMUL.F16", CLS_FP, 31, (RD, FP_RA, FP_RB), typ_mode=TM_FP,
           default_typ=TYP_F16),
]

_ATOM_SELECTOR_NAMES = ("ADD", "MIN", "MAX", "AND", "OR", "XOR", "EXCH", "CAS")
ATOM_SELECTOR_NAMES = _ATOM_SELECTOR_NAMES

_MEM_INFOS: list[OpInfo] = [
    OpInfo("LDG", CLS_MEM, 0, (RD, MEM_G), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("STG", CLS_MEM, 1, (MEM_G, RB), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("LD", CLS_MEM, 2, (RD, MEM_G), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("ST", CLS_MEM, 3, (MEM_G, RB), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("LDS", CLS_MEM, 4, (RD, MEM_S), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("STS", CLS_MEM, 5, (MEM_S, RB), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("LDC", CLS_MEM, 6, (RD, MEM_C), typ_mode=TM_MEM,
           default_typ=TYP_U32),
    OpInfo("LDGSTS", CLS_MEM, 7, (MEM_G, RB), typ_mode=TM_MEM,
           default_typ=TYP_128,
           notes="cp.async; ra=global pair, rb=shared destination offset; "
                 "not simulated"),
    OpInfo("PREFETCH", CLS_MEM, 8, (MEM_G,), typ_mode=TM_NONE),
    OpInfo("CCTL", CLS_MEM, 9, (IMM_RAW,), typ_mode=TM_NONE),
    OpInfo("LDSM", CLS_MEM, 14, (RD, MEM_S), typ_mode=TM_NONE,
           notes="matrix load; not simulated"),
    OpInfo("LDL", CLS_MEM, 16, (RD, MEM_S), typ_mode=TM_MEM,
           default_typ=TYP_U32, notes="local memory; not simulated"),
    OpInfo("STL", CLS_MEM, 17, (MEM_S, RB), typ_mode=TM_MEM,
           default_typ=TYP_U32, notes="local memory; not simulated"),
    OpInfo("LDS.64", CLS_MEM, 18, (RD_PAIR, MEM_S), typ_mode=TM_MEM,
           default_typ=TYP_U64),
    OpInfo("STS.64", CLS_MEM, 19, (MEM_S, RB_PAIR), typ_mode=TM_MEM,
           default_typ=TYP_U64),
]

for _sel, _name in enumerate(_ATOM_SELECTOR_NAMES):
    _mem_ops = (RD, MEM_GA, RB, RC) if _name == "CAS" else (RD, MEM_GA, RB)
    _shared_ops = (RD, MEM_SA, RB, RC) if _name == "CAS" else (RD, MEM_SA, RB)
    _red_ops = (MEM_GA, RB, RC) if _name == "CAS" else (MEM_GA, RB)
    _MEM_INFOS.append(
        OpInfo(f"ATOM.{_name}", CLS_MEM, 11, _mem_ops, typ_mode=TM_MEM,
               default_typ=TYP_U32, fixed_imm18=_sel,
               notes="device-scope atomic; byte offset must be 0")
    )
    _MEM_INFOS.append(
        OpInfo(f"ATOMS.{_name}", CLS_MEM, 12, _shared_ops, typ_mode=TM_MEM,
               default_typ=TYP_U32, fixed_imm18=_sel,
               notes="shared-memory atomic; byte offset must be 0")
    )
    _MEM_INFOS.append(
        OpInfo(f"RED.{_name}", CLS_MEM, 10, _red_ops, typ_mode=TM_MEM,
               default_typ=TYP_U32, fixed_imm18=_sel,
               notes="global reduction (no return value)")
    )

_CTRL_INFOS: list[OpInfo] = [
    OpInfo("BRA", CLS_CTRL, 0, (LABEL_REL,), branch="rel"),
    OpInfo("BRA.P", CLS_CTRL, 1, (P_BRANCH, LABEL_REL), branch="rel"),
    OpInfo("JMP", CLS_CTRL, 2, (LABEL_ABS,), branch="abs"),
    OpInfo("EXIT", CLS_CTRL, 3, (EXIT_RD,)),
    OpInfo("BAR.SYNC", CLS_CTRL, 4),
    OpInfo("BAR.ARRIVE", CLS_CTRL, 5),
    OpInfo("MEMBAR.CTA", CLS_CTRL, 6, fixed_imm18=0, aliases=("MEMBAR",)),
    OpInfo("MEMBAR.GPU", CLS_CTRL, 6, fixed_imm18=1),
    OpInfo("MEMBAR.SYS", CLS_CTRL, 6, fixed_imm18=2,
           aliases=("MEMBAR.SYSTEM",)),
    OpInfo("TRAP", CLS_CTRL, 7),
    OpInfo("YIELD", CLS_CTRL, 8),
    OpInfo("KILL", CLS_CTRL, 9),
    OpInfo("BSSY", CLS_CTRL, 10, (LABEL_REL,), branch="rel",
           predicable=False,
           notes="v2: push a reconvergence region; target is its BSYNC"),
    OpInfo("BSYNC", CLS_CTRL, 11, predicable=False,
           notes="v2: reconverge the innermost BSSY region"),
    OpInfo("BREAK", CLS_CTRL, 12),
    OpInfo("NOP", CLS_CTRL, 13),
    OpInfo("JMP.IND", CLS_CTRL, 14, (RA,)),
    OpInfo("CALL", CLS_CTRL, 15),
    OpInfo("PBREAK", CLS_CTRL, 16,
           notes="v2: @P guard: lanes leave the innermost region and wait "
                 "at its BSYNC"),
]

# Scoped ``MEMBAR``/``FENCE`` forms.  The v1 encodings (``imm18`` 0/1/2) are
# the ``MEMBAR.CTA/GPU/SYS`` entries above and remain ACQ_REL at their scope,
# so old binaries are unchanged.  New order/scope pairs set the order code in
# ``imm18[4:3]`` and leave ``imm18[17:5]`` reserved (checked by both models).
for _membar_order in range(4):
    for _membar_scope in range(3):
        _membar_name = (f"MEMBAR.{MEMBAR_ORDER_NAMES[_membar_order]}"
                        f".{SCOPE_NAMES[_membar_scope]}")
        _membar_aliases = [
            f"FENCE.{MEMBAR_ORDER_NAMES[_membar_order]}"
            f".{SCOPE_NAMES[_membar_scope]}"
        ]
        if _membar_order == MEMBAR_ORDER_ACQ_REL and _membar_scope == SCOPE_CTA:
            _membar_aliases.append("FENCE")
        _CTRL_INFOS.append(OpInfo(
            _membar_name, CLS_CTRL, 6,
            fixed_imm18=membar_imm18(_membar_order, _membar_scope),
            aliases=tuple(_membar_aliases),
            notes="v2: scoped fence/order barrier (release/acquire at scope); "
                  "reference model is sequentially consistent so this is a "
                  "decode/validation no-op today",
        ))

_MISC_INFOS: list[OpInfo] = [
    OpInfo("MOV", CLS_MISC, 0, (RD, RA_IMM)),
    OpInfo("S2R", CLS_MISC, 1, (RD, SR)),
    OpInfo("S2UR", CLS_MISC, 2, (UR_RD, SR)),
    OpInfo("VOTE.ALL", CLS_MISC, 3, (P_RD, P_SRC)),
    OpInfo("VOTE.ANY", CLS_MISC, 4, (P_RD, P_SRC)),
    OpInfo("VOTE.BALLOT", CLS_MISC, 5, (RD, P_SRC)),
    OpInfo("SHFL.IDX", CLS_MISC, 6, (RD, RA, RB_IMM)),
    OpInfo("SHFL.UP", CLS_MISC, 7, (RD, RA, RB_IMM)),
    OpInfo("SHFL.DOWN", CLS_MISC, 8, (RD, RA, RB_IMM)),
    OpInfo("SHFL.XOR", CLS_MISC, 9, (RD, RA, RB_IMM)),
    OpInfo("PRMT", CLS_MISC, 10, (RD, RA, RB, RC)),
    OpInfo("R2P", CLS_MISC, 11, (P_RD, RA)),
    OpInfo("P2R", CLS_MISC, 12, (RD, P_SRC)),
    OpInfo("CS2R", CLS_MISC, 13, (RD, CS2R_SEL)),
    OpInfo("MOV.U", CLS_MISC, 14, (UR_RD, UR_RA_IMM)),
    OpInfo("S2R.64", CLS_MISC, 15, (RD_PAIR, SR)),
    OpInfo("BREAK.MISC", CLS_MISC, 16, (), aliases=("BREAK.MISC",)),
    OpInfo("FLO.MISC", CLS_MISC, 17, (RD, RA)),
    # AISA v2 subgroup/warp ops occupy reserved AISA v1 MISC opcodes.  A v1
    # machine faults on a reserved opcode, so these remain v2-only; the
    # assembler's ``--isa v1`` target rejects them up front.
    OpInfo("BALLOT.SYNC", CLS_MISC, 18, (RD, P_SRC), typ_mode=TM_FIXED,
           v2_only=True,
           predicable=False,
           notes="v2: convergent active-mask ballot; faults on a divergent "
                 "warp"),
    OpInfo("MATCH.ANY", CLS_MISC, 19, (RD, RA), typ_mode=TM_FIXED,
           v2_only=True,
           predicable=False,
           notes="v2: per-lane ballot of active lanes with the same value"),
    OpInfo("SWITCH", CLS_MISC, 20),
    OpInfo("I2IP", CLS_MISC, 21),
    # REDUX writes a uniform register; the reduction selector rides in imm18
    # (the same convention as the ATOM/RED selectors).
    OpInfo("REDUX.ADD", CLS_MISC, 22, (UR_RD, RA), typ_mode=TM_FIXED,
           fixed_imm18=0,
           v2_only=True, predicable=False,
           notes="v2: warp reduction over the active mask into URd"),
    OpInfo("REDUX.MIN", CLS_MISC, 22, (UR_RD, RA), typ_mode=TM_FIXED,
           fixed_imm18=1,
           v2_only=True, predicable=False,
           notes="v2: signed 32-bit minimum over the active mask into URd"),
    OpInfo("REDUX.MAX", CLS_MISC, 22, (UR_RD, RA), typ_mode=TM_FIXED,
           fixed_imm18=2,
           v2_only=True, predicable=False,
           notes="v2: signed 32-bit maximum over the active mask into URd"),
    OpInfo("REDUX.AND", CLS_MISC, 22, (UR_RD, RA), typ_mode=TM_FIXED,
           fixed_imm18=3,
           v2_only=True, predicable=False,
           notes="v2: bitwise AND over the active mask into URd"),
    OpInfo("REDUX.OR", CLS_MISC, 22, (UR_RD, RA), typ_mode=TM_FIXED,
           fixed_imm18=4,
           v2_only=True, predicable=False,
           notes="v2: bitwise OR over the active mask into URd"),
    OpInfo("REDUX.XOR", CLS_MISC, 22, (UR_RD, RA), typ_mode=TM_FIXED,
           fixed_imm18=5,
           v2_only=True, predicable=False,
           notes="v2: bitwise XOR over the active mask into URd"),
    # A3.2 bounded scalar/uniform datapath extension (opt-in profile). These
    # reuse reserved class-4 MISC opcodes; a default profile without the
    # scalar datapath faithfully faults them as illegal instructions.
    OpInfo("UADD", CLS_MISC, 23, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform 32-bit add modulo 2^32 into URd"),
    OpInfo("USUB", CLS_MISC, 24, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform 32-bit subtract modulo 2^32 into URd"),
    OpInfo("UAND", CLS_MISC, 25, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform 32-bit bitwise AND into URd"),
    OpInfo("UOR", CLS_MISC, 26, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform 32-bit bitwise OR into URd"),
    OpInfo("UXOR", CLS_MISC, 27, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform 32-bit bitwise XOR into URd"),
    OpInfo("USHL", CLS_MISC, 28, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform logical left shift by source[4:0]"),
    OpInfo("USHR", CLS_MISC, 29, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform logical right shift by source[4:0]"),
    OpInfo("USAR", CLS_MISC, 30, (UR_RD, UR_RA, UR_RB_IMM),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="scalar/uniform arithmetic right shift by source[4:0]"),
    OpInfo("UEXP", CLS_MISC, 31, (UR_RA, IMM_RAW),
           typ_mode=TM_FIXED, v2_only=True, predicable=False,
           notes="export one uniform word with a 16-bit tag on the scalar "
                 "export bus (opt-in A3.2 profile)"),
]

#: ``REDUX`` selector values (``imm18``) and their mnemonic suffixes.
REDUX_ADD = 0
REDUX_MIN = 1
REDUX_MAX = 2
REDUX_AND = 3
REDUX_OR = 4
REDUX_XOR = 5
REDUX_SELECTOR_NAMES: tuple[str, ...] = (
    "ADD", "MIN", "MAX", "AND", "OR", "XOR",
)

#: Class-4 MISC opcodes assigned by AISA v2 (reserved in AISA v1).
SUBGROUP_MISC_OPS: dict[str, int] = {
    "BALLOT.SYNC": 18,
    "MATCH.ANY": 19,
    "REDUX": 22,
}

#: A3.2 scalar/uniform datapath MISC opcodes (reserved in AISA v1).
SCALAR_MISC_OPS: dict[str, int] = {
    "UADD": 23, "USUB": 24, "UAND": 25, "UOR": 26, "UXOR": 27,
    "USHL": 28, "USHR": 29, "USAR": 30, "UEXP": 31,
}
SCALAR_MISC_OPS_BY_OP: dict[int, str] = {v: k for k, v in SCALAR_MISC_OPS.items()}

#: Opcode tables for the instruction classes.  G6.6b/c implements TEX/TXL/TLD
#: in the emulator and RTL; the other class-5 ops stay decode-only.  The
#: class-6 MMA ops below are implemented by the emulator and (INT8) by the RTL.
TEX_OPS: dict[int, str] = {
    0: "TEX", 1: "TXL", 2: "TXB", 3: "TLD", 4: "TXQ", 5: "TEX.1D",
    6: "TEX.GRAD", 7: "SUQ", 8: "TXG", 9: "TEX.CUBE",
}

MMA_OPS: dict[int, str] = {
    0: "MMA.M16N8K16", 1: "MMA.M16N8K16.F16", 2: "MMA.M16N8K8.TF32",
    3: "MMA.SYNC", 4: "WMMA.LOAD", 5: "WMMA.STORE",
}

MMA_OPS_INT8 = 0
MMA_OPS_F16 = 1

# Warp MMA fragment geometry (mirrors hw/src/main/scala/aurora/MMA.scala and
# sw/aurora_asm/mma.py).  A = 16x16, B = 16x8, C/D = 16x8.
MMA_M = 16
MMA_N = 8
MMA_K = 16

#: Per-lane register blocks reserved by the fragment ABI.
MMA_A_BLOCK = 8
MMA_B_BLOCK = 4
MMA_D_BLOCK = 4

#: Registers consumed by the K=16 shapes.
MMA_INT8_A_REGS = 2
MMA_INT8_B_REGS = 1
MMA_F16_A_REGS = 4
MMA_F16_B_REGS = 2

_MMA_INFOS: list[OpInfo] = [
    OpInfo(
        "MMA.M16N8K16", CLS_MMA, 0, (RD, RA, RB, RC),
        notes="warp MMA: A 16x16 int8, B 16x8 int8, C/D 16x8 int32; "
              "ra=A base (2 regs), rb=B base (1), rc=C base (4), rd=D base (4)"),
    OpInfo(
        "MMA.M16N8K16.F16", CLS_MMA, 1, (RD, RA, RB, RC),
        default_typ=TYP_F16,
        notes="warp MMA: A 16x16 f16, B 16x8 f16, C/D 16x8 f32; "
              "ra=A base (4 regs), rb=B base (2), rc=C base (4), rd=D base (4)"),
]

#: Class-5 texture ops implemented by the reference emulator, the RTL TMU and
#: RefBackend (G6.6b/c, G6.6f).  ra/ra+1 hold (u,v) or (x,y) and rb holds the
#: warp-uniform descriptor offset in the constant bank.
_TEX_INFOS: list[OpInfo] = [
    OpInfo(
        "TEX", CLS_TEX, 0, (RD, RA, RB), default_typ=TYP_F32,
        notes="sample 2D RGBA8 (nearest/bilinear, clamp/repeat, mips); "
              "implicit LOD = descriptor bias; rd..rd+3 = RGBA F32"),
    OpInfo(
        "TXL", CLS_TEX, 1, (RD, RA, RB), default_typ=TYP_F32,
        notes="sample like TEX with explicit F32 LOD in ra+2; a depth "
              "compare reference is at ra+3 (non-cube); "
              "rd..rd+3 = RGBA F32"),
    OpInfo(
        "TEX.GRAD", CLS_TEX, 6, (RD, RA, RB, RC_OPT), default_typ=TYP_F32,
        notes="sample with implicit LOD from the UV gradients in "
              "ra+2..ra+5 (ddx_u, ddx_v, ddy_u, ddy_v); TMU computes the "
              "mip; compare adds the reference at ra+6; on volume descriptors "
              "optional rc names the first of two F32 registers holding "
              "(ddx_w, ddy_w); rd..rd+3 = RGBA F32"),
    OpInfo(
        "TEX.CUBE", CLS_TEX, 9, (RD, RA, RB, RC), default_typ=TYP_F32,
        notes="cube/cube-array shadow implicit-LOD compare (gradient operand "
              "layout): ra+0=x, ra+1=y, ra+2..5=gradients, ra+6=z, "
              "ra+7=layer/index (when arrayed), rc=compare reference "
              "register; requires a cube depth-compare descriptor"),
    OpInfo(
        "TLD", CLS_TEX, 3, (RD, RA, RB), default_typ=TYP_U32,
        notes="integer texel fetch (x,y in ra/ra+1, mip 0); "
              "rd..rd+3 = RGBA F32"),
]

#: AISA v2 64-bit compatibility-class instructions (class 7 = SYS).
#:
#: Class 7 was reserved in AISA v1, so every class-7 word is unambiguously
#: v2-only and the v1 encoder/decoder is unchanged (dual decode, see
#: ``docs/16-aisa-v2.md`` §7).  These are the reference slices: the original
#: narrow-format conversions (FP8/FP16/BF16), flat 64-bit address arithmetic,
#: and the G1.3 numeric-format slice (TF32, BF16 widening, integer
#: saturating conversions and INT4 pack/unpack).  The full v2 ISA uses 128-bit
#: words (op 0x3f of class 7 is the long prefix).
_SYS_INFOS: list[OpInfo] = [
    OpInfo(
        "F2F.E4M3", CLS_SYS, 0, (RD, RA),
        notes="v2: F32 -> FP8 E4M3 (saturating, RNE); result in rd[7:0], "
              "rd[31:8] = 0"),
    OpInfo(
        "F2F.E5M2", CLS_SYS, 1, (RD, RA),
        notes="v2: F32 -> FP8 E5M2 (RNE); result in rd[7:0], rd[31:8] = 0"),
    OpInfo(
        "FP82F.E4M3", CLS_SYS, 2, (RD, RA),
        notes="v2: FP8 E4M3 (ra[7:0]) -> F32"),
    OpInfo(
        "FP82F.E5M2", CLS_SYS, 3, (RD, RA),
        notes="v2: FP8 E5M2 (ra[7:0]) -> F32"),
    OpInfo(
        "LEA.64", CLS_SYS, 4, (RD_PAIR, RA_PAIR, RB),
        notes="v2: rd pair = (ra pair + zero_extend32(rb)) mod 2^64"),
    OpInfo(
        "F2F.TF32", CLS_SYS, 5, (RD, RA),
        notes="v2: F32 -> TF32 container (RNE on the 10-bit mantissa, low 13 "
              "bits zero, canonical qNaN, overflow to infinity)"),
    OpInfo(
        "TF322F", CLS_SYS, 6, (RD, RA),
        notes="v2: TF32 container -> F32 (low 13 bits ignored; canonical "
              "qNaN for a non-zero 10-bit mantissa)"),
    OpInfo(
        "BF162F", CLS_SYS, 7, (RD, RA),
        notes="v2: bfloat16 (ra[15:0]) -> F32, exact"),
    OpInfo(
        "I2I.S8", CLS_SYS, 8, (RD, RA),
        notes="v2: signed 32-bit ra -> saturated INT8 in rd[7:0], "
              "rd[31:8] = 0"),
    OpInfo(
        "I2I.U8", CLS_SYS, 9, (RD, RA),
        notes="v2: signed 32-bit ra -> saturated UINT8 in rd[7:0], "
              "rd[31:8] = 0"),
    OpInfo(
        "I2I.S4", CLS_SYS, 10, (RD, RA),
        notes="v2: signed 32-bit ra -> saturated INT4 in rd[3:0], upper "
              "bits zero"),
    OpInfo(
        "I2I.U4", CLS_SYS, 11, (RD, RA),
        notes="v2: signed 32-bit ra -> saturated UINT4 in rd[3:0], upper "
              "bits zero"),
    OpInfo(
        "PACK.S4", CLS_SYS, 12, (RD, RA_PAIR),
        notes="v2: eight signed int8 byte lanes -> eight saturated INT4 "
              "nibbles; element n from byte n to bits [4n+3:4n]"),
    OpInfo(
        "PACK.U4", CLS_SYS, 13, (RD, RA_PAIR),
        notes="v2: eight signed int8 byte lanes -> eight saturated UINT4 "
              "nibbles; element n from byte n to bits [4n+3:4n]"),
    OpInfo(
        "UNPACK.S4", CLS_SYS, 14, (RD_PAIR, RA),
        notes="v2: eight INT4 nibbles -> eight sign-extended int8 byte lanes"),
    OpInfo(
        "UNPACK.U4", CLS_SYS, 15, (RD_PAIR, RA),
        notes="v2: eight UINT4 nibbles -> eight zero-extended int8 byte lanes"),
    # AISA v2.0 64-bit integer ALU extension (docs/16-aisa-v2.md §9.9).
    # Opcodes 21..30 were reserved in the G1 slices; they keep the v1/v2-C
    # field layout and the 5-bit register fields (R0..R31), with aligned even
    # register pairs for 64-bit values, low word first.
    OpInfo("AND64", CLS_SYS, 21, (RD_PAIR, RA_PAIR, RB_PAIR_IMM),
           typ_mode=TM_FIXED,
           notes="v2: rd:rd+1 = ra:ra+1 & rb:rb+1"),
    OpInfo("OR64", CLS_SYS, 22, (RD_PAIR, RA_PAIR, RB_PAIR_IMM),
           typ_mode=TM_FIXED,
           notes="v2: rd:rd+1 = ra:ra+1 | rb:rb+1"),
    OpInfo("XOR64", CLS_SYS, 23, (RD_PAIR, RA_PAIR, RB_PAIR_IMM),
           typ_mode=TM_FIXED,
           notes="v2: rd:rd+1 = ra:ra+1 ^ rb:rb+1"),
    OpInfo("SHL64", CLS_SYS, 24, (RD_PAIR, RA_PAIR, RB_SCALAR_IMM),
           typ_mode=TM_FIXED,
           notes="v2: 64-bit shift left; count = rb & 63"),
    OpInfo("SHR64", CLS_SYS, 25, (RD_PAIR, RA_PAIR, RB_SCALAR_IMM),
           typ_mode=TM_FIXED,
           notes="v2: logical 64-bit shift right; count = rb & 63"),
    OpInfo("SAR64", CLS_SYS, 26, (RD_PAIR, RA_PAIR, RB_SCALAR_IMM),
           typ_mode=TM_FIXED,
           notes="v2: arithmetic 64-bit shift right; count = rb & 63"),
]

# 64-bit comparisons share class-7 opcode 27; imm18[2:0] selects the
# relation and typ[0] selects unsigned (1) vs signed (0).  Existing v1 ALU
# opcode 28 remains SETP.EQ64.
for _sys_cmp_sel, _sys_cmp_name in enumerate(
        ("SETP.NE64", "SETP.LT64", "SETP.LE64", "SETP.GT64", "SETP.GE64")):
    _SYS_INFOS.append(OpInfo(
        _sys_cmp_name, CLS_SYS, 27, (P_RD, RA_PAIR, RB_PAIR),
        typ_mode=TM_UNSIGNED, fixed_imm18=_sys_cmp_sel,
        notes="v2: 64-bit compare; selector 0..4 = NE/LT/LE/GT/GE, "
              "typ[0]=1 unsigned (default signed)"))

_SYS_INFOS.extend([
    OpInfo("SEL64", CLS_SYS, 28, (RD_PAIR, RA_PAIR, RB_PAIR, P_SEL),
           typ_mode=TM_FIXED,
           notes="v2: per-lane rd pair = pred ? ra pair : rb pair; the pred "
                 "field is the predicate selector (cannot take an @P guard)"),
    # Widen low 32 bits of a scalar GPR into a 64-bit pair; imm18[2:0] selects
    # 0 = sign-extend (SEXT64), 1 = zero-extend (ZEXT64).
    OpInfo("SEXT64", CLS_SYS, 29, (RD_PAIR, RA), typ_mode=TM_FIXED,
           fixed_imm18=0,
           notes="v2: sign-extend low 32 bits of ra to a 64-bit pair"),
    OpInfo("ZEXT64", CLS_SYS, 29, (RD_PAIR, RA), typ_mode=TM_FIXED,
           fixed_imm18=1,
           notes="v2: zero-extend low 32 bits of ra to a 64-bit pair"),
    OpInfo("NEG64", CLS_SYS, 29, (RD_PAIR, RA_PAIR), typ_mode=TM_FIXED,
           fixed_imm18=2,
           notes="v2: rd pair = -ra pair mod 2^64"),
    OpInfo("NOT64", CLS_SYS, 29, (RD_PAIR, RA_PAIR), typ_mode=TM_FIXED,
           fixed_imm18=3,
           notes="v2: rd pair = ~ra pair"),
    OpInfo("MOV64", CLS_SYS, 30, (RD_PAIR, RA_PAIR), typ_mode=TM_FIXED,
           notes="v2: copy an aligned 64-bit register pair"),
])

# Class-7 op 31: bounded 64-bit binary operations whose sub-operation lives in
# rc[3:0].  rc[4] selects the signed-18-bit immediate form (rb must be zero);
# it cannot use the regular immediate-form opcode bit because 31 | 0x20 is the
# v2-L prefix word.  For register forms imm18 must be zero.  typ[0] selects
# signed (0) vs unsigned (1) for the operations where it matters.
for _wide_rc, _wide_name, _wide_note in (
        (0, "MUL64", "64x64->64 low product modulo 2^64; signedness does not "
                     "change the low 64 bits"),
        (1, "DIV64", "signed/unsigned quotient truncated toward zero; div-by-"
                     "zero -> all ones, INT64_MIN/-1 -> INT64_MIN"),
        (2, "REM64", "signed/unsigned remainder (sign of dividend); div-by-"
                     "zero -> dividend, INT64_MIN%-1 -> 0"),
        (3, "MIN64", "64-bit minimum (signed or unsigned)"),
        (4, "MAX64", "64-bit maximum (signed or unsigned)")):
    _SYS_INFOS.append(OpInfo(
        _wide_name, CLS_SYS, 31, (RD_PAIR, RA_PAIR, RB_PAIR_IMM_RC),
        typ_mode=TM_UNSIGNED, default_typ=0, fixed_rc=_wide_rc,
        rc_imm_bit=True,
        notes="v2: " + _wide_note +
              "; register form or signed-18-bit immediate form"))

# ---------------------------------------------------------------------------
# G1.4 scoped-memory class-7 reference slice (docs/16-aisa-v2.md §5.4, §7.3)
#
# The 64-bit v2-C word has no free opcode-suffix field, so the reference slice
# reuses the v2-C reserved fields:
#   * ``typ``  = the v1 memory width/signedness code (TM_MEM);
#   * ``sat``  = reserved, must be zero;
#   * ``abs_a/neg_a`` = scope[1:0] (CTA/GPU/SYS);
#   * ``abs_b/neg_b`` = order[1:0] (RELAXED/ACQ/REL/ACQ_REL).
# The full v2-L word keeps the separate scope/flags fields in docs/16 §7.4.
# ``imm18`` stays the v1 signed byte offset for loads/stores and the atomic
# selector for atomics (the byte offset must be zero), so v1 atomics keep
# their encodings.
# ---------------------------------------------------------------------------
_SCOPED_MEM_INFOS: list[OpInfo] = []

_SCOPED_LOAD_ORDERS = (ORDER_RELAXED, ORDER_ACQ)
_SCOPED_STORE_ORDERS = (ORDER_RELAXED, ORDER_REL)

for _scope in range(3):
    _scope_name = SCOPE_NAMES[_scope]
    for _order in _SCOPED_LOAD_ORDERS:
        _SCOPED_MEM_INFOS.append(OpInfo(
            f"LDG.{ORDER_NAMES[_order]}.{_scope_name}", CLS_SYS, 16,
            (RD, MEM_G), typ_mode=TM_MEM, default_typ=TYP_U32,
            scope=_scope, order=_order,
            notes="v2: global load with an explicit acquire scope; "
                  "relaxed loads order nothing",
        ))
    for _order in _SCOPED_STORE_ORDERS:
        _SCOPED_MEM_INFOS.append(OpInfo(
            f"STG.{ORDER_NAMES[_order]}.{_scope_name}", CLS_SYS, 17,
            (MEM_G, RB), typ_mode=TM_MEM, default_typ=TYP_U32,
            scope=_scope, order=_order,
            notes="v2: global store with an explicit release scope; "
                  "relaxed stores order nothing",
        ))
    for _sel, _sel_name in enumerate(_ATOM_SELECTOR_NAMES):
        _atomic_ops = ((RD, MEM_GA, RB, RC) if _sel_name == "CAS"
                       else (RD, MEM_GA, RB))
        _red_ops = ((MEM_GA, RB, RC) if _sel_name == "CAS"
                    else (MEM_GA, RB))
        _shared_ops = ((RD, MEM_SA, RB, RC) if _sel_name == "CAS"
                       else (RD, MEM_SA, RB))
        for _order in range(4):
            _order_name = ORDER_NAMES[_order]
            _SCOPED_MEM_INFOS.append(OpInfo(
                f"ATOM.{_sel_name}.{_order_name}.{_scope_name}", CLS_SYS, 18,
                _atomic_ops, typ_mode=TM_MEM, default_typ=TYP_U32,
                fixed_imm18=_sel, scope=_scope, order=_order,
                notes="v2: scoped global atomic RMW; returns the pre-update "
                      "value; 64 bits needs an even destination/operand pair",
            ))
            _SCOPED_MEM_INFOS.append(OpInfo(
                f"RED.{_sel_name}.{_order_name}.{_scope_name}", CLS_SYS, 19,
                _red_ops, typ_mode=TM_MEM, default_typ=TYP_U32,
                fixed_imm18=_sel, scope=_scope, order=_order,
                notes="v2: scoped global reduction; no return value",
            ))
            _SCOPED_MEM_INFOS.append(OpInfo(
                f"ATOMS.{_sel_name}.{_order_name}.{_scope_name}", CLS_SYS, 20,
                _shared_ops, typ_mode=TM_MEM, default_typ=TYP_U32,
                fixed_imm18=_sel, scope=_scope, order=_order,
                notes="v2: scoped shared-memory atomic RMW; returns the "
                      "pre-update value",
            ))

# ---------------------------------------------------------------------------
# AISA v2-L 128-bit reference slice (docs/16-aisa-v2.md §7.4, §9.7)
#
# The frozen v2-L layout is exercised by three small, coherent families:
#
#   * VECTOR: 128-bit move, 4x32-bit integer add/sub and 128-bit bitwise ops.
#     Vector operands name ``Vn`` and are encoded as the base GPR index ``4n``,
#     so every vector op aliases the scalar file R4n..R4n+3 (no extra state).
#   * MEM: 128-bit global load/store through a 64-bit base pair plus a signed
#     32-bit byte offset, with the scoped order/scope in ``flags``/``scope``.
#   * ALU: scalar 32-bit add/sub/multiply and a 32-bit immediate move.  These
#     are the instructions that reach R32..R63 through the 8-bit fields.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LongOpInfo:
    """Static description of one v2-L opcode (one mnemonic)."""

    mnemonic: str
    cls: int          # v2-L class namespace (V2L_CLASS_*)
    op: int           # 6-bit opcode
    operands: tuple[Operand, ...] = ()
    typ: int = 0
    scope: int | None = None
    flags: int | None = None
    aliases: tuple[str, ...] = ()
    notes: str = ""
    predicable: bool = True

    @property
    def is_long(self) -> bool:
        return True

    @property
    def allows_imm_form(self) -> bool:
        return False

    @property
    def uses_pred_field(self) -> bool:
        return False

    @property
    def writes_predicate(self) -> bool:
        return False


# Long-operand shorthands ----------------------------------------------------

G8_RD = _o("gpr8", "rd")
G8_RA = _o("gpr8", "ra")
G8_RB = _o("gpr8", "rb")
G8_RA_PAIR = _o("gpr8_pair", "ra")
U8_RD = _o("ur8", "rd")
U8_RA = _o("ur8", "ra")
U8_RB = _o("ur8", "rb")
V_RD = _o("vreg", "rd")
V_RA = _o("vreg", "ra")
V_RB = _o("vreg", "rb")
MEM_G32 = _o("mem_g32", "ra")
IMM32 = _o("imm32", "imm32")


_LONG_VECTOR_INFOS: list[LongOpInfo] = [
    LongOpInfo("VMOV.128", V2L_CLASS_VECTOR, 0, (V_RD, V_RA), typ=TYP_128,
               notes="move the 16-byte Vn group (R4n..R4n+3)"),
    LongOpInfo("VADD.S32x4", V2L_CLASS_VECTOR, 1, (V_RD, V_RA, V_RB), typ=0,
               notes="four signed 32-bit lane adds; each lane wraps mod 2^32"),
    LongOpInfo("VSUB.S32x4", V2L_CLASS_VECTOR, 2, (V_RD, V_RA, V_RB), typ=0,
               notes="four signed 32-bit lane subtracts; wraps mod 2^32"),
    LongOpInfo("VAND.128", V2L_CLASS_VECTOR, 3, (V_RD, V_RA, V_RB),
               typ=TYP_128, notes="128-bit bitwise AND"),
    LongOpInfo("VOR.128", V2L_CLASS_VECTOR, 4, (V_RD, V_RA, V_RB),
               typ=TYP_128, notes="128-bit bitwise OR"),
    LongOpInfo("VXOR.128", V2L_CLASS_VECTOR, 5, (V_RD, V_RA, V_RB),
               typ=TYP_128, notes="128-bit bitwise XOR"),
]

_LONG_ALU_INFOS: list[LongOpInfo] = [
    LongOpInfo("IADD.S32", V2L_CLASS_ALU, 0, (G8_RD, G8_RA, G8_RB), typ=0,
               notes="32-bit scalar add, wraps mod 2^32; reaches R0..R63"),
    LongOpInfo("ISUB.S32", V2L_CLASS_ALU, 1, (G8_RD, G8_RA, G8_RB), typ=0,
               notes="32-bit scalar subtract, wraps mod 2^32"),
    LongOpInfo("IMUL.S32", V2L_CLASS_ALU, 2, (G8_RD, G8_RA, G8_RB), typ=0,
               notes="32-bit scalar multiply, wraps mod 2^32"),
    LongOpInfo("MOV.S32", V2L_CLASS_ALU, 3, (G8_RD, IMM32), typ=0,
               notes="write the low 32 bits of imm32 to Rd"),
]

#: ``VLD.128`` accepts RELAXED/ACQ; ``VST.128`` accepts RELAXED/REL.  The
#: scoped order/scope ride ``hi.flags[1:0]``/``hi.scope[2:0]`` (§7.4).
_LONG_MEM_INFOS: list[LongOpInfo] = []


def _long_mem_name(op: str, order: int, scope: int) -> str:
    return f"{op}.128.{ORDER_NAMES[order]}.{SCOPE_NAMES[scope]}"


for _scope in range(3):
    _scope_name = SCOPE_NAMES[_scope]
    for _order in _SCOPED_LOAD_ORDERS:
        if _order == ORDER_RELAXED and _scope == SCOPE_CTA:
            _name = "VLD.128"
            _aliases = [f"VLD.128.{ORDER_NAMES[_order]}.{_scope_name}"]
        else:
            _name = f"VLD.128.{ORDER_NAMES[_order]}.{_scope_name}"
            _aliases = []
        _LONG_MEM_INFOS.append(LongOpInfo(
            _name, V2L_CLASS_MEM, 0, (V_RD, MEM_G32), typ=TYP_128,
            scope=_scope, flags=_order, aliases=tuple(_aliases),
            notes="128-bit global load from a 64-bit base pair + signed "
                  "imm32 offset; scoped order/scope are validated but the "
                  "reference model is sequentially consistent",
        ))
    for _order in _SCOPED_STORE_ORDERS:
        if _order == ORDER_RELAXED and _scope == SCOPE_CTA:
            _name = "VST.128"
            _aliases = [f"VST.128.{ORDER_NAMES[_order]}.{_scope_name}"]
        else:
            _name = f"VST.128.{ORDER_NAMES[_order]}.{_scope_name}"
            _aliases = []
        _LONG_MEM_INFOS.append(LongOpInfo(
            _name, V2L_CLASS_MEM, 1, (MEM_G32, V_RB), typ=TYP_128,
            scope=_scope, flags=_order, aliases=tuple(_aliases),
            notes="128-bit global store from a 64-bit base pair + signed "
                  "imm32 offset",
        ))

_LONG_UNIFORM_INFOS: list[LongOpInfo] = [
    LongOpInfo("UMOV.S32", V2L_CLASS_UNIFORM, 0, (U8_RD, IMM32), typ=0,
               predicable=False,
               notes="64+ uniform file immediate move (UR0 stays zero)"),
    LongOpInfo("UADD.S32", V2L_CLASS_UNIFORM, 1, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform 32-bit add once per warp"),
    LongOpInfo("USUB.S32", V2L_CLASS_UNIFORM, 2, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform 32-bit subtract once per warp"),
    LongOpInfo("UAND.S32", V2L_CLASS_UNIFORM, 3, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform 32-bit bitwise AND"),
    LongOpInfo("UOR.S32", V2L_CLASS_UNIFORM, 4, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform 32-bit bitwise OR"),
    LongOpInfo("UXOR.S32", V2L_CLASS_UNIFORM, 5, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform 32-bit bitwise XOR"),
    LongOpInfo("USHL.S32", V2L_CLASS_UNIFORM, 6, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform logical left shift (low 5 bits)"),
    LongOpInfo("USHR.S32", V2L_CLASS_UNIFORM, 7, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform logical right shift (low 5 bits)"),
    LongOpInfo("USAR.S32", V2L_CLASS_UNIFORM, 8, (U8_RD, U8_RA, U8_RB),
               typ=0, predicable=False,
               notes="uniform arithmetic right shift (low 5 bits)"),
    LongOpInfo("UCOPY.S32", V2L_CLASS_UNIFORM, 9, (U8_RD, U8_RA),
               typ=0, predicable=False,
               notes="copy a 64+ uniform register to another uniform register"),
]

ALL_LONG_OP_INFOS: tuple[LongOpInfo, ...] = tuple(
    _LONG_ALU_INFOS + _LONG_MEM_INFOS + _LONG_VECTOR_INFOS +
    _LONG_UNIFORM_INFOS
)

LONG_MNEMONICS: dict[str, LongOpInfo] = {}
LONG_OPINFO_BY_KEY: dict[tuple[int, int], list[LongOpInfo]] = {}

for _info in ALL_LONG_OP_INFOS:
    LONG_MNEMONICS.setdefault(_info.mnemonic.upper(), _info)
    for _alias in _info.aliases:
        LONG_MNEMONICS.setdefault(_alias.upper(), _info)
    LONG_OPINFO_BY_KEY.setdefault((_info.cls, _info.op), []).append(_info)


def lookup_long_mnemonic(name: str) -> LongOpInfo | None:
    """Exact (case-insensitive) v2-L mnemonic/alias lookup."""
    return LONG_MNEMONICS.get(name.strip().upper())


def long_opinfo_for_instruction(inst: LongInstruction) -> LongOpInfo | None:
    """Find the v2-L opcode metadata for a decoded long instruction."""
    candidates = LONG_OPINFO_BY_KEY.get((inst.vcls, inst.vop))
    if not candidates:
        return None
    for info in candidates:
        if info.typ != inst.typ:
            continue
        if info.scope is not None and info.scope != inst.scope:
            continue
        if info.flags is not None and info.flags != inst.flags:
            continue
        return info
    return None


ALL_OP_INFOS: tuple[OpInfo, ...] = tuple(
    _ALU_INFOS + _FP_INFOS + _MEM_INFOS + _CTRL_INFOS + _MISC_INFOS +
    _TEX_INFOS + _MMA_INFOS + _SYS_INFOS + _SCOPED_MEM_INFOS
)

MNEMONICS: dict[str, OpInfo] = {}
OPINFO_BY_KEY: dict[tuple[int, int], list[OpInfo]] = {}

for _info in ALL_OP_INFOS:
    MNEMONICS[_info.mnemonic.upper()] = _info
    for _alias in _info.aliases:
        MNEMONICS.setdefault(_alias.upper(), _info)
    OPINFO_BY_KEY.setdefault((_info.cls, _info.op), []).append(_info)


def lookup_mnemonic(name: str) -> OpInfo | None:
    """Exact (case-insensitive) mnemonic/alias lookup, no suffix handling."""
    return MNEMONICS.get(name.strip().upper())


def opinfo_for_instruction(inst: Instruction) -> OpInfo | None:
    """Find the opcode metadata for a decoded word.

    Handles the immediate-form bit, fixed selectors (atomics, membar scopes)
    and fixed destination registers (FCHK).  Returns ``None`` for unknown or
    reserved encodings.
    """
    candidates = OPINFO_BY_KEY.get((inst.cls, inst.op & 0x1F))
    if not candidates:
        return None
    imm = bool(inst.op & OP_IMM_FORM)
    for info in candidates:
        if imm and not info.allows_imm_form:
            continue
        if info.fixed_imm18 is not None and inst.imm18 != info.fixed_imm18:
            continue
        if info.fixed_rc is not None:
            if info.rc_imm_bit:
                if (inst.rc & 0x0F) != info.fixed_rc:
                    continue
            elif inst.rc != info.fixed_rc:
                continue
        if info.fixed_rd is not None and inst.rd != info.fixed_rd:
            continue
        if (info.cls == CLS_CTRL and info.op == 6
                and (inst.typ or inst.sat or inst.abs_a or inst.neg_a
                     or inst.abs_b or inst.neg_b)):
            # MEMBAR/FENCE reserved fields must be zero (docs/16 §7.3).
            continue
        if info.scope is not None:
            # Scoped-memory class-7 forms: ``sat`` is reserved and the
            # abs/neg bits carry scope/order (docs/16-aisa-v2.md §7.3).
            if inst.sat or scoped_scope(inst) != info.scope:
                continue
            if scoped_order(inst) != info.order:
                continue
        return info
    return None


# ---------------------------------------------------------------------------
# Disassembly
# ---------------------------------------------------------------------------

_MEM_SUFFIX = {
    TYP_U8: "U8",
    TYP_S8: "S8",
    TYP_U16: "U16",
    TYP_S16: "S16",
    TYP_U32: "U32",
    TYP_S32: "S32",
    TYP_U64: "U64",
    TYP_128: "128",
}
_SEXT_SUFFIX = {
    TYP_U8: "U8",
    TYP_S8: "S8",
    TYP_U16: "U16",
    TYP_S16: "S16",
    TYP_U32: "U32",
    TYP_S32: "S32",
}


def _typ_suffix(inst: Instruction, info: OpInfo) -> str:
    typ = inst.typ
    if typ == info.default_typ and not info.prefer_explicit_typ:
        return ""
    mode = info.typ_mode
    if mode == TM_MEM:
        if (info.cls == CLS_MEM and info.op in (10, 11, 12) and
                typ == TYP_U64 and inst.sat):
            return "S64"
        return _MEM_SUFFIX.get(typ, f"T{typ}")
    if mode == TM_UNSIGNED:
        if typ == 1:
            return "U"
        return f"T{typ}"
    if mode == TM_SEXT:
        return _SEXT_SUFFIX.get(typ, f"T{typ}")
    if mode == TM_FP_CMP:
        if typ == 1:
            return "UN"
        return f"T{typ}"
    if mode == TM_FIXED:
        return ""
    return f"T{typ}"


def _mnemonic_suffix(inst: Instruction, info: OpInfo) -> str:
    parts: list[str] = []
    suffix = _typ_suffix(inst, info)
    if suffix:
        parts.append(suffix)
    signed64_atomic = (info.cls == CLS_MEM and info.op in (10, 11, 12) and
                       inst.typ == TYP_U64 and inst.sat)
    if inst.sat and not signed64_atomic:
        parts.append("SAT")
    if not parts:
        return ""
    return "." + ".".join(parts)


def _format_register(inst: Instruction, role: str) -> str:
    value = int(getattr(inst, role))
    uni = bool(getattr(inst, role + "_uni", False)) if role in ("rd", "ra", "rb") else False
    return format_ur(value) if uni else format_gpr(value)


def _format_absneg(inst: Instruction, opnd: Operand) -> str:
    if not opnd.absneg:
        return _format_register(inst, opnd.role)
    text = _format_register(inst, opnd.role)
    if opnd.role == "ra":
        if inst.abs_a:
            text = f"|{text}|"
        if inst.neg_a:
            text = f"-{text}"
    elif opnd.role == "rb":
        if inst.abs_b:
            text = f"|{text}|"
        if inst.neg_b:
            text = f"-{text}"
    return text


def _format_mem_base(inst: Instruction) -> str:
    if inst.ra_uni:
        return format_ur(inst.ra)
    return format_gpr(inst.ra)


def _format_mem(inst: Instruction, base: str, offset: int) -> str:
    if offset > 0:
        return f"[{base}+{offset}]"
    if offset < 0:
        return f"[{base}-{-offset}]"
    return f"[{base}]"


def _format_operand(inst: Instruction, opnd: Operand,
                    info: OpInfo | None = None) -> str | None:
    kind = opnd.kind
    if kind == "gpr":
        if opnd.optional and getattr(inst, opnd.role) == 0:
            return None
        return _format_absneg(inst, opnd)
    if kind == "gpr_pair":
        return _format_register(inst, opnd.role)
    if kind in ("pair_or_imm", "scalar_or_imm"):
        if inst.imm_form:
            return str(inst.simm18)
        return _format_absneg(inst, opnd)
    if kind == "pair_or_imm_rc":
        if info is not None and (inst.rc & 0x10):
            return str(inst.simm18)
        return _format_register(inst, opnd.role)
    if kind == "ur":
        return format_ur(int(getattr(inst, opnd.role)))
    if kind == "ur_pair":
        return format_ur(int(getattr(inst, opnd.role)))
    if kind == "pred":
        return format_pred(inst.rd)
    if kind in ("pred_src", "pred_sel"):
        return format_pred(inst.pred)
    if kind == "pred_branch":
        return ("!" if inst.pi else "") + format_pred(inst.pred)
    if kind == "gpr_or_imm":
        if inst.imm_form:
            return str(inst.simm18)
        return _format_absneg(inst, opnd)
    if kind == "ur_or_imm":
        if inst.imm_form:
            return str(inst.simm18)
        return format_ur(int(getattr(inst, opnd.role)))
    if kind == "imm_raw":
        if inst.cls == CLS_ALU and inst.op_base == 24:
            return f"0x{inst.imm18:02x}"
        return str(inst.imm18)
    if kind == "sr":
        return format_special_register(inst.imm18)
    if kind == "mem_g":
        return _format_mem(inst, _format_mem_base(inst), inst.simm18)
    if kind == "mem_s":
        return _format_mem(inst, _format_mem_base(inst), inst.simm18)
    if kind in ("mem_g_atom", "mem_s_atom"):
        return f"[{_format_mem_base(inst)}]"
    if kind == "mem_c":
        return f"[{inst.imm18}]"
    if kind == "cs2r":
        if inst.imm18 == 0:
            return "%zero"
        if inst.imm18 == 1:
            return "%clock"
        return str(inst.imm18)
    if kind == "exit_reg":
        if inst.rd == 0:
            return None
        return format_gpr(inst.rd)
    raise ValueError(f"cannot format operand kind {kind!r}")


def disasm(word: int, pc: int = 0) -> str:
    """Render a 64-bit AISA word as readable assembly.

    ``pc`` is the byte address of the instruction; it is used to render
    PC-relative branch targets as absolute addresses (the default 0 is only for
    standalone use).  Unknown encodings render as ``.dword 0x...`` and can be
    fed back to the assembler.
    """
    inst = decode(word)
    info = opinfo_for_instruction(inst)
    if info is None:
        return f".dword 0x{word:016x}"

    parts: list[str] = []
    for opnd in info.operands:
        if opnd.kind == "label_rel":
            target = pc + 8 + inst.simm18 * 8
            parts.append(f"0x{target:x}")
        elif opnd.kind == "label_abs":
            parts.append(f"0x{inst.imm18 * 8:x}")
        else:
            text = _format_operand(inst, opnd, info)
            if text is not None:
                parts.append(text)

    mnemonic = info.mnemonic + _mnemonic_suffix(inst, info)
    if inst.pe and not info.uses_pred_field:
        mnemonic = (
            f"@!{format_pred(inst.pred)} " if inst.pi else f"@{format_pred(inst.pred)} "
        ) + mnemonic
    if parts:
        return f"{mnemonic} {', '.join(parts)}"
    return mnemonic


def _format_long_operand(inst: LongInstruction, opnd: Operand) -> str | None:
    kind = opnd.kind
    if kind == "gpr8":
        return format_gpr(int(getattr(inst, opnd.role)))
    if kind == "gpr8_pair":
        return format_gpr(int(getattr(inst, opnd.role)))
    if kind == "vreg":
        return format_vreg(int(getattr(inst, opnd.role)))
    if kind == "ur8":
        return f"UR{int(getattr(inst, opnd.role))}"
    if kind == "mem_g32":
        return _format_mem(inst, format_gpr(inst.ra), inst.simm32)
    if kind == "imm32":
        return str(inst.simm32)
    raise ValueError(f"cannot format v2-L operand kind {kind!r}")


def disasm_long(lo: int, hi: int, pc: int = 0) -> str:
    """Render a v2-L 128-bit word as readable assembly.

    Unknown or malformed long words render as ``.qword 0x...`` (the assembler
    directive emits the two halves verbatim), so the output can be fed back to
    the assembler.  ``pc`` is accepted for symmetry with :func:`disasm`; no
    reference-slice instruction uses PC-relative addressing.
    """
    try:
        inst = decode_long(lo, hi)
    except ValueError:
        return f".qword 0x{(hi << 64) | lo:032x}"
    info = long_opinfo_for_instruction(inst)
    if info is None:
        return f".qword 0x{(hi << 64) | lo:032x}"

    parts: list[str] = []
    for opnd in info.operands:
        text = _format_long_operand(inst, opnd)
        if text is not None:
            parts.append(text)

    mnemonic = info.mnemonic
    if inst.pe:
        prefix = ("@!" if inst.pi else "@") + format_pred(inst.pred) + " "
        mnemonic = prefix + mnemonic
    if parts:
        return f"{mnemonic} {', '.join(parts)}"
    return mnemonic
