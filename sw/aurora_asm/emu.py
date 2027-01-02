"""AISA v1 reference SIMT simulator (golden model).

The simulator is deliberately simple and single-threaded: for each workgroup it
round-robins one instruction at a time over the workgroup's warps.  This keeps
barriers, shared memory and atomics deterministic while still modelling the
per-lane SIMT semantics of AISA (32 lanes/warp, per-lane GPRs, predicates and
active masks).

Public API::

    from aurora_asm.emu import run
    result = run(program_words, grid=(1,1,1), block=(32,1,1),
                 args=None, memory=bytearray(...), max_steps=1_000_000)
    if not result.ok:
        print(result.fault)

CLI::

    PYTHONPATH=sw python3 -m aurora_asm.emu program.bin \
        --grid 2,1,1 --block 32,1,1 --dump 0x1000:0x40 --out mem.bin

Rounding notes for FP32 operations are documented in ``README.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import astc, bc, isa, mma, srgb

__all__ = [
    "Fault", "FaultCode", "Result", "run", "load_program_words", "main",
    "DEFAULT_MEMORY_BYTES", "DEFAULT_SMEM_BYTES", "DEFAULT_CONST_BYTES",
]

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1

DEFAULT_MEMORY_BYTES = 256 * 1024 * 1024
DEFAULT_SMEM_BYTES = 32 * 1024
DEFAULT_CONST_BYTES = 64 * 1024
DEFAULT_MAX_STEPS = 10_000_000
DEFAULT_ARGS_ADDR = 0x10000


# ---------------------------------------------------------------------------
# Faults / results
# ---------------------------------------------------------------------------


class FaultCode(IntEnum):
    NONE = 0
    ILLEGAL_INSTRUCTION = 1
    MISALIGNED_ACCESS = 2
    PAGE_FAULT = 3
    DIVERGENT_BRANCH = 4
    BARRIER_DEADLOCK = 5
    TRAP = 6
    WATCHDOG_TIMEOUT = 7
    EXPORT_FAULT = 8


FAULT_NAMES = {
    FaultCode.NONE: "NONE",
    FaultCode.ILLEGAL_INSTRUCTION: "ILLEGAL_INSTRUCTION",
    FaultCode.MISALIGNED_ACCESS: "MISALIGNED_ACCESS",
    FaultCode.PAGE_FAULT: "PAGE_FAULT",
    FaultCode.DIVERGENT_BRANCH: "DIVERGENT_BRANCH",
    FaultCode.BARRIER_DEADLOCK: "BARRIER_DEADLOCK",
    FaultCode.TRAP: "TRAP",
    FaultCode.WATCHDOG_TIMEOUT: "WATCHDOG_TIMEOUT",
    FaultCode.EXPORT_FAULT: "EXPORT_FAULT",
}


@dataclass(frozen=True)
class Fault:
    code: int
    name: str
    message: str
    workgroup: int | None = None
    warp: int | None = None
    lane: int | None = None
    pc: int | None = None
    word: int | None = None

    def __str__(self) -> str:
        loc = []
        if self.workgroup is not None:
            loc.append(f"wg={self.workgroup}")
        if self.warp is not None:
            loc.append(f"warp={self.warp}")
        if self.lane is not None:
            loc.append(f"lane={self.lane}")
        if self.pc is not None:
            loc.append(f"pc=0x{self.pc:x}")
        where = (" [" + " ".join(loc) + "]") if loc else ""
        return f"{self.name}: {self.message}{where}"


@dataclass
class Result:
    """Outcome of one kernel launch."""

    exit_code: int
    exit_codes: dict[tuple[int, int, int], int]
    cycles: int
    instructions: int
    lane_instructions: int
    memory: bytearray
    fault: Fault | None
    workgroups: int
    threads: int
    #: Ordered scalar/uniform export records ``(warp_id, tag, value)``.
    exports: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.fault is None

    def __str__(self) -> str:
        status = "ok" if self.ok else f"fault {self.fault}"
        return (f"{status}: {self.workgroups} workgroup(s), {self.threads} "
                f"thread(s), {self.instructions} warp instruction(s), "
                f"{self.lane_instructions} lane instruction(s), "
                f"{self.cycles} cycle(s), exit={self.exit_code}")


class _Fault(Exception):
    def __init__(self, code: FaultCode | int, message: str,
                 lane: int | None = None):
        self.code = FaultCode(code)
        self.message = message
        self.lane = lane
        super().__init__(message)


# ---------------------------------------------------------------------------
# Program loading
# ---------------------------------------------------------------------------


def _load_hex_text(text: str) -> list[int]:
    """Parse ``$readmemh``-style text (one or more hex words per line)."""
    words: list[int] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for marker in (";", "//", "#"):
            pos = line.find(marker)
            if pos >= 0:
                line = line[:pos].strip()
        if not line:
            continue
        if line.startswith("@"):
            addr_text = line[1:].split()[0]
            addr = int(addr_text, 16)
            if addr % 8:
                raise ValueError(f"misaligned @address 0x{addr:x} in hex file")
            target = addr // 8
            if target > len(words):
                words.extend([0] * (target - len(words)))
            continue
        for token in line.split():
            token = token.rstrip(",")
            if not token:
                continue
            token = token.lower()
            if token.startswith("0x"):
                token = token[2:]
            if not all(c in "0123456789abcdef" for c in token):
                raise ValueError(f"invalid hex word {token!r}")
            if len(token) > 16:
                raise ValueError(f"hex word too wide: {token!r}")
            words.append(int(token, 16))
    return words


def load_program_words(program: Any) -> tuple[list[int], Any | None]:
    """Load a program from words, bytes, a path, or an AssembledProgram.

    Returns ``(words, image)`` where ``image`` is the original object when it
    exposes a ``write_image`` method (the assembled program), else ``None``.
    """
    if program is None:
        raise ValueError("run() requires a program")
    if hasattr(program, "text_words") and hasattr(program, "write_image"):
        return [int(w) for w in program.text_words], program
    if isinstance(program, (bytes, bytearray, memoryview)):
        data = bytes(program)
        if len(data) % 8:
            raise ValueError("binary program length must be a multiple of 8 bytes")
        return [int.from_bytes(data[i:i + 8], "little")
                for i in range(0, len(data), 8)], None
    if isinstance(program, (list, tuple)):
        words: list[int] = []
        for word in program:
            value = int(word)
            if not 0 <= value <= MASK64:
                raise ValueError(f"instruction word 0x{value:x} does not fit in 64 bits")
            words.append(value)
        return words, None
    if isinstance(program, (str, Path)):
        path = Path(program)
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_words = payload.get("text_words") or payload.get("words")
            if raw_words is None:
                raise ValueError(f"{path}: JSON has no text_words/words")
            words = []
            for entry in raw_words:
                if isinstance(entry, str):
                    words.append(int(entry, 0))
                else:
                    words.append(int(entry))
            return words, None
        if suffix in (".bin",):
            return load_program_words(path.read_bytes())
        return _load_hex_text(path.read_text(encoding="utf-8")), None
    if isinstance(program, Iterable):
        return load_program_words(list(program))
    raise TypeError(f"unsupported program type {type(program).__name__}")


def _coerce_args(args: Any) -> bytes:
    if isinstance(args, (bytes, bytearray, memoryview)):
        return bytes(args)
    if isinstance(args, str):
        return args.encode("utf-8")
    if isinstance(args, (list, tuple)):
        out = bytearray()
        for value in args:
            out += (int(value) & MASK32).to_bytes(4, "little")
        return bytes(out)
    raise TypeError("args must be bytes-like, str, or a sequence of ints")


# ---------------------------------------------------------------------------
# FP helpers (binary32 / binary16 / bfloat16)
# ---------------------------------------------------------------------------


def _f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & MASK32))[0]


def _f32_bits(value: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0x7F800000 if value > 0 else 0xFF800000


def _unorm_raw_to_f32_bits(raw: int, bits: int) -> int:
    """Exact raw UNORM integer -> IEEE-754 binary32 bits (RNE), matching
    the RTL TMU and RefBackend float(raw)/float(max) contract."""
    maxv = (1 << bits) - 1
    if raw == 0:
        return 0
    if raw >= maxv:
        return 0x3F800000
    msb = raw.bit_length() - 1
    sh = 23 + bits - msb
    num = raw << sh
    q, rem = divmod(num, maxv)
    twice = rem << 1
    if twice > maxv or (twice == maxv and (q & 1)):
        q += 1
    frac = q & 0x7FFFFF
    exp = 127 + msb - bits
    return (exp << 23) | frac


def _snorm_raw_to_f32_bits(raw: int, bits: int) -> int:
    """Exact signed-normalized integer -> IEEE-754 binary32 bits.

    The negative minimum code (-2^(bits-1)) clamps to -1.0, matching the
    Vulkan SNORM contract, RefBackend double decode and RTL TMU decode."""
    sign = (raw >> (bits - 1)) & 1
    mask = (1 << bits) - 1
    mag = raw & mask
    if sign:
        mag = (1 << bits) - mag
    # |v| = mag / (2^(bits-1) - 1); the minimum negative magnitude exceeds
    # the positive maximum and takes the exact -1.0 clamp branch.
    fb = _unorm_raw_to_f32_bits(mag, bits - 1)
    if sign:
        fb |= 0x80000000
    return fb

# Bounded additive generic TEX descriptor IDs 128..166 (see
# sw/vulkan/include/aurora/tex_formats.hpp).  Layout codes enumerate the
# fixed component widths/offsets; kind 0 UNORM, 1 UINT, 2 SINT, 3 SFLOAT,
# 4 SNORM, 5 packed B10G11R11 UFLOAT, 6 packed E5B9G9R9 UFLOAT.
_GENERIC_FORMAT_SPECS = {
    128: (2, 0, 0), 129: (2, 1, 0),
    130: (1, 2, 1), 131: (1, 2, 2),
    132: (2, 3, 1), 133: (2, 3, 2),
    134: (4, 4, 0), 135: (4, 4, 1),
    136: (2, 5, 1), 137: (2, 5, 2), 138: (2, 5, 3),
    139: (4, 6, 1), 140: (4, 6, 2), 141: (4, 6, 3),
    142: (8, 7, 1), 143: (8, 7, 2), 144: (8, 7, 3),
    145: (4, 8, 1), 146: (4, 8, 2), 147: (4, 8, 3),
    148: (8, 9, 1), 149: (8, 9, 2), 150: (8, 9, 3),
    151: (16, 10, 1), 152: (16, 10, 2), 153: (16, 10, 3),
    154: (1, 2, 4), 155: (2, 3, 0), 156: (2, 3, 4),
    157: (4, 11, 4), 158: (2, 5, 0), 159: (2, 5, 4),
    160: (4, 6, 0), 161: (4, 6, 4), 162: (8, 7, 0), 163: (8, 7, 4),
    164: (4, 12, 5), 165: (4, 13, 6),
    166: (8, 14, 0),
}
# Layout component list: (bits, bit_offset) per channel, None = absent.
_GENERIC_LAYOUTS = {
    0: [(5, 11), (6, 5), (5, 0), None],
    1: [(5, 10), (5, 5), (5, 0), (1, 15)],
    2: [(8, 0), None, None, None],
    3: [(8, 0), (8, 8), None, None],
    4: [(10, 0), (10, 10), (10, 20), (2, 30)],
    5: [(16, 0), None, None, None],
    6: [(16, 0), (16, 16), None, None],
    7: [(16, 0), (16, 16), (16, 32), (16, 48)],
    8: [(32, 0), None, None, None],
    9: [(32, 0), (32, 32), None, None],
    10: [(32, 0), (32, 32), (32, 64), (32, 96)],
    11: [(8, 0), (8, 8), (8, 16), (8, 24)],
    12: [(11, 0), (11, 11), (10, 22), None],
    13: [(9, 0), (9, 9), (9, 18), None],
    14: [(10, 6), (10, 22), (10, 38), (10, 54)],
}


def _ufloat_component_to_f32_bits(raw: int, mant_bits: int) -> int:
    """Exact unsigned packed-float component (5-bit exp, bias 15) -> F32.

    Matches format_info.cpp ufloat11_decode/ufloat10_decode bit-for-bit:
    subnormal exp=0 scales mant*2^(-14-mant_bits), exp=31 is +inf when the
    mantissa is zero and the canonical quiet NaN 0x7fc00000 otherwise."""
    exp = (raw >> mant_bits) & 0x1F
    mant = raw & ((1 << mant_bits) - 1)
    if exp == 31:
        return 0x7F800000 if mant == 0 else 0x7FC00000
    sig = mant if exp == 0 else ((1 << mant_bits) | mant)
    if sig == 0:
        return 0
    k = sig.bit_length() - 1
    p = (-14 - mant_bits) if exp == 0 else (exp - 15 - mant_bits)
    exp_field = 127 + k + p
    frac = (sig << (23 - k)) & 0x7FFFFF
    return (exp_field << 23) | frac


def _e5b9g9r9_component_to_f32_bits(word: int, shift: int) -> int:
    """Exact E5B9G9R9 component (shared 5-bit exp, 9-bit mant) -> F32.

    Matches format_info.cpp e5b9g9r9_component: mant * 2^(exp - 24)."""
    exp = (word >> 27) & 0x1F
    mant = (word >> shift) & 0x1FF
    if mant == 0:
        return 0
    k = mant.bit_length() - 1
    exp_field = 127 + k + (exp - 24)
    frac = (mant << (23 - k)) & 0x7FFFFF
    return (exp_field << 23) | frac


def _decode_generic_texel(fmt: int, raw_bytes: bytes) -> tuple[int, int, int, int]:
    """Decode one bounded generic additive-format texel to four output words."""
    _bpp, layout, kind = _GENERIC_FORMAT_SPECS[fmt]
    word = int.from_bytes(raw_bytes, "little")
    if kind == 5:  # B10G11R11_UFLOAT_PACK32 (R 11, G 11, B 10; A=1)
        return (_ufloat_component_to_f32_bits(word & 0x7FF, 6),
                _ufloat_component_to_f32_bits((word >> 11) & 0x7FF, 6),
                _ufloat_component_to_f32_bits((word >> 22) & 0x3FF, 5),
                0x3F800000)
    if kind == 6:  # E5B9G9R9_UFLOAT_PACK32 (shared exp; A=1)
        return (_e5b9g9r9_component_to_f32_bits(word, 0),
                _e5b9g9r9_component_to_f32_bits(word, 9),
                _e5b9g9r9_component_to_f32_bits(word, 18),
                0x3F800000)
    out: list[int] = []
    is_float = kind in (0, 3, 4)
    for c, spec in enumerate(_GENERIC_LAYOUTS[layout]):
        if spec is None:
            if is_float:
                out.append(_f32_bits(1.0) if c == 3 else 0)
            else:
                out.append(1 if c == 3 else 0)
            continue
        bits, off = spec
        raw = (word >> off) & ((1 << bits) - 1)
        if kind == 0:
            out.append(_unorm_raw_to_f32_bits(raw, bits))
        elif kind == 4:
            out.append(_snorm_raw_to_f32_bits(raw, bits))
        elif kind == 1:
            out.append(raw & MASK32)
        elif kind == 2:
            if bits < 32 and (raw & (1 << (bits - 1))):
                raw -= 1 << bits
            out.append(raw & MASK32)
        else:
            if bits == 16:
                out.append(astc.half_to_f32_bits(raw))
            else:
                out.append(raw & MASK32)
    return out[0], out[1], out[2], out[3]

_YC_PACKED_BITS = {
    167: 8, 168: 8,
    169: 10, 170: 10,
    171: 12, 172: 12,
    173: 16, 174: 16,
}
_YC_PACKED_B = {168, 170, 172, 174}
_YC_MODEL_MASK = 7
_YC_FLAG_NARROW = 1 << 3
_YC_FLAG_X_COSITED = 1 << 4
_YC_FLAG_Y_COSITED = 1 << 5
_YC_FLAG_CHROMA_LINEAR = 1 << 6
_YC_FLAG_ALPHA_ZERO = 1 << 7
_YC_SWZ_SHIFT = (8, 11, 14, 17)


def _yc_q16_to_f32_bits(q: int) -> int:
    sign = 0x80000000 if q < 0 else 0
    mag = -q if q < 0 else q
    if mag == 0:
        return 0
    msb = mag.bit_length() - 1
    exp = 127 + msb - 16
    frac = ((mag << (23 - msb)) if msb <= 23 else
            (mag >> (msb - 23))) & 0x7FFFFF
    return sign | (exp << 23) | frac


def _yc_unorm_f32_q16(v_q16: int, bits: int) -> int:
    maxv = 65535 if bits >= 16 else ((1 << bits) - 1)
    den = maxv << 16
    if v_q16 <= 0:
        return 0
    if v_q16 >= den:
        return 0x3F800000
    mv = v_q16.bit_length() - 1
    md = den.bit_length() - 1
    k = 23 + md - mv
    num = v_q16 << k
    if num < (den << 23):
        num <<= 1
        k += 1
    q, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and (q & 1)):
        q += 1
    exp = 150 - k
    if q >= (1 << 24):
        q >>= 1
        exp += 1
    return (exp << 23) | (q & 0x7FFFFF)


def _yc_convert_q16(config: int, bits: int, yq: int, cbq: int,
                    crq: int) -> tuple[int, int, int, int]:
    if bits not in (8, 10, 12, 16):
        bits = 8
    maxv = 65535 if bits >= 16 else ((1 << bits) - 1)
    max_q16 = maxv << 16
    model = config & _YC_MODEL_MASK
    narrow = bool(config & _YC_FLAG_NARROW)
    raw = (crq, yq, cbq, max_q16)

    def swz(code: int, ident: int) -> int:
        if code == 0:
            return raw[ident]
        if code == 1:
            return 0
        if code == 2:
            return max_q16
        if 3 <= code <= 6:
            return raw[code - 3]
        return 0

    codes = [(config >> sh) & 7 for sh in _YC_SWZ_SHIFT]
    if codes[3] == 0 and (config & _YC_FLAG_ALPHA_ZERO):
        codes[3] = 1
    sr = swz(codes[0], 0)
    sg = swz(codes[1], 1)
    sb = swz(codes[2], 2)
    sa = swz(codes[3], 3)
    if model == 0:
        return (_yc_unorm_f32_q16(sr, bits),
                _yc_unorm_f32_q16(sg, bits),
                _yc_unorm_f32_q16(sb, bits),
                _yc_unorm_f32_q16(sa, bits))

    def clamp(v: int, lo: int, hi: int) -> int:
        return lo if v < lo else (hi if v > hi else v)

    scale = 1 << (bits - 8)
    full_span = (1 << bits) - 1
    span_y = (219 * scale) if narrow else full_span
    span_c = (224 * scale) if narrow else full_span
    k_y = (1 << 32) // span_y
    k_c = (1 << 32) // span_c
    off_y = (16 * scale) if narrow else 0
    off_c = 1 << (bits - 1)
    yexp = clamp(((sg - (off_y << 16)) * k_y) >> 32, 0, 65536)
    cbexp = clamp(((sb - (off_c << 16)) * k_c) >> 32, -32768, 32768)
    crexp = clamp(((sr - (off_c << 16)) * k_c) >> 32, -32768, 32768)
    if model == 1:
        return (_yc_q16_to_f32_bits(crexp),
                _yc_q16_to_f32_bits(yexp),
                _yc_q16_to_f32_bits(cbexp),
                _yc_unorm_f32_q16(sa, bits))
    if model == 3:
        rcr, gcb, gcr, bcb = 91881, -22553, -46802, 116130
    elif model == 2:
        rcr, gcb, gcr, bcb = 103206, -12276, -30679, 121609
    else:
        rcr, gcb, gcr, bcb = 96639, -10784, -37444, 123299
    r = clamp(yexp + ((rcr * crexp) >> 16), 0, 65536)
    g = clamp(yexp + ((gcb * cbexp) >> 16) +
              ((gcr * crexp) >> 16), 0, 65536)
    b = clamp(yexp + ((bcb * cbexp) >> 16), 0, 65536)
    return (_yc_q16_to_f32_bits(r), _yc_q16_to_f32_bits(g),
            _yc_q16_to_f32_bits(b), _yc_unorm_f32_q16(sa, bits))


def _yc_bilinear_q16(a00: int, a10: int, a01: int, a11: int,
                     tx: int, ty: int, bits: int) -> int:
    invx, invy = 65536 - tx, 65536 - ty
    h0 = a00 * invx + a10 * tx
    h1 = a01 * invx + a11 * tx
    v = h0 * invy + h1 * ty
    if bits == 8:
        return ((v + (1 << 31)) >> 32) << 16
    return (v + (1 << 15)) >> 16


_LOG2_Q16_TABLE = [
    0, 736, 1466, 2190, 2909, 3623, 4331, 5034, 5732, 6425, 7112, 7795,
    8473, 9146, 9814, 10477, 11136, 11791, 12440, 13086, 13727, 14363, 14996, 15624,
    16248, 16868, 17484, 18096, 18704, 19308, 19909, 20505, 21098, 21687, 22272, 22854,
    23433, 24007, 24579, 25146, 25711, 26272, 26830, 27384, 27936, 28484, 29029, 29571,
    30109, 30645, 31178, 31707, 32234, 32758, 33279, 33797, 34312, 34825, 35334, 35841,
    36346, 36847, 37346, 37842, 38336, 38827, 39316, 39802, 40286, 40767, 41246, 41722,
    42196, 42667, 43137, 43603, 44068, 44530, 44990, 45448, 45904, 46357, 46809, 47258,
    47705, 48150, 48593, 49034, 49472, 49909, 50344, 50776, 51207, 51636, 52063, 52488,
    52911, 53332, 53751, 54169, 54584, 54998, 55410, 55820, 56229, 56635, 57040, 57443,
    57845, 58245, 58643, 59039, 59434, 59827, 60219, 60609, 60997, 61384, 61769, 62152,
    62534, 62915, 63294, 63671, 64047, 64421, 64794, 65166, 65536,
]


def _lod_from_rho_q16(rho: int) -> int:
    """Signed Q16.16 log2 of a Q16.16 rho footprint (shared table).

    Mirrors backend.hpp texture_lod_from_rho_q16 and the RTL TMU ROM: 129
    entries over log2(1 + i/128) with 9-bit linear interpolation.  Negative
    implicit LODs stay signed so positive bias can cancel them before clamp.
    """
    if rho == 0:
        return -(128 << 16)
    msb = rho.bit_length() - 1
    shift = msb - 16
    norm = rho >> shift if shift >= 0 else ((rho << -shift) & 0x1FFFF)
    x = norm - (1 << 16)
    idx = x >> 9
    rem = x & 0x1FF
    base = _LOG2_Q16_TABLE[idx]
    diff = _LOG2_Q16_TABLE[idx + 1] - base
    frac = base + ((diff * rem + 256) >> 9)
    if frac > 65535:
        frac = 65535
    return shift * 65536 + frac


def _f16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


#: Narrow binary formats as ``(ebits, mbits, bias, has_inf, nan_fraction,
#: max_finite_code)``.  ``nan_fraction`` is the canonical quiet-NaN payload
#: (fraction bits only) and ``max_finite_code`` is only used by formats without
#: an infinity (E4M3).  See docs/16-aisa-v2.md §6.
_FMT_F16 = (5, 10, 15, True, 0x200, 0x7BFF)
_FMT_BF16 = (8, 7, 127, True, 0x40, 0x7F7F)
_FMT_E4M3 = (4, 3, 7, False, 0x7, 0x7E)
_FMT_E5M2 = (5, 2, 15, True, 0x2, 0x7B)
#: TF32 is a binary32 container with a 10-bit mantissa: the narrow-format
#: algorithm produces an 18-bit (8+10) code that is shifted into the high bits
#: of the 32-bit container.  ``0x3FBFF`` is the unused max-finite fallback (a
#: format with an infinity never saturates).
_FMT_TF32 = (8, 10, 127, True, 0x200, 0x3FBFF)


def _rne_shift(value: int, shift: int) -> int:
    """Round ``value / 2**shift`` to nearest, ties to even (shift > 0)."""
    if shift <= 0:
        return value << -shift
    quotient, remainder = divmod(value, 1 << shift)
    half = 1 << (shift - 1)
    if remainder > half or (remainder == half and (quotient & 1)):
        quotient += 1
    return quotient


def _f32_to_narrow_bits(bits: int, fmt: tuple[int, int, int, bool, int, int]
                        ) -> int:
    """Round a binary32 bit pattern to a narrow format (RNE, saturating).

    NaN inputs produce the format's canonical quiet NaN.  Overflow produces
    +/-inf when the format has one, else the signed maximum finite value
    (E4M3).  The returned value is the narrow encoding in the low bits.
    """
    ebits, mbits, bias, has_inf, nan_fraction, max_finite = fmt
    width = ebits + mbits
    sign = (bits >> 31) & 1
    exp = (bits >> 23) & 0xFF
    man = bits & 0x7FFFFF
    sign_bit = sign << width

    if exp == 0xFF:
        if man:
            return sign_bit | (((1 << ebits) - 1) << mbits) | nan_fraction
        if has_inf:
            return sign_bit | (((1 << ebits) - 1) << mbits)
        return sign_bit | max_finite

    if exp:
        significand = (1 << 23) | man
        lsb_exp = exp - 127 - 23
    else:
        significand = man
        lsb_exp = -126 - 23
    if significand == 0:
        return sign_bit

    # Unbiased exponent of the leading bit and the value of the target LSB.
    exponent = lsb_exp + significand.bit_length() - 1
    emin = 1 - bias
    emax = ((1 << ebits) - 2) - bias if has_inf else ((1 << ebits) - 1) - bias
    target_lsb = max(exponent, emin) - mbits
    mantissa = _rne_shift(significand, target_lsb - lsb_exp)

    if mantissa >= (1 << (mbits + 1)):  # rounding carried into a new exponent
        mantissa >>= 1
        exponent += 1

    if exponent > emax:
        if has_inf:
            return sign_bit | (((1 << ebits) - 1) << mbits)
        return sign_bit | max_finite

    if exponent < emin:
        exp_field = 0
        mant_field = mantissa
        if mant_field >= (1 << mbits):  # rounded up to the minimum normal
            exp_field = 1
            mant_field = 0
    else:
        exp_field = exponent + bias
        mant_field = mantissa - (1 << mbits)

    code = (exp_field << mbits) | mant_field
    if not has_inf and exp_field == (1 << ebits) - 1 and \
            mant_field == (1 << mbits) - 1:
        code = max_finite
    return sign_bit | code


def _narrow_to_f32_bits(code: int, fmt: tuple[int, int, int, bool, int, int]
                        ) -> int:
    """Exactly widen a narrow-format bit pattern to binary32."""
    ebits, mbits, bias, has_inf, _nan_fraction, _max_finite = fmt
    width = ebits + mbits
    sign = (code >> width) & 1
    exp_field = (code >> mbits) & ((1 << ebits) - 1)
    man = code & ((1 << mbits) - 1)
    sign_bit = sign << 31
    exp_mask = (1 << ebits) - 1
    if exp_field == exp_mask:
        if not has_inf:
            # E4M3 has no infinity: only the all-ones payload is NaN.
            if man == (1 << mbits) - 1:
                return sign_bit | 0x7FC00000
        elif man:
            return sign_bit | 0x7FC00000
        else:
            return sign_bit | 0x7F800000
    if exp_field == 0:
        if man == 0:
            return sign_bit
        msb = man.bit_length() - 1
        exponent = 1 - bias - mbits + msb
        if exponent >= -126:
            return (sign_bit | ((exponent + 127) << 23) |
                    ((man << (23 - msb)) & 0x7FFFFF))
        # bfloat16 subnormals reach below binary32's minimum normal, so the
        # widened value can itself be a binary32 subnormal.
        scaled = man << (23 - msb)          # value * 2^(23 - exponent)
        return sign_bit | (scaled >> (-(126 + exponent)))
    return (sign_bit | ((exp_field - bias + 127) << 23) |
            (man << (23 - mbits)))


# ---------------------------------------------------------------------------
# v2 numeric helpers (TF32, BF16 widening, INT8/INT4 pack/unpack)
# ---------------------------------------------------------------------------


def _f32_to_tf32_bits(bits: int) -> int:
    """Round a binary32 bit pattern to a TF32 container (RNE).

    TF32 keeps binary32's 8-bit exponent and narrows the mantissa to 10 bits;
    the 13 low bits of the container are zero.  The integer narrow-format
    contract supplies rounding, the canonical quiet NaN (sign preserved) and
    overflow to +/-infinity.
    """
    return (_f32_to_narrow_bits(bits, _FMT_TF32) << 13) & MASK32


def _tf32_to_f32_bits(bits: int) -> int:
    """Interpret a TF32 container as binary32 (the low 13 bits are ignored).

    A container whose 10-bit mantissa is non-zero is a NaN and widens to the
    canonical quiet NaN; the sign is preserved.  An all-zero mantissa is
    infinity.  Every other container is already a valid binary32 value.
    """
    value = bits & 0xFFFFE000
    if (value & 0x7F800000) == 0x7F800000:
        sign = value & 0x80000000
        if value & 0x007FE000:
            return sign | 0x7FC00000
        return sign | 0x7F800000
    return value


def _bf16_to_f32_bits(bits: int) -> int:
    """Exactly widen a bfloat16 bit pattern to binary32."""
    return _narrow_to_f32_bits(bits & 0xFFFF, _FMT_BF16)


def _sat_int_bits(value: int, bits: int, signed: bool) -> int:
    """Sign-extend a 32-bit source and saturate it to ``bits``.

    The result is the low ``bits`` bits of the narrow two's-complement (or
    unsigned) value; callers zero-extend it into a 32-bit register, matching
    the FP8 conversion convention.
    """
    value = isa.sign_extend(value & MASK32, 32)
    if signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    return min(max(value, lo), hi) & ((1 << bits) - 1)


def _pack_int4(value: int, signed: bool) -> int:
    """Saturate eight int8 byte lanes from a 64-bit pair into int4 nibbles.

    Element ``n`` (the byte at bits ``[8n+7:8n]``) lands in bits ``[4n+3:4n]``
    of the result (docs/16-aisa-v2.md §6.5).  The source bytes are always
    interpreted as signed int8; ``signed`` selects the destination range
    ([-8, 7] for ``PACK.S4``, [0, 15] for ``PACK.U4``).
    """
    result = 0
    for n in range(8):
        byte = (value >> (8 * n)) & 0xFF
        result |= _sat_int_bits(isa.sign_extend(byte, 8), 4, signed) << (4 * n)
    return result & MASK32


def _unpack_int4(value: int, signed: bool) -> int:
    """Expand eight int4 nibbles into int8 byte lanes of a 64-bit value.

    This is the inverse of :func:`_pack_int4`: nibble ``n`` becomes the byte at
    bits ``[8n+7:8n]``.  ``signed`` sign-extends the nibble to 8 bits;
    otherwise the nibble is zero-extended.  The arithmetic inverse for values
    that were already in range is exact for both variants.
    """
    result = 0
    for n in range(8):
        nibble = (value >> (4 * n)) & 0xF
        byte = (isa.sign_extend(nibble, 4) & 0xFF) if signed else nibble
        result |= byte << (8 * n)
    return result & MASK64


def _fdiv(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return math.nan
    if b == 0.0:
        if a == 0.0:
            return math.nan
        sign = math.copysign(1.0, a) * math.copysign(1.0, b)
        return math.inf if sign > 0 else -math.inf
    if math.isinf(a) and math.isinf(b):
        return math.nan
    return a / b


def _fsqrt(a: float) -> float:
    if math.isnan(a):
        return math.nan
    if a < 0.0:
        return math.nan
    return math.sqrt(a)


def _f2int(value: float, signed: bool, bits: int) -> int:
    """Round-to-zero float -> integer with saturation."""
    if math.isnan(value):
        return 0
    if signed:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    else:
        lo, hi = 0, (1 << bits) - 1
    if math.isinf(value):
        return lo if value < 0 else hi
    truncated = math.trunc(value)
    if truncated < lo:
        return lo
    if truncated > hi:
        return hi
    return truncated


def _sat_f32_bits(bits: int) -> int:
    value = _f32(bits)
    if math.isnan(value):
        value = 0.0
    value = min(1.0, max(0.0, value))
    return _f32_bits(value)


def _fmin_bits(a_bits: int, b_bits: int) -> int:
    a, b = _f32(a_bits), _f32(b_bits)
    if math.isnan(a):
        return b_bits
    if math.isnan(b):
        return a_bits
    if a == 0.0 and b == 0.0:
        return a_bits if (a_bits >> 31) else b_bits
    return a_bits if a < b else b_bits


def _fmax_bits(a_bits: int, b_bits: int) -> int:
    a, b = _f32(a_bits), _f32(b_bits)
    if math.isnan(a):
        return b_bits
    if math.isnan(b):
        return a_bits
    if a == 0.0 and b == 0.0:
        return a_bits if not (a_bits >> 31) else b_bits
    return a_bits if a > b else b_bits


def _flo(value: int) -> int:
    """Best-effort ``FLO``: index of the highest set bit, 0xFFFFFFFF for zero."""
    value &= MASK32
    if value == 0:
        return MASK32
    return value.bit_length() - 1


# ---------------------------------------------------------------------------
# Simulator internals
# ---------------------------------------------------------------------------


MAX_MASK_STACK_DEPTH = 8


@dataclass
class _MaskEntry:
    """One AISA v2 reconvergence region (docs/16-aisa-v2.md §4.1)."""

    reconv_pc: int
    saved_mask: int
    wait_mask: int = 0
    #: LIFO continuations ``(mask, pc)`` for paths not yet at ``reconv_pc``.
    pending: list[tuple[int, int]] = field(default_factory=list)


class _Warp:
    __slots__ = ("wg", "warp_id", "lane_base", "nlanes", "gpr", "pred", "ur",
                 "mask", "pc", "done", "waiting", "vmcnt", "mask_stack",
                 "exited", "lanes", "gprs", "uniform_regs")

    def __init__(self, wg: int, warp_id: int, lane_base: int, nlanes: int,
                 lanes: int = 32, gprs: int = isa.MAX_GPR,
                 uniform_regs: int = 16):
        self.wg = wg
        self.warp_id = warp_id
        self.lane_base = lane_base
        self.nlanes = nlanes
        self.lanes = lanes
        self.gprs = gprs
        self.uniform_regs = uniform_regs
        # AISA v2 implements 64 GPRs; the opt-in A3.4c profile extends the
        # physical file to 128 entries and 64 lanes.  v1 64-bit words cannot
        # name R32+ (5-bit fields), so the smaller file is a strict subset.
        self.gpr = [[0] * gprs for _ in range(lanes)]
        self.pred = [(1 << lanes) - 1] * lanes  # per-lane predicate bits
        self.ur = [0] * uniform_regs
        self.mask = (1 << nlanes) - 1
        self.pc = 0
        self.done = False
        self.waiting = False
        self.vmcnt = 0
        self.mask_stack: list[_MaskEntry] = []
        self.exited = 0


class _Sim:
    def __init__(self, words: Sequence[int], *, grid: tuple[int, int, int],
                 block: tuple[int, int, int], memory: bytearray,
                 const_bank: bytearray, smem_bytes: int, max_steps: int,
                 special: dict[int, int] | None, entry: int,
                 lanes: int = 32, gprs: int = isa.MAX_GPR,
                 uniform_regs: int = 16):
        self.words = list(words)
        self.code_bytes = len(self.words) * 8
        self.grid = grid
        self.block = block
        self.memory = memory
        self.const_bank = const_bank
        self.smem_bytes = smem_bytes
        self.max_steps = max_steps
        self.special = dict(special or {})
        self.entry = entry
        self.lanes = lanes
        self.gprs = gprs
        self.uniform_regs = uniform_regs

        self.cycles = 0
        self.instructions = 0
        self.lane_instructions = 0
        self.exit_codes: dict[tuple[int, int, int], int] = {}
        self.exit_code = 0
        self.fault: Fault | None = None
        self.exports: list[tuple[int, int, int]] = []

        self.current_wg = 0
        self.current_warp = 0
        self.current_pc = 0
        self.current_word = 0

        self.shared = bytearray()
        self.warps: list[_Warp] = []
        self._arrived: set[int] = set()
        self._waiting: dict[int, int] = {}
        self.threads_per_wg = block[0] * block[1] * block[2]

    # -- top level --------------------------------------------------------
    def execute(self) -> Result:
        gx, gy, gz = self.grid
        total_wg = gx * gy * gz
        for wg in range(total_wg):
            self.current_wg = wg
            self._run_workgroup(wg)
            if self.fault is not None:
                break
        return Result(
            exit_code=self.exit_code,
            exit_codes=dict(self.exit_codes),
            cycles=self.cycles,
            instructions=self.instructions,
            lane_instructions=self.lane_instructions,
            memory=self.memory,
            fault=self.fault,
            workgroups=total_wg,
            threads=total_wg * self.threads_per_wg,
            exports=list(self.exports),
        )

    def _run_workgroup(self, wg: int) -> None:
        nthreads = self.threads_per_wg
        lanes = self.lanes
        nwarps = (nthreads + lanes - 1) // lanes
        self.warps = []
        for warp_id in range(nwarps):
            lane_base = warp_id * lanes
            nlanes = min(lanes, nthreads - lane_base)
            warp = _Warp(wg, warp_id, lane_base, nlanes, lanes=lanes,
                         gprs=self.gprs, uniform_regs=self.uniform_regs)
            warp.pc = self.entry
            self.warps.append(warp)
        self.shared = bytearray(self.smem_bytes)
        self._arrived = set()
        self._waiting = {}

        while True:
            progressed = False
            for warp in self.warps:
                if warp.done or warp.waiting:
                    continue
                self.current_warp = warp.warp_id
                self.current_pc = warp.pc
                if self.cycles >= self.max_steps:
                    self._raise_fault(
                        FaultCode.WATCHDOG_TIMEOUT,
                        f"max_steps={self.max_steps} exceeded", warp)
                    return
                try:
                    self._step(warp)
                except _Fault as exc:
                    self._raise_fault(exc.code, exc.message, warp, exc.lane)
                    return
                self.cycles += 1
                self.instructions += 1
                progressed = True
                self._release_barrier()
            if all(warp.done for warp in self.warps):
                return
            if not progressed:
                # Every live warp is waiting at a barrier that can never
                # complete (or a malformed BAR.ARRIVE schedule).
                self._raise_fault(FaultCode.BARRIER_DEADLOCK,
                                  "all warps are blocked at a barrier",
                                  self.warps[0])
                return

    def _raise_fault(self, code: FaultCode, message: str, warp: _Warp,
                     lane: int | None = None) -> None:
        self.fault = Fault(
            code=int(code), name=FAULT_NAMES[FaultCode(code)],
            message=message, workgroup=self.current_wg,
            warp=warp.warp_id, lane=lane, pc=self.current_pc,
            word=self.current_word or None,
        )

    # -- barriers ---------------------------------------------------------
    def _release_barrier(self) -> None:
        if not self._waiting:
            return
        live = {w.warp_id for w in self.warps if not w.done}
        if live and live <= self._arrived:
            for warp_id, resume_pc in self._waiting.items():
                self.warps[warp_id].pc = resume_pc
                self.warps[warp_id].waiting = False
            self._waiting.clear()
            self._arrived.clear()

    # -- instruction fetch ------------------------------------------------
    def _fetch(self, warp: _Warp) -> isa.Instruction | isa.LongInstruction:
        pc = warp.pc
        if pc < 0 or pc + 8 > self.code_bytes:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"PC 0x{pc:x} is outside the program")
        if pc & 7:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"misaligned PC 0x{pc:x}")
        word = self.words[pc // 8]
        self.current_word = word
        if isa.is_long_word(word):
            if pc & 15:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"v2-L instruction at 0x{pc:x} is not 16-byte "
                             f"aligned")
            if pc + 16 > self.code_bytes:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"v2-L instruction at 0x{pc:x} is truncated")
            hi = self.words[pc // 8 + 1]
            try:
                return isa.decode_long(word, hi)
            except ValueError as exc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION, str(exc))
        return isa.decode(word)

    def _step(self, warp: _Warp) -> None:
        inst = self._fetch(warp)
        if isinstance(inst, isa.LongInstruction):
            self._step_long(warp, inst)
            return
        pred_writer = self._is_predicate_writer(inst)
        mask = self._exec_mask(warp, inst, pred_writer)
        warp.vmcnt += 1
        self.current_pc = warp.pc
        warp.pc += 8
        exec_lanes = _popcount(mask)
        self.lane_instructions += exec_lanes

        cls, op = inst.cls, inst.op_base
        if cls == isa.CLS_ALU:
            self._exec_alu(warp, inst, mask)
        elif cls == isa.CLS_FP:
            self._exec_fp(warp, inst, mask, pred_writer)
        elif cls == isa.CLS_MEM:
            self._exec_mem(warp, inst, mask)
        elif cls == isa.CLS_CTRL:
            self._exec_ctrl(warp, inst, mask)
        elif cls == isa.CLS_MISC:
            self._exec_misc(warp, inst, mask, pred_writer)
        elif cls == isa.CLS_TEX:
            self._exec_tex(warp, inst, mask)
        elif cls == isa.CLS_MMA:
            self._exec_mma(warp, inst, mask)
        elif cls == isa.CLS_SYS:
            self._exec_sys(warp, inst, mask)
        else:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"class {cls} is not supported in AISA v1.0/v2.0")

    def _step_long(self, warp: _Warp, inst: isa.LongInstruction) -> None:
        """Decode/execute one v2-L 128-bit instruction."""
        self._check_long_reserved(warp, inst)
        mask = self._exec_mask(warp, inst, False)
        warp.vmcnt += 1
        self.current_pc = warp.pc
        warp.pc += 16
        self.lane_instructions += _popcount(mask)
        self._exec_long(warp, inst, mask)

    @staticmethod
    def _is_predicate_writer(inst: isa.Instruction) -> bool:
        op = inst.op_base
        if inst.cls == isa.CLS_ALU:
            return op in (10, 11, 12, 13, 14, 15, 28)
        if inst.cls == isa.CLS_FP:
            return op in (14, 15, 16, 17, 18, 19, 28)
        if inst.cls == isa.CLS_MISC:
            return op in (3, 4, 5, 11)  # VOTE.ALL/ANY/BALLOT, R2P
        return False

    def _exec_mask(self, warp: _Warp, inst: isa.Instruction,
                   pred_writer: bool) -> int:
        if not inst.pe or pred_writer:
            return warp.mask
        bit = 1 << inst.pred
        mask = 0
        active = warp.mask
        while active:
            lsb = active & -active
            lane = lsb.bit_length() - 1
            active ^= lsb
            if bool(warp.pred[lane] & bit) ^ inst.pi:
                mask |= lsb
        return mask

    # -- register access --------------------------------------------------
    def _read_reg(self, warp: _Warp, lane: int, index: int,
                  uniform: bool) -> int:
        if uniform:
            if index >= warp.uniform_regs:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"uniform register UR{index} does not exist", lane)
            if index == 0:
                return 0
            return warp.ur[index]
        if index >= warp.gprs:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"GPR R{index} does not exist (profile has "
                         f"R0..R{warp.gprs - 1})", lane)
        if index == 0:
            return 0
        return warp.gpr[lane][index]

    def _write_reg(self, warp: _Warp, lane: int, index: int, value: int,
                   uniform: bool = False) -> None:
        value &= MASK32
        if uniform:
            if index >= warp.uniform_regs:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"uniform register UR{index} does not exist", lane)
            if index != 0:
                warp.ur[index] = value
            return
        if index >= warp.gprs:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"GPR R{index} does not exist (profile has "
                         f"R0..R{warp.gprs - 1})", lane)
        if index == 0:
            return
        warp.gpr[lane][index] = value

    def _read_pair(self, warp: _Warp, lane: int, index: int,
                   uniform: bool) -> int:
        if index & 1:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"register pair base R{index} is not even", lane)
        if index + 1 >= warp.gprs:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"register pair R{index}:R{index + 1} is out of range",
                         lane)
        lo = self._read_reg(warp, lane, index, uniform)
        hi = self._read_reg(warp, lane, index + 1, uniform)
        return (hi << 32) | lo

    def _write_pair(self, warp: _Warp, lane: int, index: int, value: int,
                    uniform: bool = False) -> None:
        if index & 1 or index + 1 >= warp.gprs:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"invalid register pair base R{index}", lane)
        value &= MASK64
        self._write_reg(warp, lane, index, value & MASK32, uniform)
        self._write_reg(warp, lane, index + 1, value >> 32, uniform)

    def _check_alu64_pair(self, warp: _Warp, index: int, uniform: bool,
                          what: str, lane: int | None) -> None:
        """Validate an aligned 64-bit register-pair operand encoding.

        Pair bases are even.  A per-lane pair uses R0..R31 (5-bit word
        fields); a uniform pair uses UR0..UR15, so its base must be <= 14.
        """
        if index & 1:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"{what} register pair base R{index} is not even",
                         lane)
        if uniform:
            if index + 1 >= 16:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"{what} uniform pair UR{index}:UR{index + 1} "
                             f"is out of range", lane)
        elif index + 1 >= warp.gprs:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"{what} register pair R{index}:R{index + 1} is "
                         f"out of range", lane)

    def _check_alu64_scalar(self, index: int, uniform: bool, what: str,
                            lane: int | None) -> None:
        if uniform and index > 15:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"{what} uniform register UR{index} does not exist",
                         lane)

    def _get_pred(self, warp: _Warp, lane: int, pred: int) -> bool:
        return bool(warp.pred[lane] & (1 << pred))

    def _set_pred(self, warp: _Warp, lane: int, pred: int, value: bool) -> None:
        if value:
            warp.pred[lane] |= 1 << pred
        else:
            warp.pred[lane] &= ~(1 << pred)

    # -- ALU --------------------------------------------------------------
    def _exec_alu(self, warp: _Warp, inst: isa.Instruction, mask: int) -> None:
        op = inst.op_base
        imm = inst.imm_form
        first = next(_lanes(mask), None)
        if op == 31:  # NOP.ALU
            return
        if op in (25, 26, 27, 28):
            # The v1 64-bit ALU words have no immediate form, no uniform
            # destination, and aligned even source/destination pairs.
            if imm:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "64-bit ALU op does not have an immediate form",
                             first)
            if inst.rd_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "64-bit ALU destination must be a GPR pair", first)
            if op == 25:
                self._check_alu64_pair(warp, inst.rd, False, "IMAD.WIDE rd",
                                       first)
                self._check_alu64_pair(warp, inst.rc, False, "IMAD.WIDE rc",
                                       first)
                self._check_alu64_scalar(inst.ra, inst.ra_uni, "IMAD.WIDE ra",
                                         first)
                self._check_alu64_scalar(inst.rb, inst.rb_uni, "IMAD.WIDE rb",
                                         first)
            else:
                if op != 28:
                    self._check_alu64_pair(warp, inst.rd, False,
                                           f"ALU64 rd", first)
                self._check_alu64_pair(warp, inst.ra, inst.ra_uni,
                                       "ALU64 ra", first)
                self._check_alu64_pair(warp, inst.rb, inst.rb_uni,
                                       "ALU64 rb", first)
        if op in (10, 11, 12, 13, 14, 15, 28):
            for lane in _lanes(mask):
                if op == 28:
                    a = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                    b = self._read_pair(warp, lane, inst.rb, inst.rb_uni)
                    result = a == b
                    if inst.rd >= 8:
                        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                     "predicate destination P0..P7 only",
                                     lane)
                else:
                    a = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                    b = (inst.simm18 & MASK32 if imm
                         else self._read_reg(warp, lane, inst.rb, inst.rb_uni))
                    result = _alu_compare(op, a, b, inst.typ)
                self._set_pred(warp, lane, inst.rd, result)
            return

        for lane in _lanes(mask):
            a = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
            b = (inst.simm18 & MASK32 if imm
                 else self._read_reg(warp, lane, inst.rb, inst.rb_uni))
            c = self._read_reg(warp, lane, inst.rc, False)
            if op == 25:  # IMAD.WIDE
                rc_pair = self._read_pair(warp, lane, inst.rc, False)
                product = (isa.sign_extend(a, 32) *
                           isa.sign_extend(b, 32) + rc_pair) & MASK64
                self._write_pair(warp, lane, inst.rd, product)
                continue
            if op in (26, 27):  # IADD64 / ISUB64
                ra_pair = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                rb_pair = self._read_pair(warp, lane, inst.rb, inst.rb_uni)
                value = (ra_pair + rb_pair) if op == 26 else (ra_pair - rb_pair)
                self._write_pair(warp, lane, inst.rd, value)
                continue
            value = _alu_binary(op, a, b, c, inst.typ, inst.imm18)
            self._write_reg(warp, lane, inst.rd, value)

    # -- FP ---------------------------------------------------------------
    def _fp_source(self, warp: _Warp, lane: int, inst: isa.Instruction,
                   role: str) -> int:
        uniform = bool(getattr(inst, role + "_uni", False))
        bits = self._read_reg(warp, lane, getattr(inst, role), uniform)
        if role == "ra":
            if inst.abs_a:
                bits &= 0x7FFFFFFF
            if inst.neg_a:
                bits ^= 0x80000000
        elif role == "rb":
            if inst.abs_b:
                bits &= 0x7FFFFFFF
            if inst.neg_b:
                bits ^= 0x80000000
        return bits

    def _exec_fp(self, warp: _Warp, inst: isa.Instruction, mask: int,
                 pred_writer: bool) -> None:
        op = inst.op_base
        if op in (14, 15, 16, 17, 18, 19):  # FSETP ordered (NE unordered)
            for lane in _lanes(mask):
                a = _f32(self._fp_source(warp, lane, inst, "ra"))
                b = _f32(self._fp_source(warp, lane, inst, "rb"))
                self._set_pred(warp, lane, inst.rd, _fsetp(op, a, b))
            return
        if op == 28:  # FCHK -> P7
            for lane in _lanes(mask):
                a = _f32(self._fp_source(warp, lane, inst, "ra"))
                self._set_pred(warp, lane, 7,
                               not (math.isnan(a) or math.isinf(a)))
            return
        if op == 22:  # FSEL uses the pred field as selector
            for lane in _lanes(mask):
                sel = self._get_pred(warp, lane, inst.pred)
                value = (self._fp_source(warp, lane, inst, "ra") if sel
                         else self._fp_source(warp, lane, inst, "rb"))
                self._write_reg(warp, lane, inst.rd, value)
            return

        for lane in _lanes(mask):
            a_bits = self._fp_source(warp, lane, inst, "ra")
            b_bits = self._fp_source(warp, lane, inst, "rb")
            c_bits = self._read_reg(warp, lane, inst.rc, False)
            a, b, c = _f32(a_bits), _f32(b_bits), _f32(c_bits)
            result_bits: int | None = None
            pair_result: int | None = None

            if op == 0:
                result_bits = _f32_bits(a + b)
            elif op == 1:
                result_bits = _f32_bits(a - b)
            elif op == 2:
                result_bits = _f32_bits(a * b)
            elif op == 3:
                try:
                    fused = math.fma(a, b, c)  # Python 3.13+
                except (AttributeError, ValueError):
                    fused = a * b + c
                result_bits = _f32_bits(fused)
            elif op == 4:
                result_bits = _fmin_bits(a_bits, b_bits)
            elif op == 5:
                result_bits = _fmax_bits(a_bits, b_bits)
            elif op == 6:
                result_bits = _f32_bits(_fdiv(a, b))
            elif op == 7:
                result_bits = _f32_bits(_fsqrt(a))
            elif op == 8:
                result_bits = _f2int(a, True, 32) & MASK32
            elif op == 9:
                result_bits = _f2int(a, False, 32) & MASK32
            elif op == 10:
                result_bits = _f32_bits(float(isa.sign_extend(a_bits, 32)))
            elif op == 11:
                result_bits = _f32_bits(float(a_bits))
            elif op == 12:
                result_bits = _f32_to_narrow_bits(a_bits, _FMT_F16) & 0xFFFF
            elif op == 13:
                result_bits = _narrow_to_f32_bits(a_bits & 0xFFFF, _FMT_F16)
            elif op == 20:
                result_bits = _f32_bits(_fdiv(1.0, a))
            elif op == 21:
                result_bits = _f32_bits(_fdiv(1.0, _fsqrt(a)))
            elif op == 23:
                result_bits = a_bits & 0x7FFFFFFF
            elif op == 24:
                result_bits = (a_bits ^ 0x80000000) & MASK32
            elif op == 25:
                result_bits = _f32_to_narrow_bits(a_bits, _FMT_BF16) & 0xFFFF
            elif op == 26:
                pair_result = _f2int(a, True, 64) & MASK64
            elif op == 27:
                pair_result = _f32_bits(
                    float(isa.sign_extend(self._read_pair(
                        warp, lane, inst.ra, inst.ra_uni), 64)))
            elif op == 29:
                result_bits = _flo(a_bits)
            elif op == 30 or op == 31:
                ha = _f32(_narrow_to_f32_bits(a_bits & 0xFFFF, _FMT_F16))
                hb = _f32(_narrow_to_f32_bits(b_bits & 0xFFFF, _FMT_F16))
                if inst.abs_a:
                    ha = abs(ha)
                if inst.neg_a:
                    ha = -ha
                if inst.abs_b:
                    hb = abs(hb)
                if inst.neg_b:
                    hb = -hb
                half = ha + hb if op == 30 else ha * hb
                result_bits = _f32_to_narrow_bits(_f32_bits(half), _FMT_F16) \
                    & 0xFFFF
            else:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"FP opcode {op} is reserved", lane)

            if pair_result is not None:
                self._write_pair(warp, lane, inst.rd, pair_result)
                continue
            assert result_bits is not None
            if inst.sat and op in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 13, 20,
                                   21, 23, 24, 27, 29):
                result_bits = _sat_f32_bits(result_bits)
            self._write_reg(warp, lane, inst.rd, result_bits)

    # -- memory -----------------------------------------------------------
    def _global_address(self, warp: _Warp, lane: int, inst: isa.Instruction,
                        use_offset: bool = True) -> int:
        if inst.ra & 1 or inst.ra > 30 or (inst.ra_uni and inst.ra > 14):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"global base R{inst.ra} is not an aligned pair", lane)
        base = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
        offset = inst.simm18 if use_offset else 0
        return (base + offset) & MASK64

    def _check_bounds(self, addr: int, size: int, limit: int,
                      what: str, lane: int) -> None:
        if addr % size:
            raise _Fault(FaultCode.MISALIGNED_ACCESS,
                         f"{what} of {size} bytes at 0x{addr:x} is misaligned",
                         lane)
        if addr < 0 or addr + size > limit:
            raise _Fault(FaultCode.PAGE_FAULT,
                         f"{what} at 0x{addr:x} is outside memory "
                         f"(limit 0x{limit:x})", lane)

    def _load_bytes(self, target: bytearray | memoryview, addr: int, size: int,
                    signed: bool) -> int:
        raw = int.from_bytes(bytes(target[addr:addr + size]), "little")
        if signed and size < 8:
            return isa.sign_extend(raw, size * 8) & MASK32
        if size < 8:
            return raw & MASK32
        return raw & MASK64

    def _store_bytes(self, target: bytearray, addr: int, size: int,
                     value: int) -> None:
        target[addr:addr + size] = (value & ((1 << (size * 8)) - 1)).to_bytes(
            size, "little")

    @staticmethod
    def _mem_type(typ: int) -> tuple[int, bool]:
        table = {
            isa.TYP_U8: (1, False), isa.TYP_S8: (1, True),
            isa.TYP_U16: (2, False), isa.TYP_S16: (2, True),
            isa.TYP_U32: (4, False), isa.TYP_S32: (4, True),
            isa.TYP_U64: (8, False), isa.TYP_128: (16, False),
        }
        return table[typ]

    @staticmethod
    def _quad_window_ok(inst: isa.Instruction, index: int,
                        uniform: bool) -> bool:
        """Even base + four contiguous GPR/UR words (docs/01 §6)."""
        if index & 1:
            return False
        if uniform:
            return index <= 12      # UR0..UR15 -> four-word windows end <= UR12
        return index <= 28          # R0..R31 -> four-word windows end <= R28

    def _check_wide_mem_operands(self, inst: isa.Instruction, size: int,
                                 is_store: bool, lane: int | None) -> None:
        """Validate 64/128-bit load/store register windows (docs/01 §6).

        Wide accesses use an aligned even GPR pair (64-bit) or an aligned even
        four-register GPR/UR window (128-bit).  A 128-bit load destination must
        be a per-lane GPR window; a 128-bit store may read a GPR window or a
        uniform UR window.  This runs before any address translation or
        lane-side effect so a malformed instruction faults deterministically
        with ILLEGAL_INSTRUCTION.
        """
        if size == 8:
            if is_store:
                if inst.rb & 1 or inst.rb > 30 or \
                        (inst.rb_uni and inst.rb > 14):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"64-bit store source R{inst.rb} is not an "
                                 f"aligned pair", lane)
            else:
                if inst.rd_uni or inst.rd & 1 or inst.rd > 30:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"64-bit load destination R{inst.rd} is not "
                                 f"an aligned GPR pair", lane)
        elif size == 16:
            if is_store:
                if not self._quad_window_ok(inst, inst.rb, inst.rb_uni):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"128-bit store source R{inst.rb} is not an "
                                 f"aligned even four-register GPR/UR window",
                                 lane)
            else:
                if inst.rd_uni or not self._quad_window_ok(inst, inst.rd,
                                                           False):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"128-bit load destination R{inst.rd} is not "
                                 f"an aligned even four-register GPR window",
                                 lane)

    def _check_atomic64_operands(self, inst: isa.Instruction, op: int,
                                 selector: int, lane: int | None) -> None:
        """Validate the 64-bit atomic forms (docs/01 §6).

        All eight selectors are defined for global ATOM/RED and shared ATOMS.
        The `.S64` signed modifier is encoded in the memory `sat` bit and is
        valid only for signed MIN/MAX, matching the 64-bit ALU contract.
        """
        if inst.sat and selector not in (1, 2):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "64-bit atomic .S64/.SAT modifier is defined only "
                         "for MIN/MAX", lane)
        if selector < 0 or selector > 7:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"unknown 64-bit atomic selector {selector}", lane)
        if op in (11, 12):  # ATOM/ATOMS return an aligned GPR pair
            if inst.rd_uni or inst.rd & 1 or inst.rd > 30:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"64-bit atomic destination R{inst.rd} is not an "
                             f"aligned GPR pair", lane)
        if inst.rb & 1 or inst.rb > 30 or (inst.rb_uni and inst.rb > 14):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"64-bit atomic operand R{inst.rb} is not an aligned "
                         f"pair", lane)
        if selector == 7 and (inst.rc & 1 or inst.rc > 30):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"64-bit CAS compare R{inst.rc} is not an aligned "
                         f"pair", lane)

    def _exec_mem(self, warp: _Warp, inst: isa.Instruction, mask: int) -> None:
        op = inst.op_base
        size, signed = self._mem_type(inst.typ)

        # G2.10 bounds the 128-bit vector contract to global LDG/STG/LD/ST
        # (natural 16-byte alignment, four contiguous words).  Shared/constant
        # 128-bit accesses, async copies and atomics are unsupported and fault
        # loudly (16-byte atomics below have their own diagnostic).
        if size == 16 and op not in (0, 1, 2, 3, 10, 11, 12):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "128-bit memory is supported only for global "
                         "LDG/STG/LD/ST loads and stores", None)

        if op in (0, 2):  # global loads
            self._check_wide_mem_operands(inst, size, False, None)
            # Validate the whole warp before any register file write: the RTL
            # rejects a misaligned lane at decode before issuing a request.
            addrs = []
            for lane in _lanes(mask):
                addr = self._global_address(warp, lane, inst)
                self._check_bounds(addr, size, len(self.memory), "load", lane)
                addrs.append((lane, addr))
            for lane, addr in addrs:
                self._load_to_regs(warp, lane, inst, self.memory, addr, size,
                                   signed)
            return
        if op in (1, 3):  # global stores
            self._check_wide_mem_operands(inst, size, True, None)
            addrs = []
            for lane in _lanes(mask):
                addr = self._global_address(warp, lane, inst)
                self._check_bounds(addr, size, len(self.memory), "store", lane)
                addrs.append((lane, addr))
            for lane, addr in addrs:
                self._store_from_regs(warp, lane, inst, self.memory, addr, size)
            return
        if op in (4, 18):  # LDS / LDS.64
            self._check_wide_mem_operands(inst, size, False, None)
            addrs = []
            for lane in _lanes(mask):
                addr = self._shared_address(warp, lane, inst)
                self._check_bounds(addr, size, len(self.shared), "shared load",
                                   lane)
                addrs.append((lane, addr))
            for lane, addr in addrs:
                self._load_to_regs(warp, lane, inst, self.shared, addr, size,
                                   signed)
            return
        if op in (5, 19):  # STS / STS.64
            self._check_wide_mem_operands(inst, size, True, None)
            addrs = []
            for lane in _lanes(mask):
                addr = self._shared_address(warp, lane, inst)
                self._check_bounds(addr, size, len(self.shared), "shared store",
                                   lane)
                addrs.append((lane, addr))
            for lane, addr in addrs:
                self._store_from_regs(warp, lane, inst, self.shared, addr, size)
            return
        if op == 6:  # LDC
            self._check_wide_mem_operands(inst, size, False, None)
            for lane in _lanes(mask):
                addr = inst.imm18
                self._check_bounds(addr, size, len(self.const_bank),
                                   "constant load", lane)
                self._load_to_regs(warp, lane, inst, self.const_bank, addr, size,
                                   signed)
            return
        if op == 8:  # PREFETCH
            return
        if op == 9:  # CCTL
            return
        if op in (10, 11):  # RED / ATOM (device scope)
            selector = inst.imm18 & 7
            if size == 16:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "16-byte atomics are not implemented")
            if inst.imm18 >> 3:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "ATOM/RED immediate byte offset must be zero")
            first = next(_lanes(mask), None)
            if size == 8:
                self._check_atomic64_operands(inst, op, selector, first)
            addrs = []
            for lane in _lanes(mask):
                addr = self._global_address(warp, lane, inst, use_offset=False)
                self._check_bounds(addr, size, len(self.memory), "atomic", lane)
                addrs.append((lane, addr))
            for lane, addr in addrs:
                old = self._atomic(warp, lane, inst, self.memory, addr, size,
                                   selector)
                if op == 11:
                    self._write_atomic_result(warp, lane, inst, old, size)
            return
        if op == 12:  # ATOMS (shared)
            selector = inst.imm18 & 7
            if size == 16:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "16-byte atomics are not implemented")
            if inst.imm18 >> 3:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "ATOMS immediate byte offset must be zero")
            first = next(_lanes(mask), None)
            if size == 8:
                self._check_atomic64_operands(inst, op, selector, first)
            addrs = []
            for lane in _lanes(mask):
                addr = self._shared_address(warp, lane, inst, use_offset=False)
                self._check_bounds(addr, size, len(self.shared), "shared atomic",
                                   lane)
                addrs.append((lane, addr))
            for lane, addr in addrs:
                old = self._atomic(warp, lane, inst, self.shared, addr, size,
                                   selector)
                self._write_atomic_result(warp, lane, inst, old, size)
            return

        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"MEM opcode {op} is not supported by this simulator")

    def _shared_address(self, warp: _Warp, lane: int, inst: isa.Instruction,
                        use_offset: bool = True) -> int:
        base = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
        offset = inst.simm18 if use_offset else 0
        return (base + offset) & MASK32

    def _load_to_regs(self, warp: _Warp, lane: int, inst: isa.Instruction,
                      target: bytearray, addr: int, size: int,
                      signed: bool) -> None:
        if size == 16:
            if inst.rd + 3 > 31:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "128-bit load destination is out of range", lane)
            raw = int.from_bytes(bytes(target[addr:addr + 16]), "little")
            for i in range(4):
                self._write_reg(warp, lane, inst.rd + i,
                                (raw >> (32 * i)) & MASK32)
            return
        if size == 8:
            raw = self._load_bytes(target, addr, 8, signed=False)
            self._write_pair(warp, lane, inst.rd, raw)
            return
        raw = self._load_bytes(target, addr, size, signed)
        self._write_reg(warp, lane, inst.rd, raw, inst.rd_uni)

    def _store_from_regs(self, warp: _Warp, lane: int, inst: isa.Instruction,
                         target: bytearray, addr: int, size: int) -> None:
        if size == 16:
            if not self._quad_window_ok(inst, inst.rb, inst.rb_uni):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "128-bit store source is not an aligned even "
                             "four-register GPR/UR window", lane)
            raw = 0
            for i in range(4):
                raw |= self._read_reg(warp, lane, inst.rb + i,
                                      inst.rb_uni) << (32 * i)
        elif size == 8:
            raw = self._read_pair(warp, lane, inst.rb, inst.rb_uni)
        else:
            raw = self._read_reg(warp, lane, inst.rb, inst.rb_uni)
        self._store_bytes(target, addr, size, raw)

    def _atomic(self, warp: _Warp, lane: int, inst: isa.Instruction,
                target: bytearray, addr: int, size: int,
                selector: int) -> int:
        mask = (1 << (size * 8)) - 1
        old = int.from_bytes(bytes(target[addr:addr + size]), "little")
        if size == 8:
            operand = self._read_pair(warp, lane, inst.rb, inst.rb_uni)
            compare = self._read_pair(warp, lane, inst.rc, False)
        else:
            operand = self._read_reg(warp, lane, inst.rb, inst.rb_uni) & mask
            compare = self._read_reg(warp, lane, inst.rc, False) & mask

        if selector == 0:  # ADD
            new = (old + operand) & mask
        elif selector in (1, 2):  # MIN / MAX
            signed = inst.typ in (isa.TYP_S8, isa.TYP_S16, isa.TYP_S32) or \
                (size == 8 and inst.sat)
            a = isa.sign_extend(old, size * 8) if signed else old
            b = isa.sign_extend(operand, size * 8) if signed else operand
            chosen = min(a, b) if selector == 1 else max(a, b)
            new = chosen & mask
        elif selector == 3:
            new = old & operand
        elif selector == 4:
            new = old | operand
        elif selector == 5:
            new = old ^ operand
        elif selector == 6:  # EXCH
            new = operand
        elif selector == 7:  # CAS
            new = operand if old == compare else old
        else:  # pragma: no cover - selector is 3 bits
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"unknown atomic selector {selector}", lane)
        self._store_bytes(target, addr, size, new)
        return old

    def _write_atomic_result(self, warp: _Warp, lane: int,
                             inst: isa.Instruction, old: int,
                             size: int) -> None:
        if size == 8:
            self._write_pair(warp, lane, inst.rd, old)
        else:
            self._write_reg(warp, lane, inst.rd, old & MASK32)

    # -- control ----------------------------------------------------------
    def _exec_ctrl(self, warp: _Warp, inst: isa.Instruction, mask: int) -> None:
        op = inst.op_base
        if op in (0, 1, 2):  # BRA / BRA.P / JMP
            if op == 2:
                target = inst.imm18 * 8
            else:
                target = self.current_pc + 8 + inst.simm18 * 8
            if mask == 0:
                return
            if mask == warp.mask:
                self._jump_to(warp, target)
                return
            # Non-uniform predicate: v2 divergence.  The taken lanes jump;
            # the fall-through mask is saved against the innermost region and
            # resumed when the current path reaches the region's BSYNC.
            if op == 2:
                raise _Fault(FaultCode.DIVERGENT_BRANCH,
                             "JMP target is only defined for a convergent warp")
            if not warp.mask_stack:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "divergent branch without an enclosing BSSY region")
            entry = warp.mask_stack[-1]
            entry.pending.append((warp.mask & ~mask, warp.pc))
            warp.mask = mask
            self._jump_to(warp, target)
            return
        if op == 3:  # EXIT
            for lane in _lanes(mask):
                code = self._read_reg(warp, lane, inst.rd, False)
                if code:
                    self.exit_codes[(self.current_wg, warp.warp_id, lane)] = code
                    if self.exit_code == 0:
                        self.exit_code = code
            warp.mask &= ~mask
            warp.exited |= mask
            if warp.mask == 0:
                self._path_done(warp)
            return
        if op == 4:  # BAR.SYNC
            if any(e.pending or e.wait_mask for e in warp.mask_stack):
                raise _Fault(FaultCode.BARRIER_DEADLOCK,
                             "BAR.SYNC reached by a divergent warp; "
                             "reconverge at BSYNC first")
            self._arrived.add(warp.warp_id)
            self._waiting[warp.warp_id] = warp.pc
            warp.waiting = True
            return
        if op == 5:  # BAR.ARRIVE
            self._arrived.add(warp.warp_id)
            return
        if op == 6:  # MEMBAR
            # v2 order/scope encoding (docs/16-aisa-v2.md §7.3): imm18[2:0]
            # is the scope and imm18[4:3] the order; everything above is
            # reserved.  The reference model is sequentially consistent, so a
            # legal fence orders nothing extra (docs/16 §5.4).
            if (inst.imm18 >> 5) or inst.typ or inst.sat or inst.abs_a \
                    or inst.neg_a or inst.abs_b or inst.neg_b:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "MEMBAR reserved field is non-zero", None)
            if (inst.imm18 & 7) > isa.SCOPE_SYS:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"MEMBAR scope {inst.imm18 & 7} is not CTA/GPU/SYS",
                             None)
            return
        if op == 7:  # TRAP
            raise _Fault(FaultCode.TRAP, "TRAP instruction executed")
        if op == 8:  # YIELD
            return
        if op == 9:  # KILL
            warp.mask &= ~mask
            warp.exited |= mask
            if warp.mask == 0:
                self._path_done(warp)
            return
        if op == 10:  # BSSY: push a reconvergence region
            if inst.pe:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "BSSY must be executed by the whole warp")
            if len(warp.mask_stack) >= MAX_MASK_STACK_DEPTH:
                raise _Fault(
                    FaultCode.ILLEGAL_INSTRUCTION,
                    f"mask-stack overflow: depth {MAX_MASK_STACK_DEPTH} "
                    f"exceeded at BSSY")
            target = self.current_pc + 8 + inst.simm18 * 8
            self._check_region_target(target)
            warp.mask_stack.append(_MaskEntry(target, warp.mask))
            return
        if op == 11:  # BSYNC: arrive at the innermost region's target
            if inst.pe:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "BSYNC must be executed by the whole warp")
            if not warp.mask_stack:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "mask-stack underflow: BSYNC without a BSSY")
            entry = warp.mask_stack[-1]
            if entry.reconv_pc != self.current_pc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"BSYNC at 0x{self.current_pc:x} does not match "
                             f"the innermost region's target "
                             f"0x{entry.reconv_pc:x}")
            self._add_waiters(warp, warp.mask)
            warp.mask = 0
            self._path_done(warp)
            return
        if op == 12:  # BREAK (breakpoint trap)
            raise _Fault(FaultCode.TRAP, "BREAK instruction executed")
        if op == 13:  # NOP
            return
        if op == 14:  # JMP.IND
            if mask not in (0, warp.mask):
                raise _Fault(FaultCode.DIVERGENT_BRANCH,
                             "JMP.IND predicate is not warp-uniform")
            if mask == 0:
                return
            targets = {self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                       for lane in _lanes(mask)}
            if len(targets) != 1:
                raise _Fault(FaultCode.DIVERGENT_BRANCH,
                             "JMP.IND target is not warp-uniform")
            self._jump_to(warp, targets.pop())
            return
        if op == 16:  # PBREAK: guard lanes leave the innermost region
            if not warp.mask_stack:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "PBREAK outside a BSSY/BSYNC region")
            breakers = mask
            if breakers == 0:
                return
            self._add_waiters(warp, breakers)
            warp.mask &= ~breakers
            if warp.mask == 0:
                self._path_done(warp)
            return
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"CTRL opcode {op} is not supported by this simulator")

    # -- AISA v2 mask stack ----------------------------------------------
    def _check_region_target(self, target: int) -> None:
        if target < 0 or target + 8 > self.code_bytes:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"BSSY target 0x{target:x} is outside the program")
        if target & 7:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"BSSY target 0x{target:x} is not 8-byte aligned")
        tinst = isa.decode(self.words[target // 8])
        if tinst.cls != isa.CLS_CTRL or tinst.op_base != 11:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"BSSY target 0x{target:x} is not a BSYNC instruction")

    def _add_waiters(self, warp: _Warp, lanes: int) -> None:
        entry = warp.mask_stack[-1]
        if entry.wait_mask & lanes:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "a lane reached the region boundary more than once",
                         next(_lanes(lanes), None))
        entry.wait_mask |= lanes

    def _path_done(self, warp: _Warp) -> None:
        """Resume the next path of the innermost region, or reconverge.

        Called when the current path reaches its BSYNC, breaks out of the
        region, or loses its last active lane to ``EXIT``/``KILL``.
        """
        while True:
            if not warp.mask_stack:
                warp.mask = 0
                warp.done = True
                return
            entry = warp.mask_stack[-1]
            while entry.pending:
                cont_mask, cont_pc = entry.pending.pop()
                cont_mask &= ~warp.exited
                if cont_mask:
                    warp.mask = cont_mask
                    warp.pc = cont_pc
                    return
            reconv = entry.saved_mask & ~warp.exited
            if reconv & ~entry.wait_mask:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "unbalanced mask stack: lanes of the region "
                             "never reached its BSYNC")
            warp.mask_stack.pop()
            warp.mask = reconv
            if reconv:
                target = entry.reconv_pc + 8
                if target < 0 or target + 8 > self.code_bytes:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"reconvergence target 0x{target:x} is "
                                 f"outside the program")
                warp.pc = target
                return
            # All reconverged lanes exited: the path ends here; keep unwinding
            # the enclosing region.

    def _jump_to(self, warp: _Warp, target: int) -> None:
        if target < 0 or target + 8 > self.code_bytes:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"branch target 0x{target:x} is outside the program")
        if target & 7:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"branch target 0x{target:x} is not 8-byte aligned")
        warp.pc = target

    # -- AISA v2 subgroup/warp ops (docs/16 §4.5) -------------------------
    def _require_convergent(self, warp: _Warp, mnemonic: str) -> None:
        """Fault unless every live path of the warp is at the same PC."""
        for entry in warp.mask_stack:
            if entry.pending or entry.wait_mask:
                raise _Fault(
                    FaultCode.ILLEGAL_INSTRUCTION,
                    f"{mnemonic} requires convergent execution; the warp is "
                    f"diverged (reconverge at BSYNC first)",
                    next(_lanes(warp.mask), None))

    @staticmethod
    def _check_subgroup_reserved(inst: isa.Instruction,
                                 mnemonic: str) -> None:
        if inst.op & isa.OP_IMM_FORM:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"{mnemonic} has no immediate form "
                         f"(opcode bit 5 is reserved)")
        if inst.pe:
            raise _Fault(
                FaultCode.ILLEGAL_INSTRUCTION,
                f"{mnemonic} is warp-wide and cannot be predicated")
        if (inst.sat or inst.typ or inst.abs_a or inst.neg_a
                or inst.abs_b or inst.neg_b):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"{mnemonic} reserved field is non-zero")

    # -- misc -------------------------------------------------------------
    def _exec_misc(self, warp: _Warp, inst: isa.Instruction, mask: int,
                   pred_writer: bool) -> None:
        op = inst.op_base
        if op == 0:  # MOV
            if inst.rd_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "MOV with a uniform destination is illegal; use MOV.U")
            for lane in _lanes(mask):
                value = (inst.imm18 if inst.imm_form
                         else self._read_reg(warp, lane, inst.ra, inst.ra_uni))
                self._write_reg(warp, lane, inst.rd, value)
            return
        if op == 1:  # S2R
            for lane in _lanes(mask):
                value = self._special(warp, lane, inst.imm18)
                self._write_reg(warp, lane, inst.rd, value)
            return
        if op == 2:  # S2UR
            value = self._special(warp, 0, inst.imm18)
            self._write_reg(warp, 0, inst.rd, value, uniform=True)
            return
        if op in (3, 4, 5):  # VOTE.ALL / ANY / BALLOT
            values = 0
            for lane in _lanes(warp.mask):
                if self._get_pred(warp, lane, inst.pred):
                    values |= 1 << lane
            if op == 3:
                result = values == warp.mask
                for lane in _lanes(warp.mask):
                    self._set_pred(warp, lane, inst.rd, result)
            elif op == 4:
                result = values != 0
                for lane in _lanes(warp.mask):
                    self._set_pred(warp, lane, inst.rd, result)
            else:
                for lane in _lanes(warp.mask):
                    self._write_reg(warp, lane, inst.rd, values)
            return
        if op in (6, 7, 8, 9):  # SHFL.IDX/UP/DOWN/XOR
            for lane in _lanes(mask):
                own = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                lane_mask = warp.lanes - 1
                amount = ((inst.simm18 & lane_mask) if inst.imm_form
                          else (self._read_reg(warp, lane, inst.rb,
                                               inst.rb_uni) & lane_mask))
                if op == 6:
                    src = amount
                elif op == 7:
                    src = lane - amount
                elif op == 8:
                    src = lane + amount
                else:
                    src = lane ^ amount
                if 0 <= src < warp.lanes and ((warp.mask >> src) & 1):
                    value = self._read_reg(warp, src, inst.ra, inst.ra_uni)
                else:
                    value = own
                self._write_reg(warp, lane, inst.rd, value)
            return
        if op == 10:  # PRMT
            for lane in _lanes(mask):
                a = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                b = self._read_reg(warp, lane, inst.rb, inst.rb_uni)
                c = self._read_reg(warp, lane, inst.rc, False)
                source = bytes([a & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF,
                                (a >> 24) & 0xFF, b & 0xFF, (b >> 8) & 0xFF,
                                (b >> 16) & 0xFF, (b >> 24) & 0xFF])
                out = 0
                for i in range(4):
                    selector = (c >> (4 * i)) & 0xF
                    byte = source[selector & 7]
                    if selector & 8:
                        byte = 0xFF if byte & 0x80 else 0x00
                    out |= byte << (8 * i)
                self._write_reg(warp, lane, inst.rd, out)
            return
        if op == 11:  # R2P
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni) & 1
                self._set_pred(warp, lane, inst.rd, bool(value))
            return
        if op == 12:  # P2R
            for lane in _lanes(mask):
                value = 1 if self._get_pred(warp, lane, inst.pred) else 0
                self._write_reg(warp, lane, inst.rd, value)
            return
        if op == 13:  # CS2R
            if inst.imm18 == 0:
                value = 0
            elif inst.imm18 == 1:
                value = self.cycles & MASK32
            else:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"CS2R selector {inst.imm18} is reserved")
            for lane in _lanes(mask):
                self._write_reg(warp, lane, inst.rd, value)
            return
        if op == 14:  # MOV.U
            value = inst.imm18 if inst.imm_form else self._read_reg(
                warp, 0, inst.ra, inst.ra_uni)
            self._write_reg(warp, 0, inst.rd, value, uniform=True)
            return
        if op == 15:  # S2R.64
            if inst.rd & 1:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "S2R.64 destination must be an even register pair")
            for lane in _lanes(mask):
                if inst.imm18 in (14, 15):
                    value = self._clock64()
                else:
                    value = (self._special(warp, lane, inst.imm18) |
                             (self._special(warp, lane, inst.imm18 + 1) << 32))
                self._write_pair(warp, lane, inst.rd, value)
            return
        if op == 18:  # BALLOT.SYNC
            self._check_subgroup_reserved(inst, "BALLOT.SYNC")
            if inst.rd_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "BALLOT.SYNC destination must be a GPR")
            if inst.imm18:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "BALLOT.SYNC reserved imm18 field is non-zero")
            self._require_convergent(warp, "BALLOT.SYNC")
            ballot = 0
            for lane in _lanes(mask):
                if self._get_pred(warp, lane, inst.pred):
                    ballot |= 1 << lane
            for lane in _lanes(mask):
                self._write_reg(warp, lane, inst.rd, ballot)
            return
        if op == 19:  # MATCH.ANY
            self._check_subgroup_reserved(inst, "MATCH.ANY")
            if inst.rd_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "MATCH.ANY destination must be a GPR")
            if inst.imm18:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "MATCH.ANY reserved imm18 field is non-zero")
            values = {
                lane: self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                for lane in _lanes(mask)
            }
            groups: dict[int, int] = {}
            for lane, value in values.items():
                groups[value] = groups.get(value, 0) | (1 << lane)
            for lane, value in values.items():
                self._write_reg(warp, lane, inst.rd, groups[value])
            return
        if op == 22:  # REDUX.<selector>
            self._check_subgroup_reserved(inst, "REDUX")
            if not inst.rd_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "REDUX destination must be a uniform register")
            selector = inst.imm18 & 7
            if inst.imm18 >> 3:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "REDUX reserved imm18 field is non-zero")
            if selector >= len(isa.REDUX_SELECTOR_NAMES):
                raise _Fault(
                    FaultCode.ILLEGAL_INSTRUCTION,
                    f"REDUX selector {selector} is not defined")
            values = [self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                      for lane in _lanes(mask)]
            if not values:
                result = 0
            elif selector == isa.REDUX_ADD:
                result = sum(values) & MASK32
            elif selector == isa.REDUX_MIN:
                result = min(isa.sign_extend(v, 32) for v in values) & MASK32
            elif selector == isa.REDUX_MAX:
                result = max(isa.sign_extend(v, 32) for v in values) & MASK32
            elif selector == isa.REDUX_AND:
                result = MASK32
                for value in values:
                    result &= value
            elif selector == isa.REDUX_OR:
                result = 0
                for value in values:
                    result |= value
            else:  # REDUX_XOR
                result = 0
                for value in values:
                    result ^= value
            self._write_reg(warp, 0, inst.rd, result, uniform=True)
            return
        if op == 17:  # FLO (MISC alias)
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd, _flo(value))
            return
        if 23 <= op <= 31:
            # A3.2 bounded scalar/uniform datapath and export bus.
            first = next(_lanes(mask), None)
            common_bad = (inst.pe or inst.pi or inst.pred or inst.sat
                          or inst.typ or inst.abs_a or inst.neg_a
                          or inst.abs_b or inst.neg_b or inst.rc)
            if op == 31:  # UEXP
                bad = (common_bad or (inst.op & isa.OP_IMM_FORM)
                       or not inst.ra_uni or inst.ra > 15
                       or inst.rd or inst.rd_uni or inst.rb or inst.rb_uni
                       or inst.imm18 > 0xFFFF)
                if bad:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "UEXP malformed uniform export", first)
                value = 0 if inst.ra == 0 else warp.ur[inst.ra]
                self.exports.append((warp.warp_id, inst.imm18, value))
                return
            bad = (common_bad or not inst.rd_uni or inst.rd > 15
                   or not inst.ra_uni or inst.ra > 15)
            if inst.imm_form:
                if inst.rb or inst.rb_uni:
                    bad = True
            elif not inst.rb_uni or inst.rb > 15:
                bad = True
            if bad:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"{isa.SCALAR_MISC_OPS_BY_OP[op]} malformed "
                             "uniform operand", first)
            a = 0 if inst.ra == 0 else warp.ur[inst.ra]
            if inst.imm_form:
                b = isa.sign_extend(inst.imm18, 18) & MASK32
            else:
                b = 0 if inst.rb == 0 else warp.ur[inst.rb]
            if op == 23:
                result = (a + b) & MASK32
            elif op == 24:
                result = (a - b) & MASK32
            elif op == 25:
                result = a & b
            elif op == 26:
                result = a | b
            elif op == 27:
                result = a ^ b
            elif op == 28:
                result = (a << (b & 31)) & MASK32
            elif op == 29:
                result = (a & MASK32) >> (b & 31)
            else:
                result = (isa.sign_extend(a, 32) >> (b & 31)) & MASK32
            if inst.rd != 0:
                warp.ur[inst.rd] = result
            return
        if op in (16, 20, 21):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"MISC opcode {op} is reserved/unsupported")
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"MISC opcode {op} is not implemented")

    # -- texture ----------------------------------------------------------
    def _exec_tex(self, warp: _Warp, inst: isa.Instruction,
                  mask: int) -> None:
        """G6.6d: 2D TEX/TXL/TLD with mips, trilinear, address modes and BC.

        This is the normative model the RTL TB and the raw-kernel differential
        compare against.  The descriptor lives in the constant bank; texels
        live in flat device memory.  TLD fetches an integer coordinate texel
        at mip 0 by default or at the per-lane signed integer Lod named by
        imm18 bit 5 + GPR index (out-of-range Lod faults code 3); TEX uses the
        descriptor LOD bias; TXL takes an explicit LOD from ra+2.  RGBA8 UNORM/sRGB, RGBA8 UINT/SINT (nearest only) and
        BC1..BC5 block-compressed formats are supported; CLAMP_TO_EDGE,
        REPEAT, MIRRORED_REPEAT and CLAMP_TO_BORDER (three border colours) are
        the address modes.  Depth compare (all eight VkCompareOp values) and
        bounded rotated elliptical anisotropy (TEX.GRAD forms the derivative
        covariance, uses its major eigenvector and minor-axis LOD with a
        bounded 1/2/4/8-tap budget; TEX/TXL keep the fixed U-axis maximum;
        G6.6p extends this to volume U/V/W footprints with a capped UV*W
        sub-sample budget and supports compare+anisotropy per tap; cube shadow
        implicit LOD uses TEX.CUBE opcode 9 with the compare reference in rc;
        non-cube TXL compare uses the explicit Lod in ra+2 and reference in
        ra+3) are implemented.  VK_EXT_sampler_filter_minmax MIN/MAX reduction is
        encoded in flags bits 16..17 when compare is disabled (component-wise
        reduction over non-zero-weight footprint texels, including mipmap
        linear and anisotropic footprints; nearest/TLD reduce one texel).  G6.6j adds
        bounded 2D array images (TEXTURE_FLAG_ARRAYED, layer count in the high
        16 bits of MIP_COUNT, layer coordinate in ra+7); G6.6k adds bounded
        cube/cube-array descriptors (flag bit 27; face mapping from direction
        x/y/z in ra+0/1/6 and cube index in ra+7; cube TLD selector 4 is the
        bounded integer texel-fetch form with signed u/v in ra+0/1 and a
        flattened face/layer selector in ra+6).  G6.6l adds bounded volume
        (3D) descriptors (flag bit 28, depth in the high 16 bits of MIP_COUNT,
        W address mode in flags bits 29..30, normalized W / signed TLD z in
        ra+7): nearest, trilinear U/V+W, mip depth halving, integer/compare,
        G6.6p bounded U/V/W anisotropy and compare+anisotropy, and
        deterministic z faults.  G6.6r.4 adds bounded 2D-slice compressed
        ASTC volumes: standard 2D ASTC footprints (format IDs 16..43,
        UNORM/sRGB), depth 1..256, mips/nearest/linear/trilinear z-slice
        sampling and padded edge blocks; BC volumes, non-standard ASTC
        volume footprints (44..59), HDR-profile/HDR endpoints and dual-plane
        volume blocks reject/fault loudly.
        """
        op = inst.op_base
        if op not in (0, 1, 3, 6, 9):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX opcode {op} is not implemented "
                         "(TEX/TXL/TLD/TEX.GRAD/TEX.CUBE only)")
        tld = op == 3
        txl = op == 1
        cube_grad = op == 9
        grad = op in (6, 9)
        desc_off = None
        for lane in _lanes(mask):
            off = self._read_reg(warp, lane, inst.rb, inst.rb_uni)
            if desc_off is None:
                desc_off = off
            elif off != desc_off:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX sampler descriptor offset must be "
                             "warp-uniform", lane)
        if desc_off is None:
            return
        if desc_off + 48 > len(self.const_bank):
            raise _Fault(FaultCode.PAGE_FAULT,
                         f"TEX descriptor offset {desc_off} is outside the "
                         "constant bank")
        bank = self.const_bank
        base = int.from_bytes(bank[desc_off:desc_off + 8], "little")
        width = int.from_bytes(bank[desc_off + 8:desc_off + 12], "little")
        height = int.from_bytes(bank[desc_off + 12:desc_off + 16], "little")
        pitch = int.from_bytes(bank[desc_off + 16:desc_off + 20], "little")
        filter_word = int.from_bytes(
            bank[desc_off + 20:desc_off + 24], "little")
        address_u_word = int.from_bytes(
            bank[desc_off + 24:desc_off + 28], "little")
        wrap_u = address_u_word & 0xFF
        swizzle_word = (address_u_word >> 16) & 0xFFF
        wrap_v = int.from_bytes(bank[desc_off + 28:desc_off + 32], "little")
        fmt = int.from_bytes(bank[desc_off + 32:desc_off + 36], "little")
        mip_count_word = int.from_bytes(
            bank[desc_off + 36:desc_off + 40], "little")
        mip_word_low = mip_count_word & 0xFFFF
        layer_stride_mode = bool(mip_word_low & 0x8000)
        mip_count = mip_word_low & 0x7FFF
        layer_count_raw = (mip_count_word >> 16) & 0xFFFF
        mip_stride = int.from_bytes(bank[desc_off + 40:desc_off + 44], "little")
        flags = int.from_bytes(bank[desc_off + 44:desc_off + 48], "little")
        arrayed = bool(flags & (1 << 7))
        cube = bool(flags & (1 << 27))
        volume = bool(flags & (1 << 28))
        cube_non_seamless = (cube and not volume and
                             bool(flags & (1 << 29)))
        raw_wrap_w = ((flags >> 29) & 3) if volume else 0
        # Volume W MIRROR_CLAMP_TO_EDGE uses FLAGS bits 31:29 = 110 (bit 31
        # plus W field 2); bit 31 is otherwise the ASTC HDR-profile selector.
        mirror_clamp_w = (volume and bool(flags & (1 << 31)) and
                          raw_wrap_w == 2)
        wrap_w = 4 if mirror_clamp_w else raw_wrap_w
        hdr_profile = bool(flags & (1 << 31)) and not mirror_clamp_w
        integer = bc.is_integer(fmt)
        astc_fmt = astc.is_astc(fmt)
        astc_hdr_f16 = astc.is_astc_hdr_f16(fmt)
        astc_any = astc_fmt or astc_hdr_f16
        compressed = bc.is_compressed(fmt) or astc_any
        block_bytes = ((16 if astc_any else bc.block_bytes(fmt))
                       if compressed else 0)
        if astc_any:
            bw, bh = astc.block_dims(fmt)
        else:
            bw = bh = 4
        depth_fmt = 12 <= fmt <= 15
        input_ds_fmt = 120 <= fmt <= 127
        input_stencil = fmt in (123, 125, 127)
        if input_ds_fmt:
            bpp = (1 if fmt == 123 else 2 if fmt == 120 else
                   8 if fmt in (126, 127) else 4)
        else:
            bpp = 1 if fmt == 12 else (2 if fmt in (13, 14) else 4)
        compare_flag = bool(flags & (1 << 6))
        compare = compare_flag and depth_fmt
        # Bits 16..17 carry the sampler reduction mode when compare is
        # disabled; bit 18 is reserved in that case (Vulkan forbids
        # compareEnable with MIN/MAX, so the compare-op field overlaps).
        cmp_op = (flags >> 16) & 7 if compare_flag else 0
        reduction = 0 if compare_flag else ((flags >> 16) & 3)
        reduction_reserved = (not compare_flag) and bool(flags & (1 << 18))
        aniso_code = (flags >> 4) & 3
        aniso = (1, 2, 4, 8)[aniso_code]
        if ((address_u_word & 0x0000FF00) != 0 or
                (address_u_word & 0xF0000000) != 0 or
                wrap_u > 4 or wrap_v > 4 or
                any(((swizzle_word >> (3 * i)) & 7) > 6
                    for i in range(4))):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX ADDRESS_U word has an invalid address mode, "
                         "component swizzle, or reserved bits")
        if (filter_word & ~0xFFFF0103) != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX filter word 0x{filter_word:08x} is not a valid "
                         "shared or split min/mag encoding")
        if filter_word & 0x100:
            min_linear = bool(filter_word & 1)
            mag_linear = bool(filter_word & 2)
        else:
            if filter_word & 2:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"TEX filter word 0x{filter_word:08x} has mag "
                             "linear without the split flag")
            min_linear = mag_linear = bool(filter_word & 1)
        any_linear = min_linear or mag_linear
        min_lod_frac = (filter_word >> 16) & 0xFF
        max_lod_frac = (filter_word >> 24) & 0xFF
        # Optional dynamic shader Bias operand: imm18 bit 5 = present,
        # bits 4..0 = GPR index; other bits reserved zero.
        if (inst.imm18 & ~0x3F) != 0 or (
                not (inst.imm18 & 0x20) and (inst.imm18 & 0x1F) != 0):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX imm18 0x{inst.imm18:x} has reserved Bias "
                         "bits")
        if width == 0 or height == 0 or width > 4096 or height > 4096:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX descriptor is invalid (off={desc_off} "
                         f"width={width} "
                         f"height={height} wrapU={wrap_u} wrapV={wrap_v}; "
                         "1..4096, wrap 0..4)")
        if 167 <= fmt <= 174:
            # Single-plane packed 4:2:2 YCbCr descriptor (additive IDs
            # 167..174).  Mirrors the RTL TMU/RefBackend packed block
            # decode, shared fixed-point conversion contract and strict
            # descriptor validation.
            bits = _YC_PACKED_BITS[fmt]
            bps = 1 if bits == 8 else 2
            block_bytes = 4 * bps
            b_style = fmt in _YC_PACKED_B
            y_shift = 0 if (bits == 8 or bits >= 16) else 16 - bits
            y_mask = (1 << bits) - 1
            model = (mip_stride >> 0) & 7
            swz_codes = [(swizzle_word >> (3 * i)) & 7 for i in range(4)]
            if (op not in (0, 1, 6) or arrayed or cube or volume or
                    flags != 0 or mip_count != 1 or layer_count_raw != 0 or
                    layer_stride_mode or (mip_stride & ~0xFFFFF) != 0 or
                    model > 4 or any(c > 6 for c in swz_codes) or
                    width == 0 or height == 0 or width > 4096 or
                    height > 4096 or (width & 1) != 0 or
                    pitch != width * 2 * bps or wrap_u != 0 or wrap_v != 0 or
                    (base & 63) != 0):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX packed 422 YCbCr descriptor is invalid")
            config = mip_stride
            chroma_linear = bool(config & _YC_FLAG_CHROMA_LINEAR)
            x_cosited = bool(config & _YC_FLAG_X_COSITED)

            def yc_q16(ubits: int) -> int:
                x = _f32(ubits)
                if math.isnan(x) or x <= 0.0:
                    return 0
                if x >= 1.0:
                    return 65536
                v = x * 65536.0
                if bits == 8:
                    return int(math.floor(v))
                r = math.floor(v + 0.5)
                return 65536 if r > 65536 else int(r)

            def clamp_idx(i: int, n: int) -> int:
                if i < 0:
                    return 0
                if i >= n:
                    return n - 1
                return i

            def read_word(addr: int) -> int:
                if addr < 0 or addr + bps > len(self.memory):
                    raise _Fault(FaultCode.PAGE_FAULT,
                                 "TEX packed 422 YCbCr texel is outside "
                                 "memory")
                raw = int(self.memory[addr])
                if bps == 2:
                    raw |= int(self.memory[addr + 1]) << 8
                return (raw >> y_shift) & y_mask

            def read_luma(x: int, y: int) -> int:
                widx = (2 if (x & 1) else 0) + (1 if b_style else 0)
                addr = (base + y * pitch + (x >> 1) * block_bytes +
                        widx * bps)
                return read_word(addr)

            def read_chroma(x: int, y: int) -> tuple[int, int]:
                addr = base + y * pitch + x * block_bytes
                cb_idx = 0 if b_style else 1
                cr_idx = 2 if b_style else 3
                return (read_word(addr + cb_idx * bps),
                        read_word(addr + cr_idx * bps))

            cw = width // 2
            ch = height
            for lane in _lanes(mask):
                ubits = self._read_reg(warp, lane, inst.ra,
                                       inst.ra_uni) & MASK32
                vbits = self._read_reg(warp, lane, inst.ra + 1,
                                       inst.ra_uni) & MASK32
                qu = yc_q16(ubits)
                qv = yc_q16(vbits)
                luma_u = qu * width
                luma_v = qv * height
                if not any_linear:
                    lx = clamp_idx(luma_u >> 16, width)
                    ly = clamp_idx(luma_v >> 16, height)
                    yraw = read_luma(lx, ly) << 16
                else:
                    fx = luma_u - 32768
                    fy = luma_v - 32768
                    x0, y0 = fx >> 16, fy >> 16
                    tx, ty = fx & 0xFFFF, fy & 0xFFFF
                    ix0 = clamp_idx(x0, width)
                    ix1 = clamp_idx(x0 + 1, width)
                    iy0 = clamp_idx(y0, height)
                    iy1 = clamp_idx(y0 + 1, height)
                    yraw = _yc_bilinear_q16(
                        read_luma(ix0, iy0), read_luma(ix1, iy0),
                        read_luma(ix0, iy1), read_luma(ix1, iy1),
                        tx, ty, bits)
                chroma_u = (luma_u + (32768 if x_cosited else 0)) >> 1
                chroma_v = luma_v
                if not chroma_linear:
                    cx = clamp_idx(chroma_u >> 16, cw)
                    cy = clamp_idx(chroma_v >> 16, ch)
                    cbraw, crraw = read_chroma(cx, cy)
                    cbraw <<= 16
                    crraw <<= 16
                else:
                    fx = chroma_u - 32768
                    fy = chroma_v - 32768
                    x0, y0 = fx >> 16, fy >> 16
                    tx, ty = fx & 0xFFFF, fy & 0xFFFF
                    ix0 = clamp_idx(x0, cw)
                    ix1 = clamp_idx(x0 + 1, cw)
                    iy0 = clamp_idx(y0, ch)
                    iy1 = clamp_idx(y0 + 1, ch)
                    cb00, cr00 = read_chroma(ix0, iy0)
                    cb10, cr10 = read_chroma(ix1, iy0)
                    cb01, cr01 = read_chroma(ix0, iy1)
                    cb11, cr11 = read_chroma(ix1, iy1)
                    cbraw = _yc_bilinear_q16(cb00, cb10, cb01, cb11,
                                             tx, ty, bits)
                    crraw = _yc_bilinear_q16(cr00, cr10, cr01, cr11,
                                             tx, ty, bits)
                out = list(_yc_convert_q16(config, bits, yraw, cbraw, crraw))
                if swz_codes != [0, 0, 0, 0]:
                    src = list(out)
                    for ch_i, code in enumerate(swz_codes):
                        if code == 1:
                            out[ch_i] = 0
                        elif code == 2:
                            out[ch_i] = _f32_bits(1.0)
                        elif 3 <= code <= 6:
                            out[ch_i] = src[code - 3]
                for n in range(4):
                    self._write_reg(warp, lane, inst.rd + n, out[n])
            return
        if 128 <= fmt <= 166:
            # Bounded additive generic-format path (IDs 128..166): unfiltered
            # single-mip 2D / 2D-array / cube / cube-array nearest TEX/TLD
            # sampling plus sampler2DMS TLD sample fetches.  Mirrors the RTL
            # TMU texture-wide path and RefBackend decode exactly; linear,
            # anisotropic, trilinear, compare, min/max reduction, multi-mip
            # and volume descriptors fault code 1 loudly.
            _bpp, _layout, kind = _GENERIC_FORMAT_SPECS[fmt]
            is_float = kind in (0, 3, 4, 5, 6)
            is_int = not is_float
            border_mode = (flags >> 2) & 3
            allowed_flags = 0x0FF8FF8C | (1 << 29)
            if ((flags & ~allowed_flags) != 0 or border_mode > 2 or
                    (bool(flags & (1 << 29)) and not cube)):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic descriptor flags use unsupported "
                             "bits (nearest single-mip 2D/array/cube only: no "
                             "sRGB/linear/trilinear/aniso/compare/volume/"
                             "min-max/reduction)")
            if any_linear or volume or mip_count > 1:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic descriptor supports nearest "
                             "single-mip 2D/array/cube/MSAA only")
            if op not in (0, 1, 3, 6):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic descriptor supports TEX/TXL/TLD/"
                             "TEX.GRAD only")
            if pitch < width * _bpp:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"TEX generic row pitch {pitch} is below the "
                             f"{width * _bpp}-byte row")
            if cube and width != height:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic cube faces must be square")
            if cube:
                if arrayed:
                    if (layer_count_raw < 6 or layer_count_raw > 60 or
                            layer_count_raw % 6 != 0):
                        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                     "TEX generic cube array layer count "
                                     f"{layer_count_raw} must be 6..60 and "
                                     "a multiple of 6")
                elif layer_count_raw != 6:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "TEX generic single-cube descriptor layer "
                                 f"count must be 6 (got {layer_count_raw})")
            elif arrayed:
                if layer_count_raw < 1 or layer_count_raw > 256:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "TEX generic array layer count "
                                 f"{layer_count_raw} is outside 1..256")
            ms_candidate = (not arrayed and not cube and not volume and
                            layer_count_raw in (4, 8))
            ms = (ms_candidate and mip_count <= 1 and filter_word == 0 and
                  pitch == width * _bpp * layer_count_raw)
            if ms_candidate and not ms:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic multisampled descriptor requires "
                             "one mip, nearest filtering and rowPitch == "
                             "width * bpp * samples")
            if (not ms and not arrayed and not cube and
                    layer_count_raw != 0):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic layer count must be 0 for a "
                             "non-arrayed descriptor")
            if ms and not tld:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic multisampled descriptors support "
                             "TLD fetches only")
            if layer_stride_mode:
                if (not (arrayed or cube) or mip_stride == 0 or
                        mip_stride % _bpp != 0):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "TEX generic layer-stride mode requires an "
                                 "array/cube descriptor and a non-zero "
                                 "texel-aligned layer stride")
            elif mip_stride != 0:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic single-mip descriptors require "
                             "zero mipStride outside layer-stride mode")
            if base % _bpp != 0 or pitch % _bpp != 0:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic base/rowPitch must be aligned to "
                             "the texel size")
            min_lod_q8 = (((flags >> 19) & 0xF) << 8) | min_lod_frac
            max_lod_q8 = (((flags >> 23) & 0xF) << 8) | max_lod_frac
            if min_lod_q8 > max_lod_q8:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX generic minLod exceeds maxLod")
            ms_samples = layer_count_raw if ms else 1
            layer_count = (layer_count_raw if (cube or arrayed) else 1)
            layer_stride = (mip_stride if layer_stride_mode else
                            pitch * height)

            def gen_q16(x: float, mode: int) -> int:
                if math.isnan(x):
                    return 0
                if mode == 3:
                    if math.isinf(x):
                        x = 3.0 if x > 0.0 else -2.0
                    if x < -2.0:
                        x = -2.0
                    if x > 3.0:
                        x = 3.0
                    return int(math.floor(x * 65536.0))
                if math.isinf(x):
                    if mode == 4:
                        return 65536
                    if mode == 0 and x > 0.0:
                        return 65536
                    return 0
                if mode == 1:
                    f = x - math.floor(x)
                    return int(math.floor(f * 65536.0)) & 0xFFFF
                if mode == 2:
                    frac = int(math.floor(
                        (x - math.floor(x)) * 65536.0)) & 0xFFFF
                    return frac if (int(math.floor(x)) & 1) == 0 \
                        else 65536 - frac
                if mode == 4:
                    ax = abs(x)
                    if ax <= 0.0:
                        return 0
                    if ax >= 1.0:
                        return 65536
                    return int(math.floor(ax * 65536.0))
                if x <= 0.0:
                    return 0
                if x >= 1.0:
                    return 65536
                return int(math.floor(x * 65536.0))

            def gen_tap(raw: int, n: int, mode: int) -> tuple[int, bool]:
                if mode == 1:
                    return raw % n, False
                idx = raw
                if idx < 0:
                    idx = 0
                if idx >= n:
                    idx = n - 1
                return idx, (mode == 3 and (raw < 0 or raw >= n))

            def gen_border_words() -> tuple[int, int, int, int]:
                white = border_mode == 2
                one_v = 1 if is_int else _f32_bits(1.0)
                vals = []
                for ch in range(4):
                    on = white or (ch == 3 and border_mode == 1)
                    vals.append(one_v if on else 0)
                return vals[0], vals[1], vals[2], vals[3]

            def gen_layer_from_f32(bits: int, count: int, lane: int) -> int:
                sign = (bits >> 31) & 1
                exp = (bits >> 23) & 0xFF
                frac = bits & 0x7FFFFF
                if exp == 0xFF or exp >= 134:
                    raise _Fault(FaultCode.PAGE_FAULT,
                                 f"TEX array layer coordinate 0x{bits:08x} "
                                 "is outside the image", lane)
                mant = frac if exp == 0 else (0x800000 | frac)
                sh = 133 if exp == 0 else (134 - exp)
                if sh >= 80:
                    abs_floor = 0
                    discarded = mant != 0
                else:
                    abs_floor = mant >> sh
                    discarded = (mant & ((1 << sh) - 1)) != 0
                q = (-(abs_floor + (1 if discarded else 0)) if sign
                     else abs_floor)
                layer = (q + 32768) >> 16
                if layer < 0 or layer >= count:
                    raise _Fault(FaultCode.PAGE_FAULT,
                                 f"TEX array layer {layer} outside "
                                 f"0..{count - 1}", lane)
                return layer

            def gen_dir_magnitude(bits: int) -> int:
                exp = (bits >> 23) & 0xFF
                frac = bits & 0x7FFFFF
                if exp == 0xFF:
                    return 0 if frac else 0x400000
                mant = frac if exp == 0 else (0x800000 | frac)
                shift = -133 if exp == 0 else exp - 134
                if shift >= 0:
                    if shift > 22:
                        return 0x400000
                    val = mant << shift
                    return min(val, 0x400000)
                rs = -shift
                if rs > 63:
                    rs = 63
                val = mant >> rs
                return min(val, 0x400000)

            def gen_cube_map(xb: int, yb: int, zb: int,
                             lane: int) -> tuple[int, int, int]:
                mx = gen_dir_magnitude(xb)
                my = gen_dir_magnitude(yb)
                mz = gen_dir_magnitude(zb)
                if (mx | my | mz) == 0:
                    raise _Fault(FaultCode.PAGE_FAULT,
                                 "cube direction is zero/NaN", lane)
                nx, ny, nz = bool(xb >> 31), bool(yb >> 31), bool(zb >> 31)
                if mx >= my and mx >= mz:
                    face = 1 if nx else 0
                    ma, sc_mag, sc_neg = mx, mz, (nz != (not nx))
                    tc_mag, tc_neg = my, (ny != True)
                elif my >= mz:
                    face = 3 if ny else 2
                    ma, sc_mag, sc_neg = my, mx, nx
                    tc_mag, tc_neg = mz, (nz != ny)
                else:
                    face = 5 if nz else 4
                    ma, sc_mag, sc_neg = mz, mx, (nx != nz)
                    tc_mag, tc_neg = my, (not ny)

                def axis_q16(mag: int, neg: bool) -> int:
                    signed_sc = -mag if neg else mag
                    return ((ma + signed_sc) << 15) // ma
                return (face, axis_q16(sc_mag, sc_neg),
                        axis_q16(tc_mag, tc_neg))

            def gen_cube_seamless(face: int, x: int, y: int,
                                  size: int) -> tuple[int, int, int]:
                m = size - 1
                f, cx, cy = face, x, y
                for _ in range(6):
                    if 0 <= cx < size and 0 <= cy < size:
                        break
                    side = 0 if cx < 0 else (1 if cx >= size else
                                             (2 if cy < 0 else 3))
                    if f == 0:
                        if side == 0: nf, nx, ny = 4, m, cy
                        elif side == 1: nf, nx, ny = 5, 0, cy
                        elif side == 2: nf, nx, ny = 2, m, m - cx
                        else: nf, nx, ny = 3, m, cx
                    elif f == 1:
                        if side == 0: nf, nx, ny = 5, m, cy
                        elif side == 1: nf, nx, ny = 4, 0, cy
                        elif side == 2: nf, nx, ny = 2, 0, cx
                        else: nf, nx, ny = 3, 0, m - cx
                    elif f == 2:
                        if side == 0: nf, nx, ny = 1, cy, 0
                        elif side == 1: nf, nx, ny = 0, m - cy, 0
                        elif side == 2: nf, nx, ny = 5, m - cx, 0
                        else: nf, nx, ny = 4, cx, 0
                    elif f == 3:
                        if side == 0: nf, nx, ny = 1, m - cy, m
                        elif side == 1: nf, nx, ny = 0, cy, m
                        elif side == 2: nf, nx, ny = 4, cx, m
                        else: nf, nx, ny = 5, m - cx, m
                    elif f == 4:
                        if side == 0: nf, nx, ny = 1, m, cy
                        elif side == 1: nf, nx, ny = 0, 0, cy
                        elif side == 2: nf, nx, ny = 2, cx, m
                        else: nf, nx, ny = 3, cx, 0
                    else:
                        if side == 0: nf, nx, ny = 0, m, cy
                        elif side == 1: nf, nx, ny = 1, 0, cy
                        elif side == 2: nf, nx, ny = 2, m - cx, 0
                        else: nf, nx, ny = 3, m - cx, m
                    f, cx, cy = nf, nx, ny
                return f, cx, cy

            for lane in _lanes(mask):
                sample = 0
                layer = 0
                border = False
                if tld:
                    lod = 0
                    if inst.imm18 & 0x20:
                        lod = isa.sign_extend(
                            self._read_reg(warp, lane, inst.imm18 & 0x1F,
                                           False), 32)
                    if lod != 0:
                        raise _Fault(FaultCode.PAGE_FAULT,
                                     f"TLD generic lod {lod} outside 0..0",
                                     lane)
                    if cube:
                        tap = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 2,
                                           inst.ra_uni), 32)
                        if tap == 4:
                            # Bounded cube/cube-array integer texel fetch:
                            # ra+0/1 signed (u,v), ra+6 signed flattened
                            # face/layer selector (0..5 single cube,
                            # 0..6N-1 cube array).
                            x = isa.sign_extend(
                                self._read_reg(warp, lane, inst.ra,
                                               inst.ra_uni), 32)
                            y = isa.sign_extend(
                                self._read_reg(warp, lane, inst.ra + 1,
                                               inst.ra_uni), 32)
                            layer = isa.sign_extend(
                                self._read_reg(warp, lane, inst.ra + 6,
                                               inst.ra_uni), 32)
                            if layer < 0 or layer >= layer_count:
                                raise _Fault(FaultCode.PAGE_FAULT,
                                             f"cube TLD layer {layer} "
                                             f"outside 0..{layer_count - 1}",
                                             lane)
                            if x < 0 or y < 0 or x >= width or y >= height:
                                raise _Fault(FaultCode.PAGE_FAULT,
                                             f"TLD texel ({x},{y}) outside "
                                             f"{width}x{height}", lane)
                        else:
                            if tap < 0 or tap > 3:
                                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                             f"cube TLD selector {tap} is "
                                             "outside 0..3 or 4 (texel "
                                             "fetch)", lane)
                            u_bits = (
                                self._read_reg(warp, lane, inst.ra,
                                               inst.ra_uni) & MASK32)
                            v_bits = (
                                self._read_reg(warp, lane, inst.ra + 1,
                                               inst.ra_uni) & MASK32)
                            z_bits = (
                                self._read_reg(warp, lane, inst.ra + 6,
                                               inst.ra_uni) & MASK32)
                            face, cube_sq, cube_tq = gen_cube_map(
                                u_bits, v_bits, z_bits, lane)
                            cube_base = 0
                            if arrayed:
                                cube_index = isa.sign_extend(
                                    self._read_reg(warp, lane, inst.ra + 7,
                                                   inst.ra_uni), 32)
                                cube_count = layer_count // 6
                                if (cube_index < 0 or
                                        cube_index >= cube_count):
                                    raise _Fault(
                                        FaultCode.PAGE_FAULT,
                                        f"TLD cube array index {cube_index} "
                                        f"outside 0..{cube_count - 1}", lane)
                                cube_base = cube_index * 6
                            x0 = (cube_sq * width - 32768) // 65536
                            y0 = (cube_tq * width - 32768) // 65536
                            ddx, ddy = ((0, 1), (1, 1), (1, 0), (0, 0))[tap]
                            if cube_non_seamless:
                                x, bx = gen_tap(x0 + ddx, width, wrap_u)
                                y, by = gen_tap(y0 + ddy, width, wrap_v)
                                border = bx or by
                                layer = cube_base + face
                            else:
                                nf, x, y = gen_cube_seamless(
                                    face, x0 + ddx, y0 + ddy, width)
                                layer = cube_base + nf
                    else:
                        x = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra,
                                           inst.ra_uni), 32)
                        y = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 1,
                                           inst.ra_uni), 32)
                        if arrayed:
                            layer = isa.sign_extend(
                                self._read_reg(warp, lane, inst.ra + 7,
                                               inst.ra_uni), 32)
                            if layer < 0 or layer >= layer_count:
                                raise _Fault(FaultCode.PAGE_FAULT,
                                             f"TLD layer {layer} outside "
                                             f"0..{layer_count - 1}", lane)
                        elif ms:
                            sample = isa.sign_extend(
                                self._read_reg(warp, lane, inst.ra + 7,
                                               inst.ra_uni), 32)
                            if sample < 0 or sample >= ms_samples:
                                raise _Fault(
                                    FaultCode.PAGE_FAULT,
                                    f"TLD sample index {sample} outside "
                                    f"0..{ms_samples - 1}", lane)
                        if x < 0 or y < 0 or x >= width or y >= height:
                            raise _Fault(FaultCode.PAGE_FAULT,
                                         f"TLD generic texel ({x},{y}) "
                                         f"outside {width}x{height}", lane)
                    addr = (base + layer * layer_stride + y * pitch +
                            (x * ms_samples + sample if ms else x) * _bpp)
                    border = False
                else:
                    u_bits = self._read_reg(warp, lane, inst.ra,
                                            inst.ra_uni) & MASK32
                    v_bits = self._read_reg(warp, lane, inst.ra + 1,
                                            inst.ra_uni) & MASK32
                    if cube:
                        z_bits = self._read_reg(warp, lane, inst.ra + 6,
                                                inst.ra_uni) & MASK32
                        face, qu, qv = gen_cube_map(u_bits, v_bits, z_bits,
                                                     lane)
                        if arrayed:
                            layer_bits = self._read_reg(
                                warp, lane, inst.ra + 7, inst.ra_uni) & MASK32
                            cube_index = gen_layer_from_f32(
                                layer_bits, layer_count // 6, lane)
                            layer = face + cube_index * 6
                        else:
                            layer = face
                        rx = (qu * width) >> 16
                        ry = (qv * height) >> 16
                        if cube_non_seamless:
                            x, bx = gen_tap(rx, width, wrap_u)
                            y, by = gen_tap(ry, height, wrap_v)
                            border = bx or by
                            addr_layer = layer
                        else:
                            nf, x, y = gen_cube_seamless(face, rx, ry,
                                                         width)
                            addr_layer = (layer - face) + nf
                            border = False
                    else:
                        qu = gen_q16(_f32(u_bits), wrap_u)
                        qv = gen_q16(_f32(v_bits), wrap_v)
                        if qu & (1 << 19):
                            qu -= 1 << 20
                        if qv & (1 << 19):
                            qv -= 1 << 20
                        if arrayed:
                            layer_bits = self._read_reg(
                                warp, lane, inst.ra + 7,
                                inst.ra_uni) & MASK32
                            layer = gen_layer_from_f32(layer_bits,
                                                       layer_count, lane)
                        rx = (qu * width) >> 16
                        ry = (qv * height) >> 16
                        x, bx = gen_tap(rx, width, wrap_u)
                        y, by = gen_tap(ry, height, wrap_v)
                        border = bx or by
                        addr_layer = layer
                    addr = (base + addr_layer * layer_stride +
                            y * pitch + x * _bpp)
                if border:
                    out = list(gen_border_words())
                else:
                    if addr < 0 or addr + _bpp > len(self.memory):
                        raise _Fault(FaultCode.PAGE_FAULT,
                                     f"TEX generic texel ({x},{y}) is outside "
                                     "memory", lane)
                    out = list(_decode_generic_texel(
                        fmt, bytes(self.memory[addr:addr + _bpp])))
                swz = [(swizzle_word >> (3 * i)) & 7 for i in range(4)]
                if swz != [0, 0, 0, 0]:
                    src = list(out)
                    for ch, code in enumerate(swz):
                        if code == 1:
                            out[ch] = 0
                        elif code == 2:
                            out[ch] = 1 if is_int else _f32_bits(1.0)
                        elif 3 <= code <= 6:
                            out[ch] = src[code - 3]
                for n in range(4):
                    self._write_reg(warp, lane, inst.rd + n, out[n])
            return
        if (fmt > 91 and not input_ds_fmt) or 60 <= fmt <= 63:
            extra = (" (BC6/BC7 IDs 92..95 are outside the bounded subset)"
                     if 92 <= fmt <= 95 else "")
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX format {fmt} is not supported{extra} "
                         "(RGBA8_UNORM/SRGB/UINT/SINT, BC1..BC5, R8/R16/D16/"
                         "D32, ASTC LDR 16..59, ASTC HDR RGBA16F 2D 64..77, "
                         "ASTC HDR RGBA16F 2D-slice volumes 78..91, bounded "
                         "depth/stencil input aspects 120..127; "
                         "60..63 reserved)")
        if hdr_profile and (not astc_fmt or (fmt & 1) != 0):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX ASTC HDR-profile flag requires an even (UNORM) "
                         "ASTC footprint format 16..59")
        if volume and bool(flags & (1 << 31)) and not mirror_clamp_w:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX volume W bit31 combination is reserved unless "
                         "the W field is 2 (MIRROR_CLAMP_TO_EDGE)")
        if volume and hdr_profile:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX ASTC HDR profile is not supported for volumes")
        if astc_hdr_f16:
            if volume and not astc.is_astc_hdr_f16_volume(fmt):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX ASTC HDR RGBA16F volumes require additive "
                             "volume IDs 78..91")
            if not volume and astc.is_astc_hdr_f16_volume(fmt):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX ASTC HDR RGBA16F volume IDs 78..91 require "
                             "the volume flag")
        row_bytes = ((((width + bw - 1) // bw) * block_bytes)
                     if compressed else width * bpp)
        if pitch < row_bytes:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX row pitch {pitch} is below the {row_bytes}-byte "
                         "row")
        if compressed and (pitch % block_bytes != 0 or
                           base % block_bytes != 0 or
                           (mip_stride != 0 and
                            mip_stride % block_bytes != 0)):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX BC base/pitch/mip stride must be aligned to "
                         f"{block_bytes} bytes")
        if input_ds_fmt and (
                not tld or flags != 0 or mip_count != 1 or
                layer_count_raw != 0 or layer_stride_mode or
                mip_stride != 0 or filter_word != 0 or wrap_u != 0 or
                wrap_v != 0 or swizzle_word != 0 or pitch % bpp != 0 or
                base % bpp != 0):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX depth/stencil input descriptor requires a "
                         "TLD fetch with canonical one-mip 1x descriptor "
                         "fields and an aligned linear layout")
        if integer and (any_linear or (flags & 0x3) or aniso_code != 0):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX integer formats need nearest filtering, nearest "
                         "mipmapMode and no sRGB/anisotropy sampling "
                         "(TEX/TLD/TXL/TEX.GRAD nearest-mip only)")
        if depth_fmt and not (flags & (1 << 6)):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX depth formats need compareEnable")
        if (flags & (1 << 6)) and not depth_fmt:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX compareEnable needs an R8/R16/D16/D32 format")
        if reduction == 3 or reduction_reserved:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX reduction mode 3 / flag bit 18 is reserved "
                         "when compare is disabled")
        if aniso_code != 0 and (integer or compressed):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX anisotropy needs a colour or depth format and "
                         "no integer/BC/ASTC sampling")
        if aniso_code != 0 and tld:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX anisotropy does not apply to TLD fetches")
        raw_depth_tld = (compare and tld and 12 <= fmt <= 15 and
                         not volume)
        if compare and tld and not raw_depth_tld:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX depth compare supports TEX, non-cube TXL, "
                         "TEX.GRAD and TEX.CUBE only (no TLD except bounded "
                         "R8/R16/D16/D32 raw-depth TLD)")
        if compare and txl and cube:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "cube depth compare explicit Lod needs the TEX.CUBE "
                         "(opcode 9) encoding (raw compare+TXL is non-cube "
                         "only)")
        if compare and any_linear:
            pass  # 2x2 PCF is the documented linear-compare contract
        mips = 1 if mip_count <= 1 else mip_count
        if mips > 13:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX mip count {mips} exceeds the 4096-level "
                         "ladder (max 13)")
        if layer_stride_mode and (
                volume or not (arrayed or cube) or mip_stride == 0):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX layer-stride mode requires an array/cube "
                         "descriptor and non-zero layer stride")
        if not layer_stride_mode and mip_stride != 0 and mip_stride % 4 != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX mip stride {mip_stride} must be 0 or a "
                         "multiple of 4")
        if astc_hdr_f16:
            if (any_linear or mips > 1 or txl or
                    (flags & ((1 << 0) | (1 << 1) | (1 << 6) | (1 << 7) |
                              (1 << 27))) != 0 or hdr_profile or
                    aniso_code != 0 or (not volume and layer_count_raw != 0)):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX ASTC HDR RGBA16F needs nearest filtering, "
                             "one mip level, 2D/volume TEX/TEX.GRAD/TLD only "
                             "and no sRGB/trilinear/compare/aniso/array/cube/"
                             "profile flags")
        # Bits 28..30 (volume flag + W address mode) are valid only for
        # volume descriptors; bit 31 is the bounded ASTC HDR-profile selector
        # validated above.  Older descriptors keep the strict 0..27 contract.
        if not volume and (((flags & 0x50000000) != 0) or
                           (bool(flags & (1 << 29)) and not cube)):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX descriptor flags 0x{flags:08x} use reserved "
                         "bits (valid: bit0 sRGB, bit1 trilinear, "
                         "bits2..3 border colour, 4..5 anisotropy, bit6 "
                         "compare, bit7 arrayed, 8..15 bias, 16..18 compare "
                         "op (or bits16..17 min/max reduction with compare "
                         "disabled; bit18 reserved), 19..22 minLod, 23..26 "
                         "maxLod, bit27 cube, bit28 volume, bits29..30 W "
                         "address mode (bit29 = non-seamless cube on a cube "
                         "descriptor), bit31 ASTC HDR profile)")
        if volume:
            if arrayed or cube:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX volume descriptors cannot be arrayed or "
                             "cube")
            if compressed:
                if astc_hdr_f16:
                    if not astc.is_astc_hdr_f16_volume(fmt):
                        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                     "TEX ASTC HDR RGBA16F volumes require "
                                     "IDs 78..91")
                elif astc_fmt and not astc.is_volume_format(fmt):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"TEX ASTC volume footprint {fmt} is not a "
                                 "standard 2D footprint (16..43 UNORM/sRGB)")
                if not astc_fmt and not bc.is_compressed(fmt):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"TEX volume compressed format {fmt} is not "
                                 "supported")
            if layer_count_raw < 1 or layer_count_raw > 256:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"TEX 3D depth {layer_count_raw} is outside "
                             "1..256")
        if cube_grad and not (cube and compare):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX.CUBE requires a cube depth-compare descriptor")
        if cube:
            if width != height:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"TEX cube faces must be square (width == height, "
                             f"got {width}x{height})")
            if compare and grad and not cube_grad:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "cube shadow implicit-LOD compare needs the "
                             "TEX.CUBE (opcode 9) reference-register encoding")
            if arrayed:
                if (layer_count_raw < 6 or layer_count_raw > 60 or
                        layer_count_raw % 6 != 0):
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"TEX cube array layer count "
                                 f"{layer_count_raw} must be 6..60 and a "
                                 "multiple of 6")
            elif layer_count_raw != 6:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"TEX single-cube descriptor layer count must "
                             f"be 6 (got {layer_count_raw})")
        elif arrayed and not volume:
            if layer_count_raw < 1 or layer_count_raw > 256:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX array layer count "
                             f"{layer_count_raw} is outside 1..256")
        elif not volume:
            ms_candidate = (not arrayed and not cube and not volume and
                            layer_count_raw in (4, 8))
            ms = (ms_candidate and mip_count <= 1 and not compressed and
                  not depth_fmt and filt == 0 and
                  pitch == width * bpp * layer_count_raw and
                  not (flags & (1 << 1)))
            if ms_candidate and not ms:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX multisampled descriptor requires one mip, "
                             "nearest filtering and rowPitch == width * bpp "
                             "* samples")
            if not ms and layer_count_raw != 0:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "TEX layer count must be 0 for a non-arrayed "
                             "descriptor")
        ms = (not arrayed and not cube and not volume and not compressed and
              not depth_fmt and layer_count_raw in (4, 8) and
              mip_count <= 1 and filt == 0 and
              pitch == width * bpp * layer_count_raw and
              not (flags & (1 << 1)))
        if ms and not tld:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "TEX multisampled descriptors support TLD fetches "
                         "only")
        ms_samples = layer_count_raw if ms else 1
        cur_ms_sample = 0
        if volume:
            depth = layer_count_raw
            layer_count = 1
        else:
            depth = 1
            layer_count = (layer_count_raw if (cube or arrayed) else 1)
        if ((flags >> 2) & 0x3) > 2:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX border colour {((flags >> 2) & 0x3)} is not "
                         "supported (0 transparent black, 1 opaque black, "
                         "2 opaque white)")
        min_lod_q8 = (((flags >> 19) & 0xF) << 8) | min_lod_frac
        max_lod_q8 = (((flags >> 23) & 0xF) << 8) | max_lod_frac
        if min_lod_q8 > max_lod_q8:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"TEX minLod {min_lod_q8 >> 8} exceeds maxLod "
                         f"{max_lod_q8 >> 8}")
        srgb_decode = (fmt in (1, 5, 7, 9) or
                       (astc_fmt and (fmt & 1) != 0 and not hdr_profile) or
                       bool(flags & 0x1))
        trilinear = bool(flags & 0x2) and mips > 1
        lod_bias_q44 = isa.sign_extend((flags >> 8) & 0xFF, 8)
        border_mode = (flags >> 2) & 0x3

        def q16(x: float, repeat: bool) -> int:
            if math.isnan(x) or math.isinf(x):
                return 0
            if repeat:
                f = x - math.floor(x)
                return int(math.floor(f * 65536.0)) & 0xFFFF
            if x <= 0.0:
                return 0
            if x >= 1.0:
                return 1 << 16
            return int(math.floor(float(x) * 65536.0))

        def q16_mirror(x: float) -> int:
            if math.isnan(x) or math.isinf(x):
                return 0
            frac = q16(x, True)
            return frac if (math.floor(x) & 1) == 0 else 65536 - frac

        def coord_q16(x: float, mode: int) -> int:
            if mode == 1:
                return q16(x, True)
            if mode == 2:
                return q16_mirror(x)
            if mode == 3:
                # CLAMP_TO_BORDER keeps the signed coordinate unclamped so
                # linear/anisotropic taps just outside [0,1] blend with the
                # border colour; clamp the magnitude to a small footprint.
                if math.isnan(x):
                    return 0
                if math.isinf(x):
                    x = 3.0 if x > 0.0 else -2.0
                x = min(max(x, -2.0), 3.0)
                return int(math.floor(x * 65536.0))
            if mode == 4:
                # MIRROR_CLAMP_TO_EDGE: |x| then clamp to [0,1].
                if math.isnan(x):
                    return 0
                ax = abs(x)
                if ax <= 0.0:
                    return 0
                if ax >= 1.0:
                    return 1 << 16
                return int(math.floor(ax * 65536.0))
            return q16(x, False)

        def clamp_index(i: int, n: int) -> int:
            if i < 0:
                return 0
            if i >= n:
                return n - 1
            return i

        # Mip geometry.  Level 0 keeps the descriptor width/height/pitch; a
        # zero stride means the levels are tightly packed after level 0 (the
        # ICD layout), otherwise level i starts at base + i*mip_stride.  For
        # block-compressed formats the pitch is bytes per 4-row block line.
        def level_dims(i: int) -> tuple[int, int]:
            return (max(1, width >> i), max(1, height >> i))

        def level_pitch(i: int) -> int:
            if i == 0:
                return pitch
            w = level_dims(i)[0]
            return ((((w + bw - 1) // bw) * block_bytes)
                    if compressed else w * bpp)

        def level_rows(i: int) -> int:
            h = level_dims(i)[1]
            return ((h + bh - 1) // bh) if compressed else h

        def level_depth(i: int) -> int:
            return max(1, depth >> i) if volume else 1

        def level_slice(i: int) -> int:
            return level_pitch(i) * level_rows(i)

        level_off = [0] * mips
        for i in range(1, mips):
            level_off[i] = level_off[i - 1] + level_slice(i - 1) * \
                level_depth(i - 1)
        packed_layer_bytes = (level_off[-1] +
                              level_slice(mips - 1) * level_depth(mips - 1))
        if layer_stride_mode:
            layer_stride = mip_stride
        elif mip_stride:
            layer_stride = mip_stride * mips
        else:
            layer_stride = packed_layer_bytes

        def level_base(i: int, layer: int = 0) -> int:
            off = (i * mip_stride
                   if mip_stride and not layer_stride_mode else level_off[i])
            return base + layer * layer_stride + off

        def texel_addr(i: int, x: int, y: int, layer: int = 0,
                       z: int = 0) -> int:
            zoff = z * level_slice(i) if volume else 0
            if compressed:
                return (level_base(i, layer) + zoff +
                        (y // bh) * level_pitch(i) +
                        (x // bw) * block_bytes)
            xoff = (bpp * (x * ms_samples + cur_ms_sample) if ms
                    else bpp * x)
            return (level_base(i, layer) + zoff + y * level_pitch(i) +
                    xoff)

        def texel_raw(i: int, x: int, y: int, lane: int,
                      layer: int = 0, z: int = 0) -> int:
            """Single-channel raw value of R8/R16/D16/D32."""
            addr = texel_addr(i, x, y, layer, z)
            if addr < 0 or addr + bpp > len(self.memory):
                raise _Fault(FaultCode.PAGE_FAULT,
                             f"TEX mip {i} texel ({x},{y}) is outside memory",
                             lane)
            return int.from_bytes(self.memory[addr:addr + bpp], "little")

        def texel(i: int, x: int, y: int,
                  lane: int, layer: int = 0,
                  z: int = 0) -> tuple[int, int, int, int]:
            if compressed:
                bs = block_bytes
                addr = texel_addr(i, x, y, layer, z)
                if addr < 0 or addr + bs > len(self.memory):
                    raise _Fault(
                        FaultCode.PAGE_FAULT,
                        f"TEX mip {i} block ({x // bw},{y // bh}) is outside "
                        "memory", lane)
                rawblk = bytes(self.memory[addr:addr + bs])
                if astc_hdr_f16:
                    try:
                        return astc.decode_hdr_f16(
                            fmt, rawblk, x % bw, y % bh, volume=volume)
                    except astc.AstcError as exc:
                        raise _Fault(
                            FaultCode.ILLEGAL_INSTRUCTION,
                            f"ASTC HDR RGBA16F block at mip {i} "
                            f"({x // bw},{y // bh}): {exc}", lane)
                if astc_fmt:
                    try:
                        return astc.decode(fmt, rawblk, x % bw, y % bh,
                                           hdr=hdr_profile, volume=volume)
                    except astc.AstcError as exc:
                        raise _Fault(
                            FaultCode.ILLEGAL_INSTRUCTION,
                            f"ASTC block at mip {i} ({x // bw},{y // bh}): "
                            f"{exc}", lane)
                if astc_hdr_f16:
                    try:
                        return astc.decode_hdr_f16(
                            fmt, rawblk, x % bw, y % bh)
                    except astc.AstcError as exc:
                        raise _Fault(
                            FaultCode.ILLEGAL_INSTRUCTION,
                            f"ASTC HDR RGBA16F block at mip {i} "
                            f"({x // bw},{y // bh}): {exc}", lane)
                return bc.decode(fmt, rawblk, (y & 3) * 4 + (x & 3))
            addr = texel_addr(i, x, y, layer, z)
            if addr < 0 or addr + 4 > len(self.memory):
                raise _Fault(FaultCode.PAGE_FAULT,
                             f"TEX mip {i} texel ({x},{y}) is outside memory",
                             lane)
            return tuple(self.memory[addr:addr + 4])  # type: ignore[return-value]

        cmp_max = 255 if fmt == 12 else 65535

        def _nan_bits(x: int) -> bool:
            return (x & 0x7F800000) == 0x7F800000 and (x & 0x007FFFFF) != 0

        def _fcmp(op: int, a: int, b: int) -> bool:
            """Ordered IEEE-754 comparison of two F32 bit patterns."""
            an, bn = _nan_bits(a), _nan_bits(b)
            az = (a & 0x7FFFFFFF) == 0
            bz = (b & 0x7FFFFFFF) == 0
            eq = a == b or (az and bz)
            sa, sb = bool(a >> 31), bool(b >> 31)
            if sa != sb:
                lt = sa and not (az and bz)
            elif sa:
                lt = (a & 0x7FFFFFFF) > (b & 0x7FFFFFFF)
            else:
                lt = (a & 0x7FFFFFFF) < (b & 0x7FFFFFFF)
            ordered = not an and not bn
            if op == 1:
                return ordered and lt
            if op == 2:
                return ordered and eq
            if op == 3:
                return ordered and (lt or eq)
            if op == 4:
                return ordered and not lt and not eq
            if op == 5:
                return not ordered or not eq
            if op == 6:
                return ordered and not lt
            if op == 7:
                return True
            return False

        def _icmp(op: int, a: int, b: int) -> bool:
            if op == 1:
                return a < b
            if op == 2:
                return a == b
            if op == 3:
                return a <= b
            if op == 4:
                return a > b
            if op == 5:
                return a != b
            if op == 6:
                return a >= b
            if op == 7:
                return True
            return False

        def cmp_bit(raw: int, ref_bits: int, ref_float: float) -> int:
            if fmt == 15:
                ok = _fcmp(cmp_op, ref_bits, raw)
            else:
                q = q16(ref_float, False)
                refi = (q * cmp_max + 32768) >> 16
                ok = _icmp(cmp_op, refi, raw)
            return 255 if ok else 0

        def encode(c: int) -> int:
            if compare:
                return _f32_bits(float(c) / 255.0)
            if integer:
                if fmt == 3 and c >= 128:
                    return (c - 256) & MASK32
                return c & 0xFF
            if srgb_decode:
                return srgb.decode_u8(c)
            return _f32_bits(float(c) / 255.0)

        ref_bits = 0
        ref_float = 0.0

        # G6.6f implicit-LOD contract, shared word-for-word with the RTL TMU
        # and RefBackend:
        #   mag(x) = floor(min(|x|, 64) * 65536)
        #   rho    = max(mag(dx_u)*width, mag(dx_v)*height,
        #                mag(dy_u)*width, mag(dy_v)*height)
        #   lodQ   = (msb(rho)-16)<<16 + ((rho >> (msb(rho)-8)) & 0xff)<<8
        # (axis-aligned major derivative, piecewise-linear log2).
        def deriv_mag(bits: int) -> int:
            exp = (bits >> 23) & 0xFF
            frac = bits & 0x7FFFFF
            if exp == 0xFF:
                return 0 if frac else 0x400000
            mant = frac if exp == 0 else frac | 0x800000
            shift = -133 if exp == 0 else exp - 134
            val = mant << shift if shift >= 0 else mant >> -shift
            return min(val, 0x400000)

        def scaled_deriv(bits: int, dim: int) -> int:
            return min(deriv_mag(bits) * dim, 0xFFFFFFFF)

        ANISO_CAP = 0x7FFFFFFF

        def scaled_deriv_signed(bits: int, dim: int) -> int:
            v = min(deriv_mag(bits) * dim, ANISO_CAP)
            if (bits >> 31) and v != 0:
                return -v
            return v

        def aniso_ellipse(a: int, b: int, c: int, d: int,
                          max_aniso: int) -> tuple[int, int, int, int, int]:
            """Shared bounded rotated elliptical anisotropy contract.

            Returns (taps, cos_q16, sin_q16, minor_len_q16, major_len_q16).
            """
            xx_raw = a * a + c * c
            yy_raw = b * b + d * d
            xy_raw = a * b + c * d
            xx = min(xx_raw >> 16, ANISO_CAP)
            yy = min(yy_raw >> 16, ANISO_CAP)
            xy = max(-ANISO_CAP, min(ANISO_CAP, xy_raw >> 16))

            def qmul(u: int, v: int) -> int:
                return min((u * v) >> 16, ANISO_CAP)

            trace = xx + yy
            dx = abs(xx - yy)
            qdx = qmul(dx, dx)
            axy = abs(xy)
            qxy = qmul(axy, axy)
            term2 = min(qxy * 4, ANISO_CAP)
            disc_sq = min(qdx + term2, ANISO_CAP)
            disc = min(math.isqrt(disc_sq << 16), 0xFFFFFFFF)
            lam_max = min((trace + disc) >> 1, 0xFFFFFFFF)
            lam_min = (min((trace - disc) >> 1, 0xFFFFFFFF)
                       if trace > disc else 0)
            major_len = min(math.isqrt(lam_max << 16), 0xFFFFFFFF)
            minor_len = min(math.isqrt(lam_min << 16), 0xFFFFFFFF)
            if max_aniso <= 1 or lam_max == 0:
                taps = 1
            elif lam_min == 0:
                taps = max_aniso
            elif max_aniso >= 8 and lam_max >= 64 * lam_min:
                taps = 8
            elif max_aniso >= 4 and lam_max >= 16 * lam_min:
                taps = 4
            elif max_aniso >= 2 and lam_max >= 4 * lam_min:
                taps = 2
            else:
                taps = 1
            vx = lam_max - yy if lam_max > yy else 0
            vy = xy
            if vx == 0 and vy == 0:
                return taps, 65536, 0, minor_len, major_len
            len_sq = min(qmul(vx, vx) + qmul(abs(vy), abs(vy)),
                         ANISO_CAP)
            vlen = min(math.isqrt(len_sq << 16), 0xFFFFFFFF)
            if vlen == 0:
                return taps, 65536, 0, minor_len, major_len
            cos_q = min((vx << 16) // vlen, 65536)
            sin_abs = min((abs(vy) << 16) // vlen, 65536)
            sin_q = -sin_abs if vy < 0 else sin_abs
            return taps, cos_q, sin_q, minor_len, major_len

        def ellipse_offset(n: int, idx: int) -> int:
            if n <= 1:
                return 0
            return (2 * idx + 1 - n) * 32768

        def fixed_offset(n: int, idx: int) -> int:
            if n <= 1:
                return 0
            return ((2 * idx + 1 - n) * 65536) // (2 * n)

        def rotate_offset(cos_q: int, sin_q: int,
                          off: int) -> tuple[int, int]:
            return (cos_q * off) >> 16, (sin_q * off) >> 16

        def grad_components(lane: int) -> tuple[int, int, int, int]:
            def reg(k: int) -> int:
                return self._read_reg(warp, lane, inst.ra + k, inst.ra_uni)
            return (scaled_deriv(reg(2), width),
                    scaled_deriv(reg(3), height),
                    scaled_deriv(reg(4), width),
                    scaled_deriv(reg(5), height))

        def grad_info(lane: int) -> tuple[bool, int, int, int, int, int]:
            """Anisotropy selection: (ellipse, uv_taps, w_taps, cos, sin, rho).

            TEX/TXL have no derivatives and keep the fixed U-axis maximum.
            Non-anisotropic TEX.GRAD keeps the historical L-infinity LOD and
            one tap.  Anisotropic TEX.GRAD uses the shared covariance /
            eigenvector / minor-axis-LOD ellipse contract; for volume
            descriptors the signed W gradients in rc/rc+1 extend it to the
            shared bounded 3D/volume contract (backend.hpp
            texture_aniso_volume).
            """
            budget = 4 if min_linear else 8
            if not grad:
                if volume:
                    uv = min(aniso, budget)
                    return False, uv, 1, 65536, 0, 0
                return False, aniso, 1, 65536, 0, 0
            if aniso <= 1:
                return False, 1, 1, 65536, 0, grad_rho(lane)

            def reg(k: int) -> int:
                return self._read_reg(warp, lane, inst.ra + k, inst.ra_uni)

            a = scaled_deriv_signed(reg(2), width)
            b = scaled_deriv_signed(reg(3), height)
            c = scaled_deriv_signed(reg(4), width)
            d = scaled_deriv_signed(reg(5), height)
            taps, cos_q, sin_q, minor_len, _major = aniso_ellipse(
                a, b, c, d, aniso)
            if not volume:
                return True, taps, 1, cos_q, sin_q, minor_len
            # G6.6p bounded volume/W contract (backend.hpp).
            de = scaled_deriv_signed(
                self._read_reg(warp, lane, inst.rc, False), depth)
            df = scaled_deriv_signed(
                self._read_reg(warp, lane, (inst.rc + 1) & 31, False), depth)
            wlen = min(max(abs(de), abs(df)), ANISO_CAP)
            w_raw = 1
            if wlen != 0:
                if minor_len == 0:
                    w_raw = aniso
                elif aniso >= 8 and wlen >= 8 * minor_len:
                    w_raw = 8
                elif aniso >= 4 and wlen >= 4 * minor_len:
                    w_raw = 4
                elif aniso >= 2 and wlen >= 2 * minor_len:
                    w_raw = 2
            w_taps = min(w_raw, budget)
            max_uv = max(1, budget // w_taps)
            uv_taps = max(1, min(taps, max_uv))
            rho = min(minor_len, wlen) if wlen != 0 else minor_len
            return True, uv_taps, w_taps, cos_q, sin_q, rho

        def layer_from_f32_bits(bits: int, count: int) -> int:
            sign = (bits >> 31) & 1
            exp = (bits >> 23) & 0xFF
            frac = bits & 0x7FFFFF
            if exp == 0xFF or exp >= 134:
                raise _Fault(FaultCode.PAGE_FAULT,
                             f"TEX array layer coordinate 0x{bits:08x} is "
                             "outside the image", lane)
            mant = frac if exp == 0 else (0x800000 | frac)
            sh = 133 if exp == 0 else (134 - exp)
            if sh >= 80:
                abs_floor = 0
                discarded = mant != 0
            else:
                abs_floor = mant >> sh
                discarded = (mant & ((1 << sh) - 1)) != 0
            q = -(abs_floor + (1 if discarded else 0)) if sign else abs_floor
            layer = (q + 32768) >> 16
            if layer < 0 or layer >= count:
                raise _Fault(FaultCode.PAGE_FAULT,
                             f"TEX array layer {layer} outside 0..{count - 1}",
                             lane)
            return layer

        def dir_magnitude(bits: int) -> int:
            exp = (bits >> 23) & 0xFF
            frac = bits & 0x7FFFFF
            if exp == 0xFF:
                return 0 if frac else 0x400000
            mant = frac if exp == 0 else (0x800000 | frac)
            shift = -133 if exp == 0 else exp - 134
            if shift >= 0:
                if shift > 22:
                    return 0x400000
                val = mant << shift
                return min(val, 0x400000)
            rs = -shift
            if rs > 63:
                rs = 63
            val = mant >> rs
            return min(val, 0x400000)

        def cube_map_dir(xb: int, yb: int, zb: int) -> tuple[int, int, int]:
            mx, my, mz = dir_magnitude(xb), dir_magnitude(yb), \
                dir_magnitude(zb)
            if (mx | my | mz) == 0:
                raise _Fault(FaultCode.PAGE_FAULT,
                             "cube direction is zero/NaN", lane)
            nx, ny, nz = bool(xb >> 31), bool(yb >> 31), bool(zb >> 31)
            if mx >= my and mx >= mz:
                face = 1 if nx else 0
                ma, sc_mag, sc_neg = mx, mz, (nz != (not nx))
                tc_mag, tc_neg = my, (ny != True)
            elif my >= mz:
                face = 3 if ny else 2
                ma, sc_mag, sc_neg = my, mx, nx
                tc_mag, tc_neg = mz, (nz != ny)
            else:
                face = 5 if nz else 4
                ma, sc_mag, sc_neg = mz, mx, (nx != nz)
                tc_mag, tc_neg = my, (not ny)

            def axis_q16(mag: int, neg: bool) -> int:
                signed_sc = -mag if neg else mag
                return ((ma + signed_sc) << 15) // ma
            return face, axis_q16(sc_mag, sc_neg), axis_q16(tc_mag, tc_neg)

        def cube_seamless_tap(face: int, x: int, y: int,
                              size: int) -> tuple[int, int, int]:
            """G6.6n exact seamless cube tap mapping (same contract as
            backend.hpp texture_cube_seamless_tap and the RTL table)."""
            m = size - 1
            f, cx, cy = face, x, y
            for _ in range(6):
                if 0 <= cx < size and 0 <= cy < size:
                    break
                side = 0 if cx < 0 else (1 if cx >= size else
                                         (2 if cy < 0 else 3))
                if f == 0:
                    if side == 0: nf, nx, ny = 4, m, cy
                    elif side == 1: nf, nx, ny = 5, 0, cy
                    elif side == 2: nf, nx, ny = 2, m, m - cx
                    else: nf, nx, ny = 3, m, cx
                elif f == 1:
                    if side == 0: nf, nx, ny = 5, m, cy
                    elif side == 1: nf, nx, ny = 4, 0, cy
                    elif side == 2: nf, nx, ny = 2, 0, cx
                    else: nf, nx, ny = 3, 0, m - cx
                elif f == 2:
                    if side == 0: nf, nx, ny = 1, cy, 0
                    elif side == 1: nf, nx, ny = 0, m - cy, 0
                    elif side == 2: nf, nx, ny = 5, m - cx, 0
                    else: nf, nx, ny = 4, cx, 0
                elif f == 3:
                    if side == 0: nf, nx, ny = 1, m - cy, m
                    elif side == 1: nf, nx, ny = 0, cy, m
                    elif side == 2: nf, nx, ny = 4, cx, m
                    else: nf, nx, ny = 5, m - cx, m
                elif f == 4:
                    if side == 0: nf, nx, ny = 1, m, cy
                    elif side == 1: nf, nx, ny = 0, 0, cy
                    elif side == 2: nf, nx, ny = 2, cx, m
                    else: nf, nx, ny = 3, cx, 0
                else:
                    if side == 0: nf, nx, ny = 0, m, cy
                    elif side == 1: nf, nx, ny = 1, 0, cy
                    elif side == 2: nf, nx, ny = 2, m - cx, 0
                    else: nf, nx, ny = 3, m - cx, m
                f, cx, cy = nf, nx, ny
            return f, cx, cy

        def reduce_texels(vals, is_max: bool):
            out = list(vals[0])
            for v in vals[1:]:
                for ch in range(4):
                    if is_max:
                        if v[ch] > out[ch]:
                            out[ch] = v[ch]
                    elif v[ch] < out[ch]:
                        out[ch] = v[ch]
            return tuple(out)

        def wrap_index(i: int, n: int, mode: int) -> int:
            if mode == 1:
                return i % n
            return clamp_index(i, n)

        def cube_tap_xy(raw: int, n: int, mode: int) -> tuple[int, bool]:
            return (wrap_index(raw, n, mode),
                    mode == 3 and (raw < 0 or raw >= n))

        def border_tap8() -> tuple[int, int, int, int]:
            if compare:
                white = border_mode == 2
                if fmt == 15:
                    raw = _f32_bits(1.0) if white else 0
                else:
                    raw = cmp_max if white else 0
                b = cmp_bit(raw, ref_bits, ref_float)
                return (b, b, b, b)
            if integer:
                if border_mode == 2:
                    return (1, 1, 1, 1)
                return (0, 0, 0, 0 if border_mode == 0 else 1)
            if border_mode == 2:
                return (255, 255, 255, 255)
            return (0, 0, 0, 0 if border_mode == 0 else 255)

        def sample_level(i: int, qu: int, qv: int, lane: int,
                         layer: int, linear: bool,
                         du: int = 0, dv: int = 0,
                         qw: int = 0,
                         dw: int = 0) -> tuple[int, int, int, int]:
            w, h = level_dims(i)
            if volume:
                d = level_depth(i)
                sx = qu * w + du
                sy = qv * h + dv
                sz = qw * d + dw
                if not linear:
                    rx = sx >> 16
                    ry = sy >> 16
                    rz = sz >> 16
                    if ((wrap_u == 3 and (rx < 0 or rx >= w)) or
                            (wrap_v == 3 and (ry < 0 or ry >= h)) or
                            (wrap_w == 3 and (rz < 0 or rz >= d))):
                        return border_tap8()
                    x = wrap_index(rx, w, wrap_u)
                    y = wrap_index(ry, h, wrap_v)
                    z = wrap_index(rz, d, wrap_w)
                    if compare:
                        b = cmp_bit(texel_raw(i, x, y, lane, 0, z),
                                    ref_bits, ref_float)
                        return (b, b, b, b)
                    return texel(i, x, y, lane, 0, z)
                fxs = sx - 32768
                fys = sy - 32768
                fzs = sz - 32768
                x0 = fxs >> 16
                y0 = fys >> 16
                z0 = fzs >> 16
                tx = fxs & 0xFFFF
                ty = fys & 0xFFFF
                tz = fzs & 0xFFFF

                def tap_at_raw(rx: int, ry: int, rz: int):
                    if ((wrap_u == 3 and (rx < 0 or rx >= w)) or
                            (wrap_v == 3 and (ry < 0 or ry >= h)) or
                            (wrap_w == 3 and (rz < 0 or rz >= d))):
                        return border_tap8()
                    x = wrap_index(rx, w, wrap_u)
                    y = wrap_index(ry, h, wrap_v)
                    z = wrap_index(rz, d, wrap_w)
                    if compare:
                        b = cmp_bit(texel_raw(i, x, y, lane, 0, z),
                                    ref_bits, ref_float)
                        return (b, b, b, b)
                    return texel(i, x, y, lane, 0, z)

                if reduction != 0:
                    taps = [tap_at_raw(x0, y0, z0)]
                    if tx != 0:
                        taps.append(tap_at_raw(x0 + 1, y0, z0))
                    if ty != 0:
                        taps.append(tap_at_raw(x0, y0 + 1, z0))
                    if tx != 0 and ty != 0:
                        taps.append(tap_at_raw(x0 + 1, y0 + 1, z0))
                    if tz != 0:
                        taps.append(tap_at_raw(x0, y0, z0 + 1))
                        if tx != 0:
                            taps.append(tap_at_raw(x0 + 1, y0, z0 + 1))
                        if ty != 0:
                            taps.append(tap_at_raw(x0, y0 + 1, z0 + 1))
                        if tx != 0 and ty != 0:
                            taps.append(tap_at_raw(x0 + 1, y0 + 1, z0 + 1))
                    return reduce_texels(taps, reduction == 2)

                def bilin_slice(z: int) -> tuple[int, int, int, int]:
                    c00 = tap_at_raw(x0, y0, z)
                    c10 = tap_at_raw(x0 + 1, y0, z)
                    c01 = tap_at_raw(x0, y0 + 1, z)
                    c11 = tap_at_raw(x0 + 1, y0 + 1, z)
                    vals = []
                    for ch in range(4):
                        h0 = c00[ch] * (65536 - tx) + c10[ch] * tx
                        h1 = c01[ch] * (65536 - tx) + c11[ch] * tx
                        val = h0 * (65536 - ty) + h1 * ty
                        vals.append((val + (1 << 31)) >> 32)
                    return tuple(vals)  # type: ignore[return-value]

                b0 = bilin_slice(z0)
                b1 = bilin_slice(z0 + 1)
                return tuple(
                    (b0[ch] * (65536 - tz) + b1[ch] * tz + 32768) >> 16
                    for ch in range(4))  # type: ignore[return-value]
            sx = qu * w + du
            sy = qv * h + dv
            cube_face = layer % 6 if cube else 0
            cube_base = layer - cube_face if cube else layer

            def tap_addr(tx: int, ty: int) -> tuple[int, int, int]:
                if cube and not cube_non_seamless:
                    nf, mx, my = cube_seamless_tap(cube_face, tx, ty, w)
                    return mx, my, cube_base + nf
                return (wrap_index(tx, w, wrap_u),
                        wrap_index(ty, h, wrap_v), layer)

            def tap_xy(tx: int, ty: int):
                if (not cube or cube_non_seamless) and (
                        (wrap_u == 3 and (tx < 0 or tx >= w)) or
                        (wrap_v == 3 and (ty < 0 or ty >= h))):
                    return border_tap8()
                xx, yy, tl = tap_addr(tx, ty)
                if compare:
                    b = cmp_bit(texel_raw(i, xx, yy, lane, tl), ref_bits,
                                ref_float)
                    return (b, b, b, b)
                return texel(i, xx, yy, lane, tl)

            if not linear:
                return tap_xy(sx >> 16, sy >> 16)
            fxs = sx - 32768
            fys = sy - 32768
            x0 = fxs >> 16
            y0 = fys >> 16
            tx = fxs & 0xFFFF
            ty = fys & 0xFFFF
            c00 = tap_xy(x0, y0)
            c10 = tap_xy(x0 + 1, y0)
            c01 = tap_xy(x0, y0 + 1)
            c11 = tap_xy(x0 + 1, y0 + 1)
            if reduction != 0:
                taps = [c00]
                if tx != 0:
                    taps.append(c10)
                if ty != 0:
                    taps.append(c01)
                if tx != 0 and ty != 0:
                    taps.append(c11)
                return reduce_texels(taps, reduction == 2)
            out = []
            for ch in range(4):
                h0 = c00[ch] * (65536 - tx) + c10[ch] * tx
                h1 = c01[ch] * (65536 - tx) + c11[ch] * tx
                val = h0 * (65536 - ty) + h1 * ty
                out.append((val + (1 << 31)) >> 32)
            return tuple(out)  # type: ignore[return-value]

        def lod_from_rho(rho: int) -> int:
            return _lod_from_rho_q16(rho)

        def grad_rho(lane: int) -> int:
            vals = list(grad_components(lane))
            if volume:
                vals.append(scaled_deriv(
                    self._read_reg(warp, lane, inst.rc, False), depth))
                vals.append(scaled_deriv(
                    self._read_reg(warp, lane, (inst.rc + 1) & 31, False),
                    depth))
            return max(vals)

        def aniso_level(i: int, qu: int, qv: int, lane: int, layer: int,
                        ellipse: bool, cos_q: int, sin_q: int, uv_n: int,
                        linear: bool, w_n: int = 1,
                        qw: int = 0) -> tuple[int, int, int, int]:
            totals = [0, 0, 0, 0]
            minmax_vals = []
            for sw in range(w_n):
                dw = ellipse_offset(w_n, sw) if w_n > 1 else 0
                for idx in range(uv_n):
                    if ellipse:
                        off = ellipse_offset(uv_n, idx)
                        du, dv = rotate_offset(cos_q, sin_q, off)
                    else:
                        du, dv = fixed_offset(uv_n, idx), 0
                    s = sample_level(i, qu, qv, lane, layer, linear,
                                     du, dv, qw, dw)
                    if reduction != 0:
                        minmax_vals.append(s)
                    else:
                        for ch in range(4):
                            totals[ch] += s[ch]
            if reduction != 0:
                return reduce_texels(minmax_vals, reduction == 2)
            n = uv_n * w_n
            return tuple((totals[ch] + n // 2) // n
                         for ch in range(4))  # type: ignore[return-value]

        def outside01(x: float) -> bool:
            return not math.isfinite(x) or x < 0.0 or x > 1.0

        def border_rgba() -> tuple[int, int, int, int]:
            if compare:
                white = border_mode == 2
                if fmt == 15:
                    raw = _f32_bits(1.0) if white else 0
                else:
                    raw = cmp_max if white else 0
                b = cmp_bit(raw, ref_bits, ref_float)
                return (b, b, b, b)
            if integer:
                one = 1
                return (one, one, one, one) if border_mode == 2 else \
                    (0, 0, 0, (0 if border_mode == 0 else 1))
            one = _f32_bits(1.0)
            zero = _f32_bits(0.0)
            if border_mode == 2:
                return one, one, one, one
            return zero, zero, zero, (zero if border_mode == 0 else one)

        has_shader_bias = bool(inst.imm18 & 0x20)
        shader_bias_reg = inst.imm18 & 0x1F
        for lane in _lanes(mask):
            layer = 0
            cur_ms_sample = 0
            tld_border = False
            if tld:
                x = y = 0
                z = 0
                lod = 0
                if has_shader_bias:
                    lod = isa.sign_extend(
                        self._read_reg(warp, lane, shader_bias_reg, False),
                        32)
                if lod < 0 or lod >= mips:
                    raise _Fault(FaultCode.PAGE_FAULT,
                                 f"TLD lod {lod} outside 0..{mips - 1}",
                                 lane)
                lw, lh = level_dims(lod)
                ld = level_depth(lod) if volume else 1
                if cube:
                    tap = isa.sign_extend(
                        self._read_reg(warp, lane, inst.ra + 2,
                                       inst.ra_uni), 32)
                    if tap == 4:
                        # Bounded cube/cube-array integer texel fetch:
                        # ra+0/1 signed (u,v), ra+6 signed flattened face/
                        # layer selector (0..5 cube, 0..6N-1 cube array).
                        x = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra,
                                           inst.ra_uni), 32)
                        y = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 1,
                                           inst.ra_uni), 32)
                        layer = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 6,
                                           inst.ra_uni), 32)
                        if layer < 0 or layer >= layer_count:
                            raise _Fault(FaultCode.PAGE_FAULT,
                                         f"cube TLD layer {layer} outside "
                                         f"0..{layer_count - 1}", lane)
                        if x < 0 or y < 0 or x >= lw or y >= lh:
                            raise _Fault(FaultCode.PAGE_FAULT,
                                         f"TLD texel ({x},{y}) outside "
                                         f"{lw}x{lh}", lane)
                    else:
                        if tap < 0 or tap > 3:
                            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                         f"cube TLD selector {tap} is "
                                         "outside 0..3 or 4 (texel fetch)",
                                         lane)
                        u_bits = (self._read_reg(warp, lane, inst.ra,
                                                 inst.ra_uni) & MASK32)
                        v_bits = (self._read_reg(warp, lane, inst.ra + 1,
                                                 inst.ra_uni) & MASK32)
                        z_bits = (self._read_reg(warp, lane, inst.ra + 6,
                                                 inst.ra_uni) & MASK32)
                        face, cube_sq, cube_tq = cube_map_dir(
                            u_bits, v_bits, z_bits)
                        cube_base = 0
                        if arrayed:
                            cube_index = isa.sign_extend(
                                self._read_reg(warp, lane, inst.ra + 7,
                                               inst.ra_uni), 32)
                            cube_count = layer_count // 6
                            if cube_index < 0 or cube_index >= cube_count:
                                raise _Fault(FaultCode.PAGE_FAULT,
                                             f"TLD cube array index "
                                             f"{cube_index} outside 0.."
                                             f"{cube_count - 1}", lane)
                            cube_base = cube_index * 6
                        x0 = (cube_sq * lw - 32768) // 65536
                        y0 = (cube_tq * lw - 32768) // 65536
                        ddx, ddy = ((0, 1), (1, 1), (1, 0), (0, 0))[tap]
                        if cube_non_seamless:
                            x, bx = cube_tap_xy(x0 + ddx, lw, wrap_u)
                            y, by = cube_tap_xy(y0 + ddy, lw, wrap_v)
                            tld_border = bx or by
                            layer = cube_base + face
                        else:
                            nf, mx, my = cube_seamless_tap(
                                face, x0 + ddx, y0 + ddy, lw)
                            x, y = mx, my
                            layer = cube_base + nf
                else:
                    x = isa.sign_extend(
                        self._read_reg(warp, lane, inst.ra, inst.ra_uni), 32)
                    y = isa.sign_extend(
                        self._read_reg(warp, lane, inst.ra + 1,
                                       inst.ra_uni), 32)
                    if volume:
                        z = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 7,
                                           inst.ra_uni), 32)
                        if z < 0 or z >= ld:
                            raise _Fault(FaultCode.PAGE_FAULT,
                                         f"TLD z {z} outside 0..{ld - 1}",
                                         lane)
                    elif arrayed:
                        layer = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 7,
                                           inst.ra_uni), 32)
                        if layer < 0 or layer >= layer_count:
                            raise _Fault(FaultCode.PAGE_FAULT,
                                         f"TLD layer {layer} outside 0.."
                                         f"{layer_count - 1}", lane)
                    elif ms:
                        cur_ms_sample = isa.sign_extend(
                            self._read_reg(warp, lane, inst.ra + 7,
                                           inst.ra_uni), 32)
                        if cur_ms_sample < 0 or cur_ms_sample >= ms_samples:
                            raise _Fault(FaultCode.PAGE_FAULT,
                                         f"TLD sample index {cur_ms_sample} "
                                         f"outside 0..{ms_samples - 1}", lane)
                    if x < 0 or y < 0 or x >= lw or y >= lh:
                        raise _Fault(FaultCode.PAGE_FAULT,
                                     f"TLD texel ({x},{y}) outside "
                                     f"{lw}x{lh}", lane)
                if tld_border:
                    if raw_depth_tld:
                        white = border_mode == 2
                        if fmt == 15:
                            raw = _f32_bits(1.0) if white else 0
                        else:
                            raw = cmp_max if white else 0
                        out = [raw, 0, 0, _f32_bits(1.0)]
                    else:
                        out = list(border_rgba())
                elif input_ds_fmt:
                    addr = texel_addr(lod, x, y, layer, z)
                    if addr < 0 or addr + bpp > len(self.memory):
                        raise _Fault(
                            FaultCode.PAGE_FAULT,
                            f"TEX depth/stencil input texel ({x},{y}) is "
                            "outside memory", lane)
                    if fmt == 123:
                        out = [self.memory[addr], 0, 0, 1]
                    elif fmt == 125:
                        out = [self.memory[addr + 3], 0, 0, 1]
                    elif fmt == 127:
                        out = [self.memory[addr + 4], 0, 0, 1]
                    elif fmt == 120:
                        raw = int.from_bytes(
                            self.memory[addr:addr + 2], "little")
                        out = [_unorm_raw_to_f32_bits(raw, 16), 0, 0,
                               0x3F800000]
                    elif fmt in (121, 126):
                        raw = int.from_bytes(
                            self.memory[addr:addr + 4], "little")
                        out = [raw, 0, 0, 0x3F800000]
                    else:
                        raw = (int.from_bytes(
                            self.memory[addr:addr + 4], "little") &
                            0xFFFFFF)
                        out = [_unorm_raw_to_f32_bits(raw, 24), 0, 0,
                               0x3F800000]
                elif raw_depth_tld:
                    raw = texel_raw(lod, x, y, lane, layer, z)
                    out = [raw, 0, 0, _f32_bits(1.0)]
                else:
                    c = texel(lod, x, y, lane, layer, z)
                    if astc_hdr_f16:
                        out = [astc.half_to_f32_bits(v) for v in c]
                    else:
                        out = [encode(v) for v in c]
            else:
                u_bits = (
                    self._read_reg(warp, lane, inst.ra, inst.ra_uni) & MASK32)
                v_bits = (
                    self._read_reg(warp, lane, inst.ra + 1,
                                   inst.ra_uni) & MASK32)
                u = _f32(u_bits)
                v = _f32(v_bits)
                w_bits = lane_bits = 0
                w_f = 0.0
                if volume:
                    w_bits = (self._read_reg(warp, lane, inst.ra + 7,
                                             inst.ra_uni) & MASK32)
                    w_f = _f32(w_bits)
                cube_qu = cube_qv = 0
                if cube:
                    z_bits = (
                        self._read_reg(warp, lane, inst.ra + 6,
                                       inst.ra_uni) & MASK32)
                    face, cube_qu, cube_qv = cube_map_dir(
                        u_bits, v_bits, z_bits)
                    if arrayed:
                        layer_bits = (
                            self._read_reg(warp, lane, inst.ra + 7,
                                           inst.ra_uni) & MASK32)
                        cube_index = layer_from_f32_bits(
                            layer_bits, layer_count // 6)
                        layer = face + cube_index * 6
                    else:
                        layer = face
                elif arrayed:
                    layer_bits = (
                        self._read_reg(warp, lane, inst.ra + 7,
                                       inst.ra_uni) & MASK32)
                    layer = layer_from_f32_bits(layer_bits, layer_count)
                if compare:
                    if cube_grad:
                        ref_bits = (self._read_reg(warp, lane, inst.rc,
                                                   False) & MASK32)
                    else:
                        ref_reg = inst.ra + (6 if grad else (3 if txl else 2))
                        ref_bits = (self._read_reg(warp, lane, ref_reg,
                                                   inst.ra_uni) & MASK32)
                    ref_float = _f32(ref_bits)
                if astc_hdr_f16 and not cube and (
                        (wrap_u == 3 and outside01(u)) or
                        (wrap_v == 3 and outside01(v)) or
                        (volume and wrap_w == 3 and outside01(w_f))):
                    if compare:
                        out = [encode(v) for v in border_rgba()]
                    else:
                        out = list(border_rgba())
                elif astc_hdr_f16:
                    quh = coord_q16(u, wrap_u)
                    qvh = coord_q16(v, wrap_v)
                    xh = clamp_index((quh * width) >> 16, width)
                    yh = clamp_index((qvh * height) >> 16, height)
                    ch = texel(0, xh, yh, lane, 0)
                    out = [astc.half_to_f32_bits(v) for v in ch]
                else:
                    qu = cube_qu if cube else coord_q16(u, wrap_u)
                    qv = cube_qv if cube else coord_q16(v, wrap_v)
                    qw = coord_q16(w_f, wrap_w) if volume else 0
                    lodf = 0.0
                    magnify = True
                    if txl:
                        lodf = _f32(self._read_reg(warp, lane, inst.ra + 2,
                                                   inst.ra_uni))
                        if not math.isfinite(lodf):
                            lodf = 0.0
                        magnify = lodf <= 0.0
                    lodf = min(max(lodf, 0.0), 32.0)
                    ellipse_en, aniso_uv, aniso_w, aniso_cos, aniso_sin, \
                        aniso_rho = grad_info(lane)
                    if grad:
                        if aniso <= 1:
                            magnify = grad_rho(lane) <= (1 << 16)
                        else:
                            def g_mag(regidx: int, dim: int) -> int:
                                bits = self._read_reg(
                                    warp, lane, regidx, False)
                                return abs(scaled_deriv_signed(bits, dim))
                            maxd = max(g_mag(inst.ra + 2, width),
                                       g_mag(inst.ra + 3, height),
                                       g_mag(inst.ra + 4, width),
                                       g_mag(inst.ra + 5, height))
                            if volume:
                                maxd = max(
                                    maxd,
                                    g_mag(inst.rc, depth),
                                    g_mag((inst.rc + 1) & 31, depth))
                            magnify = maxd <= (1 << 16)
                        lq = lod_from_rho(aniso_rho)
                    else:
                        lq = int(math.floor(lodf * 65536.0))
                    if has_shader_bias:
                        bx = _f32(self._read_reg(
                            warp, lane, shader_bias_reg, False) & MASK32)
                        if math.isnan(bx):
                            bq = 0
                        else:
                            bx = min(max(bx, -16.0), 16.0)
                            bq = int(math.floor(bx * 65536.0))
                        lq += bq
                    lq += lod_bias_q44 * 4096
                    max_lq16 = (mips - 1) << 16
                    lo = min(min_lod_q8 << 8, max_lq16)
                    hi = min(max_lod_q8 << 8, max_lq16)
                    lq = min(max(lq, min(lo, hi)), hi)
                    eff_linear = mag_linear if magnify else min_linear
                    if magnify:
                        # Anisotropic multi-tap reconstruction applies only
                        # during minification; magnification collapses to the
                        # single mag-filtered lookup.
                        ellipse_en = False
                        aniso_uv = 1
                        aniso_w = 1
                        aniso_cos = 65536
                        aniso_sin = 0
                    if trilinear:
                        a = lq >> 16
                        wgt = lq & 0xFFFF
                        b = min(a + 1, mips - 1)
                        if a == b:
                            wgt = 0
                        ca = aniso_level(a, qu, qv, lane, layer,
                                         ellipse_en, aniso_cos, aniso_sin,
                                         aniso_uv, eff_linear, aniso_w, qw)
                        cb = aniso_level(b, qu, qv, lane, layer,
                                         ellipse_en, aniso_cos, aniso_sin,
                                         aniso_uv, eff_linear, aniso_w, qw)
                        if reduction != 0:
                            if wgt == 0:
                                c = ca
                            elif reduction == 1:
                                c = tuple(min(ca[ch], cb[ch])
                                          for ch in range(4))
                            else:
                                c = tuple(max(ca[ch], cb[ch])
                                          for ch in range(4))
                        else:
                            c = tuple(
                                (ca[ch] * (65536 - wgt) + cb[ch] * wgt +
                                 32768) >> 16
                                for ch in range(4))  # type: ignore[assignment]
                    else:
                        mip = min((lq + 0x8000) >> 16, mips - 1)
                        c = aniso_level(mip, qu, qv, lane, layer,
                                        ellipse_en, aniso_cos, aniso_sin,
                                        aniso_uv, eff_linear, aniso_w, qw)
                    if astc_hdr_f16:
                        out = [astc.half_to_f32_bits(v) for v in c]
                    else:
                        out = [encode(v) for v in c]
            # Apply the VkImageView component mapping to the final sample.
            # Raw-depth TLD bypasses the swizzle so the compiler can compare
            # the unswizzled depth word and apply the view mapping to the
            # DrefGather compare result.
            swz = [(swizzle_word >> (3 * i)) & 7 for i in range(4)]
            if swz != [0, 0, 0, 0] and not raw_depth_tld:
                src = list(out)
                for ch, code in enumerate(swz):
                    if code == 1:
                        out[ch] = 0
                    elif code == 2:
                        out[ch] = 1 if integer else _f32_bits(1.0)
                    elif 3 <= code <= 6:
                        out[ch] = src[code - 3]
            for n in range(4):
                self._write_reg(warp, lane, inst.rd + n, out[n])

    # -- warp MMA ---------------------------------------------------------
    def _exec_mma(self, warp: _Warp, inst: isa.Instruction,
                  mask: int) -> None:
        """Warp-level MMA: D = C + A @ B using the lane-linear fragments.

        The fragment is warp-wide and must come from a full 32-lane warp; the
        predicate mask only controls which lanes update their D registers.
        """
        op = inst.op_base
        if op == isa.MMA_OPS_INT8:
            a_regs = mma.INT8_A_REGS
            b_regs = mma.INT8_B_REGS
        elif op == isa.MMA_OPS_F16:
            a_regs = mma.F16_A_REGS
            b_regs = mma.F16_B_REGS
        else:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"MMA opcode {op} is not supported "
                         "(only MMA.M16N8K16 and .F16)")
        if warp.nlanes != 32:
            raise _Fault(
                FaultCode.ILLEGAL_INSTRUCTION,
                "MMA needs a full 32-lane warp "
                f"(this warp has {warp.nlanes} lanes)")
        if inst.ra_uni or inst.rb_uni or inst.rd_uni:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "MMA fragment bases must be per-lane GPRs")
        if (inst.ra + mma.A_BLOCK > 32 or inst.rb + mma.B_BLOCK > 32 or
                inst.rc + mma.D_BLOCK > 32 or inst.rd + mma.D_BLOCK > 32):
            raise _Fault(
                FaultCode.ILLEGAL_INSTRUCTION,
                "MMA register block out of range "
                f"(A R{inst.ra}..R{inst.ra + mma.A_BLOCK - 1}, "
                f"B R{inst.rb}..R{inst.rb + mma.B_BLOCK - 1}, "
                f"C R{inst.rc}..R{inst.rc + mma.D_BLOCK - 1}, "
                f"D R{inst.rd}..R{inst.rd + mma.D_BLOCK - 1})")

        a_frag = [[warp.gpr[lane][inst.ra + w] for w in range(a_regs)]
                  for lane in range(32)]
        b_frag = [[warp.gpr[lane][inst.rb + w] for w in range(b_regs)]
                  for lane in range(32)]
        c_frag = [[warp.gpr[lane][inst.rc + w] for w in range(mma.D_BLOCK)]
                  for lane in range(32)]
        if op == isa.MMA_OPS_INT8:
            d_frag = mma.int8_mma(a_frag, b_frag, c_frag)
        else:
            d_frag = mma.f16_mma(a_frag, b_frag, c_frag)
        for lane in _lanes(mask):
            for w in range(mma.D_BLOCK):
                self._write_reg(warp, lane, inst.rd + w, d_frag[lane][w])

    # -- G1.4 scoped-memory class-7 forms ---------------------------------
    def _exec_scoped_mem(self, warp: _Warp, inst: isa.Instruction,
                         mask: int) -> None:
        """Scoped loads/stores/atomics (docs/16-aisa-v2.md §5.3-5.4).

        The reference emulator has one sequentially consistent, single-copy
        atomic memory shared by every warp and workgroup.  Scope and order are
        decoded and validated, but in an SC model they add no further
        guarantee and remove none; a weak/TSO memory system is not modeled
        (docs/16 §5.4).
        """
        op = inst.op_base
        lane = next(_lanes(mask), None)
        if inst.sat:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "scoped memory instruction has the reserved .SAT bit "
                         "set", lane)
        scope = isa.scoped_scope(inst)
        order = isa.scoped_order(inst)
        if scope > isa.SCOPE_SYS:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"memory scope {scope} is not CTA/GPU/SYS", lane)
        if op in (16, 17):
            # A plain load can only be relaxed or acquire; a plain store can
            # only be relaxed or release.  ACQ_REL is an RMW order.
            if op == 16 and order not in (isa.ORDER_RELAXED, isa.ORDER_ACQ):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "LDG order must be RELAXED or ACQ", lane)
            if op == 17 and order not in (isa.ORDER_RELAXED, isa.ORDER_REL):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "STG order must be RELAXED or REL", lane)
            if inst.rd_uni or inst.rc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "scoped load/store reserved field is non-zero",
                             lane)
            if op == 17 and inst.rd:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "scoped store has a non-zero rd field", lane)
        else:
            if inst.imm18 >> 3:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "atomic immediate byte offset must be zero", lane)
            if inst.typ not in (isa.TYP_U32, isa.TYP_S32, isa.TYP_U64):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "scoped atomics support only 32/64-bit integer "
                             "widths", lane)
            size, _ = self._mem_type(inst.typ)
            if size == 16:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "128-bit atomics are not modeled", lane)
            if op in (18, 20) and inst.rd_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "scoped atomic destination must be a GPR", lane)
            if op == 19 and (inst.rd or inst.rd_uni):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "scoped RED has no destination register", lane)
        # The memory work itself is exactly the v1 operation at the same
        # address/width/selector; only ordering metadata differs.
        mapped_op = {16: 0, 17: 1, 18: 11, 19: 10, 20: 12}[op]
        self._exec_mem(warp, inst.replace(op=mapped_op), mask)

    # -- v2-L 128-bit reference slice -------------------------------------
    def _check_long_reserved(self, warp: _Warp, inst: isa.LongInstruction) -> None:
        """Reject the v2-L fields reserved by the reference slice (§7.4)."""
        if inst.round or inst.cacheop or inst.aux or inst.absneg:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved v2-L field is non-zero (round/cacheop/aux/"
                         "absneg)")
        allowed = (isa.V2L_CLASS_ALU, isa.V2L_CLASS_MEM,
                   isa.V2L_CLASS_VECTOR)
        if warp.uniform_regs >= 64:
            allowed = allowed + (isa.V2L_CLASS_UNIFORM,)
        if inst.vcls not in allowed:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"v2-L class {inst.vcls} is not implemented")
        if inst.vcls != isa.V2L_CLASS_UNIFORM:
            for name, index in (("rd", inst.rd), ("ra", inst.ra),
                                ("rb", inst.rb), ("rc", inst.rc)):
                if index >= warp.gprs:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 f"v2-L {name} field R{index} is outside "
                                 f"R0..R{warp.gprs - 1}")

    def _read_vreg(self, warp: _Warp, lane: int, index: int) -> int:
        """Read the 128-bit vector view ``V(index/4)`` as a little-endian int."""
        if index & 3 or index > warp.gprs - 4:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"vector base R{index} is not an aligned 4-register "
                         f"group (V0..V15)", lane)
        value = 0
        for i in range(4):
            value |= self._read_reg(warp, lane, index + i, False) << (32 * i)
        return value

    def _write_vreg(self, warp: _Warp, lane: int, index: int,
                    value: int) -> None:
        if index & 3 or index > warp.gprs - 4:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"vector base R{index} is not an aligned 4-register "
                         f"group (V0..V15)", lane)
        value &= (1 << 128) - 1
        for i in range(4):
            self._write_reg(warp, lane, index + i,
                            (value >> (32 * i)) & MASK32)

    @staticmethod
    def _vec_add(a: int, b: int, subtract: bool = False) -> int:
        out = 0
        for i in range(4):
            lane_a = (a >> (32 * i)) & MASK32
            lane_b = (b >> (32 * i)) & MASK32
            lane_r = ((lane_a - lane_b) if subtract else (lane_a + lane_b))
            out |= (lane_r & MASK32) << (32 * i)
        return out

    def _exec_long(self, warp: _Warp, inst: isa.LongInstruction,
                   mask: int) -> None:
        """Execute one v2-L 128-bit reference-slice instruction."""
        if inst.vcls == isa.V2L_CLASS_ALU:
            self._exec_long_alu(warp, inst, mask)
            return
        if inst.vcls == isa.V2L_CLASS_VECTOR:
            self._exec_long_vector(warp, inst, mask)
            return
        if inst.vcls == isa.V2L_CLASS_MEM:
            self._exec_long_mem(warp, inst, mask)
            return
        if inst.vcls == isa.V2L_CLASS_UNIFORM:
            self._exec_long_uniform(warp, inst)
            return
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"v2-L class {inst.vcls} is not implemented")

    def _exec_long_alu(self, warp: _Warp, inst: isa.LongInstruction,
                       mask: int) -> None:
        if inst.scope or inst.flags:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved v2-L ALU scope/flags field is non-zero")
        if inst.typ != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"v2-L ALU type {inst.typ} is not implemented; "
                         f"the reference slice defines .S32 (0)")
        op = inst.vop
        if op in (0, 1, 2):
            if inst.rc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved v2-L ALU rc field is non-zero")
            for lane in _lanes(mask):
                a = self._read_reg(warp, lane, inst.ra, False)
                b = self._read_reg(warp, lane, inst.rb, False)
                if op == 0:
                    value = (a + b) & MASK32
                elif op == 1:
                    value = (a - b) & MASK32
                else:
                    value = (a * b) & MASK32
                self._write_reg(warp, lane, inst.rd, value)
            return
        if op == 3:  # MOV.S32 Rd, imm32
            if inst.ra or inst.rb or inst.rc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved v2-L MOV field is non-zero")
            value = inst.imm32 & MASK32
            for lane in _lanes(mask):
                self._write_reg(warp, lane, inst.rd, value)
            return
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"v2-L ALU opcode {op} is not defined")

    def _exec_long_vector(self, warp: _Warp, inst: isa.LongInstruction,
                          mask: int) -> None:
        if inst.scope or inst.flags:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved v2-L vector scope/flags field is non-zero")
        if inst.rc:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved v2-L vector rc field is non-zero")
        op = inst.vop
        if op == 0:  # VMOV.128
            if inst.typ != isa.TYP_128:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"VMOV.128 needs type .128 (7), got {inst.typ}")
            for lane in _lanes(mask):
                self._write_vreg(warp, lane, inst.rd,
                                 self._read_vreg(warp, lane, inst.ra))
            return
        if op in (1, 2):  # VADD/VSUB.S32x4
            if inst.typ != 0:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"VADD/VSUB.S32x4 needs type .S32x4 (0), "
                             f"got {inst.typ}")
            for lane in _lanes(mask):
                a = self._read_vreg(warp, lane, inst.ra)
                b = self._read_vreg(warp, lane, inst.rb)
                self._write_vreg(warp, lane, inst.rd,
                                 self._vec_add(a, b, subtract=(op == 2)))
            return
        if op in (3, 4, 5):  # VAND/VOR/VXOR.128
            if inst.typ != isa.TYP_128:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"VAND/VOR/VXOR.128 needs type .128 (7), "
                             f"got {inst.typ}")
            for lane in _lanes(mask):
                a = self._read_vreg(warp, lane, inst.ra)
                b = self._read_vreg(warp, lane, inst.rb)
                if op == 3:
                    value = a & b
                elif op == 4:
                    value = a | b
                else:
                    value = a ^ b
                self._write_vreg(warp, lane, inst.rd, value)
            return
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"v2-L vector opcode {op} is not defined")

    def _exec_long_uniform(self, warp: _Warp,
                           inst: isa.LongInstruction) -> None:
        """Execute one v2-L UNIFORM class instruction on the per-warp UR file.

        The opt-in 64+ uniform profile exposes MOV immediate and the eight
        scalar uniform ALU ops once per warp (not per lane).  UR0 stays
        hardwired zero; all other fields are validated loudly.
        """
        if warp.uniform_regs < 64:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "v2-L UNIFORM class requires a 64+ uniform register profile")
        if inst.pe or inst.pi or inst.pred:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "v2-L UNIFORM is not predicable")
        if inst.round or inst.cacheop or inst.aux or inst.absneg:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved v2-L UNIFORM field is non-zero")
        for name, index in (("rd", inst.rd), ("ra", inst.ra),
                            ("rb", inst.rb), ("rc", inst.rc)):
            if index >= warp.uniform_regs:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"v2-L UNIFORM {name} UR{index} is out of range")
        if inst.scope or inst.flags or inst.typ != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "bad v2-L UNIFORM scope/flags/type field")
        op = inst.vop
        if op == 0:  # UMOV.S32 URd, imm32
            if inst.ra or inst.rb or inst.rc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved UMOV.S32 field is non-zero")
            if inst.rd != 0:
                warp.ur[inst.rd] = inst.imm32 & MASK32
            return
        if op > 9:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"v2-L UNIFORM opcode {op} is not defined")
        if inst.rc != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved v2-L UNIFORM rc field is non-zero")
        if op == 9:
            if inst.rb != 0:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved UCOPY.S32 rb field is non-zero")
            if inst.rd != 0:
                warp.ur[inst.rd] = 0 if inst.ra == 0 else warp.ur[inst.ra]
            return
        a = 0 if inst.ra == 0 else warp.ur[inst.ra]
        b = 0 if inst.rb == 0 else warp.ur[inst.rb]
        if op == 1:
            result = (a + b) & MASK32
        elif op == 2:
            result = (a - b) & MASK32
        elif op == 3:
            result = a & b
        elif op == 4:
            result = a | b
        elif op == 5:
            result = a ^ b
        elif op == 6:
            result = (a << (b & 31)) & MASK32
        elif op == 7:
            result = (a & MASK32) >> (b & 31)
        else:
            result = (isa.sign_extend(a, 32) >> (b & 31)) & MASK32
        if inst.rd != 0:
            warp.ur[inst.rd] = result

    def _exec_long_mem(self, warp: _Warp, inst: isa.LongInstruction,
                       mask: int) -> None:
        if inst.typ != isa.TYP_128:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"v2-L memory type {inst.typ} is not implemented; "
                         f"the reference slice defines .128 (7)")
        scope = inst.scope
        order = inst.flags
        if scope > isa.SCOPE_SYS:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         f"v2-L memory scope {scope} is not CTA/GPU/SYS")
        op = inst.vop
        if op == 0:  # VLD.128
            if order not in (isa.ORDER_RELAXED, isa.ORDER_ACQ):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "VLD.128 order must be RELAXED or ACQ")
            if inst.rb or inst.rc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved VLD.128 rb/rc field is non-zero")
            for lane in _lanes(mask):
                addr = self._long_address(warp, lane, inst)
                self._check_bounds(addr, 16, len(self.memory),
                                   "v2-L 128-bit load", lane)
                raw = int.from_bytes(bytes(self.memory[addr:addr + 16]),
                                     "little")
                self._write_vreg(warp, lane, inst.rd, raw)
            return
        if op == 1:  # VST.128
            if order not in (isa.ORDER_RELAXED, isa.ORDER_REL):
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "VST.128 order must be RELAXED or REL")
            if inst.rd or inst.rc:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved VST.128 rd/rc field is non-zero")
            for lane in _lanes(mask):
                addr = self._long_address(warp, lane, inst)
                self._check_bounds(addr, 16, len(self.memory),
                                   "v2-L 128-bit store", lane)
                value = self._read_vreg(warp, lane, inst.rb)
                self.memory[addr:addr + 16] = value.to_bytes(16, "little")
            return
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"v2-L MEM opcode {op} is not defined")

    def _long_address(self, warp: _Warp, lane: int,
                      inst: isa.LongInstruction) -> int:
        base = self._read_pair(warp, lane, inst.ra, False)
        return (base + isa.sign_extend(inst.imm32, 32)) & MASK64

    # -- v2 64-bit compatibility class ------------------------------------
    @staticmethod
    def _divrem64(a: int, b: int, signed: bool) -> tuple[int, int]:
        """Bounded 64-bit divide/remainder with deterministic corner cases."""
        a &= MASK64
        b &= MASK64
        if not signed:
            if b == 0:
                return MASK64, a
            return a // b, a % b
        sa = isa.sign_extend(a, 64)
        sb = isa.sign_extend(b, 64)
        if sb == 0:
            return MASK64, a
        if sa == -(1 << 63) and sb == -1:
            return (1 << 63), 0
        neg = (sa < 0) != (sb < 0)
        q = abs(sa) // abs(sb)
        if neg:
            q = -q
        r = sa - q * sb
        return q & MASK64, r & MASK64

    def _exec_sys_alu64(self, warp: _Warp, inst: isa.Instruction,
                        mask: int) -> None:
        """Class-7 64-bit integer ALU extension (docs/16 §9.9)."""
        op = inst.op_base
        first = next(_lanes(mask), None)
        imm_form = inst.imm_form
        if (inst.rd_uni or inst.sat or inst.abs_a or inst.neg_a or
                inst.abs_b or inst.neg_b):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved SYS 64-bit ALU field is non-zero", first)

        if op == 31:
            # Bounded wide-binary group (MUL/DIV/REM/MIN/MAX plus immediates).
            if imm_form:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "class-7 op 31 immediate-form bit is reserved",
                             first)
            if inst.typ > 1:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "WIDE64 typ[2:1] is reserved", first)
            kind = inst.rc & 0x0F
            imm_select = bool(inst.rc & 0x10)
            if kind > 4:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"WIDE64 selector {inst.rc} is reserved", first)
            if imm_select:
                if inst.rb != 0 or inst.rb_uni:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "WIDE64 immediate form requires rb = 0",
                                 first)
            else:
                if inst.imm18 != 0:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "reserved WIDE64 imm18 field is non-zero",
                                 first)
                self._check_alu64_pair(warp, inst.rb, inst.rb_uni,
                                       "WIDE64 rb", first)
            self._check_alu64_pair(warp, inst.rd, False, "WIDE64 rd", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni, "WIDE64 ra",
                                   first)
            unsigned = bool(inst.typ & 1)
            for lane in _lanes(mask):
                a = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                if imm_select:
                    b = isa.sign_extend(inst.imm18, 18) & MASK64
                else:
                    b = self._read_pair(warp, lane, inst.rb, inst.rb_uni)
                if kind == 0:  # MUL64
                    value = (a * b) & MASK64
                elif kind == 1:  # DIV64
                    value, _ = self._divrem64(a, b, not unsigned)
                elif kind == 2:  # REM64
                    _, value = self._divrem64(a, b, not unsigned)
                elif kind == 3:  # MIN64
                    if unsigned:
                        value = a if a <= b else b
                    else:
                        sa = isa.sign_extend(a, 64)
                        sb = isa.sign_extend(b, 64)
                        value = a if sa <= sb else b
                else:  # MAX64
                    if unsigned:
                        value = a if a >= b else b
                    else:
                        sa = isa.sign_extend(a, 64)
                        sb = isa.sign_extend(b, 64)
                        value = a if sa >= sb else b
                self._write_pair(warp, lane, inst.rd, value)
            return

        if inst.rc != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved SYS 64-bit ALU rc field is non-zero", first)
        sel = inst.imm18 & 0x7
        if op in (27, 29):
            if inst.imm18 >> 3:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved SYS 64-bit ALU selector field is "
                             "non-zero", first)
        elif op in (21, 22, 23, 24, 25, 26) and imm_form:
            pass  # imm18 is the signed immediate payload
        elif inst.imm18 != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved SYS 64-bit ALU imm18 field is non-zero",
                         first)

        if op == 27:  # SETP.NE/LT/LE/GT/GE64
            if inst.typ > 1:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "SETP64 typ[2:1] is reserved", first)
            if sel >= 5:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"SETP64 selector {sel} is reserved", first)
            if inst.rd >= 8:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "predicate destination P0..P7 only", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni,
                                   "SETP64 ra", first)
            self._check_alu64_pair(warp, inst.rb, inst.rb_uni,
                                   "SETP64 rb", first)
            unsigned = bool(inst.typ & 1)
            for lane in _lanes(mask):
                a = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                b = self._read_pair(warp, lane, inst.rb, inst.rb_uni)
                if unsigned:
                    sa, sb = a, b
                else:
                    sa = isa.sign_extend(a, 64)
                    sb = isa.sign_extend(b, 64)
                if sel == 0:
                    result = a != b
                elif sel == 1:
                    result = sa < sb
                elif sel == 2:
                    result = sa <= sb
                elif sel == 3:
                    result = sa > sb
                else:
                    result = sa >= sb
                self._set_pred(warp, lane, inst.rd, bool(result))
            return

        if inst.typ != 0:
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved SYS 64-bit ALU typ field is non-zero",
                         first)

        if op == 29:  # EXT64 group: SEXT/ZEXT/NEG/NOT
            if sel > 3:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             f"EXT64 selector {sel} is reserved", first)
            if inst.rb != 0 or inst.rb_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved SYS 64-bit ALU rb field is non-zero",
                             first)
            self._check_alu64_pair(warp, inst.rd, False, "EXT64 rd", first)
            if sel <= 1:
                self._check_alu64_scalar(inst.ra, inst.ra_uni, "EXT64 ra",
                                         first)
                for lane in _lanes(mask):
                    source = self._read_reg(warp, lane, inst.ra,
                                            inst.ra_uni)
                    if sel == 0:
                        value = isa.sign_extend(source, 32) & MASK64
                    else:
                        value = source & MASK32
                    self._write_pair(warp, lane, inst.rd, value)
            else:
                self._check_alu64_pair(warp, inst.ra, inst.ra_uni,
                                       "EXT64 pair ra", first)
                for lane in _lanes(mask):
                    a = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                    if sel == 2:
                        value = (-a) & MASK64
                    else:
                        value = (~a) & MASK64
                    self._write_pair(warp, lane, inst.rd, value)
            return

        if op == 30:  # MOV64
            if inst.rb != 0 or inst.rb_uni:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "reserved SYS 64-bit ALU rb field is non-zero",
                             first)
            self._check_alu64_pair(warp, inst.rd, False, "MOV64 rd", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni, "MOV64 ra",
                                   first)
            for lane in _lanes(mask):
                value = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                self._write_pair(warp, lane, inst.rd, value)
            return

        if op == 28:  # SEL64
            if inst.pe or inst.pi:
                raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                             "SEL64 uses pred as its selector and cannot be "
                             "predicated with PE/PI", first)
            self._check_alu64_pair(warp, inst.rd, False, "SEL64 rd", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni, "SEL64 ra",
                                   first)
            self._check_alu64_pair(warp, inst.rb, inst.rb_uni, "SEL64 rb",
                                   first)
            for lane in _lanes(mask):
                take_a = self._get_pred(warp, lane, inst.pred)
                value = self._read_pair(warp, lane, inst.ra if take_a
                                        else inst.rb,
                                        inst.ra_uni if take_a
                                        else inst.rb_uni)
                self._write_pair(warp, lane, inst.rd, value)
            return

        if op in (21, 22, 23):  # AND64 / OR64 / XOR64  (+ immediate form)
            self._check_alu64_pair(warp, inst.rd, False, "ALU64 rd", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni, "ALU64 ra",
                                   first)
            if imm_form:
                if inst.rb != 0 or inst.rb_uni:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "ALU64 immediate form requires rb = 0",
                                 first)
            else:
                self._check_alu64_pair(warp, inst.rb, inst.rb_uni,
                                       "ALU64 rb", first)
            imm64 = isa.sign_extend(inst.imm18, 18) & MASK64
            for lane in _lanes(mask):
                a = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                b = (imm64 if imm_form else
                     self._read_pair(warp, lane, inst.rb, inst.rb_uni))
                if op == 21:
                    value = a & b
                elif op == 22:
                    value = a | b
                else:
                    value = a ^ b
                self._write_pair(warp, lane, inst.rd, value)
            return

        if op in (24, 25, 26):  # SHL64 / SHR64 / SAR64 (+ immediate form)
            self._check_alu64_pair(warp, inst.rd, False, "ALU64 rd", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni, "ALU64 ra",
                                   first)
            if imm_form:
                if inst.rb != 0 or inst.rb_uni:
                    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                                 "ALU64 immediate shift requires rb = 0",
                                 first)
            else:
                self._check_alu64_scalar(inst.rb, inst.rb_uni, "ALU64 rb",
                                         first)
            for lane in _lanes(mask):
                a = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                count = (inst.imm18 & 63) if imm_form else (
                    self._read_reg(warp, lane, inst.rb, inst.rb_uni) & 63)
                if op == 24:
                    value = (a << count) & MASK64
                elif op == 25:
                    value = a >> count
                else:
                    value = (isa.sign_extend(a, 64) >> count) & MASK64
                self._write_pair(warp, lane, inst.rd, value)
            return

        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"SYS 64-bit ALU opcode {op} is reserved", first)

    def _exec_sys(self, warp: _Warp, inst: isa.Instruction, mask: int) -> None:
        """AISA v2 class-7 (SYS) instructions -- the 64-bit reference slice.

        Class 7 was reserved in v1, so these words are v2-only.  See
        docs/16-aisa-v2.md §7 for the encoding and §9 for the slice.
        """
        op = inst.op_base
        if inst.op & isa.OP_IMM_FORM and not (21 <= op <= 26):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "class-7 immediate-form bit is reserved",
                         next(_lanes(mask), None))
        if 16 <= op <= 20:
            self._exec_scoped_mem(warp, inst, mask)
            return
        if (21 <= op <= 30) or op == 31:
            self._exec_sys_alu64(warp, inst, mask)
            return
        if (inst.rd_uni or inst.sat or inst.typ or inst.abs_a or inst.neg_a
                or inst.abs_b or inst.neg_b):
            raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                         "reserved SYS instruction field is non-zero",
                         next(_lanes(mask), None))
        if op in (0, 1):
            fmt = _FMT_E4M3 if op == 0 else _FMT_E5M2
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _f32_to_narrow_bits(value, fmt))
            return
        if op in (2, 3):
            fmt = _FMT_E4M3 if op == 2 else _FMT_E5M2
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _narrow_to_f32_bits(value & 0xFF, fmt))
            return
        if op == 4:  # LEA.64
            first = next(_lanes(mask), None)
            self._check_alu64_pair(warp, inst.rd, False, "LEA.64 rd", first)
            self._check_alu64_pair(warp, inst.ra, inst.ra_uni, "LEA.64 ra",
                                   first)
            self._check_alu64_scalar(inst.rb, inst.rb_uni, "LEA.64 rb",
                                     first)
            for lane in _lanes(mask):
                base = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                index = self._read_reg(warp, lane, inst.rb, inst.rb_uni)
                self._write_pair(warp, lane, inst.rd,
                                 (base + (index & MASK32)) & MASK64)
            return
        if op == 5:  # F2F.TF32
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _f32_to_tf32_bits(value))
            return
        if op == 6:  # TF322F
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _tf32_to_f32_bits(value))
            return
        if op == 7:  # BF162F
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _bf16_to_f32_bits(value))
            return
        if 8 <= op <= 11:  # I2I.S8/U8/S4/U4
            width, signed = ((8, True) if op == 8 else
                             (8, False) if op == 9 else
                             (4, True) if op == 10 else (4, False))
            for lane in _lanes(mask):
                value = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _sat_int_bits(value, width, signed))
            return
        if op in (12, 13):  # PACK.S4 / PACK.U4
            for lane in _lanes(mask):
                source = self._read_pair(warp, lane, inst.ra, inst.ra_uni)
                self._write_reg(warp, lane, inst.rd,
                                _pack_int4(source, op == 12))
            return
        if op in (14, 15):  # UNPACK.S4 / UNPACK.U4
            for lane in _lanes(mask):
                source = self._read_reg(warp, lane, inst.ra, inst.ra_uni)
                self._write_pair(warp, lane, inst.rd,
                                 _unpack_int4(source, op == 14))
            return
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"SYS opcode {op} is not defined in AISA v2.0",
                     next(_lanes(mask), None))

    # -- special registers ------------------------------------------------
    def _clock64(self) -> int:
        return self.cycles & MASK64

    def _special(self, warp: _Warp, lane: int, sr: int) -> int:
        bx, by, bz = self.block
        gx, gy, gz = self.grid
        tid = warp.lane_base + lane
        if sr == 0:
            return tid & (warp.lanes - 1)
        if sr == 1:
            return warp.warp_id
        if sr == 2:
            return tid % bx
        if sr == 3:
            return (tid // bx) % by
        if sr == 4:
            return tid // (bx * by)
        if sr == 5:
            return self.current_wg % gx
        if sr == 6:
            return (self.current_wg // gx) % gy
        if sr == 7:
            return self.current_wg // (gx * gy)
        if sr == 8:
            return bx
        if sr == 9:
            return by
        if sr == 10:
            return bz
        if sr == 11:
            return gx
        if sr == 12:
            return gy
        if sr == 13:
            return gz
        if sr == 14:
            return self._clock64() & MASK32
        if sr == 15:
            return (self._clock64() >> 32) & MASK32
        if sr == 16:
            return self.current_wg
        if sr in self.special:
            return self.special[sr] & MASK32
        if sr == 23:  # EXITCODE while running
            return 0
        if sr == 24:
            return warp.mask & MASK32
        if sr == 25:
            return warp.vmcnt & MASK32
        if sr == 26:  # %isa_version
            return isa.ISA_VERSION
        if sr == 27:  # %isa_features
            return isa.ISA_FEATURES
        if sr == 28:  # %warps_per_cta
            return (bx * by * bz + warp.lanes - 1) // warp.lanes
        if 17 <= sr <= 22:
            return 0
        raise _Fault(FaultCode.ILLEGAL_INSTRUCTION,
                     f"special register {sr} does not exist", lane)


def _lanes(mask: int) -> Iterable[int]:
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _popcount(mask: int) -> int:
    return int(mask).bit_count()


# ---------------------------------------------------------------------------
# ALU semantics
# ---------------------------------------------------------------------------

_SETP_SIGNED = {11, 12, 13, 15}  # LT, LE, GT, GE


def _alu_compare(op: int, a: int, b: int, typ: int) -> bool:
    if op == 10:
        return a == b
    if op == 14:
        return a != b
    unsigned = bool(typ & 1)
    if unsigned:
        sa, sb = a & MASK32, b & MASK32
    else:
        sa, sb = isa.sign_extend(a, 32), isa.sign_extend(b, 32)
    if op == 11:
        return sa < sb
    if op == 12:
        return sa <= sb
    if op == 13:
        return sa > sb
    if op == 15:
        return sa >= sb
    return False


def _alu_binary(op: int, a: int, b: int, c: int, typ: int,
                imm18: int = 0) -> int:
    a &= MASK32
    b &= MASK32
    c &= MASK32
    shift = b & 31
    if op == 0:
        return (a + b) & MASK32
    if op == 1:
        return (a - b) & MASK32
    if op == 2:
        return (a * b) & MASK32
    if op == 3:
        return (a * b + c) & MASK32
    if op == 4:
        return a & b
    if op == 5:
        return a | b
    if op == 6:
        return a ^ b
    if op == 7:
        return (a << shift) & MASK32
    if op == 8:
        return (a & MASK32) >> shift
    if op == 9:
        return (isa.sign_extend(a, 32) >> shift) & MASK32
    if op in (16, 17):
        unsigned = bool(typ & 1)
        sa = a if unsigned else isa.sign_extend(a, 32)
        sb = b if unsigned else isa.sign_extend(b, 32)
        chosen = (min if op == 16 else max)(sa, sb)
        return chosen & MASK32
    if op == 18:  # IABS, saturating at +INT_MAX
        if a & 0x80000000:
            return 0x7FFFFFFF if a == 0x80000000 else (-a) & MASK32
        return a
    if op == 19:
        return bin(a).count("1")
    if op == 20:
        return 32 if a == 0 else 32 - a.bit_length()
    if op == 21:
        return int(f"{a:032b}"[::-1], 2)
    if op == 22:  # SEXT: typ 0/1/2/3 = U8/S8/U16/S16; 4+ = 32-bit identity
        if typ == 0:
            return a & 0xFF
        if typ == 1:
            return isa.sign_extend(a, 8) & MASK32
        if typ == 2:
            return a & 0xFFFF
        if typ == 3:
            return isa.sign_extend(a, 16) & MASK32
        return a
    if op == 23:  # SHF funnel shift concat(ra, rb) >> (rc & 31)
        return (((a << 32) | b) >> (c & 31)) & MASK32
    if op == 24:  # LOP3, LUT = imm18[7:0]
        lut = imm18 & 0xFF
        out = 0
        for i in range(32):
            index = (((a >> i) & 1) << 2) | (((b >> i) & 1) << 1) | ((c >> i) & 1)
            out |= ((lut >> index) & 1) << i
        return out
    if op == 29:
        return (~a) & MASK32
    if op == 30:  # BMSK uses ra (the ISA defines it as a unary op)
        count = a & 31
        return ((1 << count) - 1) & MASK32
    if op == 31:
        return 0
    raise _Fault(FaultCode.ILLEGAL_INSTRUCTION, f"ALU opcode {op} is reserved")


def _fsetp(op: int, a: float, b: float) -> bool:
    if op == 18:  # FSETP.NE is unordered
        return math.isnan(a) or math.isnan(b) or a != b
    if math.isnan(a) or math.isnan(b):
        return False
    if op == 14:
        return a < b
    if op == 15:
        return a <= b
    if op == 16:
        return a > b
    if op == 17:
        return a == b
    if op == 19:
        return a >= b
    return False


# ---------------------------------------------------------------------------
# Public run API
# ---------------------------------------------------------------------------


def _normalise_dim(value: Sequence[int] | int, name: str) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, 1, 1)
    dims = tuple(int(v) for v in value)
    if len(dims) == 1:
        dims = (dims[0], 1, 1)
    elif len(dims) == 2:
        dims = (dims[0], dims[1], 1)
    if len(dims) != 3:
        raise ValueError(f"{name} must have 1-3 dimensions")
    if any(v < 1 for v in dims):
        raise ValueError(f"{name} dimensions must be positive")
    return dims  # type: ignore[return-value]


def run(program_words: Any = None, grid: Sequence[int] | int = (1, 1, 1),
        block: Sequence[int] | int = (32, 1, 1), *, args: Any = None,
        memory: bytearray | None = None,
        const: bytes | bytearray | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        special: dict[int, int] | None = None,
        smem_bytes: int = DEFAULT_SMEM_BYTES,
        entry: int | None = None,
        load_image: bool = True,
        lanes: int = 32, gprs: int = isa.MAX_GPR,
        uniform_regs: int = 16) -> Result:
    """Run one AISA kernel.

    Parameters
    ----------
    program_words:
        A list/tuple of 64-bit words, raw bytes (8-byte LE words), a path to
        ``.bin``/``.hex``/``.json``, or an
        :class:`aurora_asm.assembler.AssembledProgram`.  When an assembled
        program is passed its code and data image are loaded into ``memory``
        (unless ``load_image=False``).
    grid, block:
        3-D launch dimensions; ``block`` must be 1..128 threads.
    args:
        Optional kernel argument bytes, copied into device memory at
        ``0x10000``; the pointer is written to constant offset 0x18.
    memory:
        Flat little-endian device memory.  Defaults to a fresh 256 MiB
        ``bytearray``.
    const:
        Optional bytes overlaid on the constant bank (after the auto-generated
        grid/block header).  64 KiB bank.
    max_steps:
        Watchdog limit on scheduler steps (cycles).
    special:
        Optional mapping of special-register id -> value (vertexid, etc.).
    """
    words, image = load_program_words(program_words)
    grid = _normalise_dim(grid, "grid")
    block = _normalise_dim(block, "block")
    if any(v > 65535 for v in grid):
        raise ValueError(
            f"grid axes {grid} exceed the 16-bit AISA limit 65535")
    total_workgroups = grid[0] * grid[1] * grid[2]
    if total_workgroups > 0xFFFFFFFF:
        raise ValueError(
            f"grid {grid} has {total_workgroups} workgroups; the total "
            "overflows the 32-bit workgroup index")
    if any(v > 128 for v in block):
        raise ValueError(
            f"block axes {block} exceed the AISA per-axis limit 128")
    nthreads = block[0] * block[1] * block[2]
    if nthreads > 128:
        raise ValueError(f"block has {nthreads} threads; AISA v1 supports <= 128")
    if lanes not in (32, 64):
        raise ValueError("lanes must be 32 or 64 (wave32 or opt-in wave64)")
    if gprs not in (32, 64, 128):
        raise ValueError("gprs must be 32, 64 or 128")
    if uniform_regs not in (16, 64, 128):
        raise ValueError("uniform_regs must be 16, 64 or 128")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    if memory is None:
        memory = bytearray(DEFAULT_MEMORY_BYTES)
    elif not isinstance(memory, bytearray):
        memory = bytearray(memory)

    if image is not None and load_image:
        image.write_image(memory)

    const_bank = bytearray(DEFAULT_CONST_BYTES)
    struct.pack_into("<III", const_bank, 0x00, *grid)
    struct.pack_into("<III", const_bank, 0x0C, *block)
    struct.pack_into("<I", const_bank, 0x20, smem_bytes)
    if const is not None:
        raw_const = bytes(const)
        if len(raw_const) > len(const_bank):
            raise ValueError("constant bank is limited to 64 KiB")
        const_bank[:len(raw_const)] = raw_const
    if args is not None:
        raw_args = _coerce_args(args)
        args_addr = DEFAULT_ARGS_ADDR
        if args_addr + len(raw_args) > len(memory):
            raise ValueError("memory is too small for the kernel argument block")
        memory[args_addr:args_addr + len(raw_args)] = raw_args
        struct.pack_into("<Q", const_bank, 0x18, args_addr)

    if entry is None:
        entry = int(getattr(image, "entry", 0)) if image is not None else 0
    if entry < 0 or entry & 7:
        raise ValueError("entry must be a non-negative 8-byte aligned offset")

    sim = _Sim(words, grid=grid, block=block, memory=memory,
               const_bank=const_bank, smem_bytes=smem_bytes,
               max_steps=max_steps, special=special, entry=entry,
               lanes=lanes, gprs=gprs, uniform_regs=uniform_regs)
    return sim.execute()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_dump(text: str) -> tuple[int, int]:
    if ":" in text:
        start_text, length_text = text.split(":", 1)
        start = int(start_text, 0)
        length = int(length_text, 0)
    else:
        start = int(text, 0)
        length = 0x40
    if start < 0 or length < 0:
        raise argparse.ArgumentTypeError("dump range must be non-negative")
    return start, length


def _dump_hex(memory: bytearray, start: int, length: int) -> str:
    end = min(len(memory), start + length)
    lines = []
    for addr in range(start, end, 16):
        chunk = memory[addr:min(end, addr + 16)]
        hexpart = " ".join(f"{b:02x}" for b in chunk)
        text = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"0x{addr:08x}: {hexpart:<47}  |{text}|")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aurora_emu", description="AISA v1 reference SIMT simulator")
    parser.add_argument("program", help="program .bin/.hex/.json (or words file)")
    parser.add_argument("--grid", default="1,1,1",
                        help="grid dimensions, e.g. 2,1,1")
    parser.add_argument("--block", default="32,1,1",
                        help="block dimensions, e.g. 32,1,1 (<=128 threads)")
    parser.add_argument("--dump", action="append", type=_parse_dump,
                        default=None, help="hex dump START:LENGTH (repeatable)")
    parser.add_argument("--out", help="write full device memory to this file")
    parser.add_argument("--max-steps", type=_parse_int, default=DEFAULT_MAX_STEPS,
                        help="watchdog limit (scheduler steps)")
    parser.add_argument("--memory-size", type=_parse_int, default=None,
                        help="device memory size in bytes (default 256 MiB)")
    parser.add_argument("--load", default=None,
                        help="preload a flat little-endian memory image (e.g. "
                             "the assembler's --image output) at address 0")
    parser.add_argument("--args-hex", default=None,
                        help="kernel argument bytes as a hex string")
    parser.add_argument("--const-hex", default=None,
                        help="constant-bank bytes as a hex string")
    parser.add_argument("--entry", type=_parse_int, default=None,
                        help="entry PC byte offset (default: program entry)")
    parser.add_argument("--json", action="store_true",
                        help="print the result as JSON")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress the summary line")
    args = parser.parse_args(argv)

    def _dims(text: str) -> tuple[int, int, int]:
        parts = [int(p, 0) for p in text.split(",") if p.strip()]
        return _normalise_dim(parts, "dimension")

    try:
        grid = _dims(args.grid)
        block = _dims(args.block)
        if args.memory_size is None and args.load is None:
            memory = None
        else:
            memory = bytearray(args.memory_size or DEFAULT_MEMORY_BYTES)
            if args.load is not None:
                image_bytes = Path(args.load).read_bytes()
                if len(image_bytes) > len(memory):
                    raise ValueError(
                        f"memory image is {len(image_bytes)} bytes but "
                        f"memory is only {len(memory)} bytes")
                memory[:len(image_bytes)] = image_bytes
        result = run(
            args.program, grid=grid, block=block, memory=memory,
            args=(bytes.fromhex(args.args_hex) if args.args_hex else None),
            const=(bytes.fromhex(args.const_hex) if args.const_hex else None),
            max_steps=args.max_steps, entry=args.entry,
        )
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dump:
        for start, length in args.dump:
            print(_dump_hex(result.memory, start, length))
    if args.out:
        try:
            Path(args.out).write_bytes(bytes(result.memory))
        except OSError as exc:
            print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
            return 2

    if args.json:
        print(json.dumps({
            "ok": result.ok,
            "exit_code": result.exit_code,
            "cycles": result.cycles,
            "instructions": result.instructions,
            "lane_instructions": result.lane_instructions,
            "workgroups": result.workgroups,
            "threads": result.threads,
            "fault": None if result.fault is None else {
                "code": result.fault.code,
                "name": result.fault.name,
                "message": result.fault.message,
                "workgroup": result.fault.workgroup,
                "warp": result.fault.warp,
                "lane": result.fault.lane,
                "pc": result.fault.pc,
            },
        }, indent=2))
    else:
        if not args.quiet:
            print(result)
        if result.fault is not None:
            print(f"fault: {result.fault}", file=sys.stderr)
    return 0 if result.ok else 1


def _parse_int(text: str) -> int:
    return int(text, 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
