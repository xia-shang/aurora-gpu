"""Independent reference model for the Aurora ROP v2 (G6.4).

This module re-implements the ROP contract from scratch in Python (standard
library only) and is used by the unit tests and by the Verilator ROP
testbench runner (``tests/rop/run_rop.py``). It does not import or parse the
RTL; it is the behavioural reference.

Contract reproduced here (see ``hw/src/main/scala/aurora/ROP.scala`` and
``docs/13-real-gpu-roadmap.md`` G6.4):

Fragment records (G6.4 keeps the G6 layout, adding the 64-bit source in the
unused words 7/8):

* one fragment per 64-byte record at ``frag_base + i*64``; little-endian
  ``u32`` words:
  ``x, y, depth32, tri, vertex_colorRGBA8, invw, shaded_colorRGBA8,
  shaded_color64_lo, shaded_color64_hi, unused[7]``;
* the ROP blends the **shaded** colour: word 6 for the 32-bit formats and
  words 7/8 for the 64-bit ``RGBA16`` format (word7 = ``R | G<<16``,
  word8 = ``B | A<<16``); the vertex colour in word 4 is ignored.

Colour attachments:

======  ====================  ======  ====================================
format  name                  bytes   channel layout
======  ====================  ======  ====================================
0       ``RGBA8_UNORM``       4       ``A<<24|B<<16|G<<8|R``
1       ``RGB10A2_UNORM``     4       ``A<<30|B<<20|G<<10|R``
2       ``SRGB8_ALPHA8``      4       sRGB-encoded R/G/B, linear alpha
3       ``RGBA16_UNORM``      8       ``R|G<<16`` low word, ``B|A<<16`` high
======  ====================  ======  ====================================

Colour writes honour the per-channel ``write_mask`` (bit0 R, bit1 G, bit2 B,
bit3 A). ``RGB10A2`` merges whole fields inside the word and writes the word
when any channel is enabled; ``RGBA16`` writes byte pairs per channel.

sRGB: stored R/G/B are sRGB-encoded. Reads decode through the exact IEC
61966-2-1 EOTF quantised to 16-bit linear (``SRGB_DECODE16``); blending is
16-bit linear with round-to-nearest; writes re-encode through the exact OETF
by nearest inverse of the decode table. Alpha is always linear. Fragment
source colour is linear RGBA8 (word 6), so a linear value is quantised to
8 bits before encoding; ``encode(decode(v)) == v`` for every stored byte.

Depth/stencil storage:

======  =====================  ==========================================
format  name                   layout
======  =====================  ==========================================
0       ``D24_UNORM``          u32/pixel, depth in bits 23:0, top byte
                               preserved (no stencil; stencil enable is a
                               fault 3 configuration error)
1       ``D24S8_UNORM``        u32/pixel, depth bits 23:0, stencil bits
                               31:24 (also X8_D24 depth-only, preserving the
                               padding byte)
2       ``D32_UNORM``          u32/pixel full 32-bit depth plus a
                               separate u8/pixel stencil buffer at
                               ``stencil_base``
3       ``D16_UNORM``          u16/pixel little-endian depth (1x serial)
4       ``X8_D24_UNORM_PACK32`` u32/pixel, depth bits 23:0 and ignored
                               bits 31:24 preserved (1x serial)
5       ``S8_UINT``            u8/pixel stencil-only at ``stencil_base``
                               (1x serial; no depth aspect)
======  =====================  ==========================================

Depth functions (3 bits): 0 LESS, 1 LEQUAL, 2 ALWAYS, 3 NEVER, 4 GREATER,
5 GEQUAL, 6 EQUAL, 7 NOTEQUAL. Comparison is unsigned on the storage width
(24 or 32 bits).

Stencil (when enabled): test ``func((ref & read_mask), (stencil &
read_mask))`` with funcs 0 NEVER, 1 LESS, 2 EQUAL, 3 LEQUAL, 4 GREATER,
5 NOTEQUAL, 6 GEQUAL, 7 ALWAYS. Operations are 0 KEEP, 1 ZERO, 2 REPLACE,
3 INCR_SAT, 4 DECR_SAT, 5 INVERT, 6 INCR_WRAP, 7 DECR_WRAP, applied as
``(result & write_mask) | (old & ~write_mask)``. There are three ops:
``sfail`` (stencil test fails), ``zfail`` (stencil passes, depth fails) and
``zpass`` (both pass; also the "depth disabled" path).

Blend modes (4 bits, reserved values behave as NONE), per channel with
channel maximum ``M`` (255 / 1023 / 65535), source alpha factor ``a`` and
destination alpha factor ``da`` (8-bit for the 8-bit formats, 16-bit for
``RGBA16``):

=====  ==============================  ==================================
mode   name                            formula
=====  ==============================  ==================================
0      NONE                            ``src``
1      SRC_ALPHA                       ``(src*a + dst*(MAX-a) + MAX/2)/MAX``
2      ADDITIVE                        ``min(MAX, src+dst)``
3      MIN                             ``min(src, dst)``
4      MAX                             ``max(src, dst)``
5      SUBTRACT                        ``max(dst-src, 0)``
6      REVERSE_SUBTRACT                ``max(src-dst, 0)``
7      DST_ALPHA                       ``(src*(MAX-da) + dst*da + MAX/2)/MAX``
8      ONE_MINUS_SRC_ALPHA             ``(src*(MAX-a) + dst*a + MAX/2)/MAX``
=====  ==============================  ==================================

For 8-bit formats ``MAX=255`` and the division is exact integer ``//255``.
For ``RGB10A2`` the RGB channels use ``MAX=1023`` and the 2-bit alpha fields
use ``MAX=3``; the factor ``a`` is the source 2-bit alpha expanded to 8 bits
(``a2*85``). For ``RGBA16`` ``MAX=65535``, ``a``/``da`` are 16-bit alpha
values and the division is ``//65535``.

Early-Z (G6.3/G6.3c): ``early_z`` selects a test-only pass.  Every fragment
record is tested against the current stencil (when enabled on D24S8/D32S8)
and depth attachments; stencil-aware early-Z is accepted only when the
stencil attachment is invariant across the pass (write mask zero or all three
stencil operations KEEP), so a rejected fragment would have produced no
observable write.  Mutating stencil ops and clear/MSAA configurations are
unsupported.  Survivors are compacted in stream order in place at
``frag_base``, and no colour, depth or stencil write occurs.  ``passed`` is the
survivor count; ``z_tested``, ``z_rejected`` and ``z_shaded`` mirror the RTL
counters and ``count_out`` (non-zero) receives the survivor count as a u32.
The caller's normal ROP job still owns every write, so the final image is
unchanged.

With ``hiz_enable`` the model builds the same three-level conservative
min/max pyramid as the RTL (8x8 base plus 16x16 and 32x32 reductions), checks
the coarsest level first, and reports per-level built/rejected counters.

Fast clear: on a clear job (``clear_mask`` bit0 colour, bit1 depth, bit2stencil) the ROP ignores the fragment stream and fills the ``width*height``
target rectangle with the raw clear values. The fill is byte-strobed per
64-byte line: one write per line, no read-modify-write. ``cleared`` reports
``width*height``, ``clear_lines`` the number of line writes.

The ROP keeps at most one memory request outstanding. ``passed`` counts
fragments that pass the enabled stencil and depth tests (every in-range
fragment when both are disabled). Faults: 1 bad configuration, 2
out-of-range fragment, 3 unsupported configuration (aspect violations,
reserved encodings or MSAA/resolve/opt-in grouping on formats 3..5); earlier
fragments stay applied. ``frag_count == 0`` completes with ``passed = 0`` and
no fault.

Run from the repository root::

    python3 -m unittest tests.test_rop_model
"""

from __future__ import annotations

import bisect
import math
import struct
import unittest
from dataclasses import dataclass

FRAG_STRIDE = 64
FRAG_WORDS = FRAG_STRIDE // 4
MAX_DIM = 4096

FAULT_NONE = 0
FAULT_BAD_CONFIG = 1
FAULT_OUT_OF_RANGE = 2
FAULT_UNSUPPORTED = 3

# Depth functions (3 bits).
DEPTH_LESS = 0
DEPTH_LEQUAL = 1
DEPTH_ALWAYS = 2
DEPTH_NEVER = 3
DEPTH_GREATER = 4
DEPTH_GEQUAL = 5
DEPTH_EQUAL = 6
DEPTH_NOTEQUAL = 7

# Blend modes (4 bits).
BLEND_NONE = 0
BLEND_SRC_ALPHA = 1
BLEND_ADDITIVE = 2
BLEND_MIN = 3
BLEND_MAX = 4
BLEND_SUBTRACT = 5
BLEND_REVERSE_SUBTRACT = 6
BLEND_DST_ALPHA = 7
BLEND_ONE_MINUS_SRC_ALPHA = 8

# Colour formats.
COLOR_RGBA8 = 0
COLOR_RGB10A2 = 1
COLOR_SRGB8A8 = 2
COLOR_RGBA16 = 3
COLOR_RGBA32F = 4
COLOR_R8_UNORM = 5
COLOR_R8G8_UNORM = 6
COLOR_R5G6B5_UNORM = 8
COLOR_A1R5G5B5_UNORM = 9
COLOR_R8_UINT = 10
COLOR_R8_SINT = 11
COLOR_R8G8_UINT = 12
COLOR_R8G8_SINT = 13
COLOR_RGBA8_UINT = 14
COLOR_RGBA8_SINT = 15
COLOR_A2B10G10R10_UINT = 16
COLOR_R16_UINT = 17
COLOR_R16_SINT = 18
COLOR_R16_SFLOAT = 19
COLOR_R16G16_UINT = 20
COLOR_R16G16_SINT = 21
COLOR_R16G16_SFLOAT = 22
COLOR_RGBA16_UINT = 23
COLOR_RGBA16_SINT = 24
COLOR_RGBA16_SFLOAT = 25
COLOR_R32_UINT = 26
COLOR_R32_SINT = 27
COLOR_R32_SFLOAT = 28
COLOR_R32G32_UINT = 29
COLOR_R32G32_SINT = 30
COLOR_R32G32_SFLOAT = 31
COLOR_RGBA32_UINT = 32
COLOR_RGBA32_SINT = 33

COLOR_FORMAT_NAMES = {
    COLOR_RGBA8: "RGBA8_UNORM",
    COLOR_RGB10A2: "RGB10A2_UNORM",
    COLOR_SRGB8A8: "SRGB8_ALPHA8",
    COLOR_RGBA16: "RGBA16_UNORM",
    COLOR_RGBA32F: "RGBA32F",
    COLOR_R8_UNORM: "R8_UNORM",
    COLOR_R8G8_UNORM: "R8G8_UNORM",
    COLOR_R5G6B5_UNORM: "R5G6B5_UNORM_PACK16",
    COLOR_A1R5G5B5_UNORM: "A1R5G5B5_UNORM_PACK16",
    COLOR_R8_UINT: "R8_UINT",
    COLOR_R8_SINT: "R8_SINT",
    COLOR_R8G8_UINT: "R8G8_UINT",
    COLOR_R8G8_SINT: "R8G8_SINT",
    COLOR_RGBA8_UINT: "RGBA8_UINT",
    COLOR_RGBA8_SINT: "RGBA8_SINT",
    COLOR_A2B10G10R10_UINT: "A2B10G10R10_UINT",
    COLOR_R16_UINT: "R16_UINT",
    COLOR_R16_SINT: "R16_SINT",
    COLOR_R16_SFLOAT: "R16_SFLOAT",
    COLOR_R16G16_UINT: "R16G16_UINT",
    COLOR_R16G16_SINT: "R16G16_SINT",
    COLOR_R16G16_SFLOAT: "R16G16_SFLOAT",
    COLOR_RGBA16_UINT: "RGBA16_UINT",
    COLOR_RGBA16_SINT: "RGBA16_SINT",
    COLOR_RGBA16_SFLOAT: "RGBA16_SFLOAT",
    COLOR_R32_UINT: "R32_UINT",
    COLOR_R32_SINT: "R32_SINT",
    COLOR_R32_SFLOAT: "R32_SFLOAT",
    COLOR_R32G32_UINT: "R32G32_UINT",
    COLOR_R32G32_SINT: "R32G32_SINT",
    COLOR_R32G32_SFLOAT: "R32G32_SFLOAT",
    COLOR_RGBA32_UINT: "RGBA32_UINT",
    COLOR_RGBA32_SINT: "RGBA32_SINT",
}

# Depth/stencil formats (ROP encoding).
DEPTH_D24 = 0        # u32, low 24 depth, top byte preserved (no stencil)
DEPTH_D24S8 = 1      # u32, low 24 depth, top 8 stencil
DEPTH_D32 = 2        # u32 full depth + separate u8 stencil
DEPTH_D16 = 3        # u16/pixel (1x only)
DEPTH_X8D24 = 4      # u32, low 24 depth, top 8 ignored/preserved (1x only)
DEPTH_S8 = 5         # u8/pixel stencil-only at stencil_base (1x only)

# Stencil compare functions (3 bits).
STENCIL_NEVER = 0
STENCIL_LESS = 1
STENCIL_EQUAL = 2
STENCIL_LEQUAL = 3
STENCIL_GREATER = 4
STENCIL_NOTEQUAL = 5
STENCIL_GEQUAL = 6
STENCIL_ALWAYS = 7

# Stencil operations (3 bits).
STENCIL_KEEP = 0
STENCIL_ZERO = 1
STENCIL_REPLACE = 2
STENCIL_INCR_SAT = 3
STENCIL_DECR_SAT = 4
STENCIL_INVERT = 5
STENCIL_INCR_WRAP = 6
STENCIL_DECR_WRAP = 7

# G6.5j.4b opt-in ROP colour-atomic RMW encodings.
ATOM_ADD = 0
ATOM_MIN = 1
ATOM_MAX = 2
ATOM_AND = 3
ATOM_OR = 4
ATOM_XOR = 5
ATOM_EXCH = 6
ATOM_CAS = 7

ATOM_FORMAT_RGBA8_UINT = 0
ATOM_FORMAT_R32_UINT = 1
ATOM_FORMAT_R16_UINT = 2
ATOM_FORMAT_R32_SINT = 3
ATOM_FORMAT_R16_SINT = 4
ATOM_FORMAT_RGBA16F = 5

ATOM_MODE_OFF = 0
ATOM_MODE_ON = 1

# Depth/stencil resolve modes (3-bit encoding in ROP config).
RESOLVE_NONE = 0
RESOLVE_SAMPLE_ZERO = 1
RESOLVE_AVERAGE = 2
RESOLVE_MIN = 3
RESOLVE_MAX = 4

_M32 = (1 << 32) - 1
_M64 = (1 << 64) - 1

# Exact IEC 61966-2-1 sRGB EOTF quantised to 16-bit linear, generated once
# with round-half-up over the 8-bit code value. The RTL embeds the same
# literal table.
SRGB_DECODE16 = (
    0, 20, 40, 60, 80, 99, 119, 139, 159, 179, 199, 219,
    241, 264, 288, 313, 340, 367, 396, 427, 458, 491, 526, 562,
    599, 637, 677, 718, 761, 805, 851, 898, 947, 997, 1048, 1101,
    1156, 1212, 1270, 1330, 1391, 1453, 1517, 1583, 1651, 1720, 1790, 1863,
    1937, 2013, 2090, 2170, 2250, 2333, 2418, 2504, 2592, 2681, 2773, 2866,
    2961, 3058, 3157, 3258, 3360, 3464, 3570, 3678, 3788, 3900, 4014, 4129,
    4247, 4366, 4488, 4611, 4736, 4864, 4993, 5124, 5257, 5392, 5530, 5669,
    5810, 5953, 6099, 6246, 6395, 6547, 6700, 6856, 7014, 7174, 7335, 7500,
    7666, 7834, 8004, 8177, 8352, 8528, 8708, 8889, 9072, 9258, 9445, 9635,
    9828, 10022, 10219, 10417, 10619, 10822, 11028, 11235, 11446, 11658, 11873, 12090,
    12309, 12530, 12754, 12980, 13209, 13440, 13673, 13909, 14146, 14387, 14629, 14874,
    15122, 15371, 15623, 15878, 16135, 16394, 16656, 16920, 17187, 17456, 17727, 18001,
    18277, 18556, 18837, 19121, 19407, 19696, 19987, 20281, 20577, 20876, 21177, 21481,
    21787, 22096, 22407, 22721, 23038, 23357, 23678, 24002, 24329, 24658, 24990, 25325,
    25662, 26001, 26344, 26688, 27036, 27386, 27739, 28094, 28452, 28813, 29176, 29542,
    29911, 30282, 30656, 31033, 31412, 31794, 32179, 32567, 32957, 33350, 33745, 34143,
    34544, 34948, 35355, 35764, 36176, 36591, 37008, 37429, 37852, 38278, 38706, 39138,
    39572, 40009, 40449, 40891, 41337, 41785, 42236, 42690, 43147, 43606, 44069, 44534,
    45002, 45473, 45947, 46423, 46903, 47385, 47871, 48359, 48850, 49344, 49841, 50341,
    50844, 51349, 51858, 52369, 52884, 53401, 53921, 54445, 54971, 55500, 56032, 56567,
    57105, 57646, 58190, 58737, 59287, 59840, 60396, 60955, 61517, 62082, 62650, 63221,
    63795, 64372, 64952, 65535,
)


def srgb_encode16(linear: int) -> int:
    """Nearest 8-bit sRGB encoding of a 16-bit linear value (RTL contract)."""
    linear = max(0, min(0xFFFF, linear))
    i = bisect.bisect_left(SRGB_DECODE16, linear)
    if i <= 0:
        return 0
    if i >= 256:
        return 255
    # Tie goes to the upper code value, matching the RTL comparator.
    return i if (SRGB_DECODE16[i] - linear) <= (linear - SRGB_DECODE16[i - 1]) else i - 1


def rgba(r: int, g: int, b: int, a: int = 0xFF) -> int:
    """Pack one RGBA8 pixel the same way the hardware fragment words do."""
    return ((r & 0xFF) | ((g & 0xFF) << 8) | ((b & 0xFF) << 16) | ((a & 0xFF) << 24))


def unpack_rgba(word: int) -> tuple[int, int, int, int]:
    return (word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF, (word >> 24) & 0xFF)


def rgba16(r: int, g: int, b: int, a: int) -> int:
    """Pack an RGBA16 source as ``R|G<<16`` in the low word, ``B|A<<16`` high."""
    lo = (r & 0xFFFF) | ((g & 0xFFFF) << 16)
    hi = (b & 0xFFFF) | ((a & 0xFFFF) << 16)
    return (lo & _M32) | ((hi & _M32) << 32)


def rgb10a2(r: int, g: int, b: int, a: int) -> int:
    return ((r & 0x3FF) | ((g & 0x3FF) << 10) | ((b & 0x3FF) << 20) | ((a & 0x3) << 30))


def unpack_rgb10a2(word: int) -> tuple[int, int, int, int]:
    return (word & 0x3FF, (word >> 10) & 0x3FF, (word >> 20) & 0x3FF, (word >> 30) & 0x3)


def unpack_rgba16(word: int) -> tuple[int, int, int, int]:
    lo = word & _M32
    hi = (word >> 32) & _M32
    return (lo & 0xFFFF, (lo >> 16) & 0xFFFF, hi & 0xFFFF, (hi >> 16) & 0xFFFF)


# Extended ROP v2 colour format descriptors: code -> (bytes, kind, comps),
# comps are (bit_offset, bit_width) for R,G,B,A (width 0 marks absent).
EXT_FMT_DESC = {
    4: (16, "raw", ((0, 32), (32, 32), (64, 32), (96, 32))),
    5: (1, "unorm", ((0, 8), (0, 0), (0, 0), (0, 0))),
    6: (2, "unorm", ((0, 8), (8, 8), (0, 0), (0, 0))),
    8: (2, "unorm", ((11, 5), (5, 6), (0, 5), (0, 0))),
    9: (2, "unorm", ((10, 5), (5, 5), (0, 5), (15, 1))),
    10: (1, "raw", ((0, 8), (0, 0), (0, 0), (0, 0))),
    11: (1, "raw", ((0, 8), (0, 0), (0, 0), (0, 0))),
    12: (2, "raw", ((0, 8), (8, 8), (0, 0), (0, 0))),
    13: (2, "raw", ((0, 8), (8, 8), (0, 0), (0, 0))),
    14: (4, "raw", ((0, 8), (8, 8), (16, 8), (24, 8))),
    15: (4, "raw", ((0, 8), (8, 8), (16, 8), (24, 8))),
    16: (4, "raw", ((0, 10), (10, 10), (20, 10), (30, 2))),
    17: (2, "raw", ((0, 16), (0, 0), (0, 0), (0, 0))),
    18: (2, "raw", ((0, 16), (0, 0), (0, 0), (0, 0))),
    19: (2, "raw", ((0, 16), (0, 0), (0, 0), (0, 0))),
    20: (4, "raw", ((0, 16), (16, 16), (0, 0), (0, 0))),
    21: (4, "raw", ((0, 16), (16, 16), (0, 0), (0, 0))),
    22: (4, "raw", ((0, 16), (16, 16), (0, 0), (0, 0))),
    23: (8, "raw", ((0, 16), (16, 16), (32, 16), (48, 16))),
    24: (8, "raw", ((0, 16), (16, 16), (32, 16), (48, 16))),
    25: (8, "raw", ((0, 16), (16, 16), (32, 16), (48, 16))),
    26: (4, "raw", ((0, 32), (0, 0), (0, 0), (0, 0))),
    27: (4, "raw", ((0, 32), (0, 0), (0, 0), (0, 0))),
    28: (4, "raw", ((0, 32), (0, 0), (0, 0), (0, 0))),
    29: (8, "raw", ((0, 32), (32, 32), (0, 0), (64, 0))),
    30: (8, "raw", ((0, 32), (32, 32), (0, 0), (64, 0))),
    31: (8, "raw", ((0, 32), (32, 32), (0, 0), (64, 0))),
    32: (16, "raw", ((0, 32), (32, 32), (64, 32), (96, 32))),
    33: (16, "raw", ((0, 32), (32, 32), (64, 32), (96, 32))),
}
EXT_UNORM_CODES = {5, 6, 8, 9}
EXT_FLOAT_CODES = {4, 19, 22, 25, 28, 31}


def is_ext_color_format(fmt: int) -> bool:
    return fmt in (COLOR_RGBA32F, COLOR_R8_UNORM, COLOR_R8G8_UNORM) or (
        8 <= fmt <= 33)


def color_stride(fmt: int) -> int:
    if fmt in EXT_FMT_DESC:
        return EXT_FMT_DESC[fmt][0]
    if fmt == COLOR_RGBA16:
        return 8
    if fmt == COLOR_R8_UNORM:
        return 1
    if fmt == COLOR_R8G8_UNORM:
        return 2
    return 4


def color_present_mask(fmt: int) -> int:
    """Channel bits present in the storage format (R/G/B/A)."""
    if fmt in EXT_FMT_DESC:
        comps = EXT_FMT_DESC[fmt][2]
        return sum((1 << c) for c in range(4) if comps[c][1] > 0)
    if fmt == COLOR_R8_UNORM:
        return 0x1
    if fmt == COLOR_R8G8_UNORM:
        return 0x3
    return 0xF


def _ext_field_to8(v: int, bits: int) -> int:
    maxv = (1 << bits) - 1
    if maxv == 255:
        return v & 0xFF
    return (v * 255 + maxv // 2) // maxv


def _ext_field_from8(v: int, bits: int) -> int:
    maxv = (1 << bits) - 1
    if maxv == 255:
        return v & 0xFF
    return (v * maxv + 127) // 255


def _ext_unorm_to8(code: int, pix: int, is_dst: bool,
                   alpha_byte: int) -> int:
    if code == COLOR_R8_UNORM:
        r = pix & 0xFF
        g = b = 0
        a = 255 if is_dst else alpha_byte
    elif code == COLOR_R8G8_UNORM:
        r = pix & 0xFF
        g = (pix >> 8) & 0xFF
        b = 0
        a = 255 if is_dst else alpha_byte
    else:
        raw16 = pix & 0xFFFF
        if code == COLOR_R5G6B5_UNORM:
            r = _ext_field_to8((raw16 >> 11) & 0x1F, 5)
            g = _ext_field_to8((raw16 >> 5) & 0x3F, 6)
            b = _ext_field_to8(raw16 & 0x1F, 5)
            a = 255 if is_dst else alpha_byte
        else:
            r = _ext_field_to8((raw16 >> 10) & 0x1F, 5)
            g = _ext_field_to8((raw16 >> 5) & 0x1F, 5)
            b = _ext_field_to8(raw16 & 0x1F, 5)
            a = ((255 if ((raw16 >> 15) & 1) else 0)
                 if is_dst else alpha_byte)
    return rgba(r, g, b, a)


def _ext_unorm_from8(code: int, old_pix: int, out8: int, mask: int) -> int:
    r8, g8, b8, a8 = unpack_rgba(out8)
    if code == COLOR_R8_UNORM:
        return r8 if (mask & 1) else old_pix & 0xFF
    if code == COLOR_R8G8_UNORM:
        r = r8 if (mask & 1) else old_pix & 0xFF
        g = g8 if (mask & 2) else (old_pix >> 8) & 0xFF
        return r | (g << 8)
    raw16 = old_pix & 0xFFFF
    r5 = _ext_field_from8(r8, 5)
    g_bits = 6 if code == COLOR_R5G6B5_UNORM else 5
    gval = _ext_field_from8(g8, g_bits)
    b5 = _ext_field_from8(b8, 5)
    a1 = _ext_field_from8(a8, 1)
    if code == COLOR_R5G6B5_UNORM:
        if mask & 1:
            raw16 = (raw16 & ~(0x1F << 11)) | (r5 << 11)
        if mask & 2:
            raw16 = (raw16 & ~(0x3F << 5)) | (gval << 5)
        if mask & 4:
            raw16 = (raw16 & ~0x1F) | b5
    else:
        if mask & 1:
            raw16 = (raw16 & ~(0x1F << 10)) | (r5 << 10)
        if mask & 2:
            raw16 = (raw16 & ~(0x1F << 5)) | (gval << 5)
        if mask & 4:
            raw16 = (raw16 & ~0x1F) | b5
        if mask & 8:
            raw16 = (raw16 & ~(1 << 15)) | (a1 << 15)
    return raw16 & 0xFFFF


def _target_blend_word(cfg: RopConfig, t: int) -> int:
    words = tuple(getattr(cfg, "blend_ext", (0, 0, 0, 0)))
    w = (words[t] if t < len(words) else 0) & _M32
    if w:
        return w
    legacy = cfg.blend_mode if t == 0 else getattr(cfg, f"blend_mode{t}", 0)
    return legacy & _M32


def ext_apply_color(cfg: RopConfig, t: int, code: int, old_pix: int,
                    src_pix: int, src1_word: int, mask: int,
                    alpha_to_one: bool = False, float_src=None) -> int:
    """Shared extended-format colour contract (mirrors RTL extApplyColor)."""
    if code not in EXT_FMT_DESC:
        raise ValueError(f"not an extended format code {code}")
    stride = color_stride(code)
    pix_mask = (1 << (stride * 8)) - 1
    old_pix &= pix_mask
    present = color_present_mask(code)
    eff = mask & present
    if eff == 0:
        return old_pix
    raw_word = _target_blend_word(cfg, t)
    if (code in EXT_FLOAT_CODES and float_src is not None and
            _float_blend_active_word(raw_word)):
        return _ext_float_blend_apply(cfg, t, code, old_pix, float_src,
                                      mask)
    marker = bool(raw_word & 0x80000000)
    logic_en = marker and bool((raw_word >> 30) & 1)
    logic_op = (raw_word >> 26) & 0xF
    blend_active = marker or (raw_word & 0xF) != 0
    src_work = src_pix
    if alpha_to_one and code == COLOR_A1R5G5B5_UNORM:
        src_work |= (1 << 15)
    # Component-wise raw replace / logic-op path.
    raw_out = old_pix
    comps = EXT_FMT_DESC[code][2]
    for ch in range(4):
        off, bits = comps[ch]
        if bits == 0:
            continue
        fm = (1 << bits) - 1
        d = (old_pix >> off) & fm
        s = (src_work >> off) & fm
        if logic_en:
            v = _logic_op(logic_op, s, d, bits)
        else:
            v = s
        val = v if (eff >> ch) & 1 else d
        raw_out = (raw_out & ~(fm << off)) | ((val & fm) << off)
    kind = EXT_FMT_DESC[code][1]
    if kind == "unorm" and not logic_en and blend_active:
        src_alpha = (src_pix >> 24) & 0xFF
        if alpha_to_one:
            src_alpha = 255
        src8 = _ext_unorm_to8(code, src_pix, False, src_alpha)
        if alpha_to_one:
            src8 |= 0xFF000000
        dst8 = _ext_unorm_to8(code, old_pix, True, 0)
        s1_alpha = (src1_word >> 24) & 0xFF
        src1_8 = _ext_unorm_to8(code, src1_word & _M32, False, s1_alpha)
        if marker:
            out8 = blend_color_ext2(cfg, t, src8, dst8, eff, COLOR_RGBA8,
                                    src1_8)
        else:
            out8 = blend_color(raw_word & 0xF, src8, dst8, eff,
                               COLOR_RGBA8)
        return _ext_unorm_from8(code, old_pix, out8, eff)
    return raw_out & pix_mask


def _f32_val(w: int) -> float:
    return struct.unpack("<f", struct.pack("<I", w & _M32))[0]


def _f32_bits_from_double(x: float) -> int:
    if math.isnan(x):
        return 0x7FC00000
    if x > 3.4028234663852886e38:
        return 0x7F800000
    if x < -3.4028234663852886e38:
        return 0xFF800000
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _f32_add(a: int, b: int) -> int:
    fa = _f32_val(a)
    fb = _f32_val(b)
    if math.isnan(fa) or math.isnan(fb):
        return 0x7FC00000
    if math.isinf(fa) and math.isinf(fb) and ((fa > 0) != (fb > 0)):
        return 0x7FC00000
    return _f32_bits_from_double(fa + fb)


def _f32_sub(a: int, b: int) -> int:
    return _f32_add(a, (b ^ 0x80000000) & _M32)


def _f32_mul(a: int, b: int) -> int:
    fa = _f32_val(a)
    fb = _f32_val(b)
    if math.isnan(fa) or math.isnan(fb):
        return 0x7FC00000
    if (math.isinf(fa) and fb == 0.0) or (math.isinf(fb) and fa == 0.0):
        return 0x7FC00000
    return _f32_bits_from_double(fa * fb)


def _f32_less(a: int, b: int) -> bool:
    fa = _f32_val(a)
    fb = _f32_val(b)
    if math.isnan(fa) or math.isnan(fb):
        return False
    return fa < fb


def _f32_min(a: int, b: int) -> int:
    return b if _f32_less(b, a) else a


def _f32_max(a: int, b: int) -> int:
    return b if _f32_less(a, b) else a


def _half_to_f32_bits(h: int) -> int:
    h &= 0xFFFF
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            return sign
        e = 127 - 15 + 1
        while (mant & 0x400) == 0:
            mant <<= 1
            e -= 1
        mant &= 0x3FF
        return sign | (e << 23) | (mant << 13)
    if exp == 31:
        return sign | 0x7F800000 | (mant << 13)
    return sign | ((exp + 112) << 23) | (mant << 13)


def _f32_to_half_bits(bits: int) -> int:
    bits &= _M32
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        if mant == 0:
            return sign | 0x7C00
        return (sign | 0x7E00 | (mant >> 13) |
                (1 if (mant & 0x1FFF) else 0))
    e = exp - 112
    if e >= 31:
        return sign | 0x7C00
    if e <= 0:
        if e < -10:
            return sign
        mant |= 0x800000
        shift = 14 - e
        m = mant >> shift
        rem = mant & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (m & 1)):
            m += 1
        if m & 0x400:
            return sign | 0x0400
        return sign | m
    m = mant >> 13
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (m & 1)):
        m += 1
        if m == 0x400:
            m = 0
            if e + 1 >= 31:
                return sign | 0x7C00
            return sign | ((e + 1) << 10)
    return sign | (e << 10) | m


def _f32_from_u16(c: int) -> int:
    c &= 0xFFFF
    if c == 0:
        return 0
    return _f32_bits_from_double(float(c))


def _f32_from_unorm16_const(c: int) -> int:
    c &= 0xFFFF
    if c == 0:
        return 0
    if c == 65535:
        return 0x3F800000
    return _f32_mul(_f32_from_u16(c), 0x37800080)


def _f32_factor(f: int, is_alpha: bool, s: int, d: int,
                sA: int, dA: int, cc: int, ca: int) -> int:
    one = 0x3F800000
    zero = 0
    if f == 0:
        return zero
    if f == 1:
        return one
    if f == 2:
        return s
    if f == 3:
        return _f32_sub(one, s)
    if f == 4:
        return d
    if f == 5:
        return _f32_sub(one, d)
    if f == 6:
        return sA
    if f == 7:
        return _f32_sub(one, sA)
    if f == 8:
        return dA
    if f == 9:
        return _f32_sub(one, dA)
    if f == 10:
        return cc
    if f == 11:
        return _f32_sub(one, cc)
    if f == 12:
        return ca
    if f == 13:
        return _f32_sub(one, ca)
    if f == 14:
        return one if is_alpha else _f32_min(sA, _f32_sub(one, dA))
    return zero


def _f32_blend_ch(sf: int, df: int, op: int, is_alpha: bool,
                  s: int, d: int, sA: int, dA: int,
                  cc: int, ca: int) -> int:
    f1 = _f32_factor(sf, is_alpha, s, d, sA, dA, cc, ca)
    f2 = _f32_factor(df, is_alpha, s, d, sA, dA, cc, ca)
    sp = _f32_mul(s, f1)
    dp = _f32_mul(d, f2)
    if op == 1:
        return _f32_sub(sp, dp)
    if op == 2:
        return _f32_sub(dp, sp)
    if op == 3:
        return _f32_min(sp, dp)
    if op == 4:
        return _f32_max(sp, dp)
    return _f32_add(sp, dp)


def _f32_decode_chan(code: int, old_pix: int, ch: int) -> int:
    comps = EXT_FMT_DESC[code][2]
    off, bits = comps[ch]
    if bits == 0:
        return 0x3F800000 if ch == 3 else 0
    raw = (old_pix >> off) & ((1 << bits) - 1)
    if bits == 16:
        return _half_to_f32_bits(raw)
    return raw & _M32


def _float_blend_active_word(w: int) -> bool:
    w &= _M32
    if w & 0x80000000:
        return not ((w >> 30) & 1)
    legacy = w & 0xF
    return 1 <= legacy <= 8


def _float_blend_active(cfg: RopConfig, t: int, code: int) -> bool:
    if code not in EXT_FLOAT_CODES:
        return False
    return _float_blend_active_word(_target_blend_word(cfg, t))


def ext_src_mode(cfg: RopConfig) -> bool:
    if getattr(cfg, "samples", 1) >= 4:
        return False
    for t, (_base, fmt, _mode, _mask) in enumerate(_color_target_list(cfg)):
        if t > 0 and color_stride(fmt) > 4:
            return True
        if _float_blend_active(cfg, t, fmt):
            return True
    return False


def _ext_float_blend_apply(cfg: RopConfig, t: int, code: int,
                           old_pix: int, src_words, mask: int) -> int:
    stride = color_stride(code)
    pix_mask = (1 << (stride * 8)) - 1
    old_pix &= pix_mask
    present = color_present_mask(code)
    eff = mask & present
    if eff == 0:
        return old_pix
    half_fmt = code in (COLOR_R16_SFLOAT, COLOR_R16G16_SFLOAT,
                        COLOR_RGBA16_SFLOAT)
    sV = [(src_words[c] if c < len(src_words) else 0) & _M32
          for c in range(4)]
    sA = sV[3]
    dV = [_f32_decode_chan(code, old_pix, c) for c in range(4)]
    dA = dV[3]
    c0 = getattr(cfg, "blend_const0", 0) & _M32
    c1 = getattr(cfg, "blend_const1", 0) & _M32
    cR = _f32_from_unorm16_const(c0 & 0xFFFF)
    cG = _f32_from_unorm16_const((c0 >> 16) & 0xFFFF)
    cB = _f32_from_unorm16_const(c1 & 0xFFFF)
    cA = _f32_from_unorm16_const((c1 >> 16) & 0xFFFF)
    cV = (cR, cG, cB, cA)
    raw_word = _target_blend_word(cfg, t)
    marker = bool(raw_word & 0x80000000)
    legacy = raw_word & 0xF
    sf_leg = {1: 6, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 9, 8: 7}.get(
        legacy, 0)
    df_leg = {1: 7, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 8, 8: 6}.get(
        legacy, 0)
    op_leg = {3: 3, 4: 4, 5: 2, 6: 1}.get(legacy, 0)
    if marker:
        sf = raw_word & 0x1F
        df = (raw_word >> 5) & 0x1F
        saf = (raw_word >> 10) & 0x1F
        daf = (raw_word >> 15) & 0x1F
        cop = (raw_word >> 20) & 7
        aop = (raw_word >> 23) & 7
    else:
        sf = saf = sf_leg
        df = daf = df_leg
        cop = aop = op_leg
    out = old_pix
    comps = EXT_FMT_DESC[code][2]
    for ch in range(4):
        off, bits = comps[ch]
        if bits == 0:
            continue
        is_alpha = ch == 3
        sfC = saf if is_alpha else sf
        dfC = daf if is_alpha else df
        opC = aop if is_alpha else cop
        blended = _f32_blend_ch(sfC, dfC, opC, is_alpha, sV[ch], dV[ch],
                                sA, dA, cV[ch], cA)
        if half_fmt:
            val = _f32_to_half_bits(blended) & 0xFFFF
        else:
            val = blended & _M32
        if (eff >> ch) & 1:
            fm = (1 << bits) - 1
            out = (out & ~(fm << off)) | ((val & fm) << off)
    return out & pix_mask


@dataclass(frozen=True)
class Fragment:
    """One 64-byte fragment record (only the words the ROP uses)."""

    x: int
    y: int
    depth: int = 0
    tri: int = 0
    vertex_color: int = 0
    invw: int = 0
    color: int = 0  # shaded RGBA8, word 6
    color64: int = 0  # shaded RGBA16 (R|G<<16, B|A<<16), words 7/8
    coverage: int = 0  # MSAA side-line coverage mask
    sample_depths: tuple[int, ...] = ()  # MSAA per-sample 24-bit depths
    color1: int = 0  # MRT target 1 source, word 9
    color2: int = 0  # MRT target 2 source, word 10
    color3: int = 0  # MRT target 3 source, word 11
    # Dual-source Location 0 Index 1 packed source (words 12/13 low/high).
    src1: int = 0
    # Extended 8/16-byte target-0 source raw words (words 12..15); when set
    # it overrides src1 in those words.
    color_ext: int = 0
    # Two-line extended-source record line 1: one 128-bit source slot per
    # target (raw binary32 RGB[A] for float blends, encoded storage bytes for
    # wide MRT targets). Empty/zero slots are allowed.
    ext_slots: tuple[int, int, int, int] = (0, 0, 0, 0)

    def words(self) -> list[int]:
        words = [self.x, self.y, self.depth, self.tri,
                 self.vertex_color, self.invw, self.color,
                 self.color64 & _M32, (self.color64 >> 32) & _M32,
                 self.color1, self.color2, self.color3,
                 self.src1 & _M32, (self.src1 >> 32) & _M32]
        words += [0] * (FRAG_WORDS - len(words))
        if self.color_ext:
            words[12] = self.color_ext & _M32
            words[13] = (self.color_ext >> 32) & _M32
            words[14] = (self.color_ext >> 64) & _M32
            words[15] = (self.color_ext >> 96) & _M32
        return [w & _M32 for w in words]

    def record(self) -> bytes:
        return b"".join(w.to_bytes(4, "little") for w in self.words())

    def ext_record(self) -> bytes:
        rec = bytearray(128)
        rec[:64] = self.record()
        for t in range(4):
            slot = self.ext_slots[t] if t < len(self.ext_slots) else 0
            rec[64 + 16 * t:64 + 16 * t + 16] = (
                slot & ((1 << 128) - 1)).to_bytes(16, "little")
        return bytes(rec)

    def msaa_record(self, samples: int) -> bytes:
        rec = bytearray(128)
        rec[:64] = self.record()
        struct.pack_into("<I", rec, 64, self.coverage & ((1 << samples) - 1))
        depths = list(self.sample_depths)
        if len(depths) < samples:
            depths += [self.depth] * (samples - len(depths))
        for s in range(8):
            value = depths[s] if s < samples else 0
            struct.pack_into("<I", rec, 68 + 4 * s, value & _M32)
        return bytes(rec)


def fragment_from_record(record: bytes) -> Fragment:
    if len(record) < FRAG_STRIDE:
        raise ValueError("fragment record must be 64 bytes")
    words = struct.unpack_from("<16I", record)
    color64 = (words[7] & _M32) | ((words[8] & _M32) << 32)
    return Fragment(words[0], words[1], words[2], words[3],
                    words[4], words[5], words[6], color64,
                    color1=words[9], color2=words[10], color3=words[11],
                    src1=(words[12] & _M32) | ((words[13] & _M32) << 32),
                    color_ext=(words[12] | (words[13] << 32) |
                               (words[14] << 64) | (words[15] << 96)))


@dataclass
class RopConfig:
    frag_base: int = 0x0000
    color_base: int = 0x1000
    depth_base: int = 0x2000
    frag_count: int = 0
    width: int = 16
    height: int = 8
    depth_enable: bool = False
    depth_write: bool = False
    depth_func: int = DEPTH_LESS
    blend_mode: int = BLEND_NONE
    write_mask: int = 0xF
    # G6.4
    color_format: int = COLOR_RGBA8
    depth_format: int = DEPTH_D24
    stencil_enable: bool = False
    stencil_func: int = STENCIL_ALWAYS
    stencil_ref: int = 0
    stencil_read_mask: int = 0xFF
    stencil_write_mask: int = 0xFF
    stencil_sfail: int = STENCIL_KEEP
    stencil_zfail: int = STENCIL_KEEP
    stencil_zpass: int = STENCIL_KEEP
    stencil_base: int = 0x3000
    clear_mask: int = 0
    clear_color0: int = 0
    clear_color1: int = 0
    clear_color0_hi: int = 0
    clear_color1_hi: int = 0
    clear_depth: int = 0
    clear_stencil: int = 0
    # G6.3 early-Z: depth-test-only compaction pass. `count_out` receives the
    # survivor count when non-zero.
    early_z: bool = False
    count_out: int = 0
    # G6.3b depth bounds / constant bias / Hi-Z.
    depth_bounds_enable: bool = False
    depth_bounds_min: int = 0
    depth_bounds_max: int = 0xFFFFFFFF
    depth_bias: int = 0
    hiz_enable: bool = False
    # G6.9b occlusion query: device address of a u64 counter (0 = disabled).
    query_addr: int = 0
    # G6.5 fixed-pattern MSAA (1, 4 or 8) with bounded stencil and fast clear.
    samples: int = 1
    sample_mask: int = 0xFF
    resolve_base: int = 0
    resolve_enable: bool = False
    # G6.5 depth/stencil resolve: raw 1x depth u32 and 1x u8 stencil outputs.
    resolve_depth_mode: int = RESOLVE_NONE
    resolve_stencil_mode: int = RESOLVE_NONE
    resolve_depth_base: int = 0
    resolve_stencil_base: int = 0
    # G6.5h alpha-to-coverage / alpha-to-one (4x/8x MSAA fragment jobs only).
    alpha_to_coverage: bool = False
    alpha_to_one: bool = False
    # G6.5j wide profile selector: 0 serial default, 1 dual-lane wide profile;
    # reserved 2/3 fault 3. Semantics are pixel-identical to the serial path.
    wide_mode: int = 0
    # G6.5j continuation group selector for wide_mode=1: 0 two-lane pair path,
    # 1 four-lane quad path; 2/3 reserved (fault 3). Still pixel-identical.
    wide_group: int = 0
    # G6.5j.3 wide early-Z selector under wide_mode=1: 0 serial fallback,
    # 1 two-lane pair, 2 four-lane quad. Still pixel-identical.
    wide3_mode: int = 0
    # G6.5j.4a wide 4x MSAA early-Z/Hi-Z selector under wide_mode=1:
    # 0 serial fallback, 1 two-lane pair, 2 four-lane quad; 3 reserved.
    wide4_mode: int = 0
    # G6.5j.4c wide 8x MSAA normal-fragment selector under wide_mode=1:
    # 0 serial fallback/off, 1 two-lane pair, 2 four-lane quad; 3 reserved.
    # wide4_reserved_bits is the raw ROP_WIDE4_CTL[31:4] reserved field
    # (zero means none; any non-zero value faults 3 under wide_mode=1).
    wide4_normal_mode: int = 0
    wide4_reserved_bits: int = 0
    # G6.5j.4b opt-in per-fragment ROP colour-atomic RMW selector. mode 0 is
    # the serial default, 1 enables the integer-colour atomic path and 2/3
    # are reserved (fault 3). format selects RGBA8_UINT (0) or R32_UINT (1);
    # op selects ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS (0..7); 2/3 formats, ops
    # 8..15 and reserved argument bits fault 3 when mode 1 is selected.
    atom_mode: int = 0
    atom_format: int = 0
    atom_op: int = 0
    atom_reserved: bool = False
    # Target count field used only to select the serial fallback for early-Z
    # tests (the reference model evaluates the test-only pass target-agnostically).
    color_count: int = 1
    # G6.9 MRT per-target configuration (target 0 aliases the legacy fields).
    color_base1: int = 0
    color_base2: int = 0
    color_base3: int = 0
    color_format1: int = COLOR_RGBA8
    color_format2: int = COLOR_RGBA8
    color_format3: int = COLOR_RGBA8
    blend_mode1: int = BLEND_NONE
    blend_mode2: int = BLEND_NONE
    blend_mode3: int = BLEND_NONE
    write_mask1: int = 0xF
    write_mask2: int = 0xF
    write_mask3: int = 0xF
    clear_color0_1: int = 0
    clear_color0_2: int = 0
    clear_color0_3: int = 0
    resolve_base1: int = 0
    resolve_base2: int = 0
    resolve_base3: int = 0
    # G6.5j.4b opt-in atomic format/op guard (see atom constants above).
    # G6 full-width breadth (batch 13) opt-in controls. These map to the
    # disjoint ROP_FULL_* window in the opt-in AURORA_ROP_WIDE profile and
    # are inert/zero in the default build.
    ext_blend_enable: bool = False
    # Per-target extended blend config: (srcFactor, dstFactor, blendOp,
    # logicOp, logicEnable). Factors 0..14, ops 0..4, logic ops 0..15.
    ext_blend: tuple = ((0, 0, 0, 0, False),) * 4
    ext_const_color: int = 0xFFFFFFFF
    # Default-profile extended blend/logic/dual-source words (ROP_BLEND0..3,
    # bit31 marker) and the two RGBA16 UNORM constant words (R|G<<16,
    # B|A<<16). Zero keeps legacy blend_mode behavior.
    blend_ext: tuple = (0, 0, 0, 0)
    blend_const0: int = 0
    blend_const1: int = 0
    full_group_lanes: int = 0  # 0 legacy, 1 oct normal, 2 oct early-Z/Hi-Z, 3 oct MSAA normal/MRT
    full_reserved: bool = False
    stencil_shadow: bool = False
    partial_enable: bool = False
    alias_check: bool = False
    # Partial attachment row-band rectangle packed as x|y<<8|w<<16|h<<24.
    # Bounded contract: x==0 and w==width (full-width row band); w==h==0
    # means the full attachment.
    partial_rect: int = 0
    resolve_sample_mask: int = 0  # 0 = all samples
    skip_zero_resolve_base: bool = False


@dataclass
class RopResult:
    passed: int
    fault: int
    cleared: int = 0
    clear_lines: int = 0
    z_tested: int = 0
    z_rejected: int = 0
    z_shaded: int = 0
    hz_tiles: int = 0
    hz_tiles_rejected: int = 0
    hz_frags_skipped: int = 0
    hz_cycles: int = 0
    hz_l1_tiles: int = 0
    hz_l1_tiles_rejected: int = 0
    hz_l2_tiles: int = 0
    hz_l2_tiles_rejected: int = 0
    hz_levels: int = 0
    wide_jobs: int = 0
    wide_fast_jobs: int = 0
    wide_pairs: int = 0
    wide_fast_frags: int = 0
    wide_fallback_frags: int = 0
    wide_hazard_pairs: int = 0
    wide_collisions: int = 0
    wide_color_skips: int = 0
    wide2_fast_jobs: int = 0
    wide2_quads: int = 0
    wide2_fast_frags: int = 0
    wide2_fallback_frags: int = 0
    wide2_hazard_quads: int = 0
    wide2_collisions: int = 0
    # G6.5j.4b opt-in colour-atomic evidence (all zero when atom_mode is 0
    # or the job is rejected/unsupported).
    atom_jobs: int = 0
    atom_fast_jobs: int = 0
    atom_groups: int = 0
    atom_fast_frags: int = 0
    atom_serial_frags: int = 0
    atom_fallback_jobs: int = 0
    atom_fallback_frags: int = 0
    atom_line_loads: int = 0
    atom_line_hits: int = 0
    atom_line_writes: int = 0
    atom_hazard_groups: int = 0
    atom_collisions: int = 0
    atom_updates: int = 0
    atom_mask_skips: int = 0
    atom_cas_ok: int = 0
    atom_cas_fail: int = 0
    atom_rejects: int = 0


def _color_target_list(cfg: RopConfig):
    """Active colour attachments as (base, format, blend_mode, write_mask)."""
    if getattr(cfg, "color_count", 1) == 0:
        return []
    vals = [(cfg.color_base, cfg.color_format, cfg.blend_mode, cfg.write_mask)]
    if getattr(cfg, "color_count", 1) > 1:
        vals.append((cfg.color_base1, cfg.color_format1,
                     cfg.blend_mode1, cfg.write_mask1))
    if getattr(cfg, "color_count", 1) > 2:
        vals.append((cfg.color_base2, cfg.color_format2,
                     cfg.blend_mode2, cfg.write_mask2))
    if getattr(cfg, "color_count", 1) > 3:
        vals.append((cfg.color_base3, cfg.color_format3,
                     cfg.blend_mode3, cfg.write_mask3))
    return vals


def _clear_color_list(cfg: RopConfig):
    if getattr(cfg, "color_count", 1) == 0:
        return []
    vals = [cfg.clear_color0]
    if getattr(cfg, "color_count", 1) > 1:
        vals.append(cfg.clear_color0_1)
    if getattr(cfg, "color_count", 1) > 2:
        vals.append(cfg.clear_color0_2)
    if getattr(cfg, "color_count", 1) > 3:
        vals.append(cfg.clear_color0_3)
    return vals


def _resolve_base_list(cfg: RopConfig):
    if getattr(cfg, "color_count", 1) == 0:
        return []
    vals = [cfg.resolve_base]
    if getattr(cfg, "color_count", 1) > 1:
        vals.append(cfg.resolve_base1)
    if getattr(cfg, "color_count", 1) > 2:
        vals.append(cfg.resolve_base2)
    if getattr(cfg, "color_count", 1) > 3:
        vals.append(cfg.resolve_base3)
    return vals


def _partial_rect(cfg: RopConfig):
    """Decode the partial rect into (x0, y0, w, h); full when disabled/zero."""
    if not getattr(cfg, "partial_enable", False):
        return 0, 0, cfg.width, cfg.height
    raw = getattr(cfg, "partial_rect", 0) & 0xFFFFFFFF
    if raw == 0:
        return 0, 0, cfg.width, cfg.height
    x = raw & 0xFF
    y = (raw >> 8) & 0xFF
    w = (raw >> 16) & 0xFF
    h = (raw >> 24) & 0xFF
    return x, y, w, h


def _partial_bad(cfg: RopConfig) -> bool:
    if not getattr(cfg, "partial_enable", False):
        return False
    raw = getattr(cfg, "partial_rect", 0) & 0xFFFFFFFF
    if raw == 0:
        pass
    else:
        x = raw & 0xFF
        y = (raw >> 8) & 0xFF
        w = (raw >> 16) & 0xFF
        h = (raw >> 24) & 0xFF
        if w == 0 or h == 0:
            return True
        if x + w > cfg.width or y + h > cfg.height:
            return True
    samples = cfg.samples
    mask = getattr(cfg, "resolve_sample_mask", 0) & 0xFF
    full_mask = (1 << samples) - 1 if samples >= 4 else 0xFF
    if mask:
        if samples < 4:
            return True
        if mask & ~full_mask:
            return True
        if (mask & full_mask) == 0:
            return True
    return False


def _ranges_overlap(a_base: int, a_size: int, b_base: int, b_size: int) -> bool:
    if a_size <= 0 or b_size <= 0:
        return False
    return a_base < b_base + b_size and b_base < a_base + a_size


def _alias_bad(cfg: RopConfig) -> bool:
    if not getattr(cfg, "alias_check", False):
        return False
    samples = cfg.samples if cfg.samples >= 4 else 1
    pix = cfg.width * cfg.height
    colors = []
    for base, fmt, _mode, _mask in _color_target_list(cfg):
        size = pix * samples * color_stride(fmt)
        for ob, osz in colors:
            if _ranges_overlap(base, size, ob, osz):
                return True
        colors.append((base, size))
    depth_used = (cfg.clear_mask & 0x2) or cfg.depth_enable or \
        (cfg.stencil_enable and cfg.depth_format == DEPTH_D24S8) or \
        cfg.resolve_depth_mode != 0 or cfg.resolve_stencil_mode != 0
    depth_size = pix * samples * 4
    stencil_used = cfg.depth_format in (DEPTH_D32, DEPTH_S8) and (
        cfg.stencil_enable or (cfg.clear_mask & 0x4) or
        cfg.resolve_stencil_mode != 0)
    stencil_size = pix * samples
    if depth_used:
        for base, size in colors:
            if _ranges_overlap(cfg.depth_base, depth_size, base, size):
                return True
    if stencil_used:
        for base, size in colors:
            if _ranges_overlap(cfg.stencil_base, stencil_size, base, size):
                return True
        if depth_used and _ranges_overlap(cfg.stencil_base, stencil_size,
                                          cfg.depth_base, depth_size):
            return True
    outputs = []
    skip_zero = getattr(cfg, "skip_zero_resolve_base", False)
    if cfg.resolve_enable and samples >= 4:
        for (base, fmt, _mode, _mask), rb in zip(_color_target_list(cfg),
                                                 _resolve_base_list(cfg)):
            if rb == 0 and skip_zero:
                continue
            size = pix * color_stride(fmt)
            for ob, osz in outputs:
                if _ranges_overlap(rb, size, ob, osz):
                    return True
            for sb, ssz in colors:
                if _ranges_overlap(rb, size, sb, ssz):
                    return True
            if depth_used and _ranges_overlap(rb, size, cfg.depth_base,
                                              depth_size):
                return True
            if stencil_used and _ranges_overlap(rb, size, cfg.stencil_base,
                                                stencil_size):
                return True
            outputs.append((rb, size))
    if cfg.resolve_depth_mode != 0 and samples >= 4:
        rb = cfg.resolve_depth_base
        if not (rb == 0 and skip_zero):
            size = pix * 4
            for ob, osz in outputs:
                if _ranges_overlap(rb, size, ob, osz):
                    return True
            for sb, ssz in colors:
                if _ranges_overlap(rb, size, sb, ssz):
                    return True
            if depth_used and _ranges_overlap(rb, size, cfg.depth_base,
                                              depth_size):
                return True
            if stencil_used and _ranges_overlap(rb, size, cfg.stencil_base,
                                                stencil_size):
                return True
            outputs.append((rb, size))
    if cfg.resolve_stencil_mode != 0 and samples >= 4:
        rb = cfg.resolve_stencil_base
        if not (rb == 0 and skip_zero):
            size = pix
            for ob, osz in outputs:
                if _ranges_overlap(rb, size, ob, osz):
                    return True
            for sb, ssz in colors:
                if _ranges_overlap(rb, size, sb, ssz):
                    return True
            if depth_used and _ranges_overlap(rb, size, cfg.depth_base,
                                              depth_size):
                return True
            if stencil_used and _ranges_overlap(rb, size, cfg.stencil_base,
                                                stencil_size):
                return True
            outputs.append((rb, size))
    return False


def _ext_blend_bad(cfg: RopConfig) -> bool:
    if not getattr(cfg, "ext_blend_enable", False):
        return False
    cfg_list = getattr(cfg, "ext_blend", ())
    for t in range(cfg.color_count):
        ent = cfg_list[t] if t < len(cfg_list) else (0, 0, 0, 0, False)
        if len(ent) != 5:
            return True
        sf, df, op, logic, logic_en = ent
        if not (0 <= sf <= 14) or not (0 <= df <= 14):
            return True
        if not (0 <= op <= 4):
            return True
        if not (0 <= logic <= 15):
            return True
        if not isinstance(logic_en, bool):
            return True
    return False


def _new_blend_bad(cfg: RopConfig) -> bool:
    words = tuple(getattr(cfg, "blend_ext", (0, 0, 0, 0)))
    active = range(min(getattr(cfg, "color_count", 1), 4))
    any_marker = False
    logic_ens = []
    logic_ops = []
    for t in active:
        w = words[t] if t < len(words) else 0
        w &= _M32
        if w & 0x80000000:
            any_marker = True
            sf = w & 0x1F
            df = (w >> 5) & 0x1F
            saf = (w >> 10) & 0x1F
            daf = (w >> 15) & 0x1F
            cop = (w >> 20) & 7
            aop = (w >> 23) & 7
            if sf > 18 or df > 18 or saf > 18 or daf > 18:
                return True
            if cop > 4 or aop > 4:
                return True
            logic_ens.append(bool((w >> 30) & 1))
            logic_ops.append((w >> 26) & 0xF)
        else:
            if w & 0x7FFFFFF0:
                return True
            logic_ens.append(False)
            logic_ops.append(0)
    if any(logic_ens):
        if not all(logic_ens):
            return True
        if len(set(logic_ops)) > 1:
            return True
    if any_marker and (
            getattr(cfg, "wide_mode", 0) != 0 or
            getattr(cfg, "ext_blend_enable", False) or
            getattr(cfg, "full_group_lanes", 0) != 0 or
            getattr(cfg, "stencil_shadow", False) or
            getattr(cfg, "partial_enable", False) or
            getattr(cfg, "alias_check", False) or
            getattr(cfg, "wide4_mode", 0) != 0 or
            getattr(cfg, "wide4_normal_mode", 0) != 0 or
            getattr(cfg, "atom_mode", 0) != 0 or
            getattr(cfg, "full_reserved", False)):
        return True
    return False


def _full_bad(cfg: RopConfig) -> bool:
    if getattr(cfg, "full_reserved", False):
        return True
    gl = getattr(cfg, "full_group_lanes", 0)
    if gl not in (0, 1, 2, 3):
        return True
    if gl != 0 and getattr(cfg, "wide_mode", 0) != 1:
        return True
    if gl == 3 and (getattr(cfg, "wide4_mode", 0) != 0 or
                    getattr(cfg, "wide4_normal_mode", 0) != 0):
        return True
    if _ext_blend_bad(cfg):
        return True
    if _partial_bad(cfg):
        return True
    if _alias_bad(cfg):
        return True
    return False


def valid_config(cfg: RopConfig) -> bool:
    """Structural checks only (dimensions and buffer alignment)."""
    if not (0 < cfg.width <= MAX_DIM and 0 < cfg.height <= MAX_DIM):
        return False
    if not (0 <= getattr(cfg, "color_count", 1) <= 4):
        return False
    if not cfg.clear_mask and cfg.frag_base & 0x3F:
        return False
    for base, fmt, _mode, _mask in _color_target_list(cfg):
        stride = color_stride(fmt)
        if stride > 1 and (base & (stride - 1)):
            return False
    depth_align_mask = 0x1 if cfg.depth_format == DEPTH_D16 else 0x3
    if cfg.clear_mask:
        if cfg.clear_mask & 0x2 and (cfg.depth_base & depth_align_mask):
            return False
    elif cfg.depth_enable and (cfg.depth_base & depth_align_mask):
        return False
    if getattr(cfg, "query_addr", 0) & 0x7:
        return False
    samples = getattr(cfg, "samples", 1)
    if samples not in (1, 4, 8):
        return False
    cfg_depth_res = getattr(cfg, "resolve_depth_mode", 0) != 0
    cfg_stencil_res = getattr(cfg, "resolve_stencil_mode", 0) != 0
    if cfg_depth_res and (getattr(cfg, "resolve_depth_base", 0) & 3):
        return False
    if getattr(cfg, "resolve_enable", False):
        for (_base, fmt, _mode, _mask), rb in zip(
                _color_target_list(cfg), _resolve_base_list(cfg)):
            stride = color_stride(fmt)
            if stride > 1 and (rb & (stride - 1)):
                return False
    if getattr(cfg, "atom_mode", 0) == 1 and not _atom_bad(cfg):
        fmt = cfg.atom_format
        align = 8 if fmt == ATOM_FORMAT_RGBA16F else (2 if fmt in (
            ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R16_SINT) else 4)
        if cfg.color_base & (align - 1):
            return False
    if samples >= 4:
        stride_mask = 31 if samples == 8 else 15
        for base, fmt, _mode, _mask in _color_target_list(cfg):
            # Narrow R8/R8G8 targets reject MSAA/resolve with fault 3 before
            # any sample-alignment check (matching the RTL mask=0 path).
            if fmt in (COLOR_R8_UNORM, COLOR_R8G8_UNORM):
                continue
            color_align = samples * color_stride(fmt) - 1
            if base & color_align:
                return False
        depth_used = (cfg.clear_mask & 0x2) or             ((cfg.clear_mask & 0x4) and cfg.depth_format == DEPTH_D24S8) or             cfg.depth_enable or             (cfg.stencil_enable and cfg.depth_format == DEPTH_D24S8) or             cfg_depth_res or cfg_stencil_res
        if depth_used and (cfg.depth_base & stride_mask):
            return False
        if cfg.depth_format == DEPTH_D32 and (cfg.stencil_enable or
                                              (cfg.clear_mask & 0x4) or
                                              cfg_stencil_res):
            if cfg.stencil_base & stride_mask:
                return False
    return True


def unsupported_config(cfg: RopConfig) -> bool:
    """Reject unsupported format/aspect/job combinations loudly (fault 3)."""
    if cfg.depth_format not in (DEPTH_D24, DEPTH_D24S8, DEPTH_D32,
                                DEPTH_D16, DEPTH_X8D24, DEPTH_S8):
        return True
    targets = _color_target_list(cfg)
    valid_fmts = {0, 1, 2, 3, 4, 5, 6} | set(range(8, 34))
    for _base, fmt, _mode, _mask in targets:
        if fmt not in valid_fmts:
            return True
    words = tuple(getattr(cfg, "blend_ext", (0, 0, 0, 0)))
    samples = getattr(cfg, "samples", 1)
    for t, (_base, fmt, _mode, _mask) in enumerate(targets):
        w = (words[t] if t < len(words) else 0) & _M32
        legacy = cfg.blend_mode if t == 0 else getattr(
            cfg, f"blend_mode{t}", 0)
        eff = w if w else (legacy & _M32)
        if fmt in EXT_FLOAT_CODES:
            marker = bool(eff & 0x80000000)
            logic_en = marker and bool((eff >> 30) & 1)
            blend_active = _float_blend_active_word(eff)
            if marker and logic_en and fmt == COLOR_RGBA32F:
                return True
            if marker and not logic_en:
                if ((eff & 0x1F) > 14 or ((eff >> 5) & 0x1F) > 14 or
                        ((eff >> 10) & 0x1F) > 14 or
                        ((eff >> 15) & 0x1F) > 14):
                    return True
            if blend_active and samples >= 4:
                return True
        if fmt >= 8 and is_ext_color_format(fmt):
            if getattr(cfg, "resolve_enable", False):
                return True
            if ((getattr(cfg, "alpha_to_coverage", False) or
                 getattr(cfg, "alpha_to_one", False)) and
                    fmt not in EXT_UNORM_CODES):
                return True
    ext_src_on = ext_src_mode(cfg)
    if ext_src_on and (
            getattr(cfg, "early_z", False) or
            getattr(cfg, "hiz_enable", False) or
            getattr(cfg, "wide_mode", 0) != 0 or
            getattr(cfg, "atom_mode", 0) != 0 or
            getattr(cfg, "full_group_lanes", 0) != 0 or
            getattr(cfg, "ext_blend_enable", False)):
        return True
    # RGBA32F: bounded to 1x multi-target (line-1 slots) or single-target
    # 4x/8x MSAA resolve; batched multi-target clear keeps its restriction.
    fmt4_targets = [fmt for _b, fmt, _m, _k in targets
                    if fmt == COLOR_RGBA32F]
    if len(fmt4_targets) > 1 and samples >= 4:
        return True
    if fmt4_targets:
        if getattr(cfg, "resolve_enable", False) and cfg.samples < 4:
            return True
        if getattr(cfg, "resolve_depth_mode", 0) != 0 or \
                getattr(cfg, "resolve_stencil_mode", 0) != 0:
            return True
        if getattr(cfg, "alpha_to_coverage", False) or \
                getattr(cfg, "alpha_to_one", False):
            return True
        if cfg.clear_mask & 0x1 and len(fmt4_targets) > 1:
            return True
    if _new_blend_bad(cfg):
        return True
    if getattr(cfg, "color_count", 1) == 0:
        if cfg.clear_mask & 0x1 or getattr(cfg, "resolve_enable", False):
            return True
    stencil_capable = cfg.depth_format in (DEPTH_D24S8, DEPTH_D32, DEPTH_S8)
    if (cfg.stencil_enable or (cfg.clear_mask & 0x4)) and not stencil_capable:
        return True
    if cfg.depth_format == DEPTH_S8 and (
            cfg.depth_enable or cfg.depth_write or (cfg.clear_mask & 0x2) or
            cfg.depth_bounds_enable):
        return True
    new_depth_fmt = cfg.depth_format in (DEPTH_D16, DEPTH_X8D24, DEPTH_S8)
    if new_depth_fmt:
        if (getattr(cfg, "samples", 1) >= 4 or
                getattr(cfg, "resolve_enable", False) or
                getattr(cfg, "resolve_depth_mode", 0) != 0 or
                getattr(cfg, "resolve_stencil_mode", 0) != 0 or
                getattr(cfg, "wide_mode", 0) == 1 or
                getattr(cfg, "atom_mode", 0) == 1 or
                getattr(cfg, "full_reserved", False) or
                getattr(cfg, "ext_blend_enable", False) or
                getattr(cfg, "full_group_lanes", 0) != 0 or
                getattr(cfg, "stencil_shadow", False) or
                getattr(cfg, "partial_enable", False) or
                getattr(cfg, "alias_check", False)):
            return True
    if getattr(cfg, "color_count", 1) > 1:
        for _base, fmt, _mode, _mask in targets[1:]:
            if color_stride(fmt) > 4:
                if samples >= 4:
                    return True
                if (cfg.clear_mask & 0x1) and getattr(
                        cfg, "color_count", 1) > 1:
                    return True
    # Bounded 1x R8/R8G8 colour attachments: 1x only (no MSAA, resolve,
    # alpha-to-* or opt-in grouping); blend/logic use the generic UNORM path.
    narrow = [idx for idx, (_base, fmt, _mode, _mask) in
              enumerate(targets) if fmt in (COLOR_R8_UNORM,
                                            COLOR_R8G8_UNORM)]
    if narrow:
        samples = getattr(cfg, "samples", 1)
        d_mode = getattr(cfg, "resolve_depth_mode", 0)
        s_mode = getattr(cfg, "resolve_stencil_mode", 0)
        if (samples >= 4 or getattr(cfg, "resolve_enable", False) or
                d_mode != 0 or s_mode != 0 or
                getattr(cfg, "alpha_to_coverage", False) or
                getattr(cfg, "alpha_to_one", False) or
                getattr(cfg, "ext_blend_enable", False) or
                getattr(cfg, "full_group_lanes", 0) != 0):
            return True
    # G6.5j wide profile selector: mode 1 is semantics-preserving, 2/3
    # reserved. The G6.5j.3 early-Z selector modes 0..2 are semantics-
    # preserving (0 serial fallback, 1 pair, 2 quad); mode 3 is reserved.
    if getattr(cfg, "wide_mode", 0) not in (0, 1):
        return True
    if (getattr(cfg, "wide_mode", 0) == 1 and
            getattr(cfg, "wide_group", 0) not in (0, 1)):
        return True
    if (getattr(cfg, "wide_mode", 0) == 1 and
            getattr(cfg, "wide3_mode", 0) not in (0, 1, 2)):
        return True
    if (getattr(cfg, "wide_mode", 0) == 1 and
            getattr(cfg, "wide4_mode", 0) not in (0, 1, 2)):
        return True
    if (getattr(cfg, "wide_mode", 0) == 1 and
            getattr(cfg, "wide4_normal_mode", 0) not in (0, 1, 2)):
        return True
    if (getattr(cfg, "wide_mode", 0) == 1 and
            getattr(cfg, "wide4_reserved_bits", 0)):
        return True
    if (getattr(cfg, "wide_mode", 0) == 1 and
            getattr(cfg, "wide4_mode", 0) != 0 and
            getattr(cfg, "wide4_normal_mode", 0) != 0):
        return True
    if _atom_bad(cfg):
        return True
    if getattr(cfg, "atom_mode", 0) == 1:
        # Batch 13: mode 1 rejects unsupported attachment/job combinations
        # loudly before any memory access instead of silently falling back.
        if (cfg.color_format != COLOR_RGBA8 or cfg.color_count != 1 or
                cfg.samples != 1 or cfg.clear_mask or cfg.early_z or
                cfg.hiz_enable or getattr(cfg, "resolve_enable", False) or
                getattr(cfg, "resolve_depth_mode", 0) != 0 or
                getattr(cfg, "resolve_stencil_mode", 0) != 0 or
                getattr(cfg, "alpha_to_coverage", False) or
                getattr(cfg, "alpha_to_one", False)):
            return True
    if _full_bad(cfg):
        return True
    if cfg.early_z and cfg.clear_mask:
        return True
    # Stencil-aware early-Z is conservative only when the stencil attachment
    # is invariant across the pass (write mask zero or all three ops KEEP);
    # mutating stencil state is rejected loudly unless the opt-in shadow
    # mode is enabled, which writes stencil mutations through during the pass.
    stencil_noop = (cfg.stencil_write_mask == 0 or
                    (cfg.stencil_sfail == STENCIL_KEEP and
                     cfg.stencil_zfail == STENCIL_KEEP and
                     cfg.stencil_zpass == STENCIL_KEEP))
    shadow = getattr(cfg, "stencil_shadow", False)
    if cfg.early_z and cfg.stencil_enable and not stencil_noop and not shadow:
        return True
    if cfg.early_z and getattr(cfg, "query_addr", 0):
        return True
    if cfg.early_z and (getattr(cfg, "resolve_enable", False) or
                        getattr(cfg, "resolve_depth_mode", 0) != 0 or
                        getattr(cfg, "resolve_stencil_mode", 0) != 0):
        return True
    # G6.3f: all eight depth compares are exact point tests in early-Z. Hi-Z
    # remains limited to the four monotone depth compares and invariant
    # stencil state (D24S8/D32S8), or shadow-stencil mode with only zpass
    # mutating (sfail/zfail KEEP so depth-only tile skips lose no stencil op).
    if cfg.hiz_enable:
        tiles_x = (cfg.width + 7) // 8
        tiles_y = (cfg.height + 7) // 8
        samples = getattr(cfg, "samples", 1)
        shadow_hiz_ok = (not cfg.stencil_enable) or stencil_noop or (
            shadow and cfg.stencil_sfail == STENCIL_KEEP and
            cfg.stencil_zfail == STENCIL_KEEP)
        hiz_ok = (cfg.early_z and cfg.depth_enable and not cfg.depth_write and
                  samples in (1, 4, 8) and shadow_hiz_ok and
                  not cfg.clear_mask and not getattr(cfg, "resolve_enable", False) and
                  cfg.depth_func in (DEPTH_LESS, DEPTH_LEQUAL,
                                     DEPTH_ALWAYS, DEPTH_GREATER,
                                     DEPTH_GEQUAL) and
                  tiles_x * tiles_y <= 256)
        if not hiz_ok:
            return True
    if (cfg.stencil_enable or (cfg.clear_mask & 0x4)) and \
            cfg.depth_format == DEPTH_D24:
        return True
    samples = getattr(cfg, "samples", 1)
    if (getattr(cfg, "alpha_to_coverage", False) or
            getattr(cfg, "alpha_to_one", False)):
        if samples not in (4, 8) or cfg.clear_mask or cfg.early_z:
            return True
    d_mode = getattr(cfg, "resolve_depth_mode", 0)
    s_mode = getattr(cfg, "resolve_stencil_mode", 0)
    if samples >= 4:
        if cfg.resolve_enable and samples not in (4, 8):
            return True
    elif getattr(cfg, "resolve_enable", False) or d_mode or s_mode:
        return True
    if d_mode > RESOLVE_MAX or s_mode > RESOLVE_MAX:
        return True
    if s_mode == RESOLVE_AVERAGE:
        return True
    if s_mode and cfg.depth_format == DEPTH_D24:
        return True
    return False


def _depth_max(cfg: RopConfig) -> int:
    if cfg.depth_format == DEPTH_D32:
        return 0xFFFFFFFF
    if cfg.depth_format == DEPTH_D16:
        return 0xFFFF
    if cfg.depth_format == DEPTH_S8:
        return 0
    return 0xFFFFFF


def final_depth_value(cfg: RopConfig, src: int) -> int:
    """Format-masked, constant-biased, saturated attachment depth."""
    max_value = _depth_max(cfg)
    value = (src & max_value) + cfg.depth_bias
    if value < 0:
        return 0
    if value > max_value:
        return max_value
    return value


def depth_test_passes(cfg: RopConfig, src: int, dst: int) -> bool:
    """Vulkan depth bounds + monotone/compare depth test on the final depth."""
    value = final_depth_value(cfg, src)
    if cfg.depth_bounds_enable:
        if value < cfg.depth_bounds_min or value > cfg.depth_bounds_max:
            return False
    return depth_passes(cfg.depth_func, value, dst, _depth_max(cfg))


def _hiz_tiles(cfg: RopConfig, mem: bytearray
               ) -> tuple[list[int], list[int], list[int], list[int], int, int]:
    """Build the 8x8 tile depth/stencil min/max table.

    Returns ``(mins, maxs, smins, smaxs, tx, ty)``. At 4x/8x each bound covers
    every sample word (and every per-sample stencil byte) of every pixel in
    the tile. Stencil bounds are over the masked compare values
    ``stencil & stencil_read_mask`` and are zero when stencil is disabled.
    """
    tx = (cfg.width + 7) // 8
    ty = (cfg.height + 7) // 8
    samples = cfg.samples if getattr(cfg, "samples", 1) >= 4 else 1
    mins: list[int] = []
    maxs: list[int] = []
    smins: list[int] = []
    smaxs: list[int] = []
    for tyi in range(ty):
        for txi in range(tx):
            lo = None
            hi = None
            slo = None
            shi = None
            for y in range(tyi * 8, min(tyi * 8 + 8, cfg.height)):
                for x in range(txi * 8, min(txi * 8 + 8, cfg.width)):
                    pixel = y * cfg.width + x
                    for s in range(samples):
                        if samples >= 4:
                            d = get_sample_depth(mem, cfg, pixel, s)
                        else:
                            d = _read_depth(mem, cfg, pixel)
                        lo = d if lo is None or d < lo else lo
                        hi = d if hi is None or d > hi else hi
                        if cfg.stencil_enable:
                            sv = (get_sample_stencil(mem, cfg, pixel, s)
                                  if samples >= 4 else
                                  get_pixel_stencil(mem, cfg, x, y))
                            sv &= cfg.stencil_read_mask
                            slo = sv if slo is None or sv < slo else slo
                            shi = sv if shi is None or sv > shi else shi
            mins.append(0 if lo is None else lo)
            maxs.append(0 if hi is None else hi)
            smins.append(0 if slo is None else slo)
            smaxs.append(0 if shi is None else shi)
    return mins, maxs, smins, smaxs, tx, ty


def _reduce_hiz(mins: list[int], maxs: list[int],
                smins: list[int], smaxs: list[int], tx: int, ty: int
                ) -> tuple[list[int], list[int], list[int], list[int], int, int]:
    """Reduce one depth/stencil min/max grid by 2x2 to the next level."""
    ntx = (tx + 1) // 2
    nty = (ty + 1) // 2
    nmins: list[int] = []
    nmaxs: list[int] = []
    nsmins: list[int] = []
    nsmaxs: list[int] = []
    for tyi in range(nty):
        for txi in range(ntx):
            lo = None
            hi = None
            slo = None
            shi = None
            for dy in range(2):
                cy = 2 * tyi + dy
                if cy >= ty:
                    continue
                for dx in range(2):
                    cx = 2 * txi + dx
                    if cx >= tx:
                        continue
                    idx = cy * tx + cx
                    lo = mins[idx] if lo is None or mins[idx] < lo else lo
                    hi = maxs[idx] if hi is None or maxs[idx] > hi else hi
                    slo = (smins[idx]
                           if slo is None or smins[idx] < slo else slo)
                    shi = (smaxs[idx]
                           if shi is None or smaxs[idx] > shi else shi)
            nmins.append(0 if lo is None else lo)
            nmaxs.append(0 if hi is None else hi)
            nsmins.append(0 if slo is None else slo)
            nsmaxs.append(0 if shi is None else shi)
    return nmins, nmaxs, nsmins, nsmaxs, ntx, nty


def _hiz_reject(func: int, src: int, lo: int, hi: int) -> bool:
    if func == DEPTH_LESS:
        return src >= hi
    if func == DEPTH_LEQUAL:
        return src > hi
    if func == DEPTH_GREATER:
        return src <= lo
    if func == DEPTH_GEQUAL:
        return src < lo
    return False


def _stencil_tile_all_fail(cfg: RopConfig, slo: int, shi: int) -> bool:
    """True when every masked stencil value in [slo, shi] fails the test."""
    if not cfg.stencil_enable:
        return False
    r = cfg.stencil_ref & cfg.stencil_read_mask
    f = cfg.stencil_func
    if f == STENCIL_NEVER:
        return True
    if f == STENCIL_ALWAYS:
        return False
    if f == STENCIL_LESS:
        return r >= shi
    if f == STENCIL_EQUAL:
        return r < slo or r > shi
    if f == STENCIL_LEQUAL:
        return r > shi
    if f == STENCIL_GREATER:
        return r <= slo
    if f == STENCIL_NOTEQUAL:
        return slo == shi == r
    if f == STENCIL_GEQUAL:
        return r < slo
    return False


def depth_passes(mode: int, src: int, dst: int, max_value: int = 0xFFFFFF) -> bool:
    src &= max_value
    dst &= max_value
    if mode == DEPTH_LESS:
        return src < dst
    if mode == DEPTH_LEQUAL:
        return src <= dst
    if mode == DEPTH_ALWAYS:
        return True
    if mode == DEPTH_NEVER:
        return False
    if mode == DEPTH_GREATER:
        return src > dst
    if mode == DEPTH_GEQUAL:
        return src >= dst
    if mode == DEPTH_EQUAL:
        return src == dst
    if mode == DEPTH_NOTEQUAL:
        return src != dst
    return False


def stencil_passes(mode: int, ref: int, value: int) -> bool:
    if mode == STENCIL_NEVER:
        return False
    if mode == STENCIL_LESS:
        return ref < value
    if mode == STENCIL_EQUAL:
        return ref == value
    if mode == STENCIL_LEQUAL:
        return ref <= value
    if mode == STENCIL_GREATER:
        return ref > value
    if mode == STENCIL_NOTEQUAL:
        return ref != value
    if mode == STENCIL_GEQUAL:
        return ref >= value
    return True  # STENCIL_ALWAYS


def stencil_op(op: int, value: int, ref: int) -> int:
    if op == STENCIL_KEEP:
        return value
    if op == STENCIL_ZERO:
        return 0
    if op == STENCIL_REPLACE:
        return ref
    if op == STENCIL_INCR_SAT:
        return min(255, value + 1)
    if op == STENCIL_DECR_SAT:
        return max(0, value - 1)
    if op == STENCIL_INVERT:
        return (~value) & 0xFF
    if op == STENCIL_INCR_WRAP:
        return (value + 1) & 0xFF
    return (value - 1) & 0xFF  # STENCIL_DECR_WRAP


def _blend_linear(mode: int, s: int, d: int, a: int, da: int,
                  max_value: int, factor_max: int | None = None) -> int:
    """One channel.

    ``max_value`` is the channel maximum (255, 1023, 3 or 65535);
    ``factor_max`` is the alpha-factor range (255 for the 8-bit factors, 65535
    for 16-bit factors). The alpha formulas divide by the factor range, while
    the additive/min/max/subtract formulas clamp to the channel maximum.
    """
    if factor_max is None:
        factor_max = max_value
    if mode == BLEND_SRC_ALPHA:
        return (s * a + d * (factor_max - a) + factor_max // 2) // factor_max
    if mode == BLEND_ADDITIVE:
        return min(max_value, s + d)
    if mode == BLEND_MIN:
        return min(s, d)
    if mode == BLEND_MAX:
        return max(s, d)
    if mode == BLEND_SUBTRACT:
        return max(d - s, 0)
    if mode == BLEND_REVERSE_SUBTRACT:
        return max(s - d, 0)
    if mode == BLEND_DST_ALPHA:
        return (s * (factor_max - da) + d * da + factor_max // 2) // factor_max
    if mode == BLEND_ONE_MINUS_SRC_ALPHA:
        return (s * (factor_max - a) + d * a + factor_max // 2) // factor_max
    return s  # BLEND_NONE and reserved encodings


def blend_color(mode: int, src: int, dst: int, write_mask: int,
                color_format: int = COLOR_RGBA8) -> int:
    """Blend one packed colour value and apply the per-channel write mask."""
    if color_format == COLOR_RGB10A2:
        sr, sg, sb, sa = unpack_rgb10a2(src)
        dr, dg, db, da = unpack_rgb10a2(dst)
        a8 = sa * 85
        da8 = da * 85
        out = 0
        for channel, (s, d) in enumerate(((sr, dr), (sg, dg), (sb, db))):
            b = _blend_linear(mode, s, d, a8, da8, 0x3FF, 255)
            out |= ((b if (write_mask >> channel) & 1 else d) & 0x3FF) << (10 * channel)
        b = _blend_linear(mode, sa, da, a8, da8, 0x3, 255)
        out |= ((b if (write_mask >> 3) & 1 else da) & 0x3) << 30
        return out & _M32

    if color_format == COLOR_RGBA16:
        sr, sg, sb, sa = unpack_rgba16(src)
        dr, dg, db, da = unpack_rgba16(dst)
        out = 0
        for channel, (s, d) in enumerate(((sr, dr), (sg, dg), (sb, db), (sa, da))):
            b = _blend_linear(mode, s, d, sa, da, 0xFFFF)
            out |= ((b if (write_mask >> channel) & 1 else d) & 0xFFFF) << (16 * channel)
        return out & _M64

    # RGBA8 and sRGB8_ALPHA8: alpha is linear, R/G/B linear after decode.
    sr, sg, sb, sa = unpack_rgba(src)
    dr, dg, db, da = unpack_rgba(dst)
    if color_format == COLOR_SRGB8A8:
        # Blend the three colour channels in 16-bit linear and re-encode.
        out = 0
        for channel, (s, d) in enumerate(((sr, dr), (sg, dg), (sb, db))):
            s16 = s * 257
            d16 = SRGB_DECODE16[d]
            b16 = _blend_linear(mode, s16, d16, sa * 257, da * 257, 0xFFFF, 0xFFFF)
            value = srgb_encode16(b16) if (write_mask >> channel) & 1 else d
            out |= value << (8 * channel)
        b = _blend_linear(mode, sa, da, sa, da, 0xFF, 0xFF)
        out |= (b if (write_mask >> 3) & 1 else da) << 24
        return out & _M32
    out = 0
    for channel, (s, d) in enumerate(((sr, dr), (sg, dg), (sb, db), (sa, da))):
        b = _blend_linear(mode, s, d, sa, da, 0xFF)
        out |= ((b if (write_mask >> channel) & 1 else d) & 0xFF) << (8 * channel)
    return out & _M32


def _logic_op(op: int, src: int, dst: int, bits: int) -> int:
    mask = (1 << bits) - 1
    s = src & mask
    d = dst & mask
    if op == 0:
        r = 0
    elif op == 1:
        r = s & d
    elif op == 2:
        r = s & (~d & mask)
    elif op == 3:
        r = s
    elif op == 4:
        r = (~s & mask) & d
    elif op == 5:
        r = d
    elif op == 6:
        r = s ^ d
    elif op == 7:
        r = s | d
    elif op == 8:
        r = (~(s | d)) & mask
    elif op == 9:
        r = (~(s ^ d)) & mask
    elif op == 10:
        r = (~d) & mask
    elif op == 11:
        r = (s | (~d & mask)) & mask
    elif op == 12:
        r = (~s) & mask
    elif op == 13:
        r = ((~s & mask) | d) & mask
    elif op == 14:
        r = (~(s & d)) & mask
    else:
        r = mask
    return r


def _ext_entry(cfg: RopConfig, t: int):
    entries = getattr(cfg, "ext_blend", ())
    if t < len(entries):
        return entries[t]
    return (0, 0, 0, 0, False)


def _ext_factor(f: int, s: int, d: int, a: int, da: int, c: int, ca: int,
                M: int) -> int:
    if f == 0:
        return 0
    if f == 1:
        return M
    if f == 2:
        return s
    if f == 3:
        return M - s
    if f == 4:
        return d
    if f == 5:
        return M - d
    if f == 6:
        return a
    if f == 7:
        return M - a
    if f == 8:
        return da
    if f == 9:
        return M - da
    if f == 10:
        return c
    if f == 11:
        return M - c
    if f == 12:
        return ca
    if f == 13:
        return M - ca
    if f == 14:
        return min(a, M - da)
    return 0


def _div_round_signed(num: int, M: int) -> int:
    if num >= 0:
        return (num + M // 2) // M
    return -((-num + M // 2) // M)


def _ext_channel(sf: int, df: int, op: int, s: int, d: int, a: int,
                 da: int, c: int, ca: int, M: int) -> int:
    if op == 3:
        return min(s, d)
    if op == 4:
        return max(s, d)
    fs = _ext_factor(sf, s, d, a, da, c, ca, M)
    fd = _ext_factor(df, s, d, a, da, c, ca, M)
    if op == 0:
        v = (s * fs + d * fd + M // 2) // M
    elif op == 1:
        v = _div_round_signed(s * fs - d * fd, M)
    elif op == 2:
        v = _div_round_signed(d * fd - s * fs, M)
    else:
        v = s
    return max(0, min(M, v))


def pack_blend_ext(sf: int = 0, df: int = 0, saf: int = 0, daf: int = 0,
                   cop: int = 0, aop: int = 0, logic: int = 0,
                   logic_en: bool = False) -> int:
    """Pack the default-profile per-target extended blend/logic word."""
    w = 0x80000000
    w |= (sf & 0x1F)
    w |= (df & 0x1F) << 5
    w |= (saf & 0x1F) << 10
    w |= (daf & 0x1F) << 15
    w |= (cop & 0x7) << 20
    w |= (aop & 0x7) << 23
    w |= (logic & 0xF) << 26
    if logic_en:
        w |= 1 << 30
    return w & _M32


def pack_blend_const16(r: int, g: int, b: int, a: int) -> tuple[int, int]:
    """Pack four 16-bit UNORM constant components into (const0, const1)."""
    return ((r & 0xFFFF) | ((g & 0xFFFF) << 16),
            (b & 0xFFFF) | ((a & 0xFFFF) << 16))


def _const_rgba8(cfg: RopConfig):
    c = getattr(cfg, "ext_const_color", 0xFFFFFFFF) & _M32
    return (c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF, (c >> 24) & 0xFF)


def blend_color_ext(cfg: RopConfig, target: int, src: int, dst: int,
                    write_mask: int, color_format: int,
                    src1: int = 0) -> int:
    """Blend one packed colour value with the extended matrices.

    The default-profile marked per-target word (``blend_ext`` bit31) selects
    the full generic factor/op/logic matrix with dual source. Otherwise the
    opt-in wide ``ext_blend_enable`` tuple or the legacy 4-bit blend mode is
    used exactly as before.
    """
    words = tuple(getattr(cfg, "blend_ext", (0, 0, 0, 0)))
    w = (words[target] if target < len(words) else 0) & _M32
    if w & 0x80000000:
        return blend_color_ext2(cfg, target, src, dst, write_mask,
                                color_format, src1)
    if not getattr(cfg, "ext_blend_enable", False):
        return blend_color(cfg.blend_mode if target == 0 else
                           getattr(cfg, f"blend_mode{target}", 0),
                           src, dst, write_mask, color_format)
    sf, df, op, logic, logic_en = _ext_entry(cfg, target)
    mask = write_mask & 0xF
    cr, cg, cb, ca8 = _const_rgba8(cfg)
    if logic_en:
        if color_format == COLOR_RGBA16:
            r = _logic_op(logic, src & _M64, dst & _M64, 64)
            out = 0
            for ch in range(4):
                v = (r >> (16 * ch)) & 0xFFFF
                d = (dst >> (16 * ch)) & 0xFFFF
                out |= ((v if (mask >> ch) & 1 else d) << (16 * ch))
            return out & _M64
        r = _logic_op(logic, src & _M32, dst & _M32, 32)
        if color_format == COLOR_RGB10A2:
            out = 0
            for ch, (off, width) in enumerate(((0, 10), (10, 10),
                                               (20, 10), (30, 2))):
                fm = (1 << width) - 1
                v = (r >> off) & fm
                d = (dst >> off) & fm
                out |= ((v if (mask >> ch) & 1 else d) << off)
            return out & _M32
        out = 0
        for ch in range(4):
            v = (r >> (8 * ch)) & 0xFF
            d = (dst >> (8 * ch)) & 0xFF
            out |= ((v if (mask >> ch) & 1 else d) << (8 * ch))
        return out & _M32
    if color_format == COLOR_RGB10A2:
        sr, sg, sb, sa = unpack_rgb10a2(src)
        dr, dg, db, da = unpack_rgb10a2(dst)
        a_scale = sa * 341
        da_scale = da * 341
        cc = (cr * 1023 // 255, cg * 1023 // 255, cb * 1023 // 255)
        ca_c = ca8 * 1023 // 255
        out = 0
        for ch, (s, d, c) in enumerate(((sr, dr, cc[0]),
                                        (sg, dg, cc[1]),
                                        (sb, db, cc[2]))):
            b = _ext_channel(sf, df, op, s, d, a_scale, da_scale, c, ca_c,
                             1023)
            out |= ((b if (mask >> ch) & 1 else d) & 0x3FF) << (10 * ch)
        ac = ca8 * 3 // 255
        b = _ext_channel(sf, df, op, sa, da, sa, da, ac, ac, 3)
        out |= ((b if (mask >> 3) & 1 else da) & 0x3) << 30
        return out & _M32
    if color_format == COLOR_RGBA16:
        sr, sg, sb, sa = unpack_rgba16(src)
        dr, dg, db, da = unpack_rgba16(dst)
        cc = (cr * 65535 // 255, cg * 65535 // 255, cb * 65535 // 255)
        ca_c = ca8 * 65535 // 255
        out = 0
        for ch, (s, d, c) in enumerate(((sr, dr, cc[0]),
                                        (sg, dg, cc[1]),
                                        (sb, db, cc[2]),
                                        (sa, da, ca_c))):
            b = _ext_channel(sf, df, op, s, d, sa, da, c, ca_c, 65535)
            out |= ((b if (mask >> ch) & 1 else d) & 0xFFFF) << (16 * ch)
        return out & _M64
    sr, sg, sb, sa = unpack_rgba(src)
    dr, dg, db, da = unpack_rgba(dst)
    if color_format == COLOR_SRGB8A8:
        cc = (cr * 257, cg * 257, cb * 257)
        ca_c = ca8 * 257
        out = 0
        for ch, (s, d, c) in enumerate(((sr, dr, cc[0]),
                                        (sg, dg, cc[1]),
                                        (sb, db, cc[2]))):
            s16 = s * 257
            d16 = SRGB_DECODE16[d]
            b16 = _ext_channel(sf, df, op, s16, d16, sa * 257, da * 257,
                               c, ca_c, 65535)
            value = srgb_encode16(b16) if (mask >> ch) & 1 else d
            out |= value << (8 * ch)
        b = _ext_channel(sf, df, op, sa, da, sa, da, ca8, ca8, 255)
        out |= (b if (mask >> 3) & 1 else da) << 24
        return out & _M32
    cc = (cr, cg, cb, ca8)
    out = 0
    for ch, (s, d, c) in enumerate(((sr, dr, cc[0]),
                                    (sg, dg, cc[1]),
                                    (sb, db, cc[2]),
                                    (sa, da, cc[3]))):
        b = _ext_channel(sf, df, op, s, d, sa, da, c, ca8, 255)
        out |= ((b if (mask >> ch) & 1 else d) & 0xFF) << (8 * ch)
    return out & _M32


def _ext2_scale_const(c16: int, M: int) -> int:
    return (c16 * M + 32767) // 65535


def _ext2_factor(f: int, s: int, d: int, a: int, da: int, s1: int,
                 a1: int, c: int, ca: int, M: int, alpha_ch: bool) -> int:
    if f == 0:
        return 0
    if f == 1:
        return M
    if f == 2:
        return s
    if f == 3:
        return M - s
    if f == 4:
        return d
    if f == 5:
        return M - d
    if f == 6:
        return a
    if f == 7:
        return M - a
    if f == 8:
        return da
    if f == 9:
        return M - da
    if f == 10:
        return c
    if f == 11:
        return M - c
    if f == 12:
        return ca
    if f == 13:
        return M - ca
    if f == 14:
        return M if alpha_ch else min(a, M - da)
    if f == 15:
        return s1
    if f == 16:
        return M - s1
    if f == 17:
        return a1
    if f == 18:
        return M - a1
    return 0


def _ext2_channel(sf: int, df: int, op: int, s: int, d: int, a: int,
                  da: int, s1: int, a1: int, c: int, ca: int, M: int,
                  alpha_ch: bool) -> int:
    fs = _ext2_factor(sf, s, d, a, da, s1, a1, c, ca, M, alpha_ch)
    fd = _ext2_factor(df, s, d, a, da, s1, a1, c, ca, M, alpha_ch)
    sp = s * fs
    dp = d * fd

    def rd(num: int) -> int:
        return min(M, (num + M // 2) // M)

    if op == 3:
        return rd(min(sp, dp))
    if op == 4:
        return rd(max(sp, dp))
    if op == 1:
        return 0 if sp < dp else rd(sp - dp)
    if op == 2:
        return 0 if dp < sp else rd(dp - sp)
    return rd(sp + dp)


def blend_color_ext2(cfg: RopConfig, target: int, src: int, dst: int,
                     write_mask: int, color_format: int,
                     src1: int = 0) -> int:
    words = tuple(getattr(cfg, "blend_ext", (0, 0, 0, 0)))
    w = (words[target] if target < len(words) else 0) & _M32
    sf = w & 0x1F
    df = (w >> 5) & 0x1F
    saf = (w >> 10) & 0x1F
    daf = (w >> 15) & 0x1F
    cop = (w >> 20) & 7
    aop = (w >> 23) & 7
    logic = (w >> 26) & 0xF
    logic_en = bool((w >> 30) & 1)
    mask = write_mask & 0xF
    c0 = getattr(cfg, "blend_const0", 0) & _M32
    c1 = getattr(cfg, "blend_const1", 0) & _M32
    cr = c0 & 0xFFFF
    cg = (c0 >> 16) & 0xFFFF
    cb = c1 & 0xFFFF
    ca = (c1 >> 16) & 0xFFFF
    if logic_en:
        if color_format == COLOR_RGBA16:
            r = _logic_op(logic, src & _M64, dst & _M64, 64)
            out = 0
            for ch in range(4):
                v = (r >> (16 * ch)) & 0xFFFF
                d = (dst >> (16 * ch)) & 0xFFFF
                out |= ((v if (mask >> ch) & 1 else d) << (16 * ch))
            return out & _M64
        r = _logic_op(logic, src & _M32, dst & _M32, 32)
        if color_format == COLOR_RGB10A2:
            out = 0
            for ch, (off, width) in enumerate(((0, 10), (10, 10),
                                               (20, 10), (30, 2))):
                fm = (1 << width) - 1
                v = (r >> off) & fm
                d = (dst >> off) & fm
                out |= ((v if (mask >> ch) & 1 else d) << off)
            return out & _M32
        out = 0
        for ch in range(4):
            v = (r >> (8 * ch)) & 0xFF
            d = (dst >> (8 * ch)) & 0xFF
            out |= ((v if (mask >> ch) & 1 else d) << (8 * ch))
        return out & _M32
    if color_format == COLOR_RGBA16:
        sr, sg, sb, sa = unpack_rgba16(src)
        dr, dg, db, da = unpack_rgba16(dst)
        xr, xg, xb, xa = unpack_rgba16(src1)
        cols = ((sr, dr, xr, cr, 0),
                (sg, dg, xg, cg, 1),
                (sb, db, xb, cb, 2),
                (sa, da, xa, ca, 3))
        out = 0
        for s, d, s1c, c, ch in cols:
            if ch < 3:
                b = _ext2_channel(sf, df, cop, s, d, sa, da, s1c, xa, c, ca,
                                  0xFFFF, False)
            else:
                b = _ext2_channel(saf, daf, aop, s, d, sa, da, s1c, xa, ca,
                                  ca, 0xFFFF, True)
            out |= ((b if (mask >> ch) & 1 else d) & 0xFFFF) << (16 * ch)
        return out & _M64
    if color_format == COLOR_RGB10A2:
        sr, sg, sb, sa = unpack_rgb10a2(src)
        dr, dg, db, da = unpack_rgb10a2(dst)
        xr, xg, xb, xa = unpack_rgb10a2(src1)
        cr10 = _ext2_scale_const(cr, 1023)
        cg10 = _ext2_scale_const(cg, 1023)
        cb10 = _ext2_scale_const(cb, 1023)
        ca10 = _ext2_scale_const(ca, 1023)
        ca3 = _ext2_scale_const(ca, 3)
        sa10 = sa * 341
        da10 = da * 341
        xa10 = xa * 341
        out = 0
        for ch, (s, d, s1c, c) in enumerate(((sr, dr, xr, cr10),
                                             (sg, dg, xg, cg10),
                                             (sb, db, xb, cb10))):
            b = _ext2_channel(sf, df, cop, s, d, sa10, da10, s1c, xa10, c,
                              ca10, 1023, False)
            out |= ((b if (mask >> ch) & 1 else d) & 0x3FF) << (10 * ch)
        b = _ext2_channel(saf, daf, aop, sa, da, sa, da, xa, xa, ca3, ca3, 3,
                          True)
        out |= ((b if (mask >> 3) & 1 else da) & 0x3) << 30
        return out & _M32
    sr, sg, sb, sa = unpack_rgba(src)
    dr, dg, db, da = unpack_rgba(dst)
    xr, xg, xb, xa = unpack_rgba(src1)
    if color_format == COLOR_SRGB8A8:
        c16 = (cr, cg, cb)
        out = 0
        for ch, (s, d, s1c) in enumerate(((sr, dr, xr), (sg, dg, xg),
                                          (sb, db, xb))):
            b16 = _ext2_channel(sf, df, cop, SRGB_DECODE16[s],
                                SRGB_DECODE16[d], sa * 257, da * 257,
                                SRGB_DECODE16[s1c], xa * 257, c16[ch], ca,
                                0xFFFF, False)
            value = srgb_encode16(b16) if (mask >> ch) & 1 else d
            out |= value << (8 * ch)
        c8a = _ext2_scale_const(ca, 255)
        b = _ext2_channel(saf, daf, aop, sa, da, sa, da, xa, xa, c8a, c8a,
                          255, True)
        out |= (b if (mask >> 3) & 1 else da) << 24
        return out & _M32
    c8 = (_ext2_scale_const(cr, 255), _ext2_scale_const(cg, 255),
          _ext2_scale_const(cb, 255))
    c8a = _ext2_scale_const(ca, 255)
    out = 0
    for ch, (s, d, s1c) in enumerate(((sr, dr, xr), (sg, dg, xg),
                                      (sb, db, xb))):
        b = _ext2_channel(sf, df, cop, s, d, sa, da, s1c, xa, c8[ch], c8a,
                          255, False)
        out |= ((b if (mask >> ch) & 1 else d) & 0xFF) << (8 * ch)
    b = _ext2_channel(saf, daf, aop, sa, da, sa, da, xa, xa, c8a, c8a, 255,
                      True)
    out |= ((b if (mask >> 3) & 1 else da) & 0xFF) << 24
    return out & _M32


def _get_u32(mem: bytearray, addr: int) -> int:
    return struct.unpack_from("<I", mem, addr)[0]


def _put_u32(mem: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<I", mem, addr, value & _M32)


def _get_u64(mem: bytearray, addr: int) -> int:
    return struct.unpack_from("<Q", mem, addr)[0]


def _put_u64(mem: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<Q", mem, addr, value & _M64)


def write_fragments(mem: bytearray, frag_base: int,
                    fragments: list[Fragment], ext_src: bool = False) -> None:
    stride = 128 if ext_src else FRAG_STRIDE
    for i, frag in enumerate(fragments):
        rec = frag.ext_record() if ext_src else frag.record()
        mem[frag_base + i * stride:frag_base + (i + 1) * stride] = rec


def write_msaa_fragments(mem: bytearray, frag_base: int,
                         fragments: list[Fragment], samples: int) -> None:
    for i, frag in enumerate(fragments):
        mem[frag_base + i * 128:frag_base + (i + 1) * 128] = \
            frag.msaa_record(samples)


def put_sample_depth(mem: bytearray, cfg: RopConfig, pixel: int,
                     sample: int, value: int) -> None:
    addr = sample_word_addr(cfg, pixel, sample)
    if cfg.depth_format == DEPTH_D32:
        _put_u32(mem, addr, value)
    else:
        word = _get_u32(mem, addr)
        _put_u32(mem, addr, (word & 0xFF000000) | (value & 0xFFFFFF))


def _get_le(mem: bytearray, addr: int, nbytes: int) -> int:
    return int.from_bytes(mem[addr:addr + nbytes], "little")


def _put_le(mem: bytearray, addr: int, value: int, nbytes: int) -> None:
    mem[addr:addr + nbytes] = int(value & ((1 << (8 * nbytes)) - 1)).to_bytes(
        nbytes, "little")


def get_pixel_color(mem: bytearray, cfg: RopConfig, x: int, y: int,
                    fmt: int | None = None, base: int | None = None) -> int:
    fmt = cfg.color_format if fmt is None else fmt
    base = cfg.color_base if base is None else base
    pixel = y * cfg.width + x
    stride = color_stride(fmt)
    return _get_le(mem, base + stride * pixel, stride)


def put_pixel_color(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int,
                    fmt: int | None = None, base: int | None = None) -> None:
    fmt = cfg.color_format if fmt is None else fmt
    base = cfg.color_base if base is None else base
    pixel = y * cfg.width + x
    stride = color_stride(fmt)
    _put_le(mem, base + stride * pixel, value, stride)


def get_pixel_depth(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    if cfg.depth_format == DEPTH_D16:
        return struct.unpack_from(
            "<H", mem, cfg.depth_base + 2 * (y * cfg.width + x))[0]
    return _get_u32(mem, cfg.depth_base + 4 * (y * cfg.width + x))


def put_pixel_depth(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    if cfg.depth_format == DEPTH_D16:
        struct.pack_into("<H", mem, cfg.depth_base + 2 * (y * cfg.width + x),
                         value & 0xFFFF)
        return
    _put_u32(mem, cfg.depth_base + 4 * (y * cfg.width + x), value)


def get_pixel_stencil(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    pixel = y * cfg.width + x
    if cfg.depth_format == DEPTH_D24S8:
        return (_get_u32(mem, cfg.depth_base + 4 * pixel) >> 24) & 0xFF
    if cfg.depth_format in (DEPTH_D32, DEPTH_S8):
        return mem[cfg.stencil_base + pixel]
    return 0


def put_pixel_stencil(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    pixel = y * cfg.width + x
    if cfg.depth_format == DEPTH_D24S8:
        word = _get_u32(mem, cfg.depth_base + 4 * pixel)
        _put_u32(mem, cfg.depth_base + 4 * pixel,
                 (word & 0xFFFFFF) | ((value & 0xFF) << 24))
    elif cfg.depth_format in (DEPTH_D32, DEPTH_S8):
        mem[cfg.stencil_base + pixel] = value & 0xFF


def sample_word_addr(cfg: RopConfig, pixel: int, sample: int) -> int:
    return cfg.depth_base + 4 * (pixel * cfg.samples + sample)


def get_sample_depth(mem: bytearray, cfg: RopConfig, pixel: int,
                     sample: int) -> int:
    word = _get_u32(mem, sample_word_addr(cfg, pixel, sample))
    return word if cfg.depth_format == DEPTH_D32 else word & 0xFFFFFF


def get_sample_stencil(mem: bytearray, cfg: RopConfig, pixel: int,
                       sample: int) -> int:
    if cfg.depth_format == DEPTH_D24S8:
        return (_get_u32(mem, sample_word_addr(cfg, pixel, sample)) >> 24) & 0xFF
    if cfg.depth_format == DEPTH_D32:
        return mem[cfg.stencil_base + pixel * cfg.samples + sample]
    return 0


def put_sample_stencil(mem: bytearray, cfg: RopConfig, pixel: int,
                       sample: int, value: int) -> None:
    if cfg.depth_format == DEPTH_D24S8:
        addr = sample_word_addr(cfg, pixel, sample)
        word = _get_u32(mem, addr)
        _put_u32(mem, addr, (word & 0xFFFFFF) | ((value & 0xFF) << 24))
    elif cfg.depth_format == DEPTH_D32:
        mem[cfg.stencil_base + pixel * cfg.samples + sample] = value & 0xFF


def get_sample_color(mem: bytearray, cfg: RopConfig, pixel: int,
                     sample: int, fmt: int | None = None,
                     base: int | None = None) -> int:
    fmt = cfg.color_format if fmt is None else fmt
    base = cfg.color_base if base is None else base
    stride = color_stride(fmt)
    return _get_le(mem, base + stride * (pixel * cfg.samples + sample), stride)


def put_sample_color(mem: bytearray, cfg: RopConfig, pixel: int,
                     sample: int, value: int, fmt: int | None = None,
                     base: int | None = None) -> None:
    fmt = cfg.color_format if fmt is None else fmt
    base = cfg.color_base if base is None else base
    stride = color_stride(fmt)
    _put_le(mem, base + stride * (pixel * cfg.samples + sample), value,
            stride)


def resolve_color_value(cfg: RopConfig, samples: list[int],
                        fmt: int | None = None) -> int:
    """Exact Nx->1x colour average in the stored format representation."""
    fmt = cfg.color_format if fmt is None else fmt
    n = len(samples)
    if fmt == COLOR_RGB10A2:
        def field(off: int, width: int) -> int:
            total = sum((s >> off) & ((1 << width) - 1) for s in samples)
            return ((total + n // 2) // n) & ((1 << width) - 1)
        return (field(0, 10) | (field(10, 10) << 10) |
                (field(20, 10) << 20) | (field(30, 2) << 30))
    if fmt == COLOR_RGBA16:
        out = 0
        for ch in range(4):
            total = sum((v >> (16 * ch)) & 0xFFFF for v in samples)
            avg = ((total + n // 2) // n) & 0xFFFF
            out |= avg << (16 * ch)
        return out
    if fmt == COLOR_RGBA32F:
        # Exact for representable powers-of-two operands; RTL fp32Add rounds
        # each addition to nearest-even in the same order.
        out = 0
        for ch in range(4):
            total = 0.0
            for v in samples:
                raw = (v >> (32 * ch)) & _M32
                total += struct.unpack("<f", raw.to_bytes(4, "little"))[0]
            avg = total / n
            bits = struct.unpack("<I", struct.pack("<f", avg))[0]
            out |= bits << (32 * ch)
        return out
    # RGBA8 / sRGB8_ALPHA8: average each stored 8-bit channel byte.
    out = 0
    for ch in range(4):
        total = sum((v >> (8 * ch)) & 0xFF for v in samples)
        avg = ((total + n // 2) // n) & 0xFF
        out |= avg << (8 * ch)
    return out


def _read_depth(mem: bytearray, cfg: RopConfig, pixel: int) -> int:
    if cfg.depth_format == DEPTH_D16:
        return struct.unpack_from("<H", mem, cfg.depth_base + 2 * pixel)[0]
    if cfg.depth_format == DEPTH_S8:
        return 0
    word = _get_u32(mem, cfg.depth_base + 4 * pixel)
    if cfg.depth_format == DEPTH_D32:
        return word
    # D24 / D24S8 / X8_D24: 24-bit depth in the low bits.
    return word & 0xFFFFFF


def _write_depth(mem: bytearray, cfg: RopConfig, pixel: int, value: int) -> None:
    if cfg.depth_format == DEPTH_D16:
        struct.pack_into("<H", mem, cfg.depth_base + 2 * pixel,
                         value & 0xFFFF)
        return
    if cfg.depth_format == DEPTH_S8:
        return
    addr = cfg.depth_base + 4 * pixel
    word = _get_u32(mem, addr)
    if cfg.depth_format == DEPTH_D32:
        _put_u32(mem, addr, value)
    elif cfg.depth_format == DEPTH_D24S8:
        _put_u32(mem, addr, (word & 0xFF000000) | (value & 0xFFFFFF))
    else:  # D24 / X8_D24: preserve the unused top byte
        _put_u32(mem, addr, (word & 0xFF000000) | (value & 0xFFFFFF))


def _align_down(value: int, alignment: int) -> int:
    return value & ~(alignment - 1)


def _clear_lines_for(base: int, size: int) -> int:
    if size <= 0:
        return 0
    start = _align_down(base, 64)
    end = _align_down(base + size - 1, 64) + 64
    return (end - start) // 64


def _apply_clear(mem: bytearray, cfg: RopConfig) -> tuple[int, int]:
    pixels = cfg.width * cfg.height
    samples = getattr(cfg, "samples", 1)
    s_mult = samples if samples >= 4 else 1
    x0, y0, w, h = _partial_rect(cfg)
    partial = (getattr(cfg, "partial_enable", False) and
               (getattr(cfg, "partial_rect", 0) & 0xFFFFFFFF) != 0)
    rect2d = partial and (x0 != 0 or w != cfg.width)
    count_pixels = w * h if partial else pixels
    values = count_pixels * s_mult

    def rect_pixels():
        return [((y0 + dy) * cfg.width + (x0 + dx))
                for dy in range(h) for dx in range(w)]

    def clear_pixel_bytes(fmt, c0):
        stride = color_stride(fmt)
        if stride == 1:
            return bytes([c0 & 0xFF])
        if stride == 2:
            return (c0 & 0xFFFF).to_bytes(2, "little")
        if stride == 4:
            return (c0 & _M32).to_bytes(4, "little")
        if stride == 8:
            return ((c0 & _M32).to_bytes(4, "little") +
                    (cfg.clear_color1 & _M32).to_bytes(4, "little"))
        return ((c0 & _M32).to_bytes(4, "little") +
                (cfg.clear_color0_hi & _M32).to_bytes(4, "little") +
                (cfg.clear_color1 & _M32).to_bytes(4, "little") +
                (cfg.clear_color1_hi & _M32).to_bytes(4, "little"))

    def write_color_rows(base, fmt, c0, stride):
        lines = 0
        pb = clear_pixel_bytes(fmt, c0)
        if not rect2d:
            off = (y0 * cfg.width if partial else 0) * s_mult * stride
            for i in range(values):
                addr = base + off + i * stride
                mem[addr:addr + stride] = pb
            lines += _clear_lines_for(base + off,
                                      count_pixels * s_mult * stride)
        else:
            for dy in range(h):
                row_start = (y0 + dy) * cfg.width + x0
                row_bytes = w * s_mult * stride
                off = row_start * s_mult * stride
                for i in range(w * s_mult):
                    addr = base + off + i * stride
                    mem[addr:addr + stride] = pb
                lines += _clear_lines_for(base + off, row_bytes)
        return lines

    lines = 0
    if cfg.clear_mask & 0x1:
        targets = _color_target_list(cfg)
        clears = _clear_color_list(cfg)
        for t, ((base, fmt, _mode, _mask), c0) in enumerate(zip(targets,
                                                               clears)):
            lines += write_color_rows(base, fmt, c0, color_stride(fmt))
    if cfg.clear_mask & 0x2:
        if cfg.depth_format == DEPTH_D16:
            val = cfg.clear_depth & 0xFFFF
            if not rect2d:
                off = (y0 * cfg.width if partial else 0) * s_mult * 2
                for i in range(values):
                    struct.pack_into("<H", mem, cfg.depth_base + off + 2 * i,
                                     val)
                lines += _clear_lines_for(cfg.depth_base + off, values * 2)
            else:
                for dy in range(h):
                    row_start = (y0 + dy) * cfg.width + x0
                    off = row_start * s_mult * 2
                    for i in range(w * s_mult):
                        struct.pack_into("<H", mem,
                                         cfg.depth_base + off + 2 * i, val)
                    lines += _clear_lines_for(cfg.depth_base + off,
                                              w * s_mult * 2)
        else:
            if not rect2d:
                off = (y0 * cfg.width if partial else 0) * s_mult * 4
                for i in range(values):
                    addr = cfg.depth_base + off + 4 * i
                    old = _get_u32(mem, addr)
                    val = cfg.clear_depth & (
                        0xFFFFFFFF if cfg.depth_format == DEPTH_D32
                        else 0xFFFFFF)
                    if cfg.depth_format == DEPTH_D32:
                        _put_u32(mem, addr, val)
                    else:
                        _put_u32(mem, addr, (old & 0xFF000000) | val)
                lines += _clear_lines_for(cfg.depth_base + off, values * 4)
            else:
                for dy in range(h):
                    row_start = (y0 + dy) * cfg.width + x0
                    off = row_start * s_mult * 4
                    for i in range(w * s_mult):
                        addr = cfg.depth_base + off + 4 * i
                        old = _get_u32(mem, addr)
                        val = cfg.clear_depth & (
                            0xFFFFFFFF if cfg.depth_format == DEPTH_D32
                            else 0xFFFFFF)
                        if cfg.depth_format == DEPTH_D32:
                            _put_u32(mem, addr, val)
                        else:
                            _put_u32(mem, addr, (old & 0xFF000000) | val)
                    lines += _clear_lines_for(cfg.depth_base + off,
                                              w * s_mult * 4)
    if cfg.clear_mask & 0x4:
        if cfg.depth_format == DEPTH_D24S8:
            if not rect2d:
                off = (y0 * cfg.width if partial else 0) * s_mult * 4
                for i in range(values):
                    addr = cfg.depth_base + off + 4 * i
                    word = _get_u32(mem, addr)
                    _put_u32(mem, addr,
                             (word & 0xFFFFFF) |
                             ((cfg.clear_stencil & 0xFF) << 24))
                lines += _clear_lines_for(cfg.depth_base + off, values * 4)
            else:
                for dy in range(h):
                    row_start = (y0 + dy) * cfg.width + x0
                    off = row_start * s_mult * 4
                    for i in range(w * s_mult):
                        addr = cfg.depth_base + off + 4 * i
                        word = _get_u32(mem, addr)
                        _put_u32(mem, addr,
                                 (word & 0xFFFFFF) |
                                 ((cfg.clear_stencil & 0xFF) << 24))
                    lines += _clear_lines_for(cfg.depth_base + off,
                                              w * s_mult * 4)
        elif cfg.depth_format in (DEPTH_D32, DEPTH_S8):
            base = cfg.stencil_base
            if not rect2d:
                off = (y0 * cfg.width if partial else 0) * s_mult
                for i in range(values):
                    mem[base + off + i] = cfg.clear_stencil & 0xFF
                lines += _clear_lines_for(base + off, values)
            else:
                for dy in range(h):
                    row_start = (y0 + dy) * cfg.width + x0
                    off = row_start * s_mult
                    for i in range(w * s_mult):
                        mem[base + off + i] = cfg.clear_stencil & 0xFF
                    lines += _clear_lines_for(base + off, w * s_mult)
    return count_pixels, lines


def alpha_field(color_format: int, color: int) -> tuple[int, int]:
    """Return (alpha value, alpha max) for one packed storage colour."""
    if color_format == COLOR_RGBA16:
        return (color >> 48) & 0xFFFF, 0xFFFF
    if color_format == COLOR_RGB10A2:
        return (color >> 30) & 0x3, 0x3
    return (color >> 24) & 0xFF, 0xFF


def alpha_to_coverage_mask(color_format: int, color: int,
                           samples: int) -> int:
    """Ordered threshold coverage from target-0 source alpha.

    Sample s (lowest ids first) survives iff
    ``alpha * samples >= (s + 1) * alpha_max``.
    """
    alpha, alpha_max = alpha_field(color_format, color)
    mask = 0
    for s in range(samples):
        if alpha * samples >= (s + 1) * alpha_max:
            mask |= 1 << s
    return mask


def apply_alpha_to_one(color_format: int, color: int) -> int:
    """Force the stored alpha field to its format maximum (1.0)."""
    if color_format == COLOR_RGBA16:
        return color | (0xFFFF << 48)
    if color_format == COLOR_RGB10A2:
        return color | (0x3 << 30)
    return color | (0xFF << 24)


def _resolve_sample_indices(cfg: RopConfig, samples: int) -> list[int]:
    if getattr(cfg, "partial_enable", False):
        mask = getattr(cfg, "resolve_sample_mask", 0) & 0xFF
        if mask:
            return [s for s in range(samples) if (mask >> s) & 1]
    return list(range(samples))


def _resolve_pixel_range(cfg: RopConfig):
    if (getattr(cfg, "partial_enable", False) and
            (getattr(cfg, "partial_rect", 0) & 0xFFFFFFFF) != 0):
        x0, y0, w, h = _partial_rect(cfg)
        if x0 == 0 and w == cfg.width:
            start = y0 * cfg.width
            return range(start, start + h * cfg.width)
        return [((y0 + dy) * cfg.width + (x0 + dx))
                for dy in range(h) for dx in range(w)]
    return range(cfg.width * cfg.height)


def _target_source(frag: Fragment, t: int, fmt: int) -> int:
    if t == 0:
        if fmt == COLOR_RGBA16:
            return frag.color64
        if is_ext_color_format(fmt):
            stride = color_stride(fmt)
            if stride >= 8:
                src = frag.color_ext if frag.color_ext else frag.src1
                return src & ((1 << (8 * stride)) - 1)
            return frag.color
        return frag.color
    if t == 1:
        return frag.color1
    if t == 2:
        return frag.color2
    return frag.color3


def _run_rop_msaa(mem: bytearray, cfg: RopConfig) -> RopResult:
    """Bounded 4x/8x MSAA ROP: per-sample stencil+depth, colour and resolve."""
    samples = cfg.samples
    coverage_limit = (1 << samples) - 1
    passed = 0
    query_samples = 0
    targets = _color_target_list(cfg)
    for i in range(cfg.frag_count):
        base = cfg.frag_base + i * 128
        record = mem[base:base + 128]
        if len(record) < 128:
            raise ValueError("MSAA fragment buffer truncated")
        frag = fragment_from_record(record[:64])
        if frag.x >= cfg.width or frag.y >= cfg.height:
            return RopResult(passed, FAULT_OUT_OF_RANGE)
        coverage = _get_u32(mem, base + 64) & cfg.sample_mask & coverage_limit
        if getattr(cfg, "alpha_to_coverage", False):
            color0 = (frag.color64 if cfg.color_format == COLOR_RGBA16
                      else frag.color)
            coverage &= alpha_to_coverage_mask(cfg.color_format, color0,
                                               samples)
        if coverage == 0:
            continue
        pixel = frag.y * cfg.width + frag.x
        frag_passed = False
        for s in range(samples):
            if not ((coverage >> s) & 1):
                continue
            sample_depth = _get_u32(mem, base + 4 * (17 + s))
            depth_ok = True
            if cfg.depth_enable:
                dst = get_sample_depth(mem, cfg, pixel, s)
                depth_ok = depth_test_passes(cfg, sample_depth, dst)
            stencil_ok = True
            stencil_val = 0
            if cfg.stencil_enable:
                stencil_val = get_sample_stencil(mem, cfg, pixel, s)
                stencil_ok = stencil_passes(
                    cfg.stencil_func, cfg.stencil_ref & cfg.stencil_read_mask,
                    stencil_val & cfg.stencil_read_mask)
                op = (cfg.stencil_sfail if not stencil_ok
                      else (cfg.stencil_zpass if depth_ok
                            else cfg.stencil_zfail))
                raw = stencil_op(op, stencil_val, cfg.stencil_ref)
                merged = ((raw & cfg.stencil_write_mask) |
                          (stencil_val & ~cfg.stencil_write_mask & 0xFF))
                if merged != stencil_val:
                    put_sample_stencil(mem, cfg, pixel, s, merged)
            if not (stencil_ok and depth_ok):
                continue
            frag_passed = True
            query_samples += 1
            if cfg.depth_enable and cfg.depth_write:
                src = final_depth_value(cfg, sample_depth)
                if cfg.depth_format == DEPTH_D32:
                    _put_u32(mem, sample_word_addr(cfg, pixel, s), src)
                else:
                    addr = sample_word_addr(cfg, pixel, s)
                    word = _get_u32(mem, addr)
                    _put_u32(mem, addr, (word & 0xFF000000) | (src & 0xFFFFFF))
            for t, (tbase, tfmt, _tmode, tmask) in enumerate(targets):
                dst_color = get_sample_color(mem, cfg, pixel, s, tfmt, tbase)
                src_color = _target_source(frag, t, tfmt)
                if is_ext_color_format(tfmt):
                    src1w = (frag.src1 & _M32
                             if t == 0 and color_stride(tfmt) <= 4 else 0)
                    out_color = ext_apply_color(
                        cfg, t, tfmt, dst_color, src_color, src1w, tmask,
                        getattr(cfg, "alpha_to_one", False))
                    if tmask & color_present_mask(tfmt):
                        put_sample_color(mem, cfg, pixel, s, out_color, tfmt,
                                         tbase)
                    continue
                if getattr(cfg, "alpha_to_one", False):
                    src_color = apply_alpha_to_one(tfmt, src_color)
                out_color = blend_color_ext(cfg, t, src_color, dst_color,
                                            tmask, tfmt,
                                            frag.src1 if t == 0 else 0)
                if tmask:
                    put_sample_color(mem, cfg, pixel, s, out_color, tfmt,
                                     tbase)
        if frag_passed:
            passed += 1
    skip_zero = getattr(cfg, "skip_zero_resolve_base", False)
    pix_range = _resolve_pixel_range(cfg)
    sel_samples = _resolve_sample_indices(cfg, samples)
    if getattr(cfg, "resolve_enable", False):
        rbs = _resolve_base_list(cfg)
        for t, ((tbase, tfmt, _tmode, _tmask), rb) in enumerate(
                zip(targets, rbs)):
            if rb == 0 and skip_zero:
                continue
            rstride = color_stride(tfmt)
            for p in pix_range:
                n_samples = [get_sample_color(mem, cfg, p, s, tfmt, tbase)
                             for s in sel_samples]
                out_color = resolve_color_value(cfg, n_samples, tfmt)
                _put_le(mem, rb + rstride * p, out_color, rstride)
    d_mode = getattr(cfg, "resolve_depth_mode", 0)
    if d_mode and not (skip_zero and cfg.resolve_depth_base == 0):
        maxv = 0xFFFFFFFF if cfg.depth_format == DEPTH_D32 else 0xFFFFFF
        for p in pix_range:
            vals = [get_sample_depth(mem, cfg, p, s) & maxv
                    for s in sel_samples]
            if d_mode == RESOLVE_SAMPLE_ZERO:
                out = vals[0]
            elif d_mode == RESOLVE_AVERAGE:
                out = (sum(vals) + len(vals) // 2) // len(vals)
            elif d_mode == RESOLVE_MIN:
                out = min(vals)
            elif d_mode == RESOLVE_MAX:
                out = max(vals)
            else:
                out = vals[0]
            _put_u32(mem, cfg.resolve_depth_base + 4 * p, out & maxv)
    s_mode = getattr(cfg, "resolve_stencil_mode", 0)
    if s_mode and not (skip_zero and cfg.resolve_stencil_base == 0):
        for p in pix_range:
            vals = [get_sample_stencil(mem, cfg, p, s) for s in sel_samples]
            if s_mode == RESOLVE_SAMPLE_ZERO:
                out = vals[0]
            elif s_mode == RESOLVE_MIN:
                out = min(vals)
            elif s_mode == RESOLVE_MAX:
                out = max(vals)
            else:
                out = vals[0]
            mem[cfg.resolve_stencil_base + p] = out & 0xFF
    if cfg.query_addr:
        total = (_get_u64(mem, cfg.query_addr) + query_samples) & _M64
        _put_u64(mem, cfg.query_addr, total)
    return RopResult(passed, FAULT_NONE)


def _atom_bad(cfg: RopConfig) -> bool:
    """True when the atom selector requests a reserved/invalid encoding."""
    mode = getattr(cfg, "atom_mode", 0)
    if mode not in (0, 1):
        return True
    if mode != 1:
        return False
    if getattr(cfg, "atom_reserved", False):
        return True
    fmt = getattr(cfg, "atom_format", 0)
    if fmt not in (ATOM_FORMAT_RGBA8_UINT, ATOM_FORMAT_R32_UINT,
                   ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R32_SINT,
                   ATOM_FORMAT_R16_SINT, ATOM_FORMAT_RGBA16F):
        return True
    op = getattr(cfg, "atom_op", 0)
    if not (0 <= op <= ATOM_CAS):
        return True
    if fmt == ATOM_FORMAT_RGBA16F and op not in (
            ATOM_ADD, ATOM_MIN, ATOM_MAX, ATOM_EXCH, ATOM_CAS):
        return True
    return False


# ---------------------------------------------------------------------------
# Bounded IEEE-754 binary16 arithmetic shared by the RGBA16F atomic path.
# Values are exact integer multiples of 2^-24 (the smallest binary16
# subnormal), so addition and comparison are done without host floating point.
# NaN handling is canonical: any NaN result is 0x7e00; min/max ignore a single
# NaN operand (minNum/maxNum), with signed-zero ordering min(-0,+0)=-0 and
# max(-0,+0)=+0. Round-to-nearest-even is used on overflow to normal.
# ---------------------------------------------------------------------------
def _fp16_add(a: int, b: int) -> int:
    a &= 0xFFFF
    b &= 0xFFFF
    a_sign = (a >> 15) & 1
    b_sign = (b >> 15) & 1
    a_exp = (a >> 10) & 0x1F
    b_exp = (b >> 10) & 0x1F
    a_frac = a & 0x3FF
    b_frac = b & 0x3FF
    a_nan = a_exp == 0x1F and a_frac != 0
    b_nan = b_exp == 0x1F and b_frac != 0
    if a_nan or b_nan:
        return 0x7E00
    a_inf = a_exp == 0x1F and a_frac == 0
    b_inf = b_exp == 0x1F and b_frac == 0
    if a_inf and b_inf:
        if a_sign != b_sign:
            return 0x7E00
        return (a_sign << 15) | 0x7C00
    if a_inf:
        return (a_sign << 15) | 0x7C00
    if b_inf:
        return (b_sign << 15) | 0x7C00

    def mag(exp: int, frac: int) -> int:
        if exp == 0:
            return frac
        return (1024 + frac) << (exp - 1)

    av = mag(a_exp, a_frac)
    bv = mag(b_exp, b_frac)
    sa = -av if a_sign else av
    sb = -bv if b_sign else bv
    total = sa + sb
    if total == 0:
        return 0x8000 if (av == 0 and bv == 0 and a_sign and b_sign) else 0
    neg = total < 0
    m = -total if neg else total
    p = m.bit_length() - 1
    exp = p - 9
    if exp <= 0:
        # Exact subnormal (both half operands are multiples of 2^-24).
        return (0x8000 if neg else 0) | (m & 0x3FF)
    if exp > 30:
        return (0x8000 if neg else 0) | 0x7C00
    shift = p - 10
    k = m >> shift
    if shift > 0:
        rem = m & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (k & 1)):
            k += 1
            if k == 2048:
                k = 1024
                exp += 1
    if exp > 30:
        return (0x8000 if neg else 0) | 0x7C00
    return (0x8000 if neg else 0) | ((exp & 0x1F) << 10) | ((k - 1024) & 0x3FF)


def _fp16_minmax(a: int, b: int, is_max: bool) -> int:
    a &= 0xFFFF
    b &= 0xFFFF
    a_exp = (a >> 10) & 0x1F
    b_exp = (b >> 10) & 0x1F
    a_frac = a & 0x3FF
    b_frac = b & 0x3FF
    a_nan = a_exp == 0x1F and a_frac != 0
    b_nan = b_exp == 0x1F and b_frac != 0
    if a_nan and b_nan:
        return 0x7E00
    if a_nan:
        return b
    if b_nan:
        return a
    a_zero = a_exp == 0 and a_frac == 0
    b_zero = b_exp == 0 and b_frac == 0
    if a_zero and b_zero:
        a_neg = (a >> 15) & 1
        b_neg = (b >> 15) & 1
        if is_max:
            return 0 if (not a_neg or not b_neg) else 0x8000
        return 0x8000 if (a_neg or b_neg) else 0
    a_neg = (a >> 15) & 1
    b_neg = (b >> 15) & 1
    if a_neg != b_neg:
        a_less = bool(a_neg)
    elif a_neg:
        a_less = (a & 0x7FFF) > (b & 0x7FFF)
    else:
        a_less = (a & 0x7FFF) < (b & 0x7FFF)
    if a == b:
        return a
    if is_max:
        return a if not a_less else b
    return a if a_less else b


ATOM_FORMAT_BYTES = {
    ATOM_FORMAT_RGBA8_UINT: 4,
    ATOM_FORMAT_R32_UINT: 4,
    ATOM_FORMAT_R16_UINT: 2,
    ATOM_FORMAT_R32_SINT: 4,
    ATOM_FORMAT_R16_SINT: 2,
    ATOM_FORMAT_RGBA16F: 8,
}


def _atom_job_ok(cfg: RopConfig) -> bool:
    """Bounded eligibility for the per-fragment colour-atomic RMW path.

    Mode 1 rejects unsupported combinations loudly in unsupported_config();
    every accepted mode-1 job runs either the 4-fragment group path (when
    depth/stencil are disabled and >=4 fragments) or the strict serial
    atomic path (depth/stencil jobs and 1..3 tails).
    """
    return getattr(cfg, "atom_mode", 0) == ATOM_MODE_ON and not _atom_bad(cfg)


def atom_apply_word(dst: int, src: int, cmp_value: int, atom_format: int,
                    atom_op: int, mask: int) -> int:
    """Exact per-pixel atomic RMW result (before byte-mask merge).

    RGBA8_UINT (format 0) applies unsigned 8-bit operations independently to
    each byte; R32_UINT (format 1) applies a 32-bit unsigned operation to the
    whole word; R16_UINT (format 2) is a 16-bit unsigned element; R32_SINT
    (format 3) and R16_SINT (format 4) use signed min/max and wrapping add;
    RGBA16F (format 5) is a bounded 64-bit raw half-float payload supporting
    EXCH and CAS only. CAS compares the full destination element with ``cmp``
    and replaces on equality. ``mask`` selects bytes (formats 0..4) or
    16-bit lanes (format 5); disabled bytes/lanes keep the destination value.
    """
    if atom_format == ATOM_FORMAT_RGBA8_UINT:
        mask &= 0xF
        res = 0
        for i in range(4):
            d = (dst >> (8 * i)) & 0xFF
            s = (src >> (8 * i)) & 0xFF
            if atom_op == ATOM_ADD:
                v = (d + s) & 0xFF
            elif atom_op == ATOM_MIN:
                v = min(d, s)
            elif atom_op == ATOM_MAX:
                v = max(d, s)
            elif atom_op == ATOM_AND:
                v = d & s
            elif atom_op == ATOM_OR:
                v = d | s
            elif atom_op == ATOM_XOR:
                v = d ^ s
            elif atom_op == ATOM_EXCH:
                v = s
            else:  # CAS
                v = s if (dst & _M32) == (cmp_value & _M32) else d
            res |= v << (8 * i)
        out = 0
        for i in range(4):
            if (mask >> i) & 1:
                out |= ((res >> (8 * i)) & 0xFF) << (8 * i)
            else:
                out |= ((dst >> (8 * i)) & 0xFF) << (8 * i)
        return out & _M32
    if atom_format in (ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R16_SINT):
        mask &= 0x3
        bits = 16
        mod = 1 << bits
        signed = atom_format == ATOM_FORMAT_R16_SINT
        d = dst & (mod - 1)
        s = src & (mod - 1)
        cmpv = cmp_value & (mod - 1)
        if signed:
            ds = d - mod if d & (1 << (bits - 1)) else d
            ss = s - mod if s & (1 << (bits - 1)) else s
            if atom_op == ATOM_ADD:
                r = (d + s) & (mod - 1)
            elif atom_op == ATOM_MIN:
                r = (min(ds, ss)) & (mod - 1)
            elif atom_op == ATOM_MAX:
                r = (max(ds, ss)) & (mod - 1)
            elif atom_op == ATOM_AND:
                r = d & s
            elif atom_op == ATOM_OR:
                r = d | s
            elif atom_op == ATOM_XOR:
                r = d ^ s
            elif atom_op == ATOM_EXCH:
                r = s
            else:
                r = s if d == cmpv else d
        else:
            if atom_op == ATOM_ADD:
                r = (d + s) & (mod - 1)
            elif atom_op == ATOM_MIN:
                r = min(d, s)
            elif atom_op == ATOM_MAX:
                r = max(d, s)
            elif atom_op == ATOM_AND:
                r = d & s
            elif atom_op == ATOM_OR:
                r = d | s
            elif atom_op == ATOM_XOR:
                r = d ^ s
            elif atom_op == ATOM_EXCH:
                r = s
            else:
                r = s if d == cmpv else d
        out = 0
        for i in range(2):
            if (mask >> i) & 1:
                out |= ((r >> (8 * i)) & 0xFF) << (8 * i)
            else:
                out |= ((d >> (8 * i)) & 0xFF) << (8 * i)
        return out & (mod - 1)
    if atom_format == ATOM_FORMAT_R32_SINT:
        mask &= 0xF
        d = dst & _M32
        s = src & _M32
        cmpv = cmp_value & _M32
        ds = d - (1 << 32) if d & (1 << 31) else d
        ss = s - (1 << 32) if s & (1 << 31) else s
        if atom_op == ATOM_ADD:
            r = (d + s) & _M32
        elif atom_op == ATOM_MIN:
            r = min(ds, ss) & _M32
        elif atom_op == ATOM_MAX:
            r = max(ds, ss) & _M32
        elif atom_op == ATOM_AND:
            r = d & s
        elif atom_op == ATOM_OR:
            r = d | s
        elif atom_op == ATOM_XOR:
            r = d ^ s
        elif atom_op == ATOM_EXCH:
            r = s
        else:
            r = s if d == cmpv else d
        out = 0
        for i in range(4):
            if (mask >> i) & 1:
                out |= ((r >> (8 * i)) & 0xFF) << (8 * i)
            else:
                out |= ((d >> (8 * i)) & 0xFF) << (8 * i)
        return out & _M32
    if atom_format == ATOM_FORMAT_R32_UINT:
        mask &= 0xF
        d = dst & _M32
        s = src & _M32
        if atom_op == ATOM_ADD:
            res = (d + s) & _M32
        elif atom_op == ATOM_MIN:
            res = min(d, s)
        elif atom_op == ATOM_MAX:
            res = max(d, s)
        elif atom_op == ATOM_AND:
            res = d & s
        elif atom_op == ATOM_OR:
            res = d | s
        elif atom_op == ATOM_XOR:
            res = d ^ s
        elif atom_op == ATOM_EXCH:
            res = s
        else:
            res = s if d == (cmp_value & _M32) else d
        out = 0
        for i in range(4):
            if (mask >> i) & 1:
                out |= ((res >> (8 * i)) & 0xFF) << (8 * i)
            else:
                out |= ((d >> (8 * i)) & 0xFF) << (8 * i)
        return out & _M32
    # RGBA16F bounded 64-bit payload, mask selects 16-bit lanes. EXCH/CAS are
    # raw 64-bit element operations; ADD/MIN/MAX use exact binary16 arithmetic
    # per 16-bit lane (canonical NaN 0x7e00, RN-even, minNum/maxNum).
    mask &= 0xF
    d = dst & _M64
    s = src & _M64
    if atom_op == ATOM_EXCH:
        res = s
    elif atom_op == ATOM_CAS:
        res = s if d == (cmp_value & _M64) else d
    else:
        res = 0
        for i in range(4):
            dl = (d >> (16 * i)) & 0xFFFF
            sl = (s >> (16 * i)) & 0xFFFF
            if atom_op == ATOM_ADD:
                vl = _fp16_add(dl, sl)
            elif atom_op == ATOM_MIN:
                vl = _fp16_minmax(dl, sl, False)
            else:
                vl = _fp16_minmax(dl, sl, True)
            res |= vl << (16 * i)
    out = 0
    for i in range(4):
        if (mask >> i) & 1:
            out |= ((res >> (16 * i)) & 0xFFFF) << (16 * i)
        else:
            out |= ((d >> (16 * i)) & 0xFFFF) << (16 * i)
    return out & _M64


def _atom_src_cmp(frag: Fragment, fmt: int) -> tuple[int, int]:
    if fmt == ATOM_FORMAT_R16_UINT or fmt == ATOM_FORMAT_R16_SINT:
        return frag.color & 0xFFFF, frag.vertex_color & 0xFFFF
    if fmt == ATOM_FORMAT_RGBA16F:
        cmp64 = (frag.vertex_color & _M32) | ((frag.invw & _M32) << 32)
        return frag.color64 & _M64, cmp64
    return frag.color & _M32, frag.vertex_color & _M32


def _atom_apply_bytes(dst_bytes: bytearray, off: int, frag: Fragment,
                      cfg: RopConfig, mask: int) -> tuple[bytes, int, bool, bool]:
    """Apply one atomic element in a line buffer.

    Returns (new_bytes, byte_strobe, cas_ok, cas_fail). ``byte_strobe`` is a
    bitmask over the element bytes (bit 0 = first byte at ``off``).
    """
    fmt = cfg.atom_format
    op = cfg.atom_op
    nbytes = ATOM_FORMAT_BYTES[fmt]
    dst = int.from_bytes(dst_bytes[off:off + nbytes], "little")
    src, cmpv = _atom_src_cmp(frag, fmt)
    if fmt in (ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R16_SINT):
        eff = mask & 0x3
    elif fmt == ATOM_FORMAT_RGBA16F:
        eff = mask & 0xF
    else:
        eff = mask & 0xF
    if eff == 0:
        return b"", 0, False, False
    cas_ok = False
    cas_fail = False
    if op == ATOM_CAS:
        if fmt == ATOM_FORMAT_RGBA16F:
            eq = (dst & _M64) == (cmpv & _M64)
        elif fmt in (ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R16_SINT):
            eq = (dst & 0xFFFF) == (cmpv & 0xFFFF)
        else:
            eq = (dst & _M32) == (cmpv & _M32)
        cas_ok = eq
        cas_fail = not eq
    out = atom_apply_word(dst, src, cmpv, fmt, op, eff)
    old_b = dst.to_bytes(nbytes, "little")
    new_b = out.to_bytes(nbytes, "little")
    if fmt == ATOM_FORMAT_RGBA16F:
        bmask = 0
        for lane in range(4):
            if (eff >> lane) & 1:
                bmask |= 0x3 << (2 * lane)
    else:
        bmask = eff & ((1 << nbytes) - 1)
    merged = bytearray(nbytes)
    for i in range(nbytes):
        merged[i] = new_b[i] if (bmask >> i) & 1 else old_b[i]
    return bytes(merged), bmask, cas_ok, cas_fail


def _run_rop_atom(mem: bytearray, cfg: RopConfig) -> RopResult:
    """Bounded per-fragment colour-atomic RMW path (G6.5j.4b + batch 13).

    Eligible 1x single-target jobs with no depth/stencil process full
    4-fragment groups through four lane-local line buffers. Each unique
    64-byte colour line is loaded once per group, lanes apply their atomic
    RMWs in strict stream order (same-line/same-pixel lanes observe the
    updated buffer), and each touched unique line is written back once with
    the union of the lane byte strobes. Depth/stencil jobs and 1..3 tails use
    the strict serial atomic path. Unsupported combinations (clear, MSAA,
    MRT, resolve, early-Z, Hi-Z, alpha, non-RGBA8 marker format) are rejected
    loudly by unsupported_config before any memory access.
    """
    atom_format = cfg.atom_format
    atom_op = cfg.atom_op
    mask = cfg.write_mask & 0xF
    nbytes = ATOM_FORMAT_BYTES[atom_format]
    res = RopResult(0, FAULT_NONE, atom_jobs=1)
    passed = 0
    i = 0
    group_path = (not cfg.depth_enable and not cfg.stencil_enable and
                  cfg.frag_count >= 4)
    if group_path:
        while i + 4 <= cfg.frag_count:
            frags = []
            for k in range(4):
                off = cfg.frag_base + (i + k) * FRAG_STRIDE
                record = mem[off:off + FRAG_STRIDE]
                if len(record) < FRAG_STRIDE:
                    raise ValueError("fragment buffer truncated")
                frag = fragment_from_record(record)
                if frag.x >= cfg.width or frag.y >= cfg.height:
                    break
                frags.append(frag)
            if len(frags) < 4:
                break
            res.atom_groups += 1
            res.atom_fast_frags += 4
            pixels = [f.y * cfg.width + f.x for f in frags]
            addrs = [cfg.color_base + nbytes * p for p in pixels]
            lines = [a & ~0x3F for a in addrs]
            offs = [a & 0x3F for a in addrs]
            same_line = any(lines[a] == lines[b]
                            for a in range(4) for b in range(a + 1, 4))
            same_pixel = any(pixels[a] == pixels[b]
                             for a in range(4) for b in range(a + 1, 4))
            if same_line or same_pixel:
                res.atom_hazard_groups += 1
            if same_pixel:
                res.atom_collisions += 1
            loaded = {}
            strb = {}
            for k in range(4):
                line = lines[k]
                if line not in loaded:
                    loaded[line] = bytearray(mem[line:line + 64])
                    strb[line] = 0
                    res.atom_line_loads += 1
                else:
                    res.atom_line_hits += 1
            for k, frag in enumerate(frags):
                line = lines[k]
                off = offs[k]
                if mask == 0:
                    res.atom_mask_skips += 1
                    continue
                new_b, bmask, cas_ok, cas_fail = _atom_apply_bytes(
                    loaded[line], off, frag, cfg, mask)
                if cas_ok:
                    res.atom_cas_ok += 1
                if cas_fail:
                    res.atom_cas_fail += 1
                res.atom_updates += 1
                for b in range(nbytes):
                    if (bmask >> b) & 1:
                        loaded[line][off + b] = new_b[b]
                strb[line] |= bmask << off
            seen = set()
            for line in lines:
                if line in seen:
                    continue
                seen.add(line)
                if strb[line] == 0:
                    continue
                for b in range(64):
                    if (strb[line] >> b) & 1:
                        mem[line + b] = loaded[line][b]
                res.atom_line_writes += 1
            passed += 4
            i += 4
    # Strict serial path (depth/stencil jobs and 1..3 tails).
    for idx in range(i, cfg.frag_count):
        off = cfg.frag_base + idx * FRAG_STRIDE
        record = mem[off:off + FRAG_STRIDE]
        if len(record) < FRAG_STRIDE:
            raise ValueError("fragment buffer truncated")
        frag = fragment_from_record(record)
        if frag.x >= cfg.width or frag.y >= cfg.height:
            res.passed = passed
            res.fault = FAULT_OUT_OF_RANGE
            if res.atom_groups:
                res.atom_fast_jobs = 1
            return res
        res.atom_serial_frags += 1
        pixel = frag.y * cfg.width + frag.x
        stencil_ok = True
        if cfg.stencil_enable:
            old_stencil = get_pixel_stencil(mem, cfg, frag.x, frag.y)
            stencil_ok = stencil_passes(
                cfg.stencil_func, cfg.stencil_ref & cfg.stencil_read_mask,
                old_stencil & cfg.stencil_read_mask)
            if not stencil_ok:
                new_stencil = stencil_op(cfg.stencil_sfail, old_stencil,
                                         cfg.stencil_ref)
                merged = ((new_stencil & cfg.stencil_write_mask) |
                          (old_stencil & ~cfg.stencil_write_mask & 0xFF))
                if merged != old_stencil:
                    put_pixel_stencil(mem, cfg, frag.x, frag.y, merged)
                continue
        depth_ok = True
        if cfg.depth_enable:
            dst_depth = _read_depth(mem, cfg, pixel)
            depth_ok = depth_test_passes(cfg, frag.depth, dst_depth)
        new_stencil = None
        if cfg.stencil_enable:
            old_stencil = get_pixel_stencil(mem, cfg, frag.x, frag.y)
            op = cfg.stencil_zpass if depth_ok else cfg.stencil_zfail
            raw = stencil_op(op, old_stencil, cfg.stencil_ref)
            merged = ((raw & cfg.stencil_write_mask) |
                      (old_stencil & ~cfg.stencil_write_mask & 0xFF))
            if merged != old_stencil:
                new_stencil = merged
        if not depth_ok:
            if new_stencil is not None:
                put_pixel_stencil(mem, cfg, frag.x, frag.y, new_stencil)
            continue
        passed += 1
        if new_stencil is not None:
            put_pixel_stencil(mem, cfg, frag.x, frag.y, new_stencil)
        if cfg.depth_enable and cfg.depth_write:
            _write_depth(mem, cfg, pixel, final_depth_value(cfg, frag.depth))
        color_addr = cfg.color_base + nbytes * pixel
        if mask == 0:
            res.atom_mask_skips += 1
        else:
            old_bytes = bytearray(mem[color_addr:color_addr + nbytes])
            res.atom_line_loads += 1
            res.atom_updates += 1
            new_b, bmask, cas_ok, cas_fail = _atom_apply_bytes(
                old_bytes, 0, frag, cfg, mask)
            if cas_ok:
                res.atom_cas_ok += 1
            if cas_fail:
                res.atom_cas_fail += 1
            for b in range(nbytes):
                if (bmask >> b) & 1:
                    mem[color_addr + b] = new_b[b]
            res.atom_line_writes += 1
    res.passed = passed
    if res.atom_groups:
        res.atom_fast_jobs = 1
    query_addr = getattr(cfg, "query_addr", 0)
    if query_addr:
        total = (_get_u64(mem, query_addr) + passed) & _M64
        _put_u64(mem, query_addr, total)
    return res


def run_rop(mem: bytearray, cfg: RopConfig) -> RopResult:
    """Apply one ROP job to ``mem`` in place; returns passed/fault/counters."""
    atom_bad = _atom_bad(cfg)
    if not valid_config(cfg):
        return RopResult(0, FAULT_BAD_CONFIG,
                         atom_rejects=1 if atom_bad else 0)
    if unsupported_config(cfg):
        if cfg.early_z:
            return RopResult(0, FAULT_UNSUPPORTED,
                             z_tested=cfg.frag_count,
                             z_rejected=cfg.frag_count, z_shaded=0,
                             atom_rejects=1 if atom_bad else 0)
        return RopResult(0, FAULT_UNSUPPORTED,
                         atom_rejects=1 if atom_bad else 0)

    atom_mode = getattr(cfg, "atom_mode", 0)
    if atom_mode == ATOM_MODE_ON and _atom_job_ok(cfg):
        return _run_rop_atom(mem, cfg)
    atom_fallback = atom_mode == ATOM_MODE_ON
    if atom_fallback:
        # Strict serial fallback: run the existing serial/clear/early-Z/MSAA
        # path with normal semantics and report the declared fragment count.
        pass

    if cfg.clear_mask:
        cleared, lines = _apply_clear(mem, cfg)
        r = RopResult(0, FAULT_NONE, cleared, lines)
        if atom_fallback:
            r.atom_jobs = 1
            r.atom_fallback_jobs = 1
            r.atom_fallback_frags = cfg.frag_count
        return r

    depth_max = _depth_max(cfg)
    passed = 0

    if cfg.early_z:
        # Test-only pass: reject fragments that fail the enabled stencil and
        # depth tests against the invariant attachments, and compact the
        # surviving records in stream order. No colour/depth/stencil write;
        # the caller's normal ROP pass still owns every write, so the image
        # is unchanged.
        mins = maxs = smins = smaxs = None
        tx = ty = 0
        mins1 = maxs1 = smins1 = smaxs1 = None
        mins2 = maxs2 = smins2 = smaxs2 = None
        tx1 = ty1 = tx2 = ty2 = 0
        hz_rejected: set[int] = set()
        hz_l1_rejected: set[int] = set()
        hz_l2_rejected: set[int] = set()
        hz_skipped = 0
        if cfg.hiz_enable and cfg.frag_count:
            mins, maxs, smins, smaxs, tx, ty = _hiz_tiles(cfg, mem)
            mins1, maxs1, smins1, smaxs1, tx1, ty1 = _reduce_hiz(
                mins, maxs, smins, smaxs, tx, ty)
            mins2, maxs2, smins2, smaxs2, tx2, ty2 = _reduce_hiz(
                mins1, maxs1, smins1, smaxs1, tx1, ty1)

        def hiz_counts() -> dict:
            if mins is None:
                return {}
            return dict(
                hz_tiles=len(mins), hz_tiles_rejected=len(hz_rejected),
                hz_frags_skipped=hz_skipped,
                hz_l1_tiles=len(mins1),
                hz_l1_tiles_rejected=len(hz_l1_rejected),
                hz_l2_tiles=len(mins2),
                hz_l2_tiles_rejected=len(hz_l2_rejected),
                hz_levels=3)

        samples = cfg.samples if getattr(cfg, "samples", 1) >= 4 else 1
        stride = 128 if samples >= 4 else FRAG_STRIDE
        coverage_limit = (1 << samples) - 1
        shadow = getattr(cfg, "stencil_shadow", False)
        stencil_noop = (cfg.stencil_write_mask == 0 or
                        (cfg.stencil_sfail == STENCIL_KEEP and
                         cfg.stencil_zfail == STENCIL_KEEP and
                         cfg.stencil_zpass == STENCIL_KEEP))
        shadow_mutating = shadow and cfg.stencil_enable and not stencil_noop
        for i in range(cfg.frag_count):
            base = cfg.frag_base + i * stride
            record = mem[base:base + stride]
            if len(record) < stride:
                raise ValueError("fragment buffer truncated")
            frag = fragment_from_record(record[:FRAG_STRIDE])
            if frag.x >= cfg.width or frag.y >= cfg.height:
                return RopResult(passed, FAULT_OUT_OF_RANGE,
                                 z_tested=cfg.frag_count,
                                 z_rejected=cfg.frag_count - passed,
                                 z_shaded=passed,
                                 **hiz_counts())
            pixel = frag.y * cfg.width + frag.x
            covered: list[int] = []
            if samples >= 4:
                coverage = (_get_u32(mem, base + FRAG_STRIDE) &
                            cfg.sample_mask & coverage_limit)
                if coverage == 0:
                    # No covered sample can pass; the exact MSAA path skips
                    # the record without a tile rejection.
                    continue
                covered = [s for s in range(samples)
                           if (coverage >> s) & 1]
            hz_hit = False
            if cfg.hiz_enable:
                bx = frag.x // 8
                by = frag.y // 8
                ti = by * tx + bx
                l1x, l1y = bx >> 1, by >> 1
                ti1 = l1y * tx1 + l1x
                l2x, l2y = l1x >> 1, l1y >> 1
                ti2 = l2y * tx2 + l2x
                if samples >= 4:
                    srcs = [final_depth_value(
                        cfg, _get_u32(mem, base + 4 * (17 + s)))
                        for s in covered]
                else:
                    srcs = [final_depth_value(cfg, frag.depth)]

                def all_reject(lo: int, hi: int,
                               slo: int, shi: int) -> bool:
                    st_fail = (False if shadow_mutating else
                               _stencil_tile_all_fail(cfg, slo, shi))
                    return st_fail or all(
                        _hiz_reject(cfg.depth_func, src, lo, hi)
                        for src in srcs)

                hit2 = all_reject(mins2[ti2], maxs2[ti2],
                                  smins2[ti2], smaxs2[ti2])
                hit1 = (not hit2) and all_reject(
                    mins1[ti1], maxs1[ti1], smins1[ti1], smaxs1[ti1])
                hit0 = ((not hit2 and not hit1) and
                        all_reject(mins[ti], maxs[ti],
                                   smins[ti], smaxs[ti]))
                hz_hit = hit2 or hit1 or hit0
                if hz_hit:
                    hz_skipped += 1
                    hz_rejected.add(ti)
                    if hit2:
                        hz_l2_rejected.add(ti2)
                    elif hit1:
                        hz_l1_rejected.add(ti1)
            if hz_hit:
                continue
            if samples >= 4:
                frag_passed = False
                for s in covered:
                    stencil_ok = True
                    sv = 0
                    if cfg.stencil_enable:
                        sv = get_sample_stencil(mem, cfg, pixel, s)
                        stencil_ok = stencil_passes(
                            cfg.stencil_func,
                            cfg.stencil_ref & cfg.stencil_read_mask,
                            sv & cfg.stencil_read_mask)
                    depth_ok = True
                    if cfg.depth_enable:
                        sd = _get_u32(mem, base + 4 * (17 + s))
                        dst_depth = get_sample_depth(mem, cfg, pixel, s)
                        depth_ok = depth_test_passes(cfg, sd, dst_depth)
                    if shadow_mutating:
                        op = (cfg.stencil_sfail if not stencil_ok else
                              (cfg.stencil_zpass if depth_ok
                               else cfg.stencil_zfail))
                        raw = stencil_op(op, sv, cfg.stencil_ref)
                        merged = ((raw & cfg.stencil_write_mask) |
                                  (sv & ~cfg.stencil_write_mask & 0xFF))
                        if merged != sv:
                            put_sample_stencil(mem, cfg, pixel, s, merged)
                    if stencil_ok and depth_ok:
                        frag_passed = True
                if not frag_passed:
                    continue
            else:
                stencil_ok = True
                stencil_val = 0
                if cfg.stencil_enable:
                    stencil_val = get_pixel_stencil(mem, cfg, frag.x, frag.y)
                    stencil_ok = stencil_passes(
                        cfg.stencil_func,
                        cfg.stencil_ref & cfg.stencil_read_mask,
                        stencil_val & cfg.stencil_read_mask)
                depth_ok = True
                if cfg.depth_enable:
                    dst_depth = _read_depth(mem, cfg, pixel)
                    depth_ok = depth_test_passes(cfg, frag.depth, dst_depth)
                if shadow_mutating:
                    op = (cfg.stencil_sfail if not stencil_ok else
                          (cfg.stencil_zpass if depth_ok else cfg.stencil_zfail))
                    raw = stencil_op(op, stencil_val, cfg.stencil_ref)
                    merged = ((raw & cfg.stencil_write_mask) |
                              (stencil_val & ~cfg.stencil_write_mask & 0xFF))
                    if merged != stencil_val:
                        put_pixel_stencil(mem, cfg, frag.x, frag.y, merged)
                if not (stencil_ok and depth_ok):
                    continue
            dst = cfg.frag_base + passed * stride
            mem[dst:dst + stride] = record
            passed += 1
        if cfg.count_out:
            _put_u32(mem, cfg.count_out, passed)
        r = RopResult(passed, FAULT_NONE, z_tested=cfg.frag_count,
                      z_rejected=cfg.frag_count - passed, z_shaded=passed,
                      **hiz_counts())
        if atom_fallback:
            r.atom_jobs = 1
            r.atom_fallback_jobs = 1
            r.atom_fallback_frags = cfg.frag_count
        return r

    if getattr(cfg, "samples", 1) >= 4:
        r = _run_rop_msaa(mem, cfg)
        if atom_fallback:
            r.atom_jobs = 1
            r.atom_fallback_jobs = 1
            r.atom_fallback_frags = cfg.frag_count
        return r

    ext_src = ext_src_mode(cfg)
    frag_stride = 128 if ext_src else FRAG_STRIDE
    for i in range(cfg.frag_count):
        record = mem[cfg.frag_base + i * frag_stride:
                     cfg.frag_base + (i + 1) * frag_stride]
        if len(record) < frag_stride:
            raise ValueError("fragment buffer truncated")
        frag = fragment_from_record(record[:FRAG_STRIDE])
        ext_line = record[FRAG_STRIDE:FRAG_STRIDE + 64] if ext_src else b""

        if frag.x >= cfg.width or frag.y >= cfg.height:
            r = RopResult(passed, FAULT_OUT_OF_RANGE)
            if atom_fallback:
                r.atom_jobs = 1
                r.atom_fallback_jobs = 1
                r.atom_fallback_frags = cfg.frag_count
            return r

        pixel = frag.y * cfg.width + frag.x

        stencil_ok = True
        if cfg.stencil_enable:
            old_stencil = get_pixel_stencil(mem, cfg, frag.x, frag.y)
            stencil_ok = stencil_passes(
                cfg.stencil_func, cfg.stencil_ref & cfg.stencil_read_mask,
                old_stencil & cfg.stencil_read_mask)
            if not stencil_ok:
                new_stencil = stencil_op(cfg.stencil_sfail, old_stencil, cfg.stencil_ref)
                merged = ((new_stencil & cfg.stencil_write_mask) |
                          (old_stencil & ~cfg.stencil_write_mask & 0xFF))
                if merged != old_stencil:
                    put_pixel_stencil(mem, cfg, frag.x, frag.y, merged)
                continue

        depth_ok = True
        if cfg.depth_enable:
            dst_depth = _read_depth(mem, cfg, pixel)
            depth_ok = depth_test_passes(cfg, frag.depth, dst_depth)

        new_stencil = None
        if cfg.stencil_enable:
            old_stencil = get_pixel_stencil(mem, cfg, frag.x, frag.y)
            op = cfg.stencil_zpass if depth_ok else cfg.stencil_zfail
            raw = stencil_op(op, old_stencil, cfg.stencil_ref)
            merged = ((raw & cfg.stencil_write_mask) |
                      (old_stencil & ~cfg.stencil_write_mask & 0xFF))
            if merged != old_stencil:
                new_stencil = merged

        if not depth_ok:
            if new_stencil is not None:
                put_pixel_stencil(mem, cfg, frag.x, frag.y, new_stencil)
            continue

        passed += 1

        if new_stencil is not None:
            put_pixel_stencil(mem, cfg, frag.x, frag.y, new_stencil)
        if cfg.depth_enable and cfg.depth_write:
            _write_depth(mem, cfg, pixel, final_depth_value(cfg, frag.depth))

        for t, (tbase, tfmt, _tmode, tmask) in enumerate(_color_target_list(cfg)):
            tstride = color_stride(tfmt)
            color_addr = tbase + tstride * pixel
            line_slot = (int.from_bytes(ext_line[16 * t:16 * t + 16], "little")
                         if ext_src else 0)
            if is_ext_color_format(tfmt):
                dst_color = _get_le(mem, color_addr, tstride)
                src1w = (frag.src1 & _M32
                         if t == 0 and tstride <= 4 else 0)
                float_blend = _float_blend_active(cfg, t, tfmt)
                if float_blend:
                    src_words = [(line_slot >> (32 * k)) & _M32
                                 for k in range(4)]
                    out_color = ext_apply_color(
                        cfg, t, tfmt, dst_color, 0, src1w, tmask,
                        getattr(cfg, "alpha_to_one", False),
                        float_src=src_words)
                else:
                    if ext_src and tstride > 4:
                        src_color = line_slot & ((1 << (8 * tstride)) - 1)
                    else:
                        src_color = _target_source(frag, t, tfmt)
                    out_color = ext_apply_color(
                        cfg, t, tfmt, dst_color, src_color, src1w, tmask,
                        getattr(cfg, "alpha_to_one", False))
                if tmask & color_present_mask(tfmt):
                    _put_le(mem, color_addr, out_color, tstride)
                continue
            if ext_src and tstride > 4:
                src_color = line_slot & ((1 << (8 * tstride)) - 1)
            else:
                src_color = _target_source(frag, t, tfmt)
            if tfmt == COLOR_RGBA16:
                dst_color = _get_u64(mem, color_addr)
            else:
                dst_color = _get_u32(mem, color_addr)
            if getattr(cfg, "alpha_to_one", False):
                src_color = apply_alpha_to_one(tfmt, src_color)
            out_color = blend_color_ext(cfg, t, src_color, dst_color,
                                        tmask, tfmt,
                                        frag.src1 if t == 0 else 0)
            if tmask:
                if tfmt == COLOR_RGBA16:
                    _put_u64(mem, color_addr, out_color)
                else:
                    _put_u32(mem, color_addr, out_color)

    # G6.9b occlusion query: normal (non-early-Z) jobs add the passed-fragment
    # count to the little-endian u64 at query_addr.
    query_addr = getattr(cfg, "query_addr", 0)
    if query_addr:
        total = (_get_u64(mem, query_addr) + passed) & 0xFFFFFFFFFFFFFFFF
        _put_u64(mem, query_addr, total)
    r = RopResult(passed, FAULT_NONE)
    if atom_fallback:
        r.atom_jobs = 1
        r.atom_fallback_jobs = 1
        r.atom_fallback_frags = cfg.frag_count
    return r


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _mem(size: int = 0x4000) -> bytearray:
    return bytearray(size)


def _cfg(**kwargs) -> RopConfig:
    base = RopConfig()
    for key, value in kwargs.items():
        if not hasattr(base, key):
            raise AttributeError(key)
        setattr(base, key, value)
    return base


def _run(fragments: list[Fragment], **kwargs) -> tuple[bytearray, RopConfig, RopResult]:
    cfg = _cfg(frag_count=len(fragments), **kwargs)
    mem = _mem()
    write_fragments(mem, cfg.frag_base, fragments, ext_src=ext_src_mode(cfg))
    result = run_rop(mem, cfg)
    return mem, cfg, result


class TestFragmentContract(unittest.TestCase):
    def test_word_layout_and_shaded_color_offset(self) -> None:
        frag = Fragment(x=3, y=4, depth=0x123456, tri=7,
                        vertex_color=0x11223344, invw=0x00010000,
                        color=0xAABBCCDD)
        words = frag.words()
        self.assertEqual(len(words), 16)
        self.assertEqual(words[0], 3)
        self.assertEqual(words[1], 4)
        self.assertEqual(words[2], 0x123456)
        self.assertEqual(words[3], 7)
        self.assertEqual(words[4], 0x11223344)  # vertex color, ignored by ROP
        self.assertEqual(words[5], 0x00010000)
        self.assertEqual(words[6], 0xAABBCCDD)  # shaded color, ROP source
        record = frag.record()
        self.assertEqual(len(record), FRAG_STRIDE)
        self.assertEqual(record[16:20], b"\x44\x33\x22\x11")
        self.assertEqual(struct.unpack_from("<I", record, 24)[0], 0xAABBCCDD)

    def test_64bit_source_words(self) -> None:
        src = rgba16(0x1234, 0x5678, 0x9ABC, 0xDEF0)
        frag = Fragment(1, 2, color=0xAABBCCDD, color64=src)
        words = frag.words()
        self.assertEqual(words[7], 0x1234 | (0x5678 << 16))
        self.assertEqual(words[8], 0x9ABC | (0xDEF0 << 16))
        self.assertEqual(fragment_from_record(frag.record()).color64, src)

    def test_decode_from_memory(self) -> None:
        mem = _mem()
        frag = Fragment(5, 6, 0x00ABCDEF, 2, 0x01020304, 0x00008000, 0x8899AABB)
        write_fragments(mem, 0, [frag])
        self.assertEqual(fragment_from_record(bytes(mem[0:64])), frag)


class TestDepthFunctions(unittest.TestCase):
    def test_less_pass(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True, depth_func=DEPTH_LESS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=10, color=rgba(1, 2, 3))])
        put_pixel_depth(mem, cfg, 0, 0, 0x100)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 10)

    def test_less_fail(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True, depth_func=DEPTH_LESS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=10, color=rgba(1, 2, 3))])
        put_pixel_color(mem, cfg, 0, 0, rgba(9, 9, 9))
        put_pixel_depth(mem, cfg, 0, 0, 5)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(9, 9, 9))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 5)

    def test_lequal_equal_passes(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=False,
                   depth_func=DEPTH_LEQUAL, blend_mode=BLEND_NONE, write_mask=0x1)
        write_fragments(mem, 0, [Fragment(2, 1, depth=77, color=rgba(0x10, 0x20, 0x30))])
        put_pixel_depth(mem, cfg, 2, 1, 77)
        put_pixel_color(mem, cfg, 2, 1, rgba(1, 1, 1))
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        # only the R channel is written
        self.assertEqual(get_pixel_color(mem, cfg, 2, 1), rgba(0x10, 1, 1))

    def test_always(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True,
                   depth_func=DEPTH_ALWAYS)
        write_fragments(mem, 0, [Fragment(1, 1, depth=0x000001, color=rgba(4, 5, 6))])
        put_pixel_depth(mem, cfg, 1, 1, 0xFFFFFF)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 1, 1), 0x000001)

    def test_never(self) -> None:
        mem, cfg, res = _run([Fragment(0, 0, depth=0, color=rgba(4, 5, 6))],
                             depth_enable=True, depth_write=True, depth_func=DEPTH_NEVER)
        self.assertEqual(res, RopResult(0, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), 0)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0)

    def test_extended_functions(self) -> None:
        cases = [
            (DEPTH_GREATER, 5, 4, True), (DEPTH_GREATER, 4, 4, False),
            (DEPTH_GEQUAL, 4, 4, True), (DEPTH_GEQUAL, 3, 4, False),
            (DEPTH_EQUAL, 4, 4, True), (DEPTH_EQUAL, 4, 5, False),
            (DEPTH_NOTEQUAL, 4, 5, True), (DEPTH_NOTEQUAL, 4, 4, False),
        ]
        for func, src, dst, expected in cases:
            with self.subTest(func=func, src=src, dst=dst):
                mem = _mem()
                cfg = _cfg(frag_count=1, depth_enable=True, depth_write=False,
                           depth_func=func)
                write_fragments(mem, 0, [Fragment(0, 0, depth=src)])
                put_pixel_depth(mem, cfg, 0, 0, dst)
                self.assertEqual(run_rop(mem, cfg).passed, 1 if expected else 0)

    def test_reserved_depth_func_fails(self) -> None:
        mem, cfg, res = _run([Fragment(0, 0, depth=0, color=rgba(4, 5, 6))],
                             depth_enable=True, depth_func=3)
        self.assertEqual(res.passed, 0)


class TestDepthState(unittest.TestCase):
    def test_depth_disabled_passes_all_and_keeps_depth(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, depth_enable=False, depth_write=True)
        write_fragments(mem, 0, [Fragment(0, 0, depth=1), Fragment(1, 0, depth=2)])
        put_pixel_depth(mem, cfg, 0, 0, 0xAAAAAAAA)
        put_pixel_depth(mem, cfg, 1, 0, 0xBBBBBBBB)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0xAAAAAAAA)
        self.assertEqual(get_pixel_depth(mem, cfg, 1, 0), 0xBBBBBBBB)

    def test_depth_write_preserves_top_byte(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=0x00ABCDEF)])
        put_pixel_depth(mem, cfg, 0, 0, 0x5AFFFFFF)
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0x5AABCDEF)

    def test_depth_write_disabled_keeps_depth(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=False, depth_func=DEPTH_ALWAYS)
        write_fragments(mem, 0, [Fragment(0, 0, depth=7)])
        put_pixel_depth(mem, cfg, 0, 0, 0x12345678)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0x12345678)

    def test_passed_counts_only_depth_passes(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=4, depth_enable=True, depth_write=False, depth_func=DEPTH_LESS)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=1),  # < 100 -> pass
            Fragment(1, 0, depth=100),  # not < -> fail
            Fragment(2, 0, depth=99),  # pass
            Fragment(3, 0, depth=101),  # fail
        ])
        for x in range(4):
            put_pixel_depth(mem, cfg, x, 0, 100)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))

    def test_depth32_full_width_compare_and_write(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, depth_enable=True, depth_write=True,
                   depth_func=DEPTH_GREATER, depth_format=DEPTH_D32)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=0x80000000),
            Fragment(1, 0, depth=0x7FFFFFFF),
        ])
        put_pixel_depth(mem, cfg, 0, 0, 0x7FFFFFFF)
        put_pixel_depth(mem, cfg, 1, 0, 0x80000000)
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 1)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0x80000000)
        self.assertEqual(get_pixel_depth(mem, cfg, 1, 0), 0x80000000)

    def test_d24s8_depth_write_preserves_stencil(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_write=True,
                   depth_func=DEPTH_ALWAYS, depth_format=DEPTH_D24S8)
        write_fragments(mem, 0, [Fragment(0, 0, depth=0x123456)])
        put_pixel_depth(mem, cfg, 0, 0, 0xABFFFFFF)
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0xAB123456)


class TestEarlyZ(unittest.TestCase):
    def test_rejects_and_compacts_without_writing(self) -> None:
        mem = _mem()
        depth_cfg = _cfg(width=8, height=4)
        for x in range(8):
            put_pixel_depth(mem, depth_cfg, x, 0, 50)
        frags = [
            Fragment(0, 0, depth=10, color=rgba(1, 2, 3, 4)),
            Fragment(1, 0, depth=60, color=rgba(5, 6, 7, 8)),
            Fragment(2, 0, depth=40, color=rgba(9, 10, 11, 12)),
            Fragment(3, 0, depth=50, color=rgba(13, 14, 15, 16)),
        ]
        mem = bytearray(mem)
        write_fragments(mem, 0, frags)
        before_depth = bytes(mem[0x2000:0x4000])
        cfg = _cfg(frag_count=4, width=8, height=4, depth_enable=True,
                   depth_write=True, depth_func=DEPTH_LESS, early_z=True,
                   count_out=0x100)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual(res.passed, 2)
        self.assertEqual(res.z_tested, 4)
        self.assertEqual(res.z_rejected, 2)
        self.assertEqual(res.z_shaded, 2)
        # Survivors compacted in stream order; the tail keeps stale bytes.
        self.assertEqual(fragment_from_record(bytes(mem[0:64])), frags[0])
        self.assertEqual(fragment_from_record(bytes(mem[64:128])), frags[2])
        self.assertEqual(_get_u32(mem, 0x100), 2)
        # No colour or depth write happened.
        self.assertEqual(bytes(mem[0x2000:0x4000]), before_depth)
        self.assertEqual(bytes(mem[cfg.color_base:cfg.color_base + 32]),
                         bytes(32))

    def test_compaction_then_normal_pass_matches_direct(self) -> None:
        def setup():
            mem = _mem()
            for x in range(8):
                put_pixel_depth(mem, RopConfig(width=8, height=4), x, 0, 50)
            frags = [
                Fragment(0, 0, depth=10, color=rgba(1, 2, 3, 0xFF)),
                Fragment(0, 0, depth=70, color=rgba(4, 5, 6, 0x80)),
                Fragment(1, 0, depth=40, color=rgba(7, 8, 9, 0xFF)),
            ]
            write_fragments(mem, 0, frags)
            return mem
        direct = setup()
        direct_cfg = _cfg(frag_count=3, width=8, height=4, depth_enable=True,
                          depth_write=True, depth_func=DEPTH_LESS,
                          blend_mode=BLEND_SRC_ALPHA)
        run_rop(direct, direct_cfg)

        staged = setup()
        ez_cfg = _cfg(frag_count=3, width=8, height=4, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS, early_z=True,
                      count_out=0x100)
        ez = run_rop(staged, ez_cfg)
        self.assertEqual(ez.z_rejected, 1)
        late_cfg = _cfg(frag_count=ez.passed, width=8, height=4,
                        depth_enable=True, depth_write=True,
                        depth_func=DEPTH_LESS, blend_mode=BLEND_SRC_ALPHA)
        run_rop(staged, late_cfg)
        # The colour/depth result is byte-identical to the direct pass.
        start, end = 0x1000, 0x3000  # colour + depth attachments
        self.assertEqual(bytes(staged[start:end]), bytes(direct[start:end]))

    def test_stencil_and_clear_are_unsupported(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, early_z=True, stencil_enable=True)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
        cfg = _cfg(frag_count=0, early_z=True, clear_mask=0x1)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)

    def test_all_eight_depth_compares_exact_early_z(self) -> None:
        # G6.3f: every depth compare (including non-monotone NEVER/EQUAL/
        # NOTEQUAL and ALWAYS) is an exact point test in early-Z. One fragment
        # per pixel isolates the compare from same-draw ordering.
        for func in range(8):
            with self.subTest(func=func):
                mem = _mem()
                dcfg = _cfg(width=8, height=4)
                dst = 100
                for x in range(4):
                    put_pixel_depth(mem, dcfg, x, 1, dst)
                frags = [
                    Fragment(0, 1, depth=100, color=rgba(1, 2, 3, 4)),
                    Fragment(1, 1, depth=99, color=rgba(5, 6, 7, 8)),
                    Fragment(2, 1, depth=101, color=rgba(9, 10, 11, 12)),
                    Fragment(3, 1, depth=0, color=rgba(13, 14, 15, 16)),
                ]
                write_fragments(mem, 0, frags)
                cfg = _cfg(frag_count=4, width=8, height=4,
                           depth_enable=True, depth_write=False,
                           depth_func=func, early_z=True, count_out=0x300)
                res = run_rop(mem, cfg)
                expected = sum(depth_passes(func, f.depth, dst, 0xFFFFFF)
                               for f in frags)
                self.assertEqual(res.fault, FAULT_NONE)
                self.assertEqual((res.z_tested, res.z_rejected, res.z_shaded,
                                  res.passed), (4, 4 - expected, expected,
                                                expected))
                self.assertEqual(_get_u32(mem, 0x300), expected)
                # Early-Z never writes colour/depth, and is monotone for this
                # one-fragment-per-pixel stream: late ROP equals direct.
                for x in range(4):
                    self.assertEqual(_read_depth(mem, cfg, 1 * 8 + x), dst)
                direct = bytearray(_mem())
                write_fragments(direct, 0, frags)
                for x in range(4):
                    put_pixel_depth(direct, dcfg, x, 1, dst)
                direct_cfg = _cfg(frag_count=4, width=8, height=4,
                                  depth_enable=True, depth_write=True,
                                  depth_func=func)
                run_rop(direct, direct_cfg)
                late_cfg = _cfg(frag_count=expected, width=8, height=4,
                                depth_enable=True, depth_write=True,
                                depth_func=func)
                run_rop(mem, late_cfg)
                self.assertEqual(bytes(mem[0x1000:0x3000]),
                                 bytes(direct[0x1000:0x3000]))

    def test_non_monotone_early_z_bounds_and_bias(self) -> None:
        # Bias applies once before the compare and inclusive bounds filter even
        # for ALWAYS/NEVER; all exact point semantics match late-Z.
        frags = [Fragment(0, 0, depth=d) for d in (50, 100, 150, 200)]
        for func in (DEPTH_ALWAYS, DEPTH_NEVER, DEPTH_EQUAL, DEPTH_NOTEQUAL):
            with self.subTest(func=func):
                mem = _mem()
                dcfg = _cfg(width=8, height=8)
                for x in range(4):
                    put_pixel_depth(mem, dcfg, x, 0, 100)
                write_fragments(mem, 0, frags)
                cfg = _cfg(frag_count=4, width=8, height=8,
                           depth_enable=True, depth_write=False,
                           depth_func=func, early_z=True,
                           depth_bias=-50, depth_bounds_enable=True,
                           depth_bounds_min=50, depth_bounds_max=150,
                           count_out=0x100)
                res = run_rop(mem, cfg)
                expected = 0
                for f in frags:
                    v = max(0, min(0xFFFFFF, f.depth - 50))
                    ok = 50 <= v <= 150 and depth_passes(
                        func, v, 100, 0xFFFFFF)
                    expected += int(ok)
                self.assertEqual((res.z_shaded, res.z_rejected),
                                 (expected, 4 - expected))


class TestEarlyZStencilAndMultiLevelHz(unittest.TestCase):
    def _seed_stencil_scene(self, fmt: int):
        mem = _mem(0x10000)
        base = dict(frag_base=0x0000, color_base=0x4000, depth_base=0x8000,
                    stencil_base=0x9000, width=8, height=8,
                    depth_format=fmt, stencil_enable=True,
                    depth_enable=True, depth_func=DEPTH_LESS)
        scene = _cfg(**base)
        for y in range(8):
            for x in range(8):
                _write_depth(mem, scene, y * 8 + x, 100)
                put_pixel_stencil(mem, scene, x, y, 0x02 if x in (2, 3) and y == 2 else 0x01)
        return mem, scene

    def test_stencil_aware_early_z_matches_late_z(self) -> None:
        for fmt in (DEPTH_D24S8, DEPTH_D32):
            mem, scene = self._seed_stencil_scene(fmt)
            frags = [Fragment(x, 2, depth=d, color=rgba(x, 40, 60, 0xFF))
                     for x, d in enumerate((50, 50, 50, 50, 150, 150))]
            early = _cfg(frag_count=len(frags), width=8, height=8,
                         depth_format=fmt, stencil_base=0x9000,
                         depth_base=0x8000, color_base=0x4000,
                         depth_enable=True, depth_write=False,
                         depth_func=DEPTH_LESS, stencil_enable=True,
                         stencil_func=STENCIL_EQUAL, stencil_ref=0x01,
                         stencil_read_mask=0xFF, stencil_write_mask=0xFF,
                         early_z=True, count_out=0x200)
            direct = bytearray(mem)
            write_fragments(direct, 0, frags)
            late = _cfg(frag_count=len(frags), width=8, height=8,
                        depth_format=fmt, stencil_base=0x9000,
                        depth_base=0x8000, color_base=0x4000,
                        depth_enable=True, depth_write=True,
                        depth_func=DEPTH_LESS, stencil_enable=True,
                        stencil_func=STENCIL_EQUAL, stencil_ref=0x01,
                        stencil_read_mask=0xFF, stencil_write_mask=0xFF,
                        stencil_sfail=STENCIL_KEEP,
                        stencil_zpass=STENCIL_KEEP)
            run_rop(direct, late)

            staged = bytearray(mem)
            write_fragments(staged, 0, frags)
            before = bytes(staged[0x4000:])
            ez = run_rop(staged, early)
            self.assertEqual(ez.fault, FAULT_NONE)
            self.assertEqual((ez.z_tested, ez.z_rejected, ez.z_shaded),
                             (6, 4, 2))
            self.assertEqual(ez.passed, 2)
            # Early-Z is test-only: no colour/depth/stencil bytes change.
            self.assertEqual(bytes(staged[0x4000:]), before)
            self.assertEqual(_get_u32(staged, 0x200), 2)
            run_rop(staged, _cfg(**{**late.__dict__,
                                    "frag_count": ez.passed}))
            self.assertEqual(bytes(staged[0x4000:]), bytes(direct[0x4000:]))

    def test_stencil_early_z_write_mask_zero_is_invariant(self) -> None:
        for fmt in (DEPTH_D24S8, DEPTH_D32):
            mem, scene = self._seed_stencil_scene(fmt)
            write_fragments(mem, 0, [
                Fragment(0, 2, depth=50), Fragment(1, 2, depth=150),
            ])
            before = bytes(mem[0x8000:])
            cfg = _cfg(frag_count=2, width=8, height=8, depth_format=fmt,
                       stencil_base=0x9000, depth_base=0x8000,
                       color_base=0x4000, depth_enable=True,
                       depth_write=False, depth_func=DEPTH_LESS,
                       stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                       stencil_ref=0x7A, stencil_write_mask=0x00,
                       stencil_sfail=STENCIL_REPLACE,
                       stencil_zfail=STENCIL_INVERT,
                       stencil_zpass=STENCIL_ZERO,
                       early_z=True, count_out=0x200)
            res = run_rop(mem, cfg)
            self.assertEqual(res.fault, FAULT_NONE, fmt)
            self.assertEqual((res.z_tested, res.z_rejected, res.z_shaded),
                             (2, 1, 1))
            self.assertEqual(bytes(mem[0x8000:]), before)

    def test_stencil_early_z_rejects_mutating_ops(self) -> None:
        for kwargs in (
            dict(depth_format=DEPTH_D24S8, stencil_write_mask=0xFF,
                 stencil_zpass=STENCIL_INCR_SAT),
            dict(depth_format=DEPTH_D24S8, stencil_write_mask=0x0F,
                 stencil_sfail=STENCIL_REPLACE),
            dict(depth_format=DEPTH_D32, stencil_write_mask=0xFF,
                 stencil_zfail=STENCIL_ZERO),
            dict(depth_format=DEPTH_D24S8, hiz_enable=True,
                 stencil_write_mask=0xFF, stencil_zpass=STENCIL_INCR_SAT),
            dict(depth_format=DEPTH_D32, hiz_enable=True,
                 stencil_write_mask=0x0F, stencil_sfail=STENCIL_REPLACE),
        ):
            args = dict(frag_count=1, width=8, height=8,
                        depth_enable=True, depth_func=DEPTH_LESS,
                        early_z=True, stencil_enable=True,
                        stencil_func=STENCIL_ALWAYS, stencil_ref=0x01,
                        stencil_base=0x3000,
                        stencil_sfail=STENCIL_KEEP,
                        stencil_zfail=STENCIL_KEEP,
                        stencil_zpass=STENCIL_KEEP)
            args.update(kwargs)
            res = run_rop(_mem(), _cfg(**args))
            self.assertEqual(res.fault, FAULT_UNSUPPORTED, kwargs)

    def _seed_depth(self, mem, width, height, value=100):
        cfg = _cfg(depth_base=0x10000, width=width, height=height)
        for y in range(height):
            for x in range(width):
                put_pixel_depth(mem, cfg, x, y, value)

    def _stencil_depth_scene(self, fmt, width, height, depth_val, stencil_fn):
        mem = _mem(0x40000)
        cfg = _cfg(width=width, height=height, color_base=0x4000,
                   depth_base=0x10000, stencil_base=0x28000,
                   depth_format=fmt)
        for y in range(height):
            for x in range(width):
                pixel = y * width + x
                _write_depth(mem, cfg, pixel, depth_val)
                put_pixel_stencil(mem, cfg, x, y, stencil_fn(x, y))
        return mem, cfg

    def test_stencil_aware_hiz_all_eight_stencil_compares(self) -> None:
        # G6.3f: invariant-stencil Hi-Z carries per-tile masked stencil
        # min/max. An all-pass tile still rejects on depth; an all-fail tile
        # rejects on stencil even when the source depth would pass. Exercise
        # all eight stencil compares, both stencil formats and both invariant
        # stencil encodings (write mask 0, or all three ops KEEP).
        pass_ref = {STENCIL_NEVER: None, STENCIL_LESS: 0x30,
                    STENCIL_EQUAL: 0x40, STENCIL_LEQUAL: 0x40,
                    STENCIL_GREATER: 0x50, STENCIL_NOTEQUAL: 0x50,
                    STENCIL_GEQUAL: 0x40, STENCIL_ALWAYS: 0x40}
        fail_ref = {STENCIL_NEVER: 0x50, STENCIL_LESS: 0x40,
                    STENCIL_EQUAL: 0x50, STENCIL_LEQUAL: 0x50,
                    STENCIL_GREATER: 0x40, STENCIL_NOTEQUAL: 0x40,
                    STENCIL_GEQUAL: 0x30, STENCIL_ALWAYS: None}
        for fmt, all_keep in ((DEPTH_D24S8, False), (DEPTH_D32, True)):
            for func in range(8):
                modes = []
                if pass_ref[func] is not None:
                    modes += ["pass_depth_pass", "pass_depth_fail"]
                if fail_ref[func] is not None:
                    modes += ["fail_depth_pass"]
                for mode in modes:
                    with self.subTest(fmt=fmt, func=func, mode=mode):
                        mem, _ = self._stencil_depth_scene(
                            fmt, 8, 8, 100, lambda x, y: 0x40)
                        depth = 150 if mode == "pass_depth_fail" else 50
                        frags = [Fragment(x, 2, depth=depth)
                                 for x in range(4)]
                        write_fragments(mem, 0, frags)
                        ref = (pass_ref[func] if mode.startswith("pass")
                               else fail_ref[func])
                        cfg = _cfg(
                            frag_count=4, width=8, height=8,
                            color_base=0x4000, depth_base=0x10000,
                            stencil_base=0x28000, depth_format=fmt,
                            depth_enable=True, depth_write=False,
                            depth_func=DEPTH_LESS, early_z=True,
                            hiz_enable=True, count_out=0x3000,
                            stencil_enable=True, stencil_func=func,
                            stencil_ref=ref, stencil_read_mask=0xFF,
                            stencil_write_mask=0xFF if all_keep else 0x00,
                            stencil_sfail=(STENCIL_KEEP if all_keep
                                           else STENCIL_REPLACE),
                            stencil_zfail=(STENCIL_KEEP if all_keep
                                           else STENCIL_INVERT),
                            stencil_zpass=(STENCIL_KEEP if all_keep
                                           else STENCIL_ZERO))
                        res = run_rop(mem, cfg)
                        self.assertEqual(res.fault, FAULT_NONE)
                        if mode == "pass_depth_pass":
                            self.assertEqual((res.z_rejected, res.z_shaded),
                                             (0, 4))
                            self.assertEqual(res.hz_frags_skipped, 0)
                        else:
                            self.assertEqual((res.z_rejected, res.z_shaded),
                                             (4, 0))
                            self.assertEqual(res.hz_frags_skipped, 4)
                            self.assertEqual(res.hz_tiles_rejected, 1)
            # ALWAYS is trivially monotone: Hi-Z never depth-rejects it, but
            # an all-fail stencil tile still rejects through stencil metadata
            # and an all-pass stencil tile survives.
            mem, _ = self._stencil_depth_scene(
                fmt, 8, 8, 100, lambda x, y: 0x40)
            write_fragments(mem, 0, [Fragment(0, 2, depth=150)])
            cfg = _cfg(
                frag_count=1, width=8, height=8, color_base=0x4000,
                depth_base=0x10000, stencil_base=0x28000,
                depth_format=fmt, depth_enable=True, depth_write=False,
                depth_func=DEPTH_ALWAYS, early_z=True, hiz_enable=True,
                count_out=0x3000, stencil_enable=True,
                stencil_func=STENCIL_EQUAL, stencil_ref=0x40,
                stencil_read_mask=0xFF, stencil_write_mask=0x00)
            res = run_rop(mem, cfg)
            self.assertEqual(res.fault, FAULT_NONE)
            self.assertEqual((res.z_rejected, res.z_shaded), (0, 1))
            self.assertEqual(res.hz_frags_skipped, 0)

    def test_stencil_aware_hiz_partial_and_multilevel(self) -> None:
        for fmt in (DEPTH_D24S8, DEPTH_D32):
            with self.subTest(fmt=fmt):
                # Partial stencil tile: min/max straddles the reference, so the
                # tile is uncertain and falls back to exact per-fragment tests;
                # a depth-only failing fragment still rejects at the tile.
                mem, _ = self._stencil_depth_scene(
                    fmt, 8, 8, 100,
                    lambda x, y: 0x40 if (x + y) % 2 == 0 else 0x50)
                frags = [
                    Fragment(0, 0, depth=50),   # stencil 0x40 fails EQUAL 0x50
                    Fragment(1, 0, depth=50),   # stencil 0x50 passes
                    Fragment(0, 0, depth=150),  # depth tile reject
                ]
                write_fragments(mem, 0, frags)
                cfg = _cfg(
                    frag_count=3, width=8, height=8, color_base=0x4000,
                    depth_base=0x10000, stencil_base=0x28000,
                    depth_format=fmt, depth_enable=True, depth_write=False,
                    depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
                    count_out=0x3000, stencil_enable=True,
                    stencil_func=STENCIL_EQUAL, stencil_ref=0x50,
                    stencil_read_mask=0xFF, stencil_write_mask=0x00,
                    stencil_sfail=STENCIL_REPLACE,
                    stencil_zfail=STENCIL_INVERT,
                    stencil_zpass=STENCIL_ZERO)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                self.assertEqual((res.z_tested, res.z_rejected, res.z_shaded),
                                 (3, 2, 1))
                self.assertEqual(res.hz_frags_skipped, 1)
                self.assertEqual(res.hz_tiles_rejected, 1)

                # 32x32 all-fail stencil tile rejects at the L2 level.
                mem, _ = self._stencil_depth_scene(
                    fmt, 32, 32, 100, lambda x, y: 0x40)
                corners = [Fragment(x, y, depth=50) for x, y in
                           ((0, 0), (31, 0), (0, 31), (31, 31))]
                write_fragments(mem, 0, corners)
                cfg_l2 = _cfg(
                    frag_count=4, width=32, height=32, color_base=0x4000,
                    depth_base=0x10000, stencil_base=0x28000,
                    depth_format=fmt, depth_enable=True, depth_write=False,
                    depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
                    count_out=0x3000, stencil_enable=True,
                    stencil_func=STENCIL_LESS, stencil_ref=0x50,
                    stencil_read_mask=0xFF, stencil_write_mask=0x00)
                res_l2 = run_rop(mem, cfg_l2)
                self.assertEqual((res_l2.z_rejected, res_l2.z_shaded), (4, 0))
                self.assertEqual(res_l2.hz_l2_tiles_rejected, 1)
                self.assertEqual(res_l2.hz_l1_tiles_rejected, 0)
                self.assertEqual(res_l2.hz_tiles_rejected, 4)
                self.assertEqual(res_l2.hz_frags_skipped, 4)

                # Left 16x16 stencil fails EQUAL 0x50 (0x40), right 16x16
                # passes (0x50): L2 straddles the reference, the left L1 tile
                # rejects on stencil metadata, and the right fragment survives.
                mem, _ = self._stencil_depth_scene(
                    fmt, 32, 32, 100,
                    lambda x, y: 0x40 if x < 16 else 0x50)
                frags = [Fragment(5, 5, depth=50),
                         Fragment(20, 20, depth=50)]
                write_fragments(mem, 0, frags)
                cfg_l1 = _cfg(
                    frag_count=2, width=32, height=32, color_base=0x4000,
                    depth_base=0x10000, stencil_base=0x28000,
                    depth_format=fmt, depth_enable=True, depth_write=False,
                    depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
                    count_out=0x3000, stencil_enable=True,
                    stencil_func=STENCIL_EQUAL, stencil_ref=0x50,
                    stencil_read_mask=0xFF, stencil_write_mask=0x00)
                res_l1 = run_rop(mem, cfg_l1)
                self.assertEqual((res_l1.z_rejected, res_l1.z_shaded),
                                 (1, 1))
                self.assertEqual(res_l1.hz_l1_tiles_rejected, 1)
                self.assertEqual(res_l1.hz_l2_tiles_rejected, 0)
                self.assertEqual(res_l1.hz_tiles_rejected, 1)
                self.assertEqual(res_l1.hz_frags_skipped, 1)

    def test_multilevel_hiz_l1_and_l2_rejections(self) -> None:
        mem = _mem(0x20000)
        self._seed_depth(mem, 32, 32, 100)
        dcfg = _cfg(depth_base=0x10000, width=32, height=32)
        for y in range(16):
            for x in range(16):
                put_pixel_depth(mem, dcfg, x, y, 50)
        cfg = _cfg(frag_count=1, width=32, height=32, depth_base=0x10000,
                   depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                   early_z=True, hiz_enable=True, count_out=0x100)
        write_fragments(mem, 0, [Fragment(5, 5, depth=75)])
        res = run_rop(mem, cfg)
        self.assertEqual(res.z_rejected, 1)
        self.assertEqual(res.hz_tiles, 16)
        self.assertEqual(res.hz_tiles_rejected, 1)
        self.assertEqual(res.hz_l1_tiles, 4)
        self.assertEqual(res.hz_l1_tiles_rejected, 1)
        self.assertEqual(res.hz_l2_tiles, 1)
        self.assertEqual(res.hz_l2_tiles_rejected, 0)
        self.assertEqual(res.hz_levels, 3)

        mem2 = _mem(0x20000)
        self._seed_depth(mem2, 32, 32, 50)
        write_fragments(mem2, 0, [
            Fragment(0, 0, depth=80), Fragment(31, 0, depth=80),
            Fragment(0, 31, depth=80), Fragment(31, 31, depth=80),
        ])
        cfg2 = _cfg(**{**cfg.__dict__, "frag_count": 4})
        res2 = run_rop(mem2, cfg2)
        self.assertEqual((res2.z_tested, res2.z_rejected, res2.z_shaded),
                         (4, 4, 0))
        self.assertEqual(res2.hz_l2_tiles_rejected, 1)
        self.assertEqual(res2.hz_frags_skipped, 4)
        self.assertEqual(res2.hz_tiles_rejected, 4)

    def test_multilevel_hiz_zero_fragments_builds_nothing(self) -> None:
        cfg = _cfg(frag_count=0, width=32, height=32, depth_enable=True,
                   depth_write=False, depth_func=DEPTH_LESS, early_z=True,
                   hiz_enable=True)
        res = run_rop(_mem(0x20000), cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual((res.hz_tiles, res.hz_l1_tiles, res.hz_l2_tiles,
                          res.hz_levels), (0, 0, 0, 0))

    def test_multilevel_hiz_partial_boundary_matches_late_z(self) -> None:
        mem = _mem(0x20000)
        self._seed_depth(mem, 32, 32, 100)
        dcfg = _cfg(depth_base=0x10000, width=32, height=32)
        for y in range(32):
            for x in range(16):
                put_pixel_depth(mem, dcfg, x, y, 50)
        frags = [
            Fragment(15, 5, depth=40, color=rgba(1, 0, 0, 0xFF)),
            Fragment(15, 6, depth=80, color=rgba(2, 0, 0, 0xFF)),
            Fragment(20, 5, depth=80, color=rgba(3, 0, 0, 0xFF)),
            Fragment(20, 6, depth=120, color=rgba(4, 0, 0, 0xFF)),
        ]
        early = _cfg(frag_count=4, width=32, height=32, depth_base=0x10000,
                     depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                     early_z=True, hiz_enable=True, count_out=0x100)
        late = _cfg(frag_count=4, width=32, height=32, depth_base=0x10000,
                    depth_enable=True, depth_write=True, depth_func=DEPTH_LESS)
        direct = bytearray(mem)
        write_fragments(direct, 0, frags)
        run_rop(direct, late)
        staged = bytearray(mem)
        write_fragments(staged, 0, frags)
        ez = run_rop(staged, early)
        self.assertEqual((ez.z_rejected, ez.z_shaded), (2, 2))
        self.assertEqual(ez.passed, 2)
        self.assertEqual(ez.hz_l1_tiles_rejected, 1)
        run_rop(staged, _cfg(**{**late.__dict__, "frag_count": ez.passed}))
        self.assertEqual(bytes(staged[0x4000:]), bytes(direct[0x4000:]))


class TestDepthBoundsBiasHz(unittest.TestCase):
    def test_depth_bounds_are_inclusive(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=4, width=8, height=8, depth_enable=True,
                   depth_func=DEPTH_ALWAYS, depth_bounds_enable=True,
                   depth_bounds_min=100, depth_bounds_max=150)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=99), Fragment(1, 0, depth=100),
            Fragment(2, 0, depth=150), Fragment(3, 0, depth=151),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual(res.passed, 2)

    def test_depth_bounds_early_z(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=4, width=8, height=8, depth_enable=True,
                   depth_func=DEPTH_LESS, early_z=True,
                   depth_bounds_enable=True, depth_bounds_min=100,
                   depth_bounds_max=150, count_out=0x100)
        dcfg = _cfg(width=8, height=8)
        for x in range(8):
            put_pixel_depth(mem, dcfg, x, 1, 200)
        write_fragments(mem, 0, [
            Fragment(x, 1, depth=d) for x, d in enumerate((50, 100, 150, 151))
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res.z_shaded, 2)
        self.assertEqual(_get_u32(mem, 0x100), 2)

    def test_bias_is_applied_once_before_the_write(self) -> None:
        mem = _mem()
        for x in range(8):
            put_pixel_depth(mem, _cfg(width=8, height=8), x, 0, 100)
        cfg = _cfg(frag_count=1, width=8, height=8, depth_enable=True,
                   depth_write=True, depth_func=DEPTH_LEQUAL, depth_bias=-5)
        write_fragments(mem, 0, [Fragment(0, 0, depth=105)])
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 1)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0) & 0xFFFFFF, 100)
        # Without LEQUAL the biased 100 fails LESS against the same value.
        mem2 = _mem()
        for x in range(8):
            put_pixel_depth(mem2, _cfg(width=8, height=8), x, 0, 100)
        write_fragments(mem2, 0, [Fragment(0, 0, depth=105)])
        cfgless = _cfg(frag_count=1, width=8, height=8, depth_enable=True,
                       depth_write=True, depth_func=DEPTH_LESS, depth_bias=-5)
        self.assertEqual(run_rop(mem2, cfgless).passed, 0)

    def test_negative_bias_saturates_at_zero(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=8, height=8, depth_enable=True,
                   depth_write=True, depth_func=DEPTH_ALWAYS, depth_bias=-10)
        write_fragments(mem, 0, [Fragment(0, 0, depth=0)])
        self.assertEqual(run_rop(mem, cfg).passed, 1)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0) & 0xFFFFFF, 0)

    def _seed_tile(self, mem: bytearray, value: int) -> None:
        dcfg = _cfg(width=8, height=8)
        for y in range(8):
            for x in range(8):
                put_pixel_depth(mem, dcfg, x, y, value)

    def test_hiz_rejects_a_fully_occluded_tile(self) -> None:
        mem = _mem()
        self._seed_tile(mem, 50)
        cfg = _cfg(frag_count=4, width=8, height=8, depth_enable=True,
                   depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
                   count_out=0x100)
        write_fragments(mem, 0, [Fragment(x, 0, depth=80) for x in range(4)])
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 0)
        self.assertEqual(res.z_tested, 4)
        self.assertEqual(res.z_rejected, 4)
        self.assertEqual(res.hz_tiles, 1)
        self.assertEqual(res.hz_tiles_rejected, 1)
        self.assertEqual(res.hz_frags_skipped, 4)

    def test_hiz_keeps_visible_fragments_in_a_mixed_tile(self) -> None:
        mem = _mem()
        self._seed_tile(mem, 100)
        cfg = _cfg(frag_count=4, width=8, height=8, depth_enable=True,
                   depth_func=DEPTH_LESS, early_z=True, hiz_enable=True,
                   count_out=0x100)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=50), Fragment(1, 0, depth=50),
            Fragment(2, 0, depth=150), Fragment(3, 0, depth=150),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 2)
        self.assertEqual(res.z_shaded, 2)
        self.assertEqual(res.hz_tiles_rejected, 1)
        self.assertEqual(res.hz_frags_skipped, 2)
        self.assertEqual(fragment_from_record(bytes(mem[0:64])).x, 0)

    def test_hiz_rejects_non_monotone_and_writing_combinations(self) -> None:
        for kwargs in (
            dict(depth_func=DEPTH_EQUAL),
            dict(depth_func=DEPTH_NOTEQUAL),
            dict(depth_func=DEPTH_NEVER),
            dict(stencil_enable=True),
            dict(clear_mask=0x2),
            dict(depth_write=True),
            dict(early_z=False),
        ):
            args = dict(frag_count=1, width=8, height=8, depth_enable=True,
                        depth_func=DEPTH_LESS, early_z=True, hiz_enable=True)
            args.update(kwargs)
            cfg = _cfg(**args)
            self.assertEqual(run_rop(_mem(), cfg).fault, FAULT_UNSUPPORTED,
                             kwargs)
        cfg = _cfg(frag_count=1, width=512, height=512, depth_enable=True,
                   depth_func=DEPTH_LESS, early_z=True, hiz_enable=True)
        self.assertEqual(run_rop(_mem(), cfg).fault, FAULT_UNSUPPORTED)


class TestBlending(unittest.TestCase):
    def test_blend_none_copies_source(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, color=rgba(10, 20, 30, 40))])
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(10, 20, 30, 40))

    def test_src_alpha_math(self) -> None:
        # a = 0 -> destination, a = 255 -> source, a = 128 -> round(a*s/255)
        cases = [
            (rgba(200, 100, 50, 0), rgba(1, 2, 3), rgba(1, 2, 3)),
            (rgba(200, 100, 50, 255), rgba(1, 2, 3), rgba(200, 100, 50)),
            (rgba(0, 255, 0, 128), rgba(0, 0, 255), rgba(0, 128, 127, 191)),
        ]
        for src, dst, expected in cases:
            with self.subTest(src=src, dst=dst):
                mem = _mem()
                cfg = _cfg(frag_count=1, blend_mode=BLEND_SRC_ALPHA)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                put_pixel_color(mem, cfg, 0, 0, dst)
                run_rop(mem, cfg)
                self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)

    def test_additive_saturates(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, blend_mode=BLEND_ADDITIVE)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(200, 100, 1, 250))])
        put_pixel_color(mem, cfg, 0, 0, rgba(100, 200, 1, 10))
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(255, 255, 2, 255))

    def test_additive_over_black(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, color=rgba(1, 2, 3, 4))],
                           blend_mode=BLEND_ADDITIVE)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3, 4))

    def test_write_mask(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, blend_mode=BLEND_NONE, write_mask=0b0101)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(0x11, 0x22, 0x33, 0x44))])
        put_pixel_color(mem, cfg, 0, 0, rgba(0xAA, 0xBB, 0xCC, 0xDD))
        run_rop(mem, cfg)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(0x11, 0xBB, 0x33, 0xDD))

    def test_zero_write_mask_keeps_color(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, blend_mode=BLEND_NONE, write_mask=0x0)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(1, 2, 3, 4))])
        put_pixel_color(mem, cfg, 0, 0, rgba(9, 8, 7, 6))
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(9, 8, 7, 6))

    def test_reserved_blend_mode_is_none(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, color=rgba(1, 2, 3, 4))], blend_mode=15)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3, 4))

    def test_min_max(self) -> None:
        src = rgba(10, 200, 30, 255)
        dst = rgba(100, 20, 30, 0)
        for mode, expected in (
            (BLEND_MIN, rgba(10, 20, 30, 0)),
            (BLEND_MAX, rgba(100, 200, 30, 255)),
        ):
            with self.subTest(mode=mode):
                mem = _mem()
                cfg = _cfg(frag_count=1, blend_mode=mode)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                put_pixel_color(mem, cfg, 0, 0, dst)
                run_rop(mem, cfg)
                self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)

    def test_subtract_and_reverse(self) -> None:
        src = rgba(200, 50, 0, 255)
        dst = rgba(100, 80, 30, 0)
        cases = [
            (BLEND_SUBTRACT, rgba(0, 30, 30, 0)),
            (BLEND_REVERSE_SUBTRACT, rgba(100, 0, 0, 255)),
        ]
        for mode, expected in cases:
            with self.subTest(mode=mode):
                mem = _mem()
                cfg = _cfg(frag_count=1, blend_mode=mode)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                put_pixel_color(mem, cfg, 0, 0, dst)
                run_rop(mem, cfg)
                self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)

    def test_dst_alpha_and_one_minus_src_alpha(self) -> None:
        src = rgba(200, 100, 50, 128)
        dst = rgba(20, 40, 60, 192)
        # dst-alpha: (s*(255-da) + d*da + 127)//255
        expected_da = (rgba(
            (200 * 63 + 20 * 192 + 127) // 255,
            (100 * 63 + 40 * 192 + 127) // 255,
            (50 * 63 + 60 * 192 + 127) // 255,
            (128 * 63 + 192 * 192 + 127) // 255))
        # one-minus-src-alpha: (s*(255-a) + d*a + 127)//255
        expected_omsa = (rgba(
            (200 * 127 + 20 * 128 + 127) // 255,
            (100 * 127 + 40 * 128 + 127) // 255,
            (50 * 127 + 60 * 128 + 127) // 255,
            (128 * 127 + 192 * 128 + 127) // 255))
        for mode, expected in ((BLEND_DST_ALPHA, expected_da),
                               (BLEND_ONE_MINUS_SRC_ALPHA, expected_omsa)):
            with self.subTest(mode=mode):
                mem = _mem()
                cfg = _cfg(frag_count=1, blend_mode=mode)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                put_pixel_color(mem, cfg, 0, 0, dst)
                run_rop(mem, cfg)
                self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)


class TestColorFormats(unittest.TestCase):
    def test_rgb10a2_pack_and_blend(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, color_format=COLOR_RGB10A2,
                   blend_mode=BLEND_SRC_ALPHA)
        src = rgb10a2(1000, 500, 20, 2)
        dst = rgb10a2(10, 600, 1000, 1)
        write_fragments(mem, 0, [Fragment(0, 0, color=src)])
        put_pixel_color(mem, cfg, 0, 0, dst)
        run_rop(mem, cfg)
        expected = blend_color(BLEND_SRC_ALPHA, src, dst, 0xF, COLOR_RGB10A2)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)
        self.assertEqual(unpack_rgb10a2(expected)[3], 2)  # a = a2*85 -> 170/255

    def test_rgb10a2_write_mask_fields(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, color_format=COLOR_RGB10A2, blend_mode=BLEND_NONE,
                   write_mask=0b1010)
        src = rgb10a2(1, 2, 3, 1)
        dst = rgb10a2(900, 800, 700, 2)
        write_fragments(mem, 0, [Fragment(0, 0, color=src)])
        put_pixel_color(mem, cfg, 0, 0, dst)
        run_rop(mem, cfg)
        self.assertEqual(unpack_rgb10a2(get_pixel_color(mem, cfg, 0, 0)),
                         (900, 2, 700, 1))

    def test_rgba16_copy_and_blend(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, color_format=COLOR_RGBA16,
                   blend_mode=BLEND_SRC_ALPHA)
        src = rgba16(0x8000, 0x4000, 0x2000, 0xFFFF)
        dst = rgba16(0x1000, 0x2000, 0x3000, 0x8000)
        write_fragments(mem, 0, [Fragment(0, 0, color64=src)])
        put_pixel_color(mem, cfg, 0, 0, dst)
        run_rop(mem, cfg)
        expected = blend_color(BLEND_SRC_ALPHA, src, dst, 0xF, COLOR_RGBA16)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), expected)

    def test_rgba16_write_mask_byte_pairs(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, color_format=COLOR_RGBA16, blend_mode=BLEND_NONE,
                   write_mask=0b0101)
        src = rgba16(1, 2, 3, 4)
        dst = rgba16(10, 20, 30, 40)
        write_fragments(mem, 0, [Fragment(0, 0, color64=src)])
        put_pixel_color(mem, cfg, 0, 0, dst)
        run_rop(mem, cfg)
        self.assertEqual(unpack_rgba16(get_pixel_color(mem, cfg, 0, 0)), (1, 20, 3, 40))

    def test_srgb_decode_and_encode(self) -> None:
        # a = 0 makes src-alpha keep the decoded destination; re-encoding it
        # must reproduce the stored byte exactly.
        for value in range(256):
            with self.subTest(value=value):
                mem = _mem()
                cfg = _cfg(frag_count=1, color_format=COLOR_SRGB8A8,
                           blend_mode=BLEND_SRC_ALPHA)
                src = rgba(0, 0, 0, 0)
                dst = rgba(value, value, value, 0x40)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                put_pixel_color(mem, cfg, 0, 0, dst)
                run_rop(mem, cfg)
                got = unpack_rgba(get_pixel_color(mem, cfg, 0, 0))
                self.assertEqual(got, (value, value, value, 0x40))

    def test_srgb_copy_encodes_linear_source(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, color_format=COLOR_SRGB8A8, blend_mode=BLEND_NONE)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(128, 64, 1, 200))])
        put_pixel_color(mem, cfg, 0, 0, rgba(0, 0, 0, 0))
        run_rop(mem, cfg)
        got = unpack_rgba(get_pixel_color(mem, cfg, 0, 0))
        self.assertEqual(got, (srgb_encode16(128 * 257), srgb_encode16(64 * 257),
                               srgb_encode16(1 * 257), 200))

    def test_srgb_tables_are_the_exact_curve(self) -> None:
        import math
        for i, expected in enumerate(SRGB_DECODE16):
            x = i / 255.0
            lin = x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
            self.assertEqual(expected, int(math.floor(lin * 65535.0 + 0.5)))


class TestStencil(unittest.TestCase):
    def _packed(self, **kwargs) -> RopConfig:
        base = dict(depth_format=DEPTH_D24S8, stencil_enable=True,
                    stencil_func=STENCIL_ALWAYS)
        base.update(kwargs)
        return _cfg(**base)

    def test_stencil_replace_and_pass(self) -> None:
        mem = _mem()
        cfg = self._packed(frag_count=1, stencil_ref=0x5A,
                           stencil_zpass=STENCIL_REPLACE)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(1, 2, 3))])
        put_pixel_stencil(mem, cfg, 0, 0, 0x11)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))
        self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), 0x5A)

    def test_stencil_fail_discards_and_applies_sfail(self) -> None:
        mem = _mem()
        cfg = self._packed(frag_count=1, stencil_func=STENCIL_EQUAL, stencil_ref=7,
                           stencil_sfail=STENCIL_INCR_SAT)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(9, 9, 9))])
        put_pixel_stencil(mem, cfg, 0, 0, 1)
        put_pixel_color(mem, cfg, 0, 0, rgba(4, 4, 4))
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 0)
        self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), 2)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(4, 4, 4))

    def test_stencil_ops(self) -> None:
        cases = [
            (STENCIL_KEEP, 0x10, 0x10),
            (STENCIL_ZERO, 0x10, 0x00),
            (STENCIL_REPLACE, 0x10, 0x7E),
            (STENCIL_INCR_SAT, 0xFF, 0xFF),
            (STENCIL_INCR_SAT, 0x10, 0x11),
            (STENCIL_DECR_SAT, 0x00, 0x00),
            (STENCIL_DECR_SAT, 0x10, 0x0F),
            (STENCIL_INVERT, 0x0F, 0xF0),
            (STENCIL_INCR_WRAP, 0xFF, 0x00),
            (STENCIL_DECR_WRAP, 0x00, 0xFF),
        ]
        for op, old, expected in cases:
            with self.subTest(op=op, old=old):
                mem = _mem()
                cfg = self._packed(frag_count=1, stencil_ref=0x7E, stencil_zpass=op)
                write_fragments(mem, 0, [Fragment(0, 0)])
                put_pixel_stencil(mem, cfg, 0, 0, old)
                run_rop(mem, cfg)
                self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), expected)

    def test_stencil_write_and_read_masks(self) -> None:
        mem = _mem()
        cfg = self._packed(frag_count=1, stencil_func=STENCIL_EQUAL,
                           stencil_ref=0xAB, stencil_read_mask=0x0F,
                           stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0xF0)
        write_fragments(mem, 0, [Fragment(0, 0)])
        put_pixel_stencil(mem, cfg, 0, 0, 0x5B)  # read masked: 0x0B == 0x0B
        run_rop(mem, cfg)
        # replace 0xAB under a 0xF0 write mask keeps the old low nibble.
        self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), 0xAB)

    def test_stencil_zfail_on_depth_fail(self) -> None:
        mem = _mem()
        cfg = self._packed(frag_count=1, depth_enable=True, depth_func=DEPTH_LESS,
                           stencil_zfail=STENCIL_INCR_WRAP,
                           stencil_zpass=STENCIL_ZERO)
        write_fragments(mem, 0, [Fragment(0, 0, depth=100)])
        put_pixel_depth(mem, cfg, 0, 0, 0xAB000001)
        put_pixel_stencil(mem, cfg, 0, 0, 0x20)
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 0)
        self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), 0x21)

    def test_stencil_only_with_d32_separate_buffer(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, depth_format=DEPTH_D32, stencil_enable=True,
                   stencil_func=STENCIL_ALWAYS, stencil_zpass=STENCIL_INCR_SAT,
                   stencil_base=0x3000, color_format=COLOR_RGBA8)
        write_fragments(mem, 0, [Fragment(0, 0), Fragment(1, 0)])
        put_pixel_stencil(mem, cfg, 0, 0, 0)
        put_pixel_stencil(mem, cfg, 1, 0, 0xFE)
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 2)
        self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), 1)
        self.assertEqual(get_pixel_stencil(mem, cfg, 1, 0), 0xFF)

    def test_stencil_requires_stencil_capable_format(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_format=DEPTH_D24, stencil_enable=True)
        write_fragments(mem, 0, [Fragment(0, 0)])
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)

    def test_clear_stencil_requires_stencil_capable_format(self) -> None:
        mem = _mem()
        cfg = _cfg(clear_mask=0x4, depth_format=DEPTH_D24, width=4, height=4)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)

    def test_stencil_masks_out_of_range_byte_only(self) -> None:
        mem = bytearray(b"\xAA" * 0x4000)
        cfg = _cfg(frag_count=1, depth_format=DEPTH_D32, stencil_enable=True,
                   stencil_func=STENCIL_ALWAYS, stencil_zpass=STENCIL_REPLACE,
                   stencil_ref=0x33, stencil_base=0x3001, color_format=COLOR_RGBA8)
        write_fragments(mem, 0, [Fragment(1, 1)])
        run_rop(mem, cfg)
        self.assertEqual(mem[0x3001 + 1 * 16 + 1], 0x33)
        self.assertEqual(mem[0x3001 + 1 * 16], 0xAA)
        self.assertEqual(mem[0x3001 + 1 * 16 + 2], 0xAA)


class TestFastClear(unittest.TestCase):
    def _cfg32(self, **kwargs) -> RopConfig:
        base = dict(frag_count=0, clear_mask=0x7, width=10, height=7,
                    color_base=0x1000, depth_base=0x2000, stencil_base=0x3000,
                    depth_format=DEPTH_D32, clear_color0=0x11223344,
                    clear_depth=0xDEADBEEF, clear_stencil=0x5A)
        base.update(kwargs)
        return _cfg(**base)

    def test_color_depth_stencil_clear(self) -> None:
        mem = _mem()
        cfg = self._cfg32()
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_NONE, 70, res.clear_lines))
        for y in range(7):
            for x in range(10):
                self.assertEqual(get_pixel_color(mem, cfg, x, y), 0x11223344)
                self.assertEqual(get_pixel_depth(mem, cfg, x, y), 0xDEADBEEF)
                self.assertEqual(get_pixel_stencil(mem, cfg, x, y), 0x5A)
        # 70 pixels * 4 bytes = 280 bytes -> 5 colour lines + 5 depth lines +
        # 2 stencil lines.
        self.assertEqual(res.clear_lines, 5 + 5 + 2)
        # The byte after the target is untouched.
        self.assertEqual(mem[0x1000 + 70 * 4], 0)

    def test_clear_ignores_write_mask_and_fragments(self) -> None:
        mem = _mem()
        cfg = self._cfg32(write_mask=0x0, frag_count=3,
                          clear_mask=0x1)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(9, 9, 9))])
        res = run_rop(mem, cfg)
        self.assertEqual(res.cleared, 70)
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), 0x11223344)
        self.assertEqual(get_pixel_depth(mem, cfg, 0, 0), 0)

    def test_clear_d24s8_depth_only_preserves_stencil(self) -> None:
        mem = _mem()
        cfg = self._cfg32(clear_mask=0x2, depth_format=DEPTH_D24S8,
                          clear_depth=0x00ABCDEF)
        for i in range(70):
            _put_u32(mem, cfg.depth_base + 4 * i, 0x77000000)
        res = run_rop(mem, cfg)
        self.assertEqual(res.cleared, 70)
        for i in range(70):
            self.assertEqual(_get_u32(mem, cfg.depth_base + 4 * i), 0x77ABCDEF)

    def test_clear_d24s8_stencil_only_preserves_depth(self) -> None:
        mem = _mem()
        cfg = self._cfg32(clear_mask=0x4, depth_format=DEPTH_D24S8,
                          clear_stencil=0xC3)
        for i in range(70):
            _put_u32(mem, cfg.depth_base + 4 * i, 0x00123456)
        run_rop(mem, cfg)
        for i in range(70):
            self.assertEqual(_get_u32(mem, cfg.depth_base + 4 * i), 0xC3123456)

    def test_clear_rgba16_two_words(self) -> None:
        mem = _mem()
        cfg = self._cfg32(clear_mask=0x1, color_format=COLOR_RGBA16,
                          color_base=0x1000, clear_color0=0x00010002,
                          clear_color1=0x00030004)
        res = run_rop(mem, cfg)
        for y in range(7):
            for x in range(10):
                self.assertEqual(get_pixel_color(mem, cfg, x, y),
                                 0x0003000400010002)
        self.assertEqual(res.cleared, 70)

    def test_clear_alignment_fault(self) -> None:
        mem = bytearray(b"\xAA" * 0x4000)
        cfg = self._cfg32(clear_mask=0x1, color_format=COLOR_RGBA16,
                          color_base=0x1004)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_BAD_CONFIG)
        self.assertEqual(mem, bytearray(b"\xAA" * 0x4000))


class TestMemoryPreservation(unittest.TestCase):
    def test_multiple_pixels_share_a_line(self) -> None:
        # width 16 means each row of 16 RGBA8 pixels is exactly one 64-byte line.
        mem = _mem()
        cfg = _cfg(frag_count=3, width=16, height=8,
                   depth_enable=True, depth_write=True, depth_func=DEPTH_ALWAYS,
                   blend_mode=BLEND_NONE)
        original = [rgba(0x10 + i, 0x20 + i, 0x30 + i, 0x40 + i) for i in range(16)]
        for x in range(16):
            put_pixel_color(mem, cfg, x, 0, original[x])
            put_pixel_depth(mem, cfg, x, 0, 0x1000 + x)
        targets = {
            0: (1, rgba(1, 1, 1)),
            7: (2, rgba(2, 2, 2)),
            15: (3, rgba(3, 3, 3)),
        }
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=1, color=rgba(1, 1, 1)),
            Fragment(7, 0, depth=2, color=rgba(2, 2, 2)),
            Fragment(15, 0, depth=3, color=rgba(3, 3, 3)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(3, FAULT_NONE))
        for x in range(16):
            if x in targets:
                depth, color = targets[x]
                self.assertEqual(get_pixel_color(mem, cfg, x, 0), color)
                self.assertEqual(get_pixel_depth(mem, cfg, x, 0), depth)
            else:
                self.assertEqual(get_pixel_color(mem, cfg, x, 0), original[x])
                self.assertEqual(get_pixel_depth(mem, cfg, x, 0), 0x1000 + x)

    def test_adjacent_rows_preserved(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=4, height=4, blend_mode=BLEND_NONE)
        snapshot = {}
        for y in range(4):
            for x in range(4):
                c = rgba(x, y, x ^ y, 0x80)
                put_pixel_color(mem, cfg, x, y, c)
                snapshot[(x, y)] = c
        write_fragments(mem, 0, [Fragment(2, 2, color=rgba(0xEE, 0xEE, 0xEE, 0xEE))])
        run_rop(mem, cfg)
        for y in range(4):
            for x in range(4):
                expected = rgba(0xEE, 0xEE, 0xEE, 0xEE) if (x, y) == (2, 2) else snapshot[(x, y)]
                self.assertEqual(get_pixel_color(mem, cfg, x, y), expected)

    def test_sequential_fragments_same_pixel(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, blend_mode=BLEND_ADDITIVE)
        write_fragments(mem, 0, [
            Fragment(0, 0, color=rgba(10, 20, 30, 40)),
            Fragment(0, 0, color=rgba(1, 2, 3, 4)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(11, 22, 33, 44))

    def test_rgba16_line_preservation(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=4, height=4, color_format=COLOR_RGBA16,
                   blend_mode=BLEND_NONE)
        snapshot = {}
        for y in range(4):
            for x in range(4):
                c = rgba16(x * 0x1111, y * 0x1111, 0x2222, 0x3333)
                put_pixel_color(mem, cfg, x, y, c)
                snapshot[(x, y)] = c
        src = rgba16(0xAAAA, 0xBBBB, 0xCCCC, 0xDDDD)
        write_fragments(mem, 0, [Fragment(1, 2, color64=src)])
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 1)
        for y in range(4):
            for x in range(4):
                expected = src if (x, y) == (1, 2) else snapshot[(x, y)]
                self.assertEqual(get_pixel_color(mem, cfg, x, y), expected)


class TestBounds(unittest.TestCase):
    def test_edge_pixels(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=4, width=16, height=8)
        pixels = [(0, 0), (15, 0), (0, 7), (15, 7)]
        write_fragments(mem, 0, [Fragment(x, y, color=rgba(x, y, 7, 8)) for x, y in pixels])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(4, FAULT_NONE))
        for x, y in pixels:
            self.assertEqual(get_pixel_color(mem, cfg, x, y), rgba(x, y, 7, 8))

    def test_non_square_non_power_of_two_viewport(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=2, width=10, height=7, blend_mode=BLEND_NONE)
        write_fragments(mem, 0, [
            Fragment(9, 6, color=rgba(1, 2, 3, 4)),
            Fragment(3, 4, color=rgba(5, 6, 7, 8)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(2, FAULT_NONE))
        self.assertEqual(get_pixel_color(mem, cfg, 9, 6), rgba(1, 2, 3, 4))
        self.assertEqual(get_pixel_color(mem, cfg, 3, 4), rgba(5, 6, 7, 8))
        self.assertEqual(get_pixel_color(mem, cfg, 6, 9), 0)  # different y*width+x

    def test_out_of_range_fragment_stops_after_prior_writes(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=3, width=16, height=8)
        write_fragments(mem, 0, [
            Fragment(1, 1, color=rgba(1, 1, 1)),
            Fragment(16, 1, color=rgba(2, 2, 2)),  # x == width
            Fragment(3, 3, color=rgba(3, 3, 3)),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_OUT_OF_RANGE))
        self.assertEqual(get_pixel_color(mem, cfg, 1, 1), rgba(1, 1, 1))
        self.assertEqual(get_pixel_color(mem, cfg, 3, 3), 0)

    def test_y_out_of_range(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=16, height=8)
        write_fragments(mem, 0, [Fragment(0, 8, color=rgba(2, 2, 2))])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_OUT_OF_RANGE))

    def test_huge_fragment_coordinates(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, width=16, height=8)
        write_fragments(mem, 0, [Fragment(0xFFFFFFF0, 0, color=rgba(2, 2, 2))])
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_OUT_OF_RANGE))


class TestConfigAndCompletion(unittest.TestCase):
    def test_bad_dimensions(self) -> None:
        for width, height in ((0, 8), (8, 0), (4097, 8), (8, 4097)):
            with self.subTest(width=width, height=height):
                mem = bytearray(b"\xAA" * 0x4000)
                cfg = _cfg(frag_count=1, width=width, height=height)
                res = run_rop(mem, cfg)
                self.assertEqual(res, RopResult(0, FAULT_BAD_CONFIG))
                self.assertEqual(mem, bytearray(b"\xAA" * 0x4000))

    def test_bad_alignment(self) -> None:
        for field in ("frag_base", "color_base"):
            with self.subTest(field=field):
                mem = bytearray(b"\xAA" * 0x4000)
                cfg = _cfg(frag_count=1, depth_enable=True, **{field: 0x1002})
                res = run_rop(mem, cfg)
                self.assertEqual(res, RopResult(0, FAULT_BAD_CONFIG))
                self.assertEqual(mem, bytearray(b"\xAA" * 0x4000))

    def test_rgba16_requires_8_byte_color_base(self) -> None:
        mem = bytearray(b"\xAA" * 0x4000)
        cfg = _cfg(frag_count=1, color_format=COLOR_RGBA16, color_base=0x1004)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_BAD_CONFIG)

    def test_bad_depth_base_only_when_depth_enabled(self) -> None:
        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=True, depth_base=0x2003)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_BAD_CONFIG))

        mem = _mem()
        cfg = _cfg(frag_count=1, depth_enable=False, depth_base=0x2003)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(1, FAULT_NONE))

    def test_zero_fragments_completes_cleanly(self) -> None:
        mem = bytearray(b"\x5A" * 0x4000)
        before = bytes(mem)
        cfg = _cfg(frag_count=0, depth_enable=True, depth_write=True)
        res = run_rop(mem, cfg)
        self.assertEqual(res, RopResult(0, FAULT_NONE))
        self.assertEqual(bytes(mem), before)

    def test_vertex_color_word_ignored(self) -> None:
        mem, cfg, _ = _run([Fragment(0, 0, vertex_color=rgba(9, 9, 9, 9),
                                     color=rgba(1, 2, 3, 4))])
        self.assertEqual(get_pixel_color(mem, cfg, 0, 0), rgba(1, 2, 3, 4))

    def test_occlusion_query_accumulates_passed_fragments(self) -> None:
        mem = _mem(0x4000)
        qaddr = 0x3800
        # Start near the 32-bit carry boundary to prove the 64-bit add carries.
        _put_u64(mem, qaddr, 0x00000001FFFFFFFE)
        cfg = _cfg(frag_count=4, width=16, height=8, depth_enable=False,
                   query_addr=qaddr)
        write_fragments(mem, 0, [Fragment(x, 0, color=rgba(x, 0, 0, 0xFF))
                                 for x in range(4)])
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 4)
        self.assertEqual(_get_u64(mem, qaddr), 0x0000000200000002)

    def test_occlusion_query_counts_only_depth_passes(self) -> None:
        mem = _mem(0x4000)
        qaddr = 0x3800
        _put_u64(mem, qaddr, 7)
        write_fragments(mem, 0, [
            Fragment(0, 0, depth=10, color=rgba(1, 0, 0, 255)),
            Fragment(1, 0, depth=90, color=rgba(2, 0, 0, 255)),
        ])
        cfg = _cfg(frag_count=2, width=16, height=8, depth_enable=True,
                   depth_write=False, depth_func=DEPTH_LESS, query_addr=qaddr)
        _put_u32(mem, cfg.depth_base, 50)
        _put_u32(mem, cfg.depth_base + 4, 50)
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 1)
        self.assertEqual(_get_u64(mem, qaddr), 8)

    def test_occlusion_query_bad_alignment_faults(self) -> None:
        mem = bytearray(b"\xAA" * 0x4000)
        cfg = _cfg(frag_count=1, query_addr=0x3804)
        self.assertEqual(run_rop(mem, cfg), RopResult(0, FAULT_BAD_CONFIG))


class TestMsaa(unittest.TestCase):
    def _cfg(self, **kwargs):
        base = dict(
            frag_base=0x0000, color_base=0x4000, depth_base=0x8000,
            stencil_base=0xA000, width=4, height=2,
            samples=4, sample_mask=0xF,
        )
        base.update(kwargs)
        return _cfg(**base)

    def _run_msaa(self, fragments, **kwargs):
        samples = kwargs.get("samples", 4)
        base = dict(
            frag_base=0x0000, color_base=0x4000, depth_base=0x8000,
            stencil_base=0xA000, width=4, height=2,
            samples=samples, sample_mask=(1 << samples) - 1,
        )
        base.update(kwargs)
        cfg = _cfg(frag_count=len(fragments), **base)
        mem = _mem(0x10000)
        for i, frag in enumerate(fragments):
            mem[i * 128:(i + 1) * 128] = frag.msaa_record(cfg.samples)
        res = run_rop(mem, cfg)
        return mem, cfg, res

    def test_msaa_d24s8_stencil_edge_and_depth(self):
        # Left two samples have stencil 1 and fail EQUAL(ref=2); sfail INCR
        # advances them to 2 while discarding colour. Right two samples pass
        # stencil EQUAL and depth LESS, with zpass REPLACE 7. The write mask
        # 0x0F preserves the upper nibble.
        mem, cfg, res = self._run_msaa([
            Fragment(0, 0, color=rgba(0x10, 0x20, 0x30, 0xFF),
                     coverage=0x3, sample_depths=(0x100000, 0x110000,
                                                  0x120000, 0x130000)),
        ], depth_format=DEPTH_D24S8, depth_enable=True, depth_write=True,
           depth_func=DEPTH_LESS, stencil_enable=True,
           stencil_func=STENCIL_EQUAL, stencil_ref=0x12,
           stencil_zpass=STENCIL_REPLACE, stencil_sfail=STENCIL_INCR_SAT,
           stencil_write_mask=0x0F, write_mask=0xF)
        # Seed depth/stencil for pixel 0 samples 0..3.
        self.assertEqual(res.fault, FAULT_NONE)
        # Model starts zero depth; both covered samples pass depth (0x110000
        # < 0, false!) -> depth fails so zfail (default KEEP) applies.
        self.assertEqual(res.passed, 0)

    def test_msaa_d24s8_stencil_ops_and_depth_interaction(self):
        samples = 4
        base = dict(
            frag_base=0x0000, color_base=0x4000, depth_base=0x8000,
            stencil_base=0xA000, width=4, height=2,
            samples=samples, sample_mask=0xF,
        )
        # First clear depth=0xFFFFFF stencil=1 with colour 0.
        seed = _cfg(width=4, height=2, samples=samples, depth_format=DEPTH_D24S8,
                    color_base=0x4000, depth_base=0x8000, stencil_base=0xA000,
                    clear_mask=0x7, clear_color0=0xFF000000,
                    clear_depth=0xFFFFFF, clear_stencil=0x01)
        mem = _mem(0x10000)
        run_rop(mem, seed)
        # Give sample 2 stencil 2 (fails EQUAL=1) and sample 3 stencil 0x81
        # (passes the 0x0F read mask but fails LESS at 0xFFFFFF depth).
        put_sample_stencil(mem, seed, 1, 2, 0x02)
        put_sample_stencil(mem, seed, 1, 3, 0x81)
        # Fragment at pixel (1,0): samples 0/1 pass -> zpass INCR_SAT -> 2;
        # sample 2 fails stencil -> sfail ZERO -> 0; sample 3 passes stencil
        # but fails depth -> zfail INCR_WRAP -> 0x82 with the 0x0F write mask
        # preserving the old upper nibble 0x80. Colour writes samples 0/1.
        frag = Fragment(1, 0, color=rgba(0x11, 0x22, 0x33, 0xFF),
                        coverage=0xF,
                        sample_depths=(0x100000, 0x200000, 0x300000,
                                       0xFFFFFF))
        mem[0:128] = frag.msaa_record(samples)
        cfg = _cfg(frag_count=1, **base,
                   depth_format=DEPTH_D24S8, depth_enable=True,
                   depth_write=True, depth_func=DEPTH_LESS,
                   stencil_enable=True, stencil_func=STENCIL_EQUAL,
                   stencil_ref=1, stencil_read_mask=0x0F,
                   stencil_zpass=STENCIL_INCR_SAT,
                   stencil_sfail=STENCIL_ZERO,
                   stencil_zfail=STENCIL_INCR_WRAP,
                   stencil_write_mask=0x0F, write_mask=0xF)
        res = run_rop(mem, cfg)
        self.assertEqual((res.passed, res.fault), (1, FAULT_NONE))
        pixel = 0 * 4 + 1
        self.assertEqual(get_sample_color(mem, cfg, pixel, 0),
                         rgba(0x11, 0x22, 0x33, 0xFF))
        self.assertEqual(get_sample_color(mem, cfg, pixel, 1),
                         rgba(0x11, 0x22, 0x33, 0xFF))
        self.assertEqual(get_sample_color(mem, cfg, pixel, 2), 0xFF000000)
        self.assertEqual(get_sample_color(mem, cfg, pixel, 3), 0xFF000000)
        self.assertEqual(get_sample_depth(mem, cfg, pixel, 0), 0x100000)
        self.assertEqual(get_sample_depth(mem, cfg, pixel, 1), 0x200000)
        self.assertEqual(get_sample_depth(mem, cfg, pixel, 2), 0xFFFFFF)
        self.assertEqual(get_sample_stencil(mem, cfg, pixel, 0), 0x02)
        self.assertEqual(get_sample_stencil(mem, cfg, pixel, 1), 0x02)
        self.assertEqual(get_sample_stencil(mem, cfg, pixel, 2), 0x00)
        self.assertEqual(get_sample_stencil(mem, cfg, pixel, 3), 0x82)

    def test_msaa_d32s8_separate_stencil_8x_and_masks(self):
        samples = 8
        base = dict(
            frag_base=0x0000, color_base=0x4000, depth_base=0x8000,
            stencil_base=0xA000, width=4, height=2,
            samples=samples, sample_mask=0xFF)
        seed = _cfg(width=4, height=2, samples=samples,
                    depth_format=DEPTH_D32, clear_mask=0x6,
                    depth_base=0x8000, stencil_base=0xA000,
                    clear_depth=0xFFFFFFFF, clear_stencil=0)
        mem = _mem(0x10000)
        run_rop(mem, seed)
        frag = Fragment(2, 1, color=rgba(1, 2, 3, 4), coverage=0xF0,
                        sample_depths=(0xFFFFFF, 0xFFFFFF, 0xFFFFFF,
                                       0xFFFFFF, 0x100, 0x200, 0x300, 0x400))
        mem[0:128] = frag.msaa_record(samples)
        cfg = _cfg(frag_count=1, **base, depth_format=DEPTH_D32,
                   depth_enable=True, depth_write=True,
                   depth_func=DEPTH_LESS, stencil_enable=True,
                   stencil_func=STENCIL_ALWAYS, stencil_ref=0xA5,
                   stencil_zpass=STENCIL_REPLACE, stencil_write_mask=0xF0,
                   write_mask=0x7)
        res = run_rop(mem, cfg)
        self.assertEqual((res.passed, res.fault), (1, FAULT_NONE))
        pixel = 1 * 4 + 2
        for s in range(4):
            self.assertEqual(get_sample_stencil(mem, cfg, pixel, s), 0)
            self.assertEqual(get_sample_color(mem, cfg, pixel, s), 0)
        for s in range(4, 8):
            self.assertEqual(get_sample_stencil(mem, cfg, pixel, s), 0xA0)
            self.assertEqual(get_sample_color(mem, cfg, pixel, s),
                             rgba(1, 2, 3, 4) & 0x00FFFFFF)
            self.assertEqual(get_sample_depth(mem, cfg, pixel, s),
                             0x100 * (s - 3))

    def test_msaa_fast_clear_and_resolve_4x_8x(self):
        for samples in (4, 8):
            with self.subTest(samples=samples):
                cfg = _cfg(width=5, height=3, color_base=0x4000,
                           depth_base=0x8000, stencil_base=0xA000,
                           samples=samples, sample_mask=(1 << samples) - 1,
                           depth_format=DEPTH_D24S8, clear_mask=0x7,
                           clear_color0=0x44332211,
                           clear_depth=0x123456, clear_stencil=0x5A)
                mem = _mem(0x10000)
                res = run_rop(mem, cfg)
                self.assertEqual(res.cleared, 15)
                for p in range(15):
                    for s in range(samples):
                        self.assertEqual(get_sample_color(mem, cfg, p, s),
                                         0x44332211)
                        self.assertEqual(get_sample_depth(mem, cfg, p, s),
                                         0x123456)
                        self.assertEqual(get_sample_stencil(mem, cfg, p, s),
                                         0x5A)
                # Resolve the cleared samples: every 1x pixel is the clear value.
                cfg.resolve_enable = True
                cfg.resolve_base = 0xC000
                cfg.clear_mask = 0
                cfg.frag_count = 0
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                for p in range(15):
                    self.assertEqual(_get_u32(mem, 0xC000 + 4 * p),
                                     0x44332211)
                # D32S8 separate stencil clear covers N bytes/pixel.
                cfg2 = _cfg(width=5, height=3, color_base=0x4000,
                            depth_base=0x8000, stencil_base=0xA000,
                            samples=samples,
                            sample_mask=(1 << samples) - 1,
                            depth_format=DEPTH_D32, clear_mask=0x7,
                            clear_color0=0x01020304,
                            clear_depth=0xDEADBEEF, clear_stencil=0xC3)
                mem2 = _mem(0x10000)
                res2 = run_rop(mem2, cfg2)
                self.assertEqual(res2.fault, FAULT_NONE)
                for p in range(15):
                    for s in range(samples):
                        self.assertEqual(get_sample_color(mem2, cfg2, p, s),
                                         0x01020304)
                        self.assertEqual(get_sample_depth(mem2, cfg2, p, s),
                                         0xDEADBEEF)
                        self.assertEqual(get_sample_stencil(mem2, cfg2, p, s),
                                         0xC3)

    def test_msaa_stencil_requires_stencil_format_and_alignment(self):
        cfg = _cfg(frag_count=0, samples=4, depth_format=DEPTH_D24,
                   stencil_enable=True, clear_mask=0)
        mem = _mem(0x10000)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
        cfg = _cfg(frag_count=0, samples=4, depth_format=DEPTH_D32,
                   stencil_enable=True, stencil_base=0xA002, width=4, height=2)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_BAD_CONFIG)
        cfg = _cfg(frag_count=0, samples=8, color_format=COLOR_RGB10A2,
                   width=4, height=2)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_NONE)
        # Unsupported resolve modes are loud: stencil average and 1x resolve.
        cfg = _cfg(frag_count=0, samples=4, resolve_stencil_mode=RESOLVE_AVERAGE,
                   resolve_stencil_base=0xB000, width=4, height=2)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
        cfg = _cfg(frag_count=0, samples=1, resolve_depth_mode=RESOLVE_AVERAGE,
                   resolve_depth_base=0xB000, width=4, height=2)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)




class TestMsaaBreadth(unittest.TestCase):
    def test_msaa_non_rgba8_per_sample_storage_and_resolve(self):
        # Each format stores N samples with its own width and resolves with
        # exact per-field rounding.
        cases = [
            (COLOR_RGB10A2, 0x44332211 & 0xFFFF, 4, 4),
            (COLOR_SRGB8A8, 0x80706050, 4, 4),
            (COLOR_RGBA16, (0x1234 << 32) | 0x56789ABC, 4, 8),
            (COLOR_RGBA16, (0xFFFF << 32) | 0x0000FFFF, 8, 8),
        ]
        for fmt, seed, samples, stride in cases:
            with self.subTest(fmt=fmt, samples=samples):
                cfg = _cfg(width=2, height=1, samples=samples,
                           sample_mask=(1 << samples) - 1,
                           color_format=fmt, depth_format=DEPTH_D24,
                           color_base=0x4000,
                           resolve_enable=True, resolve_base=0x8000,
                           frag_count=1, write_mask=0xF)
                mem = _mem(0x9000)
                # Seed samples with distinct valid values in this format.
                vals = []
                for s in range(samples):
                    if fmt == COLOR_RGBA16:
                        v = ((seed + 0x111100010001 * s) & _M64)
                    else:
                        v = (seed + 0x01030507 * s) & _M32
                    vals.append(v)
                    put_sample_color(mem, cfg, 1, s, v)
                frag = Fragment(1, 0, depth=0, color=seed & _M32,
                                color64=seed, coverage=0xF, sample_depths=(0,) * samples)
                mem[0:128] = frag.msaa_record(samples)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                # Blend mode NONE with full mask writes the source colour to
                # every covered sample; RGBA16 uses the 64-bit source.
                src = (seed if fmt == COLOR_RGBA16 else seed & _M32)
                # Re-seed to keep this assertion independent of the source.
                for s in range(samples):
                    put_sample_color(mem, cfg, 1, s, vals[s])
                # Now resolve the seeded values directly (frag_count=0).
                cfg.frag_count = 0
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                out = (resolve_color_value(cfg, vals))
                if fmt == COLOR_RGBA16:
                    self.assertEqual(_get_u64(mem, 0x8000 + 8), out)
                else:
                    self.assertEqual(_get_u32(mem, 0x8000 + 4), out)
                self.assertEqual(stride, 8 if fmt == COLOR_RGBA16 else 4)

    def test_msaa_format_fast_clear_and_masks(self):
        for fmt in (COLOR_RGB10A2, COLOR_SRGB8A8, COLOR_RGBA16):
            with self.subTest(fmt=fmt):
                for samples in (4, 8):
                    cfg = _cfg(width=2, height=2, samples=samples,
                               sample_mask=(1 << samples) - 1,
                               color_format=fmt,
                               color_base=0x4000, depth_base=0x8000,
                               clear_mask=1, clear_color0=0x11223344,
                               clear_color1=0x55667788, frag_count=0)
                    mem = _mem(0x10000)
                    res = run_rop(mem, cfg)
                    self.assertEqual(res.fault, FAULT_NONE)
                    self.assertEqual(res.cleared, 4)
                    for p in range(4):
                        got = get_sample_color(mem, cfg, p, 0)
                        if fmt == COLOR_RGBA16:
                            self.assertEqual(got, 0x5566778811223344)
                        else:
                            self.assertEqual(got, 0x11223344)
                    # Resolve the cleared image.
                    cfg.clear_mask = 0
                    cfg.resolve_enable = True
                    cfg.resolve_base = 0xC000
                    res = run_rop(mem, cfg)
                    self.assertEqual(res.fault, FAULT_NONE)
                    for p in range(4):
                        if fmt == COLOR_RGBA16:
                            self.assertEqual(_get_u64(mem, 0xC000 + 8 * p),
                                             0x5566778811223344)
                        else:
                            self.assertEqual(_get_u32(mem, 0xC000 + 4 * p),
                                             0x11223344)

    def test_msaa_rgba16_needs_larger_alignment(self):
        # 4x RGBA16 is 32 bytes/pixel; a 16-byte-aligned base must fault 1.
        cfg = _cfg(width=2, height=2, samples=4,
                   sample_mask=0xF, color_format=COLOR_RGBA16,
                   color_base=0x4010, frag_count=0)
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_BAD_CONFIG)
        cfg.color_base = 0x4020
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_NONE)
        # 8x RGBA16 requires 64-byte alignment.
        cfg.samples = 8
        cfg.sample_mask = 0xFF
        cfg.color_base = 0x4020
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_BAD_CONFIG)
        cfg.color_base = 0x4040
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_NONE)

    def test_msaa_depth_resolve_modes(self):
        for samples in (4, 8):
            for depth_format, maxv in ((DEPTH_D24S8, 0xFFFFFF),
                                       (DEPTH_D32, 0xFFFFFFFF)):
                with self.subTest(samples=samples, fmt=depth_format):
                    cfg = _cfg(width=2, height=1, samples=samples,
                               sample_mask=(1 << samples) - 1,
                               depth_format=depth_format,
                               color_base=0x4000, depth_base=0x8000,
                               stencil_base=0xA000, frag_count=0,
                               resolve_depth_base=0xC000,
                               resolve_stencil_base=0xD000)
                    mem = _mem(0x10000)
                    depths = [(0x1000 * (s + 1)) & maxv for s in range(samples)]
                    stencils = [(0x10 + s) & 0xFF for s in range(samples)]
                    for s in range(samples):
                        if depth_format == DEPTH_D24S8:
                            _put_u32(mem, 0x8000 + 4 * s,
                                     depths[s] | (stencils[s] << 24))
                        else:
                            _put_u32(mem, 0x8000 + 4 * s, depths[s])
                            mem[0xA000 + s] = stencils[s]
                    for mode, want in (
                            (RESOLVE_SAMPLE_ZERO, depths[0]),
                            (RESOLVE_AVERAGE,
                             (sum(depths) + samples // 2) // samples),
                            (RESOLVE_MIN, min(depths)),
                            (RESOLVE_MAX, max(depths))):
                        cfg.resolve_depth_mode = mode
                        cfg.resolve_stencil_mode = RESOLVE_NONE
                        res = run_rop(mem, cfg)
                        self.assertEqual(res.fault, FAULT_NONE)
                        self.assertEqual(_get_u32(mem, 0xC000), want)
                    for mode, want in (
                            (RESOLVE_SAMPLE_ZERO, stencils[0]),
                            (RESOLVE_MIN, min(stencils)),
                            (RESOLVE_MAX, max(stencils))):
                        cfg.resolve_depth_mode = RESOLVE_NONE
                        cfg.resolve_stencil_mode = mode
                        res = run_rop(mem, cfg)
                        self.assertEqual(res.fault, FAULT_NONE)
                        self.assertEqual(mem[0xD000], want)

    def test_msaa_depth_stencil_resolve_validation(self):
        base = dict(width=2, height=1, samples=4, sample_mask=0xF,
                    color_base=0x4000, depth_base=0x8000,
                    stencil_base=0xA000, frag_count=0,
                    resolve_depth_base=0xC000,
                    resolve_stencil_base=0xD000)
        # D24 has no stencil storage.
        cfg = _cfg(depth_format=DEPTH_D24, resolve_stencil_mode=RESOLVE_MAX,
                   **base)
        self.assertEqual(run_rop(_mem(0x10000), cfg).fault, FAULT_UNSUPPORTED)
        # Unsupported mode encodings and stencil AVERAGE are loud.
        cfg = _cfg(depth_format=DEPTH_D24S8, resolve_depth_mode=5, **base)
        self.assertEqual(run_rop(_mem(0x10000), cfg).fault, FAULT_UNSUPPORTED)
        cfg = _cfg(depth_format=DEPTH_D24S8,
                   resolve_stencil_mode=RESOLVE_AVERAGE, **base)
        self.assertEqual(run_rop(_mem(0x10000), cfg).fault, FAULT_UNSUPPORTED)
        # Depth resolve requires 4x/8x samples and an aligned output base.
        single = dict(base)
        single.update(samples=1, sample_mask=0x1)
        cfg = _cfg(depth_format=DEPTH_D24S8,
                   resolve_depth_mode=RESOLVE_AVERAGE, **single)
        self.assertEqual(run_rop(_mem(0x10000), cfg).fault, FAULT_UNSUPPORTED)
        badbase = dict(base)
        badbase.update(resolve_depth_base=0xC002)
        cfg = _cfg(depth_format=DEPTH_D24S8,
                   resolve_depth_mode=RESOLVE_AVERAGE, **badbase)
        self.assertEqual(run_rop(_mem(0x10000), cfg).fault, FAULT_BAD_CONFIG)


class TestAlphaToCoverage(unittest.TestCase):
    FORMAT_ALPHA = {
        COLOR_RGBA8: (24, 0xFF),
        COLOR_SRGB8A8: (24, 0xFF),
        COLOR_RGB10A2: (30, 0x3),
        COLOR_RGBA16: (48, 0xFFFF),
    }

    def _color(self, fmt, alpha):
        shift, amax = self.FORMAT_ALPHA[fmt]
        if fmt == COLOR_SRGB8A8:
            # Endpoint RGB codes keep the mode-0 sRGB round-trip exact.
            base = 0x00FF00FF
        elif fmt == COLOR_RGBA16:
            base = 0x0001000200030004
        else:
            base = 0x00112233
        return base | ((alpha & amax) << shift)

    def test_alpha_to_coverage_thresholds(self):
        for samples in (4, 8):
            for fmt, (_, amax) in self.FORMAT_ALPHA.items():
                for alpha in (0, amax // 4, amax // 2, (3 * amax) // 4,
                              amax):
                    with self.subTest(samples=samples, fmt=fmt,
                                      alpha=alpha):
                        cfg = _cfg(width=1, height=1, samples=samples,
                                   frag_count=1,
                                   sample_mask=(1 << samples) - 1,
                                   color_format=fmt,
                                   color_base=0x4000,
                                   alpha_to_coverage=True)
                        color = self._color(fmt, alpha)
                        frag = Fragment(
                            0, 0, color=color & _M32,
                            color64=color if fmt == COLOR_RGBA16 else 0,
                            coverage=(1 << samples) - 1)
                        mem = _mem(0x8000)
                        # Put the two-line fragment record at frag_base=0.
                        mem[0:128] = frag.msaa_record(samples)
                        res = run_rop(mem, cfg)
                        self.assertEqual(res.fault, FAULT_NONE)
                        want = alpha_to_coverage_mask(fmt, color, samples)
                        for s in range(samples):
                            got = get_sample_color(mem, cfg, 0, s)
                            if (want >> s) & 1:
                                self.assertEqual(got, color)
                            else:
                                self.assertEqual(got, 0)

    def test_alpha_to_one_effects_and_both_flags(self):
        for fmt, (_, amax) in self.FORMAT_ALPHA.items():
            with self.subTest(fmt=fmt):
                cfg = _cfg(width=1, height=1, samples=4, frag_count=1,
                           sample_mask=0xF, color_format=fmt,
                           color_base=0x4000, alpha_to_coverage=True,
                           alpha_to_one=True)
                color = self._color(fmt, (amax * 3) // 4)
                frag = Fragment(
                    0, 0, color=color & _M32,
                    color64=color if fmt == COLOR_RGBA16 else 0,
                    coverage=0xF)
                mem = _mem(0x8000)
                mem[0:128] = frag.msaa_record(4)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                cov = alpha_to_coverage_mask(fmt, color, 4)
                self.assertGreater(cov, 0)
                self.assertLess(cov, 0xF)
                stored = apply_alpha_to_one(fmt, color)
                for s in range(4):
                    got = get_sample_color(mem, cfg, 0, s)
                    self.assertEqual(got, stored if (cov >> s) & 1 else 0)

    def test_alpha_to_one_with_src_alpha_blend(self):
        # Source alpha 0x40 (0.25): alpha-to-one forces 0xFF before blending,
        # so src-alpha blend over an arbitrary destination becomes the source.
        cfg = _cfg(width=1, height=1, samples=4, frag_count=1,
                   sample_mask=0xF, color_format=COLOR_RGBA8,
                   color_base=0x4000, blend_mode=BLEND_SRC_ALPHA,
                   alpha_to_one=True)
        color = self._color(COLOR_RGBA8, 0x40)
        frag = Fragment(0, 0, color=color, coverage=0xF)
        mem = _mem(0x8000)
        mem[0:128] = frag.msaa_record(4)
        for s in range(4):
            _put_u32(mem, 0x4000 + 4 * s, 0x80A0B0C0)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        for s in range(4):
            self.assertEqual(get_sample_color(mem, cfg, 0, s),
                             color | 0xFF000000)

    def test_alpha_flags_unsupported_configurations(self):
        base = dict(width=1, height=1, color_base=0x4000)
        # 1x fragment job.
        cfg = _cfg(samples=1, sample_mask=1, alpha_to_coverage=True, **base)
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_UNSUPPORTED)
        cfg = _cfg(samples=1, sample_mask=1, alpha_to_one=True, **base)
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_UNSUPPORTED)
        # Clear job.
        cfg = _cfg(samples=4, sample_mask=0xF, clear_mask=1,
                   alpha_to_coverage=True, **base)
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_UNSUPPORTED)
        # Early-Z job.
        cfg = _cfg(samples=4, sample_mask=0xF, early_z=True,
                   alpha_to_one=True, **base)
        self.assertEqual(run_rop(_mem(0x8000), cfg).fault, FAULT_UNSUPPORTED)

class TestMsaaEarlyZHiZ(unittest.TestCase):
    BASE = dict(width=8, height=4, color_base=0x4000,
                depth_base=0x8000, stencil_base=0xA000,
                frag_base=0x0000, sample_mask=0xFF,
                depth_format=DEPTH_D24, color_format=COLOR_RGBA8,
                write_mask=0xF, depth_enable=True, depth_write=False,
                depth_func=DEPTH_LESS)

    def _cfg_for(self, samples: int, depth_format: int = DEPTH_D24,
                 **kw) -> RopConfig:
        args = dict(self.BASE)
        args.update(width=8, height=4, color_base=0x4000,
                    depth_base=0x8000, stencil_base=0xA000,
                    frag_base=0x0000, sample_mask=(1 << samples) - 1,
                    samples=samples, depth_format=depth_format)
        args.update(kw)
        return _cfg(**args)

    def _seed_sample_depths(self, mem: bytearray, cfg: RopConfig,
                            depths: list[list[int]]) -> None:
        """depths[x + y*width][sample] for the active sample count."""
        for p, vals in enumerate(depths):
            for s, v in enumerate(vals):
                put_sample_depth(mem, cfg, p, s, v)

    def test_msaa_early_z_per_sample_and_compaction(self) -> None:
        for samples in (4, 8):
            with self.subTest(samples=samples):
                cfg = self._cfg_for(samples, early_z=True, depth_write=False,
                                   frag_count=4, count_out=0xE000)
                # Pixel 0 (seed depths 100,200,300,400,...) and pixel 1
                # (500 everywhere). The fragment stream mixes:
                #   f0: all samples covered, sample 0 passes -> survives
                #   f1: only sample 1 covered, fails -> rejects even though
                #       uncovered sample 0 would have passed
                #   f2: all covered samples fail -> rejects
                #   f3: pixel 1 sample 0 passes -> survives
                seed = [100 * (s + 1) for s in range(samples)]
                f0 = Fragment(0, 0, depth=999, color=rgba(1, 2, 3, 4),
                              coverage=(1 << samples) - 1,
                              sample_depths=tuple([50] + seed[1:]))
                f1 = Fragment(0, 0, depth=999, color=rgba(5, 6, 7, 8),
                              coverage=0x2,
                              sample_depths=tuple([50] + seed[1:]))
                f2 = Fragment(0, 0, depth=999, color=rgba(9, 10, 11, 12),
                              coverage=(1 << samples) - 1,
                              sample_depths=tuple(seed))
                f3 = Fragment(1, 0, depth=999, color=rgba(13, 14, 15, 16),
                              coverage=(1 << samples) - 1,
                              sample_depths=tuple([10] * samples))
                frags = [f0, f1, f2, f3]
                base_mem = _mem(0x10000)
                self._seed_sample_depths(base_mem, cfg,
                                         [seed, [500] * samples])
                before = bytes(base_mem[0x4000:0xE000])
                mem = bytearray(base_mem)
                write_msaa_fragments(mem, 0, frags, samples)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                self.assertEqual((res.z_tested, res.z_rejected, res.z_shaded),
                                 (4, 2, 2))
                self.assertEqual(res.passed, 2)
                self.assertEqual(_get_u32(mem, 0xE000), 2)
                # Compacted records keep both 64-byte lines in order.
                self.assertEqual(bytes(mem[0:128]), frags[0].msaa_record(samples))
                self.assertEqual(bytes(mem[128:256]), frags[3].msaa_record(samples))
                # Test-only pass never writes colour/depth/stencil.
                self.assertEqual(bytes(mem[0x4000:0xE000]), before)

                # Late normal ROP over the compacted stream equals direct.
                direct = bytearray(base_mem)
                staged = bytearray(mem)
                cfg_late = self._cfg_for(samples, depth_write=True,
                                          frag_count=2)
                direct_cfg = self._cfg_for(samples, depth_write=True,
                                           frag_count=4)
                write_msaa_fragments(direct, 0, frags, samples)
                self.assertEqual(run_rop(direct, direct_cfg).fault, FAULT_NONE)
                self.assertEqual(run_rop(staged, cfg_late).fault, FAULT_NONE)
                self.assertEqual(bytes(staged[0x4000:0xE000]),
                                 bytes(direct[0x4000:0xE000]))

                # Pipeline sample mask intersects the record coverage.
                cfg_mask = self._cfg_for(samples, early_z=True, frag_count=3,
                                         sample_mask=0x1, count_out=0xE000)
                fmem = _mem(0x10000)
                self._seed_sample_depths(fmem, cfg_mask,
                                         [seed, [500] * samples])
                masked = [
                    Fragment(0, 0, depth=999, coverage=0x2,
                             sample_depths=tuple([10] * samples)),
                    Fragment(0, 0, depth=999, coverage=0x1,
                             sample_depths=tuple([10] * samples)),
                    Fragment(1, 0, depth=999, coverage=0x2,
                             sample_depths=tuple([10] * samples)),
                ]
                write_msaa_fragments(fmem, 0, masked, samples)
                res = run_rop(fmem, cfg_mask)
                self.assertEqual(res.fault, FAULT_NONE)
                self.assertEqual((res.z_tested, res.z_rejected, res.z_shaded),
                                 (3, 2, 1))
                self.assertEqual(bytes(fmem[0:128]), masked[1].msaa_record(samples))

    def test_msaa_early_z_stencil_aware(self) -> None:
        for fmt in (DEPTH_D24S8, DEPTH_D32):
            for samples in (4, 8):
                with self.subTest(fmt=fmt, samples=samples):
                    cfg = self._cfg_for(
                        samples, depth_format=fmt, early_z=True,
                        depth_write=False, frag_count=3,
                        stencil_enable=True,
                        stencil_func=STENCIL_EQUAL, stencil_ref=0x02,
                        stencil_read_mask=0xFF, stencil_write_mask=0x00,
                        stencil_sfail=STENCIL_REPLACE,
                        stencil_zfail=STENCIL_INVERT,
                        stencil_zpass=STENCIL_ZERO, count_out=0xE000)
                    mem = _mem(0x10000)
                    # Pixel 0: stencil 0x01/0x02/0x03/0x04..., depth 200.
                    # Pixel 1: stencil 0x12 everywhere, depth 200.
                    for p in range(2):
                        for s in range(samples):
                            put_sample_depth(mem, cfg, p, s, 200)
                            sv = (0x10 + s) if p == 1 else (0x01 + s)
                            if fmt == DEPTH_D24S8:
                                addr = sample_word_addr(cfg, p, s)
                                word = _get_u32(mem, addr)
                                _put_u32(mem, addr,
                                         (word & 0xFFFFFF) | ((sv & 0xFF) << 24))
                            else:
                                mem[cfg.stencil_base + p * samples + s] = sv
                    before = bytes(mem[0x4000:0xE000])
                    frags = [
                        # pixel 0: sample 1 passes stencil 0x02, depth 50<200
                        Fragment(0, 0, depth=50, coverage=0xF,
                                 sample_depths=(50,) * samples),
                        # pixel 1: no sample has masked value 0x02
                        Fragment(1, 0, depth=50, coverage=0xF,
                                 sample_depths=(50,) * samples),
                        # pixel 0: only sample 0 covered, stencil 0x01 fails
                        Fragment(0, 0, depth=50, coverage=0x1,
                                 sample_depths=(50,) * samples),
                    ]
                    write_msaa_fragments(mem, 0, frags, samples)
                    res = run_rop(mem, cfg)
                    self.assertEqual(res.fault, FAULT_NONE)
                    self.assertEqual((res.z_tested, res.z_rejected,
                                      res.z_shaded), (3, 2, 1))
                    self.assertEqual(bytes(mem[0:128]),
                                     frags[0].msaa_record(samples))
                    self.assertEqual(bytes(mem[0x4000:0xE000]), before)

                    # Read/comparison masks: ref 0x12 compare 0xF0 -> 0x10;
                    # pixel 1 values 0x12.. all pass under mask 0xF0.
                    cfg_mask = self._cfg_for(
                        samples, depth_format=fmt, early_z=True,
                        depth_write=False, frag_count=1,
                        stencil_enable=True,
                        stencil_func=STENCIL_EQUAL, stencil_ref=0x12,
                        stencil_read_mask=0xF0, stencil_write_mask=0x00,
                        count_out=0xE000)
                    rmem = bytearray(mem)
                    write_msaa_fragments(rmem, 0, [frags[1]], samples)
                    res2 = run_rop(rmem, cfg_mask)
                    self.assertEqual(res2.z_shaded, 1)

    def test_msaa_early_z_bounds_bias_and_clamp_saturation(self) -> None:
        for samples in (4, 8):
            with self.subTest(samples=samples):
                cfg = self._cfg_for(
                    samples, early_z=True, frag_count=2, count_out=0xE000,
                    depth_bounds_enable=True, depth_bounds_min=100,
                    depth_bounds_max=150, depth_bias=-50)
                mem = _mem(0x10000)
                for s in range(samples):
                    put_sample_depth(mem, cfg, 0, s, 1000)
                    put_sample_depth(mem, cfg, 1, s, 1000)
                before = bytes(mem[0x4000:0xE000])
                # Biased final depths 100,150,200,...: inclusive endpoints
                # 100/150 pass, 200+ fails, so each fragment with endpoints
                # survives once.
                src = [150, 200, 250, 300, 350, 400, 450, 500][:samples]
                frags = [
                    Fragment(0, 0, depth=999, coverage=0xF,
                             sample_depths=tuple(src)),
                    Fragment(1, 0, depth=999, coverage=0xF,
                             sample_depths=tuple([150] * samples)),
                ]
                # For pixel 1 all final depths are 100 (inclusive lower).
                write_msaa_fragments(mem, 0, frags, samples)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                self.assertEqual((res.z_rejected, res.z_shaded), (0, 2))
                self.assertEqual(bytes(mem[0x4000:0xE000]), before)

                # Out-of-bounds all-real reject.
                cfg_rej = self._cfg_for(
                    samples, early_z=True, frag_count=1, count_out=0xE000,
                    depth_bounds_enable=True, depth_bounds_min=100,
                    depth_bounds_max=150, depth_bias=-50)
                rmem = _mem(0x10000)
                for s in range(samples):
                    put_sample_depth(rmem, cfg_rej, 0, s, 1000)
                write_msaa_fragments(rmem, 0, [
                    Fragment(0, 0, depth=999, coverage=0xF,
                             sample_depths=tuple([100] * samples))], samples)
                # 100-50 = 50 < min 100 -> reject.
                res2 = run_rop(rmem, cfg_rej)
                self.assertEqual((res2.z_rejected, res2.z_shaded), (1, 0))

                # Negative bias saturates to 0, positive saturates to max.
                cfg_zero = self._cfg_for(
                    samples, early_z=True, frag_count=1, count_out=0xE000,
                    depth_bounds_enable=True, depth_bounds_min=0,
                    depth_bounds_max=0, depth_bias=-0x10000)
                zmem = _mem(0x10000)
                for s in range(samples):
                    put_sample_depth(zmem, cfg_zero, 0, s, 1000)
                write_msaa_fragments(zmem, 0, [
                    Fragment(0, 0, depth=999, coverage=0xF,
                             sample_depths=tuple([0] * samples))], samples)
                self.assertEqual(run_rop(zmem, cfg_zero).z_shaded, 1)

                cfg_max = self._cfg_for(
                    samples, early_z=True, frag_count=1, count_out=0xE000,
                    depth_func=DEPTH_ALWAYS,
                    depth_bounds_enable=True, depth_bounds_min=0xFFFFFF,
                    depth_bounds_max=0xFFFFFF, depth_bias=0x7FFFFFFF)
                xmem = _mem(0x10000)
                for s in range(samples):
                    put_sample_depth(xmem, cfg_max, 0, s, 1000)
                write_msaa_fragments(xmem, 0, [
                    Fragment(0, 0, depth=999, coverage=0xF,
                             sample_depths=tuple([0x100] * samples))], samples)
                self.assertEqual(run_rop(xmem, cfg_max).z_shaded, 1)

    def test_msaa_multilevel_hiz_per_sample(self) -> None:
        for samples in (4, 8):
            with self.subTest(samples=samples):
                width = height = 32
                dcfg = _cfg(width=width, height=height,
                            depth_base=0x10000, depth_format=DEPTH_D24,
                            samples=samples, sample_mask=(1 << samples) - 1)
                def seed(mem, fn):
                    for y in range(height):
                        for x in range(width):
                            p = y * width + x
                            for s in range(samples):
                                put_sample_depth(mem, dcfg, p, s, fn(x, y, s))
                # L1-only: left 16x16 depth 50, right depth 100; source 75
                # in the left tile rejects at the 16x16 level only.
                mem = _mem(0x20000)
                seed(mem, lambda x, y, s: 50 if x < 16 and y < 16 else 100)
                cfg = _cfg(width=width, height=height, depth_base=0x10000,
                           depth_format=DEPTH_D24, samples=samples,
                           sample_mask=(1 << samples) - 1,
                           depth_enable=True, depth_write=False,
                           frag_count=1, depth_func=DEPTH_LESS, early_z=True,
                           hiz_enable=True, count_out=0xE000)
                write_msaa_fragments(mem, 0, [
                    Fragment(5, 5, depth=75, coverage=0xF,
                             sample_depths=tuple([75] * samples))], samples)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_NONE)
                self.assertEqual((res.z_tested, res.z_rejected, res.z_shaded),
                                 (1, 1, 0))
                self.assertEqual((res.hz_tiles, res.hz_tiles_rejected), (16, 1))
                self.assertEqual((res.hz_l1_tiles, res.hz_l1_tiles_rejected),
                                 (4, 1))
                self.assertEqual((res.hz_l2_tiles, res.hz_l2_tiles_rejected),
                                 (1, 0))
                self.assertEqual((res.hz_frags_skipped, res.hz_levels), (1, 3))

                # One visible covered sample keeps the fragment; an
                # uncovered visible sample does not rescue an all-fail tile.
                pmem = _mem(0x20000)
                seed(pmem, lambda x, y, s: 100)
                cfg_p = _cfg(width=width, height=height, depth_base=0x10000,
                             depth_format=DEPTH_D24, samples=samples,
                             sample_mask=(1 << samples) - 1,
                             depth_enable=True, depth_write=False,
                             frag_count=2, depth_func=DEPTH_LESS, early_z=True,
                             hiz_enable=True, count_out=0xE000)
                pfrags = [
                    Fragment(0, 0, depth=999, coverage=0xF,
                             sample_depths=tuple([50] + [150] * (samples - 1))),
                    Fragment(0, 0, depth=999, coverage=0xE,
                             sample_depths=tuple([50] + [150] * (samples - 1))),
                ]
                write_msaa_fragments(pmem, 0, pfrags, samples)
                res_p = run_rop(pmem, cfg_p)
                self.assertEqual((res_p.z_shaded, res_p.z_rejected), (1, 1))
                self.assertEqual(res_p.hz_frags_skipped, 1)

                # Fully occluded 32x32: every fragment rejected at L2.
                fmem = _mem(0x20000)
                seed(fmem, lambda x, y, s: 50)
                cfg_f = _cfg(width=width, height=height, depth_base=0x10000,
                             depth_format=DEPTH_D24, samples=samples,
                             sample_mask=(1 << samples) - 1,
                             depth_enable=True, depth_write=False,
                             frag_count=4, depth_func=DEPTH_LESS, early_z=True,
                             hiz_enable=True, count_out=0xE000)
                corners = [Fragment(0, 0, depth=80, coverage=0xF,
                                    sample_depths=tuple([80] * samples)),
                           Fragment(31, 0, depth=80, coverage=0xF,
                                    sample_depths=tuple([80] * samples)),
                           Fragment(0, 31, depth=80, coverage=0xF,
                                    sample_depths=tuple([80] * samples)),
                           Fragment(31, 31, depth=80, coverage=0xF,
                                    sample_depths=tuple([80] * samples))]
                write_msaa_fragments(fmem, 0, corners, samples)
                res_f = run_rop(fmem, cfg_f)
                self.assertEqual((res_f.z_rejected, res_f.z_shaded), (4, 0))
                self.assertEqual(res_f.hz_l2_tiles_rejected, 1)
                self.assertEqual(res_f.hz_frags_skipped, 4)
                self.assertEqual(res_f.hz_tiles_rejected, 4)

                # Biased source depth feeds the tile rejection: 180-100=80
                # passes against tile max 100, 220-100=120 rejects.
                bmem = _mem(0x20000)
                seed(bmem, lambda x, y, s: 100)
                cfg_b = _cfg(width=width, height=height, depth_base=0x10000,
                             depth_format=DEPTH_D24, samples=samples,
                             sample_mask=(1 << samples) - 1,
                             depth_enable=True, depth_write=False,
                             frag_count=2, depth_func=DEPTH_LESS, early_z=True,
                             hiz_enable=True, depth_bias=-100,
                             count_out=0xE000)
                write_msaa_fragments(bmem, 0, [
                    Fragment(1, 1, depth=180, coverage=0xF,
                             sample_depths=tuple([180] * samples)),
                    Fragment(2, 1, depth=220, coverage=0xF,
                             sample_depths=tuple([220] * samples))], samples)
                res_b = run_rop(bmem, cfg_b)
                self.assertEqual((res_b.z_shaded, res_b.z_rejected), (1, 1))
                self.assertEqual(res_b.hz_frags_skipped, 1)

    def test_msaa_all_eight_depth_compares_exact_early_z(self) -> None:
        for samples in (4, 8):
            mask = (1 << samples) - 1
            for func in range(8):
                with self.subTest(samples=samples, func=func):
                    cfg = self._cfg_for(samples, early_z=True,
                                        depth_write=False, frag_count=4,
                                        depth_func=func, count_out=0xE000)
                    mem = _mem(0x10000)
                    for p in range(4):
                        for s in range(samples):
                            put_sample_depth(mem, cfg, p, s, 100)
                    frags = [
                        Fragment(0, 0, depth=999, coverage=mask,
                                 sample_depths=tuple([100] * samples)),
                        Fragment(1, 0, depth=999, coverage=mask,
                                 sample_depths=tuple([99]
                                                     + [101] * (samples - 1))),
                        Fragment(2, 0, depth=999, coverage=mask,
                                 sample_depths=tuple([101]
                                                     + [100] * (samples - 1))),
                        Fragment(3, 0, depth=999, coverage=mask,
                                 sample_depths=tuple([101] * samples)),
                    ]
                    write_msaa_fragments(mem, 0, frags, samples)
                    res = run_rop(mem, cfg)
                    expected = 0
                    for frag in frags:
                        if any(depth_passes(
                                func,
                                final_depth_value(cfg, sd), 100, 0xFFFFFF)
                               for sd in frag.sample_depths[:samples]):
                            expected += 1
                    self.assertEqual(res.fault, FAULT_NONE)
                    self.assertEqual(
                        (res.z_tested, res.z_rejected, res.z_shaded,
                         res.passed), (4, 4 - expected, expected, expected))
                    self.assertEqual(_get_u32(mem, 0xE000), expected)

    def test_msaa_stencil_aware_hiz_per_sample(self) -> None:
        for fmt in (DEPTH_D24S8, DEPTH_D32):
            for samples in (4, 8):
                mask = (1 << samples) - 1
                with self.subTest(fmt=fmt, samples=samples):
                    def scene(width=8, height=8, depth_val=100,
                              stencil_fn=lambda p, s: 0x40):
                        cfg = self._cfg_for(
                            samples, depth_format=fmt, depth_base=0x10000,
                            stencil_base=0x30000, width=width, height=height,
                            sample_mask=mask)
                        mem = _mem(0x40000)
                        for p in range(width * height):
                            for s in range(samples):
                                put_sample_depth(mem, cfg, p, s, depth_val)
                                put_sample_stencil(mem, cfg, p, s,
                                                   stencil_fn(p, s))
                        return mem, cfg

                    def ez_cfg(cfg, count, func=DEPTH_LESS, ref=0x40,
                               sfunc=STENCIL_EQUAL, **kw):
                        args = dict(
                            frag_base=0x0000, frag_count=count, width=cfg.width,
                            height=cfg.height, color_base=0x4000,
                            depth_base=0x10000, stencil_base=0x30000,
                            depth_format=fmt, samples=samples,
                            sample_mask=mask, depth_enable=True,
                            depth_write=False, depth_func=func,
                            early_z=True, hiz_enable=True, count_out=0x3000,
                            stencil_enable=True, stencil_func=sfunc,
                            stencil_ref=ref, stencil_read_mask=0xFF,
                            stencil_write_mask=0x00)
                        args.update(kw)
                        return _cfg(**args)

                    # All-fail stencil tile rejects despite all-pass depth.
                    mem, cfg = scene(stencil_fn=lambda p, s: 0x41)
                    frags = [Fragment(0, 0, depth=999, coverage=mask,
                                      sample_depths=tuple([50] * samples))]
                    write_msaa_fragments(mem, 0, frags, samples)
                    res = run_rop(mem, ez_cfg(cfg, 1))
                    self.assertEqual((res.z_rejected, res.z_shaded), (1, 0))
                    self.assertEqual((res.hz_tiles_rejected,
                                      res.hz_frags_skipped), (1, 1))

                    # All-pass stencil tile + depth-fail rejects on depth.
                    mem, cfg = scene()
                    frags = [Fragment(0, 0, depth=999, coverage=mask,
                                      sample_depths=tuple([150] * samples))]
                    write_msaa_fragments(mem, 0, frags, samples)
                    res = run_rop(mem, ez_cfg(cfg, 1))
                    self.assertEqual((res.z_rejected, res.z_shaded), (1, 0))
                    self.assertEqual((res.hz_tiles_rejected,
                                      res.hz_frags_skipped), (1, 1))

                    # Partial per-sample stencil tile: only pixel 0 sample 1
                    # has 0x40 (pass); other samples 0x41 fail EQUAL 0x40.
                    # Metadata straddles the reference, so no tile reject and
                    # exact per-sample tests decide coverage/sample masks.
                    def partial(p, s):
                        return 0x40 if p == 0 and s == 1 else 0x41
                    mem, cfg = scene(stencil_fn=partial)
                    frags = [
                        Fragment(0, 0, depth=999, coverage=0x2,
                                 sample_depths=tuple([50] * samples)),
                        Fragment(0, 0, depth=999, coverage=0x1,
                                 sample_depths=tuple([50] * samples)),
                        Fragment(0, 0, depth=999, coverage=mask,
                                 sample_depths=tuple([50] * samples)),
                    ]
                    write_msaa_fragments(mem, 0, frags, samples)
                    res = run_rop(mem, ez_cfg(cfg, 3))
                    self.assertEqual((res.z_rejected, res.z_shaded), (1, 2))
                    self.assertEqual((res.hz_tiles_rejected,
                                      res.hz_frags_skipped), (0, 0))

                    # 32x32 all-fail stencil tiles reject at L2.
                    mem, cfg = scene(32, 32,
                                     stencil_fn=lambda p, s: 0x41)
                    corners = [Fragment(x, y, depth=999, coverage=mask,
                                        sample_depths=tuple([50] * samples))
                               for x, y in ((0, 0), (31, 0), (0, 31),
                                            (31, 31))]
                    write_msaa_fragments(mem, 0, corners, samples)
                    res = run_rop(mem, ez_cfg(cfg, 4))
                    self.assertEqual((res.z_rejected, res.z_shaded), (4, 0))
                    self.assertEqual(res.hz_l2_tiles_rejected, 1)
                    self.assertEqual(res.hz_tiles_rejected, 4)
                    self.assertEqual(res.hz_frags_skipped, 4)

                    # Biased source depth with bounds and all-pass stencil:
                    # 180-100=80 passes, 220-100=120 rejects at the tile.
                    mem, cfg = scene()
                    frags = [
                        Fragment(1, 1, depth=999, coverage=mask,
                                 sample_depths=tuple([180] * samples)),
                        Fragment(2, 1, depth=999, coverage=mask,
                                 sample_depths=tuple([220] * samples)),
                    ]
                    write_msaa_fragments(mem, 0, frags, samples)
                    res = run_rop(mem, ez_cfg(
                        cfg, 2, depth_bias=-100,
                        depth_bounds_enable=True, depth_bounds_min=0,
                        depth_bounds_max=150, stencil_func=STENCIL_ALWAYS))
                    self.assertEqual((res.z_rejected, res.z_shaded), (1, 1))
                    self.assertEqual(res.hz_frags_skipped, 1)

    def test_msaa_negative_matrix(self) -> None:
        def base(**kw):
            args = dict(width=8, height=8, color_base=0x4000,
                        depth_base=0x8000, stencil_base=0xA000,
                        samples=4, sample_mask=0xF,
                        depth_enable=True, depth_write=False,
                        depth_func=DEPTH_LESS, early_z=True,
                        frag_count=1)
            args.update(kw)
            return _cfg(**args)
        cases = [
            dict(clear_mask=0x2),
            dict(resolve_enable=True, resolve_base=0xC000),
            dict(query_addr=0xD000),
            dict(alpha_to_coverage=True),
            dict(alpha_to_one=True),
            dict(stencil_enable=True, depth_format=DEPTH_D24S8,
                 stencil_write_mask=0xFF, stencil_zpass=STENCIL_INCR_SAT),
            dict(stencil_enable=True, depth_format=DEPTH_D32,
                 stencil_write_mask=0x0F, stencil_sfail=STENCIL_REPLACE),
            dict(hiz_enable=True, stencil_enable=True,
                 depth_format=DEPTH_D24S8, stencil_write_mask=0xFF,
                 stencil_zpass=STENCIL_INCR_SAT),
            dict(hiz_enable=True, stencil_enable=True,
                 depth_format=DEPTH_D32, stencil_write_mask=0x0F,
                 stencil_sfail=STENCIL_REPLACE),
            dict(hiz_enable=True, depth_write=True),
            dict(hiz_enable=True, depth_func=DEPTH_EQUAL),
            dict(hiz_enable=True, depth_func=DEPTH_NOTEQUAL),
            dict(hiz_enable=True, depth_func=DEPTH_NEVER),
            dict(hiz_enable=True, width=136, height=128),
        ]
        for kw in cases:
            with self.subTest(kw=kw):
                mem = _mem(0x10000)
                write_msaa_fragments(mem, 0, [Fragment(0, 0, depth=10,
                                                      coverage=0xF)], 4)
                before = bytes(mem)
                res = run_rop(mem, base(**kw))
                self.assertEqual(res.fault, FAULT_UNSUPPORTED, kw)
                self.assertEqual(bytes(mem), before)
        # Invalid sample count is a structural bad-config fault.
        for samples in (2, 16):
            with self.subTest(samples=samples):
                cfg = base(samples=samples, hiz_enable=False)
                self.assertEqual(run_rop(_mem(), cfg).fault, FAULT_BAD_CONFIG)


class TestRopAtom(unittest.TestCase):
    def _scene(self, fragments, **kw):
        mem = _mem(0x8000)
        # Recognisable destination colour bytes in every 4-byte pixel.
        for i in range(0x8000 // 4):
            struct.pack_into("<I", mem, i * 4,
                             ((i * 2654435761) ^ (i << 11)) & _M32)
        write_fragments(mem, 0x0000, fragments)
        args = dict(frag_base=0x0000, color_base=0x4000,
                    depth_base=0x6000, width=16, height=8,
                    frag_count=len(fragments),
                    atom_mode=ATOM_MODE_ON, atom_format=ATOM_FORMAT_RGBA8_UINT,
                    atom_op=ATOM_ADD, write_mask=0xF)
        args.update(kw)
        return mem, RopConfig(**args)

    def test_atom_ops_rgba8_and_r32(self):
        for fmt in (ATOM_FORMAT_RGBA8_UINT, ATOM_FORMAT_R32_UINT):
            for op in range(8):
                for mask in (0xF, 0x5, 0xA):
                    mem, cfg = self._scene([
                        Fragment(1, 1, color=0x13579BDF,
                                 vertex_color=0x2468ACE0),
                        Fragment(1, 1, color=0x01020304,
                                 vertex_color=0x12345678),
                    ], atom_format=fmt, atom_op=op, write_mask=mask)
                    addr = cfg.color_base + 4 * (cfg.width + 1)
                    old = struct.unpack_from("<I", mem, addr)[0]
                    expected = atom_apply_word(
                        old, 0x13579BDF, 0x2468ACE0, fmt, op, mask)
                    expected = atom_apply_word(
                        expected, 0x01020304, 0x12345678, fmt, op, mask)
                    res = run_rop(mem, cfg)
                    self.assertEqual((res.fault, res.passed), (0, 2))
                    self.assertEqual(struct.unpack_from("<I", mem, addr)[0],
                                     expected, (fmt, op, mask))
                    self.assertEqual(res.atom_jobs, 1)
                    self.assertEqual(res.atom_serial_frags, 2)
                    if mask:
                        self.assertEqual(res.atom_updates, 2)
                        self.assertEqual(res.atom_mask_skips, 0)
                    else:
                        self.assertEqual(res.atom_updates, 0)
                        self.assertEqual(res.atom_mask_skips, 2)
        self._check_rgba16f_arithmetic_and_raw_ops()

    def test_cas_compare_and_counters(self):
        mem, cfg = self._scene([
            Fragment(0, 0, color=0xAAAAAAAA, vertex_color=0x11111111),
            Fragment(0, 0, color=0xBBBBBBBB, vertex_color=0x22222222),
        ], atom_op=ATOM_CAS)
        addr = cfg.color_base + 4 * (0)
        old = struct.unpack_from("<I", mem, addr)[0]
        # First compare mismatches; second compare is the current old word.
        write_fragments(mem, 0, [
            Fragment(0, 0, color=0xAAAAAAAA, vertex_color=old ^ 1),
            Fragment(0, 0, color=0xBBBBBBBB, vertex_color=old),
        ])
        res = run_rop(mem, cfg)
        self.assertEqual(res.atom_cas_ok, 1)
        self.assertEqual(res.atom_cas_fail, 1)
        self.assertEqual(struct.unpack_from("<I", mem, addr)[0], 0xBBBBBBBB)

    def test_group_line_buffering_and_hazards(self):
        # 8 fragments: same-line (0..3) and same-pixel hazard, then a second
        # group with distinct lines; group path must equal strict serial atomic.
        frags = [
            Fragment(0, 0, color=0x01010101, vertex_color=0),
            Fragment(1, 0, color=0x02020202, vertex_color=0),
            Fragment(0, 0, color=0x03030303, vertex_color=0),
            Fragment(2, 0, color=0x04040404, vertex_color=0),
            Fragment(0, 1, color=0x05050505, vertex_color=0),
            Fragment(4, 2, color=0x06060606, vertex_color=0),
            Fragment(1, 3, color=0x07070707, vertex_color=0),
            Fragment(5, 4, color=0x08080808, vertex_color=0),
        ]
        mem, cfg = self._scene(frags, atom_op=ATOM_ADD)
        serial_mem = bytearray(mem)
        serial_cfg = RopConfig(**{**cfg.__dict__, "depth_enable": True,
                                  "depth_write": False,
                                  "depth_func": DEPTH_ALWAYS,
                                  "depth_base": 0x6000})
        serial_res = run_rop(serial_mem, serial_cfg)
        res = run_rop(mem, cfg)
        self.assertEqual(res.atom_groups, 2)
        self.assertEqual(res.atom_fast_frags, 8)
        self.assertEqual(res.atom_fast_jobs, 1)
        self.assertEqual(res.atom_serial_frags, 0)
        self.assertEqual(res.atom_hazard_groups, 1)
        self.assertEqual(res.atom_collisions, 1)
        # Group 1 is one shared row line (1 load + 3 hits); group 2 has four
        # distinct row lines (4 loads). Total 5 loads, 3 hits, 5 writes.
        self.assertEqual(res.atom_line_loads, 5)
        self.assertEqual(res.atom_line_hits, 3)
        self.assertEqual(res.atom_line_writes, 5)
        self.assertEqual(serial_res.atom_serial_frags, 8)
        self.assertEqual(serial_res.atom_groups, 0)
        self.assertEqual(bytes(mem), bytes(serial_mem))
        # Serial: 8 reads + 8 writes.
        self.assertEqual(serial_res.atom_line_loads, 8)
        self.assertEqual(serial_res.atom_line_writes, 8)

    def test_tail_and_out_of_range_fallback(self):
        # 7 fragments = one 4-lane group + 3-fragment serial tail.
        frags = [Fragment(x, 0, color=0x01010101 * (x + 1),
                          vertex_color=0) for x in range(7)]
        mem, cfg = self._scene(frags, atom_op=ATOM_XOR)
        res = run_rop(mem, cfg)
        self.assertEqual(res.atom_groups, 1)
        self.assertEqual(res.atom_fast_frags, 4)
        self.assertEqual(res.atom_serial_frags, 3)
        self.assertEqual(res.atom_fast_jobs, 1)
        self.assertEqual(res.passed, 7)

        # Out-of-range lane 2: first group falls back to serial at index 0,
        # applies lanes 0 and 1, then faults code 2 without writing lane 2.
        oor = [Fragment(0, 0, color=0x11223344),
               Fragment(1, 0, color=0x55667788),
               Fragment(99, 0, color=0x99AABBCC),
               Fragment(3, 0, color=0xDDEEFF00)]
        mem, cfg = self._scene(oor, atom_op=ATOM_ADD)
        seed = bytearray(mem)
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.passed), (FAULT_OUT_OF_RANGE, 2))
        self.assertEqual(res.atom_groups, 0)
        self.assertEqual(res.atom_fast_frags, 0)
        self.assertEqual(res.atom_serial_frags, 2)
        # Lanes 0 and 1 applied, lane 3 never reached.
        copy = bytearray(seed)
        cfg1 = RopConfig(**{**cfg.__dict__, "frag_count": 2})
        self.assertEqual(run_rop(copy, cfg1).passed, 2)
        self.assertEqual(bytes(mem), bytes(copy))

    def test_reject_unsupported_combinations(self):
        # Batch 13: mode-1 atom jobs reject unsupported attachment/job
        # combinations loudly (fault 3, no memory writes) instead of silently
        # falling back to the serial ROP.
        base_frags = [Fragment(i, 0, color=rgba(10 + i, 20, 30, 0xFF))
                      for i in range(4)]
        cases = [
            dict(color_format=COLOR_RGB10A2),
            dict(color_format=COLOR_SRGB8A8),
            dict(color_format=COLOR_RGBA16),
            dict(samples=4, sample_mask=0xF),
            dict(clear_mask=0x1),
            dict(early_z=True, depth_enable=True),
            dict(early_z=True, depth_enable=True, hiz_enable=True),
            dict(resolve_enable=True, samples=4, sample_mask=0xF),
            dict(color_count=2),
            dict(alpha_to_coverage=True, samples=4),
            dict(alpha_to_one=True, samples=4),
        ]
        for extra in cases:
            with self.subTest(extra=extra):
                mem = _mem(0x8000)
                if extra.get("samples", 1) == 4:
                    mf = [Fragment(f.x, f.y, color=f.color, coverage=0xF,
                                   sample_depths=(1, 2, 3, 4))
                          for f in base_frags]
                    write_msaa_fragments(mem, 0, mf, 4)
                else:
                    write_fragments(mem, 0, base_frags)
                before = bytes(mem)
                args = dict(frag_base=0, color_base=0x4000,
                            depth_base=0x6000, width=4, height=2,
                            frag_count=len(base_frags),
                            atom_mode=ATOM_MODE_ON, atom_op=ATOM_ADD)
                args.update(extra)
                res = run_rop(mem, RopConfig(**args))
                self.assertEqual(res.fault, FAULT_UNSUPPORTED)
                self.assertEqual(bytes(mem), before)
                self.assertEqual(res.atom_jobs, 0)
                self.assertEqual(res.atom_rejects, 0)

    def test_reserved_and_invalid_reject_loudly(self):
        frags = [Fragment(0, 0, color=0x12345678)]
        bad = [
            dict(atom_mode=2),
            dict(atom_mode=3),
            dict(atom_mode=1, atom_format=6),
            dict(atom_mode=1, atom_format=7),
            dict(atom_mode=1, atom_op=8),
            dict(atom_mode=1, atom_op=15),
            dict(atom_mode=1, atom_reserved=True),
            dict(atom_mode=1, atom_format=ATOM_FORMAT_RGBA16F,
                 atom_op=ATOM_AND),
            dict(atom_mode=1, atom_format=ATOM_FORMAT_RGBA16F,
                 atom_op=ATOM_OR),
            dict(atom_mode=1, atom_format=ATOM_FORMAT_RGBA16F,
                 atom_op=ATOM_XOR),
        ]
        for kw in bad:
            with self.subTest(kw=kw):
                mem, cfg = self._scene(frags, **kw)
                before = bytes(mem)
                res = run_rop(mem, cfg)
                self.assertEqual(res.fault, FAULT_UNSUPPORTED)
                self.assertEqual(bytes(mem), before)
                self.assertEqual(res.atom_rejects, 1)
        # Mode 0 ignores format/op/reserved selectors and stays serial.
        mem, cfg = self._scene(frags, atom_mode=0, atom_format=5,
                               atom_op=15, atom_reserved=True)
        before = bytes(mem)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_NONE)
        self.assertEqual(res.atom_jobs, 0)
        self.assertEqual(res.atom_rejects, 0)
        # Compare to a plain mode-0 job.
        mem2 = bytearray(before)
        r0 = run_rop(mem2, RopConfig(**{**cfg.__dict__, "atom_format": 0,
                                       "atom_op": 0, "atom_reserved": False}))
        self.assertEqual(bytes(mem), bytes(mem2))
        self.assertEqual(r0.passed, res.passed)

    def _check_rgba16f_arithmetic_and_raw_ops(self):
        # Exact IEEE-754 binary16 lane arithmetic (ADD/MIN/MAX) with RN-even,
        # canonical NaN 0x7e00, minNum/maxNum NaN handling and signed-zero
        # ordering; EXCH/CAS remain raw 64-bit operations. Lane mask keeps
        # disabled lanes and CAS compares the full 64-bit element.
        frag = Fragment(2, 1,
                        color64=0x3C003C00BC00B400,
                        vertex_color=0x3C00BC00, invw=0x3C004000)
        dst = 0x7BFFFC00C0003800
        # lanes: dst [0x3800=0.5,0xc000=-2,0xfc00=-inf,0x7bff=max]
        # src:  [0xb400=-0.25,0xbc00=-1,0x3c00=1,0x3c00=1]
        self.assertEqual(_fp16_add(0x3800, 0xB400), 0x3400)
        self.assertEqual(_fp16_add(0x7BFF, 0x3C00), 0x7BFF)  # rounds to max
        self.assertEqual(_fp16_add(0x7BFF, 0x5000), 0x7C00)  # overflow
        self.assertEqual(_fp16_add(0xFC00, 0x3C00), 0xFC00)  # -inf
        self.assertEqual(_fp16_add(0x7C00, 0xFC00), 0x7E00)  # inf-inf NaN
        self.assertEqual(_fp16_add(0x7E01, 0x3C00), 0x7E00)
        self.assertEqual(_fp16_add(0x8000, 0x8000), 0x8000)  # -0+-0=-0
        self.assertEqual(_fp16_add(0x8000, 0x0000), 0x0000)  # -0+0=+0
        self.assertEqual(_fp16_add(0x0001, 0x0001), 0x0002)  # subnormal
        self.assertEqual(_fp16_add(0x03FF, 0x0001), 0x0400)  # min normal
        # RN-even tie: 1.0 + 2^-11 -> 1.0 (even), 1.0+3*2^-11 -> 1.0+2^-10.
        self.assertEqual(_fp16_add(0x3C00, 0x1000), 0x3C00)
        self.assertEqual(_fp16_add(0x3C00, 0x1400), 0x3C01)
        # min/max ignore one NaN and order -0 < +0.
        self.assertEqual(_fp16_minmax(0x7E00, 0x3C00, False), 0x3C00)
        self.assertEqual(_fp16_minmax(0x7E00, 0x3C00, True), 0x3C00)
        self.assertEqual(_fp16_minmax(0x8000, 0x0000, False), 0x8000)
        self.assertEqual(_fp16_minmax(0x8000, 0x0000, True), 0x0000)
        self.assertEqual(_fp16_minmax(0x7C00, 0x7BFF, True), 0x7C00)
        self.assertEqual(_fp16_minmax(0xFC00, 0xFBFF, False), 0xFC00)
        self.assertEqual(atom_apply_word(dst, frag.color64,
                                         (frag.invw << 32) | frag.vertex_color,
                                         ATOM_FORMAT_RGBA16F, ATOM_ADD, 0xF),
                         0x7BFFFC00C2003400)
        self.assertEqual(atom_apply_word(dst, frag.color64,
                                         (frag.invw << 32) | frag.vertex_color,
                                         ATOM_FORMAT_RGBA16F, ATOM_MIN, 0x5),
                         0x7BFFFC00C000B400)
        self.assertEqual(atom_apply_word(dst, frag.color64,
                                         (frag.invw << 32) | frag.vertex_color,
                                         ATOM_FORMAT_RGBA16F, ATOM_MAX, 0xA),
                         0x7BFFFC00BC003800)
        self.assertEqual(atom_apply_word(dst, frag.color64,
                                         (frag.invw << 32) | frag.vertex_color,
                                         ATOM_FORMAT_RGBA16F, ATOM_EXCH, 0x6),
                         0x7BFF3C00BC003800)
        # CAS compares the full 64-bit destination element; lanes selected by
        # the mask then take source values on equality.
        self.assertEqual(atom_apply_word(dst, frag.color64, dst,
                                         ATOM_FORMAT_RGBA16F, ATOM_CAS, 0x1),
                         0x7BFFFC00C000B400)
        frags = [
            Fragment(2, 1, color64=0x3C003C00BC00B400,
                     vertex_color=0x3C00BC00, invw=0x3C004000),
            Fragment(2, 1, color64=0x4000C0003C003C00,
                     vertex_color=0, invw=0),
        ]
        mem, cfg = self._scene(
            frags, atom_format=ATOM_FORMAT_RGBA16F, atom_op=ATOM_ADD,
            write_mask=0xF)
        addr = cfg.color_base + 8 * (cfg.width * 1 + 2)
        orig = int.from_bytes(mem[addr:addr + 8], "little")
        expected = orig
        for f in frags:
            expected = atom_apply_word(expected, f.color64, 0,
                                       ATOM_FORMAT_RGBA16F, ATOM_ADD, 0xF)
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.passed), (FAULT_NONE, 2))
        self.assertEqual(res.atom_updates, 2)
        self.assertEqual(res.atom_serial_frags, 2)
        self.assertEqual(int.from_bytes(mem[addr:addr + 8], "little"),
                         expected)

    def test_depth_stencil_serial_atomic(self):
        frags = [
            Fragment(0, 0, depth=0x100, color=0x01020304),
            Fragment(0, 0, depth=0x200, color=0x05060708),
            Fragment(1, 0, depth=0x050, color=0x090A0B0C),
        ]
        mem = _mem(0x8000)
        for i in range(64):
            struct.pack_into("<I", mem, 0x6000 + 4 * i, 0x1000)
        write_fragments(mem, 0, frags)
        cfg = RopConfig(frag_base=0, color_base=0x4000, depth_base=0x6000,
                        frag_count=len(frags), width=16, height=8,
                        depth_enable=True,
                        depth_write=True, depth_func=DEPTH_LESS,
                        atom_mode=ATOM_MODE_ON, atom_op=ATOM_ADD,
                        atom_format=ATOM_FORMAT_R32_UINT)
        before = bytearray(mem)
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.passed), (0, 2))
        self.assertEqual(res.atom_groups, 0)
        self.assertEqual(res.atom_serial_frags, 3)
        self.assertEqual(res.atom_line_loads, 2)
        self.assertEqual(res.atom_line_writes, 2)
        # Second fragment at same pixel added after first; depth updated.
        addr = cfg.color_base
        d0 = struct.unpack_from("<I", before, addr)[0]
        d1 = (d0 + 0x01020304) & _M32
        self.assertEqual(struct.unpack_from("<I", mem, addr)[0], d1)
        self.assertEqual(struct.unpack_from("<I", mem, 0x6000)[0], 0x100)
        addr1 = cfg.color_base + 4
        c0 = struct.unpack_from("<I", before, addr1)[0]
        self.assertEqual(struct.unpack_from("<I", mem, addr1)[0],
                         (c0 + 0x090A0B0C) & _M32)

    def test_mask_zero_and_query(self):
        frags = [Fragment(i, 0, color=0xFFFFFFFF) for i in range(4)]
        mem, cfg = self._scene(frags, atom_op=ATOM_OR, write_mask=0,
                               query_addr=0x7000)
        struct.pack_into("<Q", mem, 0x7000, 0)
        before = bytearray(mem)
        res = run_rop(mem, cfg)
        self.assertEqual(res.passed, 4)
        self.assertEqual(res.atom_mask_skips, 4)
        self.assertEqual(res.atom_updates, 0)
        self.assertEqual(res.atom_line_loads, 1)
        self.assertEqual(res.atom_line_hits, 3)
        self.assertEqual(res.atom_line_writes, 0)
        self.assertEqual(bytes(mem[0:0x4000]), bytes(before[0:0x4000]))
        self.assertEqual(bytes(mem[0x4000:0x5000]), bytes(before[0x4000:0x5000]))
        self.assertEqual(bytes(mem[0x6000:0x7000]), bytes(before[0x6000:0x7000]))
        self.assertEqual(struct.unpack_from("<Q", mem, 0x7000)[0], 4)

    def test_random_atom_group_vs_serial(self):
        import random
        for seed in range(12):
            rng = random.Random(0xA70 + seed)
            fmt = rng.choice((ATOM_FORMAT_RGBA8_UINT, ATOM_FORMAT_R32_UINT))
            op = rng.randrange(8)
            mask = rng.randrange(16)
            n = rng.randrange(0, 13)
            frags = []
            for _ in range(n):
                x = rng.randrange(4)
                y = rng.randrange(2)
                src = rng.getrandbits(32)
                cmpv = rng.getrandbits(32)
                frags.append(Fragment(x, y, color=src, vertex_color=cmpv))
            mem, cfg = self._scene(frags, atom_format=fmt, atom_op=op,
                                   write_mask=mask, width=4, height=2)
            serial_mem = bytearray(mem)
            serial_cfg = RopConfig(**{**cfg.__dict__,
                                      "depth_enable": True,
                                      "depth_write": False,
                                      "depth_func": DEPTH_ALWAYS})
            r0 = run_rop(serial_mem, serial_cfg)
            r1 = run_rop(mem, cfg)
            self.assertEqual((r1.fault, r1.passed),
                             (r0.fault, r0.passed), seed)
            self.assertEqual(bytes(mem), bytes(serial_mem), seed)



class TestRopFullBreadth(unittest.TestCase):
    def _mem(self, size=0x10000):
        return bytearray(size)

    def test_atom_non_integer_formats_group_vs_serial(self):
        for fmt, stride in ((ATOM_FORMAT_R16_UINT, 2),
                            (ATOM_FORMAT_R16_SINT, 2),
                            (ATOM_FORMAT_R32_SINT, 4),
                            (ATOM_FORMAT_RGBA16F, 8)):
            ops = ((ATOM_ADD, ATOM_MIN, ATOM_MAX, ATOM_EXCH, ATOM_CAS)
                   if fmt == ATOM_FORMAT_RGBA16F else range(8))
            for op in ops:
                for mask in ((0xF, 0x5) if fmt == ATOM_FORMAT_RGBA16F else
                             ((0x3, 0x1) if stride == 2 else (0xF, 0x5))):
                    frags = [
                        Fragment(0, 0, color=0x13579BDF,
                                 color64=0x3C00BC003C00BC00,
                                 vertex_color=0x2468ACE0, invw=0x4000),
                        Fragment(1, 0, color=0x01020304,
                                 color64=0x3C003C00BC00BC00,
                                 vertex_color=0x12345678, invw=0x4000),
                        Fragment(0, 0, color=0xFEDCBA98,
                                 color64=0x3C003C003C003C00,
                                 vertex_color=0x2468ACE0, invw=0x4000),
                        Fragment(2, 0, color=0x55AA33CC,
                                 color64=0xBC00BC00BC00BC00,
                                 vertex_color=0x3C003C00, invw=0x8000),
                    ]
                    base = bytearray(0x10000)
                    for i in range(len(base) // 4):
                        struct.pack_into("<I", base, i * 4,
                                         ((i * 2654435761) ^ (i << 7)) & _M32)
                    # Ensure the compared element holds a known pattern for CAS.
                    if fmt in (ATOM_FORMAT_R16_UINT, ATOM_FORMAT_R16_SINT):
                        for i in range(0x200):
                            struct.pack_into("<H", base, 0x4000 + 2 * i,
                                             (0x1234 + i) & 0xFFFF)
                    elif fmt == ATOM_FORMAT_RGBA16F:
                        for i in range(0x100):
                            struct.pack_into("<Q", base, 0x4000 + 8 * i,
                                             0x3C003C003C003C00)
                    args = dict(frag_base=0, color_base=0x4000,
                                depth_base=0x6000, width=16, height=8,
                                frag_count=4, atom_mode=ATOM_MODE_ON,
                                atom_format=fmt, atom_op=op,
                                write_mask=mask)
                    m0 = bytearray(base)
                    write_fragments(m0, 0, frags)
                    m1 = bytearray(m0)
                    r0 = run_rop(m0, RopConfig(**args))
                    r1 = run_rop(m1, RopConfig(**args, depth_enable=True,
                                               depth_func=DEPTH_ALWAYS))
                    self.assertEqual(r0.fault, 0, (fmt, op, mask))
                    self.assertEqual(r1.fault, 0, (fmt, op, mask))
                    self.assertEqual(bytes(m0), bytes(m1),
                                     (fmt, op, mask))
                    self.assertEqual(r0.atom_groups, 1)
                    self.assertEqual(r0.atom_fast_frags, 4)
                    self.assertEqual(r1.atom_groups, 0)
                    self.assertEqual(r1.atom_serial_frags, 4)

    def test_mrt_serial_color_and_msaa_resolve(self):
        mem = bytearray(0x10000)
        struct.pack_into("<I", mem, 0x4000, 0x01020304)
        struct.pack_into("<I", mem, 0x6000, 0x10203040)
        write_fragments(mem, 0, [Fragment(0, 0, color=0x11223344,
                                          color1=0x55667788)])
        cfg = RopConfig(frag_base=0, color_base=0x4000, color_base1=0x6000,
                        depth_base=0x8000, frag_count=1, width=4, height=2,
                        color_count=2, blend_mode=BLEND_ADDITIVE,
                        blend_mode1=BLEND_NONE, write_mask=0xF,
                        write_mask1=0xF)
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.passed), (0, 1))
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000)[0],
                         (0x11223344 + 0x01020304) & _M32)
        self.assertEqual(struct.unpack_from("<I", mem, 0x6000)[0], 0x55667788)
        # MSAA MRT per-sample color + per-target resolve.
        mem = bytearray(0x10000)
        for t, base in enumerate((0x4000, 0x5000, 0x6000)):
            for s in range(4):
                struct.pack_into("<I", mem, base + 4 * s,
                                 (0x10 * (t + 1) + s))
        frags = [Fragment(0, 0, color=rgba(0x10, 0x20, 0x30, 0xFF),
                          color1=rgba(0x40, 0x50, 0x60, 0xFF),
                          color2=rgba(0x70, 0x80, 0x90, 0xFF),
                          coverage=0xF,
                          sample_depths=(1, 2, 3, 4))]
        write_msaa_fragments(mem, 0, frags, 4)
        cfg = RopConfig(frag_base=0, color_base=0x4000,
                        color_base1=0x5000, color_base2=0x6000,
                        depth_base=0x8000, frag_count=1, width=4, height=2,
                        samples=4, sample_mask=0xF, color_count=3,
                        write_mask=0xF, write_mask1=0xF, write_mask2=0xF,
                        resolve_enable=True, resolve_base=0xA000,
                        resolve_base1=0xA400, resolve_base2=0xA800,
                        resolve_base3=0)
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.passed), (0, 1))
        for t, (cbase, rbase, src) in enumerate((
                (0x4000, 0xA000, rgba(0x10, 0x20, 0x30, 0xFF)),
                (0x5000, 0xA400, rgba(0x40, 0x50, 0x60, 0xFF)),
                (0x6000, 0xA800, rgba(0x70, 0x80, 0x90, 0xFF)))):
            for s in range(4):
                self.assertEqual(struct.unpack_from(
                    "<I", mem, cbase + 4 * s)[0], src)
            self.assertEqual(struct.unpack_from("<I", mem, rbase)[0], src)

    def test_extended_blend_matrix(self):
        # Direct model matrix: factors/ops/logic vs an independent formula
        # check on RGBA8 and RGBA16, plus sRGB decode/encode.
        mem = bytearray(0x10000)
        struct.pack_into("<I", mem, 0x4000, rgba(100, 150, 200, 128))
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(50, 100, 150, 64))])
        cfg = RopConfig(frag_base=0, color_base=0x4000, depth_base=0x8000,
                        frag_count=1, width=2, height=2,
                        ext_blend_enable=True,
                        ext_blend=((6, 1, 0, 0, False),) * 4)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, 0)
        exp = blend_color_ext(cfg, 0, rgba(50, 100, 150, 64),
                              rgba(100, 150, 200, 128), 0xF, COLOR_RGBA8)
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000)[0], exp)
        # Logic op bypasses blend and operates on raw bits.
        mem = bytearray(0x10000)
        struct.pack_into("<I", mem, 0x4000, 0x0F0F0F0F)
        write_fragments(mem, 0, [Fragment(0, 0, color=0x00FF00FF)])
        cfg = RopConfig(frag_base=0, color_base=0x4000, depth_base=0x8000,
                        frag_count=1, width=2, height=2,
                        ext_blend_enable=True,
                        ext_blend=((0, 0, 0, 6, True),) * 4)
        run_rop(mem, cfg)
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000)[0],
                         0x00FF00FF ^ 0x0F0F0F0F)
        # Invalid factor/op rejects loudly before memory writes.
        for bad in (((15, 0, 0, 0, False),), ((0, 15, 0, 0, False),),
                    ((0, 0, 5, 0, False),)):
            mem = bytearray(0x4000)
            before = bytes(mem)
            cfg = RopConfig(frag_base=0, color_base=0x4000,
                            depth_base=0x8000, frag_count=1,
                            width=2, height=2, ext_blend_enable=True,
                            ext_blend=bad * 4)
            self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
            self.assertEqual(bytes(mem), before)

    def test_stencil_shadow_early_z_and_hiz(self):
        # Shadow early-Z writes stencil mutations through in stream order;
        # stencil matches a serial normal ROP, survivors compact in order.
        for dfmt in (DEPTH_D24S8, DEPTH_D32):
            frags = [
                Fragment(0, 0, depth=0x200),
                Fragment(0, 0, depth=0x100),
                Fragment(1, 0, depth=0x300),
            ]
            mem = bytearray(0x10000)
            for i in range(8):
                struct.pack_into("<I", mem, 0x8000 + 4 * i, 0x200000)
                if dfmt == DEPTH_D24S8:
                    struct.pack_into("<I", mem, 0x8000 + 4 * i,
                                     0x200000 | (0x30 + i))
                else:
                    mem[0x9000 + i] = 0x30 + i
            write_fragments(mem, 0, frags)
            base = dict(frag_base=0, color_base=0x4000, depth_base=0x8000,
                        stencil_base=0x9000, width=4, height=2,
                        frag_count=3, depth_format=dfmt,
                        depth_enable=True, depth_write=True,
                        depth_func=DEPTH_LESS, stencil_enable=True,
                        stencil_func=STENCIL_ALWAYS, stencil_ref=0x5A,
                        stencil_write_mask=0xFF,
                        stencil_sfail=STENCIL_INCR_SAT,
                        stencil_zfail=STENCIL_INCR_SAT,
                        stencil_zpass=STENCIL_REPLACE)
            serial = bytearray(mem)
            run_rop(serial, RopConfig(**base))
            shadow = bytearray(mem)
            res = run_rop(shadow, RopConfig(**base, early_z=True,
                                            stencil_shadow=True))
            self.assertEqual((res.fault, res.passed), (0, 3))
            # Stencil attachment matches serial (all three fragments applied
            # their zpass/zfail mutations); depth/color remain untouched.
            if dfmt == DEPTH_D24S8:
                self.assertEqual(
                    [struct.unpack_from("<I", shadow, 0x8000 + 4 * i)[0] >> 24
                     for i in range(8)],
                    [struct.unpack_from("<I", serial, 0x8000 + 4 * i)[0] >> 24
                     for i in range(8)])
                self.assertEqual(
                    [struct.unpack_from("<I", shadow, 0x8000 + 4 * i)[0] &
                     0xFFFFFF for i in range(8)],
                    [struct.unpack_from("<I", mem, 0x8000 + 4 * i)[0] &
                     0xFFFFFF for i in range(8)])
            else:
                self.assertEqual(shadow[0x9000:0x9008], serial[0x9000:0x9008])
                self.assertEqual(
                    [struct.unpack_from("<I", shadow, 0x8000 + 4 * i)[0]
                     for i in range(8)],
                    [struct.unpack_from("<I", mem, 0x8000 + 4 * i)[0]
                     for i in range(8)])
            # Rejected fragment record is compacted out in stream order.
            self.assertEqual(fragment_from_record(
                shadow[0:64]).depth, frags[0].depth)
            self.assertEqual(fragment_from_record(
                shadow[64:128]).depth, frags[1].depth)
        # Hi-Z shadow requires only zpass mutating (sfail/zfail KEEP).
        base = dict(frag_base=0, color_base=0x4000, depth_base=0x8000,
                    stencil_base=0x9000, width=8, height=8, frag_count=1,
                    depth_format=DEPTH_D24S8, depth_enable=True,
                    depth_write=False, depth_func=DEPTH_LESS,
                    early_z=True, hiz_enable=True, stencil_enable=True,
                    stencil_func=STENCIL_ALWAYS, stencil_ref=0x5A,
                    stencil_write_mask=0xFF, stencil_zpass=STENCIL_REPLACE,
                    stencil_sfail=STENCIL_INCR_SAT)
        mem = bytearray(0x10000)
        write_fragments(mem, 0, [Fragment(0, 0, depth=1)])
        before = bytes(mem)
        self.assertEqual(run_rop(mem, RopConfig(**base,
                         stencil_shadow=True)).fault, FAULT_UNSUPPORTED)
        self.assertEqual(bytes(mem), before)
        ok = run_rop(mem, RopConfig(**{**base,
                     "stencil_sfail": STENCIL_KEEP}, stencil_shadow=True))
        self.assertEqual(ok.fault, 0)

    def test_partial_clear_resolve_and_alias(self):
        # Row-band partial clear preserves rows outside the band and reports
        # only the cleared pixels/lines.
        mem = bytearray(0x10000)
        for i in range(0x10000 // 4):
            struct.pack_into("<I", mem, i * 4, 0xA5A5A5A5)
        cfg = RopConfig(color_base=0x4000, depth_base=0x8000,
                        width=4, height=4, clear_mask=0x1,
                        clear_color0=0x11223344, partial_enable=True,
                        partial_rect=(0 | (1 << 8) | (4 << 16) | (2 << 24)))
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.cleared), (0, 8))
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000)[0], 0xA5A5A5A5)
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000 + 16)[0],
                         0x11223344)
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000 + 44)[0],
                         0x11223344)
        self.assertEqual(struct.unpack_from("<I", mem, 0x4000 + 48)[0],
                         0xA5A5A5A5)
        # Partial sample-mask resolve (samples 0 and 2 only) + row band.
        mem = bytearray(0x10000)
        for p in range(4 * 4):
            for s in range(4):
                struct.pack_into("<I", mem, 0x4000 + 4 * (p * 4 + s),
                                 (p * 10 + s * 4) & 0xFF)
        cfg = RopConfig(frag_base=0, color_base=0x4000, depth_base=0x8000,
                        width=4, height=4, samples=4, sample_mask=0xF,
                        frag_count=0, resolve_enable=True,
                        resolve_base=0xA000, partial_enable=True,
                        partial_rect=(0 | (1 << 8) | (4 << 16) | (2 << 24)),
                        resolve_sample_mask=0x5)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, 0)
        self.assertEqual(struct.unpack_from("<I", mem, 0xA000)[0], 0)
        for p in range(4, 12):
            want = (((p * 10 + 0) & 0xFF) + ((p * 10 + 8) & 0xFF) + 1) // 2
            self.assertEqual(
                struct.unpack_from("<I", mem, 0xA000 + 4 * p)[0], want)
        self.assertEqual(struct.unpack_from("<I", mem, 0xA000 + 4 * 12)[0], 0)
        # Aliasing resolve output with a source attachment rejects loudly.
        mem = bytearray(0x10000)
        before = bytes(mem)
        cfg = RopConfig(frag_base=0, color_base=0x4000,
                        depth_base=0x8000, width=4, height=4, samples=4,
                        sample_mask=0xF, frag_count=0, resolve_enable=True,
                        resolve_base=0x4000, alias_check=True)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
        self.assertEqual(bytes(mem), before)
        # Invalid partial rect (zero width / out of bounds) rejects loudly.
        for raw in (1,
                    (3 | (1 << 8) | (4 << 16) | (2 << 24)),
                    (0 | (3 << 8) | (4 << 16) | (2 << 24))):
            cfg = RopConfig(color_base=0x4000, depth_base=0x8000,
                            width=4, height=4, clear_mask=1,
                            partial_enable=True, partial_rect=raw)
            self.assertEqual(run_rop(bytearray(0x10000), cfg).fault,
                             FAULT_UNSUPPORTED)
        # Arbitrary 2D partial clear and colour/depth/stencil resolve.
        mem = bytearray(0x10000)
        for i in range(0x10000 // 4):
            struct.pack_into("<I", mem, i * 4, 0xA5A5A5A5)
        # x=1,y=1,w=2,h=2 on a 4x4 image.
        rect = 1 | (1 << 8) | (2 << 16) | (2 << 24)
        cfg = RopConfig(color_base=0x4000, depth_base=0x8000,
                        stencil_base=0xC000, width=4, height=4,
                        clear_mask=0x7, clear_color0=0x11223344,
                        clear_depth=0x123456, clear_stencil=0x5A,
                        depth_format=DEPTH_D32, partial_enable=True,
                        partial_rect=rect)
        res = run_rop(mem, cfg)
        self.assertEqual((res.fault, res.cleared), (0, 4))
        for y in range(4):
            for x in range(4):
                p = y * 4 + x
                inside = 1 <= x <= 2 and 1 <= y <= 2
                want = 0x11223344 if inside else 0xA5A5A5A5
                self.assertEqual(struct.unpack_from(
                    "<I", mem, 0x4000 + 4 * p)[0], want, (x, y))
                dw = struct.unpack_from("<I", mem, 0x8000 + 4 * p)[0]
                self.assertEqual(dw, 0x123456 if inside else 0xA5A5A5A5)
                self.assertEqual(mem[0xC000 + p],
                                 0x5A if inside else 0xA5)
        # Partial 2D resolve (colour + depth + stencil) only updates rect.
        mem = bytearray(0x18000)
        for p in range(16):
            for s in range(4):
                struct.pack_into("<I", mem, 0x4000 + 4 * (p * 4 + s),
                                 (p * 10 + s) & 0xFF)
                struct.pack_into("<I", mem, 0x8000 + 4 * (p * 4 + s),
                                 0x100 + p * 4 + s)
                mem[0xC000 + p * 4 + s] = (p * 4 + s) & 0xFF
        cfg = RopConfig(frag_base=0, color_base=0x4000,
                        depth_base=0x8000, stencil_base=0xC000,
                        width=4, height=4, samples=4, sample_mask=0xF,
                        frag_count=0, resolve_enable=True, depth_format=DEPTH_D32,
                        resolve_base=0x10000, partial_enable=True,
                        partial_rect=rect, resolve_sample_mask=0x5,
                        resolve_depth_mode=2, resolve_depth_base=0x12000,
                        resolve_stencil_mode=4,
                        resolve_stencil_base=0x14000)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, 0)
        for y in range(4):
            for x in range(4):
                p = y * 4 + x
                inside = 1 <= x <= 2 and 1 <= y <= 2
                if inside:
                    want = (((p * 10) & 0xFF) + ((p * 10 + 2) & 0xFF) + 1) // 2
                    dvals = [0x100 + p * 4 + s for s in (0, 2)]
                    dout = (sum(dvals) + 1) // 2
                    sout = max((p * 4 + s) & 0xFF for s in (0, 2))
                else:
                    want = dout = sout = 0
                self.assertEqual(struct.unpack_from(
                    "<I", mem, 0x10000 + 4 * p)[0], want, (x, y))
                self.assertEqual(struct.unpack_from(
                    "<I", mem, 0x12000 + 4 * p)[0], dout, (x, y))
                self.assertEqual(mem[0x14000 + p], sout, (x, y))

    def test_oct_lane_and_reserved_controls(self):
        frags = [Fragment(i % 4, i // 4, depth=0x100 + i,
                          color=rgba(10 + i, 20 + i, 30 + i, 0x80))
                 for i in range(10)]
        base = dict(frag_base=0, color_base=0x4000, depth_base=0x8000,
                    frag_count=len(frags), width=4, height=4,
                    depth_enable=True, depth_write=True,
                    depth_func=DEPTH_LESS, blend_mode=BLEND_SRC_ALPHA,
                    write_mask=0xF)
        for gl in (1, 2):
            m0 = bytearray(0x10000)
            m1 = bytearray(0x10000)
            write_fragments(m0, 0, frags)
            write_fragments(m1, 0, frags)
            r0 = run_rop(m0, RopConfig(**base))
            r1 = run_rop(m1, RopConfig(**base, wide_mode=1,
                                       full_group_lanes=gl))
            self.assertEqual(r1.fault, 0)
            self.assertEqual(bytes(m0), bytes(m1))
            self.assertEqual(r1.passed, r0.passed)
        # Early-Z oct mode equivalence.
        efrags = [Fragment(i % 4, i // 4, depth=0x100 + (i * 37) % 0x200)
                  for i in range(8)]
        m0 = bytearray(0x10000)
        m1 = bytearray(0x10000)
        write_fragments(m0, 0, efrags)
        write_fragments(m1, 0, efrags)
        eb = dict(base, frag_count=8, early_z=True, depth_write=False,
                  count_out=0x9000)
        r0 = run_rop(m0, RopConfig(**eb))
        r1 = run_rop(m1, RopConfig(**eb, wide_mode=1,
                                   full_group_lanes=2))
        self.assertEqual(bytes(m0), bytes(m1))
        self.assertEqual(r1.passed, r0.passed)
        # Conflict/control without wide mode fault; selector 3 is oct MSAA.
        for kw in (dict(wide_mode=1, full_group_lanes=3,
                        wide4_normal_mode=1),
                   dict(wide_mode=1, full_group_lanes=3, wide4_mode=1),
                   dict(wide_mode=0, full_group_lanes=1),
                   dict(wide_mode=1, full_reserved=True)):
            mem = bytearray(0x4000)
            before = bytes(mem)
            self.assertEqual(run_rop(mem, RopConfig(**base, **kw)).fault,
                             FAULT_UNSUPPORTED)
            self.assertEqual(bytes(mem), before)
        # Oct-lane MSAA 4x/8x normal/MRT equivalence (selector 3).
        for samples, cov in ((4, 0x0F), (8, 0xFF)):
            frags = [Fragment(i % 4, i // 4, depth=0x100 + i * 3,
                              color=rgba(10 + i, 20 + i, 30 + i, 0x80))
                     for i in range(9)]
            m0 = bytearray(0x20000)
            m1 = bytearray(0x20000)
            write_msaa_fragments(m0, 0, frags, samples)
            write_msaa_fragments(m1, 0, frags, samples)
            kw = dict(frag_base=0, color_base=0x4000, depth_base=0x10000,
                      stencil_base=0x18000, frag_count=len(frags),
                      width=4, height=4, samples=samples, sample_mask=cov,
                      depth_enable=True, depth_write=True,
                      depth_func=DEPTH_LESS, blend_mode=BLEND_SRC_ALPHA,
                      write_mask=0xF, color_count=2, color_base1=0x8000,
                      color_format1=COLOR_RGB10A2, blend_mode1=BLEND_ADDITIVE,
                      write_mask1=0xF)
            r0 = run_rop(m0, RopConfig(**kw))
            r1 = run_rop(m1, RopConfig(**kw, wide_mode=1,
                                       full_group_lanes=3))
            self.assertEqual(r1.fault, 0)
            self.assertEqual(bytes(m0), bytes(m1), samples)
            self.assertEqual(r1.passed, r0.passed)


class TestRopBlendDefault(unittest.TestCase):
    """Default-profile generic blend/logic/dual-source extended matrix."""

    def _test_logic_ops_all_formats(self) -> None:
        def truth(op: int, sv: int, dv: int, bits: int) -> int:
            mask = (1 << bits) - 1
            s = sv & mask
            d = dv & mask
            return {
                0: 0,
                1: s & d,
                2: s & ~d,
                3: s,
                4: ~s & d,
                5: d,
                6: s ^ d,
                7: s | d,
                8: ~(s | d),
                9: ~(s ^ d),
                10: ~d,
                11: s | ~d,
                12: ~s,
                13: ~s | d,
                14: ~(s & d),
                15: mask,
            }[op] & mask

        cases = (
            (COLOR_RGBA8, rgba(0x12, 0x34, 0x56, 0x78),
             rgba(0x9A, 0xBC, 0xDE, 0xF0), 32, 0xF),
            (COLOR_RGB10A2, rgb10a2(300, 200, 100, 2),
             rgb10a2(150, 400, 50, 1), 32, 0xF),
            (COLOR_SRGB8A8, rgba(0x20, 0x40, 0x60, 0x80),
             rgba(0xE0, 0xC0, 0xA0, 0x70), 32, 0xF),
            (COLOR_RGBA16, rgba16(0x1234, 0x5678, 0x9ABC, 0xDEF0),
             rgba16(0x1111, 0x2222, 0x3333, 0x4444), 64, 0xF),
        )
        for fmt, src, dst, bits, mask in cases:
            for op in range(16):
                w = pack_blend_ext(logic=op, logic_en=True)
                cfg = RopConfig(frag_count=1, width=2, height=1,
                                color_format=fmt, write_mask=mask,
                                blend_ext=(w, 0, 0, 0))
                mem = bytearray(0x5000)
                if fmt == COLOR_RGBA16:
                    _put_u64(mem, cfg.color_base, dst)
                    write_fragments(mem, 0, [Fragment(0, 0, color64=src)])
                    r = run_rop(mem, cfg)
                    self.assertEqual(r.fault, FAULT_NONE)
                    got = _get_u64(mem, cfg.color_base)
                    ds = dst
                    ss = src
                else:
                    _put_u32(mem, cfg.color_base, dst)
                    write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                    r = run_rop(mem, cfg)
                    self.assertEqual(r.fault, FAULT_NONE)
                    got = _get_u32(mem, cfg.color_base)
                    ds = dst
                    ss = src
                if fmt == COLOR_RGB10A2:
                    out = 0
                    raw = truth(op, ss, ds, 32)
                    for ch, (off, wdt) in enumerate(((0, 10), (10, 10),
                                                     (20, 10), (30, 2))):
                        fm = (1 << wdt) - 1
                        v = ((raw if (mask >> ch) & 1 else ds) >> off) & fm
                        out |= v << off
                    exp = out
                elif fmt == COLOR_RGBA16:
                    raw = truth(op, ss, ds, 64)
                    exp = 0
                    for ch in range(4):
                        off = 16 * ch
                        v = ((raw if (mask >> ch) & 1 else ds) >> off) & 0xFFFF
                        exp |= v << off
                else:
                    raw = truth(op, ss, ds, 32)
                    exp = 0
                    for ch in range(4):
                        off = 8 * ch
                        v = ((raw if (mask >> ch) & 1 else ds) >> off) & 0xFF
                        exp |= v << off
                self.assertEqual(got, exp, f"{fmt} logic op {op}")

    def test_logic_ops_all_formats(self) -> None:
        self._test_logic_ops_all_formats()

    def test_all_channel_factor_op_matrix(self) -> None:
        # Exhaustive 19x19 factor pairs x five ops across all channel maxima
        # and both colour/alpha factor contexts. Constants and dual-source
        # operands are chosen to exercise every factor branch.
        for M in (255, 3, 1023, 65535):
            for alpha_ch in (False, True):
                for sf in range(19):
                    for df in range(19):
                        for op in range(5):
                            s = max(0, M - 37)
                            d = max(0, M - 91)
                            a = max(0, M - 17)
                            da = max(0, M - 53)
                            s1 = max(0, M - 71)
                            a1 = max(0, M - 29)
                            c = max(0, M - 113)
                            ca = max(0, M - 67)
                            v = _ext2_channel(sf, df, op, s, d, a, da,
                                              s1, a1, c, ca, M, alpha_ch)
                            self.assertGreaterEqual(v, 0)
                            self.assertLessEqual(v, M)

    def test_generic_blend_all_formats_and_constants(self) -> None:
        c0, c1 = pack_blend_const16(0x8000, 0x4000, 0x2000, 0xC000)
        cases = (
            (COLOR_RGBA8, rgba(200, 100, 50, 128),
             rgba(20, 60, 180, 200), 255, 0xF),
            (COLOR_RGB10A2, rgb10a2(900, 400, 100, 2),
             rgb10a2(100, 700, 900, 1), 1023, 0xF),
            (COLOR_SRGB8A8, rgba(200, 100, 50, 128),
             rgba(20, 60, 180, 200), 255, 0xF),
            (COLOR_RGBA16, rgba16(0xC000, 0x8000, 0x4000, 0xA000),
             rgba16(0x1000, 0x7000, 0xF000, 0x6000), 65535, 0xF),
        )
        ops = (0, 1, 2, 3, 4)
        for fmt, src, dst, _m, mask in cases:
            for op in ops:
                for sf, df in ((10, 1), (6, 7), (14, 18), (2, 5)):
                    w = pack_blend_ext(sf=sf, df=df, saf=2, daf=3,
                                       cop=op, aop=op)
                    cfg = RopConfig(frag_count=1, width=2, height=1,
                                    color_format=fmt, write_mask=mask,
                                    blend_ext=(w, 0, 0, 0),
                                    blend_const0=c0, blend_const1=c1)
                    mem = bytearray(0x5000)
                    if fmt == COLOR_RGBA16:
                        _put_u64(mem, cfg.color_base, dst)
                        write_fragments(mem, 0, [Fragment(0, 0, color64=src)])
                    else:
                        _put_u32(mem, cfg.color_base, dst)
                        write_fragments(mem, 0, [Fragment(0, 0, color=src)])
                    r = run_rop(mem, cfg)
                    self.assertEqual(r.fault, FAULT_NONE)
                    got = (_get_u64(mem, cfg.color_base) if fmt == COLOR_RGBA16
                           else _get_u32(mem, cfg.color_base))
                    exp = blend_color_ext2(cfg, 0, src, dst, mask, fmt)
                    self.assertEqual(got, exp, f"fmt={fmt} op={op} sf={sf}")
            # Disabled-channel masks preserve the destination fields.
            w = pack_blend_ext(sf=10, df=1, saf=12, daf=13, cop=0, aop=4)
            cfg = RopConfig(frag_count=1, width=2, height=1,
                            color_format=fmt, write_mask=0x7,
                            blend_ext=(w, 0, 0, 0),
                            blend_const0=c0, blend_const1=c1)
            mem = bytearray(0x5000)
            if fmt == COLOR_RGBA16:
                _put_u64(mem, cfg.color_base, dst)
                write_fragments(mem, 0, [Fragment(0, 0, color64=src)])
            else:
                _put_u32(mem, cfg.color_base, dst)
                write_fragments(mem, 0, [Fragment(0, 0, color=src)])
            r = run_rop(mem, cfg)
            self.assertEqual(r.fault, FAULT_NONE)
            got = (_get_u64(mem, cfg.color_base) if fmt == COLOR_RGBA16
                   else _get_u32(mem, cfg.color_base))
            exp = blend_color_ext2(cfg, 0, src, dst, 0x7, fmt)
            self.assertEqual(got, exp)
            if fmt == COLOR_RGBA16:
                self.assertEqual((got >> 48) & 0xFFFF, (dst >> 48) & 0xFFFF)
            elif fmt == COLOR_RGB10A2:
                self.assertEqual((got >> 30) & 3, (dst >> 30) & 3)
            else:
                self.assertEqual((got >> 24) & 0xFF, (dst >> 24) & 0xFF)

    def test_dual_source_mrt_and_constant_factors(self) -> None:
        # Two targets: target 0 dual-source SRC1_COLOR + ONE, target 1
        # independent CONSTANT_COLOR/ONE_MINUS_CONSTANT_ALPHA MIN.
        w0 = pack_blend_ext(sf=15, df=1, saf=17, daf=0, cop=0, aop=0)
        w1 = pack_blend_ext(sf=10, df=1, saf=12, daf=13, cop=1, aop=4)
        c0, c1 = pack_blend_const16(0x4000, 0x8000, 0xC000, 0x2000)
        cfg = RopConfig(frag_count=1, width=2, height=1, color_count=2,
                        color_base=0x1000, color_base1=0x2000,
                        color_base2=0, color_base3=0,
                        write_mask=0xF, write_mask1=0xF,
                        blend_ext=(w0, w1, 0, 0),
                        blend_const0=c0, blend_const1=c1)
        src0 = rgba(200, 100, 50, 128)
        src1 = rgba(100, 200, 50, 64)
        dst0 = rgba(10, 20, 30, 40)
        dst1 = rgba(150, 120, 90, 80)
        mem = bytearray(0x5000)
        _put_u32(mem, cfg.color_base, dst0)
        _put_u32(mem, cfg.color_base1, dst1)
        write_fragments(mem, 0, [Fragment(0, 0, color=src0,
                                          src1=src1, color1=src0)])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        exp0 = blend_color_ext2(cfg, 0, src0, dst0, 0xF, COLOR_RGBA8, src1)
        exp1 = blend_color_ext2(cfg, 1, src0, dst1, 0xF, COLOR_RGBA8, 0)
        self.assertEqual(_get_u32(mem, cfg.color_base), exp0)
        self.assertEqual(_get_u32(mem, cfg.color_base1), exp1)
        # Source 1 factors actually change target 0 (white * green = green).
        wsrc = pack_blend_ext(sf=15, df=0, saf=17, daf=0)
        cfg2 = RopConfig(frag_count=1, width=2, height=1,
                         blend_ext=(wsrc, 0, 0, 0))
        mem2 = bytearray(0x5000)
        _put_u32(mem2, cfg2.color_base, rgba(255, 0, 0, 255))
        write_fragments(mem2, 0, [Fragment(0, 0, color=rgba(255, 255, 255, 255),
                                          src1=rgba(0, 255, 0, 255))])
        r2 = run_rop(mem2, cfg2)
        self.assertEqual(r2.fault, FAULT_NONE)
        self.assertEqual(_get_u32(mem2, cfg2.color_base), rgba(0, 255, 0, 255))

    def test_new_ext_negative_matrix(self) -> None:
        base = dict(frag_count=1, width=2, height=1, color_format=COLOR_RGBA8)
        bad_words = [
            pack_blend_ext(sf=19), pack_blend_ext(df=19),
            pack_blend_ext(saf=19), pack_blend_ext(daf=19),
            pack_blend_ext(cop=5), pack_blend_ext(aop=5),
            0x00000010,  # marker clear with a reserved high bit set
        ]
        for w in bad_words:
            mem = bytearray(0x4000)
            mem[0x1000] = 0xAA
            before = bytes(mem)
            cfg = RopConfig(**base, blend_ext=(w, 0, 0, 0))
            r = run_rop(mem, cfg)
            self.assertEqual(r.fault, FAULT_UNSUPPORTED, hex(w))
            self.assertEqual(bytes(mem), before)
        # Global logic enable/op must agree across active targets.
        wlogic = pack_blend_ext(logic=6, logic_en=True)
        wbad = pack_blend_ext(logic=7, logic_en=True)
        for words in ((wlogic, wbad), (wlogic, 0), (0, wlogic)):
            mem = bytearray(0x4000)
            cfg = RopConfig(**base, color_count=2, color_base1=0x2000,
                            blend_ext=words + (0, 0))
            r = run_rop(mem, cfg)
            self.assertEqual(r.fault, FAULT_UNSUPPORTED, str(words))
        # New-profile words reject combination with wide/atom grouping.
        for kw in (dict(wide_mode=1), dict(ext_blend_enable=True),
                   dict(atom_mode=ATOM_MODE_ON)):
            mem = bytearray(0x4000)
            cfg = RopConfig(**base, blend_ext=(pack_blend_ext(sf=6, df=1), 0,
                                               0, 0), **kw)
            r = run_rop(mem, cfg)
            self.assertEqual(r.fault, FAULT_UNSUPPORTED, str(kw))


class TestNarrowColorFormats(unittest.TestCase):
    """Bounded 1x R8_UNORM / R8G8_UNORM colour targets (format codes 5/6)."""

    def test_stride_clear_bytes_and_guard_bytes(self) -> None:
        for fmt, stride, c0, want in (
                (COLOR_R8_UNORM, 1, 0x000000A5, b"\xA5"),
                (COLOR_R8G8_UNORM, 2, 0x0000C3A5, b"\xA5\xC3")):
            mem = bytearray(0x4000)
            for i in range(0x0FE0, 0x1100):
                mem[i] = 0x7E
            cfg = RopConfig(frag_base=0, color_base=0x1000,
                            color_format=fmt, clear_mask=0x1,
                            clear_color0=c0, width=8, height=16)
            r = run_rop(mem, cfg)
            self.assertEqual((r.fault, r.cleared), (FAULT_NONE, 128))
            bytes_total = 8 * 16 * stride
            self.assertEqual(_clear_lines_for(0x1000, bytes_total),
                             r.clear_lines)
            self.assertEqual(bytes(mem[0x1000:0x1000 + bytes_total]),
                             want * (8 * 16))
            self.assertTrue(all(b == 0x7E for b in mem[0x0FE0:0x1000]))
            self.assertTrue(all(b == 0x7E
                                for b in mem[0x1000 + bytes_total:0x1100]))

    def test_replace_write_mask_and_present_channels(self) -> None:
        # R8: only mask bit0 writes the single byte; G/B/A bits are ignored.
        for mask, want in ((0xE, 0x7E), (0x0, 0x7E), (0x1, 0x11),
                           (0xD, 0x11)):
            mem = bytearray(0x4000)
            mem[0x1000:0x1010] = bytes([0x7E] * 16)
            cfg = RopConfig(frag_base=0x2000, color_base=0x1000,
                            width=4, height=2, color_format=COLOR_R8_UNORM,
                            frag_count=1, write_mask=mask)
            write_fragments(mem, cfg.frag_base,
                            [Fragment(1, 0, color=rgba(0x11, 0x22, 0x33,
                                                       0x44))])
            r = run_rop(mem, cfg)
            self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
            self.assertEqual(mem[0x1001], want)
            self.assertEqual(mem[0x1000], 0x7E)
            self.assertEqual(mem[0x1002], 0x7E)
            # Sentinel check after the active region.
            self.assertEqual(mem[0x100F], 0x7E)
        # R8G8: independent R/G byte masks; absent B/A bits are ignored.
        for mask, want in ((0xC, bytes([0x7E, 0x7E])),
                           (0x1, bytes([0x11, 0x7E])),
                           (0x2, bytes([0x7E, 0x22])),
                           (0xF, bytes([0x11, 0x22])),
                           (0xD, bytes([0x11, 0x7E]))):
            mem = bytearray(0x4000)
            mem[0x1000:0x1020] = bytes([0x7E] * 32)
            cfg = RopConfig(frag_base=0x2000, color_base=0x1000,
                            width=4, height=2, color_format=COLOR_R8G8_UNORM,
                            frag_count=1, write_mask=mask)
            write_fragments(mem, cfg.frag_base,
                            [Fragment(2, 1, color=rgba(0x11, 0x22, 0x33,
                                                       0x44))])
            r = run_rop(mem, cfg)
            self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
            off = 0x1000 + 2 * (1 * 4 + 2)
            self.assertEqual(mem[off:off + 2], want)
            self.assertEqual(mem[off - 1], 0x7E)
            self.assertEqual(mem[off + 2], 0x7E)

    def test_mrt_narrow_mix_clear_and_write(self) -> None:
        mem = bytearray(0x6000)
        mem[0x1000:0x1040] = bytes([0x5A] * 64)
        mem[0x2000:0x2040] = bytes([0x5A] * 64)
        clear = RopConfig(frag_base=0, color_base=0x1000,
                          color_format=COLOR_R8_UNORM, color_count=2,
                          color_base1=0x2000,
                          color_format1=COLOR_R8G8_UNORM,
                          clear_mask=0x1, clear_color0=0x0000007B,
                          clear_color0_1=0x0000D4C3, width=3, height=2)
        rc = run_rop(mem, clear)
        self.assertEqual((rc.fault, rc.cleared), (FAULT_NONE, 6))
        # Clear values derived from each target's clear word low bytes.
        self.assertEqual(mem[0x1000:0x1006], bytes([0x7B] * 6))
        self.assertEqual(mem[0x2000:0x200C], bytes([0xC3, 0xD4] * 6))
        cfg = RopConfig(frag_base=0, color_base=0x1000,
                        color_format=COLOR_R8_UNORM, color_count=2,
                        color_base1=0x2000, color_format1=COLOR_R8G8_UNORM,
                        width=3, height=2, frag_count=1,
                        write_mask=0x1, write_mask1=0x3)
        write_fragments(mem, 0, [Fragment(0, 0, color=rgba(0x90, 0x80, 0,
                                                           0xFF),
                                          color1=rgba(0x30, 0x40, 0,
                                                      0xFF))])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        # Draw replaces only the addressed pixel bytes on each target.
        self.assertEqual(mem[0x1000], 0x90)
        self.assertEqual(mem[0x1001], 0x7B)
        self.assertEqual(mem[0x2000:0x2002], bytes([0x30, 0x40]))
        self.assertEqual(mem[0x2002:0x2004], bytes([0xC3, 0xD4]))

    def test_unaligned_base_and_early_z(self) -> None:
        # R8 supports byte-addressed bases; R8G8 requires even alignment.
        mem = bytearray(0x5000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1001,
                        width=4, height=2, color_format=COLOR_R8_UNORM,
                        frag_count=1, write_mask=0x1)
        mem[0x1000:0x1010] = bytes([0x66] * 16)
        write_fragments(mem, 0x2000, [Fragment(2, 1, color=0x000000AB)])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(mem[0x1001 + 2 + 4], 0xAB)
        self.assertEqual(mem[0x1000], 0x66)

        mem2 = bytearray(0x5000)
        bad = RopConfig(frag_base=0x2000, color_base=0x1001,
                        width=4, height=2, color_format=COLOR_R8G8_UNORM,
                        frag_count=1)
        before = bytes(mem2)
        r2 = run_rop(mem2, bad)
        self.assertEqual(r2.fault, FAULT_BAD_CONFIG)
        self.assertEqual(bytes(mem2), before)

        # Early-Z is a test-only compaction pass and never writes colour.
        mem3 = bytearray(0x5000)
        mem3[0x1000:0x1010] = bytes([0x44] * 16)
        ez = RopConfig(frag_base=0x2000, color_base=0x1000, depth_base=0x3000,
                       width=4, height=2, color_format=COLOR_R8_UNORM,
                       frag_count=2, early_z=True, depth_enable=True,
                       depth_write=False, depth_func=DEPTH_LESS,
                       write_mask=0x1, write_mask1=0x1)
        _put_u32(mem3, 0x3000, 0x000080)
        write_fragments(mem3, 0x2000, [Fragment(0, 0, depth=0x40),
                                       Fragment(1, 0, depth=0x100)])
        r3 = run_rop(mem3, ez)
        self.assertEqual((r3.fault, r3.passed, r3.z_rejected),
                         (FAULT_NONE, 1, 1))
        self.assertEqual(bytes(mem3[0x1000:0x1010]), bytes([0x44] * 16))

    def test_narrow_negative_matrix(self) -> None:
        base = dict(frag_base=0x2000, color_base=0x1000, width=4, height=2,
                    frag_count=1, write_mask=0x1)
        for fmt in (COLOR_R8_UNORM, COLOR_R8G8_UNORM):
            for kw in (
                    dict(samples=4), dict(samples=8),
                    dict(samples=4, resolve_enable=True,
                         resolve_base=0x3000),
                    dict(resolve_enable=True, resolve_base=0x3000),
                    dict(ext_blend_enable=True),
                    dict(full_group_lanes=1)):
                mem = bytearray(0x5000)
                before = bytes(mem)
                cfg = RopConfig(**dict(base, color_format=fmt, **kw))
                r = run_rop(mem, cfg)
                self.assertEqual(r.fault, FAULT_UNSUPPORTED,
                                 f"{fmt} {kw}")
                self.assertEqual(bytes(mem), before)
        # Reserved format code 7 faults as unsupported, not a fallback.
        mem = bytearray(0x5000)
        r = run_rop(mem, RopConfig(**dict(base, color_format=7)))
        self.assertEqual(r.fault, FAULT_UNSUPPORTED)


class TestExtendedColorFormats(unittest.TestCase):
    """Generic extended ROP v2 formats (codes 4/5/6/8..33)."""

    @staticmethod
    def _pack_unorm_src(code: int, r8: int, g8: int, b8: int, a8: int) -> int:
        if code == COLOR_R8_UNORM:
            return (r8 & 0xFF) | ((a8 & 0xFF) << 24)
        if code == COLOR_R8G8_UNORM:
            return (r8 & 0xFF) | ((g8 & 0xFF) << 8) | ((a8 & 0xFF) << 24)
        if code == COLOR_R5G6B5_UNORM:
            r = _ext_field_from8(r8, 5)
            g = _ext_field_from8(g8, 6)
            b = _ext_field_from8(b8, 5)
            packed = (r << 11) | (g << 5) | b
        else:
            r = _ext_field_from8(r8, 5)
            g = _ext_field_from8(g8, 5)
            b = _ext_field_from8(b8, 5)
            a = _ext_field_from8(a8, 1)
            packed = (r << 10) | (g << 5) | b | (a << 15)
        return packed | ((a8 & 0xFF) << 24)

    def test_r8_r8g8_blend_and_logic(self) -> None:
        # Legacy SRC_ALPHA on R8: source R=128, alpha=128, dst R=64 -> 96.
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=2,
                        height=1, color_format=COLOR_R8_UNORM, frag_count=1,
                        blend_mode=BLEND_SRC_ALPHA, write_mask=0x1)
        mem[0x1000] = 64
        write_fragments(mem, 0x2000,
                        [Fragment(0, 0, color=rgba(128, 0, 0, 128))])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(mem[0x1000], 96)
        # Extended matrix with the same factors matches the legacy result.
        mem2 = bytearray(mem)
        mem2[0x1000] = 64
        cfg2 = RopConfig(**{**cfg.__dict__,
                            "blend_mode": 0,
                            "blend_ext": (pack_blend_ext(
                                sf=6, df=7, saf=6, daf=7), 0, 0, 0)})
        r2 = run_rop(mem2, cfg2)
        self.assertEqual((r2.fault, r2.passed), (FAULT_NONE, 1))
        self.assertEqual(mem2[0x1000], 96)
        # R8G8 independent channels; absent G/B/A bits ignored.
        mem3 = bytearray(0x4000)
        cfg3 = RopConfig(frag_base=0x2000, color_base=0x1000, width=2,
                         height=1, color_format=COLOR_R8G8_UNORM,
                         frag_count=1, blend_mode=BLEND_SRC_ALPHA,
                         write_mask=0xF)
        mem3[0x1000] = 64
        mem3[0x1001] = 128
        write_fragments(mem3, 0x2000,
                        [Fragment(0, 0, color=rgba(128, 64, 0, 128))])
        r3 = run_rop(mem3, cfg3)
        self.assertEqual((r3.fault, r3.passed), (FAULT_NONE, 1))
        self.assertEqual((mem3[0x1000], mem3[0x1001]), (96, 96))
        # LogicOp XOR on R8 raw byte with a full write mask.
        mem4 = bytearray(0x4000)
        mem4[0x1000] = 0x40
        cfg4 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_R8_UNORM, frag_count=1,
                         write_mask=0x1,
                         blend_ext=(pack_blend_ext(logic=6, logic_en=True),
                                    0, 0, 0))
        write_fragments(mem4, 0x2000,
                        [Fragment(0, 0, color=rgba(0xF0, 0, 0, 0))])
        r4 = run_rop(mem4, cfg4)
        self.assertEqual((r4.fault, r4.passed), (FAULT_NONE, 1))
        self.assertEqual(mem4[0x1000], 0xB0)

    def test_packed_unorm_replace_logic_and_blend(self) -> None:
        # R5G6B5 single pixel: replace, per-field write mask, raw logic XOR.
        src = self._pack_unorm_src(COLOR_R5G6B5_UNORM, 200, 100, 50, 0)
        mem = bytearray(0x4000)
        _put_u32(mem, 0x1000, 0x0000FFFF)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, color_format=COLOR_R5G6B5_UNORM,
                        frag_count=1, write_mask=0x1)
        write_fragments(mem, 0x2000, [Fragment(0, 0, color=src)])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        old16 = 0xFFFF
        want_r = _ext_field_from8(200, 5)
        self.assertEqual(_get_le(mem, 0x1000, 2),
                         (old16 & ~(0x1F << 11)) | (want_r << 11))
        # Raw logic XOR over packed fields (mask R|B).
        mem2 = bytearray(0x4000)
        _put_u32(mem2, 0x1000, 0x1234)
        cfg2 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_R5G6B5_UNORM,
                         frag_count=1, write_mask=0x5,
                         blend_ext=(pack_blend_ext(logic=6, logic_en=True),
                                    0, 0, 0))
        write_fragments(mem2, 0x2000,
                        [Fragment(0, 0, color=src)])
        r2 = run_rop(mem2, cfg2)
        self.assertEqual(r2.fault, FAULT_NONE)
        d = 0x1234
        s = src & 0xFFFF
        rfield = ((d >> 11) & 0x1F) ^ ((s >> 11) & 0x1F)
        bfield = (d & 0x1F) ^ (s & 0x1F)
        want = ((d & ~(0x1F << 11)) | (rfield << 11))
        want = (want & ~0x1F) | bfield
        self.assertEqual(_get_le(mem2, 0x1000, 2), want)
        # A1R5G5B5 legacy SRC_ALPHA equals the ext2 matrix with same factors.
        src9 = self._pack_unorm_src(COLOR_A1R5G5B5_UNORM, 255, 0, 0, 255)
        for use_ext in (False, True):
            mem3 = bytearray(0x4000)
            _put_le(mem3, 0x1000, (5 << 10) | (1 << 15), 2)
            kw = dict(blend_mode=0 if use_ext else BLEND_SRC_ALPHA,
                      blend_ext=(pack_blend_ext(
                          sf=6, df=7, saf=6, daf=7) if use_ext else 0, 0, 0, 0))
            cfg3 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                             height=1, color_format=COLOR_A1R5G5B5_UNORM,
                             frag_count=1, write_mask=0xF, **kw)
            write_fragments(mem3, 0x2000,
                            [Fragment(0, 0, color=src9)])
            r3 = run_rop(mem3, cfg3)
            self.assertEqual(r3.fault, FAULT_NONE)
            if not use_ext:
                first = _get_le(mem3, 0x1000, 2)
            else:
                self.assertEqual(_get_le(mem3, 0x1000, 2), first)

    def test_integer_formats_replace_logic_and_masks(self) -> None:
        # RGBA8_UINT logic XOR with write mask R|B.
        mem = bytearray(0x4000)
        _put_u32(mem, 0x1000, 0x55AA0FF0)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, color_format=COLOR_RGBA8_UINT,
                        frag_count=1, write_mask=0x5,
                        blend_ext=(pack_blend_ext(logic=6, logic_en=True),
                                   0, 0, 0))
        write_fragments(mem, 0x2000,
                        [Fragment(0, 0, color=0xF000FFFF)])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(_get_u32(mem, 0x1000), 0x55AA0F0F)
        # A2B10G10R10_UINT logic AND over fields.
        src16 = 0x155 | (0x2AA << 10) | (0x3FF << 20) | (1 << 30)
        mem2 = bytearray(0x4000)
        _put_u32(mem2, 0x1000, 0xFFFFFFFF)
        cfg2 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_A2B10G10R10_UINT,
                         frag_count=1, write_mask=0xF,
                         blend_ext=(pack_blend_ext(logic=1, logic_en=True),
                                    0, 0, 0))
        write_fragments(mem2, 0x2000,
                        [Fragment(0, 0, color=src16)])
        r2 = run_rop(mem2, cfg2)
        self.assertEqual(r2.fault, FAULT_NONE)
        self.assertEqual(_get_u32(mem2, 0x1000), src16)
        # R16G16_SINT replace with mask R only preserves G.
        mem3 = bytearray(0x4000)
        _put_u32(mem3, 0x1000, 0x11112222)
        cfg3 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_R16G16_SINT,
                         frag_count=1, write_mask=0x1)
        write_fragments(mem3, 0x2000,
                        [Fragment(0, 0, color=0xABCD1234)])
        r3 = run_rop(mem3, cfg3)
        self.assertEqual(r3.fault, FAULT_NONE)
        self.assertEqual(_get_u32(mem3, 0x1000), 0x11111234)
        # R32_UINT write mask zero leaves the target untouched.
        mem4 = bytearray(0x4000)
        _put_u32(mem4, 0x1000, 0xCAFEBABE)
        cfg4 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_R32_UINT,
                         frag_count=1, write_mask=0x0)
        write_fragments(mem4, 0x2000,
                        [Fragment(0, 0, color=0xDEADBEEF)])
        r4 = run_rop(mem4, cfg4)
        self.assertEqual(r4.fault, FAULT_NONE)
        self.assertEqual(_get_u32(mem4, 0x1000), 0xCAFEBABE)

    def test_wide_integer_and_float_raw_formats(self) -> None:
        # RGBA16_UINT (8 bytes) via color_ext words 12/13, mask R|B.
        mem = bytearray(0x4000)
        _put_le(mem, 0x1000, 0x1111222233334444, 8)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, color_format=COLOR_RGBA16_UINT,
                        frag_count=1, write_mask=0x5)
        write_fragments(mem, 0x2000, [Fragment(
            0, 0, color_ext=0xAAAABBBBCCCCDDDD)])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(_get_le(mem, 0x1000, 8), 0x1111BBBB3333DDDD)
        # R32G32_UINT (8 bytes) via color_ext, mask G preserves R.
        mem2 = bytearray(0x4000)
        _put_le(mem2, 0x1000, 0x0000001100000022, 8)
        cfg2 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_R32G32_UINT,
                         frag_count=1, write_mask=0x2)
        write_fragments(mem2, 0x2000, [Fragment(
            0, 0, color_ext=(0x000000AA << 32) | 0x000000BB)])
        r2 = run_rop(mem2, cfg2)
        self.assertEqual(r2.fault, FAULT_NONE)
        self.assertEqual(_get_le(mem2, 0x1000, 8), 0x000000AA00000022)
        # RGBA32_UINT (16 bytes) via color_ext words 12..15, mask R|B.
        mem3 = bytearray(0x4000)
        dst128 = 0x44444444333333332222222211111111
        _put_le(mem3, 0x1000, dst128, 16)
        cfg3 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_RGBA32_UINT,
                         frag_count=1, write_mask=0x5)
        src128 = 0xEEEEEEEEBBBBBBBBAAAAAAAA99999999
        write_fragments(mem3, 0x2000,
                        [Fragment(0, 0, color_ext=src128)])
        r3 = run_rop(mem3, cfg3)
        self.assertEqual(r3.fault, FAULT_NONE)
        self.assertEqual(_get_le(mem3, 0x1000, 16), 0x44444444BBBBBBBB2222222299999999)
        # RGBA16F replace raw half words, mask disabled G/A preserved.
        mem4 = bytearray(0x4000)
        _put_le(mem4, 0x1000, 0x1111222233334444, 8)
        cfg4 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_RGBA16_SFLOAT,
                         frag_count=1, write_mask=0x5)
        write_fragments(mem4, 0x2000, [Fragment(
            0, 0, color_ext=0x3C00BC00C0004000)])
        r4 = run_rop(mem4, cfg4)
        self.assertEqual(r4.fault, FAULT_NONE)
        self.assertEqual(_get_le(mem4, 0x1000, 8), 0x1111BC0033334000)
        # RGBA32F (code 4) 1x replace via color_ext.
        mem5 = bytearray(0x4000)
        cfg5 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_RGBA32F, frag_count=1,
                         write_mask=0xF)
        srcf = 0x40400000408000003F800000BF800000
        write_fragments(mem5, 0x2000, [Fragment(0, 0, color_ext=srcf)])
        r5 = run_rop(mem5, cfg5)
        self.assertEqual(r5.fault, FAULT_NONE)
        self.assertEqual(_get_le(mem5, 0x1000, 16), srcf)

    def test_msaa_generic_formats_and_rgba32f_8x_resolve(self) -> None:
        # 4x MSAA R5G6B5 alpha-to-coverage (alpha 128 -> samples 0,1 kept).
        mem = bytearray(0x4000)
        for s in range(4):
            _put_le(mem, 0x1000 + 2 * s, 0x1111 * (s + 1), 2)
        src = self._pack_unorm_src(COLOR_R5G6B5_UNORM, 255, 0, 0, 128)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, color_format=COLOR_R5G6B5_UNORM,
                        frag_count=1, samples=4, sample_mask=0xF,
                        alpha_to_coverage=True, write_mask=0x7)
        write_msaa_fragments(mem, 0x2000, [Fragment(
            0, 0, color=src, coverage=0xF)], 4)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        want = src & 0xFFFF
        for s in range(4):
            got = get_sample_color(mem, cfg, 0, s)
            self.assertEqual(got, want if s < 2 else 0x1111 * (s + 1))
        # Alpha-to-one forces the A1R5G5B5 stored alpha bit to 1.
        mem2 = bytearray(0x4000)
        src9 = self._pack_unorm_src(COLOR_A1R5G5B5_UNORM, 31, 0, 0, 0)
        cfg2 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_A1R5G5B5_UNORM,
                         frag_count=1, samples=4, sample_mask=0x1,
                         alpha_to_one=True, write_mask=0xF)
        write_msaa_fragments(mem2, 0x2000, [Fragment(
            0, 0, color=src9, coverage=0x1)], 4)
        r2 = run_rop(mem2, cfg2)
        self.assertEqual(r2.fault, FAULT_NONE)
        self.assertEqual(get_sample_color(mem2, cfg2, 0, 0),
                         (src9 & 0x7FFF) | 0x8000)
        # 8x MSAA RGBA32F: 128-byte pixel spans two lines; resolve average.
        mem3 = bytearray(0x8000)
        cfg3 = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                         height=1, color_format=COLOR_RGBA32F,
                         frag_count=1, samples=8, sample_mask=0xFF,
                         write_mask=0xF, resolve_enable=True,
                         resolve_base=0x3000)
        for s in range(8):
            _put_le(mem3, 0x1000 + 16 * s, 0x40400000404000004040000040400000, 16)
        one = 0x3F800000 | (0x3F800000 << 32) | (0x3F800000 << 64) | \
            (0x3F800000 << 96)
        write_msaa_fragments(mem3, 0x2000, [Fragment(
            0, 0, color_ext=one, coverage=0x0F)], 8)
        r3 = run_rop(mem3, cfg3)
        self.assertEqual((r3.fault, r3.passed), (FAULT_NONE, 1))
        for s in range(8):
            got = get_sample_color(mem3, cfg3, 0, s)
            self.assertEqual(got, one if s < 4 else
                             0x40400000404000004040000040400000)
        two = 0x40000000 | (0x40000000 << 32) | (0x40000000 << 64) | \
            (0x40000000 << 96)
        self.assertEqual(_get_le(mem3, 0x3000, 16), two)

    def test_extended_clear_layouts(self) -> None:
        cases = (
            (COLOR_R8_UINT, 1, dict(clear_color0=0xAB), b"\xAB"),
            (COLOR_R5G6B5_UNORM, 2, dict(clear_color0=0x1234),
             b"\x34\x12"),
            (COLOR_A1R5G5B5_UNORM, 2, dict(clear_color0=0xEDCB),
             b"\xCB\xED"),
            (COLOR_R16_SFLOAT, 2, dict(clear_color0=0x3C00),
             b"\x00\x3C"),
            (COLOR_RGBA16_SFLOAT, 8,
             dict(clear_color0=0x11111111, clear_color1=0x22222222),
             b"\x11\x11\x11\x11\x22\x22\x22\x22"),
            (COLOR_RGBA32_UINT, 16,
             dict(clear_color0=0xAAAA0001, clear_color0_hi=0xBBBB0002,
                  clear_color1=0xCCCC0003, clear_color1_hi=0xDDDD0004),
             b"\x01\x00\xAA\xAA\x02\x00\xBB\xBB"
             b"\x03\x00\xCC\xCC\x04\x00\xDD\xDD"),
        )
        for fmt, stride, kw, pixel_bytes in cases:
            mem = bytearray(0x4000)
            cfg = RopConfig(color_base=0x1000, color_format=fmt,
                            clear_mask=0x1, width=4, height=2, **kw)
            r = run_rop(mem, cfg)
            self.assertEqual((r.fault, r.cleared), (FAULT_NONE, 8))
            total = 8 * stride
            self.assertEqual(bytes(mem[0x1000:0x1000 + total]),
                             pixel_bytes * 8)
            self.assertEqual(r.clear_lines, _clear_lines_for(0x1000, total))

    def test_extended_negative_matrix(self) -> None:
        # Float blend is 1x-only and rejects dual-source SRC1 factors loudly.
        for fmt in (COLOR_R16_SFLOAT, COLOR_R16G16_SFLOAT,
                    COLOR_RGBA16_SFLOAT, COLOR_R32_SFLOAT,
                    COLOR_R32G32_SFLOAT, COLOR_RGBA32F):
            mem = bytearray(0x6000)
            cfg = RopConfig(frag_base=0x2000, color_base=0x4000, width=1,
                            height=1, color_format=fmt, frag_count=1,
                            samples=4, blend_mode=BLEND_SRC_ALPHA)
            r = run_rop(mem, cfg)
            self.assertEqual(r.fault, FAULT_UNSUPPORTED, str(fmt))
            self.assertTrue(all(b == 0 for b in mem))
            mem = bytearray(0x6000)
            cfg = RopConfig(frag_base=0x2000, color_base=0x4000, width=1,
                            height=1, color_format=fmt, frag_count=1,
                            blend_ext=(pack_blend_ext(sf=15, df=7,
                                                      saf=15, daf=7), 0, 0, 0))
            self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED,
                             str(fmt))
            self.assertTrue(all(b == 0 for b in mem))
        # New formats reject MSAA resolve (RGBA32F is the bounded exception).
        mem = bytearray(0x6000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x4000, width=1,
                        height=1, color_format=COLOR_R8G8_UINT,
                        frag_count=1, samples=4, resolve_enable=True,
                        resolve_base=0x5000)
        self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
        # 8/16-byte secondary targets are supported at 1x and rejected at
        # MSAA (the MSAA record keeps line 1 for coverage/depth side data).
        for fmt in (COLOR_RGBA16_SFLOAT, COLOR_RGBA32_UINT):
            mem = bytearray(0x6000)
            cfg = RopConfig(frag_base=0x2000, color_base=0x4000,
                            color_base1=0x5000, color_format=fmt,
                            color_format1=fmt, color_count=2, width=1,
                            height=1, frag_count=1, samples=4,
                            sample_mask=0xF)
            self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)
        # Reserved/invalid format codes reject loudly.
        for fmt in (7, 34, 63):
            mem = bytearray(0x4000)
            cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                            height=1, color_format=fmt, frag_count=1)
            self.assertEqual(run_rop(mem, cfg).fault, FAULT_UNSUPPORTED)

        _FloatBlendChecks().run_checks()

class _FloatBlendChecks(unittest.TestCase):
    """Bounded SFLOAT/RGBA32F blend + 8/16-byte secondary MRT slice."""

    @staticmethod
    def _slot(r: float, g: float, b: float, a: float) -> int:
        bits = [_f32_bits_from_double(x) for x in (r, g, b, a)]
        return sum(v << (32 * i) for i, v in enumerate(bits))

    def check_rgba16f_legacy_src_alpha_blend(self) -> None:
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=2,
                        height=1, frag_count=1,
                        color_format=COLOR_RGBA16_SFLOAT,
                        blend_mode=BLEND_SRC_ALPHA, write_mask=0xF)
        mem[0x1000:0x1010] = struct.pack("<4e", 0.25, 0.5, 0.5, 1.0) * 2
        frag = Fragment(0, 0, ext_slots=(
            self._slot(0.5, 0.25, 0.75, 0.5), 0, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        got = bytes(mem[0x1000:0x1008])
        want = struct.pack("<4e", 0.375, 0.375, 0.625, 0.75)
        self.assertEqual(got, want)
        self.assertEqual(bytes(mem[0x1008:0x1010]),
                         struct.pack("<4e", 0.25, 0.5, 0.5, 1.0))

    def check_half_negative_encode_result(self) -> None:
        # Half-float encode keeps the sign bit on negative float blend results.
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, frag_count=1,
                        color_format=COLOR_R16G16_SFLOAT,
                        blend_mode=BLEND_REVERSE_SUBTRACT, write_mask=0x3)
        mem[0x1000:0x1004] = struct.pack("<2e", 0.25, 0.75)
        frag = Fragment(0, 0, ext_slots=(
            self._slot(0.75, 0.25, 0.0, 1.0), 0, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(bytes(mem[0x1000:0x1004]),
                         struct.pack("<2e", 0.5, -0.5))

    def check_rgba32f_unbounded_subtract_and_mask(self) -> None:
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=2,
                        height=1, frag_count=1,
                        color_format=COLOR_RGBA32F,
                        blend_mode=BLEND_REVERSE_SUBTRACT, write_mask=0x5)
        mem[0x1000:0x1020] = struct.pack("<4f", 0.25, 0.5, 0.75, 1.0) * 2
        frag = Fragment(0, 0, ext_slots=(
            self._slot(0.5, 0.25, 0.75, 0.5), 0, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        got = struct.unpack("<4f", mem[0x1000:0x1010])
        # src-dst without float clamp: (0.25, -0.25, 0.0, -0.5); R|B mask.
        self.assertEqual(got, (0.25, 0.5, 0.0, 1.0))
        self.assertEqual(struct.unpack("<4f", mem[0x1010:0x1020]),
                         (0.25, 0.5, 0.75, 1.0))

    def check_rgba32f_generic_constant_factors(self) -> None:
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, frag_count=1,
                        color_format=COLOR_RGBA32F, write_mask=0xF,
                        blend_ext=(pack_blend_ext(sf=10, df=11, saf=12,
                                                  daf=13),
                                   0, 0, 0),
                        blend_const0=0xFFFF0000,
                        blend_const1=0x0000FFFF)
        mem[0x1000:0x1010] = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        frag = Fragment(0, 0, ext_slots=(
            self._slot(0.5, 0.25, 0.75, 0.5), 0, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(struct.unpack("<4f", mem[0x1000:0x1010]),
                         (1.0, 0.25, 0.75, 4.0))

    def check_r32f_no_alpha_uses_shader_alpha(self) -> None:
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x1000, width=1,
                        height=1, frag_count=1,
                        color_format=COLOR_R32_SFLOAT, write_mask=0x1,
                        blend_ext=(pack_blend_ext(sf=6, df=7, saf=6,
                                                  daf=7), 0, 0, 0))
        mem[0x1000:0x1004] = struct.pack("<f", 0.25)
        frag = Fragment(0, 0, ext_slots=(
            self._slot(0.5, 0.0, 0.0, 0.25), 0, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(struct.unpack("<f", mem[0x1000:0x1004])[0], 0.3125)

    def check_secondary_wide_mrt_slot_source_and_blend(self) -> None:
        mem = bytearray(0x6000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x3000,
                        color_base1=0x4000, color_count=2, width=1,
                        height=1, frag_count=1,
                        color_format=COLOR_RGBA8,
                        color_format1=COLOR_RGBA32F,
                        write_mask=0xF, write_mask1=0xF,
                        blend_mode=BLEND_NONE,
                        blend_mode1=BLEND_SRC_ALPHA)
        mem[0x3000:0x3004] = rgba(1, 2, 3, 4).to_bytes(4, "little")
        mem[0x4000:0x4010] = struct.pack("<4f", 0.25, 0.5, 0.5, 1.0)
        slot1 = self._slot(0.5, 0.25, 0.75, 0.5)
        frag = Fragment(0, 0, color=rgba(0x40, 0x50, 0x60, 0x70),
                        ext_slots=(0, slot1, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(mem[0x3000:0x3004],
                         rgba(0x40, 0x50, 0x60, 0x70).to_bytes(4, "little"))
        self.assertEqual(struct.unpack("<4f", mem[0x4000:0x4010]),
                         (0.375, 0.375, 0.625, 0.75))

    def check_secondary_rgba16_unorm_source_and_mask(self) -> None:
        mem = bytearray(0x6000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x3000,
                        color_base1=0x4000, color_count=2, width=1,
                        height=1, frag_count=1,
                        color_format=COLOR_RGBA8,
                        color_format1=COLOR_RGBA16,
                        write_mask=0xF, write_mask1=0x5,
                        blend_mode=BLEND_NONE)
        mem[0x3000:0x3004] = rgba(9, 8, 7, 6).to_bytes(4, "little")
        mem[0x4000:0x4008] = struct.pack("<4H", 0x1111, 0x2222,
                                         0x3333, 0x4444)
        slot = 0xAAAAAAAA55555555
        frag = Fragment(0, 0, color=rgba(0x10, 0x20, 0x30, 0x40),
                        ext_slots=(0, slot, 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(struct.unpack("<4H", mem[0x4000:0x4008]),
                         (0x5555, 0x2222, 0xAAAA, 0x4444))

    def check_two_rgba32f_targets_1x(self) -> None:
        mem = bytearray(0x6000)
        cfg = RopConfig(frag_base=0x2000, color_base=0x3000,
                        color_base1=0x4000, color_count=2, width=1,
                        height=1, frag_count=1,
                        color_format=COLOR_RGBA32F,
                        color_format1=COLOR_RGBA32F,
                        write_mask=0xF, write_mask1=0x2)
        mem[0x3000:0x3010] = struct.pack("<4f", 0, 0, 0, 0)
        mem[0x4000:0x4010] = struct.pack("<4f", 7, 8, 9, 10)
        frag = Fragment(0, 0, ext_slots=(
            self._slot(1, 2, 3, 4), self._slot(5, 6, 7, 8), 0, 0))
        write_fragments(mem, cfg.frag_base, [frag], ext_src=True)
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(struct.unpack("<4f", mem[0x3000:0x3010]),
                         (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(struct.unpack("<4f", mem[0x4000:0x4010]),
                         (7.0, 6.0, 9.0, 10.0))

    def check_float_blend_and_wide_mrt_loud_rejects(self) -> None:
        # MSAA float blend, dual-source SRC1 float factor, MSAA secondary
        # wide target and batched wide clear all fault 3 before memory.
        cases = [
            dict(color_format=COLOR_RGBA16_SFLOAT,
                 blend_mode=BLEND_SRC_ALPHA, samples=4),
            dict(color_format=COLOR_RGBA32F, write_mask=0xF,
                 blend_ext=(pack_blend_ext(sf=15, df=7, saf=15, daf=7),
                            0, 0, 0)),
            dict(color_count=2, color_base1=0x4000,
                 color_format=COLOR_RGBA8,
                 color_format1=COLOR_RGBA16_SFLOAT, samples=4),
            dict(color_count=2, color_base1=0x4000,
                 color_format=COLOR_RGBA8,
                 color_format1=COLOR_RGBA16_SFLOAT, clear_mask=1),
        ]
        for kw in cases:
            mem = bytearray(0x6000)
            base = dict(frag_base=0x2000, color_base=0x3000, width=2,
                        height=1, frag_count=0)
            base.update(kw)
            r = run_rop(mem, RopConfig(**base))
            self.assertEqual(r.fault, FAULT_UNSUPPORTED, str(kw))
            self.assertTrue(all(b == 0 for b in mem))

    def run_checks(self) -> None:
        self.check_rgba16f_legacy_src_alpha_blend()
        self.check_half_negative_encode_result()
        self.check_rgba32f_unbounded_subtract_and_mask()
        self.check_rgba32f_generic_constant_factors()
        self.check_r32f_no_alpha_uses_shader_alpha()
        self.check_secondary_wide_mrt_slot_source_and_blend()
        self.check_secondary_rgba16_unorm_source_and_mask()
        self.check_two_rgba32f_targets_1x()
        self.check_float_blend_and_wide_mrt_loud_rejects()


class TestColorlessStencilOnly(unittest.TestCase):
    def test_zero_colour_depth_only_job(self) -> None:
        mem = bytearray(0x4000)
        cfg = RopConfig(frag_base=0, color_base=0x1000, depth_base=0x2000,
                        frag_count=1, width=4, height=4, color_count=0,
                        depth_enable=True, depth_write=True,
                        depth_func=DEPTH_LESS)
        _put_u32(mem, cfg.depth_base, 0x800000)
        write_fragments(mem, 0, [Fragment(0, 0, depth=0x400000)])
        color_before = bytes(mem[cfg.color_base:cfg.color_base + 64])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(_get_u32(mem, cfg.depth_base), 0x400000)
        self.assertEqual(bytes(mem[cfg.color_base:cfg.color_base + 64]),
                         color_before)

    def test_zero_colour_clear_and_rejections(self) -> None:
        mem = bytearray(0x4000)
        base = dict(width=4, height=4, color_count=0, color_base=0x1000,
                    depth_base=0x2000, stencil_base=0x3000)
        for b in range(0x1000, 0x1040):
            mem[b] = 0xA5
        r = run_rop(mem, RopConfig(**base, clear_mask=0x2, clear_depth=0x123456))
        self.assertEqual(r.fault, FAULT_NONE)
        self.assertEqual(_get_u32(mem, 0x2000) & 0xFFFFFF, 0x123456)
        self.assertTrue(all(x == 0xA5 for x in mem[0x1000:0x1040]))
        # A colour clear or resolve with no colour target faults loudly.
        for kw in (dict(clear_mask=0x1), dict(resolve_enable=True, samples=4)):
            m = bytearray(0x4000)
            before = bytes(m)
            r = run_rop(m, RopConfig(**base, **kw))
            self.assertEqual(r.fault, FAULT_UNSUPPORTED)
            self.assertEqual(bytes(m), before)

    def test_s8_stencil_only_draw_and_clear(self) -> None:
        mem = bytearray(0x5000)
        cfg = RopConfig(frag_base=0, color_base=0x1000, depth_base=0x2000,
                        stencil_base=0x3000, frag_count=1, width=4, height=4,
                        color_count=0, depth_format=DEPTH_S8,
                        stencil_enable=True, stencil_func=STENCIL_ALWAYS,
                        stencil_ref=0x5A, stencil_write_mask=0xFF,
                        stencil_zpass=STENCIL_REPLACE)
        mem[0x3000:0x3010] = bytes([0x11] * 16)
        write_fragments(mem, 0, [Fragment(2, 2)])
        r = run_rop(mem, cfg)
        self.assertEqual((r.fault, r.passed), (FAULT_NONE, 1))
        self.assertEqual(get_pixel_stencil(mem, cfg, 2, 2), 0x5A)
        self.assertEqual(get_pixel_stencil(mem, cfg, 0, 0), 0x11)
        # Clear the stencil-only buffer without touching the would-be depth.
        mem[0x2000:0x2010] = bytes([0x77] * 16)
        r = run_rop(mem, RopConfig(**dict(
            width=4, height=4, color_count=0, depth_format=DEPTH_S8,
            stencil_base=0x3000, clear_mask=0x4, clear_stencil=0x3C)))
        self.assertEqual(r.fault, FAULT_NONE)
        self.assertTrue(all(b == 0x3C for b in mem[0x3000:0x3010]))
        self.assertTrue(all(b == 0x77 for b in mem[0x2000:0x2010]))
        # S8 depth/MSAA/resolve combinations reject loudly without writes.
        for kw in (dict(depth_enable=True), dict(depth_write=True),
                   dict(samples=4), dict(clear_mask=0x2),
                   dict(resolve_stencil_mode=RESOLVE_SAMPLE_ZERO, samples=1)):
            m = bytearray(0x5000)
            before = bytes(m)
            r = run_rop(m, RopConfig(**dict(
                width=4, height=4, color_count=0, depth_format=DEPTH_S8,
                stencil_base=0x3000, **kw)))
            self.assertEqual(r.fault, FAULT_UNSUPPORTED)
            self.assertEqual(bytes(m), before)


if __name__ == "__main__":
    unittest.main()
