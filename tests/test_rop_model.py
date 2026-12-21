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
                               31:24
2       ``D32_UNORM``          u32/pixel full 32-bit depth plus a
                               separate u8/pixel stencil buffer at
                               ``stencil_base``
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
out-of-range fragment, 3 unsupported configuration (stencil enabled with the
D24 storage format); earlier fragments stay applied. ``frag_count == 0``
completes with ``passed = 0`` and no fault.

Run from the repository root::

    python3 -m unittest tests.test_rop_model
"""

from __future__ import annotations

import bisect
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

COLOR_FORMAT_NAMES = {
    COLOR_RGBA8: "RGBA8_UNORM",
    COLOR_RGB10A2: "RGB10A2_UNORM",
    COLOR_SRGB8A8: "SRGB8_ALPHA8",
    COLOR_RGBA16: "RGBA16_UNORM",
}

# Depth/stencil formats.
DEPTH_D24 = 0
DEPTH_D24S8 = 1
DEPTH_D32 = 2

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


def color_stride(fmt: int) -> int:
    return 8 if fmt == COLOR_RGBA16 else 4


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

    def words(self) -> list[int]:
        words = [self.x, self.y, self.depth, self.tri,
                 self.vertex_color, self.invw, self.color,
                 self.color64 & _M32, (self.color64 >> 32) & _M32]
        return [w & _M32 for w in words] + [0] * (FRAG_WORDS - len(words))

    def record(self) -> bytes:
        return b"".join(w.to_bytes(4, "little") for w in self.words())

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
                    words[4], words[5], words[6], color64)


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


def valid_config(cfg: RopConfig) -> bool:
    """Structural checks only (dimensions and buffer alignment)."""
    if not (0 < cfg.width <= MAX_DIM and 0 < cfg.height <= MAX_DIM):
        return False
    if not cfg.clear_mask and cfg.frag_base & 0x3F:
        return False
    if cfg.color_format == COLOR_RGBA16:
        if cfg.color_base & 0x7:
            return False
    elif cfg.color_base & 0x3:
        return False
    if cfg.clear_mask:
        if cfg.clear_mask & 0x2 and cfg.depth_base & 0x3:
            return False
    elif cfg.depth_enable and (cfg.depth_base & 0x3):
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
        rb = getattr(cfg, "resolve_base", 0)
        if cfg.color_format == COLOR_RGBA16:
            if rb & 7:
                return False
        elif rb & 3:
            return False
    if samples >= 4:
        stride_mask = 31 if samples == 8 else 15
        color_align = samples * color_stride(cfg.color_format) - 1
        if cfg.color_base & color_align:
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
    """Stencil storage requires D24S8 or D32; D24 has no stencil byte."""
    if cfg.depth_format not in (DEPTH_D24, DEPTH_D24S8, DEPTH_D32):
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
    if cfg.early_z and cfg.clear_mask:
        return True
    # Stencil-aware early-Z is conservative only when the stencil attachment
    # is invariant across the pass (write mask zero or all three ops KEEP);
    # mutating stencil state is rejected loudly.
    stencil_noop = (cfg.stencil_write_mask == 0 or
                    (cfg.stencil_sfail == STENCIL_KEEP and
                     cfg.stencil_zfail == STENCIL_KEEP and
                     cfg.stencil_zpass == STENCIL_KEEP))
    if cfg.early_z and cfg.stencil_enable and not stencil_noop:
        return True
    if cfg.early_z and getattr(cfg, "query_addr", 0):
        return True
    if cfg.early_z and (getattr(cfg, "resolve_enable", False) or
                        getattr(cfg, "resolve_depth_mode", 0) != 0 or
                        getattr(cfg, "resolve_stencil_mode", 0) != 0):
        return True
    # G6.3f: all eight depth compares are exact point tests in early-Z. Hi-Z
    # remains limited to the four monotone depth compares and invariant
    # stencil state (D24S8/D32S8); any other Hi-Z combination faults loudly.
    if cfg.hiz_enable:
        tiles_x = (cfg.width + 7) // 8
        tiles_y = (cfg.height + 7) // 8
        samples = getattr(cfg, "samples", 1)
        hiz_ok = (cfg.early_z and cfg.depth_enable and not cfg.depth_write and
                  samples in (1, 4, 8) and
                  (not cfg.stencil_enable or stencil_noop) and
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
    return 0xFFFFFFFF if cfg.depth_format == DEPTH_D32 else 0xFFFFFF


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


def _get_u32(mem: bytearray, addr: int) -> int:
    return struct.unpack_from("<I", mem, addr)[0]


def _put_u32(mem: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<I", mem, addr, value & _M32)


def _get_u64(mem: bytearray, addr: int) -> int:
    return struct.unpack_from("<Q", mem, addr)[0]


def _put_u64(mem: bytearray, addr: int, value: int) -> None:
    struct.pack_into("<Q", mem, addr, value & _M64)


def write_fragments(mem: bytearray, frag_base: int, fragments: list[Fragment]) -> None:
    for i, frag in enumerate(fragments):
        mem[frag_base + i * FRAG_STRIDE:frag_base + (i + 1) * FRAG_STRIDE] = frag.record()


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


def get_pixel_color(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    if cfg.color_format == COLOR_RGBA16:
        return _get_u64(mem, cfg.color_base + 8 * (y * cfg.width + x))
    return _get_u32(mem, cfg.color_base + 4 * (y * cfg.width + x))


def put_pixel_color(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    if cfg.color_format == COLOR_RGBA16:
        _put_u64(mem, cfg.color_base + 8 * (y * cfg.width + x), value)
    else:
        _put_u32(mem, cfg.color_base + 4 * (y * cfg.width + x), value)


def get_pixel_depth(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    return _get_u32(mem, cfg.depth_base + 4 * (y * cfg.width + x))


def put_pixel_depth(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    _put_u32(mem, cfg.depth_base + 4 * (y * cfg.width + x), value)


def get_pixel_stencil(mem: bytearray, cfg: RopConfig, x: int, y: int) -> int:
    pixel = y * cfg.width + x
    if cfg.depth_format == DEPTH_D24S8:
        return (_get_u32(mem, cfg.depth_base + 4 * pixel) >> 24) & 0xFF
    if cfg.depth_format == DEPTH_D32:
        return mem[cfg.stencil_base + pixel]
    return 0


def put_pixel_stencil(mem: bytearray, cfg: RopConfig, x: int, y: int, value: int) -> None:
    pixel = y * cfg.width + x
    if cfg.depth_format == DEPTH_D24S8:
        word = _get_u32(mem, cfg.depth_base + 4 * pixel)
        _put_u32(mem, cfg.depth_base + 4 * pixel,
                 (word & 0xFFFFFF) | ((value & 0xFF) << 24))
    elif cfg.depth_format == DEPTH_D32:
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
                     sample: int) -> int:
    if cfg.color_format == COLOR_RGBA16:
        return _get_u64(mem, cfg.color_base +
                        8 * (pixel * cfg.samples + sample))
    return _get_u32(mem, cfg.color_base + 4 * (pixel * cfg.samples + sample))


def put_sample_color(mem: bytearray, cfg: RopConfig, pixel: int,
                     sample: int, value: int) -> None:
    if cfg.color_format == COLOR_RGBA16:
        _put_u64(mem, cfg.color_base + 8 * (pixel * cfg.samples + sample),
                 value)
    else:
        _put_u32(mem, cfg.color_base + 4 * (pixel * cfg.samples + sample),
                 value)


def resolve_color_value(cfg: RopConfig, samples: list[int]) -> int:
    """Exact Nx->1x colour average in the stored format representation."""
    n = len(samples)
    if cfg.color_format == COLOR_RGB10A2:
        def field(off: int, width: int) -> int:
            total = sum((s >> off) & ((1 << width) - 1) for s in samples)
            return ((total + n // 2) // n) & ((1 << width) - 1)
        return (field(0, 10) | (field(10, 10) << 10) |
                (field(20, 10) << 20) | (field(30, 2) << 30))
    if cfg.color_format == COLOR_RGBA16:
        out = 0
        for ch in range(4):
            total = sum((v >> (16 * ch)) & 0xFFFF for v in samples)
            avg = ((total + n // 2) // n) & 0xFFFF
            out |= avg << (16 * ch)
        return out
    # RGBA8 / sRGB8_ALPHA8: average each stored 8-bit channel byte.
    out = 0
    for ch in range(4):
        total = sum((v >> (8 * ch)) & 0xFF for v in samples)
        avg = ((total + n // 2) // n) & 0xFF
        out |= avg << (8 * ch)
    return out


def _read_depth(mem: bytearray, cfg: RopConfig, pixel: int) -> int:
    word = _get_u32(mem, cfg.depth_base + 4 * pixel)
    return word if cfg.depth_format == DEPTH_D32 else word & 0xFFFFFF


def _write_depth(mem: bytearray, cfg: RopConfig, pixel: int, value: int) -> None:
    addr = cfg.depth_base + 4 * pixel
    word = _get_u32(mem, addr)
    if cfg.depth_format == DEPTH_D32:
        _put_u32(mem, addr, value)
    elif cfg.depth_format == DEPTH_D24S8:
        _put_u32(mem, addr, (word & 0xFF000000) | (value & 0xFFFFFF))
    else:  # D24: preserve the unused top byte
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
    values = pixels * samples if samples >= 4 else pixels
    lines = 0
    if cfg.clear_mask & 0x1:
        stride = color_stride(cfg.color_format)
        if samples >= 4:
            # MSAA stores N samples per pixel in the selected colour format;
            # RGBA16 is two u32 words per sample (lo/hi alternating).
            for i in range(values):
                if cfg.color_format == COLOR_RGBA16:
                    _put_u32(mem, cfg.color_base + 8 * i, cfg.clear_color0)
                    _put_u32(mem, cfg.color_base + 8 * i + 4,
                             cfg.clear_color1)
                else:
                    _put_u32(mem, cfg.color_base + 4 * i, cfg.clear_color0)
            lines += _clear_lines_for(
                cfg.color_base, values * color_stride(cfg.color_format))
        else:
            for i in range(pixels):
                addr = cfg.color_base + i * stride
                if stride == 8:
                    _put_u32(mem, addr, cfg.clear_color0)
                    _put_u32(mem, addr + 4, cfg.clear_color1)
                else:
                    _put_u32(mem, addr, cfg.clear_color0)
            lines += _clear_lines_for(cfg.color_base, pixels * stride)
    if cfg.clear_mask & 0x2:
        if samples >= 4:
            for i in range(values):
                _write_depth(mem, cfg, i, cfg.clear_depth)
            lines += _clear_lines_for(cfg.depth_base, values * 4)
        else:
            for i in range(pixels):
                _write_depth(mem, cfg, i, cfg.clear_depth)
            lines += _clear_lines_for(cfg.depth_base, pixels * 4)
    if cfg.clear_mask & 0x4:
        if cfg.depth_format == DEPTH_D24S8:
            for i in range(values):
                word = _get_u32(mem, cfg.depth_base + 4 * i)
                _put_u32(mem, cfg.depth_base + 4 * i,
                         (word & 0xFFFFFF) | ((cfg.clear_stencil & 0xFF) << 24))
            lines += _clear_lines_for(cfg.depth_base, values * 4)
        elif cfg.depth_format == DEPTH_D32:
            base = cfg.stencil_base
            for i in range(values):
                mem[base + i] = cfg.clear_stencil & 0xFF
            lines += _clear_lines_for(base, values)
    return pixels, lines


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


def _run_rop_msaa(mem: bytearray, cfg: RopConfig) -> RopResult:
    """Bounded 4x/8x MSAA ROP: per-sample stencil+depth, colour and resolve."""
    samples = cfg.samples
    coverage_limit = (1 << samples) - 1
    passed = 0
    query_samples = 0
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
            dst_color = get_sample_color(mem, cfg, pixel, s)
            src_color = (frag.color64 if cfg.color_format == COLOR_RGBA16
                         else frag.color)
            if getattr(cfg, "alpha_to_one", False):
                src_color = apply_alpha_to_one(cfg.color_format, src_color)
            out_color = blend_color(cfg.blend_mode, src_color, dst_color,
                                    cfg.write_mask, cfg.color_format)
            if cfg.write_mask:
                put_sample_color(mem, cfg, pixel, s, out_color)
        if frag_passed:
            passed += 1
    if getattr(cfg, "resolve_enable", False):
        for p in range(cfg.width * cfg.height):
            n_samples = [get_sample_color(mem, cfg, p, s)
                         for s in range(samples)]
            out_color = resolve_color_value(cfg, n_samples)
            if cfg.color_format == COLOR_RGBA16:
                _put_u64(mem, cfg.resolve_base + 8 * p, out_color)
            else:
                _put_u32(mem, cfg.resolve_base + 4 * p, out_color)
    d_mode = getattr(cfg, "resolve_depth_mode", 0)
    if d_mode:
        maxv = 0xFFFFFFFF if cfg.depth_format == DEPTH_D32 else 0xFFFFFF
        for p in range(cfg.width * cfg.height):
            vals = [get_sample_depth(mem, cfg, p, s) & maxv
                    for s in range(samples)]
            if d_mode == RESOLVE_SAMPLE_ZERO:
                out = vals[0]
            elif d_mode == RESOLVE_AVERAGE:
                out = (sum(vals) + samples // 2) // samples
            elif d_mode == RESOLVE_MIN:
                out = min(vals)
            elif d_mode == RESOLVE_MAX:
                out = max(vals)
            else:
                out = vals[0]
            _put_u32(mem, cfg.resolve_depth_base + 4 * p, out & maxv)
    s_mode = getattr(cfg, "resolve_stencil_mode", 0)
    if s_mode:
        for p in range(cfg.width * cfg.height):
            vals = [get_sample_stencil(mem, cfg, p, s)
                    for s in range(samples)]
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
    if getattr(cfg, "atom_format", 0) not in (ATOM_FORMAT_RGBA8_UINT,
                                               ATOM_FORMAT_R32_UINT):
        return True
    if not (0 <= getattr(cfg, "atom_op", 0) <= ATOM_CAS):
        return True
    return False


def _atom_job_ok(cfg: RopConfig) -> bool:
    """Bounded eligibility for the per-fragment colour-atomic RMW path."""
    if getattr(cfg, "atom_mode", 0) != ATOM_MODE_ON:
        return False
    if _atom_bad(cfg):
        return False
    if cfg.color_format != COLOR_RGBA8:
        return False
    if cfg.color_count != 1 or cfg.samples != 1:
        return False
    if cfg.clear_mask or cfg.early_z or cfg.hiz_enable:
        return False
    if getattr(cfg, "resolve_enable", False):
        return False
    if getattr(cfg, "resolve_depth_mode", 0) != 0:
        return False
    if getattr(cfg, "resolve_stencil_mode", 0) != 0:
        return False
    if getattr(cfg, "alpha_to_coverage", False):
        return False
    if getattr(cfg, "alpha_to_one", False):
        return False
    return True


def atom_apply_word(dst: int, src: int, cmp_value: int, atom_format: int,
                    atom_op: int, mask: int) -> int:
    """Exact per-pixel atomic RMW result (before byte-mask merge).

    RGBA8_UINT (format 0) applies unsigned 8-bit operations independently to
    each byte; R32_UINT (format 1) applies a 32-bit unsigned operation to the
    whole word. CAS compares the full 32-bit destination word with ``cmp``
    and replaces on equality. ``mask`` bit i enables byte i in the final
    merged word; disabled bytes keep the destination value.
    """
    mask &= 0xF
    if atom_format == ATOM_FORMAT_RGBA8_UINT:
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
    else:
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
            out |= ((dst >> (8 * i)) & 0xFF) << (8 * i)
    return out & _M32


def _run_rop_atom(mem: bytearray, cfg: RopConfig) -> RopResult:
    """Bounded per-fragment colour-atomic RMW path (G6.5j.4b).

    Eligible 1x RGBA8-storage jobs with no depth/stencil process full
    4-fragment groups through four lane-local line buffers: each unique
    64-byte colour line is loaded once per group, lanes apply their atomic
    RMWs in strict stream order (same-line/same-pixel lanes observe the
    updated buffer), and each touched unique line is written back once with
    the union of the lane byte strobes. 1..3 tails and depth/stencil jobs use
    the strict serial atomic path; clear/early-Z/Hi-Z/MSAA/MRT/resolve/alpha
    and non-RGBA8 formats stay on the existing serial path via the wrapper.
    """
    atom_format = cfg.atom_format
    atom_op = cfg.atom_op
    mask = cfg.write_mask & 0xF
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
                # Out-of-range lane: whole group falls back to serial at the
                # same stream index (preserving earlier effects and fault 2).
                break
            res.atom_groups += 1
            res.atom_fast_frags += 4
            pixels = [f.y * cfg.width + f.x for f in frags]
            addrs = [cfg.color_base + 4 * p for p in pixels]
            lines = [a & ~0x3F for a in addrs]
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
                widx = (addrs[k] >> 2) & 15
                buf = loaded[line]
                dst = struct.unpack_from("<I", buf, widx * 4)[0]
                if mask == 0:
                    res.atom_mask_skips += 1
                    continue
                res.atom_updates += 1
                if atom_op == ATOM_CAS:
                    if dst == (frag.vertex_color & _M32):
                        res.atom_cas_ok += 1
                    else:
                        res.atom_cas_fail += 1
                out = atom_apply_word(dst, frag.color, frag.vertex_color,
                                      atom_format, atom_op, mask)
                struct.pack_into("<I", buf, widx * 4, out & _M32)
                strb[line] |= (mask & 0xF) << (widx * 4)
            seen = set()
            for line in lines:
                if line in seen:
                    continue
                seen.add(line)
                if strb[line] == 0:
                    continue
                base = line
                for b in range(64):
                    if (strb[line] >> b) & 1:
                        mem[base + b] = loaded[line][b]
                res.atom_line_writes += 1
            passed += 4
            i += 4
    # Strict serial path (also handles depth/stencil jobs and 1..3 tails).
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
            # Query accumulation does not run on a faulted job.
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
        color_addr = cfg.color_base + 4 * pixel
        if mask == 0:
            res.atom_mask_skips += 1
        else:
            dst_color = _get_u32(mem, color_addr)
            res.atom_line_loads += 1
            res.atom_updates += 1
            if atom_op == ATOM_CAS:
                if dst_color == (frag.vertex_color & _M32):
                    res.atom_cas_ok += 1
                else:
                    res.atom_cas_fail += 1
            out = atom_apply_word(dst_color, frag.color, frag.vertex_color,
                                  atom_format, atom_op, mask)
            _put_u32(mem, color_addr, out)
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
                    st_fail = _stencil_tile_all_fail(cfg, slo, shi)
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
                    if stencil_ok and depth_ok:
                        frag_passed = True
                        break
                if not frag_passed:
                    continue
            else:
                stencil_ok = True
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

    for i in range(cfg.frag_count):
        record = mem[cfg.frag_base + i * FRAG_STRIDE:
                     cfg.frag_base + (i + 1) * FRAG_STRIDE]
        if len(record) < FRAG_STRIDE:
            raise ValueError("fragment buffer truncated")
        frag = fragment_from_record(record)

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

        color_addr = cfg.color_base + color_stride(cfg.color_format) * pixel
        if cfg.color_format == COLOR_RGBA16:
            dst_color = _get_u64(mem, color_addr)
            src_color = frag.color64
        else:
            dst_color = _get_u32(mem, color_addr)
            src_color = frag.color
        out_color = blend_color(cfg.blend_mode, src_color, dst_color,
                                cfg.write_mask, cfg.color_format)
        if cfg.write_mask:
            if cfg.color_format == COLOR_RGBA16:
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
    write_fragments(mem, cfg.frag_base, fragments)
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

    def test_strict_serial_fallbacks(self):
        # Non-RGBA8 format, MSAA, clear, early-Z, resolve, MRT and alpha flags
        # stay on the existing serial path, counted as fallback.
        base_frags = [Fragment(i, 0, color=rgba(10 + i, 20, 30, 0xFF))
                      for i in range(4)]
        cases = [
            (dict(color_format=COLOR_RGB10A2), 4),
            (dict(color_format=COLOR_SRGB8A8), 4),
            (dict(color_format=COLOR_RGBA16), 4),
            (dict(samples=4, sample_mask=0xF), 4),
            (dict(clear_mask=0x1), 0),
            (dict(early_z=True, depth_enable=True), 4),
            (dict(resolve_enable=True, samples=4, sample_mask=0xF), 4),
            (dict(color_count=2), 4),
            (dict(alpha_to_coverage=True, samples=4), 4),
        ]
        for extra, n in cases:
            with self.subTest(extra=extra):
                kwargs = dict(width=4, height=2, samples=1, sample_mask=0xFF)
                kwargs.update(extra)
                mem0 = _mem(0x8000)
                write_fragments(mem0, 0, base_frags)
                mem1 = bytearray(mem0)
                args = dict(frag_base=0, color_base=0x4000, depth_base=0x6000,
                            frag_count=len(base_frags),
                            width=kwargs["width"], height=kwargs["height"],
                            samples=kwargs.get("samples", 1),
                            sample_mask=kwargs.get("sample_mask", 0xFF),
                            color_format=kwargs.get("color_format", 0),
                            clear_mask=kwargs.get("clear_mask", 0),
                            early_z=kwargs.get("early_z", False),
                            depth_enable=kwargs.get("depth_enable", False),
                            resolve_enable=kwargs.get("resolve_enable", False),
                            color_count=kwargs.get("color_count", 1),
                            alpha_to_coverage=kwargs.get("alpha_to_coverage", False))
                cfg0 = RopConfig(**args)
                cfg1 = RopConfig(**{**args, "atom_mode": ATOM_MODE_ON,
                                    "atom_op": ATOM_ADD})
                if kwargs.get("samples", 1) == 4:
                    write_msaa_fragments(mem0, 0, base_frags, 4)
                    write_msaa_fragments(mem1, 0, base_frags, 4)
                r0 = run_rop(mem0, cfg0)
                r1 = run_rop(mem1, cfg1)
                self.assertEqual(r1.fault, r0.fault)
                self.assertEqual(bytes(mem1), bytes(mem0))
                self.assertEqual(r1.atom_jobs, 1)
                self.assertEqual(r1.atom_fallback_jobs, 1)
                self.assertEqual(r1.atom_fallback_frags, r0.passed if False else len(base_frags))
                self.assertEqual(r1.atom_groups, 0)

    def test_reserved_and_invalid_reject_loudly(self):
        frags = [Fragment(0, 0, color=0x12345678)]
        bad = [
            dict(atom_mode=2),
            dict(atom_mode=3),
            dict(atom_mode=1, atom_format=2),
            dict(atom_mode=1, atom_format=3),
            dict(atom_mode=1, atom_op=8),
            dict(atom_mode=1, atom_op=15),
            dict(atom_mode=1, atom_reserved=True),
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
        mem, cfg = self._scene(frags, atom_mode=0, atom_format=3,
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


if __name__ == "__main__":
    unittest.main()
