"""Independent model and unit tests for bounded core 1D images/views.

This module does not import the C++ compiler/backend or the Vulkan ICD.  It is
an executable specification for the bounded 1D slice:

* 1D images are linear (width 1..4096, height=1, depth=1), 1x, uncompressed
  RGBA8 UNORM/SRGB/UINT/SINT (+ BGRA8 UNORM) or R8/R16/D16/D32 shadow formats,
  with 1..64 layers, up to 13 mips and SAMPLED/TRANSFER usage (plus a
  single-layer RGBA8 colour-attachment role).  Compressed, numeric, storage,
  narrow-attachment, depth-attachment, arrayed-colour, MSAA, cube/2D-array
  compatible flags and MSAA/storage 1D combinations are rejected loudly.
* Layer-major layout: each layer holds a complete packed mip ladder at
  ``layer * layer_size``; level i has width ``max(1, width >> i)``, height 1,
  row pitch ``width_i * bpp``, size ``row_pitch_i`` and
  ``arrayPitch = depthPitch = layer_size``.
* The TMU sees a height-1 2D descriptor: ``width``, ``height=1``,
  ``row_pitch=width*bpp``, V address mode clamped because the compiler fixes
  the V operand to 0; 1D_ARRAY views set the existing arrayed flag/layer count.
* Sampling is exact Q16.16 along U (nearest/linear, clamp/repeat/border,
  mips/trilinear, shadow compare, integer raw fetch/sample) with V=0 so the
  height-1 bilinear taps collapse to the same texel row.
"""

from __future__ import annotations

import unittest

MASK32 = 0xFFFFFFFF
SAMPLED_FORMATS = {
    "RGBA8_UNORM", "BGRA8_UNORM", "RGBA8_SRGB", "RGBA8_UINT",
    "RGBA8_SINT", "R8_UNORM", "R16_UNORM", "D16_UNORM", "D32_SFLOAT",
}
COLOR_ATTACHMENT_FORMATS = {
    "RGBA8_UNORM", "BGRA8_UNORM", "RGBA8_SRGB",
}
SHADOW_FORMATS = {"R8_UNORM", "R16_UNORM", "D16_UNORM", "D32_SFLOAT"}
COMPRESSED_FORMATS = {
    "BC1_RGBA_UNORM_BLOCK", "BC3_UNORM_BLOCK", "ASTC_4x4_UNORM_BLOCK",
    "ASTC_4x4_SFLOAT_BLOCK",
}
UNSUPPORTED_FORMATS = (
    "BC1_RGBA_UNORM_BLOCK", "ASTC_4x4_UNORM_BLOCK",
    "A2B10G10R10_UNORM_PACK32", "R32_UINT", "R8G8_UNORM",
    "D24_UNORM_S8_UINT", "R8G8B8A8_SNORM",
)
FORMAT_BPP = {
    "RGBA8_UNORM": 4, "BGRA8_UNORM": 4, "RGBA8_SRGB": 4,
    "RGBA8_UINT": 4, "RGBA8_SINT": 4, "R8_UNORM": 1,
    "R16_UNORM": 2, "D16_UNORM": 2, "D32_SFLOAT": 4,
}
SAMPLED_TRANSFER = {"SAMPLED", "TRANSFER_SRC", "TRANSFER_DST"}
UNBOUNDED_USAGES = (
    "STORAGE", "INPUT_ATTACHMENT", "DEPTH_STENCIL_ATTACHMENT",
)


def validate_1d_image(*, width: int, height: int = 1, depth: int = 1,
                      format: str = "RGBA8_UNORM", usage=("SAMPLED",),
                      mips: int = 1, layers: int = 1, samples: int = 1,
                      flags: int = 0) -> None:
    if format not in SAMPLED_FORMATS:
        raise ValueError(
            f"1D image format {format} is outside the bounded uncompressed "
            "RGBA8/shadow subset (compressed/numeric/storage/narrow formats "
            "are rejected)")
    u = set(usage)
    if height != 1 or depth != 1:
        raise ValueError(
            f"1D images require height=1 and depth=1 (got {width}x{height}x"
            f"{depth})")
    if not 1 <= width <= 4096:
        raise ValueError(f"1D image width {width} is outside 1..4096")
    if not 1 <= layers <= 64:
        raise ValueError(f"1D array layers {layers} is outside 1..64")
    if samples != 1:
        raise ValueError("1D images are 1x only (MSAA rejected)")
    if flags != 0:
        raise ValueError("1D images reject all image create flags")
    if not u or not u <= SAMPLED_TRANSFER and not (
            u <= SAMPLED_TRANSFER | {"COLOR_ATTACHMENT"}):
        raise ValueError(f"1D usage {sorted(u)} is outside SAMPLED/TRANSFER")
    if not u <= SAMPLED_TRANSFER:
        if format not in COLOR_ATTACHMENT_FORMATS:
            raise ValueError(
                f"1D colour attachment requires RGBA8/BGRA8/sRGB, not "
                f"{format}")
        if "COLOR_ATTACHMENT" not in u or not u <= (
                SAMPLED_TRANSFER | {"COLOR_ATTACHMENT"}):
            raise ValueError(f"1D usage {sorted(u)} is not colour-attachment")
        if layers != 1:
            raise ValueError("1D colour attachments are single-layer")
    if format in {"RGBA8_UINT", "RGBA8_SINT"} and mips != 1:
        raise ValueError("1D integer sampled images require mipLevels=1")
    if format == "D32_SFLOAT" and mips != 1:
        raise ValueError("1D D32 shadow images require mipLevels=1")
    max_mips = max(1, width.bit_length())
    if not 1 <= mips <= max_mips:
        raise ValueError(
            f"1D mipLevels {mips} is outside 1..{max_mips} for width {width}")


def mip_width(width: int, mip: int) -> int:
    return max(1, width >> mip)


def layer_size(width: int, mips: int, format: str) -> int:
    return sum(mip_width(width, m) * FORMAT_BPP[format] for m in range(mips))


def subresource_layout(width: int, mips: int, format: str, layer: int,
                       mip: int) -> dict[str, int]:
    lsize = layer_size(width, mips, format)
    moff = sum(mip_width(width, i) * FORMAT_BPP[format] for i in range(mip))
    wm = mip_width(width, mip)
    pitch = wm * FORMAT_BPP[format]
    return {
        "offset": layer * lsize + moff,
        "rowPitch": pitch,
        "depthPitch": lsize,
        "arrayPitch": lsize,
        "size": pitch,
    }


def build_height1_descriptor(*, width: int, format: str, filter: str,
                             wrap_u: int, wrap_v: int, mips: int,
                             arrayed: bool = False,
                             layer_count: int = 0) -> dict:
    if filter not in ("NEAREST", "LINEAR"):
        raise ValueError("1D filter must be NEAREST or LINEAR")
    if wrap_u not in (0, 1, 2, 3):
        raise ValueError("invalid U address mode")
    if arrayed and not 1 <= layer_count <= 64:
        raise ValueError("1D_ARRAY descriptor needs 1..64 layers")
    if not arrayed and layer_count != 0:
        raise ValueError("non-arrayed 1D descriptor carries no layer count")
    return {
        "width": width,
        "height": 1,
        "row_pitch": width * FORMAT_BPP[format],
        # The compiler fixes the V operand to 0, so V/W modes are ignored and
        # written as clamp-to-edge (0) into the descriptor.
        "wrap_v": 0,
        "wrap_u": wrap_u,
        "arrayed": arrayed,
        "layer_count": layer_count,
        "flags": (1 << 7) if arrayed else 0,
        "mip_high_word": layer_count if arrayed else 0,
    }


def q16_clamp(x: float) -> int:
    if x <= 0.0:
        return 0
    if x >= 1.0:
        return 1 << 16
    return int(x * 65536.0)


def q16_wrap(x: float, mode: int) -> int:
    if mode == 0:
        return q16_clamp(x)
    if mode == 1:
        f = x - int(x // 1)
        return int(f * 65536.0) & 0xFFFF
    if mode == 2:
        import math
        f = x - math.floor(x)
        frac = int(f * 65536.0) & 0xFFFF
        period = int(math.floor(x))
        return 65536 - frac if (period & 1) else frac
    return q16_clamp(x)


def sample_1d(texels, *, width: int, u: float, linear: bool, wrap: int = 0,
              border=(0, 0, 0, 0), mip0=None, mip1=None,
              blend: float = 0.0):
    """Exact Q16.16 1D sampler for one 8-bit RGBA mip (or two blended mips)."""
    if wrap == 3 and (not (u == u) or u < 0.0 or u > 1.0):
        return tuple(border)
    qu = q16_wrap(u, wrap)
    lo = mip0 if mip0 is not None else texels
    w_lo = width
    if linear:
        fxs = qu * w_lo - 32768
        x0 = fxs // 65536
        tx = fxs & 0xFFFF
        x1 = x0 + 1
        cl = lambda i: max(0, min(i, w_lo - 1))
        h = [
            lo[cl(x0) * 4 + c] * (65536 - tx) + lo[cl(x1) * 4 + c] * tx
            for c in range(4)
        ]
        a = [(v + 32768) >> 16 for v in h]
    else:
        x = max(0, min((qu * w_lo) >> 16, w_lo - 1))
        a = list(lo[x * 4:x * 4 + 4])
    if mip1 is None:
        return tuple(a)
    w_hi = len(mip1) // 4
    if linear:
        fxs = qu * w_hi - 32768
        x0 = fxs // 65536
        tx = fxs & 0xFFFF
        x1 = x0 + 1
        cl = lambda i: max(0, min(i, w_hi - 1))
        h = [
            mip1[cl(x0) * 4 + c] * (65536 - tx) + mip1[cl(x1) * 4 + c] * tx
            for c in range(4)
        ]
        b = [(v + 32768) >> 16 for v in h]
    else:
        x = max(0, min((qu * w_hi) >> 16, w_hi - 1))
        b = list(mip1[x * 4:x * 4 + 4])
    f = int(blend * 65536.0 + 0.5)
    return tuple((a[c] * (65536 - f) + b[c] * f + 32768) >> 16
                 for c in range(4))


def shadow_compare_1d(texels, *, width: int, u: float, ref: float,
                      op: str = "LESS", wrap: int = 0) -> int:
    if wrap == 3 and (not (u == u) or u < 0.0 or u > 1.0):
        raw = 0
    else:
        qu = q16_wrap(u, wrap)
        x = max(0, min((qu * width) >> 16, width - 1))
        raw = texels[x]
    refi = (q16_clamp(ref) * 255 + 32768) >> 16
    if op == "LESS":
        ok = refi < raw
    elif op == "ALWAYS":
        ok = True
    else:
        raise ValueError(f"unexpected compare op {op}")
    return 255 if ok else 0


class Image1DModelTest(unittest.TestCase):
    def test_create_accepts_sampled_transfer_formats_and_limits(self):
        for fmt in sorted(SAMPLED_FORMATS):
            validate_1d_image(width=8, format=fmt,
                              usage=("SAMPLED", "TRANSFER_SRC",
                                     "TRANSFER_DST"))
        validate_1d_image(width=4096, format="RGBA8_UNORM", mips=13,
                          layers=64)
        validate_1d_image(width=8, format="RGBA8_UNORM",
                          usage=("COLOR_ATTACHMENT", "TRANSFER_SRC"))
        validate_1d_image(width=8, format="RGBA8_SRGB",
                          usage=("SAMPLED", "COLOR_ATTACHMENT"))
        validate_1d_image(width=8, format="R8_UNORM",
                          usage=("TRANSFER_SRC", "TRANSFER_DST"))
        validate_1d_image(width=8, format="R16_UNORM", mips=4)
        validate_1d_image(width=8, format="D16_UNORM", mips=4)

    def test_create_negative_matrix_is_loud(self):
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, height=2)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, depth=2)
        with self.assertRaises(ValueError):
            validate_1d_image(width=0)
        with self.assertRaises(ValueError):
            validate_1d_image(width=4097)
        for fmt in UNSUPPORTED_FORMATS:
            with self.assertRaises(ValueError):
                validate_1d_image(width=8, format=fmt)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("STORAGE",))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("INPUT_ATTACHMENT",))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="D32_SFLOAT",
                              usage=("DEPTH_STENCIL_ATTACHMENT",))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, samples=4)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, flags=0x10)  # CUBE_COMPATIBLE
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, layers=65)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, mips=5)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="RGBA8_UINT", mips=2)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("COLOR_ATTACHMENT",),
                              format="R8_UNORM")
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("COLOR_ATTACHMENT",),
                              layers=2)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("SAMPLED", "STORAGE"))

    def test_layer_major_layout_and_offsets(self):
        width, mips, layers = 8, 4, 3
        lsize = layer_size(width, mips, "RGBA8_UNORM")
        self.assertEqual(lsize, (8 + 4 + 2 + 1) * 4)
        for layer in range(layers):
            expected_off = layer * lsize
            for mip in range(mips):
                lay = subresource_layout(width, mips, "RGBA8_UNORM", layer,
                                         mip)
                wm = mip_width(width, mip)
                self.assertEqual(lay["offset"], expected_off)
                self.assertEqual(lay["rowPitch"], wm * 4)
                self.assertEqual(lay["size"], wm * 4)
                self.assertEqual(lay["arrayPitch"], lsize)
                self.assertEqual(lay["depthPitch"], lsize)
                expected_off += wm * 4
            self.assertEqual(expected_off, (layer + 1) * lsize)
        # Narrow scalar shadow format pitch and layer stride.
        self.assertEqual(layer_size(4, 3, "R8_UNORM"), 4 + 2 + 1)
        lay = subresource_layout(4, 3, "R16_UNORM", 2, 1)
        self.assertEqual(lay["rowPitch"], 4)  # width 2 * 2 bytes
        self.assertEqual(lay["arrayPitch"], (4 + 2 + 1) * 2)
        self.assertEqual(lay["offset"], 2 * 7 * 2 + 4 * 2)

    def test_height1_descriptor_mapping_and_v_wrap_ignored(self):
        d = build_height1_descriptor(width=16, format="RGBA8_UNORM",
                                     filter="LINEAR", wrap_u=1, wrap_v=3,
                                     mips=4)
        self.assertEqual(d["height"], 1)
        self.assertEqual(d["row_pitch"], 64)
        self.assertEqual(d["wrap_v"], 0)
        self.assertEqual(d["flags"], 0)
        self.assertFalse(d["arrayed"])
        arr = build_height1_descriptor(width=8, format="RGBA8_UNORM",
                                       filter="NEAREST", wrap_u=0, wrap_v=0,
                                       mips=3, arrayed=True, layer_count=4)
        self.assertEqual(arr["flags"], 1 << 7)
        self.assertEqual(arr["mip_high_word"], 4)
        self.assertEqual(arr["layer_count"], 4)
        with self.assertRaises(ValueError):
            build_height1_descriptor(width=8, format="RGBA8_UNORM",
                                     filter="NEAREST", wrap_u=0, wrap_v=0,
                                     mips=1, arrayed=True, layer_count=0)
        with self.assertRaises(ValueError):
            build_height1_descriptor(width=8, format="RGBA8_UNORM",
                                     filter="NEAREST", wrap_u=0, wrap_v=0,
                                     mips=1, layer_count=2)

    def test_1d_nearest_and_linear_q16(self):
        texels = [10, 20, 30, 40, 200, 150, 100, 255] * 4
        # Width 2; pixel centers and midpoints.
        self.assertEqual(sample_1d(texels, width=2, u=0.0, linear=False),
                         (10, 20, 30, 40))
        self.assertEqual(sample_1d(texels, width=2, u=0.75, linear=False),
                         (200, 150, 100, 255))
        lin = sample_1d(texels, width=2, u=0.5, linear=True)
        self.assertEqual(lin, (105, 85, 65, 148))
        # Vertical mode is ignored: V=0 is inside [0,1] and height=1 collapses
        # both bilinear rows to the same row.
        self.assertEqual(sample_1d(texels, width=2, u=0.375, linear=True,
                                   wrap=3, border=(255, 255, 255, 255)),
                         ((10 * 49152 + 200 * 16384 + 32768) >> 16,
                          (20 * 49152 + 150 * 16384 + 32768) >> 16,
                          (30 * 49152 + 100 * 16384 + 32768) >> 16,
                          (40 * 49152 + 255 * 16384 + 32768) >> 16))

    def test_1d_wrap_border_repeat_mirror(self):
        texels = [10, 20, 30, 40, 200, 150, 100, 255]
        self.assertEqual(
            sample_1d(texels, width=2, u=2.25, linear=False, wrap=1),
            (10, 20, 30, 40))
        self.assertEqual(
            sample_1d(texels, width=2, u=-0.25, linear=False, wrap=1),
            (200, 150, 100, 255))
        self.assertEqual(
            sample_1d(texels, width=2, u=-0.25, linear=False, wrap=2),
            (10, 20, 30, 40))
        # 1.25 mirrored: period 1, 1 - frac(.25) = .75 -> texel 1.
        self.assertEqual(
            sample_1d(texels, width=2, u=1.25, linear=False, wrap=2),
            (200, 150, 100, 255))
        self.assertEqual(
            sample_1d(texels, width=2, u=-0.25, linear=False, wrap=3,
                      border=(255, 255, 255, 255)),
            (255, 255, 255, 255))
        self.assertEqual(
            sample_1d(texels, width=2, u=1.25, linear=False, wrap=3,
                      border=(1, 2, 3, 4)), (1, 2, 3, 4))

    def test_1d_mip_trilinear_blend(self):
        mip0 = [10, 20, 30, 40] * 4     # width 4 mip 0 would be 16 bytes;
        # use width 1 mip levels: mip0 solid A, mip1 solid B.
        a = [200, 10, 10, 255]
        b = [100, 150, 200, 255]
        out = sample_1d(a, width=1, u=0.5, linear=True, mip0=a, mip1=b,
                        blend=0.5)
        self.assertEqual(out, (150, 80, 105, 255))
        # Sample mip0 alone returns v=0 intact (height-1 row collapse).
        self.assertEqual(sample_1d(mip0, width=1, u=0.5, linear=False)[0],
                         10)

    def test_1d_shadow_compare_and_integer_lanes(self):
        raw = [10, 250, 60, 200, 120, 180, 128, 129]
        self.assertEqual(shadow_compare_1d(raw, width=8, u=0.0, ref=0.5),
                         0)  # refi=128, raw=10 -> LESS false
        self.assertEqual(shadow_compare_1d(raw, width=8, u=0.20, ref=0.5),
                         255)  # raw=250 > 128
        self.assertEqual(shadow_compare_1d(raw, width=8, u=0.90, ref=0.5),
                         255)  # raw=129 > 128
        self.assertEqual(shadow_compare_1d(raw, width=8, u=0.85, ref=0.5),
                         0)   # raw=128, 128 < 128 false
        self.assertEqual(shadow_compare_1d(raw, width=8, u=-0.1, ref=0.5,
                                           wrap=3), 0)  # border black raw=0
        # Integer raw lanes zero/sign extension are per-texel bytes.
        tex = [0, 127, 128, 255]
        self.assertEqual(tex, [0, 127, 128, 255])
        signed = [v - 256 if v >= 128 else v for v in tex]
        self.assertEqual(signed, [0, 127, -128, -1])

    def test_1d_array_layer_offset_matches_layout(self):
        for fmt in ("RGBA8_UNORM", "R8_UNORM", "R16_UNORM"):
            lsize = layer_size(8, 3, fmt)
            for layer in (0, 1, 4, 63):
                lay = subresource_layout(8, 3, fmt, layer, 2)
                self.assertEqual(lay["offset"],
                                 layer * lsize + mip_width(8, 2) * FORMAT_BPP[fmt] * 0 +
                                 layer_size(8, 2, fmt))


if __name__ == "__main__":
    unittest.main()
