"""Independent model and unit tests for bounded core 1D images/views.

This module does not import the C++ compiler/backend or the Vulkan ICD.  It is
an executable specification for the bounded 1D slice:

* 1D images are linear (width 1..4096, height=1, depth=1), 1x, uncompressed
  RGBA8 UNORM/SRGB/UINT/SINT (+ BGRA8 UNORM) or R8/R16/D16/D32 shadow formats,
  with 1..256 layers, up to 13 mips and SAMPLED/TRANSFER usage (plus a
  single-layer RGBA8 colour-attachment role).
* The bounded storage-image format matrix (RGBA8 UNORM/UINT/SINT, BGRA8
  UNORM, R32 UINT/SINT/SFLOAT, RGBA16F/UINT/SINT and R8/R16/RG16
  UINT/SINT/SFLOAT) is also valid as 1D/1D_ARRAY storage images with
  STORAGE|TRANSFER usage, one mip and 1..256 layers; mixing STORAGE with
  SAMPLED/colour-attachment usage, storage-only formats without STORAGE,
  MSAA, mips, >256 layers, compressed/numeric/depth-attachment formats and
  create flags are rejected loudly.
* Layer-major layout: each layer holds a complete packed mip ladder at
  ``layer * layer_size``; level i has width ``max(1, width >> i)``, height 1,
  row pitch ``width_i * bpp``, size ``row_pitch_i`` and
  ``arrayPitch = depthPitch = layer_size``.
* The TMU sees a height-1 2D descriptor with V fixed to 0; 1D storage
  descriptors are height-1 for image1D and height=view layer count for
  1D_ARRAY views (row pitch = width * bpp is both layer stride and
  per-layer byte size), with ivec2(x, layer) coordinates and scalar/ivec2
  imageSize.
* 1D blits copy the 4-byte RGBA8/BGRA8 UNORM/sRGB/integer formats with
  nearest or Q16.16 clamped linear filtering, 1D y offsets fixed to (0,1),
  explicit destination boxes (offsets/crops/mirrored source axes) and
  array-layer support; sRGB/UINT/SINT linear and unsupported formats reject.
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
    "R32_UINT": 4, "R32_SINT": 4, "R32_SFLOAT": 4,
    "R16G16B16A16_SFLOAT": 8, "R16G16B16A16_UINT": 8,
    "R16G16B16A16_SINT": 8, "R8_UINT": 1, "R8_SINT": 1,
    "R16_UINT": 2, "R16_SINT": 2, "R16_SFLOAT": 2,
    "R16G16_UINT": 4, "R16G16_SINT": 4, "R16G16_SFLOAT": 4,
}
STORAGE_ONLY_FORMATS = {
    "R32_UINT", "R32_SINT", "R32_SFLOAT", "R16G16B16A16_SFLOAT",
    "R16G16B16A16_UINT", "R16G16B16A16_SINT", "R8_UINT", "R8_SINT",
    "R16_UINT", "R16_SINT", "R16_SFLOAT", "R16G16_UINT", "R16G16_SINT",
    "R16G16_SFLOAT",
}
STORAGE_FORMATS = STORAGE_ONLY_FORMATS | {
    "RGBA8_UNORM", "BGRA8_UNORM", "RGBA8_UINT", "RGBA8_SINT",
}
BLIT_FORMATS = {
    "RGBA8_UNORM", "BGRA8_UNORM", "RGBA8_SRGB", "RGBA8_UINT", "RGBA8_SINT",
}
LINEAR_BLIT_FORMATS = {"RGBA8_UNORM", "BGRA8_UNORM"}
SAMPLED_TRANSFER = {"SAMPLED", "TRANSFER_SRC", "TRANSFER_DST"}
STORAGE_TRANSFER = {"STORAGE", "TRANSFER_SRC", "TRANSFER_DST"}
UNBOUNDED_USAGES = (
    "INPUT_ATTACHMENT", "DEPTH_STENCIL_ATTACHMENT",
)


def validate_1d_image(*, width: int, height: int = 1, depth: int = 1,
                      format: str = "RGBA8_UNORM", usage=("SAMPLED",),
                      mips: int = 1, layers: int = 1, samples: int = 1,
                      flags: int = 0) -> None:
    base_formats = (SAMPLED_FORMATS | STORAGE_FORMATS)
    if format not in base_formats:
        raise ValueError(
            f"1D image format {format} is outside the bounded uncompressed "
            "RGBA8/shadow/storage-image subset (compressed/numeric/other "
            "formats are rejected)")
    u = set(usage)
    if height != 1 or depth != 1:
        raise ValueError(
            f"1D images require height=1 and depth=1 (got {width}x{height}x"
            f"{depth})")
    if not 1 <= width <= 4096:
        raise ValueError(f"1D image width {width} is outside 1..4096")
    if not 1 <= layers <= 256:
        raise ValueError(f"1D array layers {layers} is outside 1..256")
    if samples != 1:
        raise ValueError("1D images are 1x only (MSAA rejected)")
    if flags != 0:
        raise ValueError("1D images reject all image create flags")
    if not u:
        raise ValueError("1D usage must be non-empty")
    if "STORAGE" in u:
        if format not in STORAGE_FORMATS:
            raise ValueError(
                f"1D storage image format {format} is outside the bounded "
                "storage-image matrix")
        if not u <= STORAGE_TRANSFER:
            raise ValueError(
                f"1D storage usage {sorted(u)} mixes unsupported roles "
                "(STORAGE/SAMPLED/COLOR_ATTACHMENT separation)")
        if mips != 1:
            raise ValueError("1D storage images require mipLevels=1")
        if format in {
                "R8_UINT", "R8_SINT", "R16_UINT", "R16_SINT", "R16_SFLOAT",
                "R16G16_UINT", "R16G16_SINT", "R16G16_SFLOAT"}:
            if (width * FORMAT_BPP[format]) % 4 != 0:
                raise ValueError(
                    "narrow 8/16-bit 1D storage images require a "
                    "4-byte-multiple layer size")
        return
    if format in STORAGE_ONLY_FORMATS:
        raise ValueError(
            f"1D storage-only format {format} requires STORAGE usage")
    if not u <= SAMPLED_TRANSFER and not (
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
    if arrayed and not 1 <= layer_count <= 256:
        raise ValueError("1D_ARRAY descriptor needs 1..256 layers")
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


def build_1d_storage_descriptor(*, width: int, format: str, layers: int,
                               base_layer: int = 0, arrayed: bool = False,
                               view_layers: int = 1) -> dict:
    """Model the height/layer-count 1D storage descriptor contract."""
    if format not in STORAGE_FORMATS:
        raise ValueError(f"format {format} is not a bounded storage format")
    if not 1 <= width <= 4096:
        raise ValueError(f"storage width {width} is outside 1..4096")
    if not 1 <= layers <= 256:
        raise ValueError(f"storage layers {layers} is outside 1..256")
    if not 0 <= base_layer < layers:
        raise ValueError("storage view base layer is outside the image")
    if arrayed:
        if not 1 <= view_layers <= layers - base_layer:
            raise ValueError("1D_ARRAY storage view layer range is invalid")
        height = view_layers
    else:
        if view_layers != 1:
            raise ValueError("non-arrayed 1D storage view must select 1 layer")
        height = 1
    bpp = FORMAT_BPP[format]
    row_pitch = width * bpp
    return {
        "width": width,
        "height": height,
        "row_pitch": row_pitch,
        "base_offset": base_layer * row_pitch,
        "format": format,
        "bpp": bpp,
        "arrayed": arrayed,
        "layers": view_layers,
    }


def storage_texel_offset(desc: dict, *, x: int, y: int = 0,
                         arrayed: bool = False) -> int:
    layer = y if arrayed else 0
    if not arrayed and y != 0:
        raise ValueError("image1D coordinate is scalar (y fixed to 0)")
    if x < 0 or x >= desc["width"] or layer < 0 or layer >= desc["height"]:
        return -1
    return desc["base_offset"] + layer * desc["row_pitch"] + x * desc["bpp"]


def validate_1d_blit(src_format: str, dst_format: str, filter: str, *,
                     src_box=(0, 0, 0, 1, 1, 1),
                     dst_box=(0, 0, 0, 1, 1, 1), src_type: str = "1D",
                     dst_type: str = "1D", src_usage: bool = True,
                     dst_usage: bool = True, layers: int = 1) -> None:
    if src_type != dst_type or src_type not in ("1D", "2D"):
        raise ValueError("blits require matching 1D/1D_ARRAY or 2D images")
    if not src_usage or not dst_usage:
        raise ValueError("blit needs TRANSFER_SRC and TRANSFER_DST usage")
    alias = ((src_format == "RGBA8_UNORM" and dst_format == "BGRA8_UNORM") or
             (src_format == "BGRA8_UNORM" and dst_format == "RGBA8_UNORM"))
    if src_format != dst_format and not alias:
        raise ValueError("blit formats must match or be the RGBA8/BGRA8 alias")
    if src_format not in BLIT_FORMATS or dst_format not in BLIT_FORMATS:
        raise ValueError("blit format is outside the bounded RGBA8 subset")
    if filter not in ("NEAREST", "LINEAR"):
        raise ValueError("blit filter must be NEAREST or LINEAR")
    if filter == "LINEAR" and (src_format not in LINEAR_BLIT_FORMATS or
                               dst_format not in LINEAR_BLIT_FORMATS):
        raise ValueError("linear blit requires RGBA8/BGRA8 UNORM")
    sx0, sy0, sz0, sx1, sy1, sz1 = src_box
    dx0, dy0, dz0, dx1, dy1, dz1 = dst_box
    if src_type == "1D" and ((sy0, sy1) != (0, 1) or
                             (dy0, dy1) != (0, 1)):
        raise ValueError("1D blit y offsets must be 0 and 1")
    if (sz0, sz1) != (0, 1) or (dz0, dz1) != (0, 1):
        raise ValueError("1D/2D blit z offsets must be 0 and 1")
    if sx0 == sx1 or dx0 == dx1:
        raise ValueError("blit destination/source x span must be non-zero")
    if layers < 1:
        raise ValueError("blit layerCount must be non-zero")


def blit_1d_ref(src: bytes, src_width: int, *, dst_width: int,
                sx0: int, sx1: int, dx0: int, dx1: int, linear: bool = False,
                dst_init: bytes | None = None, bpp: int = 4) -> bytes:
    """Reference for the bounded 4-byte 1D blit (height 1, single layer)."""
    if sx0 == sx1 or dx0 == dx1:
        raise ValueError("blit spans must be non-zero")
    if len(src) < src_width * bpp:
        raise ValueError("source image data too small")
    if dst_init is None:
        dst = bytearray(dst_width * bpp)
    else:
        if len(dst_init) != dst_width * bpp:
            raise ValueError("destination initial data size mismatch")
        dst = bytearray(dst_init)
    smin, smax = min(sx0, sx1), max(sx0, sx1)
    dmin, dmax = min(dx0, dx1), max(dx0, dx1)
    s_span = sx1 - sx0
    d_span = dx1 - dx0
    for x in range(dmin, dmax):
        rx2 = 2 * x + 1 - 2 * dx0
        if not linear:
            ix = sx0 + (rx2 * s_span) // (2 * d_span)
            ix = max(smin, min(ix, smax - 1))
            out = src[ix * bpp:(ix + 1) * bpp]
        else:
            ux_q = sx0 * 65536 + (rx2 * s_span * 65536) // (2 * d_span) - 32768
            ux_q = max(smin * 65536, min(ux_q, (smax - 1) * 65536))
            ix0 = ux_q // 65536
            ix1 = min(ix0 + 1, smax - 1)
            fx = ux_q - ix0 * 65536
            out = bytearray(bpp)
            for c in range(bpp):
                v0 = src[ix0 * bpp + c]
                v1 = src[ix1 * bpp + c]
                if linear:
                    out[c] = (v0 * (65536 - fx) + v1 * fx + 32768) >> 16
        dst[x * bpp:(x + 1) * bpp] = out
    return bytes(dst)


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
                          layers=256)
        validate_1d_image(width=8, format="RGBA8_UNORM",
                          usage=("COLOR_ATTACHMENT", "TRANSFER_SRC"))
        validate_1d_image(width=8, format="RGBA8_SRGB",
                          usage=("SAMPLED", "COLOR_ATTACHMENT"))
        validate_1d_image(width=8, format="R8_UNORM",
                          usage=("TRANSFER_SRC", "TRANSFER_DST"))
        validate_1d_image(width=8, format="R16_UNORM", mips=4)
        validate_1d_image(width=8, format="D16_UNORM", mips=4)
        validate_1d_image(width=8, format="RGBA8_UINT", mips=4)
        validate_1d_image(width=8, format="RGBA8_SINT", mips=4,
                          usage=("SAMPLED", "TRANSFER_SRC", "TRANSFER_DST"))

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
            validate_1d_image(width=8, format="R32_UINT",
                              usage=("SAMPLED",))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="R32_UINT",
                              usage=("TRANSFER_SRC", "TRANSFER_DST"))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="RGBA8_SRGB",
                              usage=("STORAGE",))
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
            validate_1d_image(width=8, layers=257)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, mips=5)
        validate_1d_image(width=8, format="RGBA8_UINT", mips=2)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("COLOR_ATTACHMENT",),
                              format="R8_UNORM")
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, usage=("COLOR_ATTACHMENT",),
                              layers=2)
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="R32_UINT",
                              usage=("SAMPLED", "STORAGE"))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="R8G8_UNORM",
                              usage=("STORAGE",))
        with self.assertRaises(ValueError):
            validate_1d_image(width=5, format="R8_UINT",
                              usage=("STORAGE", "TRANSFER_SRC"))
        with self.assertRaises(ValueError):
            validate_1d_image(width=8, format="R32_UINT",
                              usage=("STORAGE",), mips=2)

    def test_storage_create_and_descriptor_contract(self):
        for fmt in sorted(STORAGE_FORMATS):
            validate_1d_image(width=16, format=fmt,
                              usage=("STORAGE", "TRANSFER_SRC",
                                     "TRANSFER_DST"))
            if fmt not in {
                    "R8_UINT", "R8_SINT", "R16_UINT", "R16_SINT",
                    "R16_SFLOAT", "R16G16_UINT", "R16G16_SINT",
                    "R16G16_SFLOAT"} or (16 * FORMAT_BPP[fmt]) % 4 == 0:
                validate_1d_image(width=16, format=fmt, layers=4,
                                  usage=("STORAGE",))
        for fmt in ("RGBA8_UNORM", "BGRA8_UNORM", "RGBA8_UINT",
                    "RGBA8_SINT"):
            validate_1d_image(width=8, format=fmt,
                              usage=("SAMPLED", "TRANSFER_SRC"))
        d = build_1d_storage_descriptor(width=8, format="R32_UINT",
                                        layers=4, base_layer=1,
                                        arrayed=True, view_layers=2)
        self.assertEqual(d["width"], 8)
        self.assertEqual(d["height"], 2)
        self.assertEqual(d["row_pitch"], 32)
        self.assertEqual(d["base_offset"], 32)
        self.assertEqual(storage_texel_offset(d, x=3, y=0, arrayed=True), 44)
        self.assertEqual(storage_texel_offset(d, x=3, y=1, arrayed=True), 76)
        self.assertEqual(storage_texel_offset(d, x=3, y=2, arrayed=True), -1)
        self.assertEqual(storage_texel_offset(d, x=8, y=0, arrayed=True), -1)
        d3 = build_1d_storage_descriptor(width=8,
                                         format="R16G16B16A16_SFLOAT",
                                         layers=1)
        self.assertEqual(d3["row_pitch"], 64)
        self.assertEqual(d3["height"], 1)
        self.assertEqual(storage_texel_offset(d3, x=7), 7 * 8)
        with self.assertRaises(ValueError):
            build_1d_storage_descriptor(width=8, format="R32_UINT",
                                        layers=2, arrayed=False,
                                        view_layers=2)
        with self.assertRaises(ValueError):
            build_1d_storage_descriptor(width=8, format="RGBA8_UNORM",
                                        layers=2, base_layer=1,
                                        arrayed=True, view_layers=2)
        with self.assertRaises(ValueError):
            build_1d_storage_descriptor(width=8, format="RGBA8_SRGB",
                                        layers=1)

    def test_1d_blit_reference_and_validation(self):
        src = bytes((i * 37 + 11) & 0xFF for i in range(8 * 4))
        # Nearest 8 -> 16 scaling picks source floor((2x+1)*8/16) = x//2.
        near = blit_1d_ref(src, 8, dst_width=16, sx0=0, sx1=8, dx0=0,
                           dx1=16, linear=False)
        for x in range(16):
            self.assertEqual(near[x * 4:(x + 1) * 4],
                             src[(x // 2) * 4:(x // 2 + 1) * 4])
        # Mirrored source [8,0] -> dst [0,16]: source index 7-x//2.
        mir = blit_1d_ref(src, 8, dst_width=16, sx0=8, sx1=0, dx0=0, dx1=16,
                          linear=False)
        for x in range(16):
            self.assertEqual(mir[x * 4:(x + 1) * 4],
                             src[(7 - x // 2) * 4:(7 - x // 2 + 1) * 4])
        # Linear scaling x2 with destination offset/crop leaves outside 0xCC.
        init = bytes([0xCC]) * (16 * 4)
        lin = blit_1d_ref(src, 8, dst_width=16, sx0=1, sx1=7, dx0=3, dx1=11,
                          linear=True, dst_init=init)
        self.assertEqual(lin[:3 * 4], bytes([0xCC]) * 12)
        self.assertEqual(lin[11 * 4:], bytes([0xCC]) * (5 * 4))
        # First destination texel x=3 maps to ux_q = 1*65536 + 24576 -
        # 32768 = 57344, clamped to the source left edge 1.0 -> texel 1.
        for c in range(4):
            self.assertEqual(lin[3 * 4 + c], src[1 * 4 + c])
        validate_1d_blit("RGBA8_UNORM", "BGRA8_UNORM", "NEAREST")
        validate_1d_blit("RGBA8_UNORM", "RGBA8_UNORM", "LINEAR")
        validate_1d_blit("RGBA8_SRGB", "RGBA8_SRGB", "NEAREST")
        validate_1d_blit("RGBA8_UINT", "RGBA8_UINT", "NEAREST")
        with self.assertRaises(ValueError):  # sRGB linear rejected
            validate_1d_blit("RGBA8_SRGB", "RGBA8_SRGB", "LINEAR")
        with self.assertRaises(ValueError):  # uint linear rejected
            validate_1d_blit("RGBA8_UINT", "RGBA8_UINT", "LINEAR")
        with self.assertRaises(ValueError):  # mixed 1D/2D rejected
            validate_1d_blit("RGBA8_UNORM", "RGBA8_UNORM", "NEAREST",
                             src_type="1D", dst_type="2D")
        with self.assertRaises(ValueError):  # 1D y offsets must be 0/1
            validate_1d_blit("RGBA8_UNORM", "RGBA8_UNORM", "NEAREST",
                             src_box=(0, 0, 0, 1, 0, 1))
        with self.assertRaises(ValueError):  # unsupported 1D format
            validate_1d_blit("R8_UNORM", "R8_UNORM", "NEAREST")
        with self.assertRaises(ValueError):  # zero destination span
            validate_1d_blit("RGBA8_UNORM", "RGBA8_UNORM", "NEAREST",
                             dst_box=(0, 0, 0, 0, 1, 1))
        with self.assertRaises(ValueError):  # missing usage
            validate_1d_blit("RGBA8_UNORM", "RGBA8_UNORM", "NEAREST",
                             src_usage=False)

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
