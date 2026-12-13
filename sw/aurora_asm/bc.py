"""Exact BC1..BC5 block decode shared by the emulator and tests.

This is the normative integer contract for the G6.6d block-compressed texture
increment; ``hw/src/main/scala/aurora/TextureUnit.scala`` and
``sw/vulkan/src/backend/bc_decode.h`` implement the same arithmetic bit for
bit:

* RGB565 expands by bit replication (5 -> 8, 6 -> 8);
* BC1/BC2/BC3 colour endpoints are interpolated on the expanded 8-bit values
  with truncating integer division: ``c2 = (2*c0 + c1) // 3``,
  ``c3 = (c0 + 2*c1) // 3``.  BC2/BC3 always use the four-colour mode; BC1
  uses three colours plus transparent black when ``color0 <= color1`` and
  then ``c2 = (c0 + c1) // 2``;
* BC3/BC4 alpha endpoints use the 8-value mode when ``a0 > a1`` and the
  6-value-plus-0/255 mode otherwise, with truncating ``//7`` and ``//5``;
* BC2 alpha is four nibbles per texel, expanded as ``a * 17``;
* BC4 decodes one alpha block into R (A=255); BC5 decodes two alpha blocks
  into R and G.

The API takes the raw block bytes and the texel index ``(y & 3) * 4 + (x & 3)``
and returns an ``(r, g, b, a)`` tuple of 8-bit values.
"""

from __future__ import annotations

__all__ = ["decode", "block_bytes", "is_compressed", "is_integer"]


def is_compressed(fmt: int) -> bool:
    return 4 <= fmt <= 11


def is_integer(fmt: int) -> bool:
    return fmt in (2, 3)


def block_bytes(fmt: int) -> int:
    """Bytes per 4x4 block for a BC format (8 for BC1/BC4, else 16)."""
    return 16 if fmt in (6, 7, 8, 9, 11) else 8


def _exp565(v: int) -> tuple[int, int, int]:
    r = (v >> 11) & 0x1F
    g = (v >> 5) & 0x3F
    b = v & 0x1F
    return ((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2))


def _color_block(block: bytes, texel: int, force4: bool):
    c0 = int.from_bytes(block[0:2], "little")
    c1 = int.from_bytes(block[2:4], "little")
    r0, g0, b0 = _exp565(c0)
    r1, g1, b1 = _exp565(c1)
    four = force4 or c0 > c1
    if four:
        r2, g2, b2 = ((2 * r0 + r1) // 3, (2 * g0 + g1) // 3,
                      (2 * b0 + b1) // 3)
        r3, g3, b3 = ((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3,
                      (b0 + 2 * b1) // 3)
    else:
        r2, g2, b2 = ((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2)
        r3, g3, b3 = r2, g2, b2
    indices = int.from_bytes(block[4:8], "little")
    idx = (indices >> (2 * texel)) & 0x3
    if idx == 0:
        return r0, g0, b0, 255
    if idx == 1:
        return r1, g1, b1, 255
    if idx == 2:
        return r2, g2, b2, 255
    if not four:
        return 0, 0, 0, 0
    return r3, g3, b3, 255


def _alpha_block(block: bytes, texel: int) -> int:
    a0 = block[0]
    a1 = block[1]
    eight = a0 > a1
    if eight:
        table = [a0, a1,
                 (6 * a0 + a1) // 7, (5 * a0 + 2 * a1) // 7,
                 (4 * a0 + 3 * a1) // 7, (3 * a0 + 4 * a1) // 7,
                 (2 * a0 + 5 * a1) // 7, (a0 + 6 * a1) // 7]
    else:
        table = [a0, a1,
                 (4 * a0 + a1) // 5, (3 * a0 + 2 * a1) // 5,
                 (2 * a0 + 3 * a1) // 5, (a0 + 4 * a1) // 5,
                 0, 255]
    bits = int.from_bytes(block[2:8], "little")
    return table[(bits >> (3 * texel)) & 0x7]


def decode(fmt: int, block: bytes, texel: int) -> tuple[int, int, int, int]:
    """Decode one texel of a compressed block.

    ``fmt`` is the TEX descriptor format value: 4/5 BC1, 6/7 BC2, 8/9 BC3,
    10 BC4, 11 BC5.  Formats 5/7/9 are the sRGB variants (decode is identical;
    the caller applies the sRGB transfer function after filtering).
    """
    if fmt in (4, 5):
        return _color_block(block, texel, False)
    if fmt in (6, 7):
        nib = (int.from_bytes(block[0:8], "little") >> (4 * texel)) & 0xF
        r, g, b, _ = _color_block(block[8:16], texel, True)
        return r, g, b, nib * 17
    if fmt in (8, 9):
        a = _alpha_block(block[0:8], texel)
        r, g, b, _ = _color_block(block[8:16], texel, True)
        return r, g, b, a
    if fmt == 10:
        return _alpha_block(block[0:8], texel), 0, 0, 255
    if fmt == 11:
        return (_alpha_block(block[0:8], texel),
                _alpha_block(block[8:16], texel), 0, 255)
    raise ValueError(f"format {fmt} is not block-compressed")
