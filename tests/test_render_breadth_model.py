"""Independent models for Batch 14 P1/P2/P3/P5 render-pass breadth.

Covers partial render-area clipping and background preservation, per-format
attachment load/store operations, per-attachment partial resolve validation
and averaging, alias rejection, robustBufferAccess2 per-component vector
guards vs core all-or-nothing, robustImageAccess OOB guards and dynamic
viewport/scissor clipping.
"""
import math
import unittest


FORMATS = ("RGBA8", "RGB10A2", "SRGB8", "RGBA16")


def pack_color(fmt, r, g, b, a):
    def u8(v):
        return 0 if not (v > 0.0) else 255 if v >= 1.0 else int(round(v * 255.0))

    def u10(v):
        return 0 if not (v > 0.0) else 1023 if v >= 1.0 else int(round(v * 1023.0))

    def u2(v):
        return 0 if not (v > 0.0) else 3 if v >= 1.0 else int(round(v * 3.0))

    def u16(v):
        return 0 if not (v > 0.0) else 65535 if v >= 1.0 else int(round(v * 65535.0))

    if fmt == "RGBA16":
        return (u16(r) | (u16(g) << 16), u16(b) | (u16(a) << 16))
    if fmt == "RGB10A2":
        return (u10(r) | (u10(g) << 10) | (u10(b) << 20) | (u2(a) << 30),)
    return (u8(r) | (u8(g) << 8) | (u8(b) << 16) | (u8(a) << 24),)


def clamp_rect(area, extent):
    ax, ay, aw, ah = area
    x0 = max(ax, 0)
    y0 = max(ay, 0)
    x1 = min(ax + aw, extent[0])
    y1 = min(ay + ah, extent[1])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


class AttachmentModel:
    def __init__(self, width, height, samples=1, bpp=4):
        self.width, self.height = width, height
        self.samples, self.bpp = samples, bpp
        self.data = bytearray(width * height * samples * bpp)

    def seed(self, base):
        n = len(self.data)
        self.data = bytearray((base + (i * 13) % 197) & 0xFF for i in range(n))
        return bytes(self.data)

    def apply_load(self, op, area, clear_words):
        clipped = clamp_rect(area, (self.width, self.height))
        if op == "CLEAR" and clipped:
            x0, y0, x1, y1 = clipped
            for y in range(y0, y1):
                for x in range(x0, x1):
                    for s in range(self.samples):
                        off = ((y * self.width + x) * self.samples + s) * self.bpp
                        for i, w in enumerate(clear_words):
                            self.data[off + 4 * i:off + 4 * i + 4] = (
                                w.to_bytes(4, "little"))
        # LOAD and DONT_CARE preserve deterministic bytes in this contract.

    def resolve_average(self, area, dst, words_by_sample):
        clipped = clamp_rect(area, (self.width, self.height))
        if not clipped:
            return
        x0, y0, x1, y1 = clipped
        for y in range(y0, y1):
            for x in range(x0, x1):
                n = self.samples
                off = (y * dst.width + x) * dst.bpp
                if self.bpp == 4:
                    chans = [bytearray() for _ in range(4)]
                    for s in range(n):
                        w = words_by_sample[x, y, s][0]
                        for c in range(4):
                            chans[c].append((w >> (8 * c)) & 0xFF)
                    out = [(sum(c) + n // 2) // n for c in chans]
                    word = sum((out[c] & 0xFF) << (8 * c) for c in range(4))
                    dst.data[off:off + 4] = word.to_bytes(4, "little")
                else:
                    fields = [bytearray() for _ in range(4)]
                    for s in range(n):
                        lo, hi = words_by_sample[x, y, s]
                        vals = (lo & 0xFFFF, lo >> 16, hi & 0xFFFF, hi >> 16)
                        for c in range(4):
                            fields[c].extend(vals[c].to_bytes(2, "little"))
                    out = []
                    for c in range(4):
                        v = [int.from_bytes(fields[c][2 * k:2 * k + 2], "little")
                             for k in range(n)]
                        out.append(((sum(v) + n // 2) // n) & 0xFFFF)
                    lo = out[0] | (out[1] << 16)
                    hi = out[2] | (out[3] << 16)
                    dst.data[off:off + 4] = lo.to_bytes(4, "little")
                    dst.data[off + 4:off + 8] = hi.to_bytes(4, "little")


def validate_attachments(colors, resolves, depth=None):
    """Return None if valid, else a diagnostic string.

    colours/resolves are sequences of image ids; resolves entries may be None
    for NONE resolveMode.  Every distinct slot must use a distinct image id.
    """
    if not colors or not (1 <= len(colors) <= 4):
        return "1..4 colour attachments required"
    if resolves is not None and len(resolves) != len(colors):
        return "resolve list length mismatch"
    seen = {}
    for i, c in enumerate(colors):
        if c in seen:
            return f"colour {i} aliases {seen[c]}"
        seen[c] = f"colour {i}"
    if resolves:
        for i, r in enumerate(resolves):
            if r is None:
                continue
            if r in seen:
                return f"colour resolve {i} aliases {seen[r]}"
            seen[r] = f"colour resolve {i}"
    if depth is not None:
        if depth in seen:
            return f"depth aliases {seen[depth]}"
        seen[depth] = "depth"
    return None


class RobustVecModel:
    """Storage-buffer 128-bit vector access with a descriptor range."""

    def __init__(self, words, byte_range):
        self.words = list(words)
        self.byte_range = byte_range

    def load_vec4(self, per_component):
        if not per_component:
            return list(self.words) if self.byte_range >= 16 else [0, 0, 0, 0]
        out = []
        for i, w in enumerate(self.words):
            ok = i * 4 + 4 <= self.byte_range
            out.append(w if ok else 0)
        return out

    def store_vec4(self, src, dst, per_component):
        if not per_component:
            return list(src) if self.byte_range >= 16 else list(dst)
        out = list(dst)
        for i, w in enumerate(src):
            if i * 4 + 4 <= self.byte_range:
                out[i] = w
        return out


class ImageRobustModel:
    def __init__(self, width, height, fill):
        self.w, self.h = width, height
        self.pixels = bytearray([fill]) * (width * height * 4)

    def load(self, x, y):
        if 0 <= x < self.w and 0 <= y < self.h:
            off = (y * self.w + x) * 4
            return bytes(self.pixels[off:off + 4])
        return b"\0\0\0\0"

    def store(self, x, y, value):
        if 0 <= x < self.w and 0 <= y < self.h:
            off = (y * self.w + x) * 4
            self.pixels[off:off + 4] = value
        # out-of-range stores are discarded


class DynamicScissorModel:
    def __init__(self, width, height, viewport, scissor, area):
        self.w, self.h = width, height
        self.vp = viewport  # (x, y, w, h)
        self.sc = scissor   # (x, y, w, h)
        self.area = area    # (x, y, w, h)

    def effective_scissor(self):
        x0 = max(self.sc[0], self.area[0], 0)
        y0 = max(self.sc[1], self.area[1], 0)
        x1 = min(self.sc[0] + self.sc[2], self.area[0] + self.area[2], self.w)
        y1 = min(self.sc[1] + self.sc[3], self.area[1] + self.area[3], self.h)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1 - x0, y1 - y0)


class RenderBreadthModelTests(unittest.TestCase):
    def test_partial_render_area_and_background(self):
        img = AttachmentModel(8, 4, 1, 4)
        seed = img.seed(0x31)
        img.apply_load("CLEAR", (1, 1, 3, 2), pack_color("RGBA8", 0.5, 0.25, 1, 1))
        want = bytearray(seed)
        w = pack_color("RGBA8", 0.5, 0.25, 1, 1)[0]
        for y in range(1, 3):
            for x in range(1, 4):
                off = (y * 8 + x) * 4
                want[off:off + 4] = w.to_bytes(4, "little")
        self.assertEqual(img.data, want)
        # outside render area remains the seeded background
        self.assertEqual(img.data[0:4], seed[0:4])
        self.assertEqual(img.data[(3 * 8 + 7) * 4:(3 * 8 + 7) * 4 + 4],
                         seed[(3 * 8 + 7) * 4:(3 * 8 + 7) * 4 + 4])

    def test_load_store_ops_formats(self):
        for fmt in FORMATS:
            words = pack_color(fmt, 0.25, 0.5, 0.75, 0.5)
            bpp = 8 if fmt == "RGBA16" else 4
            for op in ("LOAD", "DONT_CARE", "CLEAR"):
                img = AttachmentModel(4, 2, 1, bpp)
                seed = img.seed(0x40)
                img.apply_load(op, (1, 0, 2, 2), words)
                if op == "CLEAR":
                    for y in range(2):
                        for x in (1, 2):
                            off = (y * 4 + x) * bpp
                            self.assertEqual(
                                img.data[off:off + bpp],
                                b"".join(w.to_bytes(4, "little") for w in words))
                    self.assertEqual(img.data[0:bpp], seed[0:bpp])
                else:
                    self.assertEqual(bytes(img.data), seed)

    def test_partial_and_unmatched_resolves(self):
        # per-attachment selection: only attachment 0 resolved
        resolves = ["res0", None]
        self.assertIsNone(validate_attachments(["c0", "c1"], resolves, "depth"))
        # duplicate resolution target, source alias, depth alias rejected
        self.assertIn("aliases",
                      validate_attachments(["c0", "c1"], ["res0", "res0"]))
        self.assertIn("aliases", validate_attachments(["c0"], ["c0"]))
        self.assertIn("aliases",
                      validate_attachments(["c0"], [None], "c0"))
        self.assertIn("aliases",
                      validate_attachments(["c0", "c0"], [None, None]))
        self.assertIn("length", validate_attachments(["c0"], ["r0", None]))

    def test_resolve_average_rounded_per_field(self):
        src = AttachmentModel(2, 1, 4, 4)
        dst = AttachmentModel(2, 1, 1, 4)
        dst.seed(0x20)
        before = bytes(dst.data)
        words = {}
        for s in range(4):
            r, g, b, a = s * 8, s * 8 + 4, s * 8 + 8, 200
            words[(0, 0, s)] = (r | (g << 8) | (b << 16) | (a << 24),)
        # Only pixel x=0 is inside render area; x=1 stays seeded.
        src.resolve_average((0, 0, 1, 1), dst, words)
        avg = ((0 + 8 + 16 + 24 + 2) // 4,
               (4 + 12 + 20 + 28 + 2) // 4,
               (8 + 16 + 24 + 32 + 2) // 4, 200)
        self.assertEqual(int.from_bytes(dst.data[0:4], "little"),
                         avg[0] | (avg[1] << 8) | (avg[2] << 16) | (avg[3] << 24))
        self.assertEqual(bytes(dst.data[4:8]), before[4:8])

    def test_robust_buffer_access2_vs_core(self):
        model = RobustVecModel([1, 2, 3, 4], 12)
        self.assertEqual(model.load_vec4(False), [0, 0, 0, 0])
        self.assertEqual(model.load_vec4(True), [1, 2, 3, 0])
        self.assertEqual(model.store_vec4([1, 2, 3, 0], [9, 9, 9, 9], False),
                         [9, 9, 9, 9])
        self.assertEqual(model.store_vec4([1, 2, 3, 0], [9, 9, 9, 9], True),
                         [1, 2, 3, 9])

    def test_robust_image_oob(self):
        img = ImageRobustModel(4, 4, 0xAB)
        self.assertEqual(img.load(4095, 4095), b"\0\0\0\0")
        img.store(4095, 0, b"\x01\x02\x03\x04")
        self.assertEqual(bytes(img.pixels), bytes([0xAB]) * 64)
        img.store(1, 1, b"\x05\x06\x07\x08")
        self.assertEqual(img.load(1, 1), b"\x05\x06\x07\x08")

    def test_dynamic_viewport_scissor_clip(self):
        m = DynamicScissorModel(8, 4, (2, 1, 4, 2), (0, 0, 8, 4), (1, 1, 4, 2))
        self.assertEqual(m.effective_scissor(), (1, 1, 4, 2))
        m = DynamicScissorModel(8, 4, (0, 0, 8, 4), (5, 0, 8, 4), (0, 0, 8, 4))
        self.assertEqual(m.effective_scissor(), (5, 0, 3, 4))
        m = DynamicScissorModel(8, 4, (0, 0, 8, 4), (9, 0, 2, 2), (0, 0, 8, 4))
        self.assertIsNone(m.effective_scissor())

    def test_zero_extent_render_area_noop(self):
        img = AttachmentModel(4, 2, 1, 4)
        seed = img.seed(0x10)
        img.apply_load("CLEAR", (0, 0, 0, 2), pack_color("RGBA8", 1, 1, 1, 1))
        self.assertEqual(bytes(img.data), seed)


if __name__ == "__main__":
    unittest.main()
