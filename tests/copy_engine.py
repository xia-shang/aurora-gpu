"""Reference model for Aurora's bounded COPY/FILL command engine.

The RTL engine (`hw/src/main/scala/aurora/CopyEngine.scala`) and the CP
descriptor decoder (`CommandProcessor.scala`) implement this contract; this
pure-Python model is the independent host-side check for descriptor layout,
validation/fault priority, line-chunk boundaries and word-exact memory effects.
See ``docs/cp-abi.md`` §5.1 and §7.
"""

from __future__ import annotations

import struct

OPCODE_COPY = 3
OPCODE_FILL = 4

DESCRIPTOR_BYTES = 64
DESCRIPTOR_ALIGN_BITS = 5
MAX_BYTES = 64 * 1024
LINE_BYTES = 64
WORD_BYTES = 4

MODE_BYTE_FILL = 1 << 0
MODE_MASK = 0x1

FAULT_COPY_BAD_DESC = 0x57
FAULT_COPY_BAD_ARG = 0x58
FAULT_COPY_OVERLAP = 0x59
FAULT_COPY_VM_SRC = 0x5A
FAULT_COPY_VM_DST = 0x5B


def encode_descriptor(src: int, dst: int, length: int,
                      pattern: int = 0, mode: int = 0) -> bytes:
    """Encode a 64-byte COPY/FILL descriptor (all reserved words zero)."""
    words = [0] * 16
    words[0] = src & 0xFFFFFFFF
    words[1] = (src >> 32) & 0xFFFFFFFF
    words[2] = dst & 0xFFFFFFFF
    words[3] = (dst >> 32) & 0xFFFFFFFF
    words[4] = length & 0xFFFFFFFF
    words[5] = pattern & 0xFFFFFFFF
    words[6] = mode & 0xFFFFFFFF
    return struct.pack("<16I", *words)


def decode_descriptor(data: bytes) -> dict:
    if len(data) != DESCRIPTOR_BYTES:
        raise ValueError(f"descriptor must be {DESCRIPTOR_BYTES} bytes")
    words = list(struct.unpack("<16I", data))
    return {
        "src": words[0] | (words[1] << 32),
        "dst": words[2] | (words[3] << 32),
        "length": words[4],
        "pattern": words[5],
        "mode": words[6],
        "reserved": words[7:],
    }


def validate_command(is_fill: bool, src: int, dst: int, length: int,
                     pattern: int, mode: int, reserved: list[int],
                     addr_bits: int = 40) -> tuple[int | None, int, int]:
    """Apply the CP's descriptor/argument/overlap validation.

    Returns ``(fault_code, evidence_addr, evidence_access)``. Fault codes are
    ``None`` (valid), ``FAULT_COPY_BAD_DESC``, ``FAULT_COPY_BAD_ARG`` or
    ``FAULT_COPY_OVERLAP``; validation order is descriptor fields, source,
    destination, length/range, overlap. ``evidence_access`` is 1 for a
    source/descriptor load side and 2 for a destination store side.
    """
    desc_addr = 0  # caller substitutes its descriptor address for BAD_DESC
    reserved_nonzero = any(w != 0 for w in reserved)
    if is_fill:
        field_bad = (src != 0 or (mode & ~MODE_MASK) != 0 or reserved_nonzero)
    else:
        field_bad = (pattern != 0 or mode != 0 or reserved_nonzero)
    if field_bad:
        return FAULT_COPY_BAD_DESC, desc_addr, 1

    addr_mask = (1 << addr_bits) - 1
    src_fits = (src >> addr_bits) == 0
    dst_fits = (dst >> addr_bits) == 0
    if not src_fits or (src & 3) != 0:
        return FAULT_COPY_BAD_ARG, src, 1
    if not dst_fits or (dst & 3) != 0:
        return FAULT_COPY_BAD_ARG, dst, 2
    len_ok = (length & 3) == 0 and length <= MAX_BYTES
    limit = 1 << addr_bits
    src_end = (src & addr_mask) + length
    dst_end = (dst & addr_mask) + length
    range_ok = src_end <= limit and dst_end <= limit
    if not len_ok or not range_ok:
        if range_ok:
            return FAULT_COPY_BAD_ARG, desc_addr, 1
        if src_end > limit:
            return FAULT_COPY_BAD_ARG, src, 1
        return FAULT_COPY_BAD_ARG, dst, 2
    overlap = (length != 0 and
               (src & addr_mask) < dst_end and
               (dst & addr_mask) < src_end)
    if overlap:
        return FAULT_COPY_OVERLAP, dst, 2
    return None, 0, 0


def _byte_mask(chunk: int) -> int:
    return (1 << (8 * chunk)) - 1


def fill_line(pattern: int, byte_fill: bool) -> bytes:
    if byte_fill:
        return bytes([pattern & 0xFF]) * LINE_BYTES
    word = struct.pack("<I", pattern & 0xFFFFFFFF)
    return word * (LINE_BYTES // WORD_BYTES)


def chunk_plan(src: int, dst: int, length: int, is_fill: bool) -> list[dict]:
    """Return the exact per-chunk line requests and byte strobes."""
    plan = []
    pos = 0
    while pos < length:
        src_now = src + pos
        dst_now = dst + pos
        src_off = src_now & 0x3F
        dst_off = dst_now & 0x3F
        remaining = length - pos
        lim_src = LINE_BYTES - src_off
        lim_dst = LINE_BYTES - dst_off
        lim = min(remaining, lim_dst if is_fill else min(lim_src, lim_dst))
        assert lim > 0 and lim <= LINE_BYTES and lim % WORD_BYTES == 0
        src_line = src_now & ~0x3F
        dst_line = dst_now & ~0x3F
        strb = (((1 << lim) - 1) << dst_off) & ((1 << LINE_BYTES) - 1)
        plan.append({
            "pos": pos,
            "chunk": lim,
            "src_line": src_line,
            "dst_line": dst_line,
            "src_off": src_off,
            "dst_off": dst_off,
            "src_addr": src_now,
            "dst_addr": dst_now,
            "strb": strb,
        })
        pos += lim
    return plan


class BoundedMemory:
    """Byte-addressable model with 64-byte line read/write helpers."""

    def __init__(self, size: int = 1 << 20, fill: int = 0):
        self.size = size
        self.data = bytearray([fill & 0xFF]) * size

    def _off(self, addr: int) -> int:
        return addr % self.size

    def read_line(self, line_addr: int) -> bytes:
        base = self._off(line_addr)
        out = bytearray(LINE_BYTES)
        for i in range(LINE_BYTES):
            out[i] = self.data[(base + i) % self.size]
        return bytes(out)

    def write_line(self, line_addr: int, data: bytes, strb: int) -> None:
        assert len(data) == LINE_BYTES
        base = self._off(line_addr)
        for i in range(LINE_BYTES):
            if (strb >> i) & 1:
                self.data[(base + i) % self.size] = data[i]

    def put_bytes(self, addr: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self.data[self._off(addr + i)] = b

    def get_bytes(self, addr: int, count: int) -> bytes:
        return bytes(self.data[self._off(addr + i)] for i in range(count))


def run_copy_fill(mem: BoundedMemory, is_fill: bool, src: int, dst: int,
                  length: int, pattern: int = 0, byte_fill: bool = False,
                  stats: dict | None = None) -> list[dict]:
    """Execute a validated command on the line model; returns chunk trace."""
    plan = chunk_plan(src, dst, length, is_fill)
    pattern_line = fill_line(pattern, byte_fill)
    reads = 0
    writes = 0
    for c in plan:
        strb = c["strb"]
        if is_fill:
            data = pattern_line
        else:
            src_line = mem.read_line(c["src_line"])
            reads += 1
            chunk = c["chunk"]
            chunk_mask = (1 << (8 * chunk)) - 1
            extracted = (int.from_bytes(src_line, "little") >>
                         (8 * c["src_off"])) & chunk_mask
            placed = (extracted << (8 * c["dst_off"])) & ((1 << 512) - 1)
            data = placed.to_bytes(LINE_BYTES, "little")
        mem.write_line(c["dst_line"], data, strb)
        writes += 1
    if stats is not None:
        stats["lines_read"] = reads
        stats["lines_written"] = writes
        stats["bytes"] = length
    return plan
