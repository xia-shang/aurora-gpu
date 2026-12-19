"""Reference model for Aurora's bounded COPY/FILL command engine (A5b/A5c).

The RTL engine (`hw/src/main/scala/aurora/CopyEngine.scala`) and the CP
descriptor decoder (`CommandProcessor.scala`) implement this contract; this
pure-Python model is the independent host-side check for descriptor layout,
validation/fault priority, line-chunk boundaries, byte-granular transfers,
memmove overlap direction, scatter-gather list validation and word-exact memory
effects. See ``docs/cp-abi.md`` §5.1 and §7.
"""

from __future__ import annotations

import struct

OPCODE_COPY = 3
OPCODE_FILL = 4

DESCRIPTOR_BYTES = 64
DESCRIPTOR_ALIGN_BITS = 5
MAX_BYTES = 64 * 1024
MAX_LIST_ENTRIES = 16
LIST_ENTRY_BYTES = 64
LINE_BYTES = 64
WORD_BYTES = 4

MODE_BYTE_FILL = 1 << 0
MODE_LIST = 1 << 1
MODE_REJECT_OVERLAP = 1 << 2
MODE_MASK = 0x7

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


def encode_list_descriptor(list_addr: int, count: int) -> bytes:
    """Encode a 64-byte scatter-gather list descriptor (mode bit1 set)."""
    words = [0] * 16
    words[6] = MODE_LIST
    words[7] = count & 0xFFFFFFFF
    words[8] = list_addr & 0xFFFFFFFF
    words[9] = (list_addr >> 32) & 0xFFFFFFFF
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
        "list_count": words[7],
        "list_addr": words[8] | (words[9] << 32),
        "reserved": words[10:],
        "reserved_nonlist": words[7:],
    }


def validate_command(is_fill: bool, src: int, dst: int, length: int,
                     pattern: int, mode: int, reserved: list[int],
                     addr_bits: int = 40) -> tuple[int | None, int, int]:
    """Apply the CP's single-entry descriptor/argument/strict-overlap checks.

    Returns ``(fault_code, evidence_addr, evidence_access)``. Fault codes are
    ``None`` (valid), ``FAULT_COPY_BAD_DESC``, ``FAULT_COPY_BAD_ARG`` or
    ``FAULT_COPY_OVERLAP``; validation order is descriptor fields, source,
    destination, length/range, strict-overlap policy. ``evidence_access`` is 1
    for a source/descriptor load side and 2 for a destination store side.
    Byte-granular addresses and lengths are accepted; overlapping COPY ranges
    are accepted by default (deterministic memmove direction in the engine)
    and only fault when COPY mode bit2 requests strict no-overlap.
    """
    desc_addr = 0  # caller substitutes its descriptor address for BAD_DESC
    reserved_nonzero = any(w != 0 for w in reserved)
    if is_fill:
        field_bad = (src != 0 or (mode & ~MODE_BYTE_FILL) != 0 or
                     reserved_nonzero)
    else:
        field_bad = (pattern != 0 or (mode & ~MODE_REJECT_OVERLAP) != 0 or
                     reserved_nonzero)
    if field_bad:
        return FAULT_COPY_BAD_DESC, desc_addr, 1

    addr_mask = (1 << addr_bits) - 1
    src_fits = (src >> addr_bits) == 0
    dst_fits = (dst >> addr_bits) == 0
    if not src_fits:
        return FAULT_COPY_BAD_ARG, src, 1
    if not dst_fits:
        return FAULT_COPY_BAD_ARG, dst, 2
    len_ok = 0 <= length <= MAX_BYTES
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
    if overlap and not is_fill and (mode & MODE_REJECT_OVERLAP):
        return FAULT_COPY_OVERLAP, dst, 2
    return None, 0, 0


def validate_list_descriptor(is_fill: bool, src: int, dst: int, length: int,
                             pattern: int, mode: int, list_count: int,
                             list_addr: int, reserved: list[int],
                             addr_bits: int = 40) -> tuple[int | None, int, int]:
    """Validate a top-level scatter-gather list descriptor."""
    desc_addr = 0
    reserved_nonzero = any(w != 0 for w in reserved)
    mode_bad = (mode != MODE_LIST)
    fields_ok = (src == 0 and dst == 0 and length == 0 and pattern == 0)
    addr_mask = (1 << addr_bits) - 1
    limit = 1 << addr_bits
    list_ok = ((list_addr >> addr_bits) == 0 and
               (list_addr & ((1 << DESCRIPTOR_ALIGN_BITS) - 1)) == 0 and
               1 <= list_count <= MAX_LIST_ENTRIES and
               (list_addr & addr_mask) + list_count * LIST_ENTRY_BYTES <= limit)
    if mode_bad or not fields_ok or reserved_nonzero or not list_ok:
        return FAULT_COPY_BAD_DESC, desc_addr, 1
    return None, 0, 0


def validate_list_entries(is_fill: bool, entries: list[dict],
                          addr_bits: int = 40) -> tuple[int | None, int, int, int]:
    """Validate list entries all-or-nothing (total length, pairwise dst disjoint).

    Returns ``(code, addr, access, entry_index)``. A failing entry reports its
    index; destination-range overlap between two non-empty entries faults 0x59
    at the later entry's destination with store-side access.
    """
    if not (1 <= len(entries) <= MAX_LIST_ENTRIES):
        return FAULT_COPY_BAD_DESC, 0, 1, 0
    total = 0
    seen: list[tuple[int, int]] = []
    addr_mask = (1 << addr_bits) - 1
    limit = 1 << addr_bits
    for idx, e in enumerate(entries):
        reserved = e.get("reserved", [0] * 9)
        code, addr, acc = validate_command(
            is_fill, e["src"], e["dst"], e["length"], e.get("pattern", 0),
            e.get("mode", 0), reserved, addr_bits)
        if code is not None:
            return code, addr, acc, idx
        length = e["length"]
        total += length
        if total > MAX_BYTES:
            return FAULT_COPY_BAD_ARG, e["dst"], 1, idx
        dst = e["dst"] & addr_mask
        dst_end = dst + length
        for p_dst, p_len in seen:
            if length and p_len and dst < p_dst + p_len and p_dst < dst_end:
                return FAULT_COPY_OVERLAP, e["dst"], 2, idx
        if length:
            seen.append((dst, length))
        # Caller's validation expects entries also stay in range; already
        # checked by validate_command above.
        assert dst_end <= limit
    return None, 0, 0, 0


def fill_line(pattern: int, byte_fill: bool, dst_phase: int = 0) -> bytes:
    """Return one 64-byte FILL line for a destination whose start phase is
    ``dst_phase`` (original destination address mod 4)."""
    if byte_fill:
        return bytes([pattern & 0xFF]) * LINE_BYTES
    word = struct.pack("<I", pattern & 0xFFFFFFFF)
    out = bytearray(word * (LINE_BYTES // WORD_BYTES))
    d = dst_phase & 3
    if d:
        out = out[-d:] + out[:-d]
    return bytes(out)


def _overlaps(src: int, dst: int, length: int) -> bool:
    return (length != 0 and src < dst + length and dst < src + length)


def copy_direction(src: int, dst: int, length: int) -> bool:
    """Return True when COPY must run high-to-low (overlap with dst > src)."""
    return _overlaps(src, dst, length) and dst > src


def chunk_plan(src: int, dst: int, length: int, is_fill: bool,
               backward: bool = False) -> list[dict]:
    """Return exact per-chunk line requests and byte strobes."""
    if is_fill:
        backward = False
    plan = []
    if backward:
        pos = length
        while pos > 0:
            src_end = src + pos
            dst_end = dst + pos
            src_last = (src_end - 1) & 0x3F
            dst_last = (dst_end - 1) & 0x3F
            lim_src = src_last + 1
            lim_dst = dst_last + 1
            lim = min(pos, lim_dst if is_fill else min(lim_src, lim_dst))
            start = pos - lim
            src_now = src + start
            dst_now = dst + start
            src_off = src_now & 0x3F
            dst_off = dst_now & 0x3F
            assert lim > 0 and lim <= LINE_BYTES
            strb = (((1 << lim) - 1) << dst_off) & ((1 << LINE_BYTES) - 1)
            plan.append({
                "pos": start,
                "chunk": lim,
                "src_line": src_now & ~0x3F,
                "dst_line": dst_now & ~0x3F,
                "src_off": src_off,
                "dst_off": dst_off,
                "src_addr": src_now,
                "dst_addr": dst_now,
                "strb": strb,
            })
            pos -= lim
        return plan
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
        assert lim > 0 and lim <= LINE_BYTES
        strb = (((1 << lim) - 1) << dst_off) & ((1 << LINE_BYTES) - 1)
        plan.append({
            "pos": pos,
            "chunk": lim,
            "src_line": src_now & ~0x3F,
            "dst_line": dst_now & ~0x3F,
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
                  stats: dict | None = None,
                  backward: bool | None = None) -> list[dict]:
    """Execute a validated command with byte-granular memmove semantics."""
    if backward is None:
        backward = (not is_fill) and copy_direction(src, dst, length)
    plan = chunk_plan(src, dst, length, is_fill, backward=backward)
    reads = 0
    writes = 0
    for c in plan:
        strb = c["strb"]
        if is_fill:
            # Pattern phase is relative to the original destination start.
            data = fill_line(pattern, byte_fill, dst & 3)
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


def run_copy_list(mem: BoundedMemory, is_fill: bool, entries: list[dict],
                  stats: dict | None = None) -> dict:
    """Execute validated list entries sequentially, returning aggregate stats."""
    agg = {"lines_read": 0, "lines_written": 0, "bytes": 0, "entries": 0}
    for e in entries:
        st = {}
        run_copy_fill(mem, is_fill, e["src"], e["dst"], e["length"],
                      e.get("pattern", 0),
                      bool(e.get("mode", 0) & MODE_BYTE_FILL), stats=st)
        agg["lines_read"] += st["lines_read"]
        agg["lines_written"] += st["lines_written"]
        agg["bytes"] += st["bytes"]
        agg["entries"] += 1
    if stats is not None:
        stats.update(agg)
    return agg
