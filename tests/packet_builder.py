"""Host-side builder for Aurora's additive packet-stream ring ABI (A1b).

This is a small reference helper for tests and host-side producers; it is not
a full driver. The wire format is documented in ``docs/cp-abi.md`` §2.1:

* one little-endian 32-bit header:
    bits [31:30] type = 3
    bits [29:16] payload dword count
    bits [15:0]  opcode (matches the legacy command opcode numbers)
* ``count`` little-endian 32-bit payload dwords. The last dword is a flags
  word (bit0 fence-after, bit1 irq-on-complete; all other bits must be zero).
"""

from __future__ import annotations

PKT_VERSION = 1
PKT_HEADER_TYPE = 3
PKT_MAX_PAYLOAD_DWORDS = 16

PKT_NOP = 0
PKT_DISPATCH = 1
PKT_DRAW = 2
PKT_COPY = 3
PKT_FILL = 4
PKT_FENCE = 5
PKT_WAIT = 6
PKT_TIMESTAMP = 7
PKT_WRITE_REG = 8
PKT_QUERY_BEGIN = 9
PKT_QUERY_END = 10
PKT_COND_BEGIN = 11
PKT_COND_END = 12
PKT_WAIT_OTHER = 13

PKT_SUPPORTED_OPCODES = (
    PKT_NOP, PKT_DISPATCH, PKT_DRAW, PKT_COPY, PKT_FILL, PKT_FENCE,
    PKT_WAIT, PKT_TIMESTAMP, PKT_WRITE_REG, PKT_QUERY_BEGIN, PKT_QUERY_END,
    PKT_COND_BEGIN, PKT_COND_END, PKT_WAIT_OTHER,
)
PKT_OPCODE_BITMAP = sum(1 << op for op in PKT_SUPPORTED_OPCODES)

# Capability register layout (CP_PKT_CAP): version [7:0], header type [11:8],
# max payload dwords [19:12].
PKT_CAP = (
    (PKT_VERSION & 0xFF)
    | ((PKT_HEADER_TYPE & 0xF) << 8)
    | ((PKT_MAX_PAYLOAD_DWORDS & 0xFF) << 12)
)

FLAG_FENCE_AFTER = 1 << 0
FLAG_IRQ_ON_COMPLETE = 1 << 1
# COND_BEGIN only: invert the 32-bit predicate test.
FLAG_COND_INVERTED = 1 << 2

FAULT_BAD_CONFIG = 0x42
FAULT_PKT_BAD_TYPE = 0x4C
FAULT_PKT_BAD_OPCODE = 0x4D
FAULT_PKT_BAD_COUNT = 0x4E
FAULT_PKT_TRUNCATED = 0x4F
FAULT_PKT_WRAP = 0x50
FAULT_PKT_BAD_FLAGS = 0x51


def header(opcode: int, count: int) -> int:
    """Encode a type-3-style packet header word."""
    if not (0 <= count <= 0x3FFF):
        raise ValueError(f"packet payload count {count} does not fit 14 bits")
    if not (0 <= opcode <= 0xFFFF):
        raise ValueError(f"packet opcode {opcode} does not fit 16 bits")
    return ((PKT_HEADER_TYPE & 0x3) << 30) | (count << 16) | opcode


def packet(opcode: int, payload: list[int]) -> list[int]:
    """Return the packet as 32-bit dwords: header + payload."""
    return [header(opcode, len(payload))] + [w & 0xFFFFFFFF for w in payload]


def _u64_words(value: int) -> list[int]:
    return [value & 0xFFFFFFFF, (value >> 32) & 0xFFFFFFFF]


def nop(flags: int = 0) -> list[int]:
    return packet(PKT_NOP, [flags])


def fence(sequence: int, flags: int = 0) -> list[int]:
    return packet(PKT_FENCE, _u64_words(sequence) + [flags])


def wait(sequence: int, flags: int = 0) -> list[int]:
    return packet(PKT_WAIT, _u64_words(sequence) + [flags])


def timestamp(address: int, flags: int = 0) -> list[int]:
    return packet(PKT_TIMESTAMP, _u64_words(address) + [flags])


def dispatch(descriptor_address: int, flags: int = 0) -> list[int]:
    return packet(PKT_DISPATCH, _u64_words(descriptor_address) + [flags])


def draw(descriptor_address: int, flags: int = 0) -> list[int]:
    return packet(PKT_DRAW, _u64_words(descriptor_address) + [flags])


def copy(descriptor_address: int, flags: int = 0) -> list[int]:
    return packet(PKT_COPY, _u64_words(descriptor_address) + [flags])


def fill(descriptor_address: int, flags: int = 0) -> list[int]:
    return packet(PKT_FILL, _u64_words(descriptor_address) + [flags])


def wait_other(sequence: int, flags: int = 0) -> list[int]:
    return packet(PKT_WAIT_OTHER, _u64_words(sequence) + [flags])

def write_reg(offset: int, value: int, flags: int = 0) -> list[int]:
    return packet(PKT_WRITE_REG,
                  [value & 0xFFFFFFFF, offset & 0xFFFFFFFF, flags])


def query_begin(address: int, flags: int = 0) -> list[int]:
    return packet(PKT_QUERY_BEGIN, _u64_words(address) + [flags])


def query_end(address: int, flags: int = 0) -> list[int]:
    return packet(PKT_QUERY_END, _u64_words(address) + [flags])


def cond_begin(address: int, flags: int = 0) -> list[int]:
    return packet(PKT_COND_BEGIN, _u64_words(address) + [flags])


def cond_end(flags: int = 0) -> list[int]:
    return packet(PKT_COND_END, [0, 0, flags])


def bytes_le(words: list[int]) -> bytes:
    """Encode dwords as little-endian bytes."""
    out = bytearray()
    for word in words:
        out += (word & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(out)
