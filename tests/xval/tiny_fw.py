# SPDX-License-Identifier: Apache-2.0
"""Tiny clean-room RV32I mailbox ping firmware for fast integration tests.

Uses only the checked-in MCU MMIO offsets (0x4000 base) to set STATUS ready
and echo every mailbox PING/message back through MBOX_OUT/MBOX_OUT_SET.
Loaded through the normal simulator ``FW`` command (MCU RAM-load window).
"""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[1]
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

from mcu.mcu_fw import Asm  # noqa: E402

MMIO_BASE = 0x4000


def build_ping_fw() -> bytes:
    a = Asm()
    # STATUS ready word.
    a.li("t0", MMIO_BASE)
    a.li("t1", 1)
    a.sw("t1", "t0", 0)
    a.label("loop")
    # Poll MBOX_IN_CTL bit0 valid.
    a.li("t0", MMIO_BASE + 0x0C)
    a.lw("t2", "t0", 0)
    a.andi("t2", "t2", 1)
    a.beq("t2", "zero", "loop")
    # Acknowledge, echo MBOX_IN to MBOX_OUT, then set MBOX_OUT_SET.
    a.li("t0", MMIO_BASE + 0x10)
    a.li("t1", 1)
    a.sw("t1", "t0", 0)
    a.li("t0", MMIO_BASE + 0x08)
    a.lw("t3", "t0", 0)
    a.li("t0", MMIO_BASE + 0x14)
    a.sw("t3", "t0", 0)
    a.li("t0", MMIO_BASE + 0x18)
    a.li("t1", 1)
    a.sw("t1", "t0", 0)
    a.beq("zero", "zero", "loop")
    return a.resolve()


if __name__ == "__main__":
    sys.stdout.buffer.write(build_ping_fw())
