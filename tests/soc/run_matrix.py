#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bounded deterministic AuroraSoC V2 integration matrix runner.

Every row drives the full-system Verilator ``AuroraSoC`` model with a real
RV32I bare-metal firmware image.  The runner is a host-side orchestrator only:
it runs the simulator, parses the firmware/testbench evidence, checks exact
word/count/fault fields, and records the exact cycle count for each row.  It
does not substitute a host/model backend, claim arbitrary hardware fault
injection, or claim CTS/FPGA or the full SoC fault-injection/soak/board matrix.
Its fault rows use explicit scripted firmware/harness writes to existing RTL
controls and malformed descriptors/mailbox commands under bounded polls.

Rows:
  legacy-vecadd       legacy MMIO launch + CPU/GPU vecadd
  legacy-ring         legacy CP ring DISPATCH/TIMESTAMP/FENCE + vecadd
  legacy-triangle32   legacy 32x32 triangle (VS -> raster -> FS -> ROP)
  legacy-shared       legacy shared-memory reduction with BAR.SYNC + 496 sum
  uma-dram            CPU/GPU shared DRAM/UMA buffers + coherence/alias probe
  mmu-sv39            Sv39 remap, ASID context, data/fetch faults, 2-warp MMU
  ring-multi          two CP contexts, per-context page tables, fault/hang/
                      reset recovery, coherent L2 invalidate/repair
  ring-preempt        multi-context CP mid-grid preemption + cursor restore
  boot-mcu            GPU MCU firmware download/boot, mailbox, CP ownership
                      handoff/handback and legacy-path fallback
  fault-mem-l2        scripted CPU unmapped access, L2 SECDED single/double
                      injection, scrub fault, policy rejection, coherence
                      host-write invalidate and clean legacy rerun
  fault-cp            scripted CP ring config/opcode/descriptor faults, CP-VM
                      ring/descriptor translation faults, CU trap record,
                      clear/reset recovery and clean legacy rerun
  fault-mcu           scripted MCU boot trap, mailbox timeout/error replies,
                      rejected boot-update header, warm reboot and legacy rerun
  fault-dma           scripted async-DMA descriptor fault, fault isolation,
                      repair/clear recovery, soft reset/reinit and legacy rerun
  fault-iommu         real MCU firmware device-IOMMU self-test/fault record,
                      host clear, warm reset/reboot and legacy rerun (bounded)
  soak-board          bounded repeated CPU/GPU/DRAM UMA coherence iterations
                      with periodic L2 flush/invalidate and exact checksum

Usage (after building the SoC model + firmware):
  python3 tests/soc/run_matrix.py
  python3 tests/soc/run_matrix.py --only legacy-vecadd,ring-preempt
  python3 tests/soc/run_matrix.py --json build/soc/soc_matrix.json
  python3 tests/soc/run_matrix.py --build   # locked JOBS=2 build_soc.sh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIM = "build/soc_obj/aurora_soc_sim"
DEFAULT_FW_DIR = "build/soc"
DEFAULT_MCU_FW = "build/gpu-fw/gpu_fw.bin"
DEFAULT_JSON = "build/soc/soc_matrix.json"
DEFAULT_LOG_DIR = "build/soc/matrix_logs"
BUILD_LOCK = "/tmp/opencode/aurora-build.lock"


class MatrixError(RuntimeError):
    """Raised when a row output does not match its exact evidence contract."""


@dataclass(frozen=True)
class Row:
    name: str
    coverage: tuple[str, ...]
    firmware: str
    args: tuple[str, ...]
    max_cycles: int
    words: int
    description: str
    max_wall_seconds: float = 1800.0
    max_log_bytes: int = 2_000_000


ROWS: tuple[Row, ...] = (
    Row(
        "legacy-vecadd", ("legacy", "cpu_boot", "compute"),
        "soc_firmware.bin", (), 5_000_000, 64,
        "legacy MMIO vecadd: 32 A + 32 C words, status/exit exact",
    ),
    Row(
        "legacy-ring", ("legacy", "cp_ring", "compute"),
        "soc_ring.bin", ("--ring",), 5_000_000, 64,
        "legacy CP ring DISPATCH/TIMESTAMP/FENCE vecadd: 32 A + 32 C words",
    ),
    Row(
        "legacy-triangle32", ("legacy", "graphics"),
        "soc_triangle32.bin", ("--triangle32",), 5_000_000, 1024,
        "legacy 32x32 triangle: 392 fragments/pixels and 1024 fb words",
    ),
    Row(
        "legacy-shared", ("legacy", "compute", "shared_memory",
                          "workgroup_barrier", "reduction"),
        "soc_shared_reduce.bin", ("--shared-reduce",), 5_000_000, 9,
        "legacy shared-memory barrier reduction: sum(0..31)=496, "
        "8 evidence + 1 output word",
    ),
    Row(
        "uma-dram", ("uma", "dram", "coherence"),
        "soc_uma.bin", ("--uma",), 5_000_000, 74,
        "CPU+GPU shared DRAM/UMA: 32 A + 32 C + 10 evidence words",
    ),
    Row(
        "mmu-sv39", ("mmu", "sv39", "faults", "context_restore"),
        "soc_mmu.bin", ("--mmu",), 10_000_000, 151,
        "Sv39 remap/ASID/data+4 fetch faults/2-warp: 144 output+16 ev+7 PTE",
    ),
    Row(
        "ring-multi", ("cp_ring", "multi_context", "fault_isolation",
                       "reset_recovery", "l2_invalidate_repair", "mmu"),
        "soc_ring_multi.bin", ("--ring-multi",), 10_000_000, 200,
        "two contexts, per-context PT, hang/CU/page-fault isolation, reset, "
        "coherent L2 invalidate/repair: 72 ev + 128 phys words",
    ),
    Row(
        "ring-preempt", ("cp_ring", "multi_context", "preemption",
                         "context_restore"),
        "soc_ring_preempt.bin", ("--ring-preempt",), 10_000_000, 464,
        "mid-grid CP preempt -> second context -> resume: 16 ev + 448 words",
    ),
    Row(
        "boot-mcu", ("firmware_boot", "mailbox", "ownership", "legacy",
                     "uma"),
        "soc_boot_mcu.bin", ("--boot-mcu",), 20_000_000, 90,
        "MCU firmware download/boot, mailbox ping/heartbeat, CP ownership "
        "handoff + MCU vecadd ring, handback + legacy fallback: 26 ev + 64 phys",
    ),
    Row(
        "fault-mem-l2", ("cpu_unmapped_access", "gpu_l2_ecc_fault",
                         "l2_fault_recovery", "l2_coherence_invalidate",
                         "scrub_fault_recovery", "legacy_rerun"),
        "soc_fault_mem.bin", ("--fault-mem",), 10_000_000, 136,
        "scripted unmapped CPU access, L2 single/double ECC injection, scrub "
        "fault, policy reject/clear, host coherent invalidate and legacy rerun: "
        "40 ev + 96 result words",
    ),
    Row(
        "fault-cp", ("cp_ring_fault", "cp_descriptor_fault", "cp_vm_fault",
                     "cu_fault", "reset_recovery", "legacy_rerun"),
        "soc_fault_cp.bin", ("--fault-cp",), 15_000_000, 256,
        "CP ring/descriptor/CU-trap/CP-VM faults with precise evidence, "
        "clear/reset recovery and legacy rerun: 64 ev + 192 output words",
    ),
    Row(
        "fault-mcu", ("mcu_boot_fault", "mcu_mailbox_timeout",
                      "mcu_mailbox_fault", "mcu_update_fault",
                      "mcu_reset_recovery", "legacy_rerun"),
        "soc_fault_mcu.bin", ("--fault-mcu",), 20_000_000, 140,
        "MCU boot trap, unbooted mailbox timeout/cancel, invalid opcode/arg, "
        "rejected update header, warm reset/reboot and legacy rerun: "
        "44 ev + 96 result words",
    ),
    Row(
        "fault-dma", ("dma_fault", "dma_fault_isolation",
                      "dma_reset_recovery", "legacy_rerun"),
        "soc_fault_dma.bin", ("--fault-dma",), 10_000_000, 248,
        "async-DMA reserved-word descriptor fault with completion record, "
        "GPU isolation, repair/clear, soft reset/reinit and legacy rerun: "
        "40 ev + 208 data/CQ/result words",
    ),
    Row(
        "fault-iommu", ("iommu_selftest_faults", "iommu_fault_record",
                        "iommu_reset_recovery", "mcu_fault", "legacy_rerun"),
        "soc_fault_iommu.bin", ("--fault-iommu",), 1_000_000, 128,
        "MCU firmware device-IOMMU self-test bitmap/fault record, host clear, "
        "warm reboot recovery and legacy rerun: 32 ev + 96 result words",
    ),
    Row(
        "soak-board", ("cpu_gpu_dram_soak", "board_soak_proxy",
                       "coherence", "l2_flush_invalidate", "bounded_runtime"),
        "soc_board_soak.bin", ("--soak-board",), 200_000, 112,
        "bounded 8-iteration CPU/GPU/DRAM UMA coherence soak with periodic "
        "L2 flush/invalidate and exact checksum: 16 ev + 96 result words",
    ),
)

REQUIRED_COVERAGE = frozenset({
    "multi_context", "preemption", "context_restore", "uma", "sv39",
    "faults", "l2_invalidate_repair", "firmware_boot", "mailbox",
    "ownership", "fault_isolation", "reset_recovery", "legacy",
    "cpu_unmapped_access", "gpu_l2_ecc_fault", "l2_fault_recovery",
    "l2_coherence_invalidate", "scrub_fault_recovery", "cp_ring_fault",
    "cp_descriptor_fault", "cp_vm_fault", "cu_fault", "mcu_boot_fault",
    "mcu_mailbox_timeout", "mcu_mailbox_fault", "mcu_update_fault",
    "mcu_reset_recovery", "dma_fault", "dma_fault_isolation",
    "dma_reset_recovery", "legacy_rerun", "iommu_selftest_faults",
    "iommu_fault_record", "iommu_reset_recovery", "mcu_fault",
    "cpu_gpu_dram_soak", "board_soak_proxy", "coherence",
    "l2_flush_invalidate", "bounded_runtime",
    "shared_memory", "workgroup_barrier", "reduction",
})

ROW_BY_NAME = {row.name: row for row in ROWS}
PASS_PREFIX = "soc_tb: PASS ("


def _field(line: str, name: str) -> str:
    m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"=([^\s)]+)", line)
    if not m:
        raise MatrixError(f"missing field {name}= in testbench line: {line}")
    return m.group(1)


def _int_field(line: str, name: str) -> int:
    raw = _field(line, name)
    try:
        return int(raw, 0)
    except ValueError as exc:
        raise MatrixError(f"non-integer field {name}={raw!r}") from exc


def _need(cond: bool, message: str) -> None:
    if not cond:
        raise MatrixError(message)


def _slash_ints(line: str, name: str, count: int) -> tuple[int, ...]:
    raw = _field(line, name)
    parts = raw.split("/")
    if len(parts) != count:
        raise MatrixError(f"field {name}={raw!r} expected {count} '/'-parts")
    try:
        return tuple(int(p, 0) for p in parts)
    except ValueError as exc:
        raise MatrixError(f"non-integer field {name}={raw!r}") from exc


def _need_uart(output: str, *markers: str) -> None:
    for marker in markers:
        _need(marker in output, f"missing UART marker {marker!r}")


def _pass_line(output: str) -> str:
    _need("soc_tb: FAIL" not in output, "testbench reported FAIL")
    lines = [ln for ln in output.splitlines() if ln.startswith(PASS_PREFIX)]
    _need(len(lines) == 1, f"expected one PASS line, found {len(lines)}")
    return lines[0]


def _common_600d(line: str) -> None:
    _need(_int_field(line, "exit") == 0x600D0000, "exit code mismatch")
    _need(_int_field(line, "status") == 0x600D0000, "status word mismatch")


def verify_legacy_vecadd(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "vecadd", "mode mismatch")
    _common_600d(line)
    for name in ("errors", "ab_errors", "mmu2w_errors"):
        _need(_int_field(line, name) == 0, f"{name} != 0")
    for name in ("ptes_ok", "mmu2w_ev", "mmu_ev"):
        _need(_int_field(line, name) == 1, f"{name} != 1")
    _need_uart(output, "VECADD OK\n", "GPU done, fence_ack=0x00000001")
    _need("VECADD OK (ring)" not in output, "unexpected ring marker")
    return {"mode": "vecadd", "words": 64}


def verify_legacy_ring(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "vecadd", "mode mismatch")
    _common_600d(line)
    for name in ("errors", "ab_errors", "mmu2w_errors"):
        _need(_int_field(line, name) == 0, f"{name} != 0")
    for name in ("ptes_ok", "mmu2w_ev", "mmu_ev"):
        _need(_int_field(line, name) == 1, f"{name} != 1")
    _need_uart(output, "VECADD OK (ring)", "CP ring drained, irq_status=0x00000005")
    return {"mode": "ring", "words": 64}


def verify_legacy_triangle32(output: str, line: str) -> dict[str, object]:
    _need(line.startswith("soc_tb: PASS (triangle32x32 "), "triangle mode mismatch")
    _need(_int_field(line, "exit") == 0x7A110000, "triangle exit mismatch")
    _need(_int_field(line, "status") == 0x7A110000, "triangle status mismatch")
    _need(_int_field(line, "fragments") == 392, "fragment count != 392")
    _need(_int_field(line, "pixels") == 392, "pixel count != 392")
    _need(_int_field(line, "center") == 0xFFFF2020, "center pixel mismatch")
    _need_uart(output, "TRIANGLE OK\n")
    return {"mode": "triangle32", "fragments": 392, "pixels": 392,
            "words": 1024}


def verify_legacy_shared(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "shared-reduce", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "SHARED REDUCE OK\n")
    sum_v = _need_int(line, "sum", 496)
    kernel_words = _int_field(line, "kernel_words")
    _need(kernel_words > 0, "kernel_words == 0")
    fence = _need_int(line, "fence", 0x33)
    _need_int(line, "errors", 0)
    evidence = _need_int(line, "evidence", 8)
    _need_int(line, "words", 9)
    return {"mode": "shared-reduce", "sum": sum_v,
            "kernel_words": kernel_words, "fence": fence,
            "evidence_words": evidence, "words": 9}


def verify_uma_dram(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "uma", "mode mismatch")
    _need(_int_field(line, "exit") == 0x554D0000, "UMA exit mismatch")
    _need(_int_field(line, "status") == 0x554D0000, "UMA status mismatch")
    _need(_int_field(line, "C_errors") == 0, "C_errors != 0")
    _need(_int_field(line, "A_errors") == 0, "A_errors != 0")
    _need_uart(output, "UMA OK\n")
    _need("ev=554d4101/32/7/131" in line, "UMA evidence 1 mismatch")
    _need("alias=5a5a5a5a/a5a5a5a5" in line, "UMA alias evidence mismatch")
    _need("ev2=554d4102/100/107/231" in line, "UMA evidence 2 mismatch")
    dram_acc = _int_field(line, "dram_acc")
    dram_wr = _int_field(line, "dram_wr")
    _need(dram_acc > 0 and dram_wr > 0, "DRAM counters not active")
    return {"mode": "uma", "dram_acc": dram_acc, "dram_wr": dram_wr,
            "words": 74}


def verify_mmu_sv39(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "mmu", "mode mismatch")
    _common_600d(line)
    for name in ("errors", "ab_errors", "mmu2w_errors"):
        _need(_int_field(line, name) == 0, f"{name} != 0")
    for name in ("ptes_ok", "mmu2w_ev", "mmu_ev"):
        _need(_int_field(line, name) == 1, f"{name} != 1")
    _need_uart(output, "VECADD OK (mmu)", "MMU FAULT OK", "MMU CTX OK",
               "IFETCH OK", "IFETCH FAULT OK", "MMU 2WARP OK")
    fault_line = (
        "soc_tb: mmu fault evidence data=0x03000201 va=0x40002000 flush=0 "
        "ifetch=0x03020301/0x03020701/0x03020201/0x03020801 ok=1"
    )
    _need(fault_line in output, "MMU fault evidence mismatch")
    return {"mode": "mmu", "data_fault": "0x03000201",
            "data_va": "0x40002000", "fetch_faults":
            "0x03020301/0x03020701/0x03020201/0x03020801", "words": 151}


def verify_ring_multi(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "ring-multi", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "CP RING MULTI OK",
               "ring-multi: context fault isolated, context 0 drained",
               "ring-multi: ctx0 drained while ctx1 hung",
               "ring-multi: hang cleared, ctx1 recovered",
               "ring-multi: second hang reset, both contexts healthy",
               "ring-multi: fault evidence cleared, ctx1 untouched",
               "ring-multi: ctx1 page fault isolated, ctx0 completed")
    iso = re.search(
        r"iso ctx0 h=(0x[0-9a-f]+) f=(0x[0-9a-f]+) fault=(0x[0-9a-f]+) "
        r"ctx1 h=(0x[0-9a-f]+) f=(0x[0-9a-f]+) fault=(0x[0-9a-f]+)", line)
    _need(iso is not None, "missing isolation evidence")
    assert iso is not None
    _need(tuple(int(v, 0) for v in iso.groups()) ==
          (0x60, 0x33, 0, 0x40, 0x22, 0x40), "isolation snapshot mismatch")
    _need("coh w=0 " not in line and " hit=0 " not in line and
          " inv=0 " not in line and "pub0=3 pub1=3" in line,
          "coherence/invalidations or publication evidence mismatch")
    _need("hang f=0x48 head=0x0 op=0x6 st=0x" in line, "hang fault mismatch")
    _need("ev code=0x6 pc=0x40008 info=0x1 op=0x1 "
          "cu=0x60001 cupc=0x40008" in line, "precise CU/CP fault mismatch")
    return {"mode": "ring-multi", "words": 200}


def verify_ring_preempt(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "ring-preempt", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "CP RING PREEMPT OK",
               "ring-preempt: ctx0 paused saved_wg=0x")
    saved = _int_field(line, "saved_wg")
    drain = _int_field(line, "drain")
    _need(1 <= saved < 8, f"saved_wg {saved} outside [1,8)")
    _need(0 < drain <= 1000, f"drain {drain} outside (0,1000]")
    pause = _int_field(line, "pause_status")
    final = _int_field(line, "final_status")
    _need((pause & 0x1) != 0 and (pause & 0xC) == 0, "pause status mismatch")
    _need((final & 0x1) == 0 and (final & 0x2) != 0, "resume status mismatch")
    _need(_int_field(line, "ctx1_h") == 0x20, "ctx1 head mismatch")
    _need(_int_field(line, "ctx1_f") == 0xB1, "ctx1 fence mismatch")
    _need(_int_field(line, "ctx0_h") == 0x20, "ctx0 head mismatch")
    _need(_int_field(line, "ctx0_f") == 0xA1, "ctx0 fence mismatch")
    _need(_int_field(line, "a_words") == 256, "a_words mismatch")
    _need(_int_field(line, "b_words") == 192, "b_words mismatch")
    _need(_int_field(line, "total_words") == 448, "total_words mismatch")
    _need(_int_field(line, "a_errors") == 0, "a_errors != 0")
    _need(_int_field(line, "b_errors") == 0, "b_errors != 0")
    return {"mode": "ring-preempt", "saved_wg": saved, "drain": drain,
            "pause_status": pause, "final_status": final, "words": 464}


def verify_boot_mcu(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "boot-mcu", "mode mismatch")
    _need(_int_field(line, "exit") == 0x4D430000, "boot-mcu exit mismatch")
    _need(_int_field(line, "status") == 0x4D430000, "boot-mcu status mismatch")
    _need_uart(output, "BOOT-MCU: legacy pre OK", "MCU BOOT OK",
               "MCU OWNER OK", "MCU HANDBACK OK", "BOOT MCU OK")
    fw_words = _int_field(line, "fw_words")
    heartbeat = _int_field(line, "heartbeat")
    ping = _int_field(line, "ping")
    owned = _int_field(line, "owned")
    handback = _int_field(line, "handback")
    fence = _int_field(line, "fence")
    cp_head = _int_field(line, "cp_head")
    cmds = _int_field(line, "cmds")
    _need(fw_words > 0, "fw_words == 0")
    _need(heartbeat != 0, "heartbeat == 0")
    _need(ping == 0x12345678, "PING echo mismatch")
    _need((owned & 0x87) == 0x83, "owned CP status mismatch")
    _need((handback & 0x83) == 0x03, "handback CP status mismatch")
    _need(fence == 0x21, "MCU fence mismatch")
    _need(cp_head == 0x20, "MCU CP head mismatch")
    _need(cmds == 7, "mailbox command count != 7")
    _need(_int_field(line, "ring_words") == 32, "ring_words != 32")
    _need(_int_field(line, "legacy_c_words") == 32, "legacy_c_words != 32")
    _need(_int_field(line, "a_words") == 32, "a_words != 32")
    _need(_int_field(line, "c_errors") == 0, "c_errors != 0")
    _need(_int_field(line, "a_errors") == 0, "a_errors != 0")
    return {"mode": "boot-mcu", "fw_words": fw_words,
            "heartbeat": heartbeat, "ping": ping, "owned": owned,
            "handback": handback, "fence": fence, "cp_head": cp_head,
            "cmds": cmds, "words": 90}


def _need_int(line: str, name: str, want: int) -> int:
    got = _int_field(line, name)
    _need(got == want, f"{name}={got:#x} expected {want:#x}")
    return got


def verify_fault_mem(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "fault-mem", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "FAULT MEM L2 OK\n")
    _need(_field(line, "cpu_unmapped") == "0/0", "CPU unmapped contract mismatch")
    for name, want in (
            ("base_errors", 0), ("single_corr", 1), ("single_unc", 0),
            ("single_fault", 0), ("single_errors", 0), ("double_unc", 1),
            ("double_corr", 0), ("double_fault", 1), ("double_l2", 1),
            ("double_errors", 16), ("double_clear", 0), ("double_recover", 0),
            ("scrub_fault", 1), ("scrub_comp", 0), ("scrub_repair", 1),
            ("scrub_bit", 1), ("scrub_clear", 1), ("scrub_errors", 0),
            ("policy_status", 4), ("policy_count", 1), ("policy_last", 3),
            ("policy_clear", 0), ("policy_valid", 1), ("policy_restore", 0),
            ("coh_ok", 1), ("coh_errors", 0), ("flush_inv", 1),
            ("legacy_errors", 0), ("evidence", 40), ("words", 136)):
        _need_int(line, name, want)
    _need(_slash_ints(line, "single_scrub", 3) == (1, 1, 1),
          "single scrub deltas mismatch")
    _need(_slash_ints(line, "double_scrub", 2) == (0, 0),
          "double scrub deltas mismatch")
    return {"mode": "fault-mem", "evidence_words": 40,
            "single_corr": 1, "double_errors": 16, "legacy_errors": 0,
            "words": 136}


def verify_fault_cp(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "fault-cp", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "FAULT CP OK\n")
    expected = {
        "cp_count": 4,
        "cfg_code": 0x42, "cfg_head": 0, "cfg_info": 1, "cfg_op": 0,
        "cfg_addr_lo": 0, "cfg_recover_head": 0x20, "cfg_recover_fence": 0x90,
        "cmd_code": 0x40, "cmd_head": 0, "cmd_info": 1, "cmd_op": 0xee,
        "cmd_addr_lo": 0, "cmd_recover_head": 0x20,
        "cmd_recover_fence": 0x90,
        "desc_code": 0x41, "desc_head": 0, "desc_info": 1, "desc_op": 1,
        "desc_addr_lo": 0, "desc_recover_head": 0x20,
        "desc_recover_fence": 0x90, "desc_errors": 0,
        "vmr_code": 0x49, "vmr_head": 0, "vmr_info": 0x00048001,
        "vmr_op": 0, "vmr_addr_lo": 0x40000000, "vmr_mmu_code": 0x102,
        "vmr_mmu_addr": 0x40000000, "vmr_recover_head": 0x20,
        "vmr_recover_fence": 0x91,
        "vmd_code": 0x4a, "vmd_head": 0, "vmd_info": 0x00048001,
        "vmd_op": 1, "vmd_addr_lo": 0x40001000, "vmd_mmu_code": 0x102,
        "vmd_mmu_addr": 0x40001000, "vmd_recover_head": 0x20,
        "vmd_recover_fence": 0x92, "vmd_errors": 0,
        "cu_code": 6, "cu_head": 0, "cu_pc": 0x41008, "cu_op": 1,
        "cu_info": 1, "cu_addr_lo": 0, "cu_window": 0x00060001,
        "cu_window_pc": 0x41008, "cu_reset_head": 0x20,
        "cu_reset_fence": 0x93, "cu_reset_errors": 0,
        "legacy_errors": 0, "legacy_fence": 0x44,
        "run1_errors": 0, "run2_errors": 0, "run3_errors": 0,
        "a_errors": 0, "b_errors": 0, "evidence": 64, "words": 256,
    }
    for name, want in expected.items():
        _need_int(line, name, want)
    return {"mode": "fault-cp", "evidence_words": 64,
            "cp_faults": ["0x42", "0x40", "0x41", "0x49", "0x4a", "0x6"],
            "words": 256}


def verify_fault_mcu(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "fault-mcu", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "FAULT MCU OK\n")
    _need(_int_field(line, "fw_words") > 0, "fw_words == 0")
    _need(_int_field(line, "heartbeat") > 0, "heartbeat == 0")
    hb = _slash_ints(line, "heartbeat_reply", 3)
    _need(hb[0] > 0 and hb[1] == 0 and hb[2] == 0,
          f"heartbeat_reply={hb}")
    _need(_slash_ints(line, "ping", 3) == (0x12345678, 0, 0),
          "ping mismatch")
    _need(_slash_ints(line, "ping2", 3) == (0x2468ace0, 0, 0),
          "ping2 mismatch")
    _need(_slash_ints(line, "badop", 3) == (0xdead0007, 1, 1),
          "bad-op mismatch")
    _need(_slash_ints(line, "badarg", 3) == (0xffffffff, 1, 1),
          "bad-arg mismatch")
    _need(_slash_ints(line, "update", 3) == (0x10000174, 1, 1),
          "update reject mismatch")
    _need(_slash_ints(line, "update_last", 2) == (1, 0x101),
          "update persistent fault mismatch")
    _need(_slash_ints(line, "warm_ping", 3) == (0x13579bdf, 0, 0),
          "warm ping mismatch")
    _need(_int_field(line, "warm_heartbeat") > 0, "warm_heartbeat == 0")
    expected = {
        "trap_status": 0x5, "trap_irq": 0x4, "trap_heartbeat": 0,
        "reset_status": 0, "timeout_status": 0x8, "timeout_out": 0,
        "timeout_polls": 512, "cancel_status": 0, "boot_status": 0x3,
        "update_rejected": 1, "boot_count_before": 1, "warm_status": 0x3,
        "boot_count_after": 2, "legacy_errors": 0, "legacy_fence": 0x5a,
        "a_errors": 0, "b_errors": 0, "c_errors": 0, "evidence": 44,
        "words": 140,
    }
    for name, want in expected.items():
        _need_int(line, name, want)
    return {"mode": "fault-mcu", "evidence_words": 44,
            "timeout_polls": 512, "boot_count_after": 2, "words": 140}


def verify_fault_dma(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "fault-dma", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "FAULT DMA OK\n")
    expected = {
        "cap": 0x40104001, "fault_status": 5, "fault_count": 1,
        "last_fault": 0x03000057, "last_addr_lo": 0x32040,
        "last_addr_hi": 0, "last_desc_lo": 0x32040,
        "last_op": 0x01005701, "head": 64, "completions": 1,
        "cq_count": 2, "cq_seq": 3, "iso_errors": 0,
        "fault_after_iso": 1, "head_after_iso": 64,
        "recover_completions": 2, "recover_head": 128,
        "recover_cq_count": 3, "recover_cq_seq": 4, "recover_fault": 0,
        "recover_bytes": 0x80, "recover_last_op": 0,
        "reset_ctl": 0, "reset_status": 0, "reset_ring_base": 0,
        "reset_ring_size": 0, "reset_cq_base": 0, "reset_cq_size": 0,
        "reset_cq_seq": 1, "reset_fault_count": 0, "reset_completions": 0,
        "post_completions": 1, "post_head": 64, "post_cq_count": 1,
        "post_cq_seq": 2, "post_fault_count": 0, "post_fault": 0,
        "mem_errors": 0, "legacy_errors": 0, "a_errors": 0,
        "b_errors": 0, "c_errors": 0, "evidence": 40, "words": 248,
    }
    for name, want in expected.items():
        _need_int(line, name, want)
    return {"mode": "fault-dma", "evidence_words": 40,
            "dma_fault": "0x03000057", "dma_recovered": True,
            "words": 248}


def verify_fault_iommu(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "fault-iommu", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "FAULT IOMMU OK\n")
    _need(_int_field(line, "fw_words") > 0, "fw_words == 0")
    _need(_int_field(line, "heartbeat") > 0, "heartbeat == 0")
    expected = {
        "boot_status": 0x3, "test_result": 0xff, "init_status": 0x70983,
        "ctl": 1, "pasid": 0, "table_base": 0x3c00, "table_size": 8,
        "mapped_word": 0x13572468, "mapped_status": 0,
        "clear_reply": 0, "clear_status": 0, "post_status": 0x70983,
        "fault_lo": 0x40000000, "fault_hi": 0, "fault_code": 9,
        "fault_pasid": 7, "fault_write": 0, "post_state": 0x70983,
        "post_lo": 0x40000000, "warm_status": 0x3, "warm_test": 0xff,
        "legacy_errors": 0, "a_errors": 0, "b_errors": 0, "c_errors": 0,
        "evidence": 32, "words": 128,
    }
    for name, want in expected.items():
        _need_int(line, name, want)
    _need(_slash_ints(line, "badarg", 3) == (0xffffffff, 1, 1),
          "badarg mismatch")
    _need(_slash_ints(line, "warm_ping", 3) == (0x13579bdf, 0, 0),
          "warm_ping mismatch")
    return {"mode": "fault-iommu", "evidence_words": 32,
            "iommu_selftest_bitmap": "0xff",
            "iommu_last_fault": "0x40000000/code9/PASID7/read",
            "iommu_reset_recovered": True, "words": 128}


def _soak_checksum() -> int:
    acc = 0x12345678
    for i in range(32):
        c = (i << 2) + 91
        acc = (acc * 131 + c + i) & 0xffffffff
    return acc


def verify_soak_board(output: str, line: str) -> dict[str, object]:
    _need(_field(line, "mode") == "soak-board", "mode mismatch")
    _common_600d(line)
    _need_uart(output, "SOAK BOARD OK\n")
    expected = {
        "iterations": 8, "words_verified": 256,
        "checksum": _soak_checksum(), "c0": 91, "c31": 215,
        "fence": 8, "flushes": 2, "errors": 0,
        "evidence": 16, "a_errors": 0, "b_errors": 0, "c_errors": 0,
        "words": 112,
    }
    for name, want in expected.items():
        _need_int(line, name, want)
    _need(_slash_ints(line, "alias", 2) == (0x5a5a5a5a, 0xa5a5a5a5),
          "alias mismatch")
    return {"mode": "soak-board", "iterations": 8,
            "words_verified": 256, "checksum": hex(_soak_checksum()),
            "evidence_words": 16, "words": 112}


VERIFIERS: dict[str, Callable[[str, str], dict[str, object]]] = {
    "legacy-vecadd": verify_legacy_vecadd,
    "legacy-ring": verify_legacy_ring,
    "legacy-triangle32": verify_legacy_triangle32,
    "legacy-shared": verify_legacy_shared,
    "uma-dram": verify_uma_dram,
    "mmu-sv39": verify_mmu_sv39,
    "ring-multi": verify_ring_multi,
    "ring-preempt": verify_ring_preempt,
    "boot-mcu": verify_boot_mcu,
    "fault-mem-l2": verify_fault_mem,
    "fault-cp": verify_fault_cp,
    "fault-mcu": verify_fault_mcu,
    "fault-dma": verify_fault_dma,
    "fault-iommu": verify_fault_iommu,
    "soak-board": verify_soak_board,
}


def verify_row(row: Row, output: str) -> dict[str, object]:
    if row.name not in VERIFIERS:
        raise MatrixError(f"no verifier for row {row.name}")
    line = _pass_line(output)
    evidence = VERIFIERS[row.name](output, line)
    cycles_m = re.search(r"cycles=(\d+)", line)
    if not cycles_m:
        raise MatrixError(f"missing cycles= in testbench line: {line}")
    cycles = int(cycles_m.group(1))
    if cycles <= 0:
        raise MatrixError(f"non-positive cycles={cycles}")
    evidence.update({
        "row": row.name,
        "coverage": list(row.coverage),
        "firmware": row.firmware,
        "args": list(row.args),
        "cycles": cycles,
        "words_checked": row.words,
        "description": row.description,
    })
    return evidence


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_build() -> None:
    cmd = [
        "flock", BUILD_LOCK, "env", "JOBS=2", "VERILATOR_OPT=-O0",
        str(ROOT / "scripts" / "build_soc.sh"),
    ]
    print("[soc-matrix] building:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def canonical_digest(obj: object) -> str:
    """Deterministic SHA-256 of canonical JSON for evidence records."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def finalize_row(evidence: dict[str, object]) -> dict[str, object]:
    out = dict(evidence)
    out["evidence_sha256"] = canonical_digest(out)
    return out


def _is_hex_digest(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def summary_resource_bounds(selected: list[Row], timeout: float,
                            max_log_bytes: int, sim_sha: str) -> dict:
    return {
        "per_row_wall_timeout_s": {
            row.name: min(float(timeout), float(row.max_wall_seconds))
            for row in selected
        },
        "per_row_max_cycles": {
            row.name: row.max_cycles for row in selected
        },
        "per_row_max_log_bytes": {
            row.name: min(int(max_log_bytes), int(row.max_log_bytes))
            for row in selected
        },
        "simulator_sha256": sim_sha,
    }


def validate_summary(summary: object) -> dict[str, object]:
    """Re-validate a recorded matrix summary and all row evidence digests."""
    if not isinstance(summary, dict):
        raise MatrixError("summary is not a JSON object")
    if summary.get("schema") != "aurora-soc-v2-matrix/1":
        raise MatrixError(f"unexpected summary schema {summary.get('schema')!r}")
    if summary.get("failures") != 0:
        raise MatrixError(f"summary reports failures={summary.get('failures')!r}")
    rows = summary.get("rows")
    if not isinstance(rows, list) or not rows:
        raise MatrixError("summary has no rows list")
    seen: set[str] = set()
    total_cycles = 0
    total_words = 0
    for entry in rows:
        if not isinstance(entry, dict):
            raise MatrixError("row evidence is not an object")
        name = entry.get("row")
        if name not in ROW_BY_NAME:
            raise MatrixError(f"unknown row {name!r}")
        if name in seen:
            raise MatrixError(f"duplicate row {name!r}")
        seen.add(name)
        row = ROW_BY_NAME[name]
        if entry.get("coverage") != list(row.coverage):
            raise MatrixError(f"{name}: coverage mismatch")
        if entry.get("firmware") != row.firmware:
            raise MatrixError(f"{name}: firmware mismatch")
        if entry.get("args") != list(row.args):
            raise MatrixError(f"{name}: args mismatch")
        if entry.get("words_checked") != row.words:
            raise MatrixError(f"{name}: words_checked mismatch")
        cycles = entry.get("cycles")
        if not isinstance(cycles, int) or isinstance(cycles, bool) or cycles <= 0:
            raise MatrixError(f"{name}: invalid cycles {cycles!r}")
        if cycles > row.max_cycles:
            raise MatrixError(f"{name}: cycles exceed row max_cycles")
        rb_row = entry.get("resource_bounds")
        if not isinstance(rb_row, dict):
            raise MatrixError(f"{name}: missing resource_bounds")
        if rb_row.get("max_cycles") != row.max_cycles:
            raise MatrixError(f"{name}: row resource_bounds.max_cycles mismatch")
        wall = rb_row.get("max_wall_seconds")
        logb = rb_row.get("max_log_bytes")
        if (not isinstance(wall, (int, float)) or isinstance(wall, bool) or
                wall <= 0 or wall > float(row.max_wall_seconds)):
            raise MatrixError(f"{name}: invalid row max_wall_seconds")
        if (not isinstance(logb, int) or isinstance(logb, bool) or
                logb <= 0 or logb > int(row.max_log_bytes)):
            raise MatrixError(f"{name}: invalid row max_log_bytes")
        for key in ("sim_sha256", "firmware_sha256", "log_sha256",
                    "evidence_sha256"):
            if not _is_hex_digest(entry.get(key)):
                raise MatrixError(f"{name}: missing/invalid {key}")
        digest = entry.get("evidence_sha256")
        body = {k: v for k, v in entry.items() if k != "evidence_sha256"}
        if canonical_digest(body) != digest:
            raise MatrixError(f"{name}: evidence_sha256 mismatch")
        total_cycles += cycles
        total_words += int(entry["words_checked"])
    names = [str(entry["row"]) for entry in rows]
    if summary.get("rows_sha256") != canonical_digest(rows):
        raise MatrixError("summary rows_sha256 mismatch")
    rb = summary.get("resource_bounds")
    if not isinstance(rb, dict):
        raise MatrixError("summary resource_bounds missing")
    want_keys = {"per_row_wall_timeout_s", "per_row_max_cycles",
                 "per_row_max_log_bytes", "simulator_sha256"}
    if set(rb) != want_keys:
        raise MatrixError("summary resource_bounds keys mismatch")
    sim_sha = rb.get("simulator_sha256")
    sim_vals = {entry.get("sim_sha256") for entry in rows}
    if not _is_hex_digest(sim_sha) or sim_vals != {sim_sha}:
        raise MatrixError("summary simulator sha mismatch")
    for key, row_key in (("per_row_wall_timeout_s", "max_wall_seconds"),
                         ("per_row_max_cycles", "max_cycles"),
                         ("per_row_max_log_bytes", "max_log_bytes")):
        table = rb.get(key)
        if not isinstance(table, dict) or list(table) != names:
            raise MatrixError(f"summary {key} row set/order mismatch")
        for entry in rows:
            row = ROW_BY_NAME[str(entry["row"])]
            val = table[str(entry["row"])]
            if key == "per_row_wall_timeout_s":
                ok = (isinstance(val, (int, float)) and not isinstance(val, bool)
                      and 0 < val <= float(row.max_wall_seconds))
            elif key == "per_row_max_cycles":
                ok = val == row.max_cycles
            else:
                ok = (isinstance(val, int) and not isinstance(val, bool)
                      and 0 < val <= int(row.max_log_bytes))
            if not ok:
                raise MatrixError(f"summary {key} invalid for {row.name}")
            if entry["resource_bounds"][row_key] != val:
                raise MatrixError(
                    f"{row.name}: entry/summary {row_key} mismatch")
    ev = summary.get("evidence")
    if not isinstance(ev, dict):
        raise MatrixError("summary evidence index missing")
    if ev.get("row_order") != names:
        raise MatrixError("summary evidence row_order mismatch")
    if ev.get("per_row_log_sha256") != {
            str(entry["row"]): entry["log_sha256"] for entry in rows}:
        raise MatrixError("summary per_row_log_sha256 mismatch")
    if ev.get("per_row_evidence_sha256") != {
            str(entry["row"]): entry["evidence_sha256"] for entry in rows}:
        raise MatrixError("summary per_row_evidence_sha256 mismatch")
    return {"rows": len(rows), "total_cycles": total_cycles,
            "total_words": total_words}


def _selected_rows(names: str | None) -> list[Row]:
    if not names:
        return list(ROWS)
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in ROW_BY_NAME]
    if unknown:
        raise SystemExit(f"unknown row(s): {', '.join(unknown)}")
    return [ROW_BY_NAME[n] for n in wanted]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", default=DEFAULT_SIM)
    ap.add_argument("--firmware-dir", default=DEFAULT_FW_DIR)
    ap.add_argument("--mcu-fw", default=DEFAULT_MCU_FW)
    ap.add_argument("--only", default=None,
                    help="comma-separated row names")
    ap.add_argument("--list", action="store_true",
                    help="list rows/coverage and exit")
    ap.add_argument("--build", action="store_true",
                    help="run locked JOBS=2 scripts/build_soc.sh first")
    ap.add_argument("--json", default=DEFAULT_JSON,
                    help="summary JSON output (empty string disables)")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR,
                    help="per-row raw log directory (empty string disables)")
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="per-row wall-time bound in seconds (default 1800)")
    ap.add_argument("--max-log-bytes", type=int, default=16 * 1024 * 1024,
                    help="per-row raw log byte bound (default 16 MiB)")
    ap.add_argument("--verify-summary", default=None,
                    help="re-validate a recorded JSON summary and exit")
    args = ap.parse_args(argv)

    if args.list:
        for row in ROWS:
            print(f"{row.name:18s} words={row.words:4d} "
                  f"coverage={','.join(row.coverage)}")
        return 0

    if args.verify_summary is not None:
        path = (ROOT / args.verify_summary).resolve()
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
            report = validate_summary(summary)
        except (OSError, json.JSONDecodeError, MatrixError) as exc:
            print(f"SOC MATRIX SUMMARY FAIL: {exc}", file=sys.stderr)
            return 1
        print(f"SOC MATRIX SUMMARY PASS rows={report['rows']} "
              f"total_cycles={report['total_cycles']} "
              f"total_words={report['total_words']}")
        return 0

    if args.timeout <= 0 or args.max_log_bytes <= 0:
        print("FAIL timeout and max-log-bytes must be positive", file=sys.stderr)
        return 2

    selected = _selected_rows(args.only)
    if args.build:
        try:
            _run_build()
        except subprocess.CalledProcessError as exc:
            print(f"FAIL build exit={exc.returncode}", file=sys.stderr)
            return 1

    sim = (ROOT / args.sim).resolve()
    fw_dir = (ROOT / args.firmware_dir).resolve()
    mcu_fw = (ROOT / args.mcu_fw).resolve()
    if not sim.is_file():
        print(f"FAIL simulator not found: {sim} "
              "(run JOBS=2 scripts/build_soc.sh under the build lock)",
              file=sys.stderr)
        return 1
    log_dir = (ROOT / args.log_dir).resolve() if args.log_dir else None
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
    json_path = (ROOT / args.json).resolve() if args.json else None
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)

    sim_sha = _sha256(sim)
    results: list[dict[str, object]] = []
    failures = 0
    for row in selected:
        fw = fw_dir / row.firmware
        if not fw.is_file():
            print(f"FAIL {row.name}: firmware not found: {fw}",
                  file=sys.stderr)
            failures += 1
            continue
        cmd = [str(sim), "--max-cycles", str(row.max_cycles),
               "--firmware", str(fw), *row.args]
        if row.name in ("boot-mcu", "fault-mcu", "fault-iommu"):
            cmd += ["--mcu-fw", str(mcu_fw)]
        effective_timeout = min(float(args.timeout),
                                float(row.max_wall_seconds))
        eff_log_bytes = min(int(args.max_log_bytes),
                            int(row.max_log_bytes))
        if effective_timeout <= 0 or eff_log_bytes <= 0:
            failures += 1
            print(f"FAIL {row.name}: invalid resource bound "
                  f"timeout={effective_timeout} max_log_bytes={eff_log_bytes}",
                  file=sys.stderr)
            continue
        try:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  timeout=effective_timeout)
            output = proc.stdout
        except subprocess.TimeoutExpired as exc:
            failures += 1
            print(f"FAIL {row.name}: wall timeout after {effective_timeout}s",
                  file=sys.stderr)
            output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            if log_dir is not None:
                (log_dir / f"{row.name}.log").write_text(output, encoding="utf-8")
            continue
        log_bytes = len(output.encode("utf-8"))
        if log_bytes > eff_log_bytes:
            failures += 1
            print(f"FAIL {row.name}: raw log {log_bytes} bytes exceeds "
                  f"bound {eff_log_bytes}", file=sys.stderr)
            if log_dir is not None:
                (log_dir / f"{row.name}.log").write_text(
                    output[:eff_log_bytes], encoding="utf-8")
            continue
        if log_dir is not None:
            (log_dir / f"{row.name}.log").write_text(output, encoding="utf-8")
        try:
            if log_bytes > row.max_log_bytes:
                raise MatrixError(
                    f"log bytes {log_bytes} > bound {row.max_log_bytes}")
            if proc.returncode != 0:
                raise MatrixError(f"simulator exit={proc.returncode}")
            evidence = verify_row(row, output)
            if int(evidence["cycles"]) > row.max_cycles:
                raise MatrixError(
                    f"cycles {evidence['cycles']} > bound {row.max_cycles}")
        except MatrixError as exc:
            failures += 1
            print(f"FAIL {row.name}: {exc}", file=sys.stderr)
            for ln in output.splitlines()[-20:]:
                print(f"  {ln}", file=sys.stderr)
            continue
        evidence["sim_sha256"] = sim_sha
        evidence["firmware_sha256"] = _sha256(fw)
        evidence["log_sha256"] = hashlib.sha256(
            output.encode("utf-8")).hexdigest()
        evidence["log_bytes"] = log_bytes
        evidence["resource_bounds"] = {
            "max_cycles": row.max_cycles,
            "max_wall_seconds": effective_timeout,
            "max_log_bytes": eff_log_bytes,
        }
        evidence = finalize_row(evidence)
        results.append(evidence)
        print(f"PASS {row.name:17s} cycles={evidence['cycles']:>8d} "
              f"words={evidence['words_checked']:4d} "
              f"coverage={','.join(row.coverage)}")

    summary = {
        "schema": "aurora-soc-v2-matrix/1",
        "model": "Verilator AuroraSoC full-system RTL (RV32I CPU + GPU)",
        "profile": "default 1 CU x 2 warps, useMmu=true, serial ROP, "
                   "physical pass-through",
        "scope": "bounded SoC board/fault/soak-proxy matrix and explicit "
                 "scripted fault-injection/recovery rows; not arbitrary "
                 "hardware fault injection, a 24 h hardware/board soak, "
                 "CTS, or FPGA evidence",
        "resource_bounds": summary_resource_bounds(
            selected, args.timeout, args.max_log_bytes, sim_sha),
        "evidence": {
            "row_order": [row.name for row in selected],
            "per_row_log_sha256": {
                str(r["row"]): r.get("log_sha256") for r in results
            },
            "per_row_evidence_sha256": {
                str(r["row"]): r.get("evidence_sha256") for r in results
            },
        },
        "rows": results,
        "rows_sha256": canonical_digest(results),
        "failures": failures,
    }
    if json_path is not None:
        json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    total_cycles = sum(int(r["cycles"]) for r in results)
    total_words = sum(int(r["words_checked"]) for r in results)
    if failures:
        print(f"SOC MATRIX FAIL rows={len(selected)} failures={failures}",
              file=sys.stderr)
        return 1
    print(f"SOC MATRIX PASS rows={len(results)} total_cycles={total_cycles} "
          f"total_words={total_words}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
