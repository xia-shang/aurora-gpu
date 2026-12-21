#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bounded deterministic AuroraSoC V2 integration matrix runner.

Every row drives the full-system Verilator ``AuroraSoC`` model with a real
RV32I bare-metal firmware image.  The runner is a host-side orchestrator only:
it runs the simulator, parses the firmware/testbench evidence, checks exact
word/count/fault fields, and records the exact cycle count for each row.  It
does not substitute a host/model backend, claim CTS/FPGA, or claim the full
SoC fault-injection/soak/board matrix.

Rows:
  legacy-vecadd       legacy MMIO launch + CPU/GPU vecadd
  legacy-ring         legacy CP ring DISPATCH/TIMESTAMP/FENCE + vecadd
  legacy-triangle32   legacy 32x32 triangle (VS -> raster -> FS -> ROP)
  uma-dram            CPU/GPU shared DRAM/UMA buffers + coherence/alias probe
  mmu-sv39            Sv39 remap, ASID context, data/fetch faults, 2-warp MMU
  ring-multi          two CP contexts, per-context page tables, fault/hang/
                      reset recovery, coherent L2 invalidate/repair
  ring-preempt        multi-context CP mid-grid preemption + cursor restore
  boot-mcu            GPU MCU firmware download/boot, mailbox, CP ownership
                      handoff/handback and legacy-path fallback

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
)

REQUIRED_COVERAGE = frozenset({
    "multi_context", "preemption", "context_restore", "uma", "sv39",
    "faults", "l2_invalidate_repair", "firmware_boot", "mailbox",
    "ownership", "fault_isolation", "reset_recovery", "legacy",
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


VERIFIERS: dict[str, Callable[[str, str], dict[str, object]]] = {
    "legacy-vecadd": verify_legacy_vecadd,
    "legacy-ring": verify_legacy_ring,
    "legacy-triangle32": verify_legacy_triangle32,
    "uma-dram": verify_uma_dram,
    "mmu-sv39": verify_mmu_sv39,
    "ring-multi": verify_ring_multi,
    "ring-preempt": verify_ring_preempt,
    "boot-mcu": verify_boot_mcu,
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
    args = ap.parse_args(argv)

    if args.list:
        for row in ROWS:
            print(f"{row.name:18s} words={row.words:4d} "
                  f"coverage={','.join(row.coverage)}")
        return 0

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
        if row.name == "boot-mcu":
            cmd += ["--mcu-fw", str(mcu_fw)]
        try:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  timeout=args.timeout)
            output = proc.stdout
        except subprocess.TimeoutExpired as exc:
            failures += 1
            print(f"FAIL {row.name}: wall timeout after {args.timeout}s",
                  file=sys.stderr)
            output = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            if log_dir is not None:
                (log_dir / f"{row.name}.log").write_text(output, encoding="utf-8")
            continue
        if log_dir is not None:
            (log_dir / f"{row.name}.log").write_text(output, encoding="utf-8")
        try:
            if proc.returncode != 0:
                raise MatrixError(f"simulator exit={proc.returncode}")
            evidence = verify_row(row, output)
        except MatrixError as exc:
            failures += 1
            print(f"FAIL {row.name}: {exc}", file=sys.stderr)
            for ln in output.splitlines()[-20:]:
                print(f"  {ln}", file=sys.stderr)
            continue
        evidence["sim_sha256"] = sim_sha
        evidence["firmware_sha256"] = _sha256(fw)
        results.append(evidence)
        print(f"PASS {row.name:17s} cycles={evidence['cycles']:>8d} "
              f"words={evidence['words_checked']:4d} "
              f"coverage={','.join(row.coverage)}")

    summary = {
        "schema": "aurora-soc-v2-matrix/1",
        "model": "Verilator AuroraSoC full-system RTL (RV32I CPU + GPU)",
        "profile": "default 1 CU x 2 warps, useMmu=true, serial ROP, "
                   "physical pass-through",
        "scope": "bounded SoC integration rows; not full fault-injection, "
                 "CTS, FPGA or board soak evidence",
        "rows": results,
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
