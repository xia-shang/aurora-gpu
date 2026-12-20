#!/usr/bin/env python3
"""G4.2g.3 host MMIO + integrated RTL differential for bounded request
cache-policy hint emission from the CP COPY/FILL line adapter and the
asynchronous DMA COPY/FILL data-line engine.

Default build (``AuroraConfig.l2PolicySideband=false``): the ``MEMHINT_*``
window (``0x28a0..0x28c3``) reads zero and writes are ignored.

Opt-in build (``AURORA_L2_SIDEBAND=1``): validate capability/control/status
and the loud rejection/clear matrix, then run real CP COPY/FILL and async DMA
COPY/FILL traffic with:
  * configured CP read/write and DMA read/write hints (evict-first /
    no-allocate), checking byte-exact outputs, exact per-direction emission
    counters, exact L2X sideband request counters, and L2 effective-policy
    action counters;
  * reserved sideband values 4..7 emitted through both masters, checking the
    loud L2X reject/fault evidence, exact counters, and global-policy fallback
    data correctness;
  * disabled gating with non-zero policy fields programmed, checking zero
    emitted requests/sideband counters and byte-exact data.
Exits 77 with ``--skip-if-missing`` when the simulator is absent.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from aurora_asm import assembler  # noqa: E402
import copy_engine as ce  # noqa: E402
import dma_async as da  # noqa: E402

SCRIPT = os.path.join(ROOT, "tests", "memhint", "host.script")
RG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")

# Host-visible windows.
MEMHINT_CAP = 0x28A0
MEMHINT_CTL = 0x28A4
MEMHINT_STATUS = 0x28A8
MEMHINT_FAULTS = 0x28AC
MEMHINT_LAST = 0x28B0
MEMHINT_CP_READ_REQS = 0x28B4
MEMHINT_CP_WRITE_REQS = 0x28B8
MEMHINT_DMA_READ_REQS = 0x28BC
MEMHINT_DMA_WRITE_REQS = 0x28C0
L2_CTL = 0x1300
L2_STATUS = 0x1304
L2_POLICY_BYPASS_FILLS = 0x1990
L2_POLICY_EVICT_FIRST = 0x1994
L2X_CAP = 0x2420
L2X_CTL = 0x2424
L2X_STATUS = 0x2428
L2X_SIDEBAND_REQS = 0x2448
L2X_SIDEBAND_REJECTS = 0x244C
COPY_LINE_READS = 0x1E10
COPY_LINE_WRITES = 0x1E14
COPY_LAST_CYCLES = 0x1E48
DMA_STATUS = 0x220C
DMA_CTL = 0x2204
DMA_IRQ_MASK = 0x2214
DMA_RING_BASE_LO = 0x221C
DMA_RING_BASE_HI = 0x2220
DMA_RING_SIZE = 0x2224
DMA_DOORBELL = 0x2230
DMA_FENCE_SEQ_LO = 0x223C
DMA_FENCE_ACK_LO = 0x2244
DMA_CQ_BASE_LO = 0x224C
DMA_CQ_BASE_HI = 0x2250
DMA_CQ_SIZE = 0x2254
DMA_FAULT_COUNT = 0x2274
DMA_LINE_READS = 0x22B4
DMA_LINE_WRITES = 0x22B8
DMA_ACTIVE_CYCLES = 0x22C4
CP_CTX_SEL = 0x1350
CP_CTX_ENABLE = 0x1354
CP_CTX_BASE_LO = 0x1358
CP_CTX_BASE_HI = 0x135C
CP_CTX_SIZE = 0x1360
CP_CTX_TAIL = 0x1364
CP_CTX_HEAD = 0x1368
CP_CTX_FENCE_SEQ_LO = 0x136C
CP_CTX_FENCE_ACK_LO = 0x1374
CP_CTX_IRQ_MASK = 0x1380
CP_CTX_FAULT = 0x1384
CP_CTX_PRIORITY = 0x1398
CP_CTX_PREEMPT = 0x139C
CP_CTX_WATCHDOG = 0x13EC
CP_CTX_PT_ENABLE = 0x13B0
CP_CTX_RING_MODE = 0x1648
CP_CTX_ENGINE = 0x1740

OPT_HOST_EXPECT = [
    0x01040307, 0, 0x1, 0, 0, 0, 0, 0, 0,  # reset: CAP/CTL/STATUS/FAULTS..
    0x116B, 0xF7,                          # valid enable + policies + clear
    0x116B, 0xFF, 1, 0x00010003,           # reserved bit16 rejected
    0xF7, 1,                               # clear fault keeps controls
    0x116B, 0xFF, 2, 0x80000000,           # high reserved bits rejected
    0x0003, 0x07, 2, 0x80000000, 0, 0, 0, 0,  # clear fault+counters
]

# Data layout.
CP_RING = 0x70000
CP_DESC = 0x70100
CP_SRC = 0x80000
CP_DST = 0x81000
CP_FILL = 0x82000
DMA_RING = 0x90000
DMA_CQ = 0x91000
DMA_SRC = 0xA0000
DMA_DST = 0xA1000
DMA_FILL = 0xA2000
R_CP_SRC = 0xB0000
R_CP_DST = 0xB1000
R_DMA_SRC = 0xB2000
R_DMA_DST = 0xB3000
R_DMA_FILL = 0xB4000
G_CP_FILL = 0xB5000
G_DMA_FILL = 0xB6000


def ctl_word(cp_en=0, dma_en=0, cp_r=0, cp_w=0, dma_r=0, dma_w=0,
             clr_fault=0, clr_cnt=0):
    return (cp_en | (dma_en << 1) | (cp_r << 2) | (cp_w << 5) |
            (dma_r << 8) | (dma_w << 11) |
            (clr_fault << 14) | (clr_cnt << 15))


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []
        self.dumps: dict[str, tuple[int, int, str]] = {}

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def stage(self, addr: int, data: bytes) -> None:
        assert addr % 4 == 0
        data = data + bytes((-len(data)) % 4)
        for i in range(0, len(data), 4):
            self.s(addr + i, int.from_bytes(data[i:i + 4], "little"))

    def wait_eq(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def wait_ge(self, addr: int, mask: int, value: int,
                max_cycles: int = 2000000) -> None:
        self.lines.append(f"Y 0x{addr:x} 0x{mask:x} 0x{value:x} {max_cycles}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, name: str, addr: int, size: int, path: str) -> None:
        self.dumps[name] = (addr, size, path)
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def flush_l2(self) -> None:
        self.w(L2_CTL, 3)
        self.lines.append("C 8")
        self.lines.append(f"X 0x{L2_STATUS:x} 0x2 0x0 2000000")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def put_cmd(sc: Script, base: int, off: int, opcode: int, flags: int,
            payload: int) -> int:
    sc.s(base + off + 0x0, opcode)
    sc.s(base + off + 0x4, (flags & 0xFFFF) | (64 << 16))
    sc.s(base + off + 0x8, payload & 0xFFFFFFFF)
    sc.s(base + off + 0xC, (payload >> 32) & 0xFFFFFFFF)
    return off + 16


def put_desc(sc: Script, addr: int, desc: bytes) -> None:
    assert len(desc) == 64
    sc.stage(addr, desc)


def word_fill(length: int, pattern: int) -> bytes:
    return struct.pack("<I", pattern & 0xFFFFFFFF) * (length // 4)


def pattern(n: int, mul: int, add: int) -> bytes:
    return bytes((i * mul + add) & 0xFF for i in range(n))


def build_data_script(out_dir: str,
                      l2x_cap: int) -> tuple[Script, dict]:
    sc = Script()
    os.makedirs(out_dir, exist_ok=True)
    exp: dict = {}
    # L2X_CTL validation requires the compiled line mode and allows the
    # compressed-backing enable only when that sidecar is built.
    line_mode = (l2x_cap >> 1) & 1
    comp_built = (l2x_cap >> 2) & 1
    l2x_fault_clear = (1 << 6) | (line_mode << 4) | comp_built
    l2x_clear_all = l2x_fault_clear | (1 << 7)

    # ------------------------------------------------------------- payloads
    cp_src = pattern(0x100, 37, 11)
    dma_src = pattern(0x100, 53, 7)
    r_cp_src = pattern(0x40, 11, 3)
    r_dma_src = pattern(0x40, 17, 5)
    sc.stage(CP_SRC, cp_src)
    sc.stage(DMA_SRC, dma_src)
    sc.stage(R_CP_SRC, r_cp_src)
    sc.stage(R_DMA_SRC, r_dma_src)
    for addr, size, fill in (
        (CP_DST, 0x100, 0xAA), (CP_FILL, 0x80, 0xBB),
        (DMA_DST, 0x100, 0xCC), (DMA_FILL, 0x80, 0xDD),
        (R_CP_DST, 0x40, 0xEE), (R_DMA_DST, 0x40, 0x11),
        (R_DMA_FILL, 0x40, 0x22), (G_CP_FILL, 0x40, 0x33),
        (G_DMA_FILL, 0x40, 0x44),
    ):
        sc.stage(addr, bytes([fill]) * size)

    exp["cp_dst"] = cp_src
    exp["cp_fill"] = word_fill(0x80, 0xDEADBEEF)
    exp["dma_dst"] = dma_src
    exp["dma_fill"] = word_fill(0x80, 0x12345678)
    exp["r_cp_dst"] = r_cp_src
    exp["r_dma_dst"] = r_dma_src
    exp["r_dma_fill"] = word_fill(0x40, 0xCAFEBABE)
    exp["g_cp_fill"] = word_fill(0x40, 0x0BADF00D)
    exp["g_dma_fill"] = word_fill(0x40, 0x13572468)

    # CP descriptors and ring commands.
    cp_descs = [
        ce.encode_descriptor(CP_SRC, CP_DST, 0x100),
        ce.encode_descriptor(0, CP_FILL, 0x80, pattern=0xDEADBEEF, mode=0),
        ce.encode_descriptor(R_CP_SRC, R_CP_DST, 0x40),
        ce.encode_descriptor(0, G_CP_FILL, 0x40, pattern=0x0BADF00D, mode=0),
    ]
    for i, d in enumerate(cp_descs):
        put_desc(sc, CP_DESC + 64 * i, d)
    off = 0
    off = put_cmd(sc, CP_RING, off, ce.OPCODE_COPY, 0, CP_DESC + 0)
    off = put_cmd(sc, CP_RING, off, ce.OPCODE_FILL, 1, CP_DESC + 64)
    off1 = off
    off = put_cmd(sc, CP_RING, off, ce.OPCODE_COPY, 1, CP_DESC + 128)
    off2 = off
    off = put_cmd(sc, CP_RING, off, ce.OPCODE_FILL, 1, CP_DESC + 192)
    off3 = off
    assert (off1, off2, off3) == (0x20, 0x30, 0x40)

    # DMA descriptors at offsets 0,64,128,192,256.
    dma_descs = [
        da.encode_dma_descriptor(DMA_SRC, DMA_DST, 0x100),
        da.encode_dma_descriptor(0, DMA_FILL, 0x80, pattern=0x12345678,
                                 is_fill=True),
        da.encode_dma_descriptor(R_DMA_SRC, R_DMA_DST, 0x40),
        da.encode_dma_descriptor(0, R_DMA_FILL, 0x40, pattern=0xCAFEBABE,
                                 is_fill=True),
        da.encode_dma_descriptor(0, G_DMA_FILL, 0x40, pattern=0x13572468,
                                 is_fill=True),
    ]
    for i, d in enumerate(dma_descs):
        put_desc(sc, DMA_RING + 64 * i, d)

    # CP context 0: physical legacy ring, all commands staged, tail advances.
    sc.w(CP_CTX_SEL, 0)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(CP_CTX_BASE_LO, CP_RING)
    sc.w(CP_CTX_BASE_HI, 0)
    sc.w(CP_CTX_SIZE, 0x100)
    sc.w(CP_CTX_TAIL, 0)
    sc.w(CP_CTX_IRQ_MASK, 0xF)
    sc.w(CP_CTX_PRIORITY, 3)
    sc.w(CP_CTX_PREEMPT, 0)
    sc.w(CP_CTX_WATCHDOG, 0)
    sc.w(CP_CTX_PT_ENABLE, 0)
    sc.w(CP_CTX_RING_MODE, 0)
    sc.w(CP_CTX_ENGINE, 0)
    sc.w(CP_CTX_FENCE_SEQ_LO, 1)
    sc.w(CP_CTX_TAIL, off1)
    sc.w(CP_CTX_ENABLE, 1)

    # DMA ring/CQ configuration.
    sc.w(DMA_RING_BASE_LO, DMA_RING)
    sc.w(DMA_RING_BASE_HI, 0)
    sc.w(DMA_RING_SIZE, 0x1000)
    sc.w(DMA_CQ_BASE_LO, DMA_CQ)
    sc.w(DMA_CQ_BASE_HI, 0)
    sc.w(DMA_CQ_SIZE, 0x1000)
    sc.w(DMA_IRQ_MASK, 0xF)
    sc.w(DMA_CTL, 1)

    # --------------------------------------------- stage 1: valid hints
    sc.w(MEMHINT_CTL, ctl_word(
        cp_en=1, dma_en=1, cp_r=3, cp_w=2, dma_r=2, dma_w=3,
        clr_fault=1, clr_cnt=1))
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off1)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 1)
    sc.w(DMA_FENCE_SEQ_LO, 2)
    sc.w(DMA_DOORBELL, 2 * 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 2)
    sc.read("s1_cp_fault", CP_CTX_FAULT)
    sc.read("s1_dma_faults", DMA_FAULT_COUNT)
    sc.read("s1_cp_line_reads", COPY_LINE_READS)
    sc.read("s1_cp_line_writes", COPY_LINE_WRITES)
    sc.read("s1_dma_line_reads", DMA_LINE_READS)
    sc.read("s1_dma_line_writes", DMA_LINE_WRITES)
    sc.read("s1_cp_r", MEMHINT_CP_READ_REQS)
    sc.read("s1_cp_w", MEMHINT_CP_WRITE_REQS)
    sc.read("s1_dma_r", MEMHINT_DMA_READ_REQS)
    sc.read("s1_dma_w", MEMHINT_DMA_WRITE_REQS)
    sc.read("s1_sb_reqs", L2X_SIDEBAND_REQS)
    sc.read("s1_sb_rejects", L2X_SIDEBAND_REJECTS)
    sc.read("s1_l2x_status", L2X_STATUS)
    sc.read("s1_bypass", L2_POLICY_BYPASS_FILLS)
    sc.read("s1_evict_first", L2_POLICY_EVICT_FIRST)
    sc.read("s1_last_cycles", COPY_LAST_CYCLES)
    sc.read("s1_active_cycles", DMA_ACTIVE_CYCLES)

    # ------------------------------------------- stage 2: reserved matrix
    sc.w(MEMHINT_CTL, ctl_word(
        cp_en=1, dma_en=1, cp_r=4, cp_w=5, dma_r=6, dma_w=7,
        clr_fault=1, clr_cnt=1))
    sc.w(L2X_CTL, l2x_clear_all)
    sc.w(CP_CTX_FENCE_SEQ_LO, 2)
    sc.w(CP_CTX_TAIL, off2)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off2)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 2)
    sc.w(DMA_FENCE_SEQ_LO, 4)
    sc.w(DMA_DOORBELL, 4 * 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 4)
    sc.read("s2_cp_fault", CP_CTX_FAULT)
    sc.read("s2_dma_faults", DMA_FAULT_COUNT)
    sc.read("s2_cp_r", MEMHINT_CP_READ_REQS)
    sc.read("s2_cp_w", MEMHINT_CP_WRITE_REQS)
    sc.read("s2_dma_r", MEMHINT_DMA_READ_REQS)
    sc.read("s2_dma_w", MEMHINT_DMA_WRITE_REQS)
    sc.read("s2_sb_reqs", L2X_SIDEBAND_REQS)
    sc.read("s2_sb_rejects", L2X_SIDEBAND_REJECTS)
    sc.read("s2_l2x_status", L2X_STATUS)
    # Clear only the L2 sideband sticky fault; counters stay.
    sc.w(L2X_CTL, l2x_fault_clear)
    sc.read("s2_status_cleared", L2X_STATUS)
    sc.read("s2_sb_reqs_kept", L2X_SIDEBAND_REQS)
    sc.read("s2_sb_rejects_kept", L2X_SIDEBAND_REJECTS)

    # --------------------------------------------- stage 3: disabled gating
    sc.w(MEMHINT_CTL, ctl_word(
        cp_en=0, dma_en=0, cp_r=3, cp_w=2, dma_r=2, dma_w=3,
        clr_fault=1, clr_cnt=1))
    sc.w(L2X_CTL, l2x_clear_all)
    sc.w(CP_CTX_FENCE_SEQ_LO, 3)
    sc.w(CP_CTX_TAIL, off3)
    sc.wait_ge(CP_CTX_HEAD, 0xFFFFFFFF, off3)
    sc.wait_ge(CP_CTX_FENCE_ACK_LO, 0xFFFFFFFF, 3)
    sc.w(DMA_FENCE_SEQ_LO, 5)
    sc.w(DMA_DOORBELL, 5 * 64)
    sc.wait_ge(DMA_FENCE_ACK_LO, 0xFFFFFFFF, 5)
    sc.read("s3_cp_fault", CP_CTX_FAULT)
    sc.read("s3_dma_faults", DMA_FAULT_COUNT)
    sc.read("s3_cp_r", MEMHINT_CP_READ_REQS)
    sc.read("s3_cp_w", MEMHINT_CP_WRITE_REQS)
    sc.read("s3_dma_r", MEMHINT_DMA_READ_REQS)
    sc.read("s3_dma_w", MEMHINT_DMA_WRITE_REQS)
    sc.read("s3_sb_reqs", L2X_SIDEBAND_REQS)
    sc.read("s3_sb_rejects", L2X_SIDEBAND_REJECTS)
    sc.read("s3_l2x_status", L2X_STATUS)
    sc.read("s3_dma_status", DMA_STATUS)
    sc.w(CP_CTX_ENABLE, 0)
    sc.w(DMA_CTL, 0)
    sc.flush_l2()

    for name, addr, size in (
        ("cp_dst", CP_DST, 0x100), ("cp_fill", CP_FILL, 0x80),
        ("dma_dst", DMA_DST, 0x100), ("dma_fill", DMA_FILL, 0x80),
        ("r_cp_dst", R_CP_DST, 0x40), ("r_dma_dst", R_DMA_DST, 0x40),
        ("r_dma_fill", R_DMA_FILL, 0x40),
        ("g_cp_fill", G_CP_FILL, 0x40), ("g_dma_fill", G_DMA_FILL, 0x40),
    ):
        sc.dump(name, addr, size, os.path.join(out_dir, name + ".bin"))
    sc.lines.append("E")
    return sc, exp


def run_host_script(sim: str) -> list[int]:
    with tempfile.NamedTemporaryFile(prefix="mh_img_", dir="/tmp/opencode",
                                     delete=False) as tf:
        img = tf.name
    try:
        proc = subprocess.run(
            [sim, "--image", img, "--script", SCRIPT,
             "--max-cycles", "20000"],
            capture_output=True, text=True)
    finally:
        try:
            os.unlink(img)
        except OSError:
            pass
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL memhint host script exited {proc.returncode}")
    return [int(v, 16) for _, v in RG_RE.findall(out)]


def backup_probe(sim: str) -> list[int]:
    with tempfile.NamedTemporaryFile(prefix="mh_pimg_", dir="/tmp/opencode",
                                     delete=False) as tf:
        img = tf.name
    with tempfile.NamedTemporaryFile(prefix="mh_p_", suffix=".script",
                                     dir="/tmp/opencode", delete=False) as tf:
        script = tf.name
        tf.write(b"E\n")
        for addr in range(0x28A0, 0x28C4, 4):
            tf.write(f"RG 0x{addr:x}\n".encode())
    try:
        proc = subprocess.run(
            [sim, "--image", img, "--script", script,
             "--max-cycles", "5000"], capture_output=True, text=True)
    finally:
        for f in (img, script):
            try:
                os.unlink(f)
            except OSError:
                pass
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit("FAIL default MEMHINT probe script failed")
    return [int(v, 16) for _, v in RG_RE.findall(out)]


def run_data(sim: str, build: str,
             l2x_cap: int) -> tuple[dict[str, int], dict[str, bytes], str]:
    src = os.path.join(ROOT, "tests/programs/vecadd.s")
    image = os.path.join(build, "vecadd_memhint.img")
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", os.path.join(build, "vecadd_memhint.hex"), "--image", image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))
    sc, exp = build_data_script(build, l2x_cap)
    script_path = os.path.join(build, "memhint.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    proc = subprocess.run(
        [sim, "--image", image, "--script", script_path,
         "--max-cycles", "5000000"], capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL memhint data script exited {proc.returncode}")
    vals = [int(v, 16) for _, v in RG_RE.findall(out)]
    if len(vals) != len(sc.reads):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL expected {len(sc.reads)} reads, got {len(vals)}")
    regs = dict(zip([n for n, _ in sc.reads], vals))
    dumps = {name: open(path, "rb").read()
             for name, (_a, _s, path) in sc.dumps.items()}
    for name, want in exp.items():
        if dumps[name] != want:
            raise SystemExit(f"FAIL {name}: dump mismatch "
                             f"({len(dumps[name])} vs {len(want)} bytes)")
    return regs, dumps, out


def check(name: str, ok: bool, detail: str) -> None:
    if not ok:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim",
                    default=os.path.join(ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--expect-opt-in", action="store_true")
    ap.add_argument("--skip-if-missing", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        if args.skip_if_missing:
            print(f"SKIP simulator not found: {args.sim}")
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim}")

    vals = run_host_script(args.sim)
    is_opt_in = bool(vals and (vals[0] & 1))
    if args.expect_opt_in and not is_opt_in:
        raise SystemExit("FAIL --expect-opt-in but MEMHINT_CAP bit0=0 "
                         "(rebuild with AURORA_L2_SIDEBAND=1)")
    if not is_opt_in:
        if any(vals):
            raise SystemExit(f"FAIL default build MEMHINT window not zero: {vals}")
        probe = backup_probe(args.sim)
        if any(probe):
            raise SystemExit(f"FAIL default MEMHINT probe nonzero: {probe}")
        print(f"PASS memhint default build: {len(probe)} window words zero, "
              f"host script {len(vals)} writes/reads ignored", flush=True)
        return 0

    if vals != OPT_HOST_EXPECT:
        for i, (g, w) in enumerate(zip(vals, OPT_HOST_EXPECT)):
            if g != w:
                raise SystemExit(f"FAIL MEMHINT host RG#{i}: got 0x{g:x} "
                                 f"want 0x{w:x}")
        raise SystemExit(f"FAIL MEMHINT host expected {len(OPT_HOST_EXPECT)} "
                         f"values, got {len(vals)}")
    check("host MMIO opt-in", True,
          f"{len(vals)} checks: CAP=0x{vals[0]:x}, valid control readback, "
          "reserved control bits rejected loudly with sticky fault/count/last, "
          "clear-fault/counter W1P paths")

    build = os.path.join(ROOT, "build", "memhint")
    os.makedirs(build, exist_ok=True)
    # Read L2X_CAP from the opt-in build for CTL geometry validation.
    with tempfile.NamedTemporaryFile(prefix="mh_l2x_", dir="/tmp/opencode",
                                     delete=False) as tf:
        pimg = tf.name
    with tempfile.NamedTemporaryFile(prefix="mh_l2xp_", suffix=".script",
                                     dir="/tmp/opencode", delete=False) as tf:
        pscript = tf.name
        tf.write(b"E\nRG 0x2420\n")
    try:
        pproc = subprocess.run(
            [args.sim, "--image", pimg, "--script", pscript,
             "--max-cycles", "5000"], capture_output=True, text=True)
    finally:
        for f in (pimg, pscript):
            try:
                os.unlink(f)
            except OSError:
                pass
    pout = pproc.stdout + pproc.stderr
    if pproc.returncode != 0:
        sys.stderr.write(pout)
        raise SystemExit("FAIL L2X_CAP probe script failed")
    cap_vals = [int(v, 16) for _, v in RG_RE.findall(pout)]
    if len(cap_vals) != 1:
        raise SystemExit(f"FAIL L2X_CAP probe parsed {cap_vals}")
    l2x_cap = cap_vals[0]
    regs, dumps, _ = run_data(args.sim, build, l2x_cap)

    # Stage 1: valid policy hints, exact emission and L2 sideband counts.
    check("stage1 cp/dma no faults",
          regs["s1_cp_fault"] == 0 and regs["s1_dma_faults"] == 0,
          "CP fault=0 DMA faults=0")
    check("stage1 copy/fill line traffic",
          regs["s1_cp_line_reads"] == 4 and regs["s1_cp_line_writes"] == 6 and
          regs["s1_dma_line_reads"] == 4 and regs["s1_dma_line_writes"] == 6,
          f"CP {regs['s1_cp_line_reads']}r/{regs['s1_cp_line_writes']}w, "
          f"DMA {regs['s1_dma_line_reads']}r/{regs['s1_dma_line_writes']}w")
    check("stage1 hint emission counts",
          regs["s1_cp_r"] == 4 and regs["s1_cp_w"] == 6 and
          regs["s1_dma_r"] == 4 and regs["s1_dma_w"] == 6,
          f"CP {regs['s1_cp_r']}r/{regs['s1_cp_w']}w, "
          f"DMA {regs['s1_dma_r']}r/{regs['s1_dma_w']}w")
    check("stage1 L2X sideband exact",
          regs["s1_sb_reqs"] == 20 and regs["s1_sb_rejects"] == 0 and
          (regs["s1_l2x_status"] & 0x8) == 0,
          f"reqs={regs['s1_sb_reqs']} rejects={regs['s1_sb_rejects']} "
          f"status=0x{regs['s1_l2x_status']:x}")
    check("stage1 effective policy actions",
          regs["s1_bypass"] == 4 and regs["s1_evict_first"] >= 4,
          f"no-allocate bypass={regs['s1_bypass']} "
          f"evict-first={regs['s1_evict_first']}")
    check("stage1 deterministic cycle counters",
          regs["s1_last_cycles"] > 0 and regs["s1_active_cycles"] > 0,
          f"copy_last_cycles={regs['s1_last_cycles']} "
          f"dma_active_cycles={regs['s1_active_cycles']}")

    # Stage 2: reserved 4..7 emitted from both masters -> loud L2 faults.
    check("stage2 reserved sideband counts",
          regs["s2_cp_r"] == 1 and regs["s2_cp_w"] == 1 and
          regs["s2_dma_r"] == 1 and regs["s2_dma_w"] == 2,
          f"CP {regs['s2_cp_r']}r/{regs['s2_cp_w']}w, "
          f"DMA {regs['s2_dma_r']}r/{regs['s2_dma_w']}w")
    check("stage2 L2X reserved rejection exact",
          regs["s2_sb_reqs"] == 5 and regs["s2_sb_rejects"] == 5 and
          (regs["s2_l2x_status"] & 0x8) != 0,
          f"reqs={regs['s2_sb_reqs']} rejects={regs['s2_sb_rejects']} "
          f"status=0x{regs['s2_l2x_status']:x}")
    check("stage2 clear fault keeps counters",
          (regs["s2_status_cleared"] & 0x8) == 0 and
          regs["s2_sb_reqs_kept"] == 5 and
          regs["s2_sb_rejects_kept"] == 5,
          f"status=0x{regs['s2_status_cleared']:x} reqs="
          f"{regs['s2_sb_reqs_kept']} rejects={regs['s2_sb_rejects_kept']}")
    check("stage2 fallback data correct",
          dumps["r_cp_dst"] == pattern(0x40, 11, 3) and
          dumps["r_dma_dst"] == pattern(0x40, 17, 5) and
          dumps["r_dma_fill"] == word_fill(0x40, 0xCAFEBABE),
          "reserved hints fall back to global policy with byte-exact data")

    # Stage 3: disabled gating with nonzero policy fields.
    check("stage3 disabled emits nothing",
          regs["s3_cp_r"] == 0 and regs["s3_cp_w"] == 0 and
          regs["s3_dma_r"] == 0 and regs["s3_dma_w"] == 0 and
          regs["s3_sb_reqs"] == 0 and regs["s3_sb_rejects"] == 0 and
          (regs["s3_l2x_status"] & 0x8) == 0,
          f"cp/dma=0/0/0/0 sb_reqs={regs['s3_sb_reqs']} "
          f"sb_rejects={regs['s3_sb_rejects']}")
    check("stage3 data correct",
          dumps["g_cp_fill"] == word_fill(0x40, 0x0BADF00D) and
          dumps["g_dma_fill"] == word_fill(0x40, 0x13572468),
          "disabled-hint CP/DMA FILL byte-exact")

    # All data dumps (including stage 1 valid-hint traffic).
    check("all data byte-exact",
          dumps["cp_dst"] == pattern(0x100, 37, 11) and
          dumps["cp_fill"] == word_fill(0x80, 0xDEADBEEF) and
          dumps["dma_dst"] == pattern(0x100, 53, 7) and
          dumps["dma_fill"] == word_fill(0x80, 0x12345678),
          "CP/DMA COPY/FILL outputs match expected bytes")

    # Repeat whole data run; require identical counters and dumps.
    build2 = os.path.join(build, "repeat")
    os.makedirs(build2, exist_ok=True)
    regs2, dumps2, _ = run_data(args.sim, build2, l2x_cap)
    check("deterministic repeat",
          regs2 == regs and dumps2 == dumps,
          f"identical {len(regs)} register reads and {len(dumps)} dumps")

    print(f"PASS memhint opt-in integration: 9 output dumps byte-exact, "
          f"exact sideband emission/accept/reject counters, reserved 4..7 "
          f"loud fault with fallback, disabled gating; "
          f"stage1 cycles copy={regs['s1_last_cycles']} "
          f"dma={regs['s1_active_cycles']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
