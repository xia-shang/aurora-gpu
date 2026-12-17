#!/usr/bin/env python3
"""A2b directed simulator script for time-slice quantum and doorbell MMIO.

Boots the real MCU firmware in ``aurora_sim`` and uses the simulator script
commands (``MB`` mailbox, ``DB`` host doorbell MMIO) to:

* validate doorbell rejection reasons (unmapped, owner, engine, malformed),
* configure and arm two equal-priority compute queues via the doorbell MMIO
  register and time-slice two real multi-workgroup DISPATCHes under a bounded
  quantum, checking word-exact outputs and quantum/slice evidence;
* configure two graphics-queue triangle DRAWs, verifying the honest
  command-boundary fallback preemption (deferred/unsupported status) and both
  rendered colour buffers.

Exits with code 77 (CTest SKIP) when the simulator is not built.
"""
import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from aurora_asm import assembler  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")

# Compute time-slice stage.
CODE = 0x40000
DESC0 = 0x41000
DESC1 = 0x41080
RING0 = 0x41200
RING1 = 0x41300
QDESC0 = 0x41400
QDESC1 = 0x41440
GRID_A = 32
GRID_B = 16
QUANTUM = 1000

# Graphics command-boundary fallback stage.
VS_CODE = 0x50000
FS_CODE = 0x50800
VS_CONST = 0x51400
FS_CONST = 0x51480
VERTEX_IN = 0x51000
VERTEX_OUT = 0x52000
FRAG_BASE = 0x10000
COUNT_ADDR = 0x3000
DESC_DRAW1 = 0x54000
DESC_DRAW2 = 0x54080
RING_G0 = 0x54100
RING_G1 = 0x54200
QDESC_G0 = 0x54400
QDESC_G1 = 0x54440
TS_G0 = 0x55000
TS_G1 = 0x55008
COLOR_1 = 0x70000
COLOR_2 = 0x70400
FILL_COLOR = 0xFF00FF00
VIEW = 16


def put32(img: bytearray, off: int, val: int) -> None:
    struct.pack_into("<I", img, off, val & 0xFFFFFFFF)


def put64(img: bytearray, off: int, val: int) -> None:
    struct.pack_into("<Q", img, off, val & 0xFFFFFFFFFFFFFFFF)


def put_text(img: bytearray, base: int, words: list[int]) -> None:
    for i, word in enumerate(words):
        put64(img, base + 8 * i, int(word))


def put_dispatch_desc(img: bytearray, base: int, entry: int, grid: int) -> None:
    put64(img, base + 0x00, CODE)
    put32(img, base + 0x0C, entry)
    put32(img, base + 0x20, grid)
    put32(img, base + 0x24, 1)
    put32(img, base + 0x28, 1)
    put32(img, base + 0x2C, 32)
    put32(img, base + 0x30, 1)
    put32(img, base + 0x34, 1)


def put_draw_desc(img: bytearray, base: int, fb: int) -> None:
    put64(img, base + 0x00, VS_CODE)
    put64(img, base + 0x08, VS_CONST)
    put32(img, base + 0x10, 1)
    put32(img, base + 0x14, 1)
    put32(img, base + 0x18, 1)
    put32(img, base + 0x1C, 3)
    put32(img, base + 0x20, 1)
    put32(img, base + 0x24, 1)
    put32(img, base + 0x28, 3)
    put32(img, base + 0x2C, 1)
    put64(img, base + 0x30, VERTEX_OUT)
    put64(img, base + 0x38, FRAG_BASE)
    put64(img, base + 0x40, fb)
    put64(img, base + 0x48, 0)
    put64(img, base + 0x50, COUNT_ADDR)
    put64(img, base + 0x58, FS_CODE)
    put64(img, base + 0x60, FS_CONST)
    put32(img, base + 0x68, 0)
    put32(img, base + 0x6C, 0xF << 6)
    put32(img, base + 0x70, VIEW)
    put32(img, base + 0x74, VIEW)
    put64(img, base + 0x78, 0)


def put_cmd(img: bytearray, ring: int, off: int, opcode: int, size: int,
            payload: int) -> None:
    put32(img, ring + off + 0x0, opcode)
    put32(img, ring + off + 0x4, (size & 0xFFFF) << 16)
    put32(img, ring + off + 0x8, payload)
    put32(img, ring + off + 0xC, 0)


def put_dispatch_fence_ring(img: bytearray, ring: int, desc: int,
                            fence: int) -> None:
    put_cmd(img, ring, 0x00, 1, 64, desc)
    put_cmd(img, ring, 0x10, 5, 0, fence)


def put_draw_fence_ts_ring(img: bytearray, ring: int, desc: int, fence: int,
                           ts: int) -> None:
    put_cmd(img, ring, 0x00, 2, 128, desc)
    put_cmd(img, ring, 0x10, 5, 0, fence)
    put_cmd(img, ring, 0x20, 7, 0, ts)


def put_queue_desc(img: bytearray, base: int, qid: int, ring: int,
                   tail: int, fence: int, owner: int, engine: int) -> None:
    put32(img, base + 0, ring)
    put32(img, base + 4, 0)
    put32(img, base + 8, 0x100)
    put32(img, base + 12, tail)
    put32(img, base + 16, fence)
    put32(img, base + 20, 0)
    put32(img, base + 24, qid)
    put32(img, base + 28, 2)   # equal priority
    put32(img, base + 32, 0)
    put32(img, base + 36, owner)
    put32(img, base + 40, 0)
    put32(img, base + 44, 0)
    put32(img, base + 48, 0)
    put32(img, base + 52, engine)


def build_image(path: str) -> None:
    grid = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "sched_grid.s"))
    vs = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "gfx_triangle_vs.s"))
    fs = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "gfx_triangle_fs.s"))
    img = bytearray(0x71000)
    put_text(img, CODE, grid.text_words)
    put_dispatch_desc(img, DESC0, 0, GRID_A)
    put_dispatch_desc(img, DESC1, 0x200, GRID_B)
    put_dispatch_fence_ring(img, RING0, DESC0, 0xA2)
    put_dispatch_fence_ring(img, RING1, DESC1, 0xB2)
    put_queue_desc(img, QDESC0, 0, RING0, 0x20, 0xA2, 0x81, 2)
    put_queue_desc(img, QDESC1, 1, RING1, 0x20, 0xB2, 0x82, 2)

    put_text(img, VS_CODE, vs.text_words)
    put_text(img, FS_CODE, fs.text_words)
    struct.pack_into("<6fII", img, VS_CONST, 0.5, -0.5, float(VIEW),
                     65536.0, 16777215.0, 1.0, VERTEX_IN, VERTEX_OUT)
    struct.pack_into("<I", img, FS_CONST, 1)
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y,
                         FILL_COLOR, z)
    put_draw_desc(img, DESC_DRAW1, COLOR_1)
    put_draw_desc(img, DESC_DRAW2, COLOR_2)
    put_draw_fence_ts_ring(img, RING_G0, DESC_DRAW1, 0x501, TS_G0)
    put_draw_fence_ts_ring(img, RING_G1, DESC_DRAW2, 0x502, TS_G1)
    put_queue_desc(img, QDESC_G0, 2, RING_G0, 0x30, 0x501, 0x83, 1)
    put_queue_desc(img, QDESC_G1, 3, RING_G1, 0x30, 0x502, 0x84, 1)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir: str) -> tuple[str, list[tuple[str, int]],
                                        list[str]]:
    out_a = os.path.join(out_dir, "a2b_out_a.bin")
    out_b = os.path.join(out_dir, "a2b_out_b.bin")
    color1 = os.path.join(out_dir, "a2b_color1.bin")
    color2 = os.path.join(out_dir, "a2b_color2.bin")
    lines = [
        "# A2b directed script: firmware boot, mailbox config, MMIO doorbells.",
        "X 0x02c4 0x2 0x2 2000000",       # MCU_STATUS.fw_ready
        "W 0x02c0 0x9",                   # enable + cp_owner
        "MB 0x45 0x2",                    # SCHED_MODE disable + clear stats
        f"MB 0x40 0x{QDESC0:x}",          # SCHED_CONFIG queue 0
        f"MB 0x40 0x{QDESC1:x}",          # SCHED_CONFIG queue 1
    ]
    reads: list[tuple[str, int]] = []
    # Negative doorbell matrix on the compute queue descriptors.
    lines += [
        "DB 0x20 0x2 0x55",               # unmapped queue 5
        "X 0x1788 0x1ff 0x0 1000000",
        "X 0x177c 0xffffffff 0x1 1000000",
    ]
    reads.append(("db_empty", 0x1784))
    lines.append("RG 0x1784")
    lines += [
        "DB 0x1 0x2 0x99",                # owner mismatch on queue 0
        "X 0x1788 0x1ff 0x0 1000000",
        "X 0x177c 0xffffffff 0x2 1000000",
    ]
    reads.append(("db_owner", 0x1784))
    lines.append("RG 0x1784")
    lines += [
        "DB 0x1 0x1 0x81",                # engine mismatch on queue 0
        "X 0x1788 0x1ff 0x0 1000000",
        "X 0x177c 0xffffffff 0x3 1000000",
    ]
    reads.append(("db_engine", 0x1784))
    lines.append("RG 0x1784")
    lines += [
        "DB 0x0 0x2 0x81",                # malformed empty queue mask
        "X 0x1788 0x1ff 0x0 1000000",
        "X 0x1780 0xffffffff 0x1 1000000",
    ]
    reads.append(("db_fault", 0x1784))
    lines.append("RG 0x1784")
    # Valid doorbells arm both compute queues, then enable time-slicing.
    lines += [
        "DB 0x1 0x2 0x81",
        "DB 0x2 0x2 0x82",
        "X 0x1788 0x1ff 0x0 1000000",
        "X 0x1778 0xffffffff 0x2 1000000",
        f"MB 0x48 0x{QUANTUM:x}",
        "MB 0x45 0x1",
        "X 0x1698 0xff 0x55 200000",
    ]
    for name, addr in (
        ("c_quantum", 0x1760), ("c_slices", 0x1764),
        ("c_expiries", 0x1768), ("c_slice_cycles", 0x176C),
        ("c_max_slice", 0x1770), ("c_deferred", 0x1774),
        ("c_accepted", 0x1778), ("c_invalid", 0x177C),
        ("c_faults", 0x1780), ("c_last", 0x1784),
        ("c_pending", 0x1788), ("c_qstate", 0x1698),
        ("c_dispatches", 0x1688), ("c_completions", 0x168C),
        ("c_preemptions", 0x1690), ("c_preempt_cycles", 0x16AC),
        ("c_preempt_info", 0x16A8),
    ):
        reads.append((name, addr))
        lines.append(f"RG 0x{addr:x}")
    lines += [
        f"D 0x10000 0x{GRID_A * 32 * 4:x} {out_a}",
        f"D 0x18000 0x{GRID_B * 32 * 4:x} {out_b}",
        # Graphics command-boundary fallback stage.
        "MB 0x45 0x2",
        "MB 0x44 0x0",
        "MB 0x44 0x1",
        f"MB 0x40 0x{QDESC_G0:x}",
        f"MB 0x40 0x{QDESC_G1:x}",
        "DB 0x4 0x1 0x83",
        "DB 0x8 0x1 0x84",
        "X 0x1788 0x1ff 0x0 1000000",
        "X 0x1778 0xffffffff 0x2 1000000",
        f"MB 0x48 0x{QUANTUM:x}",
        "MB 0x45 0x1",
        "X 0x1698 0xff00 0x5500 200000",
    ]
    for name, addr in (
        ("g_slices", 0x1764), ("g_expiries", 0x1768),
        ("g_deferred", 0x1774), ("g_qstate", 0x1698),
        ("g_completions", 0x168C), ("g_preemptions", 0x1690),
        ("g_preempt_info", 0x16A8), ("g_preempt_cycles", 0x16AC),
    ):
        reads.append((name, addr))
        lines.append(f"RG 0x{addr:x}")
    lines += [
        f"D 0x{COLOR_1:x} 0x400 {color1}",
        f"D 0x{COLOR_2:x} 0x400 {color2}",
        f"D 0x{TS_G0:x} 0x8 {os.path.join(out_dir, 'a2b_ts_g0.bin')}",
        f"D 0x{TS_G1:x} 0x8 {os.path.join(out_dir, 'a2b_ts_g1.bin')}",
        "E",
    ]
    script_path = os.path.join(out_dir, "a2b_sched.script")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return script_path, reads, [out_a, out_b, color1, color2,
                                os.path.join(out_dir, "a2b_ts_g0.bin"),
                                os.path.join(out_dir, "a2b_ts_g1.bin")]


def color_ok(path: str) -> int:
    data = open(path, "rb").read()
    if len(data) != VIEW * VIEW * 4:
        return -1
    nonzero = 0
    for i in range(VIEW * VIEW):
        word = struct.unpack_from("<I", data, 4 * i)[0]
        if word:
            if word != FILL_COLOR:
                return -1
            nonzero += 1
    center = struct.unpack_from("<I", data, 4 * (VIEW // 2 + VIEW * VIEW // 2))[0]
    if center != FILL_COLOR or struct.unpack_from("<I", data, 0)[0] != 0:
        return -1
    return nonzero if nonzero > 50 else -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="20000000")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    fw_src = os.path.join(ROOT, "sw", "gpu-fw")
    stale = not os.path.isfile(FW_BIN)
    if not stale:
        bin_mtime = os.path.getmtime(FW_BIN)
        for dirpath, _dirnames, filenames in os.walk(fw_src):
            for name in filenames:
                if os.path.getmtime(os.path.join(dirpath, name)) > bin_mtime:
                    stale = True
                    break
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "a2b")
    os.makedirs(out_dir, exist_ok=True)
    image = os.path.join(out_dir, "a2b_sched.img")
    build_image(image)
    script, reads, dumps = build_script(out_dir)
    cmd = [args.sim, "--image", image, "--gpu-fw", FW_BIN,
           "--script", script, "--max-cycles", args.max_cycles]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        print(f"FAIL simulator exited {proc.returncode}", file=sys.stderr)
        return 1
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(reads):
        sys.stderr.write(out)
        print(f"FAIL expected {len(reads)} RG reads, got {len(vals)}",
              file=sys.stderr)
        return 1
    regs = dict(zip([n for n, _a in reads], vals))

    def need(cond: bool, msg: str) -> None:
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    need(regs["db_empty"] ==
         (5 | (2 << 4) | (0x55 << 8) | (2 << 16)),
         f"unmapped doorbell last=0x{regs['db_empty']:x}")
    need(regs["db_owner"] ==
         (0 | (5 << 4) | (0x99 << 8) | (2 << 16)),
         f"owner doorbell last=0x{regs['db_owner']:x}")
    need(regs["db_engine"] ==
         (0 | (6 << 4) | (0x81 << 8) | (1 << 16)),
         f"engine doorbell last=0x{regs['db_engine']:x}")
    need(regs["db_fault"] ==
         (8 | (1 << 4) | (0x81 << 8) | (2 << 16)),
         f"fault doorbell last=0x{regs['db_fault']:x}")

    need(regs["c_quantum"] == QUANTUM, f"quantum={regs['c_quantum']}")
    need(regs["c_accepted"] == 2 and regs["c_invalid"] == 3 and
         regs["c_faults"] == 1 and regs["c_pending"] == 0,
         f"doorbell evidence accepted={regs['c_accepted']} "
         f"invalid={regs['c_invalid']} faults={regs['c_faults']} "
         f"pending={regs['c_pending']}")
    need(regs["c_qstate"] & 0xFF == 0x55,
         f"qstate=0x{regs['c_qstate']:x}")
    need(regs["c_dispatches"] >= 3 and regs["c_completions"] == 2,
         f"dispatch/completion evidence {regs['c_dispatches']}/"
         f"{regs['c_completions']}")
    need(regs["c_slices"] >= 3 and regs["c_expiries"] >= 1,
         f"time-slice evidence slices={regs['c_slices']} "
         f"expiries={regs['c_expiries']}")
    need(regs["c_deferred"] == 0, f"compute deferred={regs['c_deferred']}")
    need(QUANTUM <= regs["c_slice_cycles"] < QUANTUM + 20000,
         f"last slice cycles={regs['c_slice_cycles']}")
    need(QUANTUM <= regs["c_max_slice"] < QUANTUM + 20000,
         f"max slice cycles={regs['c_max_slice']}")
    need(regs["c_preemptions"] >= 1 and
         0 < regs["c_preempt_cycles"] < 200000,
         f"preempt evidence {regs['c_preemptions']}/"
         f"{regs['c_preempt_cycles']}")

    a = open(dumps[0], "rb").read()
    b = open(dumps[1], "rb").read()
    need(len(a) == GRID_A * 32 * 4, "queue 0 dump size")
    need(len(b) == GRID_B * 32 * 4, "queue 1 dump size")
    for wg in range(GRID_A):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", a, 4 * idx)[0]
            need(got == wg * 69 + lane,
                 f"queue0[{idx}]={got} expected {wg * 69 + lane}")
    for wg in range(GRID_B):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", b, 4 * idx)[0]
            need(got == wg * 85 + lane + 7,
                 f"queue1[{idx}]={got} expected {wg * 85 + lane + 7}")

    n1 = color_ok(dumps[2])
    n2 = color_ok(dumps[3])
    need(n1 > 0 and n2 > 0, f"graphics colours {n1}/{n2}")
    ts0 = struct.unpack_from("<Q", open(dumps[4], "rb").read())[0]
    ts1 = struct.unpack_from("<Q", open(dumps[5], "rb").read())[0]
    need(ts0 != 0 and ts1 != 0, f"graphics timestamps {ts0}/{ts1}")
    need(regs["g_qstate"] & 0xFF00 == 0x5500,
         f"graphics qstate=0x{regs['g_qstate']:x}")
    need(regs["g_completions"] == 2 and regs["g_preemptions"] >= 1 and
         regs["g_deferred"] >= 1 and regs["g_expiries"] >= 1,
         f"graphics fallback evidence comp={regs['g_completions']} "
         f"preempt={regs['g_preemptions']} deferred={regs['g_deferred']} "
         f"expiries={regs['g_expiries']}")
    need(((regs["g_preempt_info"] >> 16) & 0x0C) != 0 and
         regs["g_preempt_cycles"] > 0,
         f"graphics preempt info=0x{regs['g_preempt_info']:x} "
         f"cycles={regs['g_preempt_cycles']}")

    print(f"PASS a2b_sched: quantum={QUANTUM}, "
          f"compute slices={regs['c_slices']} expiries={regs['c_expiries']} "
          f"slice_cycles={regs['c_slice_cycles']}, "
          f"graphics deferred={regs['g_deferred']} "
          f"pixels={n1}/{n2}, accepted={regs['c_accepted']} "
          f"invalid={regs['c_invalid']} faults={regs['c_faults']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
