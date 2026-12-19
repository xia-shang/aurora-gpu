#!/usr/bin/env python3
"""A5c directed firmware packet-producer COPY/FILL system test.

Boots the real MCU firmware in ``aurora_sim`` and drives ``MCU_CMD_PKT_JOB``
with COPY/FILL job specs:

* queue 0: firmware builds a 64-byte COPY descriptor and emits a type-3 COPY
  packet + FENCE; executes an overlapping memmove through the full CP/engine
  path and checks byte-exact output;
* queue 1: firmware builds a FILL descriptor and emits a type-3 FILL packet +
  FENCE; executes an unaligned odd-length word-pattern fill with exact phase;
* queue 2: firmware builds a scatter-gather COPY list descriptor
  (mode bit1, list_count/list_addr words) and executes two list entries.

Checks the firmware descriptor/ring dumps, A2C_PKT_* evidence and CP packet/
COPY counters. Exits 77 when the simulator or firmware image is unavailable.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import copy_engine as ce  # noqa: E402

DEFAULT_SIM = os.path.join(ROOT, "build", "obj_dir", "aurora_sim")
FW_BIN = os.path.join(ROOT, "build", "gpu-fw", "gpu_fw.bin")
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
CYCLE_RE = re.compile(r"cycles=(\d+)")

SPEC0, RING0, DESC0 = 0x90000, 0x91000, 0x91200
SPEC1, RING1, DESC1 = 0x90200, 0x91400, 0x91600
SPEC2, RING2, DESC2, LIST2 = 0x90400, 0x91800, 0x91A00, 0x91C00
SRC = 0x80000
MOV_DST = SRC  # memmove source/destination region (overlapping)
FILL_DST = 0x82000
LIST_DST0 = 0x83000
LIST_DST1 = 0x84000

A2C_PKT_JOBS = 0x17A0
A2C_PKT_BUILT = 0x17A4
A2C_PKT_DWORDS = 0x17A8
A2C_PKT_LAST = 0x17AC
A2C_PKT_TAIL = 0x17B0
A2C_PKT_HEAD = 0x17B4
A2C_PKT_BASE = 0x17B8
A2C_PKT_BYTES = 0x17BC
A2C_PKT_FENCE = 0x17C0
SCHED_QSTATE = 0x1698
CP_PKT_PACKETS = 0x164C
CP_PKT_PAYLOAD = 0x1650
CP_PKT_FAULTS = 0x1654
CP_PKT_OPCODES = 0x1644
COPY_CMDS = 0x1E04
COPY_BYTES_COPIED = 0x1E08
COPY_BYTES_FILLED = 0x1E0C
COPY_FAULTS = 0x1E18
COPY_LAST_OP_CTX = 0x1E1C
COPY_LAST_MODE = 0x1E38
COPY_LIST_CMDS = 0x1E58
COPY_LIST_ENTRIES = 0x1E5C
COPY_LIST_LAST_COUNT = 0x1E60
COPY_LIST_LAST_HEAD = 0x1E64
COPY_LIST_LAST_TAIL = 0x1E68
COPY_LIST_LAST_STATUS = 0x1E6C
COPY_LIST_LAST_BYTES = 0x1E70


class Script:
    def __init__(self):
        self.lines = []
        self.reads = []

    def s(self, addr, val):
        self.lines.append(f"S 0x{addr:x} 0x{val & 0xffffffff:x}")

    def stage_bytes(self, addr, data):
        for i in range(0, len(data), 4):
            self.s(addr + i, int.from_bytes(data[i:i + 4], "little"))

    def w(self, addr, val):
        self.lines.append(f"W 0x{addr:x} 0x{val & 0xffffffff:x}")

    def mb(self, op, arg=0):
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} 20000000")

    def wait(self, addr, mask, val, cycles=2000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{val:x} {cycles}")

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self):
        return "\n".join(self.lines) + "\n"


def put_job(sc: Script, spec: int, kind: int, qid: int, ring: int,
            desc: int, fence: int, owner: int, fields: dict[int, int]):
    words = [0] * 31
    words[0] = kind
    words[1] = qid
    words[2] = ring
    words[3] = 0x100
    words[4] = fence & 0xFFFFFFFF
    words[5] = (fence >> 32) & 0xFFFFFFFF
    words[6] = 2
    words[7] = owner
    words[8] = 0
    words[9] = desc
    words[10] = 0
    for idx, val in fields.items():
        words[idx] = val & 0xFFFFFFFF
    for idx, val in enumerate(words):
        sc.s(spec + 4 * idx, val)


def build_script(out_dir: str):
    sc = Script()
    # Staged source/memmove region plus sentinels.
    src = bytes((i * 37 + 11) & 0xFF for i in range(0x100))
    sc.stage_bytes(SRC - 0x10, bytes([0x5A]) * 0x10)
    sc.stage_bytes(SRC, src)
    for i in range(0x10):
        sc.s(SRC + 0x100 + 4 * i, 0x5A5A5A5A)
    fill_len = 0x45
    fill_region = bytes([0x77]) * (0x10 + fill_len + 0x10)
    sc.stage_bytes(FILL_DST - 0x10, fill_region)
    list_src = bytes((i * 19 + 0x21) & 0xFF for i in range(0x120))
    sc.stage_bytes(SRC + 0x200, list_src)
    for dst in (LIST_DST0, LIST_DST1):
        sc.stage_bytes(dst - 0x10, bytes([0x66]) * (0x10 + 0x44 + 0x10))

    # Firmware-build list entries for job 2 (16-word descriptors).
    e0 = ce.encode_descriptor(SRC + 0x203, LIST_DST0 + 3, 0x35)
    e1 = ce.encode_descriptor(SRC + 0x280, LIST_DST1 + 1, 0x45)
    sc.stage_bytes(LIST2, e0 + e1)

    # Job specs: COPY memmove, FILL odd unaligned word pattern, COPY list.
    put_job(sc, SPEC0, 3, 0, RING0, DESC0, 0xA500, 0x31, {
        11: SRC, 12: 0, 13: MOV_DST + 0x10, 14: 0, 15: 0x41,
        16: 0, 17: 0})
    put_job(sc, SPEC1, 4, 1, RING1, DESC1, 0xA501, 0x32, {
        11: 0, 12: 0, 13: FILL_DST + 3, 14: 0, 15: fill_len,
        16: 0xDEADBEEF, 17: 0})
    put_job(sc, SPEC2, 3, 2, RING2, DESC2, 0xA502, 0x33, {
        11: 0, 12: 0, 13: 0, 14: 0, 15: 0, 16: 0,
        17: ce.MODE_LIST, 18: 2, 19: LIST2, 20: 0})

    sc.lines += [
        "# A5c firmware COPY/FILL producer jobs through the full RTL.",
        "X 0x02c4 0x2 0x2 2000000",
        "W 0x02c0 0x9",
    ]
    sc.mb(0x45, 2)
    for idx, spec in enumerate((SPEC0, SPEC1, SPEC2)):
        if idx > 0:
            sc.mb(0x45, 0)
        sc.mb(0x49, spec)
        if idx == 0:
            sc.read("pkt_jobs_0", A2C_PKT_JOBS)
            sc.read("pkt_built_0", A2C_PKT_BUILT)
            sc.read("pkt_last_0", A2C_PKT_LAST)
            sc.read("pkt_tail_0", A2C_PKT_TAIL)
        sc.mb(0x45, 1)
        sc.wait(SCHED_QSTATE, 0xF << (4 * idx), 0x5 << (4 * idx), 500000)
        sc.read(f"job{idx}_state", SCHED_QSTATE)
    sc.read("pkt_jobs", A2C_PKT_JOBS)
    sc.read("pkt_built", A2C_PKT_BUILT)
    sc.read("pkt_dwords", A2C_PKT_DWORDS)
    sc.read("pkt_last", A2C_PKT_LAST)
    sc.read("pkt_head", A2C_PKT_HEAD)
    sc.read("pkt_tail", A2C_PKT_TAIL)
    sc.read("pkt_base", A2C_PKT_BASE)
    sc.read("pkt_bytes", A2C_PKT_BYTES)
    sc.read("pkt_fence", A2C_PKT_FENCE)
    sc.read("cp_packets", CP_PKT_PACKETS)
    sc.read("cp_payload", CP_PKT_PAYLOAD)
    sc.read("cp_faults", CP_PKT_FAULTS)
    sc.read("cp_opcodes", CP_PKT_OPCODES)
    sc.read("copy_cmds", COPY_CMDS)
    sc.read("copy_copied", COPY_BYTES_COPIED)
    sc.read("copy_filled", COPY_BYTES_FILLED)
    sc.read("copy_faults", COPY_FAULTS)
    sc.read("copy_last_op", COPY_LAST_OP_CTX)
    sc.read("copy_last_mode", COPY_LAST_MODE)
    sc.read("copy_list_cmds", COPY_LIST_CMDS)
    sc.read("copy_list_entries", COPY_LIST_ENTRIES)
    sc.read("copy_list_count", COPY_LIST_LAST_COUNT)
    sc.read("copy_list_head", COPY_LIST_LAST_HEAD)
    sc.read("copy_list_tail", COPY_LIST_LAST_TAIL)
    sc.read("copy_list_status", COPY_LIST_LAST_STATUS)
    sc.read("copy_list_bytes", COPY_LIST_LAST_BYTES)
    paths = {}
    for name, addr, size in (
            ("move", SRC - 0x10, 0x140),
            ("fill", FILL_DST - 0x10, 0x10 + fill_len + 0x10),
            ("list0", LIST_DST0 - 0x10, 0x10 + 0x44 + 0x10),
            ("list1", LIST_DST1 - 0x10, 0x10 + 0x44 + 0x10),
            ("ring0", RING0, 0x20), ("desc0", DESC0, 0x40),
            ("ring1", RING1, 0x20), ("desc1", DESC1, 0x40),
            ("ring2", RING2, 0x20), ("desc2", DESC2, 0x40)):
        path = os.path.join(out_dir, f"copy_fw_{name}.bin")
        paths[name] = path
        sc.dump(addr, size, path)
    sc.lines += ["E"]
    sp = os.path.join(out_dir, "copy_fw.script")
    with open(sp, "w", encoding="utf-8") as f:
        f.write(sc.text())
    exp = {"src": src, "fill_len": fill_len, "list_src": list_src}
    return sp, sc.reads, paths, exp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get("AURORA_SIM", DEFAULT_SIM))
    ap.add_argument("--max-cycles", default="30000000")
    args = ap.parse_args()
    if not os.path.isfile(args.sim) or not os.access(args.sim, os.X_OK):
        print(f"SKIP: simulator not available at {args.sim}")
        return 77
    fw_src = os.path.join(ROOT, "sw", "gpu-fw")
    stale = not os.path.isfile(FW_BIN)
    if not stale:
        mtime = os.path.getmtime(FW_BIN)
        for dp, _dn, fns in os.walk(fw_src):
            for fn in fns:
                if os.path.getmtime(os.path.join(dp, fn)) > mtime:
                    stale = True
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "copy_fw")
    os.makedirs(out_dir, exist_ok=True)
    img = bytearray(0x100000)
    image = os.path.join(out_dir, "copy_fw.img")
    with open(image, "wb") as f:
        f.write(img)
    script, reads, paths, exp = build_script(out_dir)
    proc = subprocess.run([args.sim, "--image", image, "--gpu-fw", FW_BIN,
                           "--script", script, "--max-cycles", args.max_cycles],
                          cwd=ROOT, capture_output=True, text=True)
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

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    def dump(name):
        return open(paths[name], "rb").read()

    # Firmware-built descriptors and packet headers.
    ring0, desc0 = dump("ring0"), dump("desc0")
    ring1, desc1 = dump("ring1"), dump("desc1")
    ring2, desc2 = dump("ring2"), dump("desc2")
    need(struct.unpack_from("<I", ring0, 0)[0] == 0xC0030003,
         f"COPY packet header 0x{struct.unpack_from('<I', ring0, 0)[0]:x}")
    need(struct.unpack_from("<I", ring0, 4)[0] == DESC0 and
         struct.unpack_from("<I", ring0, 16)[0] == 0xC0030005 and
         struct.unpack_from("<I", ring0, 20)[0] == 0xA500,
         "COPY packet stream payload/fence")
    need(struct.unpack_from("<I", desc0, 0)[0] == SRC and
         struct.unpack_from("<I", desc0, 8)[0] == MOV_DST + 0x10 and
         struct.unpack_from("<I", desc0, 16)[0] == 0x41,
         "firmware-built COPY descriptor")
    need(struct.unpack_from("<I", ring1, 0)[0] == 0xC0030004 and
         struct.unpack_from("<I", ring1, 4)[0] == DESC1 and
         struct.unpack_from("<I", ring1, 16)[0] == 0xC0030005 and
         struct.unpack_from("<I", ring1, 20)[0] == 0xA501,
         "FILL packet stream header/payload/fence")
    need(struct.unpack_from("<I", desc1, 8)[0] == FILL_DST + 3 and
         struct.unpack_from("<I", desc1, 16)[0] == exp["fill_len"] and
         struct.unpack_from("<I", desc1, 20)[0] == 0xDEADBEEF and
         struct.unpack_from("<I", desc1, 24)[0] == 0,
         "firmware-built FILL descriptor")
    need(struct.unpack_from("<I", ring2, 0)[0] == 0xC0030003 and
         struct.unpack_from("<I", ring2, 16)[0] == 0xC0030005,
         "list COPY packet stream")
    need(struct.unpack_from("<I", desc2, 24)[0] == ce.MODE_LIST and
         struct.unpack_from("<I", desc2, 28)[0] == 2 and
         struct.unpack_from("<I", desc2, 32)[0] == LIST2,
         "firmware-built list descriptor")

    # Word-exact outputs.
    move = dump("move")
    before = bytearray(bytes([0x5A]) * 0x10 + exp["src"] + bytes([0x5A]) * 0x30)
    # Move region is 0x140 bytes from SRC-0x10: first 0x110 bytes staged.
    before = bytearray(bytes([0x5A]) * 0x10 + exp["src"] +
                       bytes([0x5A]) * 0x30)
    before = before[:0x140]
    for i in range(len(before), 0x140):
        before.append(0x5A)
    before[0x10 + 0x10:0x10 + 0x10 + 0x41] = \
        before[0x10:0x10 + 0x41]
    need(move == bytes(before), "firmware-built COPY memmove output")

    fill_len = exp["fill_len"]
    exp_fill = bytearray([0x77]) * (0x10 + fill_len + 0x10)
    wp = (0xDEADBEEF).to_bytes(4, "little")
    for i in range(fill_len):
        exp_fill[0x10 + 3 + i] = wp[i & 3]
    need(dump("fill") == bytes(exp_fill), "firmware-built FILL output")

    list_src = exp["list_src"]
    for idx, (dst, off, ln, dstoff) in enumerate((
            (LIST_DST0, 0x03, 0x35, 3),
            (LIST_DST1, 0x80, 0x45, 1))):
        expd = bytearray([0x66]) * (0x10 + 0x44 + 0x10)
        expd[0x10 + dstoff:0x10 + dstoff + ln] = \
            list_src[off:off + ln]
        need(dump(f"list{idx}") == bytes(expd),
             f"firmware-built list entry {idx} output")

    need(regs["pkt_jobs_0"] == 1 and regs["pkt_built_0"] == 2 and
         (regs["pkt_last_0"] & 0xFF) == 3 and
         ((regs["pkt_last_0"] >> 8) & 0xFF) == 0,
         "first COPY job producer evidence")
    need(regs["pkt_jobs"] == 3 and regs["pkt_built"] == 6 and
         regs["pkt_dwords"] == 24 and (regs["pkt_last"] & 0xFF) == 3 and
         ((regs["pkt_last"] >> 8) & 0xFF) == 2 and
         regs["pkt_tail"] == 0x20 and regs["pkt_bytes"] == 0x20 and
         regs["pkt_fence"] == 0xA502,
         "firmware COPY/FILL job counters/evidence")
    need(regs["job0_state"] & 0xF == 5 and
         (regs["job1_state"] >> 4) & 0xF == 5 and
         (regs["job2_state"] >> 8) & 0xF == 5,
         "all three firmware jobs completed")
    need(regs["cp_faults"] == 0 and regs["copy_faults"] == 0 and
         regs["cp_opcodes"] == 0x3FFF,
         "CP packet/COPY fault counters clear")
    need(regs["cp_packets"] >= 6 and regs["cp_payload"] >= 18,
         "CP packet counters")
    need(regs["copy_cmds"] == 3 and
         regs["copy_copied"] == 0x41 + 0x35 + 0x45 and
         regs["copy_filled"] == fill_len,
         "COPY/FILL byte counters")
    need(regs["copy_list_cmds"] == 1 and regs["copy_list_entries"] == 2 and
         regs["copy_list_count"] == 2 and regs["copy_list_head"] == 2 and
         regs["copy_list_tail"] == 2 and
         (regs["copy_list_status"] & 0xFF) == 3 and
         regs["copy_list_bytes"] == 0x35 + 0x45,
         "firmware COPY list evidence")
    need((regs["copy_last_op"] & 0xFF) == 3 and
         (regs["copy_last_mode"] & ce.MODE_LIST) != 0,
         "last COPY list command evidence")
    cyc = CYCLE_RE.search(out)
    cycles = int(cyc.group(1)) if cyc else -1
    print(f"PASS copy_fw: cycles={cycles} jobs={regs['pkt_jobs']} "
          f"packets={regs['pkt_built']} copy_cmds={regs['copy_cmds']} "
          f"list_entries={regs['copy_list_entries']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
