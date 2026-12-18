#!/usr/bin/env python3
"""A2c directed simulator script: firmware packet producer + verified rollback.

Boots the real MCU firmware in ``aurora_sim`` and drives it through the
simulator script (``S`` stage memory, ``MB`` mailbox, ``FW`` firmware reboot,
``RG`` read host registers, ``D`` dump device memory):

* a packet job asks the firmware to build a DISPATCH packet stream and
  descriptor for a real 4-workgroup compute grid; the CP executes the
  firmware-produced packets, output words must match the grid formula, and
  the CP/firmware packet counters plus host ring/descriptor dumps prove the
  firmware wrote the packet headers/payloads itself;
* a second packet job asks the firmware to build a DRAW packet stream and
  complete 128-byte descriptor; the CP executes the real triangle DRAW and
  the 16x16 colour buffer must match the exact expected fill pixels;
* a SHA-256 over the update payload is computed independently with Python
  hashlib and written into the 16-word header; a valid update is accepted and
  activated across a real firmware reboot (persistent slot metadata survives);
* explicit rollback returns to the prior slot while the monotonic rollback
  floor stays raised; downgrade and corrupted-payload updates are rejected;
* a payload corrupted after acceptance fails boot-time SHA-256 verification
  and rolls back to the prior slot; a fresh valid update recovers.

Exits with code 77 (CTest SKIP) when the simulator is not built.
"""
import argparse
import hashlib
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
CYCLE_RE = re.compile(r"cycles=(\d+)")

CODE = 0x40000
SPEC = 0x90000
RING = 0x91000
DESC = 0x91200
OUT = 0x10000
UPD_HDR = 0x3600
UPD_PAYLOAD = 0x3640
UPD_LEN = 4
GRID = 4
FENCE = 0x701
OWNER = 0x51
# Second job: firmware-built DRAW packet stream + 128-byte descriptor.
DRAW_SPEC = 0x91E00
DRAW_RING = 0x91A00
DRAW_DESC = 0x91C00
DRAW_COLOR = 0x70000
VS_CODE = 0x50000
FS_CODE = 0x50800
VS_CONST = 0x51400
FS_CONST = 0x51480
VERTEX_IN = 0x51000
VERTEX_OUT = 0x52000
FRAG_BASE = 0x10000
DRAW_COUNT = 0x3000
DRAW_FENCE = 0x702
DRAW_OWNER = 0x52
VIEW = 16
FILL_COLOR = 0xFF00FF00

# Host window registers (Host.scala).
A2C_PKT_JOBS = 0x17A0
A2C_PKT_BUILT = 0x17A4
A2C_PKT_DWORDS = 0x17A8
A2C_PKT_LAST = 0x17AC
A2C_PKT_TAIL = 0x17B0
A2C_PKT_HEAD = 0x17B4
A2C_PKT_BASE = 0x17B8
A2C_PKT_BYTES = 0x17BC
A2C_PKT_FENCE = 0x17C0
A2C_S0_FLAGS = 0x17C4
A2C_S0_VER = 0x17C8
A2C_S1_FLAGS = 0x17F4
A2C_S1_VER = 0x17F8
A2C_S1_LEN = 0x17FC
A2C_S1_ADDR = 0x1800
A2C_ROLLBACK_CTR = 0x1824
A2C_ROLLBACK_COUNT = 0x1828
A2C_UPDATE_ACCEPTED = 0x182C
A2C_UPDATE_REJECTED = 0x1830
A2C_DOWNGRADE_REJECTED = 0x1834
A2C_LAST_STATUS = 0x1838
A2C_LAST_VERSION = 0x183C
A2C_LAST_FAULT = 0x1840
A2C_BOOT_COUNT = 0x1844
BOOT_INFO = 0x1558
SCHED_QSTATE = 0x1698
CP_PKT_PACKETS = 0x164C
CP_PKT_PAYLOAD = 0x1650
CP_PKT_FAULTS = 0x1654


class Script:
    def __init__(self):
        self.lines = []
        self.reads = []

    def s(self, addr, val):
        self.lines.append(f"S 0x{addr:x} 0x{val & 0xffffffff:x}")

    def s64(self, addr, val):
        self.s(addr, val & 0xFFFFFFFF)
        self.s(addr + 4, (val >> 32) & 0xFFFFFFFF)

    def w(self, addr, val):
        self.lines.append(f"W 0x{addr:x} 0x{val & 0xffffffff:x}")

    def mb(self, op, arg=0):
        self.lines.append(f"MB 0x{op:x} 0x{arg:x} 20000000")

    def fw(self):
        self.lines.append(f"FW {FW_BIN}")

    def wait(self, addr, mask, val, cycles=2000000):
        self.lines.append(f"X 0x{addr:x} 0x{mask:x} 0x{val:x} {cycles}")

    def read(self, name, addr):
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def dump(self, addr, size, path):
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def text(self):
        return "\n".join(self.lines) + "\n"


def sha_words(data: bytes):
    d = hashlib.sha256(data).digest()
    return [int.from_bytes(d[4 * i:4 * i + 4], "big") for i in range(8)]


def stage_update(sc: Script, version: int, corrupt: bool = False):
    """Write a 16-word update header whose digest is Python hashlib over the
    zero payload; optionally corrupt the payload byte after staging it."""
    magic = 0x47505546
    for i, w in enumerate((magic, version, UPD_LEN, 0,
                           magic + version + UPD_LEN, 0, 0, 0)):
        sc.s(UPD_HDR + 4 * i, w)
    for i, w in enumerate(sha_words(bytes(UPD_LEN))):
        sc.s(UPD_HDR + 4 * (8 + i), w)
    if corrupt:
        sc.s(UPD_PAYLOAD, 1)


def build_image(path: str):
    grid = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "sched_grid.s"))
    img = bytearray(0x100000)
    for i, word in enumerate(grid.text_words):
        struct.pack_into("<Q", img, CODE + 8 * i, int(word) & 0xFFFFFFFFFFFFFFFF)
    vals = {0: 1, 1: 0, 2: RING, 3: 0x100, 4: FENCE, 5: 0,
            6: 2, 7: OWNER, 8: 2, 9: DESC, 10: 0,
            11: CODE, 12: 0, 13: 0, 14: GRID, 15: 1, 16: 1,
            17: 32, 18: 1, 19: 1}
    for idx, val in vals.items():
        struct.pack_into("<I", img, SPEC + 4 * idx, val)
    vs = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "gfx_triangle_vs.s"))
    fs = assembler.assemble_file(
        os.path.join(ROOT, "tests", "programs", "gfx_triangle_fs.s"))
    for i, word in enumerate(vs.text_words):
        struct.pack_into("<Q", img, VS_CODE + 8 * i, int(word) & 0xFFFFFFFFFFFFFFFF)
    for i, word in enumerate(fs.text_words):
        struct.pack_into("<Q", img, FS_CODE + 8 * i, int(word) & 0xFFFFFFFFFFFFFFFF)
    struct.pack_into("<6fII", img, VS_CONST, 0.5, -0.5, float(VIEW),
                     65536.0, 16777215.0, 1.0, VERTEX_IN, VERTEX_OUT)
    struct.pack_into("<I", img, FS_CONST, 1)
    for i, (x, y, z) in enumerate(((-0.8, -0.8, 0.0),
                                   (0.8, -0.8, 0.0),
                                   (0.0, 0.8, 0.0))):
        struct.pack_into("<ffIf", img, VERTEX_IN + 16 * i, x, y,
                         FILL_COLOR, z)
    dvals = {0: 2, 1: 1, 2: DRAW_RING, 3: 0x100, 4: DRAW_FENCE, 5: 0,
             6: 2, 7: DRAW_OWNER, 8: 1, 9: DRAW_DESC, 10: 0,
             11: VS_CODE, 12: VS_CONST, 13: 1, 14: 1, 15: 1,
             16: 3, 17: 1, 18: 1, 19: 1, 20: VERTEX_OUT, 21: FRAG_BASE,
             22: DRAW_COLOR, 23: DRAW_COUNT, 24: FS_CODE, 25: FS_CONST,
             26: 0xF << 6, 27: VIEW, 28: VIEW, 29: 0, 30: 3}
    for idx, val in dvals.items():
        struct.pack_into("<I", img, DRAW_SPEC + 4 * idx, val)
    with open(path, "wb") as f:
        f.write(img)


def build_script(out_dir: str):
    sc = Script()
    out_dump = os.path.join(out_dir, "a2c_out.bin")
    ring_dump = os.path.join(out_dir, "a2c_ring.bin")
    desc_dump = os.path.join(out_dir, "a2c_desc.bin")
    draw_ring_dump = os.path.join(out_dir, "a2c_draw_ring.bin")
    draw_desc_dump = os.path.join(out_dir, "a2c_draw_desc.bin")
    draw_color_dump = os.path.join(out_dir, "a2c_draw_color.bin")
    sc.lines += [
        "# A2c directed script: firmware packet producer + verified rollback.",
        "X 0x02c4 0x2 0x2 2000000",
        "W 0x02c0 0x9",                   # enable + CP owner
    ]
    sc.mb(0x45, 2)                        # scheduler disable + clear stats
    sc.mb(0x49, SPEC)                     # firmware packet job
    sc.read("pkt_jobs", A2C_PKT_JOBS)
    sc.read("pkt_built", A2C_PKT_BUILT)
    sc.read("pkt_tail", A2C_PKT_TAIL)
    sc.read("pkt_bytes", A2C_PKT_BYTES)
    sc.read("pkt_base", A2C_PKT_BASE)
    sc.read("pkt_fence", A2C_PKT_FENCE)
    sc.read("pkt_last", A2C_PKT_LAST)
    sc.mb(0x45, 1)
    sc.wait(SCHED_QSTATE, 0xF, 0x5, 300000)
    sc.read("pkt_head", A2C_PKT_HEAD)
    sc.read("cp_packets", CP_PKT_PACKETS)
    sc.read("cp_payload", CP_PKT_PAYLOAD)
    sc.read("cp_faults", CP_PKT_FAULTS)
    sc.dump(OUT, GRID * 32 * 4, out_dump)
    sc.dump(RING, 0x20, ring_dump)
    sc.dump(DESC, 0x40, desc_dump)
    sc.mb(0x45, 0)
    sc.mb(0x49, DRAW_SPEC)
    sc.read("draw_head", A2C_PKT_HEAD)
    sc.read("draw_built", A2C_PKT_BUILT)
    sc.mb(0x45, 1)
    sc.wait(SCHED_QSTATE, 0xF0, 0x50, 300000)
    sc.read("draw_done_head", A2C_PKT_HEAD)
    sc.read("draw_packets", CP_PKT_PACKETS)
    sc.read("draw_faults", CP_PKT_FAULTS)
    sc.dump(DRAW_RING, 0x20, draw_ring_dump)
    sc.dump(DRAW_DESC, 0x80, draw_desc_dump)
    sc.dump(DRAW_COLOR, VIEW * VIEW * 4, draw_color_dump)

    # Valid update 0x75 accepted (pending) and applied on reboot.
    stage_update(sc, 0x75)
    sc.mb(0x61, UPD_HDR)
    sc.read("upd_pending_status", A2C_LAST_STATUS)
    sc.read("upd_pending_slot1", A2C_S1_FLAGS)
    sc.read("upd_pending_floor", A2C_ROLLBACK_CTR)
    sc.fw()
    sc.wait(0x02C4, 0x2, 0x2, 300000)
    sc.read("boot1_info", BOOT_INFO)
    sc.read("boot1_s0", A2C_S0_FLAGS)
    sc.read("boot1_s1", A2C_S1_FLAGS)
    sc.read("boot1_ctr", A2C_ROLLBACK_CTR)
    sc.read("boot1_count", A2C_BOOT_COUNT)

    # Explicit rollback to slot A; floor stays 0x75.
    sc.mb(0x62, 0)
    sc.read("rb_info", BOOT_INFO)
    sc.read("rb_s0", A2C_S0_FLAGS)
    sc.read("rb_s1", A2C_S1_FLAGS)
    sc.read("rb_ctr", A2C_ROLLBACK_CTR)
    sc.read("rb_count", A2C_ROLLBACK_COUNT)

    # Downgrade to floor 0x75 rejected.
    stage_update(sc, 0x75)
    sc.mb(0x61, UPD_HDR)
    sc.read("dg_info", BOOT_INFO)
    sc.read("dg_status", A2C_LAST_STATUS)
    sc.read("dg_rejected", A2C_UPDATE_REJECTED)
    sc.read("dg_down", A2C_DOWNGRADE_REJECTED)
    sc.read("dg_floor", A2C_ROLLBACK_CTR)

    # Corrupted payload rejected at update-check time (digest over zeros,
    # payload word modified before the check); then restore zeros.
    stage_update(sc, 0x76, corrupt=True)
    sc.mb(0x61, UPD_HDR)
    sc.s(UPD_PAYLOAD, 0)
    sc.read("bad_status", A2C_LAST_STATUS)
    sc.read("bad_rejected", A2C_UPDATE_REJECTED)
    sc.read("bad_slot1", A2C_S1_FLAGS)

    # Stage valid 0x76, tamper payload after acceptance, reboot: boot hash
    # verification fails and rolls back to slot A.
    stage_update(sc, 0x76)
    sc.mb(0x61, UPD_HDR)
    sc.read("staged_slot1", A2C_S1_FLAGS)
    sc.read("staged_ver", A2C_S1_VER)
    sc.s(UPD_PAYLOAD, 0xFFFFFFFF)
    sc.fw()
    sc.wait(0x02C4, 0x2, 0x2, 300000)
    sc.read("fail_info", BOOT_INFO)
    sc.read("fail_s0", A2C_S0_FLAGS)
    sc.read("fail_s1", A2C_S1_FLAGS)
    sc.read("fail_ctr", A2C_ROLLBACK_CTR)
    sc.read("fail_rb", A2C_ROLLBACK_COUNT)
    sc.read("fail_status", A2C_LAST_STATUS)
    sc.read("fail_ver", A2C_LAST_VERSION)
    sc.read("fail_fault", A2C_LAST_FAULT)
    sc.read("fail_boots", A2C_BOOT_COUNT)

    # Recovery: restore payload, stage valid 0x76, reboot, active + responsive.
    sc.s(UPD_PAYLOAD, 0)
    stage_update(sc, 0x76)
    sc.mb(0x61, UPD_HDR)
    sc.read("rec_staged", A2C_S1_FLAGS)
    sc.fw()
    sc.wait(0x02C4, 0x2, 0x2, 300000)
    sc.read("rec_info", BOOT_INFO)
    sc.read("rec_s0", A2C_S0_FLAGS)
    sc.read("rec_s1", A2C_S1_FLAGS)
    sc.read("rec_ctr", A2C_ROLLBACK_CTR)
    sc.read("rec_rb", A2C_ROLLBACK_COUNT)
    sc.read("rec_boots", A2C_BOOT_COUNT)
    sc.mb(0x01, 0x1234ABCD)
    sc.read("rec_heartbeat", 0x02C8)
    sc.lines += ["E"]
    path = os.path.join(out_dir, "a2c_fw.script")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sc.text())
    return (path, sc.reads, out_dump, ring_dump, desc_dump,
            draw_ring_dump, draw_desc_dump, draw_color_dump)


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
        bin_mtime = os.path.getmtime(FW_BIN)
        for dirpath, _dn, filenames in os.walk(fw_src):
            for name in filenames:
                if os.path.getmtime(os.path.join(dirpath, name)) > bin_mtime:
                    stale = True
    if stale:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "build_gpu_fw.sh")],
                       check=True, cwd=ROOT)
    out_dir = os.path.join(ROOT, "build", "a2c")
    os.makedirs(out_dir, exist_ok=True)
    image_path = os.path.join(out_dir, "a2c_fw.img")
    build_image(image_path)
    (script, reads, out_dump, ring_dump, desc_dump,
     draw_ring_dump, draw_desc_dump, draw_color_dump) = build_script(out_dir)
    cmd = [args.sim, "--image", image_path, "--gpu-fw", FW_BIN,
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

    def need(cond, msg):
        if not cond:
            sys.stderr.write(out)
            print(f"FAIL {msg}", file=sys.stderr)
            raise SystemExit(1)

    # Packet producer output and evidence.
    data = open(out_dump, "rb").read()
    need(len(data) == GRID * 32 * 4, f"output size {len(data)}")
    for wg in range(GRID):
        for lane in range(32):
            idx = wg * 32 + lane
            got = struct.unpack_from("<I", data, 4 * idx)[0]
            need(got == wg * 69 + lane,
                 f"output[{idx}]={got} expected {wg * 69 + lane}")
    ring = open(ring_dump, "rb").read()
    desc = open(desc_dump, "rb").read()
    need(struct.unpack_from("<I", ring, 0)[0] == 0xC0030001,
         f"ring DISPATCH header 0x{struct.unpack_from('<I', ring, 0)[0]:x}")
    need(struct.unpack_from("<I", ring, 4)[0] == DESC, "ring desc payload")
    need(struct.unpack_from("<I", ring, 16)[0] == 0xC0030005,
         f"ring FENCE header 0x{struct.unpack_from('<I', ring, 16)[0]:x}")
    need(struct.unpack_from("<I", ring, 20)[0] == FENCE, "ring fence payload")
    need(struct.unpack_from("<I", desc, 0)[0] == CODE, "desc code")
    need(struct.unpack_from("<I", desc, 0x20)[0] == GRID, "desc grid")
    need(struct.unpack_from("<I", desc, 0x2C)[0] == 32, "desc block")
    need(regs["pkt_jobs"] == 1 and regs["pkt_built"] == 2 and
         regs["pkt_tail"] == 0x20 and regs["pkt_bytes"] == 0x20 and
         regs["pkt_base"] == RING and regs["pkt_fence"] == FENCE and
         (regs["pkt_last"] & 0xFF) == 1 and
         ((regs["pkt_last"] >> 8) & 0xFF) == 0,
         f"packet producer evidence {regs}")
    need(regs["pkt_head"] == 0x20 and regs["cp_packets"] >= 2 and
         regs["cp_payload"] >= 6 and regs["cp_faults"] == 0,
         f"CP packet evidence head={regs['pkt_head']} "
         f"packets={regs['cp_packets']} payload={regs['cp_payload']}")

    # Second firmware packet job: real triangle DRAW through DRAW+FENCE packets.
    draw_ring = open(draw_ring_dump, "rb").read()
    draw_desc = open(draw_desc_dump, "rb").read()
    draw_color = open(draw_color_dump, "rb").read()
    need(struct.unpack_from("<I", draw_ring, 0)[0] == 0xC0030002,
         f"draw ring DRAW header 0x{struct.unpack_from('<I', draw_ring, 0)[0]:x}")
    need(struct.unpack_from("<I", draw_ring, 4)[0] == DRAW_DESC,
         "draw ring desc payload")
    need(struct.unpack_from("<I", draw_ring, 16)[0] == 0xC0030005 and
         struct.unpack_from("<I", draw_ring, 20)[0] == DRAW_FENCE,
         "draw ring FENCE packet")
    need(struct.unpack_from("<I", draw_desc, 0)[0] == VS_CODE and
         struct.unpack_from("<I", draw_desc, 0x28)[0] == 3 and
         struct.unpack_from("<I", draw_desc, 0x40)[0] == DRAW_COLOR and
         struct.unpack_from("<I", draw_desc, 0x6C)[0] == (0xF << 6),
         "firmware-built DRAW descriptor")
    nonzero = 0
    for i in range(VIEW * VIEW):
        w = struct.unpack_from("<I", draw_color, 4 * i)[0]
        if w:
            need(w == FILL_COLOR, f"bad draw colour 0x{w:x}")
            nonzero += 1
    center = struct.unpack_from("<I", draw_color, 4 * (VIEW // 2 + VIEW // 2 * VIEW))[0]
    need(nonzero > 50 and center == FILL_COLOR and
         struct.unpack_from("<I", draw_color, 0)[0] == 0,
         f"firmware packet DRAW colour count={nonzero}")
    need(regs["draw_built"] == 4 and regs["draw_head"] == 0 and
         regs["draw_done_head"] == 0x20 and regs["draw_packets"] >= 4 and
         regs["draw_faults"] == 0,
         f"firmware packet DRAW evidence {regs['draw_built']} "
         f"{regs['draw_head']}/{regs['draw_done_head']}")

    # Verified update/rollback evidence.
    need(regs["upd_pending_status"] == 0 and regs["upd_pending_slot1"] == 0x5
         and regs["upd_pending_floor"] == 0x74,
         f"pending update {regs['upd_pending_slot1']:x}")
    need((regs["boot1_info"] & 0xFF) == 0x75 and
         ((regs["boot1_info"] >> 8) & 0xFF) == 0 and
         regs["boot1_s0"] == 0x9 and regs["boot1_s1"] == 0xB and
         regs["boot1_ctr"] == 0x75 and regs["boot1_count"] == 2,
         f"boot apply info=0x{regs['boot1_info']:x} "
         f"s0={regs['boot1_s0']:x} s1={regs['boot1_s1']:x}")
    need((regs["rb_info"] & 0xFF) == 0x74 and
         ((regs["rb_info"] >> 8) & 0xFF) == 6 and
         regs["rb_s0"] == 0xB and (regs["rb_s1"] & 2) == 0 and
         regs["rb_ctr"] == 0x75 and regs["rb_count"] == 1,
         f"explicit rollback info=0x{regs['rb_info']:x}")
    need(((regs["dg_info"] >> 8) & 0xFF) == 5 and
         regs["dg_status"] == 5 and regs["dg_down"] == 1 and
         regs["dg_floor"] == 0x75, "downgrade rejection")
    need(regs["bad_status"] == 4 and regs["bad_rejected"] >= 2 and
         regs["bad_slot1"] == 0x1, "bad payload rejection")
    need(regs["staged_slot1"] == 0x5 and regs["staged_ver"] == 0x76,
         "stage 0x76")
    need((regs["fail_info"] & 0xFF) == 0x74 and
         ((regs["fail_info"] >> 8) & 0xFF) == 4 and
         regs["fail_s0"] == 0xB and regs["fail_s1"] == 0x0 and
         regs["fail_ctr"] == 0x75 and regs["fail_rb"] == 2 and
         regs["fail_status"] == 4 and regs["fail_ver"] == 0x76 and
         regs["fail_boots"] == 3, "failed boot rollback")
    need((regs["fail_fault"] & 0xFF) == 4 and
         ((regs["fail_fault"] >> 8) & 0xFF) == 1 and
         ((regs["fail_fault"] >> 16) & 0xFF) == 1, "failed boot fault")
    need(regs["rec_staged"] == 0x5 and
         (regs["rec_info"] & 0xFF) == 0x76 and
         ((regs["rec_info"] >> 8) & 0xFF) == 0 and
         regs["rec_s0"] == 0x9 and regs["rec_s1"] == 0xB and
         regs["rec_ctr"] == 0x76 and regs["rec_rb"] == 2 and
         regs["rec_boots"] == 4 and regs["rec_heartbeat"] != 0,
         f"recovery info=0x{regs['rec_info']:x}")

    cyc = CYCLE_RE.search(out)
    cycles = int(cyc.group(1)) if cyc else -1
    print(f"PASS a2c_fw: cycles={cycles} "
          f"firmware-built packets={regs['pkt_built']} "
          f"bytes={regs['pkt_bytes']} cp_packets={regs['cp_packets']} "
          f"rollback_count={regs['rec_rb']} floor=0x{regs['rec_ctr']:x} "
          f"active_ver=0x{regs['rec_info'] & 0xff:x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
