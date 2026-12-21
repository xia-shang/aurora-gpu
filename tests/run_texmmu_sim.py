#!/usr/bin/env python3
"""Raw full-RTL differential for the opt-in G6.6q.4b texture-address MMU.

Runs against the opt-in simulator built with
``AURORA_TEX_MMU=1 JOBS=2 scripts/build_sim.sh`` (default
``build/obj_dir_texmmu/aurora_sim``) or checks the default-build zero window
with ``--mode window``.

Coverage:
  * physical descriptor mode 0 fallback (byte-exact TEX/TLD/TXL outputs);
  * mapped Sv39 guest-VA texture line fetches with descriptor-provided
    root/ASID/VMID, packed two-level mip ladder, byte-exact 0x600-byte output
    triple (TEX mip0, TXL explicit-LOD mip1, TLD) against the independent
    Python model plus texture-window translation/hit/walk invariants;
  * root-tagged TLB isolation: same VA/ASID/VMID under a second descriptor root
    without flush translates through the second page table;
  * VMID-tagged TLB/PWC isolation: same VA/root/ASID with a different VMID and
    an updated leaf PTE without flush translates through the new leaf;
  * leaf-PTE remap + MMU_FLUSH invalidation and cache refetch;
  * unmapped leaf fault attribution (ISA code 3, detailed invalid-PTE code 2,
    exact tap VA, ASID/VMID/CU tags), last-fault clear and recovery after
    mapping the leaf and flushing;
  * noncanonical descriptor VA attribution (detailed code 1) and loud
    descriptor/format rejections (mode 2, bad magic, reserved extension bit,
    compressed format under translation, CTL disable) with code 1 / reject
    evidence and no translation requests.

Exit code 77 when the requested simulator is absent and ``--skip-if-missing``
is passed.
"""
from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tests", "texmmu"))

from aurora_asm import assembler  # noqa: E402
import model as tm  # noqa: E402

SRC = os.path.join(ROOT, "tests/programs/tex_mmu.s")
DESC_PA = 0x1000
DESC_EXT_PA = 0x1030
UV_ADDR = 0x1100
XY_ADDR = 0x1200
LOD_ADDR = 0x1300
PHYS_TEX = 0x2800
OUT_TEX = 0x2000
OUT_TXL = 0x2200
OUT_TLD = 0x2400
OUT_SIZE = 0x600
CONST_RTL = 0x700

ROOT_A_PA = 0x6000
ALLOC_PA = 0x7000
TEX_A_PA = 0x20000
TEX_B_PA = 0x21000
TEX_C_PA = 0x22000
VA_PAGE = 0x00400000
VA_BASE = VA_PAGE + 0x40
IMAGE_SIZE = 0x24000

CAP_ADDR = 0x268C
CTL_ADDR = 0x2690
REQS_ADDR = 0x2694
MAPPED_ADDR = 0x2698
HITS_ADDR = 0x269C
WALKS_ADDR = 0x26A0
FAULTS_ADDR = 0x26A4
REJECTS_ADDR = 0x26A8
FLUSHES_ADDR = 0x26AC
LAST_INFO_ADDR = 0x26B0
LAST_ADDR_LO = 0x26B4
LAST_ADDR_HI = 0x26B8
LAST_TAGS_ADDR = 0x26BC
CAP_VALUE = 0x1C27191F
WINDOW = [CAP_ADDR + 4 * i for i in range(13)]
MMU_FLUSH = 0x01EC
MMU_FAULT = 0x01F0
STATUS = 0x0008
CONTROL = 0x000C
CU_FAULT = 0x1424

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def check(label: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise SystemExit(f"FAIL {label}: {detail}")
    print(f"ok   {label}" + (f": {detail}" if detail else ""), flush=True)


def fill_ladder(mem: bytearray, page: int, off: int, seed: int) -> None:
    # Level 0: 8x8 RGBA8 pitch 32 at page+off.
    for y in range(8):
        for x in range(8):
            p = page + off + y * 32 + x * 4
            mem[p + 0] = (seed + x * 29 + y * 17) & 0xFF
            mem[p + 1] = (seed * 3 + 190 - x * 7 - y * 11) & 0xFF
            mem[p + 2] = (seed * 5 + 40 + x * 19 + y * 23) & 0xFF
            mem[p + 3] = (255 - seed - x * 3 - y * 5) & 0xFF
    # Level 1: 4x4 RGBA8 pitch 16 at page+off+256.
    for y in range(4):
        for x in range(4):
            p = page + off + 256 + y * 16 + x * 4
            mem[p + 0] = (seed * 7 + 80 + x * 41 + y * 13) & 0xFF
            mem[p + 1] = (seed + 130 - x * 9 - y * 5) & 0xFF
            mem[p + 2] = (seed * 11 + 20 + x * 31 + y * 37) & 0xFF
            mem[p + 3] = (230 - seed * 2 - x * 7 - y * 3) & 0xFF


def fill_inputs(mem: bytearray) -> None:
    uvs = []
    for i in range(32):
        a = (i % 8) / 8.0
        b = ((i * 3) % 8) / 8.0
        if i % 4 == 1:
            a += 1.0
        if i % 7 == 2:
            b = b - 1.0
        uvs.append((a, b))
    for i, (u, v) in enumerate(uvs):
        struct.pack_into("<II", mem, UV_ADDR + i * 8, f32_bits(u), f32_bits(v))
        x = (i * 3) % 8
        y = (i * 5) % 8
        struct.pack_into("<ii", mem, XY_ADDR + i * 8, x, y)
        lod = 1.0 if (i % 2 == 0) else 0.0
        struct.pack_into("<I", mem, LOD_ADDR + i * 8, f32_bits(lod))


def base_image() -> tuple[bytearray, object]:
    prog = assembler.assemble_file(SRC)
    mem = bytearray(IMAGE_SIZE)
    code = bytes(prog.image())
    mem[:len(code)] = code
    fill_inputs(mem)
    return mem, prog


def descriptor(base: int, *, extension: bytes | None, mip_count: int = 2,
               wu: int = 1, wv: int = 1, fmt: int = 0,
               mip_stride: int = 0, flags: int = 0) -> bytes:
    return tm.make_descriptor(base, 8, 8, 32, filt=0, wu=wu, wv=wv,
                              fmt=fmt, mip_count=mip_count,
                              mip_stride=mip_stride, flags=flags,
                              extension=extension)


def write_desc(mem: bytearray, raw: bytes) -> None:
    mem[DESC_PA:DESC_PA + len(raw)] = raw


def expected_outputs(mem: bytearray, raw_desc: bytes, *,
                     tex_mmu: bool = True, enable: bool = True):
    ok, reason, desc = tm.parse_descriptor(raw_desc, tex_mmu=tex_mmu,
                                           enable=enable)
    if not ok:
        raise ValueError(f"descriptor invalid: {reason}")
    tlb = tm.TexMmu(mem) if desc["translate"] else None
    out = bytearray(OUT_SIZE)
    for lane in range(32):
        u, v = struct.unpack_from("<II", mem, UV_ADDR + lane * 8)
        x, y = struct.unpack_from("<ii", mem, XY_ADDR + lane * 8)
        lod = struct.unpack_from("<I", mem, LOD_ADDR + lane * 8)[0]
        for base_out, op, kw in (
                (0x000, "tex", {}),
                (0x200, "txl", {"lod_bits": lod}),
                (0x400, "tld", {"x": x, "y": y})):
            words = tm.sample_words(mem, tlb, desc, u, v, op=op, **kw)
            struct.pack_into("<IIII", out, base_out + lane * 16, *words)
    return bytes(out)


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def launch(self, expected_fault: bool = False) -> None:
        if expected_fault:
            self.lines.append(f"LA 0 1 32 0x{CONST_RTL:x} 0")
            self.lines.append("X 0x08 0x4 0x4 400000")
        else:
            self.lines.append(f"L 0 1 32 0x{CONST_RTL:x} 0")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def read_window(self, tag: str) -> None:
        for name, addr in (("cap", CAP_ADDR), ("ctl", CTL_ADDR),
                           ("reqs", REQS_ADDR), ("mapped", MAPPED_ADDR),
                           ("hits", HITS_ADDR), ("walks", WALKS_ADDR),
                           ("faults", FAULTS_ADDR), ("rejects", REJECTS_ADDR),
                           ("flushes", FLUSHES_ADDR),
                           ("last_info", LAST_INFO_ADDR),
                           ("last_lo", LAST_ADDR_LO),
                           ("last_hi", LAST_ADDR_HI),
                           ("last_tags", LAST_TAGS_ADDR)):
            self.read(f"{tag}_{name}", addr)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def run_script(sim: str, image: bytes, sc: Script, tag: str, out_dir: str,
               max_cycles: int):
    os.makedirs(out_dir, exist_ok=True)
    img_path = os.path.join(out_dir, f"texmmu_{tag}.img")
    script_path = os.path.join(out_dir, f"texmmu_{tag}.script")
    Path(img_path).write_bytes(image)
    Path(script_path).write_text(sc.text(), encoding="utf-8")
    cmd = [sim, "--image", img_path, "--script", script_path,
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode} ({tag})")
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(sc.reads):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(sc.reads)} RG reads, got {len(vals)} ({tag})")
    return dict(zip([n for n, _a in sc.reads], vals)), out


def last_info(regs: dict, tag: str) -> dict:
    info = regs[f"{tag}_last_info"]
    tags = regs[f"{tag}_last_tags"]
    va = regs[f"{tag}_last_lo"] | (regs[f"{tag}_last_hi"] << 32)
    return {
        "code": info & 0xFF,
        "valid": (info >> 8) & 1,
        "kind": (info >> 9) & 3,
        "lane": (info >> 11) & 0x3F,
        "va": va,
        "asid": tags & 0x1FF,
        "vmid": (tags >> 9) & 0xFF,
        "cu": (tags >> 17) & 0xFF,
    }


def check_mapped_window(regs: dict, tag: str) -> None:
    check(f"{tag} window CAP/CTL",
          regs[f"{tag}_cap"] == CAP_VALUE and
          (regs[f"{tag}_ctl"] & 1) == 1,
          f"cap=0x{regs[f'{tag}_cap']:x} ctl=0x{regs[f'{tag}_ctl']:x}")
    reqs = regs[f"{tag}_reqs"]
    mapped = regs[f"{tag}_mapped"]
    hits = regs[f"{tag}_hits"]
    walks = regs[f"{tag}_walks"]
    check(f"{tag} mapped==requests and hits+walks==requests",
          reqs > 0 and mapped == reqs and hits + walks == reqs and
          walks >= 1 and hits >= 1,
          f"req={reqs} mapped={mapped} hits={hits} walks={walks}")


def parse_fault_code(out: str) -> int:
    m = re.search(r"fault: code=(\d+)", out)
    return int(m.group(1)) if m else -1


def run_physical(sim: str, out_dir: str) -> None:
    mem, _prog = base_image()
    fill_ladder(mem, PHYS_TEX, 0, 0x11)
    raw = descriptor(PHYS_TEX, extension=None, fmt=0)
    write_desc(mem, raw)
    want = expected_outputs(mem, raw, tex_mmu=True)
    out_path = os.path.join(out_dir, "texmmu_phys.bin")
    sc = Script()
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_path)
    sc.read_window("w")
    regs, _ = run_script(sim, mem, sc, "phys", out_dir, 400000)
    got = Path(out_path).read_bytes()
    check("physical mode0 TEX/TLD/TXL 0x600 bytes exact vs model",
          got == want, f"{len(got)} bytes")
    check("physical mode0 issues no translations",
          regs["w_reqs"] == 0 and regs["w_mapped"] == 0 and
          regs["w_faults"] == 0 and regs["w_rejects"] == 0 and
          (regs["w_ctl"] & 1) == 1,
          f"req={regs['w_reqs']} mapped={regs['w_mapped']}")


def setup_tex_mmu(root_pa: int, root: int = ROOT_A_PA,
                  asid: int = 0x2A, vmid: int = 0x17):
    mem, _prog = base_image()
    fill_ladder(mem, TEX_A_PA, 0x40, 0x21)
    fill_ladder(mem, TEX_B_PA, 0x40, 0x63)
    fill_ladder(mem, TEX_C_PA, 0x40, 0x97)
    tables = tm.PageTables(mem, root, root + 0x1000)
    tables.map(VA_PAGE, TEX_A_PA, r=True, w=False, x=False, accessed=True)
    ext = tm.pack_extension(root, asid=asid, vmid=vmid, mode=1)
    raw = descriptor(VA_BASE, extension=ext)
    write_desc(mem, raw)
    return mem, tables, raw, ext


def run_mapped(sim: str, out_dir: str) -> None:
    mem, tables, raw, ext = setup_tex_mmu(ROOT_A_PA)
    want = expected_outputs(mem, raw, tex_mmu=True)
    out_path = os.path.join(out_dir, "texmmu_mapped.bin")
    sc = Script()
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_path)
    sc.read_window("w")
    regs, _ = run_script(sim, mem, sc, "mapped", out_dir, 400000)
    got = Path(out_path).read_bytes()
    check("mapped Sv39 TEX/TLD/TXL 0x600 bytes exact vs model",
          got == want, f"{len(got)} bytes")
    check_mapped_window(regs, "w")
    check("mapped window no faults/rejects",
          regs["w_faults"] == 0 and regs["w_rejects"] == 0,
          f"faults={regs['w_faults']} rejects={regs['w_rejects']}")


def run_root_isolation(sim: str, out_dir: str) -> None:
    mem, tables_res, raw, ext_a = setup_tex_mmu(ROOT_A_PA)
    # Second root at ROOT_A_PA + 0x1000 maps the same VA to texture page B,
    # with the same ASID/VMID tags as the first descriptor.
    root_b = ROOT_A_PA + 0x3000
    tables_b = tm.PageTables(mem, root_b, ALLOC_PA + 0x3000)
    tables_b.map(VA_PAGE, TEX_B_PA, r=True, w=False, x=False, accessed=True)
    ext_b = tm.pack_extension(root_b, asid=0x2A, vmid=0x17, mode=1)
    raw_b = descriptor(VA_BASE, extension=ext_b)
    want_a = expected_outputs(mem, raw, tex_mmu=True)
    want_b = expected_outputs(mem, raw_b, tex_mmu=True)
    out_a = os.path.join(out_dir, "texmmu_root_a.bin")
    out_b = os.path.join(out_dir, "texmmu_root_b.bin")
    sc = Script()
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_a)
    sc.read_window("a")
    # Host coherent descriptor-extension update (mode 1 root B), no flush.
    sc.s(DESC_EXT_PA + 0, struct.unpack_from("<I", ext_b, 0)[0])
    sc.s(DESC_EXT_PA + 4, struct.unpack_from("<I", ext_b, 4)[0])
    sc.s(DESC_EXT_PA + 8, struct.unpack_from("<I", ext_b, 8)[0])
    sc.s(DESC_EXT_PA + 12, struct.unpack_from("<I", ext_b, 12)[0])
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_b)
    sc.read_window("b")
    regs, _ = run_script(sim, mem, sc, "root", out_dir, 800000)
    got_a = Path(out_a).read_bytes()
    got_b = Path(out_b).read_bytes()
    check("root A output exact vs model", got_a == want_a)
    check("root B output exact vs model (same VA/ASID/VMID, different root)",
          got_b == want_b and got_b != got_a)
    check("root change misses root-tagged TLB without flush",
          regs["b_walks"] > regs["a_walks"] and
          regs["b_mapped"] == regs["b_reqs"],
          f"walks {regs['a_walks']}->{regs['b_walks']} "
          f"reqs={regs['b_reqs']} mapped={regs['b_mapped']}")


def run_vmid_isolation(sim: str, out_dir: str) -> None:
    mem, tables, raw, ext_a = setup_tex_mmu(ROOT_A_PA)
    image0 = bytes(mem)
    want_a = expected_outputs(mem, raw, tex_mmu=True)
    out_a = os.path.join(out_dir, "texmmu_vmid_a.bin")
    out_b = os.path.join(out_dir, "texmmu_vmid_b.bin")
    sc = Script()
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_a)
    sc.read_window("a")
    # Change the leaf mapping and use the same root/ASID with a new VMID,
    # without flushing the MMU or texture cache.
    write_leaf(sc, mem, tables, VA_PAGE, TEX_B_PA, r=True, accessed=True)
    ext_b = tm.pack_extension(ROOT_A_PA, asid=0x2A, vmid=0x55, mode=1)
    for off in range(0, 16, 4):
        sc.s(DESC_EXT_PA + off, struct.unpack_from("<I", ext_b, off)[0])
    raw_b = descriptor(VA_BASE, extension=ext_b)
    want_b = expected_outputs(mem, raw_b, tex_mmu=True)
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_b)
    sc.read_window("b")
    regs, _ = run_script(sim, image0, sc, "vmid", out_dir, 800000)
    got_a = Path(out_a).read_bytes()
    got_b = Path(out_b).read_bytes()
    check("VMID A output exact vs model", got_a == want_a)
    check("VMID B output exact vs model (same VA/root/ASID, new VMID/leaf)",
          got_b == want_b and got_b != got_a)
    check("VMID change misses tagged TLB/PWC without flush",
          regs["b_walks"] > regs["a_walks"] and
          regs["b_mapped"] == regs["b_reqs"] and
          regs["b_faults"] == 0 and regs["b_rejects"] == 0,
          f"walks {regs['a_walks']}->{regs['b_walks']} "
          f"reqs={regs['b_reqs']} mapped={regs['b_mapped']}")


def pte_words(pa: int, **flags) -> tuple[int, int]:
    v = tm.pte_leaf(pa, **flags)
    return v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF


def write_leaf(sc: Script, mem: bytearray, tables, va: int, pa: int, **flags):
    leaf = tables.leaves[va]
    lo, hi = pte_words(pa, **flags)
    sc.s(leaf, lo)
    sc.s(leaf + 4, hi)
    struct.pack_into("<Q", mem, leaf, tm.pte_leaf(pa, **flags))


def run_remap(sim: str, out_dir: str) -> None:
    mem, tables, raw, ext = setup_tex_mmu(ROOT_A_PA)
    # The simulator starts from the pre-remap image; the script's coherent
    # host stores then patch the leaf PTE for the second launch.
    image0 = bytes(mem)
    want_a = expected_outputs(mem, raw, tex_mmu=True)
    out_a = os.path.join(out_dir, "texmmu_remap_a.bin")
    out_c = os.path.join(out_dir, "texmmu_remap_c.bin")
    sc = Script()
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_a)
    sc.read_window("a")
    write_leaf(sc, mem, tables, VA_PAGE, TEX_C_PA, r=True, accessed=True)
    # Also update the model memory (host coherent write already updated).
    sc.w(MMU_FLUSH, 1)
    sc.w(CTL_ADDR, 0x3)  # keep enable, clear last-fault valid
    want_c = expected_outputs(mem, raw, tex_mmu=True)
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_c)
    sc.read_window("c")
    regs, _ = run_script(sim, image0, sc, "remap", out_dir, 800000)
    got_a = Path(out_a).read_bytes()
    got_c = Path(out_c).read_bytes()
    check("pre-remap output exact vs model", got_a == want_a)
    check("remapped output exact vs model (new leaf PA)", got_c == want_c and
          got_c != got_a)
    check("remap flush and refill evidence",
          regs["c_flushes"] > regs["a_flushes"] and
          regs["c_walks"] > regs["a_walks"] and
          regs["c_mapped"] == regs["c_reqs"] and
          regs["c_faults"] == 0 and regs["c_rejects"] == 0,
          f"flushes {regs['a_flushes']}->{regs['c_flushes']} "
          f"walks {regs['a_walks']}->{regs['c_walks']}")


def run_unmapped_recovery(sim: str, out_dir: str) -> None:
    mem, tables, raw, ext = setup_tex_mmu(ROOT_A_PA)
    # Make the leaf valid=0 (retain leaf address) and flush stale translations.
    leaf = tables.leaves[VA_PAGE]
    tables.unmap(VA_PAGE)
    # The simulator starts with the unmapped leaf; the script's coherent host
    # stores restore it for the recovery launch.
    image0 = bytes(mem)
    ok, _r, desc = tm.parse_descriptor(raw, tex_mmu=True)
    u0, v0 = struct.unpack_from("<II", mem, UV_ADDR)
    fault_va = tm.texel_byte_addr(desc, u0, v0, op="tex")
    out_rec = os.path.join(out_dir, "texmmu_recover.bin")
    sc = Script()
    sc.w(MMU_FLUSH, 1)
    sc.launch(expected_fault=True)
    sc.read("status_f", STATUS)
    sc.read("mmu_fault", MMU_FAULT)
    sc.read("cu_fault", CU_FAULT)
    sc.read_window("f")
    # Clear sticky last-fault valid while keeping enable=1.
    sc.w(CTL_ADDR, 0x3)
    sc.read("last_info_clr", LAST_INFO_ADDR)
    # Map the leaf again, flush, and recover.
    write_leaf(sc, mem, tables, VA_PAGE, TEX_A_PA, r=True, accessed=True)
    # Fix leaf address after unmap (unmap recreated same table leaf addr).
    # write_leaf used updated leaf map. For model call patch too.
    sc.w(MMU_FLUSH, 1)
    want = expected_outputs(mem, raw, tex_mmu=True)
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_rec)
    sc.read_window("r")
    sc.lines.append("E")
    regs, out = run_script(sim, image0, sc, "unmapped", out_dir, 800000)
    f = last_info(regs, "f")
    check("unmapped launch faults ISA code 3",
          (regs["status_f"] & 0x4) != 0 and
          ((regs["mmu_fault"] >> 24) & 0xFF) == 3,
          f"status=0x{regs['status_f']:x} fault=0x{regs['mmu_fault']:x}")
    check("unmapped fault attribution (code=2 invalid PTE, kind=0, "
          "exact tap VA, ASID/VMID/CU/lane)",
          f["valid"] == 1 and f["code"] == 2 and f["kind"] == 0 and
          f["lane"] == 0 and f["va"] == fault_va and
          f["asid"] == 0x2A and f["vmid"] == 0x17 and f["cu"] == 0,
          f"info=0x{regs['f_last_info']:x} va=0x{f['va']:x} "
          f"want=0x{fault_va:x} tags=0x{regs['f_last_tags']:x}")
    check("unmapped window faults/rejects/requests",
          regs["f_faults"] == 1 and regs["f_rejects"] == 0 and
          regs["f_reqs"] >= 1 and regs["f_mapped"] == 0,
          f"req={regs['f_reqs']} mapped={regs['f_mapped']} "
          f"faults={regs['f_faults']}")
    check("CTL bit1 clears sticky fault valid",
          (regs["last_info_clr"] & 0x100) == 0,
          f"info=0x{regs['last_info_clr']:x}")
    got = Path(out_rec).read_bytes()
    check("recovery output after mapping leaf + flush exact vs model",
          got == want, f"{len(got)} bytes")
    check("recovery translation evidence",
          regs["r_faults"] == 1 and regs["r_rejects"] == 0 and
          regs["r_mapped"] + regs["r_faults"] == regs["r_reqs"] and
          regs["r_hits"] + regs["r_walks"] == regs["r_reqs"] and
          regs["r_walks"] > regs["f_walks"],
          f"req={regs['r_reqs']} mapped={regs['r_mapped']} "
          f"hits={regs['r_hits']} walks={regs['r_walks']}")


def run_rejects(sim: str, out_dir: str) -> None:
    mem, tables, valid_raw, ext = setup_tex_mmu(ROOT_A_PA)
    base = VAL_BASE = VA_BASE
    cases: list[tuple[str, bytes, bool]] = []

    def desc_with_ext(e: bytes, **kw) -> bytes:
        return descriptor(VA_BASE, extension=e, **kw)

    # mode 2/3
    e_mode2 = bytearray(tm.pack_extension(ROOT_A_PA, 0x2A, 0x17, mode=1))
    struct.pack_into("<I", e_mode2, 4,
                     (0x2A | (0x17 << 9) | (2 << 17)) & 0xFFFFFFFF)
    cases.append(("mode2", desc_with_ext(bytes(e_mode2)), False))
    # bad magic
    e_badmagic = bytearray(tm.pack_extension(ROOT_A_PA, 0x2A, 0x17, 1))
    struct.pack_into("<I", e_badmagic, 8, 0x12345678)
    cases.append(("magic", desc_with_ext(bytes(e_badmagic)), False))
    # reserved bit in ext1
    e_rsvd = bytearray(tm.pack_extension(ROOT_A_PA, 0x2A, 0x17, 1))
    w1 = struct.unpack_from("<I", e_rsvd, 4)[0] | (1 << 19)
    struct.pack_into("<I", e_rsvd, 4, w1)
    cases.append(("reserved", desc_with_ext(bytes(e_rsvd)), False))
    # compressed format under translation
    cases.append(("compressed", desc_with_ext(ext, fmt=4), False))
    # noncanonical guest VA base (bits 63:39 not sign extension of bit 38)
    nc_base = 0x0000008000400040
    ok_nc = False
    try:
        ok_tmp, _r, _d = tm.parse_descriptor(
            desc_with_ext(ext, mip_count=2), tex_mmu=True)
        # Descriptor validation accepts the base; translation faults noncanonical.
        ok_nc = ok_tmp
    except Exception:
        pass
    assert ok_nc
    cases.append(("noncanonical", descriptor(nc_base, extension=ext), True))
    # CTL disabled rejects a valid translated descriptor; re-enable afterwards.
    cases.append(("disabled", valid_raw, False))

    out_dummy = os.path.join(out_dir, "texmmu_reject_dummy.bin")
    sc = Script()
    expected = []
    for idx, (name, raw, canonical_fault) in enumerate(cases):
        if name == "disabled":
            sc.w(CTL_ADDR, 0)
        write_desc_bytes(sc, raw)
        sc.launch(expected_fault=True)
        tag = f"c{idx}"
        sc.read(f"{tag}_status", STATUS)
        sc.read(f"{tag}_mmu_fault", MMU_FAULT)
        sc.read_window(tag)
        expected.append((name, canonical_fault, raw, tag))
        # Clear sticky last-fault valid and re-enable before the next case.
        sc.w(CTL_ADDR, 0x3)
    # re-enable and prove recovery with the valid descriptor
    sc.w(CTL_ADDR, 0x3)
    # restore valid descriptor extension, leave leaf mapped (never unmapped)
    write_desc_bytes(sc, valid_raw, full=False)
    sc.launch()
    sc.dump(OUT_TEX, OUT_SIZE, out_dummy)
    want = expected_outputs(mem, valid_raw, tex_mmu=True)
    sc.read_window("rec")
    sc.lines.append("E")
    regs, _out = run_script(sim, mem, sc, "rejects", out_dir, 1200000)
    want_rejects = 1
    hits = 0
    for name, canonical_fault, raw, tag in expected:
        f = last_info(regs, tag)
        if canonical_fault:
            check(f"reject {name}: ISA code 3 + detailed noncanonical code 1",
                  ((regs[f"{tag}_mmu_fault"] >> 24) & 0xFF) == 3 and
                  f["valid"] == 1 and f["code"] == 1 and f["kind"] == 0 and
                  f["asid"] == 0x2A and f["vmid"] == 0x17 and
                  f["va"] != 0,
                  f"info=0x{regs[f'{tag}_last_info']:x} "
                  f"mmu=0x{regs[f'{tag}_mmu_fault']:x}")
            check(f"reject {name}: no descriptor reject count",
                  regs[f"{tag}_rejects"] == hits,
                  f"rejects={regs[f'{tag}_rejects']}")
        else:
            want_rejects = hits + 1
            base_field = struct.unpack_from("<Q", raw, 0)[0]
            check(f"reject {name}: ISA code 1 + descriptor reject evidence",
                  ((regs[f"{tag}_mmu_fault"] >> 24) & 0xFF) == 1 and
                  f["valid"] == 1 and f["code"] == 1 and f["kind"] == 1 and
                  f["va"] == base_field and f["asid"] == 0x2A and
                  f["vmid"] == 0x17,
                  f"info=0x{regs[f'{tag}_last_info']:x} "
                  f"va=0x{f['va']:x} want=0x{base_field:x}")
            check(f"reject {name}: reject counter increments",
                  regs[f"{tag}_rejects"] == want_rejects,
                  f"rejects={regs[f'{tag}_rejects']} want={want_rejects}")
            hits = want_rejects
    # After re-enable, valid translated descriptor recovers.
    got = Path(out_dummy).read_bytes()
    check("reject recovery after re-enable: output exact", got == want)
    check("reject recovery window: 1 canonical fault, 5 rejects, "
          "mapped+faults == requests",
          regs["rec_faults"] == 1 and regs["rec_rejects"] == 5 and
          regs["rec_mapped"] > 0 and
          regs["rec_mapped"] + regs["rec_faults"] == regs["rec_reqs"],
          f"req={regs['rec_reqs']} mapped={regs['rec_mapped']} "
          f"faults={regs['rec_faults']} rejects={regs['rec_rejects']}")


def write_desc_bytes(sc: Script, raw: bytes, full: bool = True) -> None:
    # Descriptor fetch uses the constant-bank physical address; update the
    # fields that differ via coherent host stores.  Base is used by the model
    # relative to raw; here every case shares base fields except base, fmt.
    # We write the full 64-byte record in 4-byte words.
    start = 0 if full else 48
    end = 64 if full else 64
    for off in range(start, end, 4):
        val = struct.unpack_from("<I", raw, off)[0]
        sc.s(DESC_PA + off, val)


def run_window_default(sim: str, out_dir: str) -> None:
    mem, _prog = base_image()
    sc = Script()
    for i, addr in enumerate(WINDOW):
        sc.read(f"w{i}", addr)
    # Writes to the whole window must be ignored and still read zero.
    for addr in WINDOW:
        sc.w(addr, 0xFFFFFFFF)
    for i, addr in enumerate(WINDOW):
        sc.read(f"x{i}", addr)
    sc.lines.append("E")
    regs, _ = run_script(sim, mem, sc, "window", out_dir, 1000)
    check("default TEX_MMU window reads zero",
          all(regs[f"w{i}"] == 0 for i in range(len(WINDOW))),
          " ".join(f"{regs[f'w{i}']:x}" for i in range(len(WINDOW))))
    check("default TEX_MMU window ignores writes",
          all(regs[f"x{i}"] == 0 for i in range(len(WINDOW))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_texmmu/aurora_sim"))
    ap.add_argument("--mode", choices=("rtl", "window"), default="rtl")
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(
        ROOT, "build/texmmu_sim"))
    ap.add_argument("--max-cycles", default=int(400000))
    args = ap.parse_args()
    if not os.path.isfile(args.sim):
        if args.skip_if_missing:
            return 77
        raise SystemExit(f"FAIL simulator not found: {args.sim}")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode == "window":
        run_window_default(args.sim, args.out_dir)
        return 0
    run_physical(args.sim, args.out_dir)
    run_mapped(args.sim, args.out_dir)
    run_root_isolation(args.sim, args.out_dir)
    run_vmid_isolation(args.sim, args.out_dir)
    run_remap(args.sim, args.out_dir)
    run_unmapped_recovery(args.sim, args.out_dir)
    run_rejects(args.sim, args.out_dir)
    print("PASS texmmu full-RTL differential")
    return 0


if __name__ == "__main__":
    sys.exit(main())
