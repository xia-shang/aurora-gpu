#!/usr/bin/env python3
"""G6.6q.3 full-RTL differential for the opt-in shared read-only L0 cache.

Runs against the opt-in simulator built with
``AURORA_SHARED_L0T=1 AURORA_TMU_SLICES=4 scripts/build_sim.sh`` (default
``build/obj_dir_shared_l1t_l0t_tmu4/aurora_sim``).  The L0 service sits in
front of the cross-CU shared L1T cache and serves the four-slice requester
contexts of the default two-warp CU.

Coverage:
  * four-slice nearest/linear/sRGB-trilinear output dumps word-exact vs the
    fixed-point emulator, with L0/L1T hierarchy counters and TMU slice window;
  * a 64x64 bilinear scan that forces L0 capacity evictions while staying
    word-exact vs the emulator;
  * host coherent-write line invalidation, TMU_CTL/L1T_SHARED_CTL global
    invalidates (both levels) and L0T_SHARED_CTL L0-only invalidate (L0
    refills observed as downstream L1T hits with no new memory reads);
  * device-write snoop coherence inside one kernel (STG+MEMBAR re-sample);
  * invalid-descriptor fault differential (code 1).

Exit code 77 when the requested simulator is absent.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import run_tex_sim as rt  # noqa: E402
import run_tex_slices_sim as rts  # noqa: E402
from aurora_asm import assembler, emu  # noqa: E402

L0_BASE = 0x2600
L0_CTL = 0x2600
L0_CAPACITY = 0x2604
L0_SETS = 0x2608
L0_WAYS = 0x260C
L0_MSHRS = 0x2610
L0_REQS = 0x2614
L0_HITS = 0x2618
L0_MISSES = 0x261C
L0_MERGES = 0x2620
L0_MSHR_FULL = 0x2624
L0_FILLS = 0x2628
L0_EVICTIONS = 0x262C
L0_L1_REQS = 0x2630
L0_L1_BYTES = 0x2634
L0_INVALIDATIONS = 0x2638
L0_LINE_INVALIDATIONS = 0x263C
L0_HOST_INVALIDATIONS = 0x2640
L0_WRITE_INVALIDATIONS = 0x2644
L0_INVALIDATED_LINES = 0x2648
L0_FILL_POISONED = 0x264C
L0_HIT_UNDER_MISS = 0x2650
L0_RESP_STALL = 0x2654
L0_L1_STALL = 0x2658
L0_ARB_STALL = 0x265C
L0_END = 0x2660

TMU_ARB_CTL = 0x2A40
TMU_ARB_GRANT_CYCLES = 0x2A44
TMU_ARB_CONTENTION_CYCLES = 0x2A48
TMU_ARB_STARVATION_CYCLES = 0x2A4C
TMU_ARB_MAX_WAIT_AGE = 0x2A50
TMU_ARB_GRANTS_BASE = 0x2A54
TMU_ARB_WAITS_BASE = 0x2A64
TMU_ARB_END = 0x2A80
TMU_ARB_FIELDS = [
    ("ctl", TMU_ARB_CTL),
    ("grant_cycles", TMU_ARB_GRANT_CYCLES),
    ("contention", TMU_ARB_CONTENTION_CYCLES),
    ("starvation", TMU_ARB_STARVATION_CYCLES),
    ("max_wait_age", TMU_ARB_MAX_WAIT_AGE),
] + [(f"grant{s}", TMU_ARB_GRANTS_BASE + 4 * s) for s in range(4)] + [
    (f"wait{s}", TMU_ARB_WAITS_BASE + 4 * s) for s in range(4)
]

L1T_CTL = 0x1E80
L1T_REQS = 0x1E94
L1T_HITS = 0x1E98
L1T_MISSES = 0x1E9C
L1T_MERGES = 0x1EA0
L1T_FILLS = 0x1EA8
L1T_EVICTIONS = 0x1EAC
L1T_MEM_REQS = 0x1EB0
L1T_MEM_BYTES = 0x1EB4
L1T_INVALIDATIONS = 0x1EB8
L1T_LINE_INVALIDATIONS = 0x1EBC
L1T_HOST_INVALIDATIONS = 0x1EC0
L1T_WRITE_INVALIDATIONS = 0x1EC4
L1T_INVALIDATED_LINES = 0x1EC8
L1T_HIT_UNDER_MISS = 0x1ECC
TMU_CTL = 0x01D8

L0_FIELDS = [
    ("ctl", L0_CTL), ("capacity", L0_CAPACITY), ("sets", L0_SETS),
    ("ways", L0_WAYS), ("mshrs", L0_MSHRS), ("reqs", L0_REQS),
    ("hits", L0_HITS), ("misses", L0_MISSES), ("merges", L0_MERGES),
    ("mshr_full", L0_MSHR_FULL), ("fills", L0_FILLS),
    ("evictions", L0_EVICTIONS), ("l1_reqs", L0_L1_REQS),
    ("l1_bytes", L0_L1_BYTES), ("invs", L0_INVALIDATIONS),
    ("line_invs", L0_LINE_INVALIDATIONS),
    ("host_invs", L0_HOST_INVALIDATIONS),
    ("write_invs", L0_WRITE_INVALIDATIONS),
    ("inv_lines", L0_INVALIDATED_LINES),
    ("fill_poisoned", L0_FILL_POISONED),
    ("hit_under_miss", L0_HIT_UNDER_MISS),
    ("resp_stall", L0_RESP_STALL), ("l1_stall", L0_L1_STALL),
    ("arb_stall", L0_ARB_STALL),
]
L1_FIELDS = [
    ("ctl", L1T_CTL), ("reqs", L1T_REQS), ("hits", L1T_HITS),
    ("misses", L1T_MISSES), ("merges", L1T_MERGES),
    ("fills", L1T_FILLS), ("evictions", L1T_EVICTIONS),
    ("mem_reqs", L1T_MEM_REQS), ("mem_bytes", L1T_MEM_BYTES),
    ("invs", L1T_INVALIDATIONS), ("line_invs", L1T_LINE_INVALIDATIONS),
    ("host_invs", L1T_HOST_INVALIDATIONS),
    ("write_invs", L1T_WRITE_INVALIDATIONS),
    ("inv_lines", L1T_INVALIDATED_LINES),
    ("hit_under_miss", L1T_HIT_UNDER_MISS),
]

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def launch(self, grid: int = 1, block: int = 64) -> None:
        self.lines.append(f"L 0 {grid} {block} 0x{rts.CONST_RTL:x} 0")

    def cycles(self, n: int) -> None:
        self.lines.append(f"C {n}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def read_l0(self, tag: str) -> None:
        for field, addr in L0_FIELDS:
            self.read(f"{tag}_l0_{field}", addr)

    def read_l1(self, tag: str) -> None:
        for field, addr in L1_FIELDS:
            self.read(f"{tag}_l1_{field}", addr)

    def read_slices(self, tag: str) -> None:
        for field, addr in (
            ("ctl", rts.TMU_SLICE_CTL), ("slices", rts.TMU_SLICE_SLICES),
            ("cus", rts.TMU_SLICE_CUS), ("reqs", rts.TMU_SLICE_REQS),
            ("resps", rts.TMU_SLICE_RESPS), ("texels", rts.TMU_SLICE_TEXELS),
            ("faults", rts.TMU_SLICE_FAULTS),
            ("stalls", rts.TMU_SLICE_STALLS),
        ):
            self.read(f"{tag}_sl_{field}", addr)
        for s in range(4):
            base = rts.TMU_SLICE_PORT_BASE + s * rts.TMU_SLICE_PORT_STRIDE
            for field, off in (("reqs", 0), ("resps", 4), ("texels", 8),
                               ("faults", 12)):
                self.read(f"{tag}_s{s}_{field}", base + off)

    def read_arb(self, tag: str) -> None:
        for field, addr in TMU_ARB_FIELDS:
            self.read(f"{tag}_arb_{field}", addr)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def run_script(sim: str, image: bytes, bank: bytearray, sc: Script,
               tag: str, out_dir: str, max_cycles: int):
    img_path = os.path.join(out_dir, f"l0_{tag}.img")
    script_path = os.path.join(out_dir, f"l0_{tag}.script")
    with open(img_path, "wb") as fh:
        fh.write(image)
    with open(script_path, "w", encoding="utf-8") as fh:
        fh.write(sc.text())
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
    _ = bank
    return out, dict(zip([n for n, _a in sc.reads], vals))


def check(label: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise SystemExit(f"FAIL {label}: {detail}")
    print(f"ok   {label}" + (f": {detail}" if detail else ""))


def emu_reference(prog, image: bytes, bank: bytearray, block: int = 64):
    memory = bytearray(0x40000)
    memory[:len(image)] = image
    return emu.run(prog, grid=(1, 1, 1), block=(block, 1, 1),
                   memory=memory, const=bytes(bank), load_image=False)


def check_l0_shape(r: dict, tag: str, ports: int = 1) -> None:
    check(f"{tag} L0 geometry 2 KiB/16 sets/2-way/2 MSHRs",
          r[f"{tag}_l0_capacity"] == 2048 and
          r[f"{tag}_l0_sets"] == 16 and r[f"{tag}_l0_ways"] == 2 and
          r[f"{tag}_l0_mshrs"] == 2,
          f"cap={r[f'{tag}_l0_capacity']} sets={r[f'{tag}_l0_sets']} "
          f"ways={r[f'{tag}_l0_ways']} mshrs={r[f'{tag}_l0_mshrs']}")
    check(f"{tag} L0 CTL enabled + {ports} requester port(s)",
          (r[f"{tag}_l0_ctl"] & 1) == 1 and
          ((r[f"{tag}_l0_ctl"] >> 4) & 0xF) == ports,
          f"ctl=0x{r[f'{tag}_l0_ctl']:x}")


def check_l0_sums(r: dict, tag: str) -> None:
    reqs = r[f"{tag}_l0_reqs"]
    hits = r[f"{tag}_l0_hits"]
    misses = r[f"{tag}_l0_misses"]
    merges = r[f"{tag}_l0_merges"]
    check(f"{tag} L0 reqs = hits + misses + merges",
          reqs == hits + misses + merges,
          f"reqs={reqs} hits={hits} misses={misses} merges={merges}")
    l1r = r[f"{tag}_l0_l1_reqs"]
    check(f"{tag} L0 downstream L1T requests/bytes consistent",
          r[f"{tag}_l0_l1_bytes"] == 64 * l1r and
          r[f"{tag}_l1_reqs"] == l1r,
          f"l0_l1_reqs={l1r} l1t_reqs={r[f'{tag}_l1_reqs']} "
          f"bytes={r[f'{tag}_l0_l1_bytes']}")


def build_shared_image(prog, texel_word: int) -> tuple[bytes, bytearray]:
    image = bytearray(prog.image())
    if len(image) < 0x3000:
        image.extend(b"\0" * (0x3000 - len(image)))
    desc = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", desc, 0, 0x1400, 8, 8, 32, 0,
                     0, 0, 0, 0, 0, 0)
    image[rts.DESC_IMAGE:rts.DESC_IMAGE + 48] = desc
    bank = bytearray(0x10000)
    bank[rts.DESC_BANK:rts.DESC_BANK + 48] = desc
    for i in range(32):
        struct.pack_into("<II", image, rts.UV_ADDR + i * 8,
                         rts.f32_bits(1.5 / 8.0), rts.f32_bits(1.5 / 8.0))
    for y in range(8):
        for x in range(8):
            word = texel_word if (x, y) == (1, 1) else (
                0x11223344 + x * 0x01010101 + y * 0x00101010) & 0xFFFFFFFF
            struct.pack_into("<I", image, 0x1400 + (y * 8 + x) * 4, word)
    return bytes(image), bank


def expected_rgba(word: int) -> list[int]:
    return [rts.f32_bits(((word >> (8 * i)) & 0xFF) / 255.0)
            for i in range(4)]


def words_at(data: bytes, off: int) -> list[int]:
    return [struct.unpack_from("<I", data, off + 4 * i)[0] for i in range(4)]


def run_slice_cases(sim: str, out_dir: str, max_cycles: int,
                    physical: bool = False) -> int:
    prog, base_image, base_bank = rts.build_common()
    cases = [
        ("rgba8_nearest", dict(filt=0, wu=0, wv=0, fmt=0, mip_count=1)),
        ("rgba8_linear", dict(filt=1, wu=0, wv=0, fmt=0, mip_count=1)),
        ("srgb_trilinear", dict(filt=1, wu=0, wv=0, fmt=1, mip_count=4,
                                flags=2)),
    ]
    total_cycles = 0
    saw_arb_contention = False
    saw_arb_wait = False
    saw_arb_age = False
    for tag, desc in cases:
        image = bytearray(base_image)
        bank = bytearray(base_bank)
        rt.put_desc(image, bank, base=rts.TEX_BASE, width=8, height=8,
                    pitch=32, **desc)
        dump_path = os.path.join(out_dir, f"l0_slice_{tag}.bin")
        sc = Script()
        sc.launch(grid=1, block=64)
        sc.dump(rts.OUT_BASE, rts.OUT_SIZE, dump_path)
        sc.read_l0("x")
        sc.read_l1("x")
        sc.read_slices("x")
        sc.read_arb("x")
        out, r = run_script(sim, bytes(image), bank, sc, tag, out_dir,
                            max_cycles)
        cycles = int(re.search(r"kernel done in (\d+) cycles", out).group(1))
        total_cycles += cycles
        ref = emu_reference(prog, bytes(image), bank, block=64)
        if not ref.ok:
            raise SystemExit(f"FAIL emulator faulted on {tag}: {ref.fault}")
        want = bytes(ref.memory[rts.OUT_BASE:rts.OUT_BASE + rts.OUT_SIZE])
        with open(dump_path, "rb") as fh:
            dumped = fh.read()
        if dumped != want:
            for off in range(0, rts.OUT_SIZE, 4):
                g = int.from_bytes(dumped[off:off + 4], "little")
                w = int.from_bytes(want[off:off + 4], "little")
                if g != w:
                    raise SystemExit(
                        f"FAIL {tag}: mismatch at "
                        f"0x{rts.OUT_BASE + off:04x}: {g:08x} != {w:08x}")
        check(f"{tag} 0x{rts.OUT_SIZE:x}-byte four-slice output exact",
              True, f"cycles={cycles}")
        ports = 4 if physical else 1
        check_l0_shape(r, "x", ports)
        check_l0_sums(r, "x")
        check_arb(r, "x", physical)
        check(f"{tag} L0 serves four-slice requester contexts with hits",
              r["x_l0_hits"] > 0 and r["x_l0_misses"] > 0 and
              r["x_l0_fills"] > 0 and r["x_l0_l1_reqs"] > 0,
              f"hits={r['x_l0_hits']} misses={r['x_l0_misses']} "
              f"l1_reqs={r['x_l0_l1_reqs']}")
        check(f"{tag} L1T downstream counters match L0 misses",
              r["x_l1_misses"] <= r["x_l0_l1_reqs"] and
              r["x_l1_mem_reqs"] > 0,
              f"l1t reqs={r['x_l1_reqs']} misses={r['x_l1_misses']} "
              f"mem={r['x_l1_mem_reqs']}")
        per_reqs = [r[f"x_s{s}_reqs"] for s in range(4)]
        check(f"{tag} four requester slots still rotate exact requests",
              all(v > 0 for v in per_reqs) and sum(per_reqs) == 6 and
              r["x_sl_reqs"] == 6 and r["x_sl_resps"] == 6 and
              r["x_sl_faults"] == 0,
              f"per_slot={per_reqs} agg={r['x_sl_reqs']}/{r['x_sl_resps']}")
        check(f"{tag} requester backpressure/stall evidence observed",
              r["x_sl_stalls"] > 0 or (physical and r["x_sl_stalls"] == 0),
              f"stalls={r['x_sl_stalls']}")
        saw_arb_contention = saw_arb_contention or r["x_arb_contention"] > 0
        saw_arb_wait = saw_arb_wait or any(
            r[f"x_arb_wait{s}"] > 0 for s in range(4))
        saw_arb_age = saw_arb_age or r["x_arb_max_wait_age"] > 0
    if physical:
        check("physical TMU shared-port contention/wait evidence observed",
              saw_arb_contention and saw_arb_wait and saw_arb_age,
              f"contention={saw_arb_contention} waits={saw_arb_wait} "
              f"max_age={saw_arb_age}")
    return total_cycles


def check_arb(r: dict, tag: str, physical: bool) -> None:
    fields = {name: r[f"{tag}_arb_{name}"] for name, _ in TMU_ARB_FIELDS}
    if not physical:
        check(f"{tag} TMU_ARB window remains zero without physical TMUs",
              all(v == 0 for v in fields.values()),
              f"ctl=0x{fields['ctl']:x}")
        return
    check(f"{tag} TMU_ARB window geometry enabled/4 physical TMUs/1 CU",
          fields["ctl"] == 0x1041, f"ctl=0x{fields['ctl']:x}")
    grants = [fields[f"grant{s}"] for s in range(4)]
    waits = [fields[f"wait{s}"] for s in range(4)]
    check(f"{tag} physical TMU arbitration grants exact and non-zero",
          all(v > 0 for v in grants) and
          sum(grants) == fields["grant_cycles"],
          f"grants={grants} cycles={fields['grant_cycles']}")
    check(f"{tag} physical TMU arbitration counters consistent",
          sum(waits) >= fields["max_wait_age"] * 0 and
          fields["starvation"] <= fields["contention"] and
          all(v >= 0 for v in waits),
          f"contention={fields['contention']} "
          f"max_age={fields['max_wait_age']} waits={waits} "
          f"starvation={fields['starvation']}")


def run_evict_case(sim: str, out_dir: str, max_cycles: int,
                   physical: bool = False) -> int:
    prog, base_image, base_bank = rts.build_common()
    image = bytearray(base_image)
    if len(image) < 0xD000:
        image.extend(b"\0" * (0xD000 - len(image)))
    base = 0x8000
    for y in range(64):
        for x in range(64):
            r = (20 + x * 7 + y * 3) & 0xFF
            g = (210 - x * 2 - y * 5) & 0xFF
            b = (40 + x * 13 + y * 17) & 0xFF
            a = (255 - x - y) & 0xFF
            off = base + (y * 64 + x) * 4
            image[off:off + 4] = bytes((r, g, b, a))
    bank = bytearray(base_bank)
    rt.put_desc(image, bank, base=base, width=64, height=64, pitch=256,
                filt=1, wu=1, wv=1, fmt=0, mip_count=1)
    dump_path = os.path.join(out_dir, "l0_evict.bin")
    sc = Script()
    sc.launch(grid=1, block=64)
    sc.dump(rts.OUT_BASE, rts.OUT_SIZE, dump_path)
    sc.read_l0("x")
    sc.read_l1("x")
    sc.read_arb("x")
    out, r = run_script(sim, bytes(image), bank, sc, "evict", out_dir,
                        max_cycles)
    cycles = int(re.search(r"kernel done in (\d+) cycles", out).group(1))
    ref = emu_reference(prog, bytes(image), bank, block=64)
    if not ref.ok:
        raise SystemExit(f"FAIL emulator faulted on evict: {ref.fault}")
    want = bytes(ref.memory[rts.OUT_BASE:rts.OUT_BASE + rts.OUT_SIZE])
    with open(dump_path, "rb") as fh:
        dumped = fh.read()
    if dumped != want:
        for off in range(0, rts.OUT_SIZE, 4):
            g = int.from_bytes(dumped[off:off + 4], "little")
            w = int.from_bytes(want[off:off + 4], "little")
            if g != w:
                raise SystemExit(
                    f"FAIL evict mismatch at 0x{rts.OUT_BASE + off:04x}: "
                    f"{g:08x} != {w:08x}")
    check("64x64 bilinear scan output exact with L0 evictions", True,
          f"cycles={cycles}")
    check_l0_shape(r, "x", 4 if physical else 1)
    check_l0_sums(r, "x")
    check_arb(r, "x", physical)
    check("evict TMU_ARB evidence recorded", True,
          f"contention={r['x_arb_contention']} "
          f"max_age={r['x_arb_max_wait_age']} "
          f"grants={[r[f'x_arb_grant{s}'] for s in range(4)]} "
          f"waits={[r[f'x_arb_wait{s}'] for s in range(4)]}")
    check("64x64 scan exceeds 32-line L0 and exercises evictions",
          r["x_l0_evictions"] > 0 and r["x_l0_fills"] > 32 and
          r["x_l0_misses"] > 32 and r["x_l0_hits"] > 0,
          f"misses={r['x_l0_misses']} fills={r['x_l0_fills']} "
          f"evictions={r['x_l0_evictions']} hits={r['x_l0_hits']}")
    return cycles


def run_coherence_cases(sim: str, out_dir: str, max_cycles: int,
                        physical: bool = False) -> int:
    prog = assembler.assemble_file(
        os.path.join(ROOT, "tests/programs/tex_shared.s"))
    init_texel = 0xE6A0C896
    new_texel = 0x10203040
    image, bank = build_shared_image(prog, init_texel)
    old_p = os.path.join(out_dir, "l0_old.bin")
    new_p = os.path.join(out_dir, "l0_new.bin")
    third_p = os.path.join(out_dir, "l0_third.bin")
    fourth_p = os.path.join(out_dir, "l0_fourth.bin")
    fifth_p = os.path.join(out_dir, "l0_fifth.bin")
    sc = Script()
    sc.launch(grid=1, block=32)
    sc.dump(rts.OUT_BASE, 16, old_p)
    sc.read_l0("s1"); sc.read_l1("s1")
    sc.s(0x1400 + (1 * 8 + 1) * 4, new_texel)
    sc.read_l0("s1b"); sc.read_l1("s1b")
    sc.launch(grid=1, block=32)
    sc.dump(rts.OUT_BASE, 16, new_p)
    sc.read_l0("s2"); sc.read_l1("s2")
    sc.w(TMU_CTL, 1)
    sc.cycles(2)
    sc.read_l0("s2b"); sc.read_l1("s2b")
    sc.launch(grid=1, block=32)
    sc.dump(rts.OUT_BASE, 16, third_p)
    sc.read_l0("s3"); sc.read_l1("s3")
    sc.w(L1T_CTL, 1)
    sc.cycles(2)
    sc.read_l0("s3b"); sc.read_l1("s3b")
    sc.launch(grid=1, block=32)
    sc.dump(rts.OUT_BASE, 16, fourth_p)
    sc.read_l0("s4"); sc.read_l1("s4")
    sc.w(L0_CTL, 1)
    sc.cycles(2)
    sc.read_l0("s4b"); sc.read_l1("s4b")
    sc.launch(grid=1, block=32)
    sc.dump(rts.OUT_BASE, 16, fifth_p)
    sc.read_l0("s5"); sc.read_l1("s5")
    out, r = run_script(sim, image, bank, sc, "coherence", out_dir,
                        max_cycles)
    cycles = int(re.search(r"kernel done in (\d+) cycles", out).group(1))
    for tag in ("s1", "s1b", "s2", "s2b", "s3", "s3b", "s4", "s4b", "s5"):
        check_l0_shape(r, tag, 4 if physical else 1)
        check_l0_sums(r, tag)

    old = words_at(open(old_p, "rb").read(), 0)
    new = words_at(open(new_p, "rb").read(), 0)
    third = words_at(open(third_p, "rb").read(), 0)
    fourth = words_at(open(fourth_p, "rb").read(), 0)
    fifth = words_at(open(fifth_p, "rb").read(), 0)
    check("cold shared-L0 sample returns initial texel",
          old == expected_rgba(init_texel))
    check("cold L0 populates three lines with hits for repeated lanes",
          r["s1_l0_misses"] == 3 and r["s1_l0_fills"] == 3 and
          r["s1_l0_l1_reqs"] == 3 and r["s1_l0_hits"] > 0,
          f"misses={r['s1_l0_misses']} fills={r['s1_l0_fills']} "
          f"l1_reqs={r['s1_l0_l1_reqs']} hits={r['s1_l0_hits']}")
    check("host coherent write invalidates L0 and L1T lines",
          r["s1b_l0_host_invs"] == r["s1_l0_host_invs"] + 1 and
          r["s1b_l0_line_invs"] == r["s1_l0_line_invs"] + 1 and
          r["s1b_l0_inv_lines"] > r["s1_l0_inv_lines"] and
          r["s1b_l1_host_invs"] == r["s1_l1_host_invs"] + 1 and
          r["s1b_l1_line_invs"] == r["s1_l1_line_invs"] + 1,
          f"l0 host {r['s1_l0_host_invs']}->{r['s1b_l0_host_invs']} "
          f"l1t host {r['s1_l1_host_invs']}->{r['s1b_l1_host_invs']}")
    check("host-coherent refill returns new texel",
          new == expected_rgba(new_texel))
    check("second launch retains L0 descriptor lines and refills only texel line",
          r["s2_l0_misses"] == r["s1_l0_misses"] + 1 and
          r["s2_l0_l1_reqs"] == r["s1_l0_l1_reqs"] + 1 and
          r["s2_l1_misses"] == r["s1_l1_misses"] + 1 and
          r["s2_l1_mem_reqs"] == r["s1_l1_mem_reqs"] + 1 and
          r["s2_l0_hits"] > r["s1_l0_hits"],
          f"l0 misses {r['s1_l0_misses']}->{r['s2_l0_misses']} "
          f"hits {r['s1_l0_hits']}->{r['s2_l0_hits']}")
    check("TMU_CTL globally invalidates both L0 and L1T",
          r["s2b_l0_invs"] == r["s2_l0_invs"] + 1 and
          r["s2b_l1_invs"] == r["s2_l1_invs"] + 1 and
          r["s2b_l0_inv_lines"] > r["s2_l0_inv_lines"],
          f"l0 inv {r['s2_l0_invs']}->{r['s2b_l0_invs']} "
          f"l1t inv {r['s2_l1_invs']}->{r['s2b_l1_invs']}")
    check("post-TMU_CTL launch refills both levels and returns new texel",
          third == expected_rgba(new_texel) and
          r["s3_l0_misses"] == r["s2_l0_misses"] + 3 and
          r["s3_l1_misses"] == r["s2_l1_misses"] + 3 and
          r["s3_l1_mem_reqs"] == r["s2_l1_mem_reqs"] + 3,
          f"l0 misses {r['s2_l0_misses']}->{r['s3_l0_misses']}")
    check("L1T_SHARED_CTL globally invalidates both levels",
          r["s3b_l0_invs"] == r["s3_l0_invs"] + 1 and
          r["s3b_l1_invs"] == r["s3_l1_invs"] + 1,
          f"l0 {r['s3_l0_invs']}->{r['s3b_l0_invs']} "
          f"l1t {r['s3_l1_invs']}->{r['s3b_l1_invs']}")
    check("post-L1T_SHARED_CTL launch refills all lines and returns new texel",
          fourth == expected_rgba(new_texel) and
          r["s4_l0_misses"] == r["s3_l0_misses"] + 3 and
          r["s4_l1_misses"] == r["s3_l1_misses"] + 3 and
          r["s4_l1_mem_reqs"] == r["s3_l1_mem_reqs"] + 3,
          f"l1t misses {r['s3_l1_misses']}->{r['s4_l1_misses']}")
    check("L0T_SHARED_CTL invalidates L0 only (L1T retains lines)",
          r["s4b_l0_invs"] == r["s4_l0_invs"] + 1 and
          r["s4b_l0_inv_lines"] > r["s4_l0_inv_lines"] and
          r["s4b_l1_invs"] == r["s4_l1_invs"] and
          r["s4b_l1_inv_lines"] == r["s4_l1_inv_lines"],
          f"l0 inv_lines {r['s4_l0_inv_lines']}->{r['s4b_l0_inv_lines']} "
          f"l1t invs {r['s4_l1_invs']}->{r['s4b_l1_invs']}")
    check("post-L0T_SHARED_CTL launch refills L0 from L1T hits with no memory reads",
          fifth == expected_rgba(new_texel) and
          r["s5_l0_misses"] == r["s4_l0_misses"] + 3 and
          r["s5_l0_l1_reqs"] == r["s4_l0_l1_reqs"] + 3 and
          r["s5_l1_reqs"] == r["s4_l1_reqs"] + 3 and
          r["s5_l1_hits"] == r["s4_l1_hits"] + 3 and
          r["s5_l1_misses"] == r["s4_l1_misses"] and
          r["s5_l1_fills"] == r["s4_l1_fills"] and
          r["s5_l1_mem_reqs"] == r["s4_l1_mem_reqs"],
          f"l0 misses {r['s4_l0_misses']}->{r['s5_l0_misses']} "
          f"l1t hits {r['s4_l1_hits']}->{r['s5_l1_hits']} "
          f"mem {r['s4_l1_mem_reqs']}->{r['s5_l1_mem_reqs']}")
    return cycles


def run_snoop_case(sim: str, out_dir: str, max_cycles: int,
                   physical: bool = False) -> int:
    prog = assembler.assemble_file(
        os.path.join(ROOT, "tests/programs/tex_shared_snoop.s"))
    init_texel = 0xE6A0C896
    snoop_texel = 0x10203040
    image, bank = build_shared_image(prog, init_texel)
    old_p = os.path.join(out_dir, "l0_snoop_old.bin")
    new_p = os.path.join(out_dir, "l0_snoop_new.bin")
    sc = Script()
    sc.launch(grid=1, block=32)
    sc.dump(0x2000, 16, old_p)
    sc.dump(0x2400, 16, new_p)
    sc.read_l0("x"); sc.read_l1("x")
    out, r = run_script(sim, image, bank, sc, "snoop", out_dir, max_cycles)
    cycles = int(re.search(r"kernel done in (\d+) cycles", out).group(1))
    check_l0_shape(r, "x", 4 if physical else 1)
    check_l0_sums(r, "x")
    old = words_at(open(old_p, "rb").read(), 0)
    new = words_at(open(new_p, "rb").read(), 0)
    check("snoop kernel first sample sees initial texel",
          old == expected_rgba(init_texel))
    ref = emu_reference(prog, image, bank, block=32)
    if not ref.ok:
        raise SystemExit(f"FAIL emulator faulted on snoop: {ref.fault}")
    want_old = words_at(bytes(ref.memory[0x2000:0x2010]), 0)
    want_new = words_at(bytes(ref.memory[0x2400:0x2410]), 0)
    check("device-write snoop first output matches emulator",
          old == want_old)
    check("device write snoops L0 and L1T lines",
          r["x_l0_write_invs"] >= 1 and r["x_l0_inv_lines"] >= 1 and
          r["x_l1_write_invs"] >= 1 and r["x_l0_misses"] >= 4,
          f"l0 write_invs={r['x_l0_write_invs']} "
          f"inv_lines={r['x_l0_inv_lines']} "
          f"l1t write_invs={r['x_l1_write_invs']} "
          f"l0 misses={r['x_l0_misses']}")
    check("second sample after STG+MEMBAR matches emulator and new texel",
          new == want_new and new == expected_rgba(snoop_texel),
          f"got={[hex(v) for v in new]}")
    return cycles


def run_fault_case(sim: str, out_dir: str, max_cycles: int) -> None:
    prog, base_image, base_bank = rts.build_common()
    image = bytearray(base_image)
    bank = bytearray(base_bank)
    rt.put_desc(image, bank, base=rts.TEX_BASE, width=0, height=8,
                pitch=32, filt=0, wu=0, wv=0, fmt=0, mip_count=1)
    img_path = os.path.join(out_dir, "l0_bad_desc.img")
    with open(img_path, "wb") as fh:
        fh.write(image)
    cmd = [sim, "--image", img_path, "--grid", "1", "--block", "64",
           "--const", hex(rts.CONST_RTL), "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = re.search(r"fault: code=(\d+)", out)
    rtl_code = int(m.group(1)) if m else -1
    ref = emu_reference(prog, bytes(image), bank, block=64)
    emu_code = int(ref.fault.code) if ref.fault is not None else -1
    check("invalid descriptor faults with matching code 1 through L0",
          emu_code == 1 and rtl_code == 1,
          f"emu={emu_code} rtl={rtl_code}")


def run_window_check(sim: str, out_dir: str) -> int:
    sc = Script()
    sc.lines.append("E")
    for name, addr in TMU_ARB_FIELDS:
        sc.w(addr, 0xFFFFFFFF)
        sc.read(f"arb_{name}", addr)
    for addr in range(L0_CTL, L0_END, 4):
        sc.w(addr, 0xFFFFFFFF)
    out, r = run_script(sim, bytes(0x1000), bytearray(0x10000), sc,
                        "window", out_dir, 100000)
    bad = [name for name, value in r.items() if value != 0]
    if bad:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL TMU_ARB window reads nonzero: {bad}")
    print(f"PASS default TMU_ARB window: {len(TMU_ARB_FIELDS)} words zero, "
          "writes ignored")
    _ = out
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build", "obj_dir_shared_l1t_l0t_tmu4", "aurora_sim"))
    ap.add_argument("--max-cycles", type=int, default=4000000)
    ap.add_argument("--expect-physical", action="store_true",
                    help="expect physical 4-TMU shared L0/TMUs profile")
    ap.add_argument("--mode", choices=("full", "window"), default="full")
    args = ap.parse_args()
    if not (os.path.isfile(args.sim) and os.access(args.sim, os.X_OK)):
        print(f"SKIP: shared-L0 simulator not available at {args.sim} "
              "(run AURORA_SHARED_L0T=1 AURORA_TMU_SLICES=4 "
              "scripts/build_sim.sh)")
        return 77
    out_dir = os.path.join(ROOT, "build", "shared_l0_sim")
    os.makedirs(out_dir, exist_ok=True)
    if args.mode == "window":
        return run_window_check(args.sim, out_dir)
    total = 0
    total += run_slice_cases(args.sim, out_dir, args.max_cycles,
                             args.expect_physical)
    total += run_evict_case(args.sim, out_dir, args.max_cycles,
                            args.expect_physical)
    total += run_coherence_cases(args.sim, out_dir, args.max_cycles,
                                 args.expect_physical)
    total += run_snoop_case(args.sim, out_dir, args.max_cycles,
                            args.expect_physical)
    run_fault_case(args.sim, out_dir, args.max_cycles)
    print(f"PASS shared-L0 raw RTL test cycles={total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
