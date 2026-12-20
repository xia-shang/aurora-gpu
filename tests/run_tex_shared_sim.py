#!/usr/bin/env python3
"""G6.6q full-RTL raw test for the opt-in shared L1T texture cache.

Runs against a simulator built with `AURORA_SHARED_L1T=1 scripts/build_sim.sh`
(fast 1-CU build, default output `build/obj_dir_shared_l1t/aurora_sim`) and
optionally the wide 2-CU build (`AURORA_SHARED_L1T=1 AURORA_WIDE_SIM=1`, default
`build/obj_dir_shared_l1t_wide/aurora_sim`).

Fast mode covers:
  * cold sampling through the shared cache and tagged per-port evidence;
  * host coherent-write invalidation between launches (a stale cached texel is
    dropped and refilled with the new word; the shared cache is retained across
    launches so this fails without coherent invalidation);
  * explicit TMU_CTL global invalidation followed by a full refill;
  * device-write coherence inside a kernel: sample, lane-0 STG overwrite,
    MEMBAR.GPU, re-sample observes the new texel (arbiter write snoop line
    invalidation);
  * the disjoint `L1T_SHARED_*` host window geometry/counters.

Wide mode launches two workgroups across the two CUs on the wide shared-L1T
build and checks that both CU requester ports share the same three cache lines
(two descriptor lines + one texel line): per-port requests are attributed,
aggregate hits/merges prove sharing, misses/fills/memory reads stay at the
three unique lines rather than six, and both CU outputs match exactly.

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

from aurora_asm import assembler  # noqa: E402

# HostRegs (Host.scala) G6.6q shared L1T window.
L1T_CTL = 0x1E80
L1T_CAPACITY = 0x1E84
L1T_SETS = 0x1E88
L1T_WAYS = 0x1E8C
L1T_MSHRS = 0x1E90
L1T_REQS = 0x1E94
L1T_HITS = 0x1E98
L1T_MISSES = 0x1E9C
L1T_MERGES = 0x1EA0
L1T_MSHR_FULL = 0x1EA4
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
L1T_ARB_STALL = 0x1ED0
L1T_RESP_STALL = 0x1ED4
L1T_PORT_BASE = 0x1F40
L1T_PORT_STRIDE = 0x10
TMU_CTL = 0x01D8

DESC_IMAGE = 0x1000
DESC_BANK = 0x900
CONST_RTL = 0x700
UV_ADDR = 0x1100
TEX_ADDR = 0x1400
TEXEL_OFF = TEX_ADDR + (1 * 8 + 1) * 4  # texel (1,1) in an 8x8 RGBA8 image
OUT_TEX = 0x2000
OUT_TEX2 = 0x2400
INIT_TEXEL = 0xE6A0C896       # A=0xE6, B=0xA0, G=0xC8, R=0x96
NEW_TEXEL = 0x10203040        # A=0x10, B=0x20, G=0x30, R=0x40
SNOOP_TEXEL = 0x10203040

REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def expected_rgba(word: int) -> list[int]:
    return [f32_bits(((word >> (8 * i)) & 0xFF) / 255.0) for i in range(4)]


def build_image(prog, texel_word: int) -> tuple[bytes, bytes]:
    image = bytearray(prog.image())
    if len(image) < 0x3000:
        image.extend(b"\0" * (0x3000 - len(image)))
    # Descriptor: 8x8 RGBA8, nearest, clamp, mip_count=0 (single mip).
    desc = bytearray(48)
    struct.pack_into("<QIIIIIIIIII", desc, 0, TEX_ADDR, 8, 8, 32, 0,
                     0, 0, 0, 0, 0, 0)
    image[DESC_IMAGE:DESC_IMAGE + 48] = desc
    bank = bytearray(0x10000)
    bank[DESC_BANK:DESC_BANK + 48] = desc
    # All lanes sample texel (1,1) center: (1.5/8, 1.5/8).
    for i in range(32):
        struct.pack_into("<II", image, UV_ADDR + i * 8,
                         f32_bits(1.5 / 8.0), f32_bits(1.5 / 8.0))
    for y in range(8):
        for x in range(8):
            word = texel_word if (x == 1 and y == 1) else (
                0x11223344 + x * 0x01010101 + y * 0x00101010) & 0xFFFFFFFF
            struct.pack_into("<I", image, TEX_ADDR + (y * 8 + x) * 4, word)
    return bytes(image), bytes(bank)


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def launch(self, grid: int = 1, block: int = 32) -> None:
        self.lines.append(f"L 0 {grid} {block} 0x{CONST_RTL:x} 0")

    def cycles(self, n: int) -> None:
        self.lines.append(f"C {n}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def read_stats(sc: Script, tag: str) -> None:
    sc.read(f"{tag}_ctl", L1T_CTL)
    sc.read(f"{tag}_capacity", L1T_CAPACITY)
    sc.read(f"{tag}_sets", L1T_SETS)
    sc.read(f"{tag}_ways", L1T_WAYS)
    sc.read(f"{tag}_mshrs", L1T_MSHRS)
    sc.read(f"{tag}_reqs", L1T_REQS)
    sc.read(f"{tag}_hits", L1T_HITS)
    sc.read(f"{tag}_misses", L1T_MISSES)
    sc.read(f"{tag}_merges", L1T_MERGES)
    sc.read(f"{tag}_fills", L1T_FILLS)
    sc.read(f"{tag}_mem_reqs", L1T_MEM_REQS)
    sc.read(f"{tag}_invs", L1T_INVALIDATIONS)
    sc.read(f"{tag}_line_invs", L1T_LINE_INVALIDATIONS)
    sc.read(f"{tag}_host_invs", L1T_HOST_INVALIDATIONS)
    sc.read(f"{tag}_write_invs", L1T_WRITE_INVALIDATIONS)
    sc.read(f"{tag}_inv_lines", L1T_INVALIDATED_LINES)
    sc.read(f"{tag}_p0_reqs", L1T_PORT_BASE + 0 * L1T_PORT_STRIDE)
    sc.read(f"{tag}_p0_hits", L1T_PORT_BASE + 0 * L1T_PORT_STRIDE + 4)
    sc.read(f"{tag}_p0_misses", L1T_PORT_BASE + 0 * L1T_PORT_STRIDE + 8)
    sc.read(f"{tag}_p1_reqs", L1T_PORT_BASE + 1 * L1T_PORT_STRIDE)
    sc.read(f"{tag}_p1_hits", L1T_PORT_BASE + 1 * L1T_PORT_STRIDE + 4)
    sc.read(f"{tag}_p1_misses", L1T_PORT_BASE + 1 * L1T_PORT_STRIDE + 8)


def run_sim(sim: str, image: bytes, script: Script, out_dir: str,
            tag: str, max_cycles: int) -> tuple[str, dict[str, int]]:
    img_path = os.path.join(out_dir, f"{tag}.img")
    scratch_path = os.path.join(out_dir, f"{tag}.script")
    with open(img_path, "wb") as fh:
        fh.write(image)
    with open(scratch_path, "w", encoding="utf-8") as fh:
        fh.write(script.text())
    cmd = [sim, "--image", img_path, "--script", scratch_path,
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL simulator exited {proc.returncode} ({tag})")
    vals = [int(v, 16) for _a, v in REG_RE.findall(out)]
    if len(vals) != len(script.reads):
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL expected {len(script.reads)} RG reads, got {len(vals)} ({tag})")
    return out, dict(zip([n for n, _a in script.reads], vals))


def check(label: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise SystemExit(f"FAIL {label}: {detail}")
    print(f"ok   {label}" + (f": {detail}" if detail else ""))


def words_at(data: bytes, off: int) -> list[int]:
    return [struct.unpack_from("<I", data, off + 4 * i)[0] for i in range(4)]


def run_fast(sim: str, out_dir: str, max_cycles: int) -> None:
    prog = assembler.assemble_file(os.path.join(ROOT, "tests/programs/tex_shared.s"))
    image, _bank = build_image(prog, INIT_TEXEL)
    old_path = os.path.join(out_dir, "shared_old.bin")
    new_path = os.path.join(out_dir, "shared_new.bin")
    third_path = os.path.join(out_dir, "shared_third.bin")
    fourth_path = os.path.join(out_dir, "shared_fourth.bin")

    sc = Script()
    sc.launch()
    read_stats(sc, "s1")
    sc.dump(OUT_TEX, 16, old_path)
    sc.s(TEXEL_OFF, NEW_TEXEL)
    read_stats(sc, "s1b")
    sc.launch()
    read_stats(sc, "s2")
    sc.dump(OUT_TEX, 16, new_path)
    sc.w(TMU_CTL, 1)
    sc.cycles(2)
    read_stats(sc, "s2b")
    sc.launch()
    read_stats(sc, "s3")
    sc.dump(OUT_TEX, 16, third_path)
    sc.w(L1T_CTL, 1)
    sc.cycles(2)
    read_stats(sc, "s3b")
    sc.launch()
    read_stats(sc, "s4")
    sc.dump(OUT_TEX, 16, fourth_path)
    _out, r = run_sim(sim, image, sc, out_dir, "fast_coherence", max_cycles)

    for name in ("s1", "s1b", "s2", "s2b", "s3", "s3b", "s4"):
        check(f"{name} geometry capacity=16384 sets=128 ways=2 mshrs=4",
              r[f"{name}_capacity"] == 16384 and r[f"{name}_sets"] == 128 and
              r[f"{name}_ways"] == 2 and r[f"{name}_mshrs"] == 4,
              f"cap={r[f'{name}_capacity']} sets={r[f'{name}_sets']} "
              f"ways={r[f'{name}_ways']} mshrs={r[f'{name}_mshrs']}")
        check(f"{name} status reports shared enabled + 1 requester",
              (r[f"{name}_ctl"] & 1) == 1 and ((r[f"{name}_ctl"] >> 4) & 0xF) == 1,
              f"ctl=0x{r[f'{name}_ctl']:x}")
        check(f"{name} per-port counters sum to aggregate",
              r[f"{name}_p0_reqs"] == r[f"{name}_reqs"] and
              r[f"{name}_p1_reqs"] == 0,
              f"p0={r[f'{name}_p0_reqs']} agg={r[f'{name}_reqs']}")
        check(f"{name} reqs = hits + misses + merges",
              r[f"{name}_reqs"] == r[f"{name}_hits"] + r[f"{name}_misses"] +
              r[f"{name}_merges"],
              f"reqs={r[f'{name}_reqs']} hits={r[f'{name}_hits']} "
              f"misses={r[f'{name}_misses']} merges={r[f'{name}_merges']}")

    old = words_at(open(old_path, "rb").read(), 0)
    new = words_at(open(new_path, "rb").read(), 0)
    third = words_at(open(third_path, "rb").read(), 0)
    check("cold launch samples texel through shared cache",
          old == expected_rgba(INIT_TEXEL),
          f"got={[hex(x) for x in old]} want={[hex(x) for x in expected_rgba(INIT_TEXEL)]}")
    check("cold launch populates descriptor+texel lines with hits for later lanes",
          r["s1_misses"] == 3 and r["s1_hits"] > 0 and r["s1_mem_reqs"] == 3,
          f"misses={r['s1_misses']} hits={r['s1_hits']} mem={r['s1_mem_reqs']}")
    check("host coherent write raises host line invalidation evidence",
          r["s1b_host_invs"] == r["s1_host_invs"] + 1 and
          r["s1b_line_invs"] == r["s1_line_invs"] + 1 and
          r["s1b_inv_lines"] > r["s1_inv_lines"],
          f"host {r['s1_host_invs']}->{r['s1b_host_invs']} "
          f"line {r['s1_line_invs']}->{r['s1b_line_invs']} "
          f"lines {r['s1_inv_lines']}->{r['s1b_inv_lines']}")
    check("host-coherent refill returns the new texel",
          new == expected_rgba(NEW_TEXEL),
          f"got={[hex(x) for x in new]}")
    check("second launch retained descriptor lines and refilled only the invalidated texel line",
          r["s2_misses"] == r["s1_misses"] + 1 and
          r["s2_hits"] > r["s1_hits"] and
          r["s2_mem_reqs"] == r["s1_mem_reqs"] + 1,
          f"misses {r['s1_misses']}->{r['s2_misses']} "
          f"hits {r['s1_hits']}->{r['s2_hits']} "
          f"mem {r['s1_mem_reqs']}->{r['s2_mem_reqs']}")
    check("TMU_CTL global invalidate drops all resident lines",
          r["s2b_invs"] == r["s2_invs"] + 1 and
          r["s2b_inv_lines"] > r["s2_inv_lines"],
          f"invs {r['s2_invs']}->{r['s2b_invs']} "
          f"lines {r['s2_inv_lines']}->{r['s2b_inv_lines']}")
    check("launch after TMU_CTL refills descriptor and texel lines",
          r["s3_misses"] == r["s2_misses"] + 3 and
          r["s3_mem_reqs"] == r["s2_mem_reqs"] + 3,
          f"misses {r['s2_misses']}->{r['s3_misses']} "
          f"mem {r['s2_mem_reqs']}->{r['s3_mem_reqs']}")
    check("post-TMU_CTL sample returns the coherent new texel",
          third == expected_rgba(NEW_TEXEL),
          f"got={[hex(x) for x in third]}")
    fourth = words_at(open(fourth_path, "rb").read(), 0)
    check("L1T_SHARED_CTL W1P bit0 also globally invalidates the shared cache",
          r["s3b_invs"] == r["s3_invs"] + 1 and
          r["s3b_inv_lines"] > r["s3_inv_lines"],
          f"invs {r['s3_invs']}->{r['s3b_invs']} "
          f"lines {r['s3_inv_lines']}->{r['s3b_inv_lines']}")
    check("launch after L1T_SHARED_CTL invalidate refills all three lines",
          r["s4_misses"] == r["s3_misses"] + 3 and
          r["s4_mem_reqs"] == r["s3_mem_reqs"] + 3,
          f"misses {r['s3_misses']}->{r['s4_misses']} "
          f"mem {r['s3_mem_reqs']}->{r['s4_mem_reqs']}")
    check("post-L1T_SHARED_CTL sample returns the coherent new texel",
          fourth == expected_rgba(NEW_TEXEL),
          f"got={[hex(x) for x in fourth]}")

    # --- device-write snoop coherence inside one kernel --------------------
    snoop_prog = assembler.assemble_file(
        os.path.join(ROOT, "tests/programs/tex_shared_snoop.s"))
    s_image, _ = build_image(snoop_prog, INIT_TEXEL)
    snoop_old = os.path.join(out_dir, "snoop_old.bin")
    snoop_new = os.path.join(out_dir, "snoop_new.bin")
    sc = Script()
    sc.launch()
    read_stats(sc, "sn")
    sc.dump(OUT_TEX, 16, snoop_old)
    sc.dump(OUT_TEX2, 16, snoop_new)
    _out, r = run_sim(sim, s_image, sc, out_dir, "fast_snoop", max_cycles)
    sn_old = words_at(open(snoop_old, "rb").read(), 0)
    sn_new = words_at(open(snoop_new, "rb").read(), 0)
    check("snoop kernel first sample sees initial texel",
          sn_old == expected_rgba(INIT_TEXEL),
          f"got={[hex(x) for x in sn_old]}")
    check("device write inside kernel invalidates shared texel line",
          r["sn_write_invs"] >= 1 and r["sn_inv_lines"] >= 1 and
          r["sn_misses"] >= 4,
          f"write_invs={r['sn_write_invs']} inv_lines={r['sn_inv_lines']} "
          f"misses={r['sn_misses']}")
    check("second sample after STG+MEMBAR observes the device-written texel",
          sn_new == expected_rgba(SNOOP_TEXEL),
          f"got={[hex(x) for x in sn_new]} want={[hex(x) for x in expected_rgba(SNOOP_TEXEL)]}")

    # Disjointness / zero readback sanity for the shared port window on a
    # second CU that does not exist in the fast build.
    check("fast build reports no port-1 activity",
          r["sn_p1_reqs"] == 0 and r["sn_p1_hits"] == 0 and
          r["sn_p1_misses"] == 0, "port1 zero")


def run_wide(sim: str, out_dir: str, max_cycles: int) -> None:
    prog = assembler.assemble_file(os.path.join(ROOT, "tests/programs/tex_shared.s"))
    image, _bank = build_image(prog, INIT_TEXEL)
    out_path = os.path.join(out_dir, "wide_out.bin")
    sc = Script()
    sc.launch(grid=2, block=32)
    read_stats(sc, "w")
    sc.dump(OUT_TEX, 16, out_path)
    _out, r = run_sim(sim, image, sc, out_dir, "wide_share", max_cycles)
    got = words_at(open(out_path, "rb").read(), 0)
    check("wide two-CU launch output is exact",
          got == expected_rgba(INIT_TEXEL),
          f"got={[hex(x) for x in got]}")
    check("wide build status reports shared enabled + 2 requesters",
          (r["w_ctl"] & 1) == 1 and ((r["w_ctl"] >> 4) & 0xF) == 2,
          f"ctl=0x{r['w_ctl']:x}")
    check("wide geometry is shared 16 KiB 2-way 4 MSHR",
          r["w_capacity"] == 16384 and r["w_sets"] == 128 and
          r["w_ways"] == 2 and r["w_mshrs"] == 4,
          f"cap={r['w_capacity']} sets={r['w_sets']} ways={r['w_ways']}")
    p0r, p1r = r["w_p0_reqs"], r["w_p1_reqs"]
    p0h, p1h = r["w_p0_hits"], r["w_p1_hits"]
    p0m, p1m = r["w_p0_misses"], r["w_p1_misses"]
    check("both CU TMU requester ports are active",
          p0r > 0 and p1r > 0, f"p0_reqs={p0r} p1_reqs={p1r}")
    check("wide per-port counters sum to aggregate",
          p0r + p1r == r["w_reqs"] and p0h + p1h == r["w_hits"] and
          p0m + p1m == r["w_misses"],
          f"reqs {p0r}+{p1r}={r['w_reqs']} hits {p0h}+{p1h}={r['w_hits']} "
          f"misses {p0m}+{p1m}={r['w_misses']}")
    check("two-CU shared cache reads each unique line once (3 lines, not 6)",
          r["w_misses"] == 3 and r["w_fills"] == 3 and
          r["w_mem_reqs"] == 3,
          f"misses={r['w_misses']} fills={r['w_fills']} "
          f"mem={r['w_mem_reqs']} hits={r['w_hits']} merges={r['w_merges']}")
    check("cross-CU sharing produces hits or MSHR merges",
          r["w_hits"] + r["w_merges"] > 0 and
          r["w_reqs"] == r["w_hits"] + r["w_misses"] + r["w_merges"],
          f"reqs={r['w_reqs']} hits={r['w_hits']} misses={r['w_misses']} "
          f"merges={r['w_merges']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build", "obj_dir_shared_l1t", "aurora_sim"))
    ap.add_argument("--wide-sim", default=os.path.join(
        ROOT, "build", "obj_dir_shared_l1t_wide", "aurora_sim"))
    ap.add_argument("--mode", choices=("fast", "wide", "all"), default="fast")
    ap.add_argument("--max-cycles", type=int, default=4000000)
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, "build", "shared_l1t_sim")
    os.makedirs(out_dir, exist_ok=True)

    ran = False
    missing = []
    if args.mode in ("fast", "all"):
        if os.path.isfile(args.sim) and os.access(args.sim, os.X_OK):
            run_fast(args.sim, out_dir, args.max_cycles)
            ran = True
        else:
            missing.append(args.sim)
    if args.mode in ("wide", "all"):
        if os.path.isfile(args.wide_sim) and os.access(args.wide_sim, os.X_OK):
            run_wide(args.wide_sim, out_dir, args.max_cycles)
            ran = True
        else:
            missing.append(args.wide_sim)
    if not ran:
        print("SKIP: shared-L1T simulator not available at " +
              ", ".join(missing) +
              " (run AURORA_SHARED_L1T=1 scripts/build_sim.sh)")
        return 77
    if missing:
        print("note: skipped missing simulator(s): " + ", ".join(missing))
    print("PASS shared-L1T raw RTL test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
