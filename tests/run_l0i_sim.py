#!/usr/bin/env python3
"""G6.6q.4a/q.4c full-RTL differential for the opt-in shared read-only L0
instruction-line cache and its private-L1I hierarchy profile.

For ``--mode opt`` (default) runs against ``AURORA_SHARED_L0I=1`` (default
``build/obj_dir_shared_l0i/aurora_sim``); ``--mode hier`` runs against
``AURORA_SHARED_L0I_HIER=1`` (default
``build/obj_dir_shared_l0i_hier/aurora_sim``) and covers the two-level
private-L1I plus shared-L0I hierarchy. Coverage:

  * L0I window geometry/CTL and exact instruction-fetch/output matches for
    straight-line and loop kernels against the reference emulator, with
    aggregate counter invariants;
  * host coherent-write line invalidation patching a cached instruction line,
    followed by a launch that refills only that line and executes the patched
    code exactly;
  * global ``L0I_SHARED_CTL`` bit1 / ``L2_CTL`` invalidate and L0I-only
    ``L0I_SHARED_CTL`` bit0 invalidation, with exact refetch counts and
    unchanged output;
  * device-write snoop invalidation: a kernel patches a cached target
    instruction line via STG + MEMBAR.GPU, and the next launch fetches and
    executes the patched instruction exactly;
  * hierarchy mode adds private L1I geometry/counter checks, coherent
    both-level host/device snoop invalidation, L0-only invalidation that
    preserves private L1I hits, L1I-only invalidation (``L0I_SHARED_CTL``
    bit2) that refills from the warm shared L0I, global both-level
    invalidation, and an illegal-instruction fetch/fault case.

``--mode window`` checks that the whole ``L0I_SHARED_*`` window
(``0x2840..0x289f``) reads zero and ignores writes on the default build.

Exit code 77 when the requested simulator is absent and ``--skip-if-missing``
is passed.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

L0I_FIELDS = [
    ("ctl", 0x2840), ("capacity", 0x2844), ("sets", 0x2848),
    ("ways", 0x284c), ("mshrs", 0x2850), ("reqs", 0x2854),
    ("hits", 0x2858), ("misses", 0x285c), ("merges", 0x2860),
    ("mshr_full", 0x2864), ("fills", 0x2868), ("evictions", 0x286c),
    ("down_reqs", 0x2870), ("down_bytes", 0x2874),
    ("invs", 0x2878), ("line_invs", 0x287c), ("host_invs", 0x2880),
    ("write_invs", 0x2884), ("inv_lines", 0x2888),
    ("fill_poisoned", 0x288c), ("hit_under_miss", 0x2890),
    ("resp_stall", 0x2894), ("down_stall", 0x2898),
    ("arb_stall", 0x289c),
]
L0I_CTL = 0x2840
L2_CTL = 0x1300
L2_STATUS = 0x1304
L1I_FIELDS = [
    ("l1i_reqs", 0x15b0), ("l1i_hits", 0x15b4),
    ("l1i_misses", 0x15b8), ("l1i_mem_reqs", 0x15bc),
    ("l1i_mem_bytes", 0x15c0), ("l1i_mshr_allocs", 0x15c4),
    ("l1i_mshr_merges", 0x15c8), ("l1i_mshr_full", 0x15cc),
    ("l1i_hit_under_miss", 0x15d0), ("l1i_line_fills", 0x15d4),
    ("l1i_evictions", 0x15d8), ("l1i_sets", 0x15dc),
    ("l1i_ways", 0x15e0), ("l1i_mshrs", 0x15e4),
    ("l1i_line_bytes", 0x15e8),
]
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")
KERNEL_CYCLES_RE = re.compile(r"script: kernel done in (\d+) cycles")


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[tuple[str, int]] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def s(self, addr: int, value: int) -> None:
        self.lines.append(f"S 0x{addr:x} 0x{value & 0xFFFFFFFF:x}")

    def launch(self, grid: int = 1, block: int = 32, entry: int = 0) -> None:
        self.lines.append(f"L 0 {grid} {block} 0 {entry:#x}")

    def cycles(self, n: int) -> None:
        self.lines.append(f"C {n}")

    def dump(self, addr: int, size: int, path: str) -> None:
        self.lines.append(f"D 0x{addr:x} 0x{size:x} {path}")

    def read(self, name: str, addr: int) -> None:
        self.reads.append((name, addr))
        self.lines.append(f"RG 0x{addr:x}")

    def read_l0i(self, tag: str) -> None:
        for field, addr in L0I_FIELDS:
            self.read(f"{tag}_{field}", addr)

    def read_l1i(self, tag: str) -> None:
        for field, addr in L1I_FIELDS:
            self.read(f"{tag}_{field}", addr)

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def check(label: str, ok: bool, detail: str = "") -> None:
    if not ok:
        raise SystemExit(f"FAIL {label}: {detail}")
    print(f"ok   {label}" + (f": {detail}" if detail else ""), flush=True)


def write_image(path: str, image: bytes) -> None:
    Path(path).write_bytes(image)


def run_script(sim: str, image: bytes, sc: Script, tag: str, out_dir: str,
               max_cycles: int):
    os.makedirs(out_dir, exist_ok=True)
    img_path = os.path.join(out_dir, f"l0i_{tag}.img")
    script_path = os.path.join(out_dir, f"l0i_{tag}.script")
    write_image(img_path, image)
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
    regs = dict(zip([n for n, _a in sc.reads], vals))
    cycles = [int(m.group(1)) for m in KERNEL_CYCLES_RE.finditer(out)]
    return out, regs, cycles


def emu_run(prog, *, block: int = 32, entry: int | None = None,
            memory_size: int = 0x10000):
    memory = bytearray(memory_size)
    res = emu.run(prog, grid=(1, 1, 1), block=(block, 1, 1),
                  memory=memory, entry=entry)
    if not res.ok:
        raise SystemExit(f"FAIL emulator faulted: {res.fault}")
    return res


def assemble_text(text: str, filename: str):
    return assembler.assemble(text, filename=filename)


def assemble_file(name: str):
    path = os.path.join(ROOT, "tests", "programs", name + ".s")
    return assembler.assemble_file(path), Path(path).read_text()


def image_of(prog) -> bytes:
    return bytes(prog.image())


def check_l0i_shape(r: dict, tag: str, ports: int = 1,
                    hierarchy: bool = False) -> None:
    check(f"{tag} L0I geometry 2 KiB/16 sets/2-way/2 MSHRs",
          r[f"{tag}_capacity"] == 2048 and r[f"{tag}_sets"] == 16 and
          r[f"{tag}_ways"] == 2 and r[f"{tag}_mshrs"] == 2,
          f"cap={r[f'{tag}_capacity']} sets={r[f'{tag}_sets']} "
          f"ways={r[f'{tag}_ways']} mshrs={r[f'{tag}_mshrs']}")
    ctl = r[f"{tag}_ctl"]
    check(f"{tag} L0I CTL enabled + {ports} requester port(s)",
          (ctl & 1) == 1 and ((ctl >> 4) & 0xF) == ports and
          ((ctl >> 8) & 1) == (1 if hierarchy else 0),
          f"ctl=0x{ctl:x}")


def check_l1i_shape(r: dict, tag: str) -> None:
    check(f"{tag} private L1I geometry 32 KiB/256 sets/2-way/4 MSHRs",
          r[f"{tag}_l1i_sets"] == 256 and r[f"{tag}_l1i_ways"] == 2 and
          r[f"{tag}_l1i_mshrs"] == 4 and r[f"{tag}_l1i_line_bytes"] == 64,
          f"sets={r[f'{tag}_l1i_sets']} ways={r[f'{tag}_l1i_ways']} "
          f"mshrs={r[f'{tag}_l1i_mshrs']}")
    check(f"{tag} private L1I counters consistent",
          r[f"{tag}_l1i_reqs"] ==
          r[f"{tag}_l1i_hits"] + r[f"{tag}_l1i_misses"] and
          r[f"{tag}_l1i_mem_bytes"] == 64 * r[f"{tag}_l1i_mem_reqs"] and
          r[f"{tag}_l1i_mem_reqs"] <= r[f"{tag}_l1i_misses"] and
          r[f"{tag}_l1i_line_fills"] <= r[f"{tag}_l1i_mem_reqs"],
          f"reqs={r[f'{tag}_l1i_reqs']} hits={r[f'{tag}_l1i_hits']} "
          f"misses={r[f'{tag}_l1i_misses']} "
          f"mem={r[f'{tag}_l1i_mem_reqs']} fills={r[f'{tag}_l1i_line_fills']}")


def check_l0i_sums(r: dict, tag: str) -> None:
    reqs = r[f"{tag}_reqs"]
    hits = r[f"{tag}_hits"]
    misses = r[f"{tag}_misses"]
    merges = r[f"{tag}_merges"]
    down = r[f"{tag}_down_reqs"]
    check(f"{tag} L0I reqs = hits + misses + merges",
          reqs == hits + misses + merges,
          f"reqs={reqs} hits={hits} misses={misses} merges={merges}")
    check(f"{tag} L0I downstream request/byte counters consistent",
          r[f"{tag}_down_bytes"] == 64 * down and down <= misses,
          f"down_reqs={down} down_bytes={r[f'{tag}_down_bytes']} "
          f"misses={misses}")


def read_words(data: bytes) -> list[int]:
    return [int.from_bytes(data[i:i + 4], "little")
            for i in range(0, len(data), 4)]


def run_smoke_case(sim: str, out_dir: str, max_cycles: int,
                   name: str, block: int) -> int:
    prog, src = assemble_file(name)
    ref = emu_run(prog, block=block)
    dump_path = os.path.join(out_dir, f"l0i_{name}.bin")
    sc = Script()
    sc.launch(block=block)
    sc.dump(0x1000, 0x1800, dump_path)
    sc.read_l0i("x")
    out, r, cycles = run_script(sim, image_of(prog), sc, name, out_dir,
                                max_cycles)
    dumped = Path(dump_path).read_bytes()
    want = bytes(ref.memory[0x1000:0x2800])
    if dumped != want:
        for off in range(0, 0x1800, 4):
            g = int.from_bytes(dumped[off:off + 4], "little")
            w = int.from_bytes(want[off:off + 4], "little")
            if g != w:
                raise SystemExit(
                    f"FAIL {name}: output mismatch at 0x{0x1000 + off:04x}: "
                    f"0x{g:08x} != 0x{w:08x}")
    check(f"{name} 0x1800-byte output exact vs emulator", True,
          f"cycles={cycles[0] if cycles else '?'}")
    check_l0i_shape(r, "x")
    check_l0i_sums(r, "x")
    check(f"{name} L0I hit/miss/fill/downstream evidence",
          r["x_hits"] > 0 and r["x_misses"] > 0 and
          r["x_fills"] == r["x_misses"] and
          r["x_down_reqs"] == r["x_misses"] and
          r["x_merges"] == 0,
          f"hits={r['x_hits']} misses={r['x_misses']} "
          f"fills={r['x_fills']} down={r['x_down_reqs']}")
    return cycles[0] if cycles else 0


def run_coherence_case(sim: str, out_dir: str, max_cycles: int) -> int:
    src_a = (Path(ROOT) / "tests/programs/vecadd.s").read_text()
    # Shift the A base by one word while keeping the C output base fixed, so
    # the patched launch overwrites the same 0x2000 output window exactly.
    src_b = src_a.replace("MOV R4, 0x1000", "MOV R4, 0x1004")
    if src_a == src_b:
        raise SystemExit("FAIL vecadd patch source did not change")
    prog_a = assembler.assemble(src_a, filename="vecadd_a")
    prog_b = assembler.assemble(src_b, filename="vecadd_b")
    diffs = []
    for i, (wa, wb) in enumerate(zip(prog_a.text_words, prog_b.text_words)):
        if wa != wb:
            diffs.append((i * 8, wa, wb))
    if len(diffs) != 1:
        raise SystemExit(f"FAIL expected one differing vecadd instruction, got {diffs}")
    word_addr, word_a, word_b = diffs[0]
    code_lines = (len(prog_a.text_words) * 8 + 63) // 64
    ref_a = emu_run(prog_a, block=32)
    ref_b = emu_run(prog_b, block=32)
    want_a = bytes(ref_a.memory[0x2000:0x2080])
    want_b = bytes(ref_b.memory[0x2000:0x2080])
    if want_a == want_b:
        raise SystemExit("FAIL patched vecadd expected output did not change")

    old_p = os.path.join(out_dir, "l0i_patch_old.bin")
    new_p = os.path.join(out_dir, "l0i_patch_new.bin")
    glob_p = os.path.join(out_dir, "l0i_global_new.bin")
    local_p = os.path.join(out_dir, "l0i_local_new.bin")
    sc = Script()
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, old_p)
    sc.read_l0i("s1")
    # Patch the differing 32-bit instruction half through the host coherent
    # aperture, which must invalidate the cached L0I line.
    if (word_a & 0xFFFFFFFF) != (word_b & 0xFFFFFFFF):
        sc.s(word_addr, word_b & 0xFFFFFFFF)
    if (word_a >> 32) != (word_b >> 32):
        sc.s(word_addr + 4, word_b >> 32)
    sc.read_l0i("s1b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, new_p)
    sc.read_l0i("s2")
    # Global L0I-only control bit1.
    sc.w(L0I_CTL, 0x2)
    sc.cycles(2)
    sc.read_l0i("s2b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, glob_p)
    sc.read_l0i("s3")
    # L0I-only local invalidate bit0.
    sc.w(L0I_CTL, 0x1)
    sc.cycles(2)
    sc.read_l0i("s3b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, local_p)
    sc.read_l0i("s4")
    # L2_CTL invalidate (bit2) is also a global invalidate source.
    sc.w(L2_CTL, 0x5)
    sc.cycles(2)
    sc.read_l0i("s4b")
    out, r, cycles = run_script(sim, image_of(prog_a), sc, "coherence",
                                out_dir, max_cycles)
    check("host-coherent patch invalidates cached L0I line",
          r["s1b_host_invs"] == r["s1_host_invs"] + 1 and
          r["s1b_line_invs"] == r["s1_line_invs"] + 1 and
          r["s1b_inv_lines"] > r["s1_inv_lines"],
          f"host_inv {r['s1_host_invs']}->{r['s1b_host_invs']} "
          f"line_inv {r['s1_line_invs']}->{r['s1b_line_invs']} "
          f"inv_lines {r['s1_inv_lines']}->{r['s1b_inv_lines']}")
    check("first launch output matches original emulator",
          Path(old_p).read_bytes() == want_a)
    check("patched launch output matches patched emulator",
          Path(new_p).read_bytes() == want_b)
    check("host patch refills only the invalidated code line",
          r["s2_misses"] == r["s1_misses"] + 1 and
          r["s2_fills"] == r["s1_fills"] + 1 and
          r["s2_down_reqs"] == r["s1_down_reqs"] + 1 and
          r["s2_hits"] > r["s1_hits"],
          f"misses {r['s1_misses']}->{r['s2_misses']} "
          f"hits {r['s1_hits']}->{r['s2_hits']} "
          f"down {r['s1_down_reqs']}->{r['s2_down_reqs']}")
    check("L0I_SHARED_CTL bit1 global invalidate",
          r["s2b_invs"] == r["s2_invs"] + 1 and
          r["s2b_inv_lines"] > r["s2_inv_lines"],
          f"invs {r['s2_invs']}->{r['s2b_invs']} "
          f"inv_lines {r['s2_inv_lines']}->{r['s2b_inv_lines']}")
    check("post-global launch refills all code lines and output is exact",
          r["s3_misses"] == r["s2_misses"] + code_lines and
          r["s3_fills"] == r["s2_fills"] + code_lines and
          r["s3_down_reqs"] == r["s2_down_reqs"] + code_lines and
          Path(glob_p).read_bytes() == want_b,
          f"misses {r['s2_misses']}->{r['s3_misses']} "
          f"code_lines={code_lines}")
    check("L0I_SHARED_CTL bit0 L0-only invalidate",
          r["s3b_invs"] == r["s3_invs"] + 1 and
          r["s3b_inv_lines"] > r["s3_inv_lines"] and
          r["s3b_fill_poisoned"] == r["s3_fill_poisoned"],
          f"invs {r['s3_invs']}->{r['s3b_invs']} "
          f"inv_lines {r['s3_inv_lines']}->{r['s3b_inv_lines']}")
    check("post-L0-only launch refills all code lines and output is exact",
          r["s4_misses"] == r["s3_misses"] + code_lines and
          r["s4_fills"] == r["s3_fills"] + code_lines and
          r["s4_down_reqs"] == r["s3_down_reqs"] + code_lines and
          Path(local_p).read_bytes() == want_b,
          f"misses {r['s3_misses']}->{r['s4_misses']}")
    check("L2_CTL invalidate also globally invalidates L0I",
          r["s4b_invs"] == r["s4_invs"] + 1 and
          r["s4b_inv_lines"] > r["s4_inv_lines"],
          f"invs {r['s4_invs']}->{r['s4b_invs']} "
          f"inv_lines {r['s4_inv_lines']}->{r['s4b_inv_lines']}")
    for tag in ("s1", "s1b", "s2", "s2b", "s3", "s3b", "s4", "s4b"):
        check_l0i_shape(r, tag)
        check_l0i_sums(r, tag)
    return sum(cycles)


def build_snoop_program() -> tuple[object, object, int]:
    """Build a writer kernel plus a target kernel whose instruction is patched
    by a device STG before the target is launched again."""
    target_a = """
    .text
    .org 0x4000
target:
    MOV R2, 0x1111
    MOV R8, 0x1000
    MOV R9, 0
    STG [R8], R2
    EXIT
"""
    target_b = target_a.replace("0x1111", "0x2222")
    pta = assembler.assemble(target_a, filename="target_a")
    ptb = assembler.assemble(target_b, filename="target_b")
    diffs = [(i, a, b) for i, (a, b) in enumerate(
        zip(pta.text_words, ptb.text_words)) if a != b]
    if len(diffs) != 1:
        raise SystemExit(f"FAIL expected one target instruction diff: {diffs}")
    idx, wa, wb = diffs[0]
    addr = idx * 8
    lo_b = wb & 0xFFFFFFFF
    hi_b = (wb >> 32) & 0xFFFFFFFF
    combined = f"""
    .text
    .kernel l0i_snoop
    MOV R10, 0x{addr:x}
    MOV R11, 0
    MOV R12, 0x6000
    MOV R13, 0
    LDG R6, [R12]
    STG [R10], R6
    MEMBAR.GPU
    MOV R8, 0x1010
    MOV R9, 0
    MOV R2, 0x3333
    STG [R8], R2
    EXIT
    .org 0x4000
target:
    MOV R2, 0x1111
    MOV R8, 0x1000
    MOV R9, 0
    STG [R8], R2
    EXIT
    .data
    .org 0x6000
repl:
    .word 0x{lo_b:08x}
    .word 0x{hi_b:08x}
"""
    prog = assembler.assemble(combined, filename="l0i_snoop")
    if prog.labels.get("target") != 0x4000:
        raise SystemExit("FAIL target label not at 0x4000")
    return prog, ptb, 0x4000


def run_snoop_case(sim: str, out_dir: str, max_cycles: int) -> int:
    prog, prog_b, target_pc = build_snoop_program()
    ref_a = emu_run(prog, block=1, entry=target_pc)
    ref_b = emu_run(prog_b, block=1, entry=target_pc)
    want_a = int.from_bytes(ref_a.memory[0x1000:0x1004], "little")
    want_b = int.from_bytes(ref_b.memory[0x1000:0x1004], "little")
    if want_a != 0x1111 or want_b != 0x2222:
        raise SystemExit(f"FAIL snoop expected {want_a:#x}/{want_b:#x}")
    old_p = os.path.join(out_dir, "l0i_snoop_old.bin")
    new_p = os.path.join(out_dir, "l0i_snoop_new.bin")
    sc = Script()
    sc.launch(block=1, entry=target_pc)
    sc.dump(0x1000, 4, old_p)
    sc.read_l0i("s1")
    sc.launch(block=1, entry=0)
    sc.read_l0i("s2")
    sc.launch(block=1, entry=target_pc)
    sc.dump(0x1000, 4, new_p)
    sc.read_l0i("s3")
    out, r, cycles = run_script(sim, image_of(prog), sc, "snoop",
                                out_dir, max_cycles)
    old = int.from_bytes(Path(old_p).read_bytes(), "little")
    new = int.from_bytes(Path(new_p).read_bytes(), "little")
    check("snoop first target launch returns original value",
          old == want_a, f"{old:#x}")
    check("device STG snoop invalidates cached L0I target line",
          r["s2_write_invs"] > r["s1_write_invs"] and
          r["s2_line_invs"] > r["s1_line_invs"] and
          r["s2_inv_lines"] > r["s1_inv_lines"],
          f"write_inv {r['s1_write_invs']}->{r['s2_write_invs']} "
          f"line_inv {r['s1_line_invs']}->{r['s2_line_invs']} "
          f"inv_lines {r['s1_inv_lines']}->{r['s2_inv_lines']}")
    check("second target launch executes patched instruction exactly",
          new == want_b, f"{new:#x}")
    check("snoop target line refills once after invalidation",
          r["s3_misses"] == r["s2_misses"] + 1 and
          r["s3_fills"] == r["s2_fills"] + 1 and
          r["s3_down_reqs"] == r["s2_down_reqs"] + 1 and
          r["s3_hits"] > r["s2_hits"],
          f"misses {r['s2_misses']}->{r['s3_misses']} "
          f"hits {r['s2_hits']}->{r['s3_hits']}")
    for tag in ("s1", "s2", "s3"):
        check_l0i_shape(r, tag)
        check_l0i_sums(r, tag)
    return sum(cycles)


def run_hier_smoke_case(sim: str, out_dir: str, max_cycles: int,
                        name: str, block: int) -> int:
    prog, _src = assemble_file(name)
    ref = emu_run(prog, block=block)
    dump_path = os.path.join(out_dir, f"l0ihier_{name}.bin")
    sc = Script()
    sc.launch(block=block)
    sc.dump(0x1000, 0x1800, dump_path)
    sc.read_l0i("x")
    sc.read_l1i("x")
    out, r, cycles = run_script(sim, image_of(prog), sc, f"hier_{name}",
                                out_dir, max_cycles)
    dumped = Path(dump_path).read_bytes()
    want = bytes(ref.memory[0x1000:0x2800])
    if dumped != want:
        for off in range(0, 0x1800, 4):
            g = int.from_bytes(dumped[off:off + 4], "little")
            w = int.from_bytes(want[off:off + 4], "little")
            if g != w:
                raise SystemExit(
                    f"FAIL {name}: hierarchy output mismatch at "
                    f"0x{0x1000 + off:04x}: 0x{g:08x} != 0x{w:08x}")
    check(f"{name} hierarchy 0x1800-byte output exact vs emulator", True,
          f"cycles={cycles[0] if cycles else '?'}")
    check_l0i_shape(r, "x", hierarchy=True)
    check_l0i_sums(r, "x")
    check_l1i_shape(r, "x")
    check(f"{name} private L1I fills feed shared L0I",
          r["x_l1i_hits"] > 0 and r["x_l1i_misses"] > 0 and
          r["x_l1i_mem_reqs"] == r["x_l1i_mshr_allocs"] and
          r["x_l1i_line_fills"] > 0 and
          r["x_reqs"] == r["x_l1i_mem_reqs"] and
          r["x_misses"] > 0 and
          r["x_down_reqs"] == r["x_misses"],
          f"l1i hits={r['x_l1i_hits']} misses={r['x_l1i_misses']} "
          f"mem={r['x_l1i_mem_reqs']} l0i reqs={r['x_reqs']} "
          f"l0i misses={r['x_misses']} down={r['x_down_reqs']}")
    return cycles[0] if cycles else 0


def run_hier_coherence_case(sim: str, out_dir: str,
                            max_cycles: int) -> int:
    src_a = (Path(ROOT) / "tests/programs/vecadd.s").read_text()
    src_b = src_a.replace("MOV R4, 0x1000", "MOV R4, 0x1004")
    if src_a == src_b:
        raise SystemExit("FAIL hier vecadd patch source did not change")
    prog_a = assembler.assemble(src_a, filename="hier_vecadd_a")
    prog_b = assembler.assemble(src_b, filename="hier_vecadd_b")
    diffs = []
    for i, (wa, wb) in enumerate(zip(prog_a.text_words, prog_b.text_words)):
        if wa != wb:
            diffs.append((i * 8, wa, wb))
    if len(diffs) != 1:
        raise SystemExit(
            f"FAIL expected one differing vecadd instruction, got {diffs}")
    word_addr, word_a, word_b = diffs[0]
    code_lines = (len(prog_a.text_words) * 8 + 63) // 64
    ref_a = emu_run(prog_a, block=32)
    ref_b = emu_run(prog_b, block=32)
    want_a = bytes(ref_a.memory[0x2000:0x2080])
    want_b = bytes(ref_b.memory[0x2000:0x2080])
    if want_a == want_b:
        raise SystemExit("FAIL patched hier vecadd expected output unchanged")

    old_p = os.path.join(out_dir, "l0ihier_patch_old.bin")
    new_p = os.path.join(out_dir, "l0ihier_patch_new.bin")
    local_p = os.path.join(out_dir, "l0ihier_l0only.bin")
    l1_p = os.path.join(out_dir, "l0ihier_l1only.bin")
    glob_p = os.path.join(out_dir, "l0ihier_global.bin")
    l2_p = os.path.join(out_dir, "l0ihier_l2inv.bin")
    sc = Script()
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, old_p)
    sc.read_l0i("s1")
    sc.read_l1i("s1")
    if (word_a & 0xFFFFFFFF) != (word_b & 0xFFFFFFFF):
        sc.s(word_addr, word_b & 0xFFFFFFFF)
    if (word_a >> 32) != (word_b >> 32):
        sc.s(word_addr + 4, word_b >> 32)
    sc.read_l0i("s1b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, new_p)
    sc.read_l0i("s2")
    sc.read_l1i("s2")
    # L1I-only invalidate (bit2): private caches drop, shared L0 stays warm.
    sc.w(L0I_CTL, 0x4)
    sc.cycles(2)
    sc.read_l0i("s2b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, l1_p)
    sc.read_l0i("s3")
    sc.read_l1i("s3")
    # L0-only invalidate (bit0): shared L0 drops, private L1I stays warm and
    # serves all fetches without touching L0.
    sc.w(L0I_CTL, 0x1)
    sc.cycles(2)
    sc.read_l0i("s3b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, local_p)
    sc.read_l0i("s4")
    sc.read_l1i("s4")
    # Global invalidate (bit1): both levels drop.
    sc.w(L0I_CTL, 0x2)
    sc.cycles(2)
    sc.read_l0i("s4b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, glob_p)
    sc.read_l0i("s5")
    sc.read_l1i("s5")
    # L2_CTL invalidate is also a both-level global invalidation source.
    sc.w(L2_CTL, 0x5)
    sc.cycles(2)
    sc.read_l0i("s5b")
    sc.launch(block=32)
    sc.dump(0x2000, 0x80, l2_p)
    sc.read_l0i("s6")
    sc.read_l1i("s6")
    out, r, cycles = run_script(sim, image_of(prog_a), sc,
                                "hier_coherence", out_dir, max_cycles)
    check("hier host-coherent patch invalidates cached L0I line",
          r["s1b_host_invs"] == r["s1_host_invs"] + 1 and
          r["s1b_line_invs"] == r["s1_line_invs"] + 1 and
          r["s1b_inv_lines"] > r["s1_inv_lines"],
          f"host_inv {r['s1_host_invs']}->{r['s1b_host_invs']} "
          f"line_inv {r['s1_line_invs']}->{r['s1b_line_invs']}")
    check("hier first launch output matches original emulator",
          Path(old_p).read_bytes() == want_a)
    check("hier patched launch output matches patched emulator",
          Path(new_p).read_bytes() == want_b)
    check("hier host patch refills only the invalidated line at both levels",
          r["s2_l1i_misses"] == r["s1_l1i_misses"] + 1 and
          r["s2_l1i_mem_reqs"] == r["s1_l1i_mem_reqs"] + 1 and
          r["s2_l1i_hits"] > r["s1_l1i_hits"] and
          r["s2_misses"] == r["s1_misses"] + 1 and
          r["s2_fills"] == r["s1_fills"] + 1 and
          r["s2_down_reqs"] == r["s1_down_reqs"] + 1 and
          r["s2_host_invs"] == r["s1b_host_invs"],
          f"l1i misses {r['s1_l1i_misses']}->{r['s2_l1i_misses']} "
          f"l0i misses {r['s1_misses']}->{r['s2_misses']}")
    check("hier L1I-only invalidate (bit2) refills private cache from warm L0",
          r["s2b_invs"] == r["s2_invs"] and
          r["s3_l1i_misses"] == r["s2_l1i_misses"] + code_lines and
          r["s3_l1i_mem_reqs"] == r["s2_l1i_mem_reqs"] + code_lines and
          r["s3_reqs"] == r["s2_reqs"] + code_lines and
          r["s3_hits"] == r["s2_hits"] + code_lines and
          r["s3_misses"] == r["s2_misses"] and
          r["s3_down_reqs"] == r["s2_down_reqs"] and
          Path(l1_p).read_bytes() == want_b,
          f"l1i misses {r['s2_l1i_misses']}->{r['s3_l1i_misses']} "
          f"l0i hits {r['s2_hits']}->{r['s3_hits']} "
          f"code_lines={code_lines}")
    check("hier L0I-only invalidate (bit0) preserves private L1I",
          r["s3b_invs"] == r["s3_invs"] + 1 and
          r["s3b_inv_lines"] > r["s3_inv_lines"] and
          r["s4_l1i_misses"] == r["s3_l1i_misses"] and
          r["s4_l1i_mem_reqs"] == r["s3_l1i_mem_reqs"] and
          r["s4_l1i_hits"] > r["s3_l1i_hits"] and
          r["s4_reqs"] == r["s3_reqs"] and
          r["s4_misses"] == r["s3_misses"] and
          Path(local_p).read_bytes() == want_b,
          f"invs {r['s3_invs']}->{r['s3b_invs']} "
          f"l1i misses {r['s3_l1i_misses']}->{r['s4_l1i_misses']} "
          f"l0i reqs {r['s3_reqs']}->{r['s4_reqs']}")
    check("hier global invalidate (bit1) drops both levels and output exact",
          r["s4b_invs"] == r["s4_invs"] + 1 and
          r["s5_l1i_misses"] == r["s4_l1i_misses"] + code_lines and
          r["s5_l1i_mem_reqs"] == r["s4_l1i_mem_reqs"] + code_lines and
          r["s5_reqs"] == r["s4_reqs"] + code_lines and
          r["s5_misses"] == r["s4_misses"] + code_lines and
          r["s5_fills"] == r["s4_fills"] + code_lines and
          r["s5_down_reqs"] == r["s4_down_reqs"] + code_lines and
          Path(glob_p).read_bytes() == want_b,
          f"l1i misses {r['s4_l1i_misses']}->{r['s5_l1i_misses']} "
          f"l0i misses {r['s4_misses']}->{r['s5_misses']}")
    check("hier L2_CTL invalidate globally drops both levels",
          r["s5b_invs"] == r["s5_invs"] + 1 and
          r["s6_l1i_misses"] == r["s5_l1i_misses"] + code_lines and
          r["s6_l1i_mem_reqs"] == r["s5_l1i_mem_reqs"] + code_lines and
          r["s6_reqs"] == r["s5_reqs"] + code_lines and
          r["s6_misses"] == r["s5_misses"] + code_lines and
          r["s6_down_reqs"] == r["s5_down_reqs"] + code_lines and
          Path(l2_p).read_bytes() == want_b,
          f"invs {r['s5_invs']}->{r['s5b_invs']} "
          f"l1i misses {r['s5_l1i_misses']}->{r['s6_l1i_misses']}")
    for tag in ("s1", "s2", "s3", "s4", "s5", "s6"):
        check_l0i_shape(r, tag, hierarchy=True)
        check_l0i_sums(r, tag)
        check_l1i_shape(r, tag)
    for tag in ("s1b", "s2b", "s3b", "s4b", "s5b"):
        check_l0i_shape(r, tag, hierarchy=True)
        check_l0i_sums(r, tag)
    return sum(cycles)


def run_hier_snoop_case(sim: str, out_dir: str, max_cycles: int) -> int:
    prog, prog_b, target_pc = build_snoop_program()
    ref_a = emu_run(prog, block=1, entry=target_pc)
    ref_b = emu_run(prog_b, block=1, entry=target_pc)
    want_a = int.from_bytes(ref_a.memory[0x1000:0x1004], "little")
    want_b = int.from_bytes(ref_b.memory[0x1000:0x1004], "little")
    if want_a != 0x1111 or want_b != 0x2222:
        raise SystemExit(f"FAIL hier snoop expected {want_a:#x}/{want_b:#x}")
    old_p = os.path.join(out_dir, "l0ihier_snoop_old.bin")
    new_p = os.path.join(out_dir, "l0ihier_snoop_new.bin")
    sc = Script()
    sc.launch(block=1, entry=target_pc)
    sc.dump(0x1000, 4, old_p)
    sc.read_l0i("s1")
    sc.read_l1i("s1")
    sc.launch(block=1, entry=0)
    sc.read_l0i("s2")
    sc.read_l1i("s2")
    sc.launch(block=1, entry=target_pc)
    sc.dump(0x1000, 4, new_p)
    sc.read_l0i("s3")
    sc.read_l1i("s3")
    out, r, cycles = run_script(sim, image_of(prog), sc, "hier_snoop",
                                out_dir, max_cycles)
    old = int.from_bytes(Path(old_p).read_bytes(), "little")
    new = int.from_bytes(Path(new_p).read_bytes(), "little")
    check("hier snoop first target launch returns original value",
          old == want_a, f"{old:#x}")
    check("hier device STG snoop invalidates cached L0I target line",
          r["s2_write_invs"] > r["s1_write_invs"] and
          r["s2_line_invs"] > r["s1_line_invs"] and
          r["s2_inv_lines"] > r["s1_inv_lines"],
          f"write_inv {r['s1_write_invs']}->{r['s2_write_invs']} "
          f"line_inv {r['s1_line_invs']}->{r['s2_line_invs']}")
    check("hier second target launch executes patched instruction exactly",
          new == want_b, f"{new:#x}")
    check("hier snoop patch refills target line at both levels",
          r["s3_l1i_misses"] == r["s2_l1i_misses"] + 1 and
          r["s3_l1i_mem_reqs"] == r["s2_l1i_mem_reqs"] + 1 and
          r["s3_l1i_hits"] > r["s2_l1i_hits"] and
          r["s3_misses"] == r["s2_misses"] + 1 and
          r["s3_fills"] == r["s2_fills"] + 1 and
          r["s3_down_reqs"] == r["s2_down_reqs"] + 1,
          f"l1i misses {r['s2_l1i_misses']}->{r['s3_l1i_misses']} "
          f"l0i misses {r['s2_misses']}->{r['s3_misses']}")
    for tag in ("s1", "s2", "s3"):
        check_l0i_shape(r, tag, hierarchy=True)
        check_l0i_sums(r, tag)
        check_l1i_shape(r, tag)
    return sum(cycles)


def run_hier_fault_case(sim: str, out_dir: str, max_cycles: int) -> int:
    """Hierarchy fetch path preserves the core's illegal-instruction fault."""
    prog, _src = assemble_file("g3_divergence_fault")
    out_dir = os.path.join(out_dir, "hier_fault")
    os.makedirs(out_dir, exist_ok=True)
    img = os.path.join(out_dir, "l0ihier_fault.img")
    write_image(img, image_of(prog))
    proc = subprocess.run(
        [sim, "--image", img, "--grid", "1", "--block", "32",
         "--max-cycles", str(max_cycles)],
        capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = re.search(r"cycles=(\d+) status=0x([0-9a-fA-F]+)", out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL hier fault case could not parse status")
    status = int(m.group(2), 16)
    fm = re.search(r"fault: code=(\d+)", out)
    code = int(fm.group(1)) if fm else -1
    check("hier fault case reports ILLEGAL_INSTRUCTION on hierarchy fetch",
          (status & 0x4) != 0 and code == 1,
          f"status=0x{status:x} code={code} cycles={m.group(1)}")
    return int(m.group(1))


def run_window_check(sim: str, out_dir: str, max_cycles: int) -> int:
    sc = Script()
    sc.lines.append("E")
    sc.w(L0I_CTL, 0x3)
    for field, addr in L0I_FIELDS:
        sc.read(field, addr)
    out, r, _cycles = run_script(sim, bytes(0x1000), sc, "window",
                                 out_dir, max_cycles)
    bad = {k: v for k, v in r.items() if v != 0}
    if bad:
        raise SystemExit(f"FAIL default L0I window reads nonzero: {bad}")
    print(f"PASS l0i default window: {len(L0I_FIELDS)} words zero, "
          f"writes ignored", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=None)
    ap.add_argument("--mode", choices=("opt", "hier", "window"),
                    default="opt")
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=4000000)
    args = ap.parse_args()
    if args.sim is None:
        if args.mode == "hier":
            args.sim = os.path.join(ROOT, "build", "obj_dir_shared_l0i_hier",
                                    "aurora_sim")
        else:
            args.sim = os.path.join(ROOT, "build", "obj_dir_shared_l0i",
                                    "aurora_sim")
    if not (os.path.isfile(args.sim) and os.access(args.sim, os.X_OK)):
        msg = f"L0I simulator not available at {args.sim}"
        if args.skip_if_missing:
            print(f"SKIP l0i_rtl: {msg}")
            return 77
        build_hint = ("AURORA_SHARED_L0I_HIER=1 scripts/build_sim.sh"
                      if args.mode == "hier"
                      else "AURORA_SHARED_L0I=1 scripts/build_sim.sh")
        raise SystemExit(f"FAIL {msg} (run {build_hint})")
    out_dir = os.path.join(ROOT, "build", "l0i_sim")
    os.makedirs(out_dir, exist_ok=True)
    if args.mode == "window":
        return run_window_check(args.sim, out_dir, args.max_cycles)
    if args.mode == "hier":
        total = 0
        total += run_hier_smoke_case(args.sim, out_dir, args.max_cycles,
                                     "vecadd", 32)
        total += run_hier_smoke_case(args.sim, out_dir, args.max_cycles,
                                     "saxpy", 1)
        total += run_hier_coherence_case(args.sim, out_dir, args.max_cycles)
        total += run_hier_snoop_case(args.sim, out_dir, args.max_cycles)
        total += run_hier_fault_case(args.sim, out_dir, args.max_cycles)
        print(f"PASS shared-L0I hierarchy raw RTL test cycles={total}")
        return 0
    total = 0
    total += run_smoke_case(args.sim, out_dir, args.max_cycles,
                            "vecadd", 32)
    total += run_smoke_case(args.sim, out_dir, args.max_cycles,
                            "saxpy", 1)
    total += run_coherence_case(args.sim, out_dir, args.max_cycles)
    total += run_snoop_case(args.sim, out_dir, args.max_cycles)
    print(f"PASS shared-L0I raw RTL test cycles={total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
