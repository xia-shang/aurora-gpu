#!/usr/bin/env python3
"""G5.xd bounded RTL scoped-memory ordering/visibility differential.

Runs on the opt-in weak-memory Verilator build
(``AURORA_WEAK_MEM=1 JOBS=2 scripts/build_sim.sh``; 1 CU x 4 warps,
``build/obj_dir_weakmem/aurora_sim``) and checks:

* all canonical MP / SB / IRIW variants (relaxed, acqrel, fence; CTA, GPU, SYS)
  against the independent bounded store-buffer model in
  ``tests/litmus/weak_model.py`` plus the spec permitted/forbidden sets;
* directed release/acquire and fence message-passing with a consumer spin
  (forbidden flag-before-data outcome must not occur);
* the CTA-vs-GPU fence ordering point: CTA fences use the local CU drain/
  invalidate point (no top-level GPU handshake), GPU/SYS fences use the top
  L2 flush + L1D invalidate handshake;
* scoped class-7 ATOM/RED/ATOMS (32-bit and 64-bit) byte-exact against the
  reference emulator (atomics stay sequentially consistent at device scope);
* a seeded random differential over generated MP/SB/IRIW-style programs
  checked against the independent model's permitted; forbidden sets;
* the illegal scope/order/width/field matrix (code 1) and relaxed-fence
  legal control.

Usage, after the opt-in build::

    python3 tests/run_weakmem_sim.py
    python3 tests/run_weakmem_sim.py --sim build/obj_dir_weakmem/aurora_sim
    python3 tests/run_weakmem_sim.py --sim weak --json build/weakmem.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "tests/litmus"))

from aurora_asm import assembler, emu, isa  # noqa: E402
import corpus  # noqa: E402
import weak_cases  # noqa: E402
import weak_model  # noqa: E402

REGION_BASE = 0x1000
REGION_SIZE = 0x1800
CYCLES_RE = re.compile(r"cycles=(\d+) status=0x([0-9a-fA-F]+)")
FAULT_RE = re.compile(r"fault: code=(\d+)")


def assemble_text(src: str, out_hex: str, out_image: str) -> None:
    src_path = out_hex + ".s"
    Path(src_path).write_text(src)
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src_path,
         "-o", out_hex, "--image", out_image],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def run_sim(sim: str, image: str, block: int, dump: str, trace: str,
            max_cycles: int) -> dict:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles),
           "--dump", dump, "--dump-addr", hex(REGION_BASE),
           "--dump-size", hex(REGION_SIZE), "--perf-trace", trace]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {image}: simulator exited {proc.returncode}")
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse simulator cycle/status line")
    status = int(m.group(2), 16)
    if status & 0x2 == 0 or status & 0x4:
        sys.stderr.write(out)
        raise SystemExit(
            f"FAIL {image}: did not complete cleanly (status=0x{status:x})")
    if not os.path.exists(dump):
        raise SystemExit(f"FAIL simulator did not write dump {dump}")
    perf = json.loads(Path(trace).read_text())
    return {"cycles": int(m.group(1)), "dump": open(dump, "rb").read(),
            "perf": perf, "log": out, "status": status}


def run_sim_fault(sim: str, image: str, block: int,
                  max_cycles: int) -> tuple[int, int, str]:
    cmd = [sim, "--image", image, "--grid", "1", "--block", str(block),
           "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    m = CYCLES_RE.search(out)
    if not m:
        sys.stderr.write(out)
        raise SystemExit("FAIL could not parse simulator cycle/status line")
    status = int(m.group(2), 16)
    fm = FAULT_RE.search(out)
    code = int(fm.group(1)) if fm else -1
    return status, code, out


def u32(data: bytes, addr: int) -> int:
    off = addr - REGION_BASE
    return int.from_bytes(data[off:off + 4], "little")


def mem32(data: bytes | bytearray, addr: int) -> int:
    return int.from_bytes(data[addr:addr + 4], "little")


def check(name: str, condition: bool, detail: str, rows: list[dict]) -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    rows.append({"name": name, "ok": True, "detail": detail})
    print(f"ok   {name}: {detail}")


def scoped_word(op: int, *, scope: int = 1, order: int = 0,
                typ: int = isa.TYP_U32, rd: int = 5, ra: int = 10,
                rb: int = 2, rc: int = 0, imm: int = 0, sat: bool = False,
                rd_uni: bool = False, ra_uni: bool = False,
                rb_uni: bool = False, pred: int = 0, pe: bool = False,
                pi: bool = False) -> int:
    inst = isa.Instruction(
        cls=isa.CLS_SYS, op=op, rd=rd, ra=ra, rb=rb, rc=rc, imm18=imm,
        typ=typ, sat=sat, abs_a=bool(scope & 2), neg_a=bool(scope & 1),
        abs_b=bool(order & 2), neg_b=bool(order & 1),
        rd_uni=rd_uni, ra_uni=ra_uni, rb_uni=rb_uni,
        pe=pe, pi=pi, pred=pred)
    return isa.encode(inst)


def raw_word_program(word: int, name: str) -> str:
    return (
        f"; raw illegal/control word {name}\n"
        "    .text\n"
        f"    .kernel {name}\n"
        f"    .dword 0x{word:016x}\n"
        "    EXIT\n"
    )


def spin_mp_source(style: str, scope: str) -> str:
    if style == "acqrel":
        w_st = f"STG.REL.{scope}"
        r_ld = f"LDG.ACQ.{scope}"
        w_fence = ""
        r_fence = ""
    else:
        w_st = "STG"
        r_ld = "LDG"
        w_fence = f"    MEMBAR.ACQ_REL.{scope}"
        r_fence = w_fence
    writer = [
        "    MOV R10, 0x1000",
        "    MOV R11, 0",
        "    MOV R2, 1",
        "    STG.RELAXED." + scope + " [R10], R2",
    ]
    if w_fence:
        writer.append(w_fence)
    writer += [
        "    MOV R12, 0x1004",
        "    MOV R13, 0",
        f"    {w_st} [R12], R2",
        "    EXIT",
    ]
    consumer = [
        "    MOV R10, 0x1004",
        "    MOV R11, 0",
        "spin:",
        f"    {r_ld} R5, [R10]",
        "    SETP.NE P0, R5, 0",
        "    @P0 BRA ready",
        "    BRA spin",
        "ready:",
    ]
    if r_fence:
        consumer.append(r_fence)
    consumer += [
        "    MOV R12, 0x1000",
        "    MOV R13, 0",
        f"    LDG.RELAXED.{scope} R6, [R12]",
        "    MOV R14, 0x2000",
        "    MOV R15, 0",
        "    STG [R14], R5",
        "    STG [R14+4], R6",
        "    EXIT",
    ]
    return "\n".join([
        f"; directed spin MP style={style} scope={scope}",
        "    .isa v2",
        "    .text",
        f"    .kernel weak_spin_mp_{style}_{scope.lower()}",
        "    S2R R9, %warpid",
        "    SETP.EQ P0, R9, 0",
        "    @P0 BRA role_p",
        "    SETP.EQ P0, R9, 1",
        "    @P0 BRA role_q",
        "    EXIT",
        "role_p:",
        *writer,
        "role_q:",
        *consumer,
        "",
    ])


def scoped_atomic_source(order: str, scope: str) -> str:
    src = (Path(ROOT) / "tests/programs/atomic_sum.s").read_text()
    if ".isa v2" not in src:
        src = src.replace("    .text\n", "    .isa v2\n    .text\n", 1)
    pattern = re.compile(r"\b(ATOM|RED|ATOMS)\.(ADD|MIN|MAX|AND|OR|XOR|EXCH|CAS)\b")

    def repl(match: re.Match[str]) -> str:
        return f"{match.group(1)}.{match.group(2)}.{order}.{scope}"

    return pattern.sub(repl, src)


def atomic64_source(order: str, scope: str) -> str:
    lines = [
        "; scoped 64-bit global/shared atomics (U64, all selectors subset)",
        "    .isa v2",
        "    .text",
        "    .kernel weak_atomic64",
        "    S2R R1, %tid.x",
        "    SHL R2, R1, 3",
        "    MOV R20, 0x2000",
        "    MOV R21, 0",
        "    LEA.64 R22, R20, R2",
        "    MOV R10, 0x1000",
        "    MOV R11, 0",
        "    MOV R6, 1",
        "    MOV R7, 0",
        f"    ATOM.ADD.{order}.{scope}.U64 R4, [R10], R6",
        "    STG.U64 [R22], R4",
        "    MOV R10, 0x1008",
        "    MOV R11, 0",
        f"    ATOM.EXCH.{order}.{scope}.U64 R4, [R10], R6",
        "    STG.U64 [R22+0x100], R4",
        "    MOV R10, 0x1010",
        f"    RED.ADD.{order}.{scope}.U64 [R10], R6",
        "    MOV R12, 0",
        f"    ATOMS.ADD.{order}.{scope}.U64 R4, [R12], R6",
        "    MOV R20, 0x2200",
        "    MOV R21, 0",
        "    LEA.64 R22, R20, R2",
        "    STG.U64 [R22], R4",
        "    EXIT",
        "    .data",
        "    .org 0x1000",
        "    .word 0x00000000, 0x00000001",
        "    .word 0x11111111, 0x22222222",
        "    .word 0x00000000, 0x00000000",
        "    .org 0x2000",
        "    .word 0xdeadbeef, 0xdeadbeef",
    ]
    return "\n".join(lines) + "\n"


def emulate(src: str, *, block: int = 32, memory_size: int = 0x4000,
            max_steps: int = 100000) -> emu.Result:
    program = assembler.assemble(src, filename="<weak:emu>")
    return emu.run(program, grid=(1, 1, 1), block=(block, 1, 1),
                   memory=bytearray(memory_size), max_steps=max_steps)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_weakmem/aurora_sim"))
    ap.add_argument("--max-cycles", default="300000")
    ap.add_argument("--random-seeds", type=int, default=12)
    ap.add_argument("--skip-canonical", action="store_true",
                    help="debug helper: skip the 27-case canonical section")
    ap.add_argument("--skip-spin", action="store_true",
                    help="debug helper: skip the directed spin/fence section")
    ap.add_argument("--skip-atomics", action="store_true",
                    help="debug helper: skip scoped atomic differentials")
    ap.add_argument("--skip-random", action="store_true",
                    help="debug helper: skip seeded random differentials")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)

    if not os.path.exists(args.sim):
        raise SystemExit(f"FAIL optimised weak-memory simulator not found: "
                         f"{args.sim} (run AURORA_WEAK_MEM=1 JOBS=2 "
                         f"scripts/build_sim.sh)")
    build = os.path.join(ROOT, "build", "weakmem-regression")
    os.makedirs(build, exist_ok=True)
    rows: list[dict] = []

    # -- canonical MP / SB / IRIW variants ----------------------------------
    weak_witnesses = []
    for test_name in (() if args.skip_canonical else ("mp", "sb", "iriw")):
        test = corpus.TESTS_BY_NAME[test_name]
        for style in ("relaxed", "acqrel", "fence"):
            for scope in weak_model.SCOPES:
                case = weak_model.canonical_case(test_name, style, scope)
                name = f"litmus_{test_name}_{style}_{scope.lower()}"
                src = weak_cases.emit_source(case)
                hex_path = os.path.join(build, name + ".hex")
                img = os.path.join(build, name + ".img")
                assemble_text(src, hex_path, img)
                roles = len(case.threads)
                result = run_sim(
                    args.sim, img, 32 * roles,
                    os.path.join(build, name + ".out"),
                    os.path.join(build, name + ".json"),
                    int(args.max_cycles))
                outcome = tuple(
                    u32(result["dump"], weak_cases.RESULT_BASE + 4 * i)
                    for i in range(case.outcome_words))
                permitted = weak_model.permitted_outcomes(case, "weak")
                forbidden = weak_model.forbidden_outcomes(case, "weak")
                spec = corpus.Variant(test, scope, style)
                spec_reason = corpus.check_outcome(spec, outcome, model="weak")
                check(name,
                      outcome in permitted and outcome not in forbidden and
                      spec_reason is None,
                      f"outcome={outcome} permitted={sorted(permitted)} "
                      f"cycles={result['cycles']} spec={spec_reason or 'ok'}",
                      rows)
                if outcome in test.weak_outcomes:
                    weak_witnesses.append((name, outcome))
                if test_name == "sb" and style == "relaxed":
                    check(f"{name}_weak", outcome == (0, 0),
                          f"store-buffering weak-only outcome {outcome}",
                          rows)
                if test_name == "mp" and style in ("acqrel", "fence"):
                    check(f"{name}_forbidden_absent", outcome != (1, 0),
                          f"forbidden (1,0) not observed; outcome={outcome}",
                          rows)
                if test_name == "iriw":
                    check(f"{name}_agreement", outcome != (1, 0, 1, 0),
                          f"single-L1/L2 slice forbids disagreement; "
                          f"outcome={outcome}", rows)
                ref = emulate(src, block=32 * roles)
                if not ref.ok:
                    check(f"{name}_emulator", False,
                          f"emulator fault {ref.fault}", rows)
                else:
                    emu_outcome = tuple(
                        mem32(ref.memory,
                              weak_cases.RESULT_BASE + 4 * i)
                        for i in range(case.outcome_words))
                    emu_permitted = weak_model.permitted_outcomes(case, "sc")
                    emu_spec = corpus.check_outcome(spec, emu_outcome,
                                                    model="sc")
                    check(f"{name}_emulator",
                          emu_outcome in emu_permitted and
                          emu_spec is None,
                          f"emulator SC outcome={emu_outcome} "
                          f"cycles/steps={ref.instructions} "
                          f"spec={emu_spec or 'ok'}", rows)

    if not args.skip_canonical:
        check("weak-only witness observed", bool(weak_witnesses),
              f"observed weak-only outcomes: {weak_witnesses}", rows)

    # -- directed spin message passing + CTA-vs-GPU fence ordering ----------
    if not args.skip_spin:
        fence_perf = {}
        for style in ("acqrel", "fence"):
            for scope in weak_model.SCOPES:
                name = f"spin_{style}_{scope.lower()}"
                src = spin_mp_source(style, scope)
                hex_path = os.path.join(build, name + ".hex")
                img = os.path.join(build, name + ".img")
                assemble_text(src, hex_path, img)
                result = run_sim(
                    args.sim, img, 64,
                    os.path.join(build, name + ".out"),
                    os.path.join(build, name + ".json"),
                    int(args.max_cycles))
                outcome = (u32(result["dump"], 0x2000),
                           u32(result["dump"], 0x2004))
                check(name, outcome == (1, 1),
                      f"spin MP outcome={outcome} cycles={result['cycles']}",
                      rows)
                if style == "fence":
                    fence_perf[scope] = result
        cta = fence_perf["CTA"]
        gpu = fence_perf["GPU"]
        cta_ops = cta["perf"].get("metrics", {}).get(
            "smsp__membar_gpu_ops", 0)
        gpu_ops = gpu["perf"].get("metrics", {}).get(
            "smsp__membar_gpu_ops", 0)
        cta_wait = cta["perf"].get("metrics", {}).get(
            "smsp__membar_gpu_wait_cycles", 0)
        gpu_wait = gpu["perf"].get("metrics", {}).get(
            "smsp__membar_gpu_wait_cycles", 0)
        check("fence_cta_local_ordering_point",
              cta_ops == 0 and cta_wait == 0,
              f"CTA fence ops={cta_ops} wait={cta_wait} cycles={cta['cycles']}",
              rows)
        check("fence_gpu_top_handshake",
              gpu_ops >= 2 and gpu_wait > 0,
              f"GPU fence ops={gpu_ops} wait={gpu_wait} cycles={gpu['cycles']}",
              rows)
        check("fence_cta_vs_gpu_distinct",
              cta_ops < gpu_ops and cta_wait < gpu_wait,
              f"CTA ops={cta_ops}/wait={cta_wait} vs GPU "
              f"ops={gpu_ops}/wait={gpu_wait} (cycles "
              f"{cta['cycles']}/{gpu['cycles']})",
              rows)

    # -- class-7 scoped atomics (device-scope SC, byte-exact emulator) ------
    if not args.skip_atomics:
        for order, scope in (("ACQ_REL", "GPU"), ("RELAXED", "CTA"),
                             ("REL", "SYS"), ("ACQ", "GPU")):
            name = f"atomic32_{order.lower()}_{scope.lower()}"
            src = scoped_atomic_source(order, scope)
            hex_path = os.path.join(build, name + ".hex")
            img = os.path.join(build, name + ".img")
            assemble_text(src, hex_path, img)
            result = run_sim(
                args.sim, img, 32,
                os.path.join(build, name + ".out"),
                os.path.join(build, name + ".json"),
                int(args.max_cycles))
            ref = emulate(src, block=32)
            if not ref.ok:
                raise SystemExit(f"FAIL emulator {name}: {ref.fault}")
            mismatches = 0
            for off in range(0, 0x1500, 4):
                addr = REGION_BASE + off
                if u32(result["dump"], addr) != mem32(ref.memory, addr):
                    mismatches += 1
            check(name, mismatches == 0,
                  f"1,344-word region mismatches={mismatches} "
                  f"cycles={result['cycles']}", rows)

        name = "atomic64_scoped"
        src = atomic64_source("ACQ_REL", "GPU")
        hex_path = os.path.join(build, name + ".hex")
        img = os.path.join(build, name + ".img")
        assemble_text(src, hex_path, img)
        result = run_sim(
            args.sim, img, 32,
            os.path.join(build, name + ".out"),
            os.path.join(build, name + ".json"),
            int(args.max_cycles))
        ref = emulate(src, block=32, memory_size=0x4000)
        if not ref.ok:
            raise SystemExit(f"FAIL emulator {name}: {ref.fault}")
        mismatches = 0
        for off in range(0, 0x1300, 4):
            addr = REGION_BASE + off
            if u32(result["dump"], addr) != mem32(ref.memory, addr):
                mismatches += 1
        check(name, mismatches == 0,
              f"64-bit scoped atomics mismatches={mismatches} "
              f"cycles={result['cycles']}", rows)

    # -- seeded random differential -----------------------------------------
    if not args.skip_random:
        for seed in range(args.random_seeds):
            case = weak_cases.random_case(seed)
            name = case.name
            src = weak_cases.emit_source(case)
            hex_path = os.path.join(build, name + ".hex")
            img = os.path.join(build, name + ".img")
            assemble_text(src, hex_path, img)
            result = run_sim(
                args.sim, img, 32 * len(case.threads),
                os.path.join(build, name + ".out"),
                os.path.join(build, name + ".json"),
                int(args.max_cycles))
            outcome = tuple(
                u32(result["dump"], weak_cases.RESULT_BASE + 4 * i)
                for i in range(case.outcome_words))
            permitted = weak_model.permitted_outcomes(case, "weak")
            forbidden = weak_model.forbidden_outcomes(case, "weak")
            check(name,
                  outcome in permitted and outcome not in forbidden,
                  f"outcome={outcome} permitted={sorted(permitted)} "
                  f"cycles={result['cycles']}", rows)
            ref = emulate(src, block=32 * len(case.threads))
            if not ref.ok:
                check(f"{name}_emulator", False, f"fault {ref.fault}", rows)
            else:
                emu_outcome = tuple(
                    mem32(ref.memory, weak_cases.RESULT_BASE + 4 * i)
                    for i in range(case.outcome_words))
                emu_permitted = weak_model.permitted_outcomes(case, "sc")
                check(f"{name}_emulator",
                      emu_outcome in emu_permitted and
                      emu_outcome not in forbidden,
                      f"emulator outcome={emu_outcome} "
                      f"permitted_sc={sorted(emu_permitted)}", rows)

    # -- illegal matrix + legal relaxed fence control -----------------------
    illegal = {
        "ldg_scope3": scoped_word(16, scope=3),
        "ldg_sat": scoped_word(16, sat=True),
        "ldg_order_rel": scoped_word(16, order=2),
        "ldg_order_acqrel": scoped_word(16, order=3),
        "stg_order_acq": scoped_word(17, order=1, rd=0, rb=2),
        "stg_order_acqrel": scoped_word(17, order=3, rd=0, rb=2),
        "stg_rd_nonzero": scoped_word(17, rd=4, rb=2),
        "stg_rc_nonzero": scoped_word(17, rd=0, rc=3, rb=2),
        "ldg_rd_uni": scoped_word(16, rd_uni=True),
        "ldg_rc_nonzero": scoped_word(16, rc=2),
        "ldg_width_u8": scoped_word(16, typ=isa.TYP_U8),
        "ldg_width_u16": scoped_word(16, typ=isa.TYP_U16),
        "ldg_width_u64_unsupported": scoped_word(16, typ=isa.TYP_U64),
        "stg_width_u8": scoped_word(17, typ=isa.TYP_U8, rd=0, rb=2),
        "stg_width_u64_unsupported": scoped_word(
            17, typ=isa.TYP_U64, rd=0, rb=2),
        "stg_width_128": scoped_word(17, typ=isa.TYP_128, rd=0, rb=2),
        "atom_scope3": scoped_word(18, scope=3, rd=4, rb=2, rc=0),
        "atom_sat_s64": scoped_word(18, typ=isa.TYP_U64, sat=True,
                                     rd=4, rb=6, imm=3),
        "atom_offset_nonzero": scoped_word(18, imm=8, rd=4, rb=2),
        "atom_width_u8": scoped_word(18, typ=isa.TYP_U8, rd=4, rb=2),
        "atom_width_u16": scoped_word(18, typ=isa.TYP_U16, rd=4, rb=2),
        "atom_width_128": scoped_word(18, typ=isa.TYP_128, rd=4, rb=2),
        "atom_rd_uni": scoped_word(18, rd_uni=True, rd=4, rb=2),
        "red_rd_nonzero": scoped_word(19, rd=4, rb=2),
        "red_rd_uni": scoped_word(19, rd_uni=True, rd=0, rb=2),
        "atoms_rd_uni": scoped_word(20, rd_uni=True, rd=4, rb=2),
        "atoms_width_u8": scoped_word(20, typ=isa.TYP_U8, rd=4, rb=2),
        "membar_scope3": isa.encode(
            cls=isa.CLS_CTRL, op=6, imm18=3),
        "membar_reserved": isa.encode(
            cls=isa.CLS_CTRL, op=6, imm18=1 | (1 << 5)),
        "membar_typ": isa.encode(
            cls=isa.CLS_CTRL, op=6, imm18=0, typ=1),
    }
    for name, word in illegal.items():
        src = raw_word_program(word, "ill_" + name)
        hex_path = os.path.join(build, "ill_" + name + ".hex")
        img = os.path.join(build, "ill_" + name + ".img")
        assemble_text(src, hex_path, img)
        status, code, _log = run_sim_fault(args.sim, img, 32, 5000)
        check("illegal_" + name,
              (status & 0x4) != 0 and code == 1,
              f"fault code={code} status=0x{status:x}", rows)
        # The G1.4 SC reference emulator deliberately accepts sub-word/64-bit/
        # 128-bit scoped LDG/STG widths (docs/16 §7.3), while the opt-in RTL
        # weak slice restricts load/store widths to 32 bits.  Compare the
        # emulator for the scope/order/field/atomic/barrier faults it also
        # rejects; the RTL still checks the full width matrix in every case.
        if not name.startswith(("ldg_width_", "stg_width_")):
            ref = emulate(src, block=32, max_steps=10000)
            check("illegal_" + name + "_emulator",
                  (not ref.ok) and ref.fault is not None and
                  ref.fault.code == 1,
                  f"emulator ok={ref.ok} fault="
                  f"{getattr(ref.fault, 'code', -1)}", rows)

    # Legal relaxed fence is a no-op ordering point and must complete cleanly.
    legal_fence = isa.encode(
        cls=isa.CLS_CTRL, op=6, imm18=1 | (1 << 3))
    src = raw_word_program(legal_fence, "legal_membar_relaxed")
    hex_path = os.path.join(build, "legal_membar_relaxed.hex")
    img = os.path.join(build, "legal_membar_relaxed.img")
    assemble_text(src, hex_path, img)
    result = run_sim(args.sim, img, 32,
                     os.path.join(build, "legal_membar_relaxed.out"),
                     os.path.join(build, "legal_membar_relaxed.json"),
                     5000)
    check("legal_membar_relaxed", result["cycles"] > 0,
          f"legal RELAXED fence completed in {result['cycles']} cycles",
          rows)
    ref = emulate(src, block=32, max_steps=10000)
    check("legal_membar_relaxed_emulator", ref.ok,
          f"emulator legal RELAXED fence ok={ref.ok}", rows)

    print(f"\nPASS G5.xd weak-memory RTL slice: {len(rows)} checks, "
          f"{len(weak_witnesses)} weak-only canonical outcome(s)")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"checks": rows}, indent=2) + "\n")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
