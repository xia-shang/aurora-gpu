#!/usr/bin/env python3
"""A3.2 opt-in scalar/uniform datapath and export-bus RTL differential.

Runs ``tests/programs/scalar_uniform_export.s`` on the opt-in scalar/export
RTL model (``AURORA_SCALAR_EXPORT=1 scripts/build_sim.sh``) and checks:

* output words are byte-exact vs the reference emulator;
* the export BSS ring records (meta/value), ordering and coplanar counters
  read from the disjoint ``0x2480..0x24dc`` window are exact;
* host control validation rejects unsupported modes and malformed REC_SEL/POP
  writes loudly (sticky fault, count, last code/reject) and clear resets ring
  and evidence while preserving the requested enable bit;
* the disabled-bus instruction path faults with ISA code 8;
* the default build (when supplied) rejects the extension with fault code 1
  and reads zero from the scalar window;
* a two-warp kernel exercises export arbitration and per-warp tags.

Usage:
    python3 tests/run_scalar_export_sim.py
    python3 tests/run_scalar_export_sim.py --sim build/obj_dir_scalar/aurora_sim_scalar \
        --default-sim build/obj_dir/aurora_sim
    python3 tests/run_scalar_export_sim.py --skip-if-missing  # CTest skip (77)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))

from aurora_asm import assembler, emu  # noqa: E402

SCALAR = {
    "BASE": 0x2480, "CAP": 0x2480, "CFG": 0x2484, "CTL": 0x2488,
    "STATUS": 0x248c, "ACCEPTED": 0x2490, "POPPED": 0x2494,
    "OCCUPANCY": 0x2498, "STALLS": 0x249c, "REJECTS": 0x24a0,
    "FAULTS": 0x24a4, "LAST_FAULT": 0x24a8, "LAST_REJECT": 0x24ac,
    "INSTS": 0x24b0, "READS": 0x24b4, "EXPORTS": 0x24b8,
    "EXPORT_STALLS": 0x24bc, "INST_REJECTS": 0x24c0,
    "LAST_INFO": 0x24c4, "HEAD": 0x24c8, "TAIL": 0x24cc,
    "REC_SEL": 0x24d0, "REC_META": 0x24d4, "REC_VALUE": 0x24d8,
    "POP": 0x24dc, "END": 0x24e0,
}

CYCLES_RE = re.compile(r"script: kernel done in (\d+) cycles")
RG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok   {name}: {detail}")


def assemble_source(src_text: str, image: str) -> None:
    build = os.path.dirname(image)
    os.makedirs(build, exist_ok=True)
    src = image + ".s"
    with open(src, "w", encoding="utf-8") as fh:
        fh.write(src_text)
    subprocess.check_call(
        [sys.executable, "-m", "aurora_asm.assembler", src,
         "-o", image + ".hex", "--image", image, "--isa", "v2"],
        cwd=ROOT, env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "sw")))


def emulate_source(src_text: str, image: str, block: int):
    assemble_source(src_text, image)
    prog = assembler.assemble_file(image + ".s")
    mem = bytearray(0x4000)
    res = emu.run(prog, grid=(1, 1, 1), block=(block, 1, 1), memory=mem)
    if not res.ok:
        raise SystemExit(f"FAIL emulator source: {res.fault}")
    return res


class Script:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.reads: list[int] = []

    def w(self, addr: int, value: int) -> None:
        self.lines.append(f"W 0x{addr:x} 0x{value:x}")

    def r(self, addr: int) -> None:
        self.lines.append(f"RG 0x{addr:x}")
        self.reads.append(addr)


def run_script_sim(sim: str, image: str, script: Script, tag: str,
                   dump: str | None = None, dump_addr: int = 0,
                   dump_size: int = 0, max_cycles: int = 200000,
                   allow_fault_exit: bool = False):
    path = os.path.join(ROOT, "build", f"scalar_{tag}.script")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(script.lines) + "\n")
    cmd = [sim, "--image", image, "--script", path,
           "--max-cycles", str(max_cycles)]
    if dump is not None:
        cmd += ["--dump", dump, "--dump-addr", hex(dump_addr),
                "--dump-size", hex(dump_size)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 and not (allow_fault_exit and
                                     proc.returncode == 2):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {tag}: sim exit {proc.returncode}")
    regs = []
    for m in RG_RE.finditer(out):
        regs.append((int(m.group(1), 16), int(m.group(2), 16)))
    if len(regs) != len(script.reads):
        sys.stderr.write(out)
        raise SystemExit(f"FAIL {tag}: expected {len(script.reads)} RG lines, "
                         f"got {len(regs)}")
    values = []
    for (addr, val), want in zip(regs, script.reads):
        if addr != want:
            sys.stderr.write(out)
            raise SystemExit(f"FAIL {tag}: RG order addr 0x{addr:x} != 0x{want:x}")
        values.append(val)
    m = CYCLES_RE.search(out)
    cycles = int(m.group(1)) if m else None
    return values, out, cycles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.path.join(
        ROOT, "build/obj_dir_scalar/aurora_sim_scalar"))
    ap.add_argument("--default-sim", default=os.path.join(
        ROOT, "build/obj_dir/aurora_sim"))
    ap.add_argument("--skip-if-missing", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=200000)
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        msg = f"opt-in scalar simulator missing: {args.sim}"
        if args.skip_if_missing:
            print(f"SKIP scalar_export_sim_rtl: {msg}")
            return 77
        raise SystemExit(f"FAIL: {msg}")

    build = os.path.join(ROOT, "build")
    os.makedirs(build, exist_ok=True)

    # ---- primary corpus, block 32 (one warp, deterministic order) --------
    src_path = os.path.join(ROOT, "tests/programs/scalar_uniform_export.s")
    src = open(src_path, encoding="utf-8").read()
    image = os.path.join(build, "scalar_uniform_export.img")
    ref = emulate_source(src, image, 32)
    want_words = [int.from_bytes(ref.memory[0x2000 + 4 * i:0x2004 + 4 * i],
                                 "little") for i in range(8)]
    if want_words[:4] != [0x1F80, 0x03F0, 0x00FC, 0x0055]:
        raise SystemExit(f"FAIL reference words {want_words}")
    expected_exports = ref.exports
    check("emulator export trace", len(expected_exports) == 4,
          f"{expected_exports}")

    s = Script()
    s.lines.append("L 0 1 32 0 0")
    for name in ("CAP", "CFG", "CTL", "STATUS", "ACCEPTED", "POPPED",
                 "OCCUPANCY", "STALLS", "REJECTS", "FAULTS", "LAST_FAULT",
                 "LAST_REJECT", "INSTS", "READS", "EXPORTS",
                 "EXPORT_STALLS", "INST_REJECTS", "LAST_INFO", "HEAD",
                 "TAIL"):
        s.r(SCALAR[name])
    for i in range(len(expected_exports)):
        s.w(SCALAR["REC_SEL"], i)
        s.r(SCALAR["REC_META"])
        s.r(SCALAR["REC_VALUE"])
    # Pop one ring record.
    s.w(SCALAR["POP"], 1)
    s.r(SCALAR["POPPED"])
    s.r(SCALAR["OCCUPANCY"])
    s.r(SCALAR["HEAD"])
    # Unsupported mode 1 and reserved bits reject CTL writes loudly.
    s.w(SCALAR["CTL"], 2)
    s.r(SCALAR["FAULTS"])
    s.r(SCALAR["LAST_FAULT"])
    s.r(SCALAR["LAST_REJECT"])
    s.r(SCALAR["CTL"])
    s.r(SCALAR["STATUS"])
    # Reserved CTL bits reject too and preserve the active configuration.
    s.w(SCALAR["CTL"], 0x10)
    s.r(SCALAR["FAULTS"])
    s.r(SCALAR["LAST_FAULT"])
    s.r(SCALAR["LAST_REJECT"])
    # Out-of-range REC_SEL rejects (16 does not fit the 4-bit selector).
    s.w(SCALAR["REC_SEL"], 16)
    s.r(SCALAR["FAULTS"])
    s.r(SCALAR["LAST_FAULT"])
    s.r(SCALAR["LAST_REJECT"])
    s.r(SCALAR["REC_SEL"])
    # Malformed POP (reserved bits) rejects.
    s.w(SCALAR["POP"], 2)
    s.r(SCALAR["FAULTS"])
    s.r(SCALAR["LAST_FAULT"])
    s.r(SCALAR["LAST_REJECT"])
    # Valid clear write keeps enable=1 and resets ring/counters/faults.
    s.w(SCALAR["CTL"], 9)
    s.r(SCALAR["CTL"])
    s.r(SCALAR["STATUS"])
    s.r(SCALAR["ACCEPTED"])
    s.r(SCALAR["POPPED"])
    s.r(SCALAR["OCCUPANCY"])
    s.r(SCALAR["FAULTS"])

    dump = os.path.join(build, "scalar_uniform_export.out")
    vals, out, cycles = run_script_sim(args.sim, image, s, "opt_in",
                                       dump=dump, dump_addr=0x2000,
                                       dump_size=0x20,
                                       max_cycles=args.max_cycles)
    it = iter(vals)

    def take(name: str, want=None):
        got = next(it)
        if want is not None and got != want:
            sys.stderr.write(out + "\n")
            raise SystemExit(f"FAIL scalar {name}: got 0x{got:x} "
                             f"want 0x{want:x}")
        print(f"ok   scalar {name}: 0x{got:08x}")
        return got

    # CAP/CFG geometry for the default 1-CU scalar profile.
    take("CAP", (1 << 24) | (2 << 16) | (16 << 8) | 1)
    take("CFG", (1 << 24) | (8 << 16) | (16 << 8) | 1)
    take("CTL", 1)
    take("STATUS", 0x00000401)   # occupancy 4, empty=0, full=0, enable=1
    take("ACCEPTED", 4)
    take("POPPED", 0)
    take("OCCUPANCY", 4)
    take("STALLS", 0)
    take("REJECTS", 0)
    take("FAULTS", 0)
    take("LAST_FAULT", 0)
    take("LAST_REJECT", 0)
    take("INSTS", 9)
    take("READS", 9)
    take("EXPORTS", 4)
    take("EXPORT_STALLS", 0)
    take("INST_REJECTS", 0)
    take("LAST_INFO", (1 << 31) | (1 << 25) | (31 << 20) | 0x1004)
    take("HEAD", 0)
    take("TAIL", 4)
    for i, (warp, tag, value) in enumerate(expected_exports):
        meta = next(it)
        val = next(it)
        want_meta = ((i & 0xFF) << 24) | (0 << 20) | ((warp & 0xF) << 16) | \
            (tag & 0xFFFF)
        if meta != want_meta or val != value:
            raise SystemExit(
                f"FAIL export record {i}: meta=0x{meta:08x} "
                f"value=0x{val:08x} want meta=0x{want_meta:08x} "
                f"value=0x{value:08x}")
        print(f"ok   export record {i}: meta=0x{meta:08x} value=0x{val:08x}")
    # Pop one ring record.
    take("POPPED", 1)
    take("OCCUPANCY", 3)
    take("HEAD", 1)
    # Unsupported mode 1 rejects loudly.
    take("FAULTS", 1)
    take("LAST_FAULT", 0x101)
    take("LAST_REJECT", 2)
    take("CTL", 1)
    take("STATUS", 0x00000309)
    # Reserved CTL bits reject and preserve configuration (same host code 1).
    take("FAULTS", 2)
    take("LAST_FAULT", 0x101)
    take("LAST_REJECT", 0x10)
    # Out-of-range REC_SEL rejects (16 does not fit the 4-bit selector).
    take("FAULTS", 3)
    take("LAST_FAULT", 0x102)
    take("LAST_REJECT", 16)
    take("REC_SEL", 3)
    # Malformed POP (reserved bits) rejects.
    take("FAULTS", 4)
    take("LAST_FAULT", 0x103)
    take("LAST_REJECT", 2)
    # Valid clear write keeps enable=1 and resets ring/counters/faults.
    take("CTL", 1)
    take("STATUS", 0x11)
    take("ACCEPTED", 0)
    take("POPPED", 0)
    take("OCCUPANCY", 0)
    take("FAULTS", 0)

    # Memory outputs word-exact vs emulator.
    got_words = open(dump, "rb").read()
    for i in range(8):
        word = int.from_bytes(got_words[4 * i:4 * i + 4], "little")
        if word != want_words[i]:
            raise SystemExit(f"FAIL scalar output word {i}: 0x{word:08x} "
                             f"!= 0x{want_words[i]:08x}")
    check("corpus memory word-exact", True, f"8 words, {cycles} grid cycles")

    # ---- disabled export bus faults with code 8 ---------------------------
    neg = Script()
    neg.w(SCALAR["CTL"], 0)
    neg.lines += [
        "W 0x10 0", "W 0x14 0", "W 0x18 1", "W 0x1c 32", "W 0x20 0",
        "W 0x0c 3",
        "Y 0x08 0x4 0x4 100000",
    ]
    neg.r(0x1424)  # CU_FAULT: code in [23:16], valid bit0
    neg.r(SCALAR["EXPORTS"])
    neg.r(SCALAR["INST_REJECTS"])
    neg.r(SCALAR["LAST_INFO"])
    negv, negout, _ = run_script_sim(args.sim, image, neg, "disabled",
                                      max_cycles=args.max_cycles,
                                      allow_fault_exit=True)
    fault = negv[0]
    check("disabled bus faults ISA code 8", (fault & 1) == 1 and
          ((fault >> 16) & 0xFF) == 8, f"CU_FAULT=0x{fault:08x}")
    check("disabled bus exports zero", negv[1] == 0, f"exports={negv[1]}")
    check("disabled bus reject counter", negv[2] == 1,
          f"inst_rejects={negv[2]}")
    check("disabled bus last info reject", ((negv[3] >> 25) & 3) == 2,
          f"last_info=0x{negv[3]:08x}")

    # ---- default build rejects extension and reads zero window -----------
    if os.path.exists(args.default_sim):
        d = Script()
        d.r(SCALAR["CAP"])
        d.r(SCALAR["CFG"])
        d.lines += [
            "W 0x10 0", "W 0x14 0", "W 0x18 1", "W 0x1c 32", "W 0x20 0",
            "W 0x0c 3",
            "Y 0x08 0x4 0x4 100000",
        ]
        d.r(0x1424)
        dv, dout, _ = run_script_sim(args.default_sim, image, d, "default",
                                      max_cycles=args.max_cycles,
                                      allow_fault_exit=True)
        check("default window reads zero", dv[0] == 0 and dv[1] == 0,
              f"CAP=0x{dv[0]:x} CFG=0x{dv[1]:x}")
        check("default build faults extension code 1",
              (dv[2] & 1) == 1 and ((dv[2] >> 16) & 0xFF) == 1,
              f"CU_FAULT=0x{dv[2]:08x}")
    else:
        print(f"skip default build check: missing {args.default_sim}")

    # ---- two-warp export corpus (arbitration + per-warp tags) -------------
    two_src = """
        .isa v2
        .text
        .kernel scalar_export_two
        S2R R1, %warpgid
        MOV.U UR1, 0x20
        UADD UR2, UR1, 1
        SETP.EQ P0, R1, 0
        @P0 BRA exp2_w0
        UEXP UR2, 0x22
        BRA exp2_done
    exp2_w0:
        UEXP UR1, 0x11
    exp2_done:
        EXIT
    """
    img2 = os.path.join(build, "scalar_export_two.img")
    ref2 = emulate_source(two_src, img2, 64)
    s2 = Script()
    s2.lines.append("L 0 1 64 0 0")
    s2.r(SCALAR["ACCEPTED"])
    s2.r(SCALAR["OCCUPANCY"])
    s2.r(SCALAR["INSTS"])
    s2.r(SCALAR["EXPORTS"])
    for i in range(2):
        s2.w(SCALAR["REC_SEL"], i)
        s2.r(SCALAR["REC_META"])
        s2.r(SCALAR["REC_VALUE"])
    v2, out2, cycles2 = run_script_sim(args.sim, img2, s2, "two_warp",
                                       max_cycles=args.max_cycles)
    check("two-warp accepted 2", v2[0] == 2 and v2[1] == 2,
          f"accepted={v2[0]} occupancy={v2[1]}")
    check("two-warp scalar insts", v2[2] == 2 and v2[3] == 2,
          f"insts={v2[2]} exports={v2[3]} cycles={cycles2}")
    got_records = []
    for i in range(2):
        meta, val = v2[4 + 2 * i], v2[5 + 2 * i]
        got_records.append(((meta >> 16) & 0xF, meta & 0xFFFF, val,
                            (meta >> 24) & 0xFF, (meta >> 20) & 0xF))
    want_sorted = sorted((warp, tag, value)
                         for warp, tag, value in ref2.exports)
    got_sorted = sorted((warp, tag, value)
                        for warp, tag, value, _, _ in got_records)
    check("two-warp records match emulator", got_sorted == want_sorted,
          f"got={got_records} want={want_sorted}")
    check("two-warp sequence order", [r[3] for r in got_records] == [0, 1],
          f"seqs={[r[3] for r in got_records]}")
    check("two-warp single CU field", all(r[4] == 0 for r in got_records),
          f"cus={[r[4] for r in got_records]}")

    print("\nPASS scalar_export_sim_rtl: scalar/uniform corpus exact, "
          "export ring/evidence exact, host mode/malformed rejection, "
          "disabled-bus fault 8, default rejection, two-warp arbitration")
    return 0


if __name__ == "__main__":
    sys.exit(main())
