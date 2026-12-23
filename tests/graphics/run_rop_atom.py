#!/usr/bin/env python3
"""G6.5j.4b raw host-window differential for opt-in ROP atomics.

Runs against a full simulator built with ``AURORA_ROP_ATOM=1
scripts/build_sim.sh`` (default ``build/obj_dir_rop_atom/aurora_sim``). Jobs
are driven through the existing host ROP window with the optional ``O`` tokens
68/69 carrying raw ``ROP_ATOM_CTL``/``ROP_ATOM_OP``; the script reads the
disjoint ``ROP_ATOM_*`` window (``0x2540..0x258c``) and compares the full
128 KiB dumped image, passed/fault and every per-job counter against the
independent model in ``tests/test_rop_model.py``. Covers all atomic ops and
formats, byte masks, CAS, group line buffering/hazards, tails/OOR/depth-stencil
strict serial fallback, unsupported-format/MSAA/clear/resolve/MRT/alpha serial
fallback and reserved/invalid fault-3 rejects.

On a default build (``ROP_ATOM_CFG.bit0 = 0``) the script verifies that the
window reads zero, writes are ignored (mode 1/op fields do not change a job's
serial result or counters), and default jobs remain byte-exact against the
model, then exits 77 (or 0 with ``--default-ok``).

Usage:
  PYTHONPATH=sw:tests python3 tests/graphics/run_rop_atom.py \
      --sim build/obj_dir_rop_atom/aurora_sim
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
from dataclasses import replace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "tests", "rop"))

import run_atom as atom  # noqa: E402
from test_rop_model import (  # noqa: E402
    ATOM_ADD,
    ATOM_AND,
    ATOM_CAS,
    ATOM_FORMAT_R32_UINT,
    ATOM_FORMAT_R16_UINT,
    ATOM_FORMAT_R32_SINT,
    ATOM_FORMAT_R16_SINT,
    ATOM_FORMAT_RGBA16F,
    ATOM_FORMAT_RGBA8_UINT,
    ATOM_MODE_OFF,
    ATOM_MODE_ON,
    ATOM_MAX,
    ATOM_MIN,
    ATOM_OR,
    ATOM_XOR,
    COLOR_RGB10A2,
    DEPTH_D24S8,
    DEPTH_D32,
    DEPTH_LESS,
    FAULT_NONE,
    FAULT_UNSUPPORTED,
    Fragment,
    RopConfig,
    run_rop,
    write_fragments,
    write_msaa_fragments,
)

COUNT_ADDR = 0x1E800
EXIT_CODE = 0x1F800
MEM_DUMP_BYTES = atom.MEM_BYTES
ATOM_REGS = [
    ("cfg", 0x2540), ("ctl", 0x2544), ("op", 0x2548),
    ("jobs", 0x254C), ("fast_jobs", 0x2550), ("groups", 0x2554),
    ("fast_frags", 0x2558), ("serial_frags", 0x255C),
    ("fallback_jobs", 0x2560), ("fallback_frags", 0x2564),
    ("line_loads", 0x2568), ("line_hits", 0x256C),
    ("line_writes", 0x2570), ("hazard_groups", 0x2574),
    ("collisions", 0x2578), ("updates", 0x257C),
    ("mask_skips", 0x2580), ("cas_ok", 0x2584),
    ("cas_fail", 0x2588), ("rejects", 0x258C),
]
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def build_base(case: atom.Case) -> bytearray:
    base = atom.initial_memory()
    if case.samples >= 4:
        write_msaa_fragments(base, atom.FRAG_BASE, case.fragments,
                             case.samples)
    else:
        write_fragments(base, atom.FRAG_BASE, case.fragments)
    struct.pack_into("<I", base, COUNT_ADDR, len(case.fragments))
    struct.pack_into("<II", base, EXIT_CODE, 0, 0x30C00000)
    return base


def raw_ctl_op(case: atom.Case) -> tuple[int, int]:
    ctl = (case.atom_mode & 0x3) | (0x4 if case.atom_reserved else 0)
    op = (case.atom_format & 0x7) | ((case.atom_op & 0xF) << 4)
    return ctl, op


def o_line(case: atom.Case) -> str:
    """Simulator O line matching sim/main.cpp token order (tokens 0..69)."""
    ctl, op = raw_ctl_op(case)
    vals = [
        atom.FRAG_BASE, atom.COLOR_BASE, atom.DEPTH_BASE, COUNT_ADDR,
        case.width, case.height, int(case.depth_enable),
        int(case.depth_write), case.depth_func, case.blend_mode,
        case.write_mask, case.color_format, case.depth_format,
        int(case.stencil_enable), case.stencil_func, case.stencil_ref,
        case.stencil_read_mask, case.stencil_write_mask,
        case.stencil_sfail, case.stencil_zfail, case.stencil_zpass,
        atom.STENCIL_BASE, case.clear_mask, 0x11223344, 0, 0x123456, 0x5A,
        case.samples, case.sample_mask, atom.RESOLVE_BASE,
        int(case.resolve_enable), int(case.early_z), 0,
        0, 0, 0xFFFFFFFF, 0, int(case.hiz_enable),
        case.color_count,
        case.color_base1, 0, 0, case.write_mask1, 0, 0, 0, 15, 0, 0, 0, 15,
        0, 0, 0, 0, 0, 0, case.query_addr,
        case.resolve_depth_mode, case.resolve_stencil_mode, 0x19000, 0x1A000,
        0, 0, case.wide_mode, case.wide_group, case.wide3_mode,
        case.wide4_mode, ctl, op,
    ]
    assert len(vals) == 70, len(vals)
    return "O " + " ".join(str(int(v)) for v in vals)


def run_sim(sim: str, image_path: str, script_path: str):
    return subprocess.run(
        [sim, "--image", image_path, "--script", script_path, "--quiet"],
        cwd=ROOT, capture_output=True, text=True)


def parse_regs(text: str, n: int) -> list[int | None]:
    vals = [int(v, 16) for _a, v in REG_RE.findall(text)]
    if len(vals) < n:
        return vals + [None] * (n - len(vals))
    return vals[:n]


def is_negative(case: atom.Case) -> bool:
    if case.atom_mode in (2, 3):
        return True
    if case.atom_mode == 1:
        if case.atom_reserved:
            return True
        if case.atom_format not in (0, 1, 2, 3, 4, 5):
            return True
        if case.atom_op > 7:
            return True
        if case.atom_format == 5 and case.atom_op not in (0, 1, 2, 6, 7):
            return True
        if (case.color_format != 0 or case.color_count != 1 or
                case.samples != 1 or case.clear_mask or case.early_z or
                case.hiz_enable or case.resolve_enable or
                case.resolve_depth_mode != 0 or
                case.resolve_stencil_mode != 0 or
                case.alpha_to_coverage or case.alpha_to_one):
            return True
    return any(f.x >= case.width or f.y >= case.height
               for f in case.fragments)


def host_cases() -> list[atom.Case]:
    cases: list[atom.Case] = []
    frags = atm_frags = [
        Fragment(0, 0, color=0x13579BDF, vertex_color=0x2468ACE0),
        Fragment(1, 0, color=0x01020304, vertex_color=0x12345678),
        Fragment(0, 0, color=0xFEDCBA98, vertex_color=0x0F1E2D3C),
        Fragment(2, 0, color=0x55AA33CC, vertex_color=0x80000001),
        Fragment(0, 1, color=0x11112222, vertex_color=0x33334444),
        Fragment(4, 1, color=0x55556666, vertex_color=0x77778888),
        Fragment(1, 2, color=0x9999AAAA, vertex_color=0xBBBBCCCC),
        Fragment(5, 3, color=0xDDDDEEEE, vertex_color=0x01020304),
    ]
    cases.append(atom.Case("add_rgba8_group", frags, atom_op=ATOM_ADD))
    cases.append(atom.Case("cas_rgba8_group", frags, atom_op=ATOM_CAS))
    cases.append(atom.Case("or_r32_mask5_tail5", frags[:5],
                           atom_format=ATOM_FORMAT_R32_UINT, atom_op=ATOM_OR,
                           write_mask=0x5))
    cases.append(atom.Case("mask_zero_query", frags, atom_op=ATOM_OR,
                           write_mask=0, query_addr=atom.QUERY_ADDR))
    # Strict serial atomic depth/stencil path.
    cases.append(atom.Case(
        "depth_serial_d24s8",
        [Fragment(0, 0, depth=0x400, color=0x11223344),
         Fragment(0, 0, depth=0x300, color=0x55667788),
         Fragment(1, 0, depth=0x500, color=0x99AABBCC)],
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        depth_format=DEPTH_D24S8, atom_op=ATOM_ADD))
    cases.append(atom.Case(
        "depth_serial_d32",
        [Fragment(0, 0, depth=0x400, color=0x11223344),
         Fragment(1, 0, depth=0x100, color=0x55667788)],
        depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
        depth_format=DEPTH_D32, atom_format=ATOM_FORMAT_R32_UINT,
        atom_op=ATOM_CAS))
    # Out-of-range group fallback (serial partial effects + fault 2).
    oor = list(frags[:4])
    oor[2] = Fragment(16, 0, color=0xDEADBEEF, vertex_color=0)
    cases.append(atom.Case("oor_group_fallback", oor, atom_op=ATOM_ADD))
    # Batch 13 non-integer format breadth: R16_UINT/R16_SINT/R32_SINT and
    # bounded RGBA16F EXCH/CAS.
    cases.append(atom.Case(
        "add_r16u_group", frags[:4], atom_format=ATOM_FORMAT_R16_UINT,
        atom_op=ATOM_ADD, write_mask=0x3))
    cases.append(atom.Case(
        "smax_r16s_group", frags[:4], atom_format=ATOM_FORMAT_R16_SINT,
        atom_op=ATOM_MAX, write_mask=0x3))
    cases.append(atom.Case(
        "xor_r32s_group", frags[:4], atom_format=ATOM_FORMAT_R32_SINT,
        atom_op=ATOM_XOR, write_mask=0x5))
    f16 = [Fragment(2, 1, color64=0x3C003C003C003C00, invw=0x4000,
                    vertex_color=0x3C003C00),
           Fragment(2, 1, color64=0xBC00BC00BC00BC00, invw=0x4000,
                    vertex_color=0x3C003C00),
           Fragment(3, 1, color64=0x0000FFFF0000FFFF, invw=0,
                    vertex_color=0x0000FFFF)]
    cases.append(atom.Case(
        "exch_rgba16f_group", f16, atom_format=ATOM_FORMAT_RGBA16F,
        atom_op=6, write_mask=0xF))
    cases.append(atom.Case(
        "cas_rgba16f_group", f16, atom_format=ATOM_FORMAT_RGBA16F,
        atom_op=7, write_mask=0x5))
    cases.append(atom.Case(
        "add_rgba16f_group", f16, atom_format=ATOM_FORMAT_RGBA16F,
        atom_op=ATOM_ADD, write_mask=0xF))
    cases.append(atom.Case(
        "min_rgba16f_group", f16, atom_format=ATOM_FORMAT_RGBA16F,
        atom_op=ATOM_MIN, write_mask=0xA))
    cases.append(atom.Case(
        "max_rgba16f_group", f16, atom_format=ATOM_FORMAT_RGBA16F,
        atom_op=ATOM_MAX, write_mask=0x5))
    # Batch 13: unsupported combinations reject loudly (fault 3, no writes).
    for tag, extra in (
        ("fmt_rgb10a2", dict(color_format=COLOR_RGB10A2)),
        ("msaa4", dict(samples=4, sample_mask=0xF)),
        ("clear", dict(clear_mask=0x1, fragments=[])),
        ("resolve", dict(samples=4, sample_mask=0xF,
                         resolve_enable=True)),
        ("mrt", dict(color_count=2, color_base1=atom.COLOR_BASE,
                     write_mask1=0)),
    ):
        kw = dict(atom_op=ATOM_ADD)
        kw.update(extra)
        fset = kw.pop("fragments", frags[:4])
        if kw.get("samples", 1) == 4:
            fset = [Fragment(f.x, f.y, color=f.color,
                             coverage=0xF,
                             sample_depths=(0x100, 0x200, 0x300, 0x400))
                    for f in fset]
        cases.append(atom.Case(f"reject_{tag}", fset, **kw))
    # Mode 0 ignores format/op/reserved selectors.
    cases.append(atom.Case("mode0_ignores", frags[:4], atom_mode=ATOM_MODE_OFF,
                           atom_format=5, atom_op=15,
                           atom_reserved=True))
    # Reserved/invalid rejects fault 3 loudly.
    one = [Fragment(0, 0, color=0x12345678)]
    for tag, kw in (
        ("mode2", dict(atom_mode=2)),
        ("mode3", dict(atom_mode=3)),
        ("format6", dict(atom_format=6)),
        ("format7", dict(atom_format=7)),
        ("op8", dict(atom_op=8)),
        ("op15", dict(atom_op=15)),
        ("reserved", dict(atom_reserved=True)),
        ("rgba16f_and", dict(atom_format=ATOM_FORMAT_RGBA16F,
                             atom_op=ATOM_AND)),
        ("rgba16f_or", dict(atom_format=ATOM_FORMAT_RGBA16F,
                            atom_op=ATOM_OR)),
        ("rgba16f_xor", dict(atom_format=ATOM_FORMAT_RGBA16F,
                             atom_op=ATOM_XOR)),
    ):
        cases.append(atom.Case(f"neg_{tag}", one, **kw))
    return cases


def default_case_for(case: atom.Case) -> tuple[atom.Case, RopConfig]:
    """On a default build the atom window is inert: model the serial job."""
    cfg_model = replace(case.config(), atom_mode=0, atom_reserved=False)
    return case, cfg_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM", os.path.join(ROOT, "build", "obj_dir_rop_atom",
                                   "aurora_sim")))
    ap.add_argument("--out", default=os.path.join(
        ROOT, "build", "rop-atom-raw"))
    ap.add_argument("--default-ok", action="store_true")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"skip: simulator {args.sim} absent "
              "(build AURORA_ROP_ATOM=1 scripts/build_sim.sh)")
        return 77
    os.makedirs(args.out, exist_ok=True)
    # Probe capability register.
    probe_img = os.path.join(args.out, "probe.img")
    probe_scr = os.path.join(args.out, "probe.sim")
    base = bytearray(MEM_DUMP_BYTES)
    struct.pack_into("<II", base, EXIT_CODE, 0, 0x30C00000)
    open(probe_img, "wb").write(base)
    open(probe_scr, "w").write(
        f"RG 0x2540\nL 0x{EXIT_CODE:x} 1 1 0x1000 0\n")
    proc = run_sim(args.sim, probe_img, probe_scr)
    regs = parse_regs(proc.stdout + proc.stderr, 1)
    if not regs or regs[0] is None:
        print(f"[rop-atom-raw] probe failed: {proc.stderr[-500:]}")
        return 1
    cfg = regs[0]
    support = cfg & 1
    print(f"[rop-atom-raw] ROP_ATOM_CFG=0x{cfg:x} support={support}")
    cases = host_cases()
    failures = 0

    if support == 0:
        # Default build: window reads zero, writes ignored, jobs stay serial.
        default_cases = [c for c in cases
                         if c.label in ("add_rgba8_group", "cas_rgba8_group",
                                        "or_r32_mask5_tail5", "mask_zero_query",
                                        "reject_msaa4", "reject_clear",
                                        "mode0_ignores", "neg_mode2")]
        for idx, case in enumerate(default_cases):
            normal, cfg_model = default_case_for(case)
            img = build_base(case)
            exp = bytearray(img)
            _ = run_rop(exp, cfg_model)
            ipath = os.path.join(args.out, f"d{idx}.img")
            spath = os.path.join(args.out, f"d{idx}.sim")
            dpath = os.path.join(args.out, f"d{idx}.bin")
            open(ipath, "wb").write(img)
            script = "\n".join([
                o_line(case),
                *[f"RG 0x{a:x}" for _n, a in ATOM_REGS],
                f"D 0x0 0x{MEM_DUMP_BYTES:x} {dpath}",
                f"L 0x{EXIT_CODE:x} 1 1 0x1000 0",
            ]) + "\n"
            open(spath, "w").write(script)
            proc = run_sim(args.sim, ipath, spath)
            vals = parse_regs(proc.stdout + proc.stderr, len(ATOM_REGS))
            got = open(dpath, "rb").read() if os.path.exists(dpath) else b""
            ok = (proc.returncode == 0 and got == bytes(exp) and
                  all(v is not None for v in vals) and cfg == 0 and
                  all(v == 0 for v in vals))
            if not ok:
                print(f"[rop-atom-raw] default {case.label}: FAIL "
                      f"rc={proc.returncode} cfg=0x{cfg:x} vals={vals}")
                failures += 1
            else:
                print(f"[rop-atom-raw] default {case.label}: PASS "
                      f"window-zero bytes-exact")
        if failures:
            return 1
        if args.default_ok:
            return 0
        print("skip: atom profile not compiled in this simulator "
              "(build AURORA_ROP_ATOM=1 scripts/build_sim.sh)")
        return 77

    # Opt-in atom profile: verify CFG geometry.
    fmt_mask = (cfg >> 1) & 0x7
    fmt_ext = (cfg >> 24) & 0xFF
    version = (cfg >> 4) & 0xF
    maxfrags = (cfg >> 8) & 0xFF
    op_mask = (cfg >> 16) & 0xFF
    if (fmt_mask, fmt_ext, version, maxfrags, op_mask) != (7, 0x3F, 1, 4, 0xFF):
        print(f"[rop-atom-raw] FAIL CFG geometry 0x{cfg:x}")
        failures += 1
    results = [(c, run_rop(bytearray(build_base(c)), c.config()))
               for c in cases]
    for idx, (case, result) in enumerate(results):
        img = build_base(case)
        exp = bytearray(img)
        exp_res = run_rop(exp, case.config())
        ipath = os.path.join(args.out, f"a{idx}.img")
        spath = os.path.join(args.out, f"a{idx}.sim")
        dpath = os.path.join(args.out, f"a{idx}.bin")
        open(ipath, "wb").write(img)
        if is_negative(case):
            open(spath, "w").write(o_line(case) + "\n")
            proc = run_sim(args.sim, ipath, spath)
            text = proc.stdout + proc.stderr
            fault_re = re.search(r"rop fault=(\d+)", text)
            ok = (proc.returncode != 0 and fault_re is not None and
                  exp_res.fault != FAULT_NONE and
                  int(fault_re.group(1)) == exp_res.fault)
            print(f"[rop-atom-raw] {case.label}: "
                  f"{'PASS' if ok else 'FAIL'} fault="
                  f"{fault_re.group(1) if fault_re else 'none'} "
                  f"want={exp_res.fault}")
            if not ok:
                failures += 1
            continue
        script = "\n".join([
            o_line(case),
            *[f"RG 0x{a:x}" for _n, a in ATOM_REGS],
            f"D 0x0 0x{MEM_DUMP_BYTES:x} {dpath}",
            f"L 0x{EXIT_CODE:x} 1 1 0x1000 0",
        ]) + "\n"
        open(spath, "w").write(script)
        proc = run_sim(args.sim, ipath, spath)
        vals = parse_regs(proc.stdout + proc.stderr, len(ATOM_REGS))
        got = open(dpath, "rb").read() if os.path.exists(dpath) else b""
        ctl, op = raw_ctl_op(case)
        exp_vals = [cfg, ctl, op] + [getattr(exp_res, n) for n in
                                     atom.COUNTER_NAMES]
        ok = (proc.returncode == 0 and got == bytes(exp) and
              len(vals) == len(ATOM_REGS) and
              all(v is not None for v in vals) and vals == exp_vals)
        if not ok:
            detail = []
            if proc.returncode != 0:
                detail.append(f"rc={proc.returncode}")
            if got != bytes(exp):
                for off, (a, e) in enumerate(zip(got, exp)):
                    if a != e:
                        detail.append(f"mem@0x{off:x} got={a:02x} "
                                      f"want={e:02x}")
                        break
            if vals != exp_vals:
                detail.append(f"regs={vals} want={exp_vals}")
            print(f"[rop-atom-raw] {case.label}: FAIL {' '.join(detail)}")
            failures += 1
        else:
            print(f"[rop-atom-raw] {case.label}: PASS counters="
                  f"{dict(zip(atom.COUNTER_NAMES, vals[3:]))}")
    print(f"[rop-atom-raw] {'PASS' if failures == 0 else 'FAIL'} "
          f"({failures} failures)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
