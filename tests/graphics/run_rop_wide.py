#!/usr/bin/env python3
"""G6.5j raw host-window differential for the opt-in wide ROP profile.

Runs against a full system simulator built with
``AURORA_ROP_WIDE=1 scripts/build_sim.sh`` (default
``build/obj_dir_rop_wide/aurora_sim``). The script drives the same fragment
jobs through the host ROP MMIO window, reads the disjoint ``ROP_WIDE_*`` pair,
``ROP_WIDE2_*`` quad and ``ROP_WIDE3_*`` early-Z evidence windows (and their
CTL readbacks), and compares every byte of the 128 KiB memory image against
``tests/test_rop_model.py``. Matching mode-0/mode-1, group-0/group-1 and
wide3 modes must be byte-exact with exact pair/quad/early-Z counters.

On a default build (``ROP_WIDE_CFG.bit0 = 0`` / ``ROP_WIDE2_CFG.bit0 = 0`` /
``ROP_WIDE3_CFG.bit0 = 0``) the script verifies that the cfg advertises no
wide profile, default mode-0 jobs still match the model with zero
wide/wide2/wide3 counters, and mode 1/2/3 plus reserved group/wide3 modes
fault loudly with code 3, then exits 77 (or 0 with ``--default-ok``). Usage:
  PYTHONPATH=sw:tests python3 tests/graphics/run_rop_wide.py \
      --sim build/obj_dir_rop_wide/aurora_sim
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

import run_wide as wide  # noqa: E402
from test_rop_model import (  # noqa: E402
    FAULT_UNSUPPORTED,
    RopConfig,
    run_rop,
    write_fragments,
)

COUNT_ADDR = 0x1E800
EXIT_CODE = 0x1F800
MEM_DUMP_BYTES = wide.MEM_BYTES
WIDE_REGS = [
    ("cfg", 0x1ED8), ("ctl", 0x1EDC), ("jobs", 0x1EE0),
    ("fast_jobs", 0x1EE4), ("pairs", 0x1EE8), ("fast_frags", 0x1EEC),
    ("fallback_frags", 0x1EF0), ("hazard_pairs", 0x1EF4),
    ("collisions", 0x1EF8), ("color_skips", 0x1EFC),
    ("cfg2", 0x20E0), ("ctl2", 0x20E4), ("fast_jobs2", 0x20E8),
    ("quads", 0x20EC), ("fast_frags2", 0x20F0),
    ("fallback_frags2", 0x20F4), ("hazard_quads", 0x20F8),
    ("collisions2", 0x20FC),
    ("cfg3", 0x2660), ("ctl3", 0x2664), ("jobs3", 0x2668),
    ("fast_jobs3", 0x266C), ("groups3", 0x2670), ("fast_frags3", 0x2674),
    ("passed_frags3", 0x2678), ("fallback_frags3", 0x267C),
    ("hazard_groups3", 0x2680), ("collisions3", 0x2684),
    ("cfg4", 0x2720), ("ctl4", 0x2724), ("jobs4", 0x2728),
    ("fast_jobs4", 0x272C), ("groups4", 0x2730), ("fast_frags4", 0x2734),
    ("passed_frags4", 0x2738), ("rejected_frags4", 0x273C),
    ("fallback_frags4", 0x2740), ("hazard_groups4", 0x2744),
    ("collisions4", 0x2748), ("hiz_skips4", 0x274C),
    ("full_cfg", 0x2A00), ("full_ctl", 0x2A04),
    ("full_blend0", 0x2A08), ("full_blend1", 0x2A0C),
    ("full_blend2", 0x2A10), ("full_blend3", 0x2A14),
    ("full_const", 0x2A18), ("full_partial", 0x2A1C),
    ("full_resolve", 0x2A20), ("full_jobs", 0x2A24),
    ("full_groups", 0x2A28), ("full_fast_frags", 0x2A2C),
    ("full_fallback_frags", 0x2A30), ("full_hazards", 0x2A34),
    ("full_collisions", 0x2A38), ("full_rejects", 0x2A3C),
]
# ROP_CYCLES at 0x0434 is shadowed by the per-CU perf aperture on this
# host-read path; deterministic cycle deltas are measured by the standalone
# ROP bench (tests/rop/run_wide.py), while this script proves the host window
# counters and byte-exact memory.
REG_RE = re.compile(r"reg\[0x([0-9a-fA-F]+)\]=0x([0-9a-fA-F]+)")


def build_base(case: wide.Case) -> bytearray:
    base = wide.initial_for_case(case)
    struct.pack_into("<I", base, COUNT_ADDR, len(case.fragments))
    struct.pack_into("<II", base, EXIT_CODE, 0, 0x30C00000)
    return base


def o_line(case: wide.Case) -> str:
    cfg = case.config()
    vals = [
        wide.FRAG_BASE, wide.COLOR_BASE, wide.DEPTH_BASE, COUNT_ADDR,
        case.width, case.height, int(case.depth_enable),
        int(case.depth_write), case.depth_func, case.blend_mode,
        case.write_mask, case.color_format, case.depth_format,
        int(case.stencil_enable), case.stencil_func, case.stencil_ref,
        case.stencil_read_mask, case.stencil_write_mask, case.stencil_sfail,
        case.stencil_zfail, case.stencil_zpass, wide.STENCIL_BASE,
        case.clear_mask, case.clear_color0, 0, case.clear_depth,
        case.clear_stencil, case.samples, case.sample_mask,
        case.resolve_base, int(case.resolve_enable), int(case.early_z),
        case.count_out, int(case.depth_bounds_enable), case.depth_bounds_min,
        case.depth_bounds_max, case.depth_bias & 0xFFFFFFFF,
        int(case.hiz_enable), case.color_count,
        case.color_base1, case.color_format1, case.blend_mode1,
        case.write_mask1, case.color_base2, case.color_format2,
        case.blend_mode2, case.write_mask2, case.color_base3,
        case.color_format3, case.blend_mode3, case.write_mask3,
        case.resolve_base1, case.resolve_base2, case.resolve_base3,
        case.clear_color0_1, case.clear_color0_2, case.clear_color0_3,
        case.query_addr,
        case.resolve_depth_mode, case.resolve_stencil_mode,
        case.resolve_depth_base, case.resolve_stencil_base,
        int(case.alpha_to_coverage), int(case.alpha_to_one),
        case.wide_mode, case.wide_group, case.wide3_mode,
        case.wide4_mode,
        0, 0,  # tokens 68/69: ROP_ATOM_CTL/OP unused by wide benches
        case.wide4_normal_mode,
        case.wide4_reserved_bits,
        wide.full_ctl_value(cfg),
        *[wide.full_blend_raw(e) for e in cfg.ext_blend],
        cfg.ext_const_color,
        cfg.partial_rect,
        ((cfg.resolve_sample_mask & 0xFF) |
         (0x100 if cfg.skip_zero_resolve_base else 0)),
    ]
    assert len(vals) == 80, len(vals)
    return "O " + " ".join(str(int(v)) for v in vals)


def wide4_ctl_value(case: wide.Case) -> int:
    return ((case.wide4_mode & 3) |
            ((case.wide4_normal_mode & 3) << 2) |
            (case.wide4_reserved_bits & 0xFFFFFFF0))


def run_sim(sim: str, image_path: str, script_path: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sim, "--image", image_path, "--script", script_path, "--quiet"],
        cwd=ROOT, capture_output=True, text=True)


def parse_regs(text: str, n: int) -> list[int | None]:
    vals = [int(v, 16) for _a, v in REG_RE.findall(text)]
    # The first RG is CFG from the probe? For job scripts, exactly n reads
    # appear in order; simulator may print nothing else matching reg[...].
    if len(vals) < n:
        return vals + [None] * (n - len(vals))
    return vals[:n]


def is_negative(case: wide.Case) -> bool:
    if (case.wide_mode in (2, 3) or
            (case.wide_mode == 1 and case.wide_group in (2, 3)) or
            (case.wide_mode == 1 and case.wide3_mode > 2) or
            (case.wide_mode == 1 and case.wide4_mode > 2) or
            (case.wide_mode == 1 and case.wide4_normal_mode > 2) or
            (case.wide_mode == 1 and case.wide4_reserved_bits != 0) or
            (case.wide_mode == 1 and case.wide4_mode != 0 and
             case.wide4_normal_mode != 0) or
            (case.early_z and case.query_addr != 0)):
        return True
    if case.full_reserved or case.full_group_lanes not in (0, 1, 2, 3):
        return True
    if case.full_group_lanes != 0 and case.wide_mode != 1:
        return True
    if (case.full_group_lanes == 3 and
            (case.wide4_mode != 0 or case.wide4_normal_mode != 0)):
        return True
    if case.ext_blend_enable:
        for t in range(case.color_count):
            sf, df, op, logic, _en = case.ext_blend[t]
            if sf > 14 or df > 14 or op > 4 or logic > 15:
                return True
    if case.partial_enable:
        raw = case.partial_rect & 0xFFFFFFFF
        x = raw & 0xFF; y = (raw >> 8) & 0xFF
        w = (raw >> 16) & 0xFF; h = (raw >> 24) & 0xFF
        if not (w == 0 and h == 0):
            if w == 0 or h == 0 or x + w > case.width or y + h > case.height:
                return True
        if case.resolve_sample_mask:
            full = (1 << case.samples) - 1 if case.samples >= 4 else 0xFF
            if case.samples < 4 or (case.resolve_sample_mask & ~full):
                return True
    if case.stencil_shadow and case.early_z and case.stencil_enable:
        noop = (case.stencil_write_mask == 0 or
                (case.stencil_sfail == 0 and case.stencil_zfail == 0 and
                 case.stencil_zpass == 0))
        if not noop and case.hiz_enable and (
                case.stencil_sfail != 0 or case.stencil_zfail != 0):
            return True
    if case.alias_check:
        # Conservative: rely on the model fault for alias rejection.
        cfg = case.config()
        if run_rop(bytearray(build_base(case)), cfg).fault == FAULT_UNSUPPORTED:
            return True
    return any(f.x >= case.width or f.y >= case.height
               for f in case.fragments)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default=os.environ.get(
        "AURORA_SIM",
        os.path.join(ROOT, "build", "obj_dir_rop_wide", "aurora_sim")))
    ap.add_argument("--out", default=os.path.join(
        ROOT, "build", "rop-wide-raw"))
    ap.add_argument("--default-ok", action="store_true",
                    help="exit 0 after default-build negative verification")
    args = ap.parse_args()
    if not os.path.exists(args.sim):
        print(f"skip: simulator {args.sim} absent "
              "(build AURORA_ROP_WIDE=1 scripts/build_sim.sh)")
        return 77
    os.makedirs(args.out, exist_ok=True)

    # Probe the capability register.
    probe_img = os.path.join(args.out, "probe.img")
    probe_scr = os.path.join(args.out, "probe.sim")
    base = bytearray(MEM_DUMP_BYTES)
    struct.pack_into("<II", base, EXIT_CODE, 0, 0x30C00000)
    open(probe_img, "wb").write(base)
    open(probe_scr, "w").write(
        f"RG 0x1ED8\nL 0x{EXIT_CODE:x} 1 1 0x1000 0\n")
    proc = run_sim(args.sim, probe_img, probe_scr)
    regs = parse_regs(proc.stdout + proc.stderr, 1)
    if not regs or regs[0] is None:
        print(f"[rop-wide-raw] probe failed: {proc.stderr[-500:]}")
        return 1
    cfg = regs[0]
    support = cfg & 1
    print(f"[rop-wide-raw] ROP_WIDE_CFG=0x{cfg:x} support={support}")
    cases = wide.make_cases()
    failures = 0
    cycles = {}

    if support == 0:
        # Default build: verify mode 1/2/3 are rejected loudly (fault 3) and
        # some mode-0 jobs match the model byte-for-byte.
        defaults = [c for c in cases
                    if c.wide_mode == 0 and c.label in (
                        "default_serial", "indep_serial",
                        "same_line_serial", "collision_serial",
                        "msaa_mask_serial", "clear_serial",
                        "earlyz_serial", "resolve_serial",
                        "w3_mode0_ignores_mode3",
                        "w4_mode0_ignores_wide4",
                        "w4_mode0_ignores_wide4_quad",
                        "w8_mode0_ignores_normal",
                        "w8_mode0_ignores_reserved",
                        "w8_indep_pair_serial",
                        "w8_collision_quad_serial",
                        "w8_mrt2_pair_serial", "oct_normal_serial",
                        "shadow_d24s8_serial")]
        for idx, case in enumerate(defaults):
            img = build_base(case)
            exp = bytearray(img)
            result = run_rop(exp, case.config())
            ipath = os.path.join(args.out, f"d{idx}.img")
            spath = os.path.join(args.out, f"d{idx}.sim")
            dpath = os.path.join(args.out, f"d{idx}.bin")
            open(ipath, "wb").write(img)
            script = "\n".join([
                o_line(case),
                *[f"RG 0x{a:x}" for _n, a in WIDE_REGS],
                f"D 0x0 0x{MEM_DUMP_BYTES:x} {dpath}",
                f"L 0x{EXIT_CODE:x} 1 1 0x1000 0",
            ]) + "\n"
            open(spath, "w").write(script)
            proc = run_sim(args.sim, ipath, spath)
            vals = parse_regs(proc.stdout + proc.stderr, len(WIDE_REGS))
            got = open(dpath, "rb").read() if os.path.exists(dpath) else b""
            ok = (proc.returncode == 0 and got == bytes(exp) and
                  all(v is not None for v in vals))
            if not ok:
                print(f"[rop-wide-raw] default {case.label}: FAIL rc={proc.returncode}")
                failures += 1
            else:
                print(f"[rop-wide-raw] default {case.label}: PASS "
                      f"cfg=0x{vals[0]:x} jobs={vals[2]}")
            # Default mode-0 wide/wide2/wide3/wide4 counters must be zero.
            if ok and (any(v != 0 for v in vals[2:10]) or
                       any(v != 0 for v in vals[12:18]) or
                       any(v != 0 for v in vals[20:28]) or
                       any(v != 0 for v in vals[30:40]) or
                       any(v != 0 for v in vals[40:56])):
                print(f"[rop-wide-raw] default {case.label}: counters nonzero {vals}")
                failures += 1
            if ok:
                cfg2 = vals[10]
                if (cfg2 & 1) != 0 or ((cfg2 >> 1) & 7) != 1:
                    print(f"[rop-wide-raw] default {case.label}: cfg2=0x{cfg2:x}")
                    failures += 1
                cfg3 = vals[18]
                if (cfg3 & 1) != 0 or ((cfg3 >> 1) & 7) != 1:
                    print(f"[rop-wide-raw] default {case.label}: cfg3=0x{cfg3:x}")
                    failures += 1
                cfg4 = vals[28]
                if (cfg4 & 1) != 0 or ((cfg4 >> 1) & 7) != 1:
                    print(f"[rop-wide-raw] default {case.label}: cfg4=0x{cfg4:x}")
                    failures += 1
                ctl4 = vals[29]
                want_ctl4 = wide4_ctl_value(case)
                if ctl4 != want_ctl4:
                    print(f"[rop-wide-raw] default {case.label}: ctl4={ctl4} "
                          f"want={want_ctl4}")
                    failures += 1
        # Default build ROP_FULL writes are ignored: a job arming extended
        # blend / shadow / partial controls still runs legacy serial ROP and
        # leaves the ROP_FULL window zero.
        inert = wide.Case(
            "default_full_inert",
            [wide.Fragment(0, 0, color=wide.rgba(50, 100, 150, 64))],
            wide_mode=0, ext_blend_enable=True,
            ext_blend=((6, 1, 0, 0, False),) * 4,
            ext_const_color=0x11223344, partial_enable=True,
            partial_rect=0, stencil_shadow=True, width=4, height=2)
        img = build_base(inert)
        cfg_model = replace(inert.config(), ext_blend_enable=False,
                            stencil_shadow=False, partial_enable=False,
                            alias_check=False, full_group_lanes=0,
                            full_reserved=False)
        exp = bytearray(img)
        run_rop(exp, cfg_model)
        ipath = os.path.join(args.out, "inert.img")
        spath = os.path.join(args.out, "inert.sim")
        dpath = os.path.join(args.out, "inert.bin")
        open(ipath, "wb").write(img)
        script = "\n".join([
            o_line(inert),
            *[f"RG 0x{a:x}" for _n, a in WIDE_REGS],
            f"D 0x0 0x{MEM_DUMP_BYTES:x} {dpath}",
            f"L 0x{EXIT_CODE:x} 1 1 0x1000 0",
        ]) + "\n"
        open(spath, "w").write(script)
        proc = run_sim(args.sim, ipath, spath)
        vals = parse_regs(proc.stdout + proc.stderr, len(WIDE_REGS))
        got = open(dpath, "rb").read() if os.path.exists(dpath) else b""
        ok = (proc.returncode == 0 and got == bytes(exp) and
              len(vals) == len(WIDE_REGS) and
              all(v is not None for v in vals) and
              all(v == 0 for v in vals[40:56]))
        print(f"[rop-wide-raw] default full-window inert: "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            failures += 1
        # Mode 1, 2 and 3 (and reserved group/wide3/wide4 controls under
        # mode 1) on the default build must fault 3. The raw host window must
        # never enable an instead-of-opt-in path.
        neg_cases = (
            (1, 0, 0, 0, 0, 0), (2, 0, 0, 0, 0, 0),
            (3, 0, 0, 0, 0, 0), (1, 2, 0, 0, 0, 0),
            (1, 3, 0, 0, 0, 0), (1, 0, 3, 0, 0, 0),
            (1, 0, 0, 3, 0, 0), (1, 0, 0, 0, 1, 0),
            (1, 0, 0, 0, 2, 0), (1, 0, 0, 0, 3, 0),
            (1, 0, 0, 0, 1, 0x10), (1, 0, 0, 1, 1, 0))
        for mode, group, w3, w4, w8, wres in neg_cases:
            case = wide.Case("neg_mode", [wide.Fragment(
                0, 0, color=wide.rgba(1, 2, 3, 4))], wide_mode=mode,
                wide_group=group, wide3_mode=w3, wide4_mode=w4,
                wide4_normal_mode=w8, wide4_reserved_bits=wres)
            img = build_base(case)
            tag = f"n{mode}g{group}w{w3}x{w4}y{w8}r{wres:x}"
            ipath = os.path.join(args.out, f"{tag}.img")
            spath = os.path.join(args.out, f"{tag}.sim")
            open(ipath, "wb").write(img)
            open(spath, "w").write(o_line(case) + "\n")
            proc = run_sim(args.sim, ipath, spath)
            text = proc.stdout + proc.stderr
            fault_re = re.search(r"rop fault=(\d+)", text)
            ok = proc.returncode != 0 and fault_re is not None \
                and int(fault_re.group(1)) == FAULT_UNSUPPORTED
            print(f"[rop-wide-raw] default mode{mode}/group{group}/wide3={w3}"
                  f"/wide4={w4}/w8={w8}/wres=0x{wres:x} rejection: "
                  f"{'PASS' if ok else 'FAIL'} rc={proc.returncode} "
                  f"fault={fault_re.group(1) if fault_re else 'none'}")
            if not ok:
                failures += 1
        if failures:
            return 1
        if args.default_ok:
            return 0
        print("skip: wide profile not compiled in this simulator "
              "(build AURORA_ROP_WIDE=1 scripts/build_sim.sh)")
        return 77

    # Opt-in wide build: check geometry, every case, counters and cycles.
    lanes = (cfg >> 1) & 0x7
    version = (cfg >> 4) & 0xF
    maxfrags = (cfg >> 8) & 0xFF
    if (cfg & 1, lanes, version, maxfrags) != (1, 2, 1, 2):
        print(f"[rop-wide-raw] FAIL CFG geometry support={cfg & 1} "
              f"lanes={lanes} ver={version} maxfrags={maxfrags}")
        failures += 1
    opt_cases = [c for c in cases if not c.label.startswith("w3rand")
                 and not c.label.startswith("w4rand")
                 and not c.label.startswith("w8rand")]
    for idx, case in enumerate(opt_cases):
        img = build_base(case)
        exp = bytearray(img)
        result = run_rop(exp, case.config())
        ipath = os.path.join(args.out, f"w{idx}.img")
        spath = os.path.join(args.out, f"w{idx}.sim")
        dpath = os.path.join(args.out, f"w{idx}.bin")
        open(ipath, "wb").write(img)
        if is_negative(case):
            open(spath, "w").write(o_line(case) + "\n")
            proc = run_sim(args.sim, ipath, spath)
            text = proc.stdout + proc.stderr
            fault_re = re.search(r"rop fault=(\d+)", text)
            ok = (proc.returncode != 0 and fault_re is not None and
                  int(fault_re.group(1)) == result.fault)
            if not ok:
                print(f"[rop-wide-raw] {case.label}: FAIL rc={proc.returncode} "
                      f"want_fault={result.fault} "
                      f"text={text[-300:]}")
                failures += 1
            else:
                print(f"[rop-wide-raw] {case.label}: PASS "
                      f"fault={result.fault}")
            continue
        script = "\n".join([
            o_line(case),
            *[f"RG 0x{a:x}" for _n, a in WIDE_REGS],
            f"D 0x0 0x{MEM_DUMP_BYTES:x} {dpath}",
            f"L 0x{EXIT_CODE:x} 1 1 0x1000 0",
        ]) + "\n"
        open(spath, "w").write(script)
        proc = run_sim(args.sim, ipath, spath)
        vals = parse_regs(proc.stdout + proc.stderr, len(WIDE_REGS))
        got = open(dpath, "rb").read() if os.path.exists(dpath) else b""
        mem_ok = got == bytes(exp)
        result_ok = (proc.returncode == 0 and len(vals) == len(WIDE_REGS) and
                     all(v is not None for v in vals))
        ctl_ok = vals[1] == case.wide_mode if len(vals) > 1 and vals[1] is not None else False
        ctl2_ok = vals[11] == case.wide_group if len(vals) > 11 and vals[11] is not None else False
        ctl3_ok = vals[19] == case.wide3_mode if len(vals) > 19 and vals[19] is not None else False
        cfg2 = vals[10] if len(vals) > 10 and vals[10] is not None else None
        cfg2_ok = (cfg2 is not None and
                   (cfg2 & 1, (cfg2 >> 1) & 0x7, (cfg2 >> 4) & 0xF,
                    (cfg2 >> 8) & 0xFF) == (1, 4, 1, 4))
        cfg3 = vals[18] if len(vals) > 18 and vals[18] is not None else None
        cfg3_ok = (cfg3 is not None and
                   (cfg3 & 1, (cfg3 >> 1) & 0x7, (cfg3 >> 4) & 0xF,
                    (cfg3 >> 8) & 0xFF) == (1, 4, 1, 4))
        wide_tuple = tuple(vals[2:10]) if len(vals) >= 10 and all(v is not None for v in vals[2:10]) else None
        wide2_tuple = tuple(vals[12:18]) if len(vals) >= 18 and all(v is not None for v in vals[12:18]) else None
        wide3_tuple = tuple(vals[20:28]) if len(vals) >= 28 and all(v is not None for v in vals[20:28]) else None
        ctl4_ok = (vals[29] == wide4_ctl_value(case)
                   if len(vals) > 29 and vals[29] is not None else False)
        full_cfg_ok = (len(vals) > 40 and vals[40] == 0x00FF0181)
        full_ctl_ok = (len(vals) > 41 and
                       vals[41] == wide.full_ctl_value(case.config()))
        full_cfg_regs_ok = (len(vals) >= 56 and
            vals[42] == wide.full_blend_raw(case.config().ext_blend[0]) and
            vals[43] == wide.full_blend_raw(case.config().ext_blend[1]) and
            vals[44] == wide.full_blend_raw(case.config().ext_blend[2]) and
            vals[45] == wide.full_blend_raw(case.config().ext_blend[3]) and
            vals[46] == (case.ext_const_color & 0xFFFFFFFF) and
            vals[47] == (case.partial_rect & 0xFFFFFFFF) and
            vals[48] == ((case.resolve_sample_mask & 0xFF) |
                         (0x100 if case.skip_zero_resolve_base else 0)))
        full_tuple = tuple(vals[49:56]) if len(vals) >= 56 and all(
            v is not None for v in vals[49:56]) else None
        want_full = (case.expect_full if case.expect_full is not None
                     else (0,) * 7)
        full_exp_ok = full_tuple == want_full
        cfg4 = vals[28] if len(vals) > 28 and vals[28] is not None else None
        cfg4_ok = (cfg4 is not None and
                   (cfg4 & 1, (cfg4 >> 1) & 0x7, (cfg4 >> 4) & 0xF,
                    (cfg4 >> 8) & 0xFF) == (1, 4, 1, 4))
        wide4_tuple = tuple(vals[30:40]) if len(vals) >= 40 and all(v is not None for v in vals[30:40]) else None
        exp_ok = (case.expect_wide is None or
                  wide_tuple == case.expect_wide)
        want2 = case.expect_wide2 if case.expect_wide2 is not None else (0,) * 6
        exp2_ok = wide2_tuple == want2
        want3 = case.expect_wide3 if case.expect_wide3 is not None else (0,) * 8
        exp3_ok = wide3_tuple == want3
        want4 = (case.expect_wide4 if case.expect_wide4 is not None
                 else wide.expected_wide4(case, bytes(img), result))
        exp4_ok = wide4_tuple == want4
        default_counters_ok = (case.wide_mode != 0 or
                               (wide_tuple == (0,) * 8 and
                                wide2_tuple == (0,) * 6 and
                                wide3_tuple == (0,) * 8 and
                                wide4_tuple == (0,) * 10))
        ok = (result_ok and mem_ok and ctl_ok and ctl2_ok and ctl3_ok and
              ctl4_ok and cfg2_ok and cfg3_ok and cfg4_ok and exp_ok and
              exp2_ok and exp3_ok and exp4_ok and default_counters_ok and
              full_cfg_ok and full_ctl_ok and full_cfg_regs_ok and full_exp_ok)
        if not ok:
            detail = []
            if not result_ok:
                detail.append(f"rc={proc.returncode}")
            if not mem_ok:
                detail.append("memory mismatch")
            if not ctl_ok:
                detail.append(f"ctl={vals[1]}")
            if not ctl2_ok:
                detail.append(f"ctl2={vals[11]}")
            if not ctl3_ok:
                detail.append(f"ctl3={vals[19]}")
            if not ctl4_ok:
                detail.append(f"ctl4={vals[29]}")
            if not cfg2_ok:
                detail.append(f"cfg2={cfg2}")
            if not cfg3_ok:
                detail.append(f"cfg3={cfg3}")
            if not cfg4_ok:
                detail.append(f"cfg4={cfg4}")
            if not exp_ok:
                detail.append(f"wide={wide_tuple} want={case.expect_wide}")
            if not exp2_ok:
                detail.append(f"wide2={wide2_tuple} want={want2}")
            if not exp3_ok:
                detail.append(f"wide3={wide3_tuple} want={want3}")
            if not exp4_ok:
                detail.append(f"wide4={wide4_tuple} want={want4}")
            if not full_cfg_ok:
                detail.append(f"full_cfg={vals[40] if len(vals)>40 else None}")
            if not full_ctl_ok:
                detail.append(f"full_ctl={vals[41] if len(vals)>41 else None}")
            if not full_cfg_regs_ok:
                detail.append(f"full_regs={vals[42:49] if len(vals)>=49 else None}")
            if not full_exp_ok:
                detail.append(f"full={full_tuple} want={want_full}")
            if not default_counters_ok:
                detail.append(f"default counters={wide_tuple}/{wide2_tuple}/{wide3_tuple}/{wide4_tuple}")
            print(f"[rop-wide-raw] {case.label}: FAIL {' '.join(detail)}")
            if not mem_ok:
                for off, (a, e) in enumerate(zip(got, exp)):
                    if a != e:
                        print(f"  first diff @0x{off:x}: got 0x{a:02x} want 0x{e:02x}")
                        break
            failures += 1
        else:
            cycles[case.label] = 0
            print(f"[rop-wide-raw] {case.label}: PASS wide={wide_tuple} "
                  f"wide2={wide2_tuple} wide3={wide3_tuple} "
                  f"wide4={wide4_tuple}")

    print(f"[rop-wide-raw] {'PASS' if failures == 0 else 'FAIL'} "
          f"({failures} failures)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
