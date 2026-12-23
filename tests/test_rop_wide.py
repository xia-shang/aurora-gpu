"""G6.5j opt-in wide ROP profile configuration and model equivalence tests.

The RTL profile is compiled behind ``AuroraConfig.ropWide``
(``AURORA_ROP_WIDE=1``); the serial default is unchanged. The independent
Python ROP model treats ``wide_mode=1`` as the same per-fragment ordering
semantics as the serial path (lane pairs with strict in-pair ordering), and
rejects reserved selector modes 2/3 with unsupported fault 3.
"""

from __future__ import annotations

import pathlib
import random
import struct
import unittest

from test_rop_model import (
    BLEND_ADDITIVE,
    BLEND_NONE,
    BLEND_SRC_ALPHA,
    COLOR_RGB10A2,
    COLOR_RGBA8,
    COLOR_RGBA16,
    COLOR_SRGB8A8,
    DEPTH_ALWAYS,
    DEPTH_D24,
    DEPTH_D24S8,
    DEPTH_D32,
    DEPTH_LESS,
    DEPTH_LEQUAL,
    DEPTH_GREATER,
    DEPTH_GEQUAL,
    FAULT_UNSUPPORTED,
    STENCIL_ALWAYS,
    STENCIL_EQUAL,
    STENCIL_INCR_SAT,
    STENCIL_KEEP,
    STENCIL_REPLACE,
    Fragment,
    FAULT_OUT_OF_RANGE,
    RopConfig,
    rgba,
    rgba16,
    rgb10a2,
    run_rop,
    write_fragments,
    write_msaa_fragments,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def config_mem(size: int = 0x4000) -> bytearray:
    return bytearray(size)


def copy_result(r):
    return (
        r.passed, r.fault, r.cleared, r.clear_lines, r.z_tested,
        r.z_rejected, r.z_shaded, r.hz_tiles, r.hz_tiles_rejected,
        r.hz_frags_skipped, r.hz_l1_tiles, r.hz_l1_tiles_rejected,
        r.hz_l2_tiles, r.hz_l2_tiles_rejected, r.hz_levels,
    )


class TestRopWideConfig(unittest.TestCase):
    def test_config_and_build_knobs(self):
        cfg = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()
        self.assertIn("ropWide: Boolean = false", cfg)
        self.assertIn("ropAtom: Boolean = false", cfg)
        simconf = (ROOT / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
        self.assertIn("AURORA_ROP_WIDE", simconf)
        self.assertIn("ropWide = simRopWide", simconf)
        self.assertIn("AURORA_ROP_ATOM", simconf)
        self.assertIn("ropAtom = simRopAtom", simconf)
        build = (ROOT / "scripts/build_sim.sh").read_text()
        self.assertIn("AURORA_ROP_WIDE", build)
        self.assertIn("build/rtl-rop-wide", build)
        self.assertIn("build/obj_dir_rop_wide", build)
        self.assertIn("AURORA_ROP_ATOM", build)
        self.assertIn("build/rtl-rop-atom", build)
        self.assertIn("build/obj_dir_rop_atom", build)
        ropgen = (ROOT / "hw/src/main/scala/aurora/ROPGen.scala").read_text()
        self.assertIn("SimConfig()", ropgen)
        host = (ROOT / "hw/src/main/scala/aurora/Host.scala").read_text()
        for name in ("ROP_WIDE_BASE", "ROP_WIDE_CFG", "ROP_WIDE_CTL",
                     "ROP_WIDE_JOBS", "ROP_WIDE_FAST_JOBS", "ROP_WIDE_PAIRS",
                     "ROP_WIDE_FAST_FRAGS", "ROP_WIDE_FALLBACK_FRAGS",
                     "ROP_WIDE_HAZARD_PAIRS", "ROP_WIDE_COLLISIONS",
                     "ROP_WIDE_COLOR_SKIPS", "ROP_WIDE_END",
                     "ROP_WIDE2_BASE", "ROP_WIDE2_CFG", "ROP_WIDE2_CTL",
                     "ROP_WIDE2_FAST_JOBS", "ROP_WIDE2_QUADS",
                     "ROP_WIDE2_FAST_FRAGS", "ROP_WIDE2_FALLBACK_FRAGS",
                     "ROP_WIDE2_HAZARD_QUADS", "ROP_WIDE2_COLLISIONS",
                     "ROP_WIDE2_END", "ROP_WIDE3_BASE", "ROP_WIDE3_CFG",
                     "ROP_WIDE3_CTL", "ROP_WIDE3_JOBS",
                     "ROP_WIDE3_FAST_JOBS", "ROP_WIDE3_GROUPS",
                     "ROP_WIDE3_FAST_FRAGS", "ROP_WIDE3_PASSED_FRAGS",
                     "ROP_WIDE3_FALLBACK_FRAGS", "ROP_WIDE3_HAZARD_GROUPS",
                     "ROP_WIDE3_COLLISIONS", "ROP_WIDE3_END",
                     "ROP_WIDE4_BASE", "ROP_WIDE4_CFG", "ROP_WIDE4_CTL",
                     "ROP_WIDE4_JOBS", "ROP_WIDE4_FAST_JOBS",
                     "ROP_WIDE4_GROUPS", "ROP_WIDE4_FAST_FRAGS",
                     "ROP_WIDE4_PASSED_FRAGS", "ROP_WIDE4_REJECTED_FRAGS",
                     "ROP_WIDE4_FALLBACK_FRAGS", "ROP_WIDE4_HAZARD_GROUPS",
                     "ROP_WIDE4_COLLISIONS", "ROP_WIDE4_HIZ_SKIPS",
                     "ROP_WIDE4_END", "ROP_ATOM_BASE", "ROP_ATOM_CFG",
                     "ROP_ATOM_CTL", "ROP_ATOM_OP", "ROP_ATOM_JOBS",
                     "ROP_ATOM_FAST_JOBS", "ROP_ATOM_GROUPS",
                     "ROP_ATOM_FAST_FRAGS", "ROP_ATOM_SERIAL_FRAGS",
                     "ROP_ATOM_FALLBACK_JOBS", "ROP_ATOM_FALLBACK_FRAGS",
                     "ROP_ATOM_LINE_LOADS", "ROP_ATOM_LINE_HITS",
                     "ROP_ATOM_LINE_WRITES", "ROP_ATOM_HAZARD_GROUPS",
                     "ROP_ATOM_COLLISIONS", "ROP_ATOM_UPDATES",
                     "ROP_ATOM_MASK_SKIPS", "ROP_ATOM_CAS_OK",
                     "ROP_ATOM_CAS_FAIL", "ROP_ATOM_REJECTS",
                     "ROP_ATOM_END", "ROP_FULL_BASE", "ROP_FULL_CFG",
                     "ROP_FULL_CTL", "ROP_FULL_BLEND0", "ROP_FULL_BLEND1",
                     "ROP_FULL_BLEND2", "ROP_FULL_BLEND3",
                     "ROP_FULL_CONST", "ROP_FULL_PARTIAL",
                     "ROP_FULL_RESOLVE", "ROP_FULL_JOBS", "ROP_FULL_GROUPS",
                     "ROP_FULL_FAST_FRAGS", "ROP_FULL_FALLBACK_FRAGS",
                     "ROP_FULL_HAZARDS", "ROP_FULL_COLLISIONS",
                     "ROP_FULL_REJECTS", "ROP_FULL_END"):
            self.assertIn(f"val {name} = 0x", host, name)
        rop = (ROOT / "hw/src/main/scala/aurora/ROP.scala").read_text()
        self.assertIn("val wideGroup = UInt(2.W)", rop)
        self.assertIn("val wide3Mode = UInt(2.W)", rop)
        self.assertIn("val wide4Mode", rop)
        self.assertIn("val wide4NormalMode", rop)
        self.assertIn("val wide4Reserved", rop)
        self.assertIn("sM8FragReq", rop)
        self.assertIn("m8ColorLoadNeedV", rop)
        self.assertIn("val atomMode", rop)
        self.assertIn("val atomFormat", rop)
        self.assertIn("val atomOp", rop)
        self.assertIn("val atomReserved", rop)
        self.assertIn("val fullCtl", rop)
        self.assertIn("val fullBlend0", rop)
        self.assertIn("val fullConst", rop)
        self.assertIn("val fullPartial", rop)
        self.assertIn("val fullResolve", rop)
        self.assertIn("sO8FragReq", rop)
        self.assertIn("sEzStencilWr", rop)
        self.assertIn("extBlend8Word", rop)
        self.assertIn("atomApply64", rop)
        self.assertIn("sAGFragReq", rop)
        self.assertIn("atomApplyWord", rop)
        self.assertIn("sQFragReq", rop)
        self.assertIn("sEFragReq", rop)
        self.assertIn("sW4Init", rop)
        block = (ROOT / "hw/src/main/scala/aurora/BlockIO.scala").read_text()
        for name in ("wide2FastJobs", "wide2Quads", "wide2FastFrags",
                     "wide2FallbackFrags", "wide2HazardQuads",
                     "wide2Collisions", "wide3Jobs", "wide3FastJobs",
                     "wide3Groups", "wide3FastFrags", "wide3PassedFrags",
                     "wide3FallbackFrags", "wide3HazardGroups",
                     "wide3Collisions", "wide4Jobs", "wide4FastJobs",
                     "wide4Groups", "wide4FastFrags", "wide4PassedFrags",
                     "wide4RejectedFrags", "wide4FallbackFrags",
                     "wide4HazardGroups", "wide4Collisions",
                     "wide4HzSkips", "atomJobs", "atomFastJobs",
                     "atomGroups", "atomFastFrags", "atomSerialFrags",
                     "atomFallbackJobs", "atomFallbackFrags",
                     "atomLineLoads", "atomLineHits", "atomLineWrites",
                     "atomHazardGroups", "atomCollisions", "atomUpdates",
                     "atomMaskSkips", "atomCasOk", "atomCasFail",
                     "atomRejects"):
            self.assertIn(f"val {name}", block, name)
        self.assertIn("if (c.ropWide) Some(Output", block)
        self.assertIn("if (c.ropAtom) Some(Output", block)
        for name in ("fullJobs", "fullGroups", "fullFastFrags",
                     "fullFallbackFrags", "fullHazards", "fullCollisions",
                     "fullRejects"):
            self.assertIn(f"val {name}", block, name)
        self.assertIn("if (c.ropWide) Some(Output", block)
        top = (ROOT / "hw/src/main/scala/aurora/AuroraTop.scala").read_text()
        self.assertIn("ropWide4Mode", top)
        self.assertIn("ropWide4CtlRaw", top)
        self.assertIn("ropWide4NormalMode", top)
        self.assertIn("ropWide4Reserved", top)
        self.assertIn("HostRegs.ROP_WIDE4_CTL", top)
        self.assertIn("ropAtomCtlRaw", top)
        self.assertIn("HostRegs.ROP_ATOM_CTL", top)
        sim = (ROOT / "sim/main.cpp").read_text()
        self.assertIn("REG_ROP_ATOM_CFG", sim)
        self.assertIn("REG_ROP_ATOM_OP", sim)

    def test_reserved_wide_modes_fault_without_writes(self):
        for mode in (2, 3):
            mem = config_mem()
            write_fragments(mem, 0x0000, [
                Fragment(0, 0, color=rgba(1, 2, 3, 4)),
            ])
            before = bytes(mem)
            cfg = RopConfig(frag_base=0, color_base=0x1000, depth_base=0x2000,
                            frag_count=1, width=8, height=4,
                            color_format=COLOR_RGBA8, wide_mode=mode)
            res = run_rop(mem, cfg)
            self.assertEqual(res.fault, FAULT_UNSUPPORTED)
            self.assertEqual(bytes(mem), before)

    def test_reserved_wide_group_modes_fault_without_writes(self):
        for group in (2, 3):
            mem = config_mem()
            write_fragments(mem, 0x0000, [
                Fragment(0, 0, color=rgba(1, 2, 3, 4)),
            ])
            before = bytes(mem)
            cfg = RopConfig(frag_base=0, color_base=0x1000, depth_base=0x2000,
                            frag_count=1, width=8, height=4,
                            color_format=COLOR_RGBA8, wide_mode=1,
                            wide_group=group)
            res = run_rop(mem, cfg)
            self.assertEqual(res.fault, FAULT_UNSUPPORTED)
            self.assertEqual(bytes(mem), before)

    def test_reserved_wide3_modes_fault_without_writes(self):
        mem = config_mem()
        write_fragments(mem, 0x0000, [
            Fragment(0, 0, color=rgba(1, 2, 3, 4)),
        ])
        before = bytes(mem)
        cfg = RopConfig(frag_base=0, color_base=0x1000, depth_base=0x2000,
                        frag_count=1, width=8, height=4,
                        color_format=COLOR_RGBA8, wide_mode=1,
                        wide3_mode=3)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_UNSUPPORTED)
        self.assertEqual(bytes(mem), before)

    def test_mode0_ignores_wide3_selector(self):
        mem0 = config_mem()
        mem1 = config_mem()
        frags = [Fragment(x, 0, depth=0x100 + x, color=rgba(x * 20, 40, 80, 0x80))
                 for x in range(4)]
        write_fragments(mem0, 0, frags)
        write_fragments(mem1, 0, frags)
        base = dict(frag_base=0, color_base=0x1000, depth_base=0x2000,
                    frag_count=4, width=8, height=4, early_z=True,
                    depth_enable=True, depth_func=DEPTH_LESS, count_out=0x3F00)
        r0 = run_rop(mem0, RopConfig(wide_mode=0, wide3_mode=0, **base))
        r1 = run_rop(mem1, RopConfig(wide_mode=0, wide3_mode=3, **base))
        self.assertEqual(copy_result(r1), copy_result(r0))
        self.assertEqual(bytes(mem1), bytes(mem0))

    def test_mode0_ignores_wide_group_selector(self):
        mem0 = config_mem()
        mem1 = config_mem()
        frags = [Fragment(x, 0, color=rgba(x * 20, 40, 80, 0x80))
                 for x in range(4)]
        write_fragments(mem0, 0, frags)
        write_fragments(mem1, 0, frags)
        base = dict(frag_base=0, color_base=0x1000, depth_base=0x2000,
                    frag_count=4, width=8, height=4)
        r0 = run_rop(mem0, RopConfig(wide_mode=0, wide_group=0, **base))
        r1 = run_rop(mem1, RopConfig(wide_mode=0, wide_group=1, **base))
        self.assertEqual(copy_result(r1), copy_result(r0))
        self.assertEqual(bytes(mem1), bytes(mem0))

    def test_reserved_wide4_modes_fault_without_writes(self):
        mem = config_mem()
        frags = [Fragment(1, 0, depth=0x100, color=rgba(5, 6, 7, 8),
                          coverage=0xF,
                          sample_depths=(0x10, 0x20, 0x30, 0x40))]
        write_msaa_fragments(mem, 0, frags, 4)
        before = bytes(mem)
        cfg = RopConfig(frag_base=0, color_base=0x1000, depth_base=0x2000,
                        frag_count=1, width=8, height=4, samples=4,
                        sample_mask=0xF, early_z=True, depth_enable=True,
                        depth_write=False, depth_func=DEPTH_LESS,
                        wide_mode=1, wide4_mode=3)
        res = run_rop(mem, cfg)
        self.assertEqual(res.fault, FAULT_UNSUPPORTED)
        self.assertEqual(res.passed, 0)
        self.assertEqual(bytes(mem), before)

    def test_reserved_wide8_control_faults_without_writes(self):
        for kwargs in (
            dict(wide4_normal_mode=3),
            dict(wide4_normal_mode=1, wide4_reserved_bits=0x10),
            dict(wide4_mode=1, wide4_normal_mode=1),
        ):
            mem = config_mem()
            frags = [Fragment(1, 0, depth=0x100, color=rgba(5, 6, 7, 8),
                              coverage=0xFF,
                              sample_depths=tuple(0x10 + s for s in range(8)))]
            write_msaa_fragments(mem, 0, frags, 8)
            before = bytes(mem)
            cfg = RopConfig(
                frag_base=0, color_base=0x1000, depth_base=0x2000,
                frag_count=1, width=8, height=4, samples=8,
                sample_mask=0xFF, depth_enable=True, depth_write=False,
                depth_func=DEPTH_LESS, wide_mode=1, **kwargs)
            res = run_rop(mem, cfg)
            self.assertEqual(res.fault, FAULT_UNSUPPORTED, kwargs)
            self.assertEqual(res.passed, 0)
            self.assertEqual(bytes(mem), before)

    def test_mode0_ignores_wide4_selector(self):
        for w4 in (1, 2, 3):
            mem0 = config_mem()
            mem1 = config_mem()
            frags = [Fragment(x, 0, depth=0x40 + x,
                              color=rgba(x * 20, 40, 80, 0x80),
                              coverage=0xF,
                              sample_depths=(0x10, 0x20, 0x30, 0x40))
                     for x in range(4)]
            write_msaa_fragments(mem0, 0, frags, 4)
            write_msaa_fragments(mem1, 0, frags, 4)
            base = dict(frag_base=0, color_base=0x1000, depth_base=0x2000,
                        frag_count=4, width=8, height=4, samples=4,
                        sample_mask=0xF, early_z=True, depth_enable=True,
                        depth_write=False, depth_func=DEPTH_LESS)
            r0 = run_rop(mem0, RopConfig(wide_mode=0, wide4_mode=0, **base))
            r1 = run_rop(mem1, RopConfig(wide_mode=0, wide4_mode=w4, **base))
            self.assertEqual(copy_result(r1), copy_result(r0))
            self.assertEqual(bytes(mem1), bytes(mem0))

    def test_mode0_ignores_wide8_selectors(self):
        for kwargs in (dict(wide4_normal_mode=2),
                       dict(wide4_normal_mode=2,
                            wide4_reserved_bits=0x10)):
            mem0 = config_mem()
            mem1 = config_mem()
            frags = [Fragment(x * 2, 0, depth=0x40 + x,
                              color=rgba(x * 20, 40, 80, 0x80),
                              coverage=0xFF,
                              sample_depths=tuple(0x10 + s + 4 * x
                                                  for s in range(8)))
                     for x in range(4)]
            write_msaa_fragments(mem0, 0, frags, 8)
            write_msaa_fragments(mem1, 0, frags, 8)
            base = dict(frag_base=0, color_base=0x1000, depth_base=0x2000,
                        frag_count=4, width=16, height=4, samples=8,
                        sample_mask=0xFF, depth_enable=True,
                        depth_write=True, depth_func=DEPTH_LESS,
                        blend_mode=BLEND_SRC_ALPHA)
            r0 = run_rop(mem0, RopConfig(wide_mode=0, **base))
            r1 = run_rop(mem1, RopConfig(wide_mode=0, **kwargs, **base))
            self.assertEqual(copy_result(r1), copy_result(r0))
            self.assertEqual(bytes(mem1), bytes(mem0))


    def test_reserved_full_controls_fault_without_writes(self):
        frags = [Fragment(0, 0, color=rgba(1, 2, 3, 4))]
        cases = [
            dict(wide_mode=1, full_reserved=True),
            dict(wide_mode=1, full_group_lanes=3, wide4_normal_mode=1),
            dict(wide_mode=1, full_group_lanes=3, wide4_mode=1),
            dict(wide_mode=0, full_group_lanes=1),
            dict(wide_mode=1, ext_blend_enable=True,
                 ext_blend=((15, 0, 0, 0, False),) * 4),
            dict(wide_mode=1, ext_blend_enable=True,
                 ext_blend=((0, 0, 5, 0, False),) * 4),
            dict(wide_mode=1, partial_enable=True, partial_rect=1),
            dict(wide_mode=1, partial_enable=True,
                 partial_rect=(0 | (1 << 8) | (16 << 16) | (8 << 24))),
            dict(wide_mode=1, partial_enable=True,
                 partial_rect=(0 | (0 << 8) | (16 << 16) | (8 << 24)),
                 resolve_sample_mask=0x20),
            dict(wide_mode=1, alias_check=True, samples=4,
                 sample_mask=0xF, resolve_enable=True, resolve_base=0x1000),
        ]
        for kw in cases:
            with self.subTest(kw=kw):
                mem = config_mem(0x20000)
                write_fragments(mem, 0, frags)
                before = bytes(mem)
                base = dict(frag_base=0, color_base=0x1000,
                            depth_base=0x2000, frag_count=1,
                            width=16, height=8)
                base.update(kw)
                res = run_rop(mem, RopConfig(**base))
                self.assertEqual(res.fault, FAULT_UNSUPPORTED, kw)
                self.assertEqual(bytes(mem), before)

class TestRopWideModel(unittest.TestCase):
    def run_pair(self, fragments, wide_group=0, wide3_mode=0, wide4_mode=0,
                 wide4_normal_mode=0, wide4_reserved_bits=0, **kw):
        base = dict(frag_base=0x0000, color_base=0x1000, depth_base=0x2000,
                    frag_count=len(fragments), width=8, height=4)
        base.update(kw)
        mem0 = config_mem()
        mem1 = config_mem()
        # Deterministic prefill of colour/depth/stencil state.
        for off in range(0x1000, 0x1200, 4):
            struct.pack_into("<I", mem0, off, (off * 2654435761) & 0xFFFFFFFF)
        for off in range(0x2000, 0x2400, 4):
            struct.pack_into("<I", mem0, off, ((off * 40503) & 0xFFFFFF) |
                             ((0x20 + (off >> 2) & 0x3F) << 24))
        for i in range(0x200):
            mem0[0x3000 + i] = (0x40 + i * 7) & 0xFF
        mem1[:] = mem0
        if base.get("samples", 1) >= 4:
            write_msaa_fragments(mem0, base["frag_base"], fragments,
                                 base["samples"])
            write_msaa_fragments(mem1, base["frag_base"], fragments,
                                 base["samples"])
        else:
            write_fragments(mem0, base["frag_base"], fragments)
            write_fragments(mem1, base["frag_base"], fragments)
        cfg0 = RopConfig(wide_mode=0, wide_group=0, wide3_mode=0,
                         wide4_mode=0, wide4_normal_mode=0,
                         wide4_reserved_bits=0, **base)
        cfg1 = RopConfig(wide_mode=1, wide_group=wide_group,
                         wide3_mode=wide3_mode, wide4_mode=wide4_mode,
                         wide4_normal_mode=wide4_normal_mode,
                         wide4_reserved_bits=wide4_reserved_bits,
                         **base)
        res0 = run_rop(mem0, cfg0)
        res1 = run_rop(mem1, cfg1)
        self.assertEqual(copy_result(res1), copy_result(res0))
        self.assertEqual(bytes(mem1), bytes(mem0))
        return mem1, res1

    def test_same_pixel_collision_order(self):
        frags = [
            Fragment(3, 2, depth=0x100, color=rgba(200, 10, 90, 0xC0),
                     color64=rgba16(0x8000, 0x4000, 0x2000, 0xFFFF)),
            Fragment(3, 2, depth=0x080, color=rgba(20, 240, 130, 0x40),
                     color64=rgba16(0x1234, 0x5678, 0x9ABC, 0x8000)),
            Fragment(3, 2, depth=0x080, color=rgba(7, 8, 9, 10),
                     color64=rgba16(0x1111, 0x2222, 0x3333, 0x4444)),
        ]
        self.run_pair(frags, depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS,
                      blend_mode=BLEND_ADDITIVE, write_mask=0xF)
        self.run_pair(frags, depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS,
                      blend_mode=BLEND_SRC_ALPHA, write_mask=0xF,
                      color_format=COLOR_RGBA16,
                      color_base=0x1000)
        self.run_pair(frags, depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS,
                      blend_mode=BLEND_ADDITIVE, write_mask=0xB,
                      color_format=COLOR_RGB10A2)
        self.run_pair(frags, depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS,
                      blend_mode=BLEND_SRC_ALPHA, write_mask=0x7,
                      color_format=COLOR_SRGB8A8)

    def test_stencil_collision_d24s8_and_d32(self):
        frags = [
            Fragment(2, 1, depth=0x100, color=rgba(1, 2, 3, 4)),
            Fragment(2, 1, depth=0x080, color=rgba(5, 6, 7, 8)),
            Fragment(3, 1, depth=0x080, color=rgba(9, 10, 11, 12)),
            Fragment(2, 1, depth=0x040, color=rgba(13, 14, 15, 16)),
        ]
        for dfmt in (DEPTH_D24S8, DEPTH_D32):
            self.run_pair(
                frags, depth_format=dfmt, depth_enable=True,
                depth_write=True, depth_func=DEPTH_LESS,
                stencil_enable=True, stencil_func=STENCIL_EQUAL,
                stencil_ref=0x40, stencil_read_mask=0xFF,
                stencil_write_mask=0xFF, stencil_zpass=STENCIL_INCR_SAT,
                stencil_zfail=STENCIL_REPLACE,
                stencil_sfail=STENCIL_REPLACE, stencil_base=0x3000)

    def test_odd_tail_and_out_of_range_fallback(self):
        frags = [Fragment(x, 0, depth=0x40 + x, color=rgba(x, 1, 2, 3))
                 for x in range(5)]
        self.run_pair(frags, depth_enable=True, depth_write=True,
                      depth_func=DEPTH_LESS, blend_mode=BLEND_ADDITIVE)
        # Pair starts in range; lane 1 is out of range: lane 0 effects stay,
        # lane 1 faults with code 2 exactly like the serial stream.
        oor = [Fragment(0, 0, color=rgba(9, 8, 7, 6)),
               Fragment(8, 0, color=rgba(1, 1, 1, 1)),
               Fragment(2, 0, color=rgba(2, 2, 2, 2))]
        _, res = self.run_pair(oor, width=8, height=4)
        self.assertEqual(res.fault, FAULT_OUT_OF_RANGE)

    def test_quad_group_model_equivalence(self):
        # wide_mode=1 wide_group=1 (4-lane quad) has the same per-fragment
        # ordering semantics as serial; the model rejects reserved groups and
        # accepts group 0/1 identically.
        frags = [
            Fragment(1, 0, depth=0x100, color=rgba(200, 10, 90, 0xC0)),
            Fragment(1, 0, depth=0x080, color=rgba(20, 240, 130, 0x40)),
            Fragment(1, 0, depth=0x080, color=rgba(7, 8, 9, 10)),
            Fragment(2, 0, depth=0x0C0, color=rgba(40, 50, 60, 0x80)),
            Fragment(3, 0, depth=0x090, color=rgba(70, 80, 90, 0x20)),
        ]
        for kw in (
            dict(depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                 blend_mode=BLEND_ADDITIVE, write_mask=0xF),
            dict(color_format=COLOR_RGBA16, blend_mode=BLEND_SRC_ALPHA,
                 depth_format=DEPTH_D24S8, depth_enable=True,
                 depth_write=True, depth_func=DEPTH_LESS),
            dict(depth_format=DEPTH_D32, depth_enable=True, depth_write=True,
                 depth_func=DEPTH_LESS, stencil_enable=True,
                 stencil_func=STENCIL_EQUAL, stencil_ref=0x40,
                 stencil_write_mask=0xFF, stencil_zpass=STENCIL_INCR_SAT,
                 stencil_zfail=STENCIL_REPLACE, stencil_sfail=STENCIL_REPLACE,
                 blend_mode=BLEND_ADDITIVE),
        ):
            self.run_pair(frags, wide_group=1, **kw)

    def test_wide_mode_preserves_other_jobs(self):
        # Clear and MSAA/resolve/early-Z jobs use the serial path in the RTL
        # while wide_mode=1 is selected; the model must preserve semantics.
        for kw in (
            dict(clear_mask=0x7, clear_depth=0x123456, clear_stencil=0x5A,
                 depth_format=DEPTH_D24S8, stencil_base=0x3000),
            dict(samples=4, sample_mask=0xF, depth_format=DEPTH_D24,
                 depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                 resolve_base=0x3800, resolve_enable=True),
            dict(samples=4, sample_mask=0xF, depth_format=DEPTH_D24,
                 depth_enable=True, depth_write=False, depth_func=DEPTH_LESS,
                 early_z=True, count_out=0x3F00),
            dict(samples=8, sample_mask=0xFF, depth_format=DEPTH_D24,
                 depth_enable=False, alpha_to_coverage=True,
                 alpha_to_one=True),
        ):
            frags = []
            if kw.get("samples", 1) >= 4 and not kw.get("clear_mask"):
                frags = [Fragment(1, 0, depth=0x40, color=rgba(5, 6, 7, 0x80),
                                  coverage=0xF,
                                  sample_depths=(0x10, 0x20, 0x30, 0x40))]
                if kw["samples"] == 8:
                    frags[0] = Fragment(1, 0, depth=0x40,
                                        color=rgba(5, 6, 7, 0x80),
                                        coverage=0xFF,
                                        sample_depths=(0x10, 0x20, 0x30, 0x40,
                                                       0x50, 0x60, 0x70, 0x80))
            self.run_pair(frags, **kw)

    def test_wide3_earlyz_model_equivalence(self):
        # Bounded 2/4-lane early-Z pairing has the exact serial survivor
        # compaction, z counters, stencil/bounds/bias semantics and countOut.
        frags = [Fragment((x * 3) % 5, (x * 5) % 4, depth=0x100 + x * 0x31,
                          color=rgba(10 + x, 20 + x, 30 + x, 0x80))
                 for x in range(9)]
        for w3 in (1, 2):
            for dfmt, st in ((DEPTH_D24, False), (DEPTH_D24S8, True),
                             (DEPTH_D32, True)):
                kw = dict(
                    early_z=True, depth_enable=True, depth_write=False,
                    depth_func=DEPTH_LESS, count_out=0x3F00,
                    depth_format=dfmt, stencil_enable=st,
                    stencil_func=STENCIL_ALWAYS, stencil_ref=0x40,
                    stencil_read_mask=0xFF, stencil_write_mask=0,
                    stencil_base=0x3000)
                self.run_pair(frags, wide3_mode=w3, **kw)
            self.run_pair(frags, wide3_mode=w3, early_z=True,
                          depth_enable=True, depth_write=False,
                          depth_func=DEPTH_ALWAYS, count_out=0x3F00,
                          depth_bounds_enable=True, depth_bounds_min=0x100,
                          depth_bounds_max=0x180, depth_bias=-4)
        # Out-of-range group falls back at lane 0 preserving fault code 2.
        oor = [Fragment(8, 0, color=rgba(1, 2, 3, 4)),
               Fragment(0, 0, color=rgba(5, 6, 7, 8)),
               Fragment(1, 0, color=rgba(9, 10, 11, 12)),
               Fragment(2, 0, color=rgba(13, 14, 15, 16))]
        for w3 in (1, 2):
            self.run_pair(oor, wide3_mode=w3, early_z=True,
                          depth_enable=True, depth_func=DEPTH_LESS,
                          count_out=0x3F00)

    def test_wide3_earlyz_hiz_and_msaa_serial_fallback(self):
        frags = [Fragment(x, 0, depth=0x100 + x * 0x10,
                          color=rgba(x, 1, 2, 3)) for x in range(4)]
        # Hi-Z stays on the exact serial path under the wide3 selector.
        for w3 in (1, 2):
            self.run_pair(frags, wide3_mode=w3, early_z=True,
                          depth_enable=True, depth_write=False,
                          depth_func=DEPTH_LESS, hiz_enable=True,
                          count_out=0x3F00, width=8, height=4)
        # 4x MSAA early-Z is also ineligible and uses the exact serial path.
        mfrags = [Fragment(1, 0, depth=0x40, color=rgba(1, 2, 3, 4),
                           coverage=0xF,
                           sample_depths=(0x10, 0x20, 0x30, 0x40)),
                  Fragment(1, 0, depth=0x80, color=rgba(5, 6, 7, 8),
                           coverage=0x5,
                           sample_depths=(0x10, 0x20, 0x30, 0x80))]
        self.run_pair(mfrags, wide3_mode=1, early_z=True, samples=4,
                      sample_mask=0xF, depth_format=DEPTH_D24,
                      depth_enable=True, depth_write=False,
                      depth_func=DEPTH_LESS, count_out=0x3F00)

    def test_wide4_msaa_earlyz_model_equivalence(self):
        frags = [
            Fragment((x * 3) % 5, (x * 5) % 4,
                     depth=0x100 + x * 0x31,
                     color=rgba(10 + x, 20 + x, 30 + x, 0x80),
                     coverage=(0xF if x % 3 else 0x5),
                     sample_depths=(0x100 + x * 0x20, 0x80 + x * 0x10,
                                    0x200 + x * 0x30, 0x40 + x * 0x20))
            for x in range(9)
        ]
        for w4 in (1, 2):
            for dfmt, st in ((DEPTH_D24, False), (DEPTH_D24S8, True),
                             (DEPTH_D32, True)):
                kw = dict(
                    samples=4, sample_mask=0xF, early_z=True,
                    depth_enable=True, depth_write=False,
                    depth_func=DEPTH_LESS, count_out=0x3F00,
                    depth_format=dfmt, stencil_enable=st,
                    stencil_func=STENCIL_ALWAYS, stencil_ref=0x40,
                    stencil_read_mask=0xFF, stencil_write_mask=0,
                    stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
                    stencil_zpass=STENCIL_KEEP, stencil_base=0x3000,
                    hiz_enable=True)
                self.run_pair(frags, wide4_mode=w4, **kw)
            self.run_pair(frags, wide4_mode=w4, samples=4, sample_mask=0xF,
                          early_z=True, depth_enable=True, depth_write=False,
                          depth_func=DEPTH_ALWAYS, count_out=0x3F00,
                          depth_bounds_enable=True, depth_bounds_min=0x80,
                          depth_bounds_max=0x180, depth_bias=-4)
        # Out-of-range group falls back at lane 0 preserving fault code 2.
        oor = [
            Fragment(0, 0, depth=0x100, coverage=0xF,
                     sample_depths=(0x10, 0x20, 0x30, 0x40)),
            Fragment(8, 0, depth=0x100, coverage=0xF,
                     sample_depths=(0x10, 0x20, 0x30, 0x40)),
            Fragment(1, 0, depth=0x100, coverage=0xF,
                     sample_depths=(0x10, 0x20, 0x30, 0x40)),
            Fragment(2, 0, depth=0x100, coverage=0xF,
                     sample_depths=(0x10, 0x20, 0x30, 0x40)),
        ]
        for w4 in (1, 2):
            _, res = self.run_pair(
                oor, wide4_mode=w4, samples=4, sample_mask=0xF,
                early_z=True, depth_enable=True, depth_write=False,
                depth_func=DEPTH_LESS, count_out=0x3F00, width=8)
            self.assertEqual(res.fault, FAULT_OUT_OF_RANGE)

    def test_wide4_strict_serial_fallbacks(self):
        # Clear, resolve, MRT, 8x MSAA and query-armed early-Z stay exact
        # (unsupported query combination faults 3).
        self.run_pair([], wide4_mode=2, clear_mask=0x6,
                      depth_format=DEPTH_D24S8, samples=4, sample_mask=0xF)
        mfrags = [Fragment(1, 0, depth=0x40, color=rgba(5, 6, 7, 0x80),
                           coverage=0xF,
                           sample_depths=(0x10, 0x20, 0x30, 0x40)),
                  Fragment(1, 0, depth=0x80, color=rgba(9, 10, 11, 0x90),
                           coverage=0x5,
                           sample_depths=(0x10, 0x20, 0x30, 0x80))]
        self.run_pair(mfrags, wide4_mode=2, samples=4, sample_mask=0xF,
                      depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=True, depth_func=DEPTH_LESS,
                      resolve_base=0x3800, resolve_enable=True)
        self.run_pair(mfrags, wide4_mode=2, samples=4, sample_mask=0xF,
                      depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=False, depth_func=DEPTH_LESS, early_z=True,
                      count_out=0x3F00, color_count=2)
        f8 = [Fragment(x, 0, depth=0x40, color=rgba(5, 6, 7, 0x80),
                       coverage=0xFF,
                       sample_depths=tuple(0x10 + s for s in range(8)))
              for x in range(4)]
        self.run_pair(f8, wide4_mode=2, samples=8, sample_mask=0xFF,
                      depth_format=DEPTH_D24, depth_enable=True,
                      depth_write=False, depth_func=DEPTH_LESS, early_z=True,
                      count_out=0x3F00)
        _, res = self.run_pair(
            mfrags, wide4_mode=2, samples=4, sample_mask=0xF,
            depth_format=DEPTH_D24, depth_enable=True, depth_write=False,
            depth_func=DEPTH_LESS, early_z=True, count_out=0x3F00,
            query_addr=0x3F80)
        self.assertEqual(res.fault, FAULT_UNSUPPORTED)

    def test_random_wide4_msaa_earlyz_equivalence(self):
        rng = random.Random(0x6A5D44)
        for t in range(24):
            w4 = 1 if (t % 2 == 0) else 2
            width = rng.randint(1, 8)
            height = rng.randint(1, 4)
            dfmt = rng.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
            st = (dfmt != DEPTH_D24) and (rng.random() < 0.5)
            hz = rng.random() < 0.4
            d_f = (rng.choice([DEPTH_LESS, DEPTH_LEQUAL, DEPTH_ALWAYS,
                               DEPTH_GREATER, DEPTH_GEQUAL]) if hz
                   else rng.randrange(8))
            n = rng.randint(0, 7)
            frags = []
            for _ in range(n):
                depths = tuple(rng.getrandbits(24) for _ in range(4))
                frags.append(Fragment(
                    rng.randrange(width), rng.randrange(height),
                    depth=rng.getrandbits(24),
                    color=rng.getrandbits(32),
                    coverage=rng.randrange(16),
                    sample_depths=depths))
            self.run_pair(
                frags, wide4_mode=w4, samples=4, sample_mask=0xF,
                early_z=True, depth_enable=True, depth_write=False,
                depth_func=d_f, depth_format=dfmt, count_out=0x3F00,
                stencil_enable=st, stencil_func=rng.randrange(8),
                stencil_ref=rng.randrange(256),
                stencil_read_mask=rng.randrange(256),
                stencil_write_mask=0,
                stencil_sfail=STENCIL_KEEP, stencil_zfail=STENCIL_KEEP,
                stencil_zpass=STENCIL_KEEP, stencil_base=0x3000,
                depth_bounds_enable=rng.random() < 0.25,
                depth_bounds_min=rng.randrange(0x800),
                depth_bounds_max=rng.randrange(0x800, 0x1000),
                depth_bias=rng.randint(-64, 64), hiz_enable=hz)

    def test_wide8_normal_msaa_model_equivalence(self):
        def frags8(n, width=8, height=4, fmt=COLOR_RGBA8):
            out = []
            for k in range(n):
                depths = tuple(0x700 - (k % 4) * 0x30 - s * 2
                               for s in range(8))
                out.append(Fragment(
                    (k * 2) % width, (k // 3) % height,
                    depth=depths[0],
                    color=rgba(10 + 30 * k, 20 + 5 * k, 30 + 7 * k,
                               0x80 + k * 8),
                    color64=rgba16(0x1000 + 0x111 * k, 0x2000 + k,
                                   0x3000 + 3 * k, 0x8000 + 0x101 * k),
                    coverage=0xFF, sample_depths=depths))
            return out

        for w8 in (1, 2):
            for cfmt, cbase in ((COLOR_RGBA8, 0x1000),
                                (COLOR_RGB10A2, 0x1000),
                                (COLOR_SRGB8A8, 0x1000),
                                (COLOR_RGBA16, 0x1000)):
                self.run_pair(
                    frags8(5, fmt=cfmt), wide4_normal_mode=w8,
                    samples=8, sample_mask=0xFF, color_format=cfmt,
                    color_base=cbase, depth_base=0x2000,
                    depth_enable=True, depth_write=True,
                    depth_func=DEPTH_LESS, blend_mode=BLEND_ADDITIVE,
                    write_mask=0xF, width=8, height=4)
            for dfmt, st in ((DEPTH_D24, False), (DEPTH_D24S8, True),
                             (DEPTH_D32, True)):
                self.run_pair(
                    frags8(7), wide4_normal_mode=w8, samples=8,
                    sample_mask=0xFF, depth_format=dfmt,
                    stencil_enable=st, stencil_func=STENCIL_ALWAYS,
                    stencil_ref=0x40, stencil_write_mask=0xFF,
                    stencil_zpass=STENCIL_INCR_SAT if st else STENCIL_KEEP,
                    stencil_zfail=STENCIL_KEEP, stencil_sfail=STENCIL_KEEP,
                    stencil_base=0x3000, depth_enable=True,
                    depth_write=True, depth_func=DEPTH_LESS,
                    blend_mode=BLEND_SRC_ALPHA, write_mask=0xF,
                    width=8, height=4)
            self.run_pair(
                frags8(4), wide4_normal_mode=w8, samples=8,
                sample_mask=0xFF, depth_enable=True, depth_write=True,
                depth_func=DEPTH_ALWAYS, depth_bounds_enable=True,
                depth_bounds_min=0x500, depth_bounds_max=0x800,
                depth_bias=-8, blend_mode=BLEND_ADDITIVE,
                write_mask=0xF, width=8, height=4)
            self.run_pair(
                frags8(4), wide4_normal_mode=w8, samples=8,
                sample_mask=0xA5, depth_enable=True, depth_write=True,
                depth_func=DEPTH_LESS, blend_mode=BLEND_SRC_ALPHA,
                write_mask=0x0, width=8, height=4)
            self.run_pair(
                frags8(4), wide4_normal_mode=w8, samples=8,
                sample_mask=0xFF, depth_enable=True, depth_write=True,
                depth_func=DEPTH_LESS, blend_mode=BLEND_ADDITIVE,
                query_addr=0x3F80, width=8, height=4)
        # Same-pixel collision and out-of-range group fallback.
        collision = [
            Fragment(1, 0, depth=0x700 - k * 0x40,
                     color=rgba(20 + 30 * k, 40 + k, 60, 0x80),
                     coverage=0xFF,
                     sample_depths=tuple(0x700 - k * 0x40 - s * 2
                                         for s in range(8)))
            for k in range(4)
        ]
        for w8 in (1, 2):
            self.run_pair(collision, wide4_normal_mode=w8, samples=8,
                          sample_mask=0xFF, depth_enable=True,
                          depth_write=True, depth_func=DEPTH_LESS,
                          blend_mode=BLEND_SRC_ALPHA, write_mask=0xF,
                          width=8, height=4)
            oor = [Fragment(0, 0, depth=0x500, coverage=0xFF,
                            sample_depths=tuple(0x500 - s * 2
                                                for s in range(8))),
                   Fragment(8, 0, depth=0x400, coverage=0xFF,
                            sample_depths=tuple(0x400 - s * 2
                                                for s in range(8))),
                   Fragment(2, 0, depth=0x300, coverage=0xFF,
                            sample_depths=tuple(0x300 - s * 2
                                                for s in range(8))),
                   Fragment(4, 0, depth=0x200, coverage=0xFF,
                            sample_depths=tuple(0x200 - s * 2
                                                for s in range(8)))]
            _, res = self.run_pair(
                oor, wide4_normal_mode=w8, samples=8, sample_mask=0xFF,
                depth_enable=True, depth_write=True, depth_func=DEPTH_LESS,
                width=8, height=4)
            self.assertEqual(res.fault, FAULT_OUT_OF_RANGE)

    def test_wide8_strict_serial_fallbacks(self):
        mfrags = [
            Fragment(0, 0, depth=0x500, color=rgba(5, 6, 7, 0x80),
                     coverage=0xFF,
                     sample_depths=tuple(0x500 - s * 2 for s in range(8))),
            Fragment(2, 0, depth=0x400, color=rgba(9, 10, 11, 0x90),
                     coverage=0xFF,
                     sample_depths=tuple(0x400 - s * 2 for s in range(8))),
        ]
        self.run_pair([], wide4_normal_mode=2, clear_mask=0x1,
                      samples=8, sample_mask=0xFF, clear_color0=0x11223344)
        self.run_pair(mfrags, wide4_normal_mode=2, samples=8,
                      sample_mask=0xFF, depth_enable=True, depth_write=False,
                      depth_func=DEPTH_LESS, resolve_enable=True,
                      resolve_base=0x3800)
        self.run_pair(mfrags, wide4_normal_mode=2, samples=8,
                      sample_mask=0xFF, alpha_to_coverage=True,
                      alpha_to_one=True, depth_enable=False)
        self.run_pair(mfrags, wide4_normal_mode=2, samples=8,
                      sample_mask=0xFF, color_count=2, write_mask=0x0,
                      depth_enable=False)
        self.run_pair(mfrags, wide4_normal_mode=2, samples=8,
                      sample_mask=0xFF, depth_enable=True, depth_write=False,
                      depth_func=DEPTH_LESS, early_z=True, count_out=0x3F00)
        f4 = [Fragment(0, 0, depth=0x500, coverage=0xF,
                       sample_depths=(0x500, 0x4F0, 0x4E0, 0x4D0))]
        self.run_pair(f4, wide4_normal_mode=2, samples=4, sample_mask=0xF,
                      depth_enable=True, depth_write=True,
                      depth_func=DEPTH_LESS)
        f1 = [Fragment(0, 0, depth=0x500, coverage=0xFF,
                       sample_depths=tuple(0x500 - s * 2 for s in range(8)))]
        self.run_pair(f1, wide4_normal_mode=2, samples=1, sample_mask=0xFF,
                      depth_enable=True, depth_write=True,
                      depth_func=DEPTH_LESS)

    def test_random_wide8_msaa_normal_equivalence(self):
        rng = random.Random(0x6A5D48)
        for t in range(16):
            w8 = 1 if (t % 2 == 0) else 2
            lanes = 2 if w8 == 1 else 4
            width = rng.choice([4, 8, 16])
            height = rng.choice([2, 4, 8])
            n = lanes * rng.randint(1, 2)
            cfmt = rng.randrange(4)
            dfmt = rng.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
            st = dfmt != DEPTH_D24 and rng.random() < 0.5
            frags = []
            for _ in range(n):
                depths = tuple(rng.getrandbits(24) for _ in range(8))
                frags.append(Fragment(
                    rng.randrange(width), rng.randrange(height),
                    depth=depths[0], color=rng.getrandbits(32),
                    color64=rng.getrandbits(64),
                    coverage=rng.randrange(1, 256), sample_depths=depths))
            self.run_pair(
                frags, wide4_normal_mode=w8, samples=8, sample_mask=0xFF,
                width=width, height=height, color_format=cfmt,
                depth_format=dfmt, depth_enable=rng.random() < 0.75,
                depth_write=rng.random() < 0.6,
                depth_func=rng.randrange(8), blend_mode=rng.randrange(9),
                write_mask=rng.randrange(1, 16), stencil_enable=st,
                stencil_func=rng.randrange(8), stencil_ref=rng.randrange(256),
                stencil_read_mask=rng.randrange(256),
                stencil_write_mask=rng.randrange(256),
                stencil_sfail=rng.randrange(8),
                stencil_zfail=rng.randrange(8),
                stencil_zpass=rng.randrange(8), stencil_base=0x3000,
                depth_bounds_enable=rng.random() < 0.25,
                depth_bounds_min=rng.randrange(0x800),
                depth_bounds_max=rng.randrange(0x800, 0x1000),
                depth_bias=rng.randint(-64, 64),
                query_addr=0x3F80 if rng.random() < 0.25 else 0)

    def test_random_model_equivalence(self):
        rng = random.Random(0x6A5D)
        for _ in range(60):
            width = rng.randint(1, 8)
            height = rng.randint(1, 4)
            samples = rng.choice([1, 1, 4, 8])
            color_format = rng.randrange(4)
            depth_format = rng.choice([DEPTH_D24, DEPTH_D24S8, DEPTH_D32])
            n = rng.randint(0, 6)
            frags = []
            for _i in range(n):
                x = rng.randrange(width)
                y = rng.randrange(height)
                if samples >= 4:
                    depths = tuple(rng.getrandbits(24) for _ in range(samples))
                    frags.append(Fragment(
                        x, y, depth=rng.getrandbits(24),
                        color=rng.getrandbits(32),
                        color64=rng.getrandbits(64),
                        coverage=rng.randrange(1 << samples),
                        sample_depths=depths))
                else:
                    frags.append(Fragment(
                        x, y, depth=rng.getrandbits(24),
                        color=rng.getrandbits(32),
                        color64=rng.getrandbits(64)))
            kw = dict(
                width=width, height=height, samples=samples,
                sample_mask=(1 << samples) - 1 if samples >= 4 else 0xFF,
                color_format=color_format, depth_format=depth_format,
                depth_enable=rng.random() < 0.7,
                depth_write=rng.random() < 0.5,
                depth_func=rng.randrange(8),
                blend_mode=rng.randrange(9),
                write_mask=rng.randrange(16),
                stencil_enable=(depth_format != DEPTH_D24 and
                                rng.random() < 0.4),
                stencil_func=rng.randrange(8),
                stencil_ref=rng.randrange(256),
                stencil_read_mask=rng.randrange(256),
                stencil_write_mask=rng.randrange(256),
                stencil_sfail=rng.randrange(8), stencil_zfail=rng.randrange(8),
                stencil_zpass=rng.randrange(8), stencil_base=0x3000,
            )
            if kw["stencil_enable"] and samples < 4:
                # Ensure enough stencil storage for collision paths.
                kw["stencil_write_mask"] = rng.randrange(256)
            self.run_pair(frags, **kw)


if __name__ == "__main__":
    unittest.main()
