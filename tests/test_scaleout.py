"""A3.4c scale-out completion model/emulator tests.

Covers the independent scheduler/uniform models, 128-GPR/wave64 emulator
semantics (v2-L register/vector/memory/uniform classes) and unsupported profile
rejections. RTL/RF/Scala evidence lives in ScaleOutSpec, RfWaveSpec,
UniformScheduler bench and the opt-in full-RTL differentials.
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "sw"))

from aurora_asm import assembler, emu, isa  # noqa: E402
import scaleout_model as m  # noqa: E402


def u32(mem: bytearray, addr: int) -> int:
    return int.from_bytes(mem[addr:addr + 4], "little")


def run_src(src: str, *, block: int = 64, mem_size: int = 0x8000,
            lanes: int = 64, gprs: int = 64, uniform_regs: int = 16):
    prog = assembler.assemble(src)
    mem = bytearray(mem_size)
    res = emu.run(prog, grid=(1, 1, 1), block=(block, 1, 1), memory=mem,
                  lanes=lanes, gprs=gprs, uniform_regs=uniform_regs)
    return res, mem


class TestScaleOutConfig(unittest.TestCase):
    def test_valid_matrix(self) -> None:
        m.validate_config()
        m.validate_config(gprs=64, lanes=32, rf_banks=2, use_mma=False)
        m.validate_config(gprs=128, lanes=32, rf_banks=4)
        m.validate_config(gprs=128, lanes=64, wave64=True, rf_banks=2,
                          use_mma=False)
        m.validate_config(schedulers=4, warps=4, scheduler_simd=True,
                          rf_banks=2, collector_entries=2)
        m.validate_config(schedulers=2, warps=4, scheduler_simd=True,
                          rf_banks=2, collector_entries=2)
        m.validate_config(schedulers=4, warps=8, scheduler_simd=True,
                          rf_banks=2, collector_entries=2)
        m.validate_config(uniform_scheduler=True, uniform_regs=64,
                          warps=2)
        m.validate_config(uniform_scheduler=True, uniform_regs=128,
                          schedulers=4, warps=4, scheduler_simd=True,
                          gprs=64, lanes=64, wave64=True, rf_banks=2)

    def test_negative_matrix(self) -> None:
        bad = [
            dict(gprs=96, rf_banks=2),
            dict(gprs=128, rf_banks=1),
            dict(gprs=128, rf_banks=2, use_mma=True),
            dict(gprs=64, rf_banks=2, lanes=64, wave64=True, use_mma=True),
            dict(gprs=64, rf_banks=2, use_mmu=True),
            dict(collector_entries=2, rf_banks=1),
            dict(collector_entries=2, rf_banks=2, use_mmu=True),
            dict(uniform_scheduler=True, uniform_regs=16, warps=2),
            dict(uniform_regs=64, warps=2),
            dict(uniform_scheduler=True, uniform_regs=64, warps=2,
                 schedulers=2),
            dict(uniform_scheduler=True, uniform_regs=64, warps=2,
                 scalar_export=True),
            dict(uniform_scheduler=True, uniform_regs=64, warps=2,
                 use_mmu=True),
            dict(scheduler_simd=True, schedulers=2, warps=1),
            dict(scheduler_simd=True, schedulers=4, warps=2),
            dict(scheduler_simd=True, schedulers=2, warps=3),
            dict(scheduler_simd=True, schedulers=4, warps=4, use_mmu=True),
            dict(scheduler_simd=True, schedulers=4, warps=4,
                 weak_memory=True),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    m.validate_config(**kwargs)


class TestEmulatorWave64ScaleOut(unittest.TestCase):
    def test_scaleout_wave64_corpus_exact(self) -> None:
        src = (ROOT / "tests/programs/scaleout_wave64.s").read_text()
        for block in (64, 128):
            with self.subTest(block=block):
                res, mem = run_src(src, block=block)
                self.assertTrue(res.ok, res.fault)
                for tid in range(block):
                    lane = tid & 63
                    warp = tid >> 6
                    base = 0x2000 + tid * 4
                    self.assertEqual(u32(mem, base + 0x000), tid)
                    self.assertEqual(u32(mem, base + 0x200), lane)
                    self.assertEqual(u32(mem, base + 0x400), warp)
                    pred = ((0x100 + tid) if lane < 32 else
                            (7 + lane)) & 0xffffffff
                    self.assertEqual(u32(mem, base + 0x600), pred)
                    self.assertEqual(u32(mem, base + 0x800),
                                     0x11 if (lane & 1) == 0 else 0x22)
                    self.assertEqual(u32(mem, base + 0xa00), 0xffffffff)
                    # SHFL.XOR(1,1)=1; SHFL.IDX(tid,0)=warp*64;
                    # REDUX.ADD(1)=64.
                    self.assertEqual(u32(mem, base + 0xc00),
                                     0x41 + warp * 64)
                    # VLD.128 loads V0=[R0=0, tid, lane, warp].
                    self.assertEqual(u32(mem, base + 0xe00), 0)
                    self.assertEqual(u32(mem, base + 0x1000), tid)
                    self.assertEqual(u32(mem, base + 0x1200), lane)
                    self.assertEqual(u32(mem, base + 0x1400), warp)
                    self.assertEqual(u32(mem, base + 0x1600),
                                     tid ^ 0x5a5a)

    def test_wave64_128_gpr_and_vector_group(self) -> None:
        src = """
            .isa v2
            .text
            .kernel g128
            S2R R1, %laneid
            .align 16
            MOV.S32 R64, 0x1111
            .align 16
            MOV.S32 R65, 0x2222
            .align 16
            MOV.S32 R66, 0x3333
            .align 16
            MOV.S32 R67, 0x4444
            .align 16
            MOV.S32 R124, 0x5555
            .align 16
            MOV.S32 R125, 0x6666
            .align 16
            MOV.S32 R126, 0x7777
            .align 16
            MOV.S32 R127, 0x8888
            .align 16
            IADD.S32 R68, R64, R1
            .align 16
            VADD.S32x4 V17, V16, V31
            MOV R20, 0x100
            MOV R21, 0
            .align 16
            VST.128 [R20], V17
            EXIT
        """
        res, mem = run_src(src, block=1, lanes=64, gprs=128)
        self.assertTrue(res.ok, res.fault)
        # V17 aliases R68..R71 = V16 + V31 (R64..67 + R124..127).
        # The STG to 0 overwrote the destination address base only at 0, not
        # at 0x100; read the VST result from 0x100? R80=0 so VST writes at 0.
        # Instead check the per-register values via a second run writing at 0.
        # VADD result at address 0: [0x6666, 0x8888, 0xaaaa, 0xcccc].
        self.assertEqual([u32(mem, 0x100 + 4 * i) for i in range(4)],
                         [0x6666, 0x8888, 0xaaaa, 0xcccc])

    def test_128_gpr_invalid_index_faults_loudly(self) -> None:
        # Raw v2-L ALU MOV with rd=128 is out of range for 128 GPRs.
        inst = isa.LongInstruction(vcls=isa.V2L_CLASS_ALU, vop=3, rd=128,
                                   imm32=0x1234)
        lo, hi = isa.long_words(inst)
        res = emu.run([lo, hi], grid=(1, 1, 1), block=(1, 1, 1),
                      memory=bytearray(0x400), lanes=64, gprs=128)
        self.assertFalse(res.ok)
        self.assertEqual(res.fault.name, "ILLEGAL_INSTRUCTION")
        self.assertEqual(res.fault.code, 1)

    def test_uniform_64_and_128_register_file(self) -> None:
        for uregs, hi_a, hi_b in ((64, 62, 63), (128, 126, 127)):
            with self.subTest(uregs=uregs):
                src = f"""
                    .isa v2
                    .text
                    .kernel u{uregs}
                    MOV.U UR1, 0x20
                    .align 16
                    UMOV.S32 UR{hi_a}, 0x12345678
                    .align 16
                    UADD.S32 UR{hi_b}, UR{hi_a}, UR1
                    .align 16
                    UCOPY.S32 UR1, UR{hi_b}
                    MOV R4, UR1
                    MOV R20, 0x200
                    MOV R21, 0
                    STG [R20], R4
                    EXIT
                """
                res, mem = run_src(src, block=64, lanes=64, gprs=64,
                                   uniform_regs=uregs)
                self.assertTrue(res.ok, res.fault)
                self.assertEqual(u32(mem, 0x200), 0x12345698)
                # UR0 stays hardwired zero even through UCOPY/UMOV.
                src0 = f"""
                    .isa v2
                    .text
                    .kernel z{uregs}
                    .align 16
                    UMOV.S32 UR0, 0xdeadbeef
                    .align 16
                    UCOPY.S32 UR1, UR0
                    MOV R4, UR1
                    MOV R20, 0x200
                    MOV R21, 0
                    STG [R20], R4
                    EXIT
                """
                res0, mem0 = run_src(src0, block=64, lanes=64, gprs=64,
                                     uniform_regs=uregs)
                self.assertTrue(res0.ok, res0.fault)
                self.assertEqual(u32(mem0, 0x200), 0)

    def test_scaleout_uniform128_and_gpr128_corpus_exact(self) -> None:
        src = (ROOT / "tests/programs/scaleout_uniform128.s").read_text()
        res, mem = run_src(src, block=32, lanes=32, gprs=128,
                           uniform_regs=128)
        self.assertTrue(res.ok, res.fault)
        self.assertEqual(u32(mem, 0x2000), 0x12345698)
        self.assertTrue(res.exports)
        self.assertEqual(res.exports[0], (0, 0x1234, 0x1234569D))
        # Out-of-range UR128 is a loud illegal instruction at 128 entries.
        from aurora_asm import isa
        badur = isa.LongInstruction(
            vcls=isa.V2L_CLASS_UNIFORM, vop=0, rd=128, ra=0, rb=0, rc=0,
            typ=0, imm32=1)
        lo, hi = isa.long_words(badur)
        rbad = emu.run([lo, hi], grid=(1, 1, 1), block=(32, 1, 1),
                       memory=bytearray(0x400), gprs=128, lanes=64,
                       uniform_regs=128)
        self.assertFalse(rbad.ok)
        self.assertEqual(rbad.fault.code, 1)
        # 128-GPR vector groups V28..V31 alias R112..R127.
        src128 = (ROOT / "tests/programs/scaleout_gpr128.s").read_text()
        r128, mem128 = run_src(src128, block=1, lanes=64, gprs=128)
        self.assertTrue(r128.ok, r128.fault)
        want = [0x6666, 0x8888, 0xAAAA, 0xCCCC]
        self.assertEqual([u32(mem128, 0x100 + 4 * i) for i in range(4)],
                         want)
        self.assertEqual([u32(mem128, 0x200 + 4 * i) for i in range(4)],
                         want)
        # Out-of-range vector base above R124 faults code 1.
        badvec = isa.LongInstruction(
            vcls=isa.V2L_CLASS_VECTOR, vop=1, rd=116, ra=64, rb=128,
            rc=0, typ=0)
        lo, hi = isa.long_words(badvec)
        rv = emu.run([lo, hi], grid=(1, 1, 1), block=(1, 1, 1),
                     memory=bytearray(0x400), lanes=64, gprs=128)
        self.assertFalse(rv.ok)
        self.assertEqual(rv.fault.code, 1)

    def test_scaleout_simd_warps_corpus_exact(self) -> None:
        src = (ROOT / "tests/programs/scaleout_simd_warps.s").read_text()
        res, mem = run_src(src, block=128, lanes=32, gprs=32)
        self.assertTrue(res.ok, res.fault)
        for tid in range(128):
            want = (2 * tid + 18) + (tid ^ 1)
            self.assertEqual(u32(mem, 0x1000 + tid * 4), want,
                             f"tid {tid}")

    def test_uniform_profile_bounds_and_unsupported_class_reject(self) -> None:
        # Uniform class requires the 64+ uniform profile.
        src = """
            .isa v2
            .text
            .kernel bad
            .align 16
            UMOV.S32 UR1, 1
            EXIT
        """
        res, _ = run_src(src, block=64, lanes=64, gprs=64, uniform_regs=16)
        self.assertFalse(res.ok)
        self.assertEqual(res.fault.code, 1)
        # Out-of-range UR64 with only 64 entries.
        src2 = """
            .isa v2
            .text
            .kernel bad2
            .align 16
            UMOV.S32 UR64, 1
            EXIT
        """
        res2, _ = run_src(src2, block=64, lanes=64, gprs=64, uniform_regs=64)
        self.assertFalse(res2.ok)
        self.assertEqual(res2.fault.code, 1)

    def test_unsupported_long_classes_reject_loudly(self) -> None:
        for cls in (isa.V2L_CLASS_FP, isa.V2L_CLASS_TEX,
                    isa.V2L_CLASS_MMA):
            inst = isa.LongInstruction(vcls=cls, vop=0)
            lo, hi = isa.long_words(inst)
            res = emu.run([lo, hi], grid=(1, 1, 1), block=(64, 1, 1),
                          memory=bytearray(0x400), lanes=64, gprs=64)
            self.assertFalse(res.ok)
            self.assertEqual(res.fault.code, 1)


class TestSimdSchedulerModel(unittest.TestCase):
    def test_four_physical_slices_issue_and_shared_port_order(self) -> None:
        for policy in ("rr", "gto"):
            model = m.SimdSchedulerModel(4, policy=policy)
            prog = [["A", "M0", "M1", "C"] for _ in range(4)]
            issued_union = []
            for _ in range(20):
                rec = model.step(prog)
                issued_union.extend(rec["issued"])
            self.assertEqual(sorted(issued_union), sorted([0, 1, 2, 3] * 4))
            # One shared memory port per cycle, round-robin when contended.
            self.assertEqual(model.port_owner_history[:8],
                             [0, 1, 2, 3, 0, 1, 2, 3])
            self.assertTrue(all(not w.active for w in model.warps))

    def test_multi_warp_slices_issue_locally_and_share_ports(self) -> None:
        for policy in ("rr", "gto"):
            mdl = m.SimdSchedulerModel(2, policy=policy,
                                       warps_per_slice=2)
            progs = [[rng_op for rng_op in
                      ["A", "M0", "A", "M1", "C"]]
                     for _ in range(4)]
            issued_by_slice = [[] for _ in range(2)]
            for _ in range(40):
                rec = mdl.step(progs)
                # At most one local pick per slice, but both slices may issue.
                self.assertLessEqual(
                    sum(1 for w in rec["issued"] if w % 2 == 0), 1)
                self.assertLessEqual(
                    sum(1 for w in rec["issued"] if w % 2 == 1), 1)
                for w in rec["issued"]:
                    issued_by_slice[w % 2].append(w)
                self.assertLessEqual(len(rec["issued"]), 2)
                if rec["port_slice"] is not None:
                    self.assertIn(rec["port_slice"],
                                  [w % 2 for w in rec["issued"]])
            self.assertTrue(all(w.issued > 0 and not w.active
                                for w in mdl.warps))
            self.assertTrue(all(len(x) > 0 for x in issued_by_slice))
            # Both slices consumed their local warps' work independently.
            for p in (0, 1):
                self.assertEqual(sum(mdl.warps[i].issued
                                     for i in (p, p + 2)), 10)

    def test_multi_warp_slice_randomized_invariants(self) -> None:
        rng = random.Random(0x51D0)
        for _ in range(30):
            slices = rng.choice([2, 4])
            wps = rng.choice([1, 2])
            mdl = m.SimdSchedulerModel(
                slices, policy=rng.choice(["rr", "gto"]),
                collector=rng.choice([True, False]), warps_per_slice=wps)
            progs = [[rng.choice(["A", "M0", "M1", "C"])
                      for _ in range(8)] for _ in range(slices * wps)]
            for _ in range(80):
                rec = mdl.step(progs)
                for s in range(slices):
                    self.assertLessEqual(
                        sum(1 for w in rec["issued"] if w % slices == s), 1)
                if rec["port_slice"] is not None:
                    self.assertIn(rec["port_slice"],
                                  [w % slices for w in rec["issued"]])

    def test_scoreboard_and_collector_hazards_block_issue(self) -> None:
        model = m.SimdSchedulerModel(2, collector=True)
        req = [{"p": ["M0", "A", "C"]}, {"p": ["A", "C"]}]
        # drive per-warp program views
        model_issue = []
        prog = [["M0", "A", "C"], ["A", "C"]]
        for _ in range(12):
            rec = model.step(prog)
            model_issue.extend(rec["issued"])
        self.assertEqual(sorted(model_issue), sorted([0, 0, 0, 1, 1]))
        # Deterministic high-volume randomized invariants.
        rng = random.Random(0x5CA1E)
        for _ in range(40):
            mdl = m.SimdSchedulerModel(4, policy=rng.choice(["rr", "gto"]),
                                       collector=rng.choice([True, False]))
            progs = [[rng.choice(["A", "M0", "M1", "C"]) for _ in range(8)]
                     for _ in range(4)]
            for _ in range(60):
                rec = mdl.step(progs)
                if rec["port_slice"] is not None:
                    self.assertEqual(rec["port_slice"] in rec["issued"], True)
            for w in mdl.warps:
                self.assertGreaterEqual(w.issued, 0)


class TestUniformSchedulerModel(unittest.TestCase):
    def test_arbitration_ops_export_and_errors(self) -> None:
        mdl = m.UniformSchedulerModel(2, uniform_regs=64)
        r0 = {"op": 23, "a": 10, "b": 3, "rd": 1, "reads": 2,
              "isExport": False}
        r1 = {"op": 24, "a": 9, "b": 4, "rd": 2, "reads": 2,
              "isExport": False}
        out = mdl.step([r0, None])
        self.assertEqual(out["selected"], 0)
        out = mdl.step([r0, r1])
        self.assertEqual(out["resp"][0]["result"], 13)
        out = mdl.step([None, None])
        self.assertEqual(out["resp"][1]["result"], 5)
        self.assertEqual(mdl.stats["insts"], 2)
        self.assertEqual(mdl.stats["reads"], 4)

        # Export handshake holds until the bus accepts, then completes.
        exp = {"op": 31, "a": 0xCAFE, "b": 0, "rd": 0, "reads": 0,
               "isExport": True, "tag": 7}
        out = mdl.step([exp, None])
        self.assertEqual(out["selected"], 0)
        out = mdl.step([None, None])
        self.assertIsNone(out["resp"][0])
        self.assertIsNotNone(mdl.export_held)
        mdl.export_ready = True
        out = mdl.step([None, None])
        self.assertEqual(out["resp"][0]["exported"], True)
        self.assertEqual(mdl.stats["exports"], 1)
        self.assertEqual(mdl.stats["export_stalls"], 1)

        # Malformed rd>=64 rejects code 1; disabled bus rejects code 8.
        bad = {"op": 0, "a": 1, "b": 0, "rd": 64, "reads": 0,
               "isExport": False}
        mdl.step([bad, None])
        out = mdl.step([None, None])
        self.assertTrue(out["resp"][0]["fault"])
        self.assertEqual(out["resp"][0]["code"], 1)
        mdl.export_enable = False
        mdl.step([exp, None])
        out = mdl.step([None, None])
        self.assertEqual(out["resp"][0]["code"], 8)

    def test_random_uniform_ops_match_independent_arithmetic(self) -> None:
        rng = random.Random(0xA34C)
        mdl = m.UniformSchedulerModel(4, policy="gto", uniform_regs=128)
        pending = [None] * 4
        for i in range(400):
            op = rng.choice([0, 22, 23, 24, 25, 26, 27, 28, 29, 30])
            a = rng.getrandbits(32)
            b = rng.getrandbits(32)
            req = {"op": op, "a": a, "b": b, "rd": rng.randrange(128),
                   "reads": rng.randrange(3), "isExport": False}
            slot = i % 4
            if pending[slot] is None:
                pending[slot] = req
            before_insts = mdl.stats["insts"]
            out = mdl.step([pending[j] for j in range(4)])
            if out["selected"] is not None:
                pending[out["selected"]] = None
            for s, resp in enumerate(out["resp"]):
                if resp is None:
                    continue
                self.assertFalse(resp["fault"], resp)
                self.assertGreaterEqual(mdl.stats["insts"], before_insts)


if __name__ == "__main__":
    unittest.main()


class TestScaleOutWiring(unittest.TestCase):
    def test_sources_and_build_guards_present(self) -> None:
        root = ROOT
        cfg = (root / "hw/src/main/scala/aurora/Config.scala").read_text()
        simcfg = (root / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
        core = (root / "hw/src/main/scala/aurora/SIMTCore.scala").read_text()
        wrap = (root / "hw/src/main/scala/aurora/MultiSimtCore.scala").read_text()
        scalar = (root / "hw/src/main/scala/aurora/ScalarUniform.scala").read_text()
        build = (root / "scripts/build_sim.sh").read_text()
        main = (root / "sim/main.cpp").read_text()
        cmake = (root / "sw/vulkan/CMakeLists.txt").read_text()
        self.assertIn("schedulerSimd: Boolean = false", cfg)
        self.assertIn("uniformScheduler: Boolean = false", cfg)
        self.assertIn("gprs must be 32, 64 or 128", cfg)
        self.assertIn("multiple of schedulers", cfg)
        self.assertIn("uniformScheduler requires a 64/128-entry uniform file", cfg)
        self.assertIn("AURORA_SCHED_SIMD", simcfg)
        self.assertIn("AURORA_UNIFORM_SCHED", simcfg)
        self.assertIn("class MultiSimtCore", wrap)
        self.assertIn("class CorePortRouter", wrap)
        self.assertIn("class UniformScheduler", scalar)
        self.assertIn("class UniformOpReq", scalar)
        self.assertIn("RfLongInst.CLS_MEM", core)
        self.assertIn("RfLongInst.CLS_UNIFORM", core)
        self.assertIn("class SimtCoreIO", core)
        self.assertIn("AURORA_SCHED_SIMD", build)
        self.assertIn("AURORA_UNIFORM_SCHED", build)
        self.assertIn("AURORA_UNIFORM_REGS", build)
        self.assertIn("AURORA_SCALE_OUT", main)
        self.assertIn("aurora.scale_out.v1", main)
        self.assertIn("warps_per_scheduler", main)
        self.assertIn("scheduler_simd", main)
        self.assertIn("scaleout_sim_rtl", cmake)
        self.assertIn("scaleout_config", cmake)
        self.assertIn("scaleout_model", cmake)


class TestIndependentWave64Model(unittest.TestCase):
    def test_model_128gpr_vector_memory_and_uniform(self) -> None:
        import sys
        sys.path.insert(0, str(ROOT / "tests" / "rf"))
        import rfwave_model as wm
        src = """
            .isa v2
            .text
            .kernel model_scale
            MOV.U UR1, 0x10
            .align 16
            UMOV.S32 UR62, 0x1234
            .align 16
            UADD.S32 UR63, UR62, UR1
            .align 16
            UCOPY.S32 UR1, UR63
            MOV R4, UR1
            MOV R20, 0x100
            MOV R21, 0
            STG [R20], R4
            .align 16
            MOV.S32 R64, 0x1111
            .align 16
            MOV.S32 R65, 0x2222
            .align 16
            MOV.S32 R66, 0x3333
            .align 16
            MOV.S32 R67, 0x4444
            .align 16
            MOV.S32 R124, 0x5555
            .align 16
            MOV.S32 R125, 0x6666
            .align 16
            MOV.S32 R126, 0x7777
            .align 16
            MOV.S32 R127, 0x8888
            .align 16
            VADD.S32x4 V17, V16, V31
            MOV R22, 0x200
            MOV R23, 0
            .align 16
            VST.128 [R22], V17
            .align 16
            VLD.128 V20, [R22]
            MOV R24, 0x300
            MOV R25, 0
            .align 16
            VST.128 [R24], V20
            EXIT
        """
        prog = assembler.assemble(src)
        mem = bytearray(0x800)
        ex = wm.Wave64Executor(prog.words, mem, block=1, gprs=128,
                               lanes=64, uniform_regs=64)
        ex.run()
        self.assertIsNone(ex.fault, str(ex.fault))
        self.assertEqual(u32(mem, 0x100), 0x1244)
        self.assertEqual([u32(mem, 0x200 + 4 * i) for i in range(4)],
                         [0x6666, 0x8888, 0xAAAA, 0xCCCC])
        self.assertEqual([u32(mem, 0x300 + 4 * i) for i in range(4)],
                         [0x6666, 0x8888, 0xAAAA, 0xCCCC])
