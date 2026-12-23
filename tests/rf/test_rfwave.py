"""Independent model and negative-profile tests for the A3.4b 64-GPR/wave64
physical RF profile. Complements RfWaveSpec, the standalone 64x64 Verilator
bench (tests/rf/run_wave.sh) and the full-RTL differential
(tests/run_rfwave_sim.py)."""

from __future__ import annotations

from pathlib import Path
import random
import unittest

from . import rfwave_model as m
from aurora_asm import assembler

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / "tests/rf/rfwave64.s"


class TestRfWaveConfig(unittest.TestCase):
    def test_valid_profiles(self) -> None:
        m.validate_profile()  # default 32 GPR / 32 lanes
        m.validate_profile(gprs=64, rf_banks=2)
        m.validate_profile(gprs=64, lanes=64, wave64=True, rf_banks=2,
                           collector_entries=2, use_mma=False,
                           schedulers=2, warps_per_cu=2)
        m.validate_profile(rf_banks=4, collector_entries=4)

    def test_negative_profile_matrix(self) -> None:
        bad = [
            dict(gprs=48, rf_banks=2),
            dict(lanes=48, rf_banks=2),
            dict(lanes=64, rf_banks=2),
            dict(wave64=True, lanes=32, gprs=64, rf_banks=2),
            dict(wave64=True, lanes=64, gprs=32, rf_banks=2),
            dict(gprs=64, rf_banks=1),
            dict(gprs=64, rf_banks=2, use_mmu=True),
            dict(wave64=True, lanes=64, gprs=64, rf_banks=2,
                 use_mma=True),
            dict(wave64=True, lanes=64, gprs=64, rf_banks=2,
                 scalar_export=True),
            dict(wave64=True, lanes=64, gprs=64, rf_banks=2,
                 schedulers=2, warps_per_cu=1),
            dict(rf_banks=3),
            dict(collector_entries=3),
            dict(rf_banks=1, collector_entries=2),
            dict(rf_banks=2, collector_entries=2, use_mmu=True),
            dict(schedulers=3),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    m.validate_profile(**kwargs)


class TestRfWavePolicy(unittest.TestCase):
    def test_high_register_bank_grants_and_conflicts(self) -> None:
        pending = [(32, True), (33, True), (34, True), (35, True),
                   (36, True), (37, True)]
        grants, conflict = m.role_bank_grants(pending, banks=2)
        self.assertEqual(grants, [True, True, False, False, False, False])
        self.assertTrue(conflict)
        # Uniform/R0 bypass banks even when banked roles conflict.
        pending = [(0, False), (1, False), (32, True), (34, True)]
        grants, conflict = m.role_bank_grants(pending, banks=4)
        self.assertEqual(grants, [True, True, True, True])
        self.assertFalse(conflict)
        pending = [(0, False), (32, True), (36, True)]
        grants, conflict = m.role_bank_grants(pending, banks=4)
        self.assertEqual(grants, [True, True, False])
        self.assertTrue(conflict)

    def test_collector_schedule_matches_independent_cycles(self) -> None:
        addr = [32, 34, 33, 35, 40, 0, 1, 2, 3]
        uni = [False, False, False, False, False, False, True, False, False]
        res = m.collect_roles(0x1ff, addr, uni, banks=2)
        # Even bank roles 32/34/40/2 and odd bank roles 33/35/3 serialize
        # over four collection cycles; uniform role6 and R0 role5 bypass.
        self.assertEqual(res["collect_cycles"], 4)
        self.assertEqual(res["reads"], 7)
        self.assertEqual(res["uniform"], 2)
        self.assertEqual(res["conflicts"], 9)
        self.assertEqual(res["conflict_cycles"], 3)

    def test_physical_rf_64x64_indexing_pairs_and_bank_writes(self) -> None:
        rf = m.WaveRF(lanes=64, gprs=64, banks=2)
        for lane in (0, 1, 31, 32, 63):
            for reg in range(1, 64):
                rf.write(lane, reg, (lane << 16) | (reg * 0x101))
        for lane in (0, 1, 31, 32, 63):
            self.assertEqual(rf.read(lane, 0), 0)
            self.assertEqual(rf.read(lane, 41), (lane << 16) | (41 * 0x101))
            self.assertEqual(rf.read(lane, 63), (lane << 16) | (63 * 0x101))
        # Distinct warps (lane storage model is per-warp in the executor).
        rf.write(7, 0, 0xdeadbeef)  # R0 discarded
        self.assertEqual(rf.read(7, 0), 0)
        # Pair write: even/odd banks commit in one cycle with banks>1.
        rf2 = m.WaveRF(lanes=64, gprs=64, banks=2)
        self.assertEqual(rf2.write_pair(5, 40, 0x1122334455667788), 1)
        self.assertEqual(rf2.read(5, 40), 0x55667788)
        self.assertEqual(rf2.read(5, 41), 0x11223344)
        self.assertEqual(rf2.banked_writes, 1)
        rf4 = m.WaveRF(lanes=64, gprs=64, banks=4)
        self.assertEqual(rf4.write_group(0, 40, [1, 2, 3, 4]), 1)
        self.assertEqual([rf4.read(0, 40 + k) for k in range(4)],
                         [1, 2, 3, 4])
        self.assertEqual(rf4.write_group(0, 44, [5, 6, 7, 8]), 1)
        self.assertEqual(rf2.write_group(0, 40, [1, 2, 3, 4]), 2)
        self.assertEqual([rf2.read(0, 40 + k) for k in range(4)],
                         [1, 2, 3, 4])

    def test_collector_unit_model_64_lanes_high_regs(self) -> None:
        col = m.RfWaveCollectorModel(banks=2, entries=2,
                                     gprs=64, lanes=64)
        for lane in (0, 31, 32, 63):
            col.write(lane, 40, 0x1000 + lane)
            col.write(lane, 41, 0x2000 + lane)
            col.write(lane, 60, 0x3000 + lane)
            col.write(lane, 4, 0x4000 + lane)
        col.write(0, 1, 0x5000, uniform=True)
        addr = [40, 60, 41, 0, 4, 0, 1, 0, 0]
        uni = [False, False, False, False, False, False, True, False, False]
        self.assertTrue(col.submit(1, 63, 0x5f, addr, uni))
        done = None
        for _ in range(20):
            done = col.step()
            if col.queue and col.queue[0]["ready"]:
                break
        self.assertIsNotNone(done)
        entry = col.queue[0]
        self.assertTrue(entry["ready"])
        self.assertEqual(entry["cap"][0], 0x103f)
        self.assertEqual(entry["cap"][1], 0x303f)
        self.assertEqual(entry["cap"][2], 0x203f)
        self.assertEqual(entry["cap"][3], 0)
        self.assertEqual(entry["cap"][4], 0x403f)
        self.assertEqual(entry["cap"][5], 0)
        self.assertEqual(entry["cap"][6], 0x5000)
        self.assertEqual(entry["conflicts"], 3)
        self.assertGreater(col.high_reads, 0)
        self.assertIsNotNone(col.pop())
        # Back-pressure when two entries are occupied.
        self.assertTrue(col.submit(0, 0, 1, addr, uni))
        self.assertTrue(col.submit(1, 1, 1, addr, uni))
        self.assertFalse(col.submit(0, 2, 1, addr, uni))


class TestRfWave128Gpr64Lane(unittest.TestCase):
    def test_128_gpr_x_64_lane_storage_and_vector_groups(self) -> None:
        for gprs in (64, 128):
            with self.subTest(gprs=gprs):
                rf = m.WaveRF(lanes=64, gprs=gprs, banks=2)
                for lane in (0, 1, 31, 32, 63):
                    for reg in (1, 32, 63, gprs // 2, gprs - 2, gprs - 1):
                        if reg >= gprs:
                            continue
                        rf.write(lane, reg, (lane << 16) | (reg * 0x101))
                for lane in (0, 31, 63):
                    self.assertEqual(rf.read(lane, 0), 0)
                    self.assertEqual(rf.read(lane, gprs - 1),
                                     (lane << 16) | ((gprs - 1) * 0x101))
                self.assertGreater(rf.high_reads, 0)
                # V28..V31 alias R112..R127 only when 128 GPRs are present.
                base = gprs - 4
                self.assertEqual(rf.write_group(7, base, [11, 12, 13, 14]), 2)
                self.assertEqual([rf.read(7, base + k) for k in range(4)],
                                 [11, 12, 13, 14])
                if gprs == 64:
                    with self.assertRaises(ValueError):
                        rf.read(7, 64)
                else:
                    self.assertEqual([rf.read(7, 124 + k)
                                      for k in range(4)],
                                     [11, 12, 13, 14])
                    with self.assertRaises(ValueError):
                        rf.read(7, 128)

    def test_128_gpr_collector_model_high_register_roles(self) -> None:
        col = m.RfWaveCollectorModel(banks=2, entries=2, gprs=128,
                                     lanes=64)
        for lane in (0, 63):
            for reg in (64, 65, 126, 127, 0):
                col.write(lane, reg, (reg << 8) | lane)
        col.write(0, 1, 0x5000, uniform=True)
        addr = [64, 126, 65, 127, 0, 1, 1, 0, 0]
        uni = [False, False, False, False, False, False, True, False, False]
        self.assertTrue(col.submit(1, 63, 0x5f, addr, uni))
        done = None
        for _ in range(20):
            done = col.step()
            if col.queue and col.queue[0]["ready"]:
                break
        self.assertIsNotNone(done)
        entry = col.queue[0]
        self.assertTrue(entry["ready"])
        self.assertEqual(entry["cap"][0], (64 << 8) | 63)
        self.assertEqual(entry["cap"][1], (126 << 8) | 63)
        self.assertEqual(entry["cap"][2], (65 << 8) | 63)
        self.assertEqual(entry["cap"][3], (127 << 8) | 63)
        self.assertEqual(entry["cap"][4], 0)
        self.assertEqual(entry["cap"][5], 0)
        self.assertEqual(entry["cap"][6], 0x5000)
        self.assertGreater(col.high_reads, 0)

    def test_verilator_bench_parameterization_guards(self) -> None:
        tb = (ROOT / "tests/rf/rf_wave_tb.cpp").read_text()
        run = (ROOT / "tests/rf/run_wave.sh").read_text()
        gen = (ROOT / "hw/src/main/scala/aurora/RfGen.scala").read_text()
        self.assertIn("WAVE_GPRS", tb)
        self.assertIn("-DWAVE_GPRS=$gprs", run)
        self.assertIn("run_cfg 128 2 2", run)
        self.assertIn("requires AURORA_RF_GPRS=64 or 128", gen)


class TestRfWaveExecution(unittest.TestCase):
    def _exec(self, block: int):
        ex = m.run_wave64(PROGRAM, block=block, memory_size=0x4000)
        self.assertIsNone(ex.fault)
        return ex

    @staticmethod
    def _word(mem: bytearray, addr: int) -> int:
        return int.from_bytes(mem[addr:addr + 4], "little")

    def test_wave64_block64_and_128_outputs(self) -> None:
        for block in (64, 128):
            with self.subTest(block=block):
                ex = self._exec(block)
                mem = ex.memory
                for tid in range(block):
                    lane = tid & 63
                    warp = tid // 64
                    vals = [self._word(mem, 0x2000 + w * 0x200 + tid * 4)
                            for w in range(16)]
                    self.assertEqual(vals[0], tid)
                    self.assertEqual(vals[1], lane)
                    self.assertEqual(vals[2], warp)
                    # V15 = V10 + V11 per 32-bit component.
                    r40 = 0x12345678
                    self.assertEqual(vals[3], (2 * r40 + tid) & 0xFFFFFFFF)
                    self.assertEqual(vals[4], (lane + 0x11 + 0x11) & 0xFFFFFFFF)
                    self.assertEqual(vals[5], (warp + 0x22 + 0x22) & 0xFFFFFFFF)
                    self.assertEqual(vals[6],
                                     (0x33 + r40 - tid) & 0xFFFFFFFF)
                    if lane < 32:
                        pred = (vals[3] + r40) & 0xFFFFFFFF
                    else:
                        pred = (vals[4] + 0x11) & 0xFFFFFFFF
                    self.assertEqual(vals[7], pred)
                    # VSUB V14 = V15 - V10 = V11 (component 0).
                    self.assertEqual(vals[8], (r40 + tid) & 0xFFFFFFFF)
                    # VAND V13 = V15 & V10 (component 0).
                    self.assertEqual(vals[9],
                                     vals[3] & r40)
                    # VOR V9 = V15 | V11 (component 0).
                    self.assertEqual(vals[10],
                                     vals[3] | ((tid + r40) & 0xFFFFFFFF))
                    # VXOR V8 = V15 ^ V10 (component 0).
                    self.assertEqual(vals[11], vals[3] ^ r40)
                    self.assertEqual(vals[12], 0xDEADBEEF)
                    # VMOV.128 V0, V15 writes R1..R3 from R61..R63; R0 stays 0.
                    self.assertEqual(vals[13], vals[4])
                    self.assertEqual(vals[14], 0)
                    self.assertEqual(vals[15], tid ^ 0x5A5A)
                # Block64 leaves the second wave's slots in each word plane
                # untouched; block128 fills every thread slot.
                for w in range(16):
                    plane = 0x2000 + w * 0x200
                    if block == 64:
                        for tid in range(64, 128):
                            self.assertEqual(
                                self._word(mem, plane + tid * 4), 0)
                self.assertGreater(ex.rf.high_reads, 0)
                self.assertGreater(ex.rf.high_writes, 0)
                self.assertGreater(ex.rf.banked_writes, 0)
                self.assertGreater(ex.cycles, 0)

    def test_model_long_scalar_alu_semantics(self) -> None:
        source = """
            .isa v2
            .text
            .align 16
            MOV.S32 R40, 7
            MOV.S32 R41, 6
            IADD.S32 R42, R40, R41
            ISUB.S32 R43, R40, R41
            IMUL.S32 R44, R40, R41
            MOV.S32 R45, 0xdeadbeef
            IADD.S32 R8, R42, R0
            IADD.S32 R9, R43, R0
            IADD.S32 R12, R44, R0
            IADD.S32 R13, R45, R0
            MOV R10, 0x100
            MOV R11, 0
            STG [R10], R8
            STG [R10+4], R9
            STG [R10+8], R12
            STG [R10+12], R13
            EXIT
        """
        words = assembler.assemble(source, isa="v2").words
        ex = m.Wave64Executor(words, bytearray(0x200), block=1)
        ex.run()
        self.assertIsNone(ex.fault)
        words_out = [int.from_bytes(ex.memory[0x100 + 4 * i:0x104 + 4 * i],
                                    "little") for i in range(4)]
        self.assertEqual(words_out, [13, 1, 42, 0xDEADBEEF])

    def test_wave64_illegal_long_instruction_faults(self) -> None:
        lo, hi = assembler.assemble(
            "MOV.S32 R40, 0x1234\nEXIT\n", isa="v2").words[:2]
        # Out-of-range R64 field (v2.0 implements R0..R63 only).
        bad = assembler.assemble(
            ".isa v2\nMOV.S32 R40, 0x1234\nEXIT\n", isa="v2").text_words
        from aurora_asm import isa
        inst = isa.decode_long(bad[0], bad[1]).replace(rd=64)
        lo, hi = isa.long_words(inst)
        ex = m.Wave64Executor([lo, hi], bytearray(0x100), block=64)
        ex.run()
        self.assertIsNotNone(ex.fault)
        self.assertEqual(ex.fault.code, 1)
        self.assertIn("out of range", ex.fault.message)

    def test_model_rejects_bad_profile_before_run(self) -> None:
        with self.assertRaises(ValueError):
            m.Wave64Executor([], bytearray(0x100), block=64, gprs=32,
                             lanes=64)


class TestRfWaveWiring(unittest.TestCase):
    def test_sources_and_build_profile_guards_present(self) -> None:
        cfg = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()
        sim = (ROOT / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
        core = (ROOT / "hw/src/main/scala/aurora/SIMTCore.scala").read_text()
        rf = (ROOT / "hw/src/main/scala/aurora/RegisterFile.scala").read_text()
        build = (ROOT / "scripts/build_sim.sh").read_text()
        cmake = (ROOT / "sw/vulkan/CMakeLists.txt").read_text()
        main = (ROOT / "sim/main.cpp").read_text()
        self.assertIn("rfWave64: Boolean = false", cfg)
        self.assertIn("64/128-GPR physical RF requires banked RF", cfg)
        self.assertIn("classic MMU fetch path is incompatible", cfg)
        self.assertIn("rfWave64 does not support useMMA", cfg)
        self.assertIn("AURORA_RF_WAVE64", sim)
        self.assertIn("AURORA_RF_GPRS", sim)
        self.assertIn("class RfWaveCollectorUnit", rf)
        self.assertIn("class RfLongInst", rf)
        self.assertIn("RfLongInst.isLongWord", core)
        self.assertIn("sLongVecWb", core)
        self.assertIn("rfWavePerf", core)
        self.assertIn("AURORA_RF_GPRS must be 32, 64 or 128", build)
        self.assertIn("AURORA_RF_WAVE64=1 requires AURORA_RF_GPRS=64 or 128", build)
        self.assertIn("requires banked RF (AURORA_RF_BANKS=2|4|8)", build)
        self.assertIn("classic MMU fetch path", build)
        self.assertIn("-DAURORA_RF_WAVE=1", build)
        self.assertIn("rfwave_sim_rtl", cmake)
        self.assertIn("AURORA_RF_WAVE", main)


if __name__ == "__main__":
    unittest.main()
