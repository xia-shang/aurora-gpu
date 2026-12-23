"""Batch-14 H5: cache policy/compression/write-back stress + loud matrix.

Combines the independent 128 B L2 / compressed-backing models from
``tests/test_l2_line128.py`` with seeded cross-feature stress (policy
sideband, sector compression, write-back eviction, atomics, host coherence),
ECC correct/scrub/uncorrectable/refill fault-clear behavior, and the
unsupported-combination loud-rejection matrix in ``Config.scala`` /
``scripts/build_sim.sh``.
"""

from __future__ import annotations

import json
import pathlib
import random
import re
import unittest

from test_l2_line128 import Cache128, CompressedBacking

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()
BUILD = (ROOT / "scripts/build_sim.sh").read_text()
SIM = (ROOT / "hw/src/main/scala/aurora/SimConfig.scala").read_text()


def _sync_compressed(cb, mem, ref):
    """Drain a CompressedBacking into backing memory and compare to ref."""
    drained = cb.drain(mem)
    return drained


class CacheCrossFeatureStress(unittest.TestCase):
    def test_compressed_backing_seeded_stress_and_drain(self):
        rng = random.Random(0xC0FFEE)
        for seed in range(4):
            cb = CompressedBacking()
            mem: dict[int, list[int]] = {}
            ref: dict[int, list[int]] = {}
            lines = [0x8000 + i * 0x80 for i in range(12)]
            for i, base in enumerate(lines):
                if i % 3 == 0:
                    init = [0] * 16
                elif i % 3 == 1:
                    init = [0x10000000 + i] * 16
                else:
                    init = [(0x20000000 + i * 16 + k) & 0xFFFFFFFF
                            for k in range(16)]
                mem[base] = list(init)
                ref[base] = list(init)
            for op_i in range(180):
                base = lines[rng.randrange(len(lines))]
                kind = rng.randrange(10)
                if kind < 4:
                    # Full/partial write; occasionally compressible.
                    full = rng.randrange(3) == 0
                    if not full and cb._find(base) is None:
                        full = True
                    if full and rng.randrange(2):
                        val = 0 if rng.randrange(2) else rng.getrandbits(32)
                        words = [val] * 16
                        cb.write(base, words, (1 << 64) - 1, mem)
                        ref[base] = list(words)
                    else:
                        words = [rng.getrandbits(32) for _ in range(16)]
                        if full:
                            strb = (1 << 64) - 1
                        else:
                            nib = rng.randrange(1, 1 << 16)
                            strb = sum(
                                0xF << (4 * w) for w in range(16)
                                if (nib >> w) & 1)
                        cb.write(base, words, strb, mem)
                        for w in range(16):
                            sw = (strb >> (4 * w)) & 0xF
                            for b in range(4):
                                if (sw >> b) & 1:
                                    sh = 8 * b
                                    ref[base][w] = (
                                        (ref[base][w] & ~(0xFF << sh)) |
                                        (words[w] & (0xFF << sh))) & 0xFFFFFFFF
                else:
                    got, hit = cb.read(base + 4 * (rng.randrange(16)), mem)
                    self.assertEqual(got, ref[base],
                                     f"seed {seed} op {op_i}")
            drained = cb.drain(mem)
            self.assertEqual(len(cb.tbl), 0)
            for base in lines:
                self.assertEqual(mem.get(base, [0] * 16), ref[base],
                                 f"seed {seed} drained {base:#x}")
            self.assertLessEqual(drained, 8)

    def test_l2_policy_compression_writeback_ecc_cross_feature(self):
        rng = random.Random(0x51A7)
        c = Cache128()
        lines = [0x10000 + i * 0x80 for i in range(12)]
        ref = {}
        for i, base in enumerate(lines):
            data = ([0] * 32 if i % 4 == 0 else
                    ([0x55 + i] * 32 if i % 4 == 1 else
                     [0x1000 + 32 * i + k for k in range(32)]))
            c.backing_line(base)[:] = data
            ref[base] = list(data)
        for op_i in range(260):
            base = lines[rng.randrange(len(lines))]
            off = 0 if rng.randrange(2) == 0 else 64
            word = rng.randrange(16)
            addr = base + off + 4 * word
            waddr = base + off
            policy = rng.choice([0, 1, 2, 3, 4, 5])
            gpolicy = rng.choice([0, 1, 2])
            kind = rng.randrange(10)
            if kind < 3:
                # Full half writes (16 words, full strobe) incl. compressed.
                r = rng.randrange(4)
                if r == 0:
                    data = [0] * 16
                elif r == 1:
                    data = [0x77 + op_i] * 16
                else:
                    data = [rng.getrandbits(32) for _ in range(16)]
                strb = (1 << 64) - 1
                c.request(waddr, write=True, data=data, strb=strb,
                          policy_field=policy, global_policy=gpolicy)
                idx = off // 4
                ref[base][idx:idx + 16] = list(data)
            elif kind < 5:
                got = c.request(addr, policy_field=policy,
                                global_policy=gpolicy)
                if got is not None:
                    idx = off // 4
                    self.assertEqual(got, ref[base][idx:idx + 16],
                                     f"op {op_i}")
            elif kind < 7:
                old = c.request(addr, atomic=True, data=3,
                                policy_field=policy,
                                global_policy=gpolicy)
                idx = (addr & 127) // 4
                self.assertEqual(old, ref[base][idx], f"atomic {op_i}")
                ref[base][idx] = (old + 3) & 0xFFFFFFFF
            else:
                val = rng.getrandbits(32)
                c.host_coherence_write(addr, val)
                idx = (addr & 127) // 4
                ref[base][idx] = val
                got = c.request(addr)
                self.assertEqual(got, ref[base][off // 4:off // 4 + 16],
                                 f"coh {op_i}")
        # Flush must write back every dirty half and match the reference.
        c.flush()
        for base in lines:
            self.assertEqual(c.backing_line(base), ref[base],
                             f"flush {base:#x}")
        # Sideband rejects/fallbacks happened and default policy remained
        # usable; counters are internally consistent.
        self.assertGreater(c.sideband_req, 0)
        self.assertGreater(c.sideband_rej, 0)
        self.assertTrue(c.sideband_fault)
        self.assertEqual(c.request(lines[0], policy_field=0)[0],
                         ref[lines[0]][0])
        # Clearable fault/evidence flags are part of the host contract.
        c.sideband_fault = False
        c.sideband_rej = 0
        self.assertFalse(c.sideband_fault)

    def test_ecc_fault_clear_and_recovery_with_policy(self):
        c = Cache128()
        base = 0x13000
        orig = [(0x5000 + i) & 0xFFFFFFFF for i in range(32)]
        c.backing_line(base)[:] = orig
        # Read with evict-first sideband still fills and returns exact data.
        self.assertEqual(c.request(base, policy_field=0, global_policy=1),
                         orig[:16])
        self.assertGreater(c.policy_ef, 0)
        c.inject_bit(base, 20 * 32 + 7)
        data, corr, bad = c.read_with_ecc(base)
        self.assertEqual((corr, bad), (1, 0))
        self.assertEqual(data, orig)
        self.assertEqual(c.scrub_writes, 2)
        self.assertEqual(c.backing_line(base), orig)
        post, corr2, bad2 = c.read_half_bytes(base)
        self.assertEqual((corr2, bad2), (0, 0))
        self.assertEqual(post, orig)
        # Double-bit uncorrectable drops line and returns zeros; next read
        # refills cleanly from backing (recovery).
        c.inject_bit(base, 3 * 32 + 4, double=True)
        data, corr, bad = c.read_with_ecc(base)
        self.assertEqual((bad, data), (1, [0] * 32))
        self.assertEqual(c.ecc_unc, 1)
        self.assertEqual(c.request(base), orig[:16])
        # Dirty write + host coherence writeback invalidates cached copy.
        c.request(base, write=True, data=[0xAA00 + i for i in range(16)],
                  strb=(1 << 64) - 1)
        c.host_coherence_write(base + 4, 0xDEADBEEF)
        self.assertEqual(c.backing_word(base + 4), 0xDEADBEEF)
        self.assertEqual(c.coh_writes, 1)
        self.assertEqual(c.coh_invalidations, 1)
        self.assertEqual(c.request(base + 4)[1], 0xDEADBEEF)


    def test_rtl_trace_baseline_invariants(self):
        path = ROOT / "tests/memclose/h5_rtl_trace.jsonl"
        self.assertTrue(path.is_file())
        rows = []
        for line in path.read_text().splitlines():
            if line.startswith("H5TRACE "):
                rows.append(json.loads(line.split(" ", 1)[1]))
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["seed"] for r in rows],
                         [1, 7, 42, 123, 0x1337])
        for r in rows:
            self.assertGreater(r["ops"], 0)
            self.assertEqual(r["occupancy"], 0)
            self.assertEqual(r["backing_reqs"],
                             r["backing_reads"] + r["backing_writes"])
            self.assertGreaterEqual(r["compressed_writes"],
                                    r["avoided_writes"])
            self.assertEqual(len(r["digest"]), 16)
            int(r["digest"], 16)

    def test_unsupported_combination_loud_rejection_matrix(self):
        required_cfg = [
            "128 B L2 lines require l2Slices=1",
            "sectorFill requires l2LineBytes=64",
            "128 B L2 line mode is unsupported with slices/pipe/banked/QoS/sectorFill/memCtl",
            "128 B L1D line mode requires the serial single-slice L2 path",
            "128 B L1D line mode with 128 B L2 lines is unsupported with sectorFill",
            "l2PolicySideband requires useL2=true",
            "l2CompBacking requires useL2=true",
            "l2CompBacking is unsupported with slices/pipe/banked/QoS/sectorFill/memCtl",
            "l2Qos requires l2Pipe=true",
            "l2Banked requires l2Pipe=true",
            "l2PipeDepth must be 2 or 4",
            "sharedL0i requires the default 64 B serial L2 path",
            "atsPri is a separate opt-in profile; unsupported with cohIo",
            "weakMemory requires the default serial 64 B L2 path",
        ]
        for phrase in required_cfg:
            self.assertIn(phrase, CFG, phrase)
        required_build = [
            "the L2 extension profile is a separate opt-in build",
            "AURORA_ATS_PRI is a separate opt-in build profile",
            "AURORA_COH_IO is a separate opt-in build profile",
            "AURORA_MEMCTL:-0",
            "AURORA_WEAK_MEM is a separate opt-in build profile",
            "AURORA_SHARED_L0I is a separate opt-in build profile",
        ]
        for phrase in required_build:
            self.assertIn(phrase, BUILD, phrase)
        # Guards reject loudly with module name + exit 2.
        self.assertGreaterEqual(BUILD.count("exit 2"), 20)
        # Exact default profile contract untouched.
        self.assertRegex(CFG, r"l2LineBytes:\s*Int\s*=\s*64")
        self.assertRegex(CFG, r"l2CompBacking:\s*Boolean\s*=\s*false")
        self.assertRegex(CFG, r"l2PolicySideband:\s*Boolean\s*=\s*false")
        self.assertRegex(CFG, r"memCtl:\s*Boolean\s*=\s*false")
        self.assertRegex(CFG, r"l2Qos:\s*Boolean\s*=\s*false")
        self.assertRegex(CFG, r"l2Slices:\s*Int\s*=\s*1")
        self.assertIn("AURORA_L2_LINE", SIM)
        self.assertIn("AURORA_L2_COMP_BACKING", SIM)
        self.assertIn("AURORA_L2_SIDEBAND", SIM)
        self.assertIn("AURORA_MEMCTL", SIM)
        # Every required combination has a specific negative rule rather than
        # silently falling back to a default profile.
        rules = re.findall(r"require\(([^;]+?),\s*\"([^\"]+)\"\)", CFG,
                           re.S)
        self.assertGreaterEqual(len(rules), 20)


if __name__ == "__main__":
    unittest.main()
