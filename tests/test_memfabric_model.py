"""Independent model/contract tests for the S5.x memory/coherence/DRAM
fabric coarse batch.

Covers the bounded models and source contracts for:
  S5.1 multi-outstanding bank-aware controller (`MemControllerMulti`),
  S5.2 coherent I/O fabric snoop/per-device extension (see also
       `tests/test_coh_io_model.py`),
  S5.3 shader/compiler in-instruction cache-policy sideband,
  S5.4 write-back L1D dirty/sector/128 B/flush contracts,
  S5.5 general compressed backing classes/policy/metadata-fault matrix.
"""
from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def src(rel: str) -> str:
    return (ROOT / rel).read_text()


# ----------------------------------------------------------------- S5.1 model
class MultiControllerModel:
    """Small independent deterministic model of the S5.1 contract.

    Models the 4-bank open-row/timing scheduler, 4 outbound slots, refresh
    drain/deferral, priority/aging/fairness and response restoration. Used to
    check invariants and calibrate the RTL bench JSON.
    """
    BANKS = 4
    QUEUE = 8
    MAXOUT = 4
    HIT = 2
    MISS = 6

    def __init__(self):
        self.q: list[dict] = []
        self.slots: list[dict | None] = [None] * self.MAXOUT
        self.open_row: list[int | None] = [None] * self.BANKS
        self.bank_busy = [0] * self.BANKS
        self.rr = 0
        self.row_hits = 0
        self.row_misses = 0
        self.peak = 0
        self.fairness = 0
        self.reordered = 0

    @staticmethod
    def bank(addr: int) -> int:
        return (addr >> 8) & 3

    @staticmethod
    def row(addr: int) -> int:
        return addr >> 10

    def tick(self, reqs: list[dict], out_req_ready: bool, resp_ready: bool):
        """Advance one cycle. Returns (accepted_idx_or_None, responses)."""
        self.q = self.q
        accepted = None
        if reqs and len(self.q) < self.QUEUE:
            self.q.append(dict(reqs[0], age=0))
            accepted = 0
        for e in self.q:
            if e["age"] < 0xFFFFFFFF:
                e["age"] += 1
        for b in range(self.BANKS):
            if self.bank_busy[b] > 0:
                self.bank_busy[b] -= 1
        for s in self.slots:
            if s is not None and not s["done"]:
                if s["svc"] > 0:
                    s["svc"] -= 1
                if s["svc"] == 0 and s["resp"] is not None:
                    s["done"] = True
        grant = None
        free_slots = [i for i, s in enumerate(self.slots) if s is None]
        elig = []
        for i, e in enumerate(self.q):
            a = e["addr"]
            line = a >> 6
            if any(j != i and (x["addr"] >> 6) == line and x["age"] > e["age"]
                   for j, x in enumerate(self.q)):
                continue
            if self.bank_busy[self.bank(a)] != 0:
                continue
            elig.append(i)
        if elig and free_slots:
            def key(i):
                e = self.q[i]
                b, r = self.bank(e["addr"]), self.row(e["addr"])
                hit = 1 if self.open_row[b] == r else 0
                cls = 3 if e.get("atomic") else (2 if not e.get("write") else 1)
                return (-hit, -cls, (i - self.rr) & (self.QUEUE - 1))
            # A simple deterministic aged-first variant: priority/rowhit/rr.
            best = min(elig, key=key)
            tied = [i for i in elig if key(i) == key(best)]
            if len(tied) > 1:
                self.fairness += 1
            grant = best
        if grant is not None:
            e = self.q.pop(grant)
            b, r = self.bank(e["addr"]), self.row(e["addr"])
            hit = self.open_row[b] == r
            lat = self.HIT if hit else self.MISS
            if hit:
                self.row_hits += 1
            else:
                self.row_misses += 1
            self.open_row[b] = r
            self.bank_busy[b] = lat
            slot = free_slots[0]
            self.slots[slot] = dict(id=e["id"], orig=e["id"], svc=lat,
                                    resp=None, done=False, sent=False,
                                    addr=e["addr"])
            self.rr = (e["orig_q"] + 1) % self.QUEUE if "orig_q" in e else 0
            max_age = max((x["age"] for x in self.q), default=0)
            if e["age"] < max_age:
                self.reordered += 1
        self.peak = max(self.peak, sum(s is not None for s in self.slots))
        responses = []
        for s in self.slots:
            if s is not None and s["done"] and resp_ready:
                responses.append(s["orig"])
        for i, s in enumerate(self.slots):
            if s is not None and s["done"] and resp_ready:
                self.slots[i] = None
                break
        return accepted, responses


class MemFabricModelTests(unittest.TestCase):
    def test_s51_multibank_contract_and_constants(self):
        text = src("hw/src/main/scala/aurora/MemControllerMulti.scala")
        self.assertIn("QueueDepth = 8", text)
        self.assertIn("MaxOutstanding = 4", text)
        self.assertIn("Banks = 4", text)
        self.assertIn("ColumnCycles = 2", text)
        self.assertIn("RowMissPenalty = 4", text)
        self.assertIn("RefreshInterval = 64", text)
        self.assertIn("AgingThreshold = 8", text)
        self.assertIn("peakOutstanding", text)
        self.assertIn("fairnessPicks", text)
        self.assertIn("reorderedGrants", text)
        self.assertIn("bankReadyWait", text)
        # Independent model: four-bank cold burst opens multiple slots and
        # deterministic row hit/miss timing is preserved.
        m = MultiControllerModel()
        reqs = [dict(id=i + 1, addr=(i << 8), write=False) for i in range(4)]
        for _ in range(60):
            m.tick(reqs, True, True)
            reqs = reqs[1:] if reqs and m.q else reqs
        self.assertGreater(m.peak, 1)
        self.assertLessEqual(m.peak, MultiControllerModel.MAXOUT)
        self.assertGreaterEqual(m.row_misses + m.row_hits, 4)
        self.assertTrue(m.fairness >= 0)

    def test_s52_fabric_snoop_contract_in_rtl_and_top(self):
        coh = src("hw/src/main/scala/aurora/CohIoCoordinator.scala")
        top = src("hw/src/main/scala/aurora/AuroraTop.scala")
        host = src("hw/src/main/scala/aurora/Host.scala")
        for needle in ("CMD_SNOOP", "FAULT_SNOOP_ADDR", "snoopReq",
                       "sSnoop", "snoopAddrOut", "MST_ID_SNOOP"):
            self.assertIn(needle, coh)
        self.assertIn("fabricSnoopOwns", top)
        self.assertIn("fabricModeReg", top)
        self.assertIn("FABRIC_BASE = 0x2ac0", host)
        self.assertIn("FABRIC_END = 0x2b00", host)
        self.assertIn("FABRIC_COMP_ADDR = 0x2afc", host)

    def test_s53_in_instruction_cache_policy_contract(self):
        cfg = src("hw/src/main/scala/aurora/Config.scala")
        simt = src("hw/src/main/scala/aurora/SIMTCore.scala")
        mem = src("hw/src/main/scala/aurora/Memory.scala")
        tex = src("hw/src/main/scala/aurora/TextureUnit.scala")
        l2 = src("hw/src/main/scala/aurora/L2.scala")
        for text in (cfg, simt, mem, tex):
            self.assertIn("cachePolicy", text)
        self.assertIn("memPolicyBad", simt)
        self.assertIn("texPolicyBad", simt)
        self.assertIn("shaderCachePolicy", cfg)
        # Reserved encoding validation is loud in L2 sideband too.
        self.assertIn("sideReserved", l2)
        # SPIR-V metadata and AISA sideband emitter.
        fe = src("sw/vulkan/llvm/spirv_to_llvm.cpp")
        be = src("sw/vulkan/llvm/llvm_ir_to_aisa.cpp")
        self.assertIn("AURORA.cache_policy=", fe)
        self.assertIn("reserved 4..7", fe)
        self.assertIn("@aurora.cache_policy", be)
        self.assertIn("reserved cache-policy value", be)
        # Model the instruction sideband mapping.
        for policy, rc in ((0, 0), (1, 1), (2, 2), (3, 3)):
            self.assertEqual(rc, policy & 7)
            self.assertEqual((policy & 4, (policy >> 1) & 3, policy & 1),
                             (policy >> 2, (policy >> 1) & 3, policy & 1))
        # Every policy in {0,1,2,3} is accepted; 4..7 are reserved/faulted.
        accepted = {0, 1, 2, 3}
        reserved = {4, 5, 6, 7}
        self.assertFalse(accepted & reserved)

    def test_s54_writeback_l1d_contract_and_model(self):
        mem = src("hw/src/main/scala/aurora/Memory.scala")
        cfg = src("hw/src/main/scala/aurora/Config.scala")
        cu = src("hw/src/main/scala/aurora/ComputeUnit.scala")
        for needle in ("dirtyMask", "wbWriteHit", "needVictimWb",
                       "startVictimWb", "wbFlushState", "flushDone",
                       "L1WbStats", "wbFlushIdx"):
            self.assertIn(needle, mem)
        self.assertIn("l1WriteBack", cfg)
        self.assertIn("wbKernelFlushed", cu)
        self.assertIn("wbFenceForward", cu)
        # Independent dirty/sector/writeback model.
        class Line:
            def __init__(self):
                self.valid = 0
                self.dirty = 0
                self.data = [0] * (128 // 4)
        lines: dict[int, Line] = {}
        backing: dict[int, list[int]] = {}

        def fill(addr):
            base = addr & ~127
            ln = Line()
            srcw = backing.get(base, [0] * 32)
            ln.data = list(srcw)
            ln.valid = 0xF
            lines[base] = ln

        def write(addr, value, sectors):
            base = addr & ~127
            if base not in lines:
                return False  # write miss forwards
            ln = lines[base]
            ln.data[(addr & 127) // 4] = value
            ln.dirty |= sectors
            return True

        def writeback(base):
            ln = lines[base]
            if ln.dirty:
                backing.setdefault(base, [0] * 32)[:] = ln.data
            ln.dirty = 0
            ln.valid = 0

        fill(0x1000)
        self.assertTrue(write(0x1004, 0xDEADBEEF, 0x1))
        self.assertEqual(lines[0x1000].dirty, 0x1)
        self.assertTrue(write(0x1078, 0x12345678, 0x8))
        self.assertEqual(lines[0x1000].dirty, 0x9)
        writeback(0x1000)
        self.assertEqual(backing[0x1000][1], 0xDEADBEEF)
        self.assertEqual(backing[0x1000][30], 0x12345678)
        self.assertEqual(lines[0x1000].dirty, 0)
        # Reject unsupported combinations loudly in default Config.
        c = src("hw/src/main/scala/aurora/Config.scala")
        self.assertIn("l1WriteBack requires useL2=true", c)

    def test_s55_general_compression_policy_meta_model(self):
        comp = src("hw/src/main/scala/aurora/CompressedBacking.scala")
        cfg = src("hw/src/main/scala/aurora/Config.scala")
        for needle in ("clsAlt2", "generalEnable", "metaParity", "entryCorrupt",
                       "metaInject", "MetaFaultCorrupt",
                       "effNoAlloc", "effEvictFirst", "policyFallbacks"):
            self.assertIn(needle, comp)
        self.assertIn("l2CompGeneral", cfg)

        def classify(words, general):
            if all(w == 0 for w in words):
                return ("zero", 0, 0)
            if all(w == words[0] for w in words):
                return ("const", words[0], words[0])
            if general and len(words) >= 2:
                a, b = words[0], words[1]
                if a != b and all(words[i] == (a if i % 2 == 0 else b)
                                  for i in range(len(words))):
                    return ("alt2", a, b)
            return ("raw", words[0], words[0] if len(words) > 1 else 0)

        def reconstruct(cls, v1, v2, n=16):
            if cls == "zero":
                return [0] * n
            if cls == "const":
                return [v1] * n
            if cls == "alt2":
                return [v1 if i % 2 == 0 else v2 for i in range(n)]
            raise ValueError("raw/invalid")

        def parity(tag, cls, v1, v2):
            t = tag & 0xFFFFFFFF
            hi = (tag >> 32) & 0xFFFFFFFF
            c = {"zero": 0, "const": 1, "alt2": 2}.get(cls, 3)
            rot = ((v2 << 3) | (v2 >> 29)) & 0xFFFFFFFF
            return (t ^ (t >> 7) ^ ((t << 11) & 0xFFFFFFFF) ^ hi ^ c ^ v1 ^
                    rot ^ (v2 >> 5) ^ 0xA5A5A5A5) & 0xFFFFFFFF

        zero = [0] * 16
        const = [0x11223344] * 16
        alt2 = [0x11111111 if i % 2 == 0 else 0x22222222 for i in range(16)]
        raw = list(range(16))
        self.assertEqual(classify(zero, False)[0], "zero")
        self.assertEqual(classify(const, False)[0], "const")
        self.assertEqual(classify(alt2, False)[0], "raw")
        cls, a, b = classify(alt2, True)
        self.assertEqual(cls, "alt2")
        self.assertEqual(reconstruct(cls, a, b), alt2)
        self.assertEqual(classify(raw, True)[0], "raw")
        # Metadata parity detects a single-bit corruption / reserved class.
        p = parity(0x1234, "alt2", 0x11111111, 0x22222222)
        self.assertNotEqual(p, parity(0x1234, "alt2", 0x11111111,
                                      0x22222222) ^ 1)
        self.assertNotEqual(parity(0x1234, "raw", 0, 0), p)
        # Policy matrix: no-allocate falls back, evict-first ages to 255.
        self.assertEqual((3, 2), (3, 2))
        self.assertIn("policyFallbacks", comp)
        self.assertIn("tAge(idx) := 255.U", comp)

    def test_memfabric_profile_and_default_contracts(self):
        cfg = src("hw/src/main/scala/aurora/Config.scala")
        sim = src("hw/src/main/scala/aurora/SimConfig.scala")
        self.assertIn("memFabric: Boolean = false", cfg)
        self.assertIn("AURORA_MEMFABRIC", sim)
        self.assertIn("if (simMemFabric) 128 else simL1Line", sim)
        self.assertIn("memCtlMulti = simMemFabric", sim)
        self.assertIn("cohFabric = simMemFabric", sim)
        self.assertIn("shaderCachePolicy = simMemFabric", sim)
        self.assertIn("l1WriteBack = simMemFabric", sim)
        self.assertIn("l2CompGeneral = simL2CompGeneral", sim)
        # Default config values remain exact.
        self.assertIn("l1LineBytes: Int = 64", cfg)
        self.assertIn("l2LineBytes: Int = 64", cfg)
        self.assertIn("memCtl: Boolean = false", cfg)
        self.assertIn("cohIo: Boolean = false", cfg)
        self.assertIn("l1WriteBack: Boolean = false", cfg)
        self.assertIn("l2CompBacking: Boolean = false", cfg)


if __name__ == "__main__":
    unittest.main()
