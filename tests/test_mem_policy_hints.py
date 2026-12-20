"""Python reference model for the G4.2g.3 bounded request cache-policy hint
emission window (`MEMHINT_*`, 0x28a0..0x28c3).

The model mirrors the RTL control decode/validation, the CP COPY/FILL and
asynchronous DMA per-direction request hint emission, and the L2 G4.2g.2
sideband decode/counter/fault behavior (including reserved 4..7 loud fallback).
It also checks the source wiring that carries the hints from the COPY/FILL
line adapter to `AuroraMemReq.cachePolicy` and the host-window constants.
"""

import pathlib
import random
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOST_SRC = (ROOT / "hw/src/main/scala/aurora/Host.scala").read_text()
TOP_SRC = (ROOT / "hw/src/main/scala/aurora/AuroraTop.scala").read_text()
COPY_SRC = (ROOT / "hw/src/main/scala/aurora/CopyEngine.scala").read_text()
CP_SRC = (ROOT / "hw/src/main/scala/aurora/CommandProcessor.scala").read_text()
DMA_SRC = (ROOT / "hw/src/main/scala/aurora/DmaEngine.scala").read_text()
SIM_SRC = (ROOT / "sim/main.cpp").read_text()

POLICY_FIELDS = ("cp_read", "cp_write", "dma_read", "dma_write")
CAP_VALUE = 0x01040307


def host_regs():
    text = HOST_SRC
    start = text.index("object HostRegs")
    end = text.find("\nobject ", start + 1)
    body = text[start:end if end != -1 else len(text)]
    return {
        name: int(value, 16)
        for name, value in re.findall(r"val (\w+) = (0x[0-9a-fA-F]+)", body)
    }


class HintModel:
    """Control register, emitter counters and L2 sideband contract."""

    def __init__(self, built=True):
        self.built = built
        self.cp_en = False
        self.dma_en = False
        self.policy = {f: 0 for f in POLICY_FIELDS}
        self.fault = False
        self.faults = 0
        self.last = 0
        self.emitted = {
            "cp_read": 0, "cp_write": 0, "dma_read": 0, "dma_write": 0
        }
        self.l2_reqs = 0
        self.l2_rejects = 0
        self.l2_fault = False
        self.l2_evict_first = 0
        self.l2_bypass = 0

    def cap(self):
        return CAP_VALUE if self.built else 0

    def ctl_word(self):
        if not self.built:
            return 0
        return (
            int(self.cp_en)
            | (int(self.dma_en) << 1)
            | (self.policy["cp_read"] << 2)
            | (self.policy["cp_write"] << 5)
            | (self.policy["dma_read"] << 8)
            | (self.policy["dma_write"] << 11)
        )

    def status_word(self):
        if not self.built:
            return 0
        return (
            1
            | (int(self.cp_en) << 1)
            | (int(self.dma_en) << 2)
            | (int(self.fault) << 3)
            | (int(self.policy["cp_read"] != 0) << 4)
            | (int(self.policy["cp_write"] != 0) << 5)
            | (int(self.policy["dma_read"] != 0) << 6)
            | (int(self.policy["dma_write"] != 0) << 7)
        )

    def write_ctl(self, w):
        if not self.built:
            return
        w &= 0xFFFFFFFF
        if w >> 16:
            self.fault = True
            self.faults += 1
            self.last = w
            return
        self.cp_en = bool(w & 1)
        self.dma_en = bool(w & 2)
        self.policy["cp_read"] = (w >> 2) & 7
        self.policy["cp_write"] = (w >> 5) & 7
        self.policy["dma_read"] = (w >> 8) & 7
        self.policy["dma_write"] = (w >> 11) & 7
        if (w >> 14) & 1:
            self.fault = False
        if (w >> 15) & 1:
            for f in self.emitted:
                self.emitted[f] = 0

    def emit(self, master, write, lines=1):
        """Emit COPY/FILL data-line requests; return effective L2 policies."""
        if lines == 0:
            return []
        if not self.built:
            return [0] * lines
        en = self.cp_en if master == "cp" else self.dma_en
        direction = "write" if write else "read"
        key = f"{master}_{direction}"
        raw = self.policy[key] if en else 0
        if raw == 0:
            return [0] * lines
        self.emitted[key] += lines
        return [self.l2_accept(raw) for _ in range(lines)]

    def l2_accept(self, raw, global_policy=0):
        """Apply the L2 sideband decode to one accepted request."""
        if raw != 0:
            self.l2_reqs += 1
        if raw >= 4:
            self.l2_rejects += 1
            self.l2_fault = True
            eff = global_policy
        elif raw == 0:
            eff = global_policy
        else:
            eff = raw - 1
        if eff == 1:
            self.l2_evict_first += 1
        elif eff == 2:
            self.l2_bypass += 1
        return eff


def copy_fill_requests(is_fill, line_reads, line_writes):
    """Return (master read lines, master write lines) for a COPY/FILL."""
    if is_fill:
        return 0, line_writes
    return line_reads, line_writes


class TestMemHintModel(unittest.TestCase):
    def setUp(self):
        self.regs = host_regs()

    def test_host_window_layout_and_sim_constants(self):
        expected = {
            "MEMHINT_BASE": 0x28A0, "MEMHINT_CAP": 0x28A0,
            "MEMHINT_CTL": 0x28A4, "MEMHINT_STATUS": 0x28A8,
            "MEMHINT_FAULTS": 0x28AC, "MEMHINT_LAST": 0x28B0,
            "MEMHINT_CP_READ_REQS": 0x28B4,
            "MEMHINT_CP_WRITE_REQS": 0x28B8,
            "MEMHINT_DMA_READ_REQS": 0x28BC,
            "MEMHINT_DMA_WRITE_REQS": 0x28C0,
            "MEMHINT_END": 0x28C4,
        }
        for name, addr in expected.items():
            self.assertEqual(self.regs[name], addr, name)
            sim_name = "REG_" + name
            match = re.search(
                rf"static constexpr uint16_t {sim_name} = "
                r"(0x[0-9a-fA-F]+);", SIM_SRC)
            self.assertIsNotNone(match, sim_name)
            self.assertEqual(int(match.group(1), 16), addr, sim_name)
        win = set(range(expected["MEMHINT_BASE"], expected["MEMHINT_END"]))
        self.assertEqual(len(win), 0x24)
        self.assertTrue(win <= set(range(0x28A0, 0x2900)))
        self.assertFalse(win & set(range(0x2420, 0x2480)),
                         "MEMHINT overlaps the L2X window")

    def test_default_build_reads_zero_and_ignores_writes(self):
        m = HintModel(built=False)
        m.write_ctl(0x0000FFFF)
        self.assertEqual(m.cap(), 0)
        self.assertEqual(m.ctl_word(), 0)
        self.assertEqual(m.status_word(), 0)
        self.assertEqual(m.faults, 0)
        self.assertEqual(m.emit("cp", False, 8), [0] * 8)
        self.assertEqual(m.emit("dma", True, 4), [0] * 4)
        self.assertEqual(sum(m.emitted.values()), 0)
        self.assertEqual(m.l2_reqs, 0)

    def test_control_encoding_readback_and_clear(self):
        m = HintModel()
        ctl = (1 | (1 << 1) | (2 << 2) | (3 << 5) | (1 << 8) | (2 << 11)
               | (1 << 14) | (1 << 15))
        m.write_ctl(ctl)
        self.assertEqual(m.ctl_word(), ctl & 0x3FFF)
        self.assertEqual(m.status_word(), 0xF7)  # enabled + all fields nonzero
        self.assertEqual(m.emit("cp", False, 3), [1, 1, 1])
        self.assertEqual(m.emit("cp", True, 2), [2, 2])
        self.assertEqual(m.emit("dma", False, 1), [0])  # default policy=1
        self.assertEqual(m.emit("dma", True, 2), [1, 1])
        self.assertEqual(m.emitted, {
            "cp_read": 3, "cp_write": 2, "dma_read": 1, "dma_write": 2})
        self.assertEqual(m.l2_reqs, 8)
        self.assertEqual(m.l2_evict_first, 3 + 2)  # cp read + dma write
        self.assertEqual(m.l2_bypass, 2)           # cp write
        # bit15 clears counters while preserving controls; bit14 clears fault.
        m.write_ctl((ctl & 0x3FFF) | (1 << 15))
        self.assertEqual(m.emitted, {
            "cp_read": 0, "cp_write": 0, "dma_read": 0, "dma_write": 0})
        self.assertEqual(m.ctl_word(), ctl & 0x3FFF)

    def test_reserved_control_bits_reject_loudly(self):
        m = HintModel()
        baseline = 1 | (2 << 2) | (3 << 5)
        m.write_ctl(baseline)
        self.assertEqual(m.ctl_word(), baseline)
        for idx, bad in enumerate((0x00010000, 0x80000000, 0xFFFF0000,
                                   0x12340000), start=1):
            m.write_ctl(bad)
            self.assertTrue(m.fault)
            self.assertEqual(m.faults, idx)
            self.assertEqual(m.last, bad)
            # Controls stay at the previous valid word.
            self.assertEqual(m.ctl_word(), baseline)
        self.assertEqual(m.faults, 4)
        m.write_ctl(baseline | (1 << 14))
        self.assertFalse(m.fault)
        self.assertEqual(m.ctl_word(), baseline)
        self.assertEqual(m.faults, 4)

    def test_reserved_sideband_values_loud_fault_at_l2(self):
        m = HintModel()
        base = 1 | (1 << 1) | (4 << 2) | (5 << 5) | (6 << 8) | (7 << 11)
        m.write_ctl(base)
        self.assertFalse(m.fault)  # host accepts raw 3-bit hint fields
        for raw in (4, 5, 6, 7):
            eff = m.l2_accept(raw)
            self.assertEqual(eff, 0)  # safe fallback to global default
        self.assertTrue(m.l2_fault)
        self.assertEqual(m.l2_reqs, 4)
        self.assertEqual(m.l2_rejects, 4)
        self.assertEqual(m.l2_evict_first, 0)
        self.assertEqual(m.l2_bypass, 0)
        # Same reserved value emitted through CP read and DMA write lines.
        m.l2_reqs = m.l2_rejects = 0
        m.emit("cp", False, 2)
        m.emit("dma", True, 3)
        self.assertEqual(m.emitted["cp_read"], 2)
        self.assertEqual(m.emitted["dma_write"], 3)
        self.assertEqual(m.l2_reqs, 5)
        self.assertEqual(m.l2_rejects, 5)
        self.assertTrue(m.l2_fault)

    def test_enable_gating_and_policy_zero(self):
        m = HintModel()
        m.write_ctl((2 << 2) | (3 << 5) | (2 << 8) | (3 << 11))
        self.assertEqual(m.emit("cp", False, 4), [0] * 4)
        self.assertEqual(m.emit("dma", True, 4), [0] * 4)
        self.assertEqual(sum(m.emitted.values()), 0)
        m.write_ctl(1 | (2 << 2) | (3 << 5))
        self.assertEqual(m.emit("cp", False, 2), [1, 1])
        self.assertEqual(m.emit("cp", True, 2), [2, 2])
        self.assertEqual(m.emit("dma", True, 2), [0, 0])
        m.write_ctl(1 | (0 << 2) | (0 << 5))
        self.assertEqual(m.emit("cp", False, 2), [0, 0])

    def test_copy_fill_line_accounting(self):
        m = HintModel()
        m.write_ctl(1 | (1 << 1) | (2 << 2) | (3 << 5) | (1 << 8) | (2 << 11))
        # CP COPY 0x100 bytes aligned => 4 line reads + 4 line writes.
        r, w = copy_fill_requests(False, 4, 4)
        self.assertEqual(m.emit("cp", False, r), [1] * 4)
        self.assertEqual(m.emit("cp", True, w), [2] * 4)
        # CP FILL 0x80 bytes => no reads, 2 line writes.
        r, w = copy_fill_requests(True, 0, 2)
        self.assertEqual(m.emit("cp", False, r), [])
        self.assertEqual(m.emit("cp", True, w), [2] * 2)
        # DMA COPY 0x100 + FILL 0x80 (control traffic stays 0/unemitted).
        self.assertEqual(m.emit("dma", False, 4), [0] * 4)
        self.assertEqual(m.emit("dma", True, 4 + 2), [1] * 6)
        self.assertEqual(m.emitted, {
            "cp_read": 4, "cp_write": 6, "dma_read": 4, "dma_write": 6})
        self.assertEqual(m.l2_reqs, 20)
        self.assertEqual(m.l2_evict_first, 4 + 6)  # cp read 2 + dma write 2
        self.assertEqual(m.l2_bypass, 6)           # cp write 3

    def test_source_wiring(self):
        # CopyEngine attaches the configured hint only to line read/write.
        self.assertIn("val policy = UInt(3.W)", COPY_SRC)
        self.assertIn("io.lineReq.bits.policy := io.readPolicy", COPY_SRC)
        self.assertIn("io.lineReq.bits.policy := io.writePolicy", COPY_SRC)
        self.assertIn("val readPolicy = Input(UInt(3.W))", COPY_SRC)
        self.assertIn("val writePolicy = Input(UInt(3.W))", COPY_SRC)
        # CP and DMA carry policy only on COPY/FILL adapter data requests.
        self.assertIn(
            "io.mem.req.bits.cachePolicy :=\n"
            "    Mux(adState === adMemReq, adReq.policy, 0.U)", CP_SRC)
        self.assertIn(
            "io.mem.req.bits.cachePolicy :=\n"
            "    Mux(adState === adReq, adReqReg.policy, 0.U)", DMA_SRC)
        self.assertIn("val copyReadPolicy = Input(UInt(3.W))", CP_SRC)
        self.assertIn("val copyWritePolicy = Input(UInt(3.W))", CP_SRC)
        self.assertIn("val copyReadPolicy = Input(UInt(3.W))", DMA_SRC)
        self.assertIn("val copyWritePolicy = Input(UInt(3.W))", DMA_SRC)
        self.assertIn("copyEng.io.readPolicy := io.copyReadPolicy", CP_SRC)
        self.assertIn("copyEng.io.writePolicy := io.copyWritePolicy", CP_SRC)
        self.assertIn("copyEng.io.readPolicy := io.copyReadPolicy", DMA_SRC)
        self.assertIn("copyEng.io.writePolicy := io.copyWritePolicy", DMA_SRC)
        # Top gates by build and enable, drives 0 when not built, and only
        # elaborates the window/counters under l2PolicySideband.
        self.assertIn("val memHintBuilt = c.l2PolicySideband", TOP_SRC)
        self.assertIn(
            "Mux(memHintBuilt.B && memHintCpEn, memHintCpReadPolicy, 0.U)",
            TOP_SRC)
        self.assertIn(
            "Mux(memHintBuilt.B && memHintDmaEn, memHintDmaWritePolicy, 0.U)",
            TOP_SRC)
        self.assertIn("HostRegs.MEMHINT_CTL.U(16.W)", TOP_SRC)
        self.assertIn("if (c.l2PolicySideband) {", TOP_SRC)
        # Default-window selection is gated by memHintBuilt.
        self.assertIn("val memHintInGlobal = memHintBuilt.B &&", TOP_SRC)

    def test_randomized_counter_and_l2_model(self):
        rng = random.Random(0x4D454D)
        for _ in range(200):
            m = HintModel()
            # Random valid control word (including reserved policy fields).
            ctl = rng.getrandbits(14)
            m.write_ctl(ctl)
            expected_counts = {f: 0 for f in POLICY_FIELDS}
            expected_l2_reqs = expected_rejects = 0
            for _step in range(rng.randrange(1, 9)):
                master = rng.choice(("cp", "dma"))
                write = bool(rng.getrandbits(1))
                lines = rng.randrange(0, 7)
                key = f"{master}_{'write' if write else 'read'}"
                en = m.cp_en if master == "cp" else m.dma_en
                raw = m.policy[key] if en else 0
                if raw and lines:
                    expected_counts[key] += lines
                    expected_l2_reqs += lines
                    if raw >= 4:
                        expected_rejects += lines
                m.emit(master, write, lines)
            self.assertEqual(m.emitted, expected_counts)
            self.assertEqual(m.l2_reqs, expected_l2_reqs)
            self.assertEqual(m.l2_rejects, expected_rejects)
            self.assertEqual(m.l2_fault, expected_rejects > 0)
            # Reserved host control bits never change state.
            before = (m.ctl_word(), m.faults, m.policy.copy())
            bad = (rng.randrange(1, 0x10000) << 16) | rng.getrandbits(14)
            m.write_ctl(bad)
            self.assertEqual(m.ctl_word(), before[0])
            self.assertEqual(m.faults, before[1] + 1)
            self.assertTrue(m.fault)
            self.assertEqual(m.last, bad)
            self.assertEqual(m.policy, before[2])


if __name__ == "__main__":
    unittest.main()
