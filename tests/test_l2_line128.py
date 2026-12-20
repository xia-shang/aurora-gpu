"""Python reference model for the G4.2g.2 bounded 128 B L2 / compressed
backing / per-request policy-sideband contract.

The model mirrors the RTL configuration knobs, 128 B (four 32 B sector, two
64 B external beat) line behavior, compression/ECC/atomic/coherence ordering,
per-request sideband decode and bounded 8-entry compressed backing table.
It also checks that default configuration and unsupported combinations stay
loudly rejected.
"""

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
L2_SRC = (ROOT / "hw/src/main/scala/aurora/L2.scala").read_text()
CFG_SRC = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()
SIM_SRC = (ROOT / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
HOST_SRC = (ROOT / "hw/src/main/scala/aurora/Host.scala").read_text()


# --------------------------------------------------------------- SECDED(39,32)
ECC_PARITY_POS = (1, 2, 4, 8, 16, 32)
ECC_DATA_POS = tuple(p for p in range(1, 39) if p not in ECC_PARITY_POS)


def ecc_encode32(d):
    code = [0] * 39
    for i, p in enumerate(ECC_DATA_POS):
        code[p] = (d >> i) & 1
    for p in ECC_PARITY_POS:
        bit = 0
        for i, dp in enumerate(ECC_DATA_POS):
            if dp & p:
                bit ^= (d >> i) & 1
        code[p] = bit
    overall = 0
    for i in range(1, 39):
        overall ^= code[i]
    code[0] = overall
    return sum(b << i for i, b in enumerate(code))


def ecc_decode32(raw):
    code = [(raw >> i) & 1 for i in range(39)]
    syndrome = 0
    for p in range(1, 39):
        if code[p]:
            syndrome ^= p
    overall_bad = sum(code) & 1
    single = syndrome != 0 and bool(overall_bad)
    double = syndrome != 0 and not overall_bad
    fixed = list(code)
    if single:
        fixed[syndrome] ^= 1
    data = 0
    for i, p in enumerate(ECC_DATA_POS):
        data |= fixed[p] << i
    corrected = single or (syndrome == 0 and bool(overall_bad))
    return data, corrected, double


# --------------------------------------------------------- 128 B cache model
class Line128:
    def __init__(self):
        self.valid = 0      # 4 sector bits
        self.dirty = 0
        self.data = [0] * 32
        self.comp = ["raw"] * 4
        self.cval = [0] * 4
        self.ecc = [[ecc_encode32(w) for w in self.data[16 * h:16 * (h + 1)]]
                    for h in range(2)]
        self.tag = 0
        self.age = 0


def classify(sector):
    if all(w == 0 for w in sector):
        return "zero", 0
    if all(w == sector[0] for w in sector):
        return "const", sector[0]
    return "raw", sector[0]


class Cache128:
    def __init__(self, sets=32, ways=4):
        self.nsets = sets
        self.sets = [[None] * ways for _ in range(sets)]
        self.mem = {}
        self.backing_reads = 0
        self.backing_write_beats = 0
        self.backing_read_bytes = 0
        self.backing_write_bytes = 0
        self.scrub_writes = 0
        self.ecc_corr = 0
        self.ecc_unc = 0
        self.atomics = 0
        self.coh_writes = 0
        self.coh_invalidations = 0
        self.sideband_req = 0
        self.sideband_rej = 0
        self.sideband_fault = False
        self.policy_bypass = 0
        self.policy_ef = 0

    def backing_line(self, base):
        return self.mem.setdefault(base & ~127, [0] * 32)

    def backing_word(self, addr):
        line = self.backing_line(addr)
        return line[(addr & 127) // 4]

    def set_backing_word(self, addr, v):
        line = self.backing_line(addr)
        line[(addr & 127) // 4] = v & 0xFFFFFFFF

    def fill(self, base, tag, sidx, eff=0):
        base &= ~127
        line = self.backing_line(base)
        self.backing_reads += 2
        self.backing_read_bytes += 128
        ln = Line128()
        ln.tag = tag
        for s in range(4):
            sec = line[8 * s:8 * (s + 1)]
            ln.comp[s], ln.cval[s] = classify(sec)
            ln.data[8 * s:8 * (s + 1)] = list(sec)
        ln.ecc = [[ecc_encode32(w) for w in ln.data[16 * h:16 * (h + 1)]]
                  for h in range(2)]
        ln.valid = 0xF
        if eff == 1:
            ln.age = 3
        else:
            ln.age = 0
            for other in self.sets[sidx]:
                if other is not None:
                    other.age += 1
        return ln

    def _evict(self, sidx, way):
        ln = self.sets[sidx][way]
        if ln is None:
            return
        if ln.dirty:
            self._writeback(sidx, way)
        self.sets[sidx][way] = None

    def _writeback(self, sidx, way):
        ln = self.sets[sidx][way]
        base = ln.tag << 7
        line = self.backing_line(base)
        masks = [0, 0]
        for s in range(4):
            if not (ln.dirty & (1 << s)):
                continue
            masks[s // 2] |= 1 << (s % 2)
            if ln.comp[s] == "zero":
                sec = [0] * 8
            elif ln.comp[s] == "const":
                sec = [ln.cval[s]] * 8
            else:
                sec = ln.data[8 * s:8 * (s + 1)]
            line[8 * s:8 * (s + 1)] = sec
        for b in range(2):
            if masks[b]:
                self.backing_write_beats += 1
                self.backing_write_bytes += 64 * bin(masks[b]).count("1") // 2
        ln.dirty = 0

    def _lookup(self, addr):
        base = addr & ~127
        tag = base >> 7
        sidx = tag % self.nsets
        for way, ln in enumerate(self.sets[sidx]):
            if ln is not None and ln.tag == tag:
                return sidx, way, ln
        return sidx, None, None

    def _select_set(self, sidx):
        return self.sets[sidx]

    def request(self, addr, write=False, data=None, strb=0, atomic=False,
                policy_field=0, global_policy=0):
        if policy_field:
            self.sideband_req += 1
        if policy_field >= 4:
            self.sideband_rej += 1
            self.sideband_fault = True
            eff = global_policy
        elif policy_field == 0:
            eff = global_policy
        else:
            eff = policy_field - 1
        if eff == 1:
            self.policy_ef += 1
        if atomic:
            sidx, way, ln = self._lookup(addr)
            if ln is not None:
                if ln.dirty:
                    self._writeback(sidx, way)
                self.sets[sidx][way] = None
            old = self.backing_word(addr)
            self.set_backing_word(addr, (old + (data or 0)) & 0xFFFFFFFF)
            self.atomics += 1
            return old
        if not write:
            half = 1 if (addr & 64) else 0
            sidx, way, ln = self._lookup(addr)
            if ln is None:
                if eff == 2:
                    self.policy_bypass += 1
                    line = self.backing_line(addr)
                    self.backing_reads += 2
                    self.backing_read_bytes += 128
                    return line[16 * half:16 * (half + 1)]
                # fill (evict LRU if needed)
                way = None
                for w in range(len(self.sets[sidx])):
                    if self.sets[sidx][w] is None:
                        way = w
                        break
                if way is None:
                    way = max(range(len(self.sets[sidx])),
                              key=lambda w: self.sets[sidx][w].age)
                    self._evict(sidx, way)
                base = addr & ~127
                tag = base >> 7
                sidx = tag % self.nsets
                ln = self.fill(addr, tag, sidx, eff)
                self.sets[sidx][way] = ln
            half = 1 if (addr & 64) else 0
            return ln.data[16 * half:16 * (half + 1)]
        # write
        half = 1 if (addr & 64) else 0
        sidx, way, ln = self._lookup(addr)
        if ln is None:
            # write-through miss (zero/partial store not allocated)
            for i in range(16):
                if (strb >> i) & 1:
                    self.set_backing_word(addr + 4 * i, data[i])
            self.backing_write_beats += 1
            self.backing_write_bytes += bin(strb).count("1")
            return None
        old = ln.data[16 * half:16 * (half + 1)]
        for w in range(16):
            sw = (strb >> w) & 0xF
            newv = data[w]
            ov = old[w]
            for b in range(4):
                if (sw >> b) & 1:
                    sh = 8 * b
                    ov = (ov & ~(0xFF << sh)) | (newv & (0xFF << sh))
            ln.data[16 * half + w] = ov & 0xFFFFFFFF
        ln.dirty |= (1 << (2 * half)) | (1 << (2 * half + 1))
        for s in range(4):
            ln.comp[s], ln.cval[s] = classify(ln.data[8 * s:8 * (s + 1)])
        ln.age = 3 if eff == 1 else 0
        if eff == 0:
            for w, other in enumerate(self.sets[sidx]):
                if other is not None and other is not ln:
                    other.age += 1
        return None

    def flush(self):
        for sidx, way_set in enumerate(self.sets):
            for way, ln in enumerate(way_set):
                if ln and ln.dirty:
                    self._writeback(sidx, way)
                    ln.dirty = 0

    def host_coherence_write(self, addr, value):
        sidx, way, ln = self._lookup(addr)
        if ln is not None:
            if ln.dirty:
                self._writeback(sidx, way)
            self.sets[sidx][way] = None
            self.coh_invalidations += 1
        self.coh_writes += 1
        self.set_backing_word(addr, value)

    def read_half_bytes(self, addr):
        """Decode 128 B line with ECC; return (data words, corrected, bad)."""
        sidx, way, ln = self._lookup(addr)
        if ln is None:
            raise AssertionError("line not cached")
        out = []
        corr = 0
        bad = 0
        for h in range(2):
            for w in range(16):
                s = h * 2 + (w // 8)
                if ln.comp[s] != "raw":
                    word = 0 if ln.comp[s] == "zero" else ln.cval[s]
                    out.append(word)
                    continue
                d, c, b = ecc_decode32(ln.ecc[h][w])
                corr += int(c)
                bad += int(b)
                out.append(d)
        return out, corr, bad

    def read_with_ecc(self, addr):
        sidx, way, ln = self._lookup(addr)
        raw, corr, bad = self.read_half_bytes(addr)
        self.ecc_corr += corr
        self.ecc_unc += bad
        if bad:
            self.sets[sidx][way] = None
            return [0] * 32, 0, bad
        if corr:
            # scrub repairs raw-sector ECC and writes corrected full line
            ln.data[:] = raw
            for s in range(4):
                if ln.comp[s] == "raw":
                    for k in range(8):
                        ln.ecc[s // 2][(s % 2) * 8 + k] = ecc_encode32(
                            ln.data[8 * s + k])
            line = self.backing_line(ln.tag << 7)
            line[:] = list(ln.data)
            ln.dirty = 0
            self.scrub_writes += 2
            self.backing_write_beats += 2
            self.backing_write_bytes += 128
        return raw, corr, bad

    def inject_bit(self, addr, bit, double=False):
        sidx, way, ln = self._lookup(addr)
        word = bit // 32
        h = word // 16
        w = word % 16
        ln.ecc[h][w] ^= 1 << ECC_DATA_POS[bit % 32]
        if double:
            ln.ecc[h][w] ^= 1 << ECC_DATA_POS[(bit + 1) % 32]


# ------------------------------------------------- compressed backing model
class CompressedBacking:
    def __init__(self, entries=8):
        self.cap = entries
        self.tbl = []  # list of (addr, kind, value, age)

    def _find(self, addr):
        for i, (a, k, v, age) in enumerate(self.tbl):
            if a == addr & ~63:
                return i
        return None

    def _touch(self, i):
        a, k, v, _ = self.tbl[i]
        self.tbl = [(x[0], x[1], x[2], x[3] + 1) for x in self.tbl]
        self.tbl[i] = (a, k, v, 0)

    def _expand(self, i, mem):
        a, k, v, _ = self.tbl.pop(i)
        line = [0] * 16 if k == "zero" else [v] * 16
        mem[a] = line
        return line

    def write(self, addr, words, strb, mem):
        base = addr & ~63
        full = strb == (1 << 64) - 1
        zero = all(w == 0 for w in words)
        same = all(w == words[0] for w in words)
        idx = self._find(base)
        if idx is not None:
            a, k, v, _ = self.tbl[idx]
            old = [0] * 16 if k == "zero" else [v] * 16
            for w in range(16):
                sw = (strb >> (4 * w)) & 0xF
                for b in range(4):
                    if (sw >> b) & 1:
                        sh = 8 * b
                        old[w] = (old[w] & ~(0xFF << sh)) | (words[w] & (0xFF << sh))
            nz = all(w == 0 for w in old)
            ns = all(w == old[0] for w in old)
            if nz or ns:
                self.tbl[idx] = (base, "zero" if nz else "const",
                                 old[0] if not nz else 0, 0)
                return "compressed"
            self._expand(idx, mem)
            mem[base] = [x & 0xFFFFFFFF for x in old]
            return "expanded"
        if full and (zero or same):
            if len(self.tbl) >= self.cap:
                victim = max(range(len(self.tbl)), key=lambda i: self.tbl[i][3])
                self._expand(victim, mem)
            self.tbl.append((base, "zero" if zero else "const",
                             words[0] if same else 0, 0))
            for i in range(len(self.tbl) - 1):
                a, k, v, age = self.tbl[i]
                self.tbl[i] = (a, k, v, age + 1)
            return "compressed"
        mem[base] = [x & 0xFFFFFFFF for x in words]
        return "forwarded"

    def read(self, addr, mem):
        base = addr & ~63
        idx = self._find(base)
        if idx is not None:
            a, k, v, _ = self.tbl[idx]
            self._touch(idx)
            return [0] * 16 if k == "zero" else [v] * 16, True
        return mem.get(base, [0] * 16), False

    def drain(self, mem):
        n = len(self.tbl)
        while self.tbl:
            self._expand(0, mem)
        return n


class TestL2Line128Model(unittest.TestCase):
    def test_defaults_and_rejections(self):
        self.assertRegex(CFG_SRC, r"l2LineBytes: Int = 64")
        self.assertRegex(CFG_SRC, r"l2CompBacking: Boolean = false")
        self.assertRegex(CFG_SRC, r"l2PolicySideband: Boolean = false")
        for env in ("AURORA_L2_LINE", "AURORA_L2_COMP_BACKING",
                    "AURORA_L2_SIDEBAND"):
            self.assertIn(env, SIM_SRC)
        for phrase in ("128 B L2 lines require l2Slices=1",
                       "sectorFill requires l2LineBytes=64",
                       "l2CompBacking is unsupported with",
                       "128 B L2 line mode is unsupported with"):
            self.assertIn(phrase, CFG_SRC)
        self.assertIn("L2X_BASE = 0x2420", HOST_SRC)
        self.assertIn("L2X_END = 0x2480", HOST_SRC)
        self.assertIn("io.sidebandClearCounters", L2_SRC)

    def test_128_geometry_fill_half_hit_and_beat_writeback(self):
        c = Cache128()
        base = 0x10000
        c.backing_line(base)[:] = ([0x1000 + i for i in range(16)] +
                                   [0x2000 + i for i in range(16)])
        lo = c.request(base + 4)
        self.assertEqual(lo, [0x1000 + i for i in range(16)])
        self.assertEqual((c.backing_reads, c.backing_read_bytes), (2, 128))
        hi = c.request(base + 64 + 8)
        self.assertEqual(hi, [0x2000 + i for i in range(16)])
        self.assertEqual(c.backing_reads, 2)  # hit same 128 B line
        new = [0x90000000 + i for i in range(16)]
        c.request(base, write=True, data=new, strb=(1 << 64) - 1)
        self.assertEqual(c.mem[base][0], 0x1000)  # cached until flush
        c.flush()
        self.assertEqual(c.backing_line(base)[0], 0x90000000)
        self.assertEqual(c.backing_line(base)[1], 0x90000001)
        self.assertEqual(c.backing_line(base)[16], 0x2000)
        self.assertEqual((c.backing_write_beats, c.backing_write_bytes),
                         (1, 64))
        # Dirty both halves -> two-beat writeback.
        c.backing_line(base + 128)[:] = [0x3000 + i for i in range(32)]
        c.request(base + 128)
        c.request(base + 128, write=True,
                  data=[0xA0000000 + i for i in range(16)],
                  strb=(1 << 64) - 1)
        c.request(base + 128 + 64, write=True,
                  data=[0xB0000000 + i for i in range(16)],
                  strb=(1 << 64) - 1)
        before = (c.backing_write_beats, c.backing_write_bytes)
        c.flush()
        self.assertEqual(c.backing_line(base + 128)[0], 0xA0000000)
        self.assertEqual(c.backing_line(base + 128)[16], 0xB0000000)
        self.assertEqual((c.backing_write_beats - before[0],
                          c.backing_write_bytes - before[1]), (2, 128))

    def test_128_compression_and_sector_expansion(self):
        c = Cache128()
        base = 0x12000
        c.backing_line(base)[:] = [0] * 32
        self.assertEqual(c.request(base), [0] * 16)
        # inspect cached line directly
        sidx, way, ln = c._lookup(base)
        self.assertEqual(ln.comp, ["zero"] * 4)
        self.assertEqual(ln.valid, 0xF)
        # same-value write retains compression
        c.request(base, write=True, data=[0] * 16, strb=(1 << 64) - 1)
        self.assertEqual(ln.comp, ["zero"] * 4)
        pat = [0x12340000 + i for i in range(16)]
        c.request(base, write=True, data=pat, strb=(1 << 64) - 1)
        self.assertEqual(ln.comp[:2], ["raw", "raw"])
        self.assertEqual(ln.comp[2:], ["zero", "zero"])
        c.flush()
        self.assertEqual(c.backing_line(base)[:16], pat)
        self.assertEqual(c.backing_line(base)[16:], [0] * 16)

    def test_ecc_high_half_correction_scrub_and_double_drop(self):
        c = Cache128()
        base = 0x13000
        orig = [0x5000 + i for i in range(32)]
        c.backing_line(base)[:] = orig
        c.request(base)
        # flip one data bit in word 20 (high half) by re-encoding bad data
        c.inject_bit(base, 20 * 32 + 7)
        data, corr, bad = c.read_with_ecc(base)
        self.assertEqual((corr, bad), (1, 0))
        self.assertEqual(data[20], orig[20])
        self.assertEqual(c.scrub_writes, 2)
        self.assertEqual(c.backing_line(base), orig)
        # post-scrub no repeated correction
        c2, corr2, bad2 = c.read_half_bytes(base)
        self.assertEqual((corr2, bad2), (0, 0))
        # double-bit drops and fails closed
        c.inject_bit(base, 3 * 32 + 4, double=True)
        data, corr, bad = c.read_with_ecc(base)
        self.assertEqual(bad, 1)
        self.assertEqual(data, [0] * 32)
        self.assertEqual(c.ecc_unc, 1)
        # line dropped -> refill clean from backing
        self.assertEqual(c.request(base), orig[:16])
        self.assertEqual(c.backing_reads, 4)  # two fills x 2 beats

    def test_atomic_and_host_coherence_beat_ordering(self):
        c = Cache128()
        base = 0x14000
        line = [0x100 + i for i in range(32)]
        c.backing_line(base)[:] = line
        c.request(base)
        c.request(base, write=True,
                  data=[0x200 + i for i in range(16)],
                  strb=(1 << 64) - 1)
        before = (c.backing_write_beats, c.backing_write_bytes)
        old = c.request(base + 8, atomic=True, data=7)
        self.assertEqual(old, 0x202)
        self.assertEqual(c.backing_word(base + 8), 0x202 + 7)
        self.assertEqual(c.backing_line(base)[16], 0x110)
        self.assertEqual((c.backing_write_beats - before[0],
                          c.backing_write_bytes - before[1]), (1, 64))
        # hosted coherence dirty writeback and invalidation
        c.backing_line(base + 128)[:] = [0x300 + i for i in range(32)]
        c.request(base + 128)
        c.request(base + 128, write=True,
                  data=[0x400 + i for i in range(16)],
                  strb=(1 << 64) - 1)
        c.host_coherence_write(base + 128 + 4, 0xDEADBEEF)
        self.assertEqual(c.backing_word(base + 128 + 4), 0xDEADBEEF)
        self.assertEqual(c.coh_writes, 1)
        self.assertEqual(c.coh_invalidations, 1)
        self.assertEqual(c.request(base + 128 + 4)[1], 0xDEADBEEF)

    def test_per_request_policy_sideband_and_reject(self):
        c = Cache128()
        # Global evict-first: explicit default sideband on A keeps it resident.
        base = 0x20000
        for k in range(5):
            c.backing_line(base + k * 0x1000)[:] = [k * 0x100 + i for i in range(32)]
        c.request(base, policy_field=1, global_policy=1)
        for k in range(1, 5):
            c.request(base + k * 0x1000, policy_field=0, global_policy=1)
        reads_before = c.backing_reads
        c.request(base, policy_field=0, global_policy=1)
        self.assertEqual(c.backing_reads, reads_before)
        self.assertGreater(c.policy_ef, 0)
        # No-allocate sideband bypasses twice without allocation.
        g = 0x28000
        c.backing_line(g)[:] = [0xD000 + i for i in range(32)]
        allocs_before = sum(1 for s in c.sets for l in s if l)
        c.request(g, policy_field=3, global_policy=0)
        c.request(g + 64, policy_field=3, global_policy=0)
        self.assertEqual(c.policy_bypass, 2)
        self.assertEqual(allocs_before,
                         sum(1 for s in c.sets for l in s if l))
        self.assertEqual(c.backing_reads, reads_before + 4)
        # Reserved value 4 is rejected loudly but falls back to global policy.
        h = 0x30000
        c.backing_line(h)[:] = [0xF000 + i for i in range(32)]
        c.request(h, policy_field=4, global_policy=0)
        self.assertEqual((c.sideband_req, c.sideband_rej), (4, 1))
        self.assertTrue(c.sideband_fault)
        self.assertEqual(c.request(h), [0xF000 + i for i in range(16)])

    def test_compressed_backing_table_policy(self):
        cb = CompressedBacking()
        mem = {}
        self.assertEqual(cb.write(0x4000, [0] * 16, (1 << 64) - 1, mem),
                         "compressed")
        line, hit = cb.read(0x4000, mem)
        self.assertTrue(hit)
        self.assertEqual(line, [0] * 16)
        self.assertNotIn(0x4000, mem)
        const = [0x5A5A5A5A] * 16
        self.assertEqual(cb.write(0x4040, const, (1 << 64) - 1, mem),
                         "compressed")
        # same-value partial write keeps compressed
        self.assertEqual(cb.write(0x4040, [0x5A5A5A5A] + [0] * 15, 0xF, mem),
                         "compressed")
        # divergent partial write expands full merged line
        self.assertEqual(cb.write(0x4040, [0x12345678] + [0] * 15, 0xF, mem),
                         "expanded")
        self.assertEqual(mem[0x4040][0], 0x12345678)
        self.assertEqual(mem[0x4040][1], 0x5A5A5A5A)
        self.assertIsNone(cb._find(0x4040))
        # bounded table LRU + drain
        mem.clear()
        cb = CompressedBacking()
        for i in range(8):
            addr = 0x6000 + i * 0x40
            v = [0] * 16 if i % 2 == 0 else [0x1000 + i] * 16
            self.assertEqual(cb.write(addr, v, (1 << 64) - 1, mem),
                             "compressed")
        self.assertEqual(len(cb.tbl), 8)
        cb.read(0x6000, mem)  # refresh entry 0
        cb.write(0x6800, [0x77777777] * 16, (1 << 64) - 1, mem)
        self.assertEqual(len(cb.tbl), 8)
        self.assertIsNotNone(cb._find(0x6800))
        self.assertIsNone(cb._find(0x6040))  # oldest victim 1 expanded
        self.assertEqual(mem[0x6040], [0x1001] * 16)
        self.assertEqual(cb.drain(mem), 8)
        self.assertEqual(len(cb.tbl), 0)

    def test_window_capability_fields_and_source_defaults(self):
        # Keep the host window layout documented with the RTL increment.
        self.assertIn("val L2X_CAP = 0x2420", HOST_SRC)
        self.assertIn("val L2X_COMP_BACKING_REQS = 0x247c", HOST_SRC)
        # 64 B default geometry and external beat width remain unchanged.
        self.assertIn("l2LineBytes: Int = 64", CFG_SRC)
        self.assertIn("val lineBytes = c.l2LineBytes", L2_SRC)
        self.assertIn("val beats = lineBytes / extLineBytes", L2_SRC)


if __name__ == "__main__":
    unittest.main()
