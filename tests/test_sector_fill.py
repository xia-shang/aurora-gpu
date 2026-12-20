"""Python reference model for the G3.5d bounded sector-fill contract.

The model mirrors the L1D/L2 policy: 64-byte lines, two 32-byte sectors,
per-sector valid/dirty/compression tags, request/response sector masks, MSHR
mask merging, partial fills/upgrades, dirty-sector writeback, write/atomic
miss cleanup, invalid-sector ECC masking, and bounded scrub writeback masks.
It also checks the opt-in configuration/default contract.
"""

import pathlib
import random
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SECTOR_WORDS = 8
LINE_WORDS = 16


class SectorCache:
    """Bounded two-sector line model. `backing` is keyed by line address."""

    def __init__(self):
        self.lines = {}   # base -> dict(tag, valid, dirty, data, comp)
        self.backing = {} # base -> list[16] words
        self.counters = {
            "sector_reads": 0, "sector_hits": 0, "sector_misses": 0,
            "fill_reqs": 0, "fill_sectors": 0, "installs": 0,
            "partial_installs": 0, "upgrades": 0, "mask_merges": 0,
            "sector_writebacks": 0, "scrub_writes": 0,
        }
        self.pending = {}  # base -> mshr dict(mask, way, line)

    def backing_line(self, base):
        return self.backing.setdefault(base, [0] * LINE_WORDS)

    def sector_mask(self, s):
        return 1 << s

    def _line_valid_mask(self, line):
        return line["valid"] if line else 0

    def _line_data(self, line):
        return line["data"] if line else [0] * LINE_WORDS

    def _merge_sectors(self, old_line, new_line, mask):
        out = list(old_line)
        for s in range(2):
            if mask & (1 << s):
                out[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS] = \
                    new_line[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS]
        return out

    def _classify(self, words):
        sec = words[:SECTOR_WORDS]
        if all(w == 0 for w in sec):
            return "zero"
        if all(w == sec[0] for w in sec):
            return "const"
        return "raw"

    def fill(self, base, mask, backing_line):
        """Return an MSHR fill result; mask may be widened before issue."""
        m = self.pending.get(base)
        if m is None:
            line = self.lines.get(base)
            present = self._line_valid_mask(line)
            miss = mask & ~present
            if miss == 0:
                return None
            m = {"mask": miss, "line": self._line_data(line),
                 "upgrade": bool(line and present)}
            self.pending[base] = m
            self.counters["fill_reqs"] += 1
            self.counters["fill_sectors"] += bin(miss).count("1")
        else:
            add = mask & ~(self._line_valid_mask(self.lines.get(base)) | m["mask"])
            if add:
                m["mask"] |= add
                self.counters["mask_merges"] += 1
        return m

    def complete_fill(self, base, backing_line):
        m = self.pending.pop(base)
        line = self.lines.get(base)
        old = self._line_data(line)
        merged = self._merge_sectors(m["line"], backing_line, m["mask"])
        old_valid = self._line_valid_mask(line)
        old_dirty = line["dirty"] if line else 0
        old_comp = list(line["comp"]) if line else ["raw", "raw"]
        new_comp = list(old_comp)
        for s in range(2):
            if m["mask"] & (1 << s):
                new_comp[s] = self._classify(
                    merged[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS])
        self.lines[base] = {
            "valid": old_valid | m["mask"],
            "dirty": old_dirty & ~m["mask"],
            "data": merged,
            "comp": new_comp,
        }
        self.counters["installs"] += bin(m["mask"]).count("1")
        if m["mask"] != 3:
            self.counters["partial_installs"] += 1
        if old_valid:
            self.counters["upgrades"] += 1
        return merged

    def read(self, base, word, mask, request_mask=None):
        """Full-line read; returns (mask, words or None on uncorrectable)."""
        req = request_mask if request_mask is not None else mask
        self.counters["sector_reads"] += bin(req).count("1")
        line = self.lines.get(base)
        present = self._line_valid_mask(line) & req
        self.counters["sector_hits"] += bin(present).count("1")
        self.counters["sector_misses"] += bin(req & ~present).count("1")
        if line and (line["valid"] & req) == req:
            return req, self._line_data(line)
        return None, None

    def write(self, base, word, value, mask, strb_full_sector=False):
        """Cache-side write path. Returns 'hit', 'miss' or 'cleanup-hit'."""
        line = self.lines.get(base)
        if line and (line["valid"] & mask) == mask:
            line["data"][word] = value
            s = (word // SECTOR_WORDS)
            sec = line["data"][s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS]
            tag = self._classify(sec)
            if line["comp"][s] != "raw" and tag != "raw":
                line["comp"][s] = tag
            else:
                line["comp"][s] = "raw"
            line["dirty"] |= mask
            return "hit"
        # write-through miss: if touched cached dirty sectors, clean first
        if line and (line["dirty"] & mask):
            self.writeback_sectors(base, line["dirty"])
            self.lines.pop(base, None)
        backing = self.backing_line(base)
        backing[word] = value
        if line:
            line["valid"] &= ~mask
            line["dirty"] &= ~mask
        return "miss"

    def atomic(self, base, word, delta, mask):
        """Uncached RMW: clean a matching dirty line, invalidate on hit/cleanup."""
        line = self.lines.get(base)
        if line and ((line["valid"] & mask) or line["dirty"]):
            self.writeback_sectors(base, line["dirty"])
            self.lines.pop(base, None)
        backing = self.backing_line(base)
        old = backing[word]
        backing[word] = (old + delta) & 0xffffffff
        return old

    def writeback_sectors(self, base, mask):
        line = self.lines.get(base)
        if not line:
            return 0
        dirty = line["dirty"] & mask
        if not dirty:
            return 0
        backing = self.backing_line(base)
        for s in range(2):
            if dirty & (1 << s):
                # compressed sectors expand into the backing line
                if line["comp"][s] == "zero":
                    backing[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS] = \
                        [0] * SECTOR_WORDS
                data = line["data"][s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS]
                backing[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS] = list(data)
        line["dirty"] &= ~mask
        self.counters["sector_writebacks"] += bin(dirty).count("1")
        return bin(dirty).count("1")

    def flush_all(self):
        for base in list(self.lines):
            self.writeback_sectors(base, self.lines[base]["dirty"])

    def invalidate(self, base):
        self.lines.pop(base, None)

    def scrub_read(self, base, mask, corrected_data):
        """Corrected read schedules a bounded writeback of valid sectors."""
        line = self.lines.get(base)
        if line is None:
            return 0
        wmask = line["valid"] & mask
        backing = self.backing_line(base)
        for s in range(2):
            if wmask & (1 << s):
                sec = corrected_data[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS]
                backing[s * SECTOR_WORDS:(s + 1) * SECTOR_WORDS] = list(sec)
        self.counters["scrub_writes"] += bin(wmask).count("1")
        return bin(wmask).count("1")

    def decode_sectors(self, base, mask):
        """Valid-sector ECC decode: invalid/unrequested sectors are skipped."""
        line = self.lines.get(base)
        if not line:
            return 0
        decoded = line["valid"] & mask
        return decoded


class TestSectorFillModel(unittest.TestCase):
    def test_partial_fill_upgrade_and_preserved_dirty(self):
        c = SectorCache()
        base = 0x400
        line = [0x1000 + i for i in range(16)]
        c.backing[base] = list(line)
        self.assertIsNone(c.read(base, 0, 1)[1])
        m = c.fill(base, 1, line)
        self.assertEqual(m["mask"], 1)
        merged = c.complete_fill(base, line)
        self.assertEqual(merged[0], 0x1000)
        self.assertEqual(c.lines[base]["valid"], 1)
        # hit in sector 0 needs no fill
        mask, data = c.read(base, 1, 1)
        self.assertEqual((mask, data[1]), (1, 0x1001))
        # dirty sector 0, then upgrade sector 1 in place
        self.assertEqual(c.write(base, 0, 0xdeadbeef, 1), "hit")
        self.assertEqual(c.lines[base]["dirty"], 1)
        m = c.fill(base, 2, line)
        self.assertEqual((m["mask"], m["upgrade"]), (2, True))
        c.complete_fill(base, line)
        self.assertEqual(c.lines[base]["valid"], 3)
        self.assertEqual(c.lines[base]["dirty"], 1)
        self.assertEqual(c.lines[base]["data"][0], 0xdeadbeef)
        c.flush_all()
        self.assertEqual(c.backing[base][0], 0xdeadbeef)
        self.assertEqual(c.backing[base][8], 0x1008)
        self.assertEqual(c.counters["sector_writebacks"], 1)

    def test_same_line_different_sector_merge_one_fill(self):
        c = SectorCache()
        base = 0x800
        line = [0x2000 + i for i in range(16)]
        c.backing[base] = list(line)
        m1 = c.fill(base, 1, line)
        m2 = c.fill(base, 2, line)
        self.assertIs(m1, m2)
        self.assertEqual(m2["mask"], 3)
        self.assertEqual(c.counters["fill_reqs"], 1)
        self.assertEqual(c.counters["mask_merges"], 1)
        c.complete_fill(base, line)
        self.assertEqual(c.lines[base]["valid"], 3)
        self.assertEqual(c.counters["installs"], 2)

    def test_write_miss_cleanup_and_atomic_dirty_preservation(self):
        c = SectorCache()
        base = 0x1c00
        line = [0x7000 + i for i in range(16)]
        c.backing[base] = list(line)
        c.fill(base, 1, line)
        c.complete_fill(base, line)
        self.assertEqual(c.write(base, 0, 0x11111111, 1), "hit")
        # write miss touches sector 0+1: clean dirty sector then write-through
        self.assertEqual(c.write(base, 0, 0x111111aa, 3), "miss")
        # sector 0's dirty bytes survived the cleanup before the patch
        self.assertEqual(c.backing[base][0], 0x111111aa)
        self.assertEqual(c.backing[base][1], 0x7001)
        self.assertEqual(c.lines.get(base), None)

        base2 = 0x2000
        line2 = [0x8000 + i for i in range(16)]
        c.backing[base2] = list(line2)
        c.fill(base2, 1, line2)
        c.complete_fill(base2, line2)
        c.write(base2, 0, 0x33333333, 1)
        # atomic targeting invalid sector 1 must clean dirty sector 0 first
        self.assertEqual(c.atomic(base2, 8, 7, 2), 0x8008)
        self.assertEqual(c.backing[base2][0], 0x33333333)
        self.assertEqual(c.backing[base2][8], 0x800f)

    def test_compression_ecc_flush_and_scrub_masks(self):
        c = SectorCache()
        base = 0x2400
        zero = [0] * 16
        c.backing[base] = list(zero)
        c.fill(base, 1, zero)
        c.complete_fill(base, zero)
        self.assertEqual(c.lines[base]["comp"], ["zero", "raw"])
        c.fill(base, 2, zero)
        c.complete_fill(base, zero)
        self.assertEqual(c.lines[base]["comp"], ["zero", "zero"])
        # ECC decode of only valid sectors: corrupt invalid sector is skipped
        self.assertEqual(c.decode_sectors(base, 1), 1)
        self.assertEqual(c.decode_sectors(base, 2), 2)
        # partial scrub writes back only valid sector 0, preserving backing 1
        before_sec1 = list(c.backing[base][8:16])
        c.scrub_read(base, 1, [0x12345678] + [0] * 15)
        self.assertEqual(c.backing[base][0], 0x12345678)
        self.assertEqual(c.backing[base][8:16], before_sec1)
        self.assertEqual(c.counters["scrub_writes"], 1)
        # partial write decompresses only its sector
        self.assertEqual(c.write(base, 0, 0x12345678, 1), "hit")
        self.assertEqual(c.lines[base]["comp"][0], "raw")
        self.assertEqual(c.lines[base]["comp"][1], "zero")
        c.flush_all()
        self.assertEqual(c.backing[base][0], 0x12345678)
        self.assertEqual(c.backing[base][8], 0)

    def test_seeded_random_partial_mix_matches_reference(self):
        rng = random.Random(0x5EC7)
        for trial in range(20):
            c = SectorCache()
            bases = [0x3400 + 64 * i for i in range(4)]
            model = {}
            for b in bases:
                line = [0x10000 + trial * 0x1000 + (b - 0x3400) + i
                        for i in range(16)]
                c.backing[b] = list(line)
                model[b] = list(line)
            valid = {b: 0 for b in bases}
            dirty = {b: 0 for b in bases}
            for _ in range(60):
                b = rng.choice(bases)
                s = rng.randrange(2)
                w = rng.randrange(8)
                word = s * SECTOR_WORDS + w
                mask = 1 << s
                op = rng.randrange(3)
                if op == 0:
                    _, data = c.read(b, word, mask)
                    if not (valid[b] & mask):
                        m = c.fill(b, mask, list(model[b]))
                        self.assertIsNotNone(m)
                        c.complete_fill(b, list(model[b]))
                        valid[b] |= mask
                        dirty[b] &= ~mask
                    _, data = c.read(b, word, mask)
                    self.assertEqual(data[word], model[b][word])
                elif op == 1:
                    val = rng.randrange(1 << 31)
                    st = c.write(b, word, val, mask)
                    if st == "hit":
                        model[b][word] = val
                        dirty[b] |= mask
                    else:
                        model[b][word] = val
                        valid[b] &= ~mask
                        dirty[b] &= ~mask
                else:
                    old = model[b][word]
                    got = c.atomic(b, word, 3, mask)
                    self.assertEqual(got, old)
                    model[b][word] = (old + 3) & 0xffffffff
                    if (valid[b] & mask) or dirty[b]:
                        valid[b] = 0
                        dirty[b] = 0
            c.flush_all()
            for b in bases:
                for s in range(2):
                    if dirty[b] & (1 << s):
                        for w in range(8):
                            self.assertEqual(c.backing[b][s * 8 + w],
                                             model[b][s * 8 + w])

    def test_opt_in_config_and_host_window_sources(self):
        config = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()
        self.assertIn("sectorFill: Boolean = false", config)
        simconf = (ROOT / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
        self.assertIn('AURORA_SECTOR_FILL', simconf)
        host = (ROOT / "hw/src/main/scala/aurora/Host.scala").read_text()
        for name in ("SECTOR_BASE", "SECTOR_CFG", "SECTOR_L1_FILLS",
                     "SECTOR_L2_INSTALLS", "SECTOR_L2_MASK_MERGES",
                     "SECTOR_END"):
            self.assertRegex(host, rf"val {name} = 0x[0-9a-fA-F]+")
        mem = (ROOT / "hw/src/main/scala/aurora/Memory.scala").read_text()
        self.assertIn("sectorMask", mem)
        l2 = (ROOT / "hw/src/main/scala/aurora/L2.scala").read_text()
        self.assertIn("validCompVec", l2)
        self.assertIn("compWriteMask", l2)


if __name__ == "__main__":
    unittest.main()
