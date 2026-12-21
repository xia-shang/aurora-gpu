"""Independent reference model for the G4.2g.4 opt-in 128 B L1D line mode.

The model mirrors the bounded RTL contract without sharing its implementation:
two-way set-associative 32 KiB L1D with 128 B lines (four 32 B sectors), four
MSHRs, two ordered 64 B fill beats over the unchanged 512-bit L1/L2 ABI,
write-through / no-write-allocate policy, per-sector valid/poison state,
same-line MSHR merge/upgrade, hit-under-miss, request/reply queues and
flush/invalidate poisoning. It also pins the default 64 B profile, the
opt-in build/env contract and the loud unsupported-combination rejections.
"""

from __future__ import annotations

import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CFG_SRC = (ROOT / "hw/src/main/scala/aurora/Config.scala").read_text()
SIM_SRC = (ROOT / "hw/src/main/scala/aurora/SimConfig.scala").read_text()
MEM_SRC = (ROOT / "hw/src/main/scala/aurora/Memory.scala").read_text()
L1GEN_SRC = (ROOT / "hw/src/main/scala/aurora/L1Gen.scala").read_text()
BUILD_SRC = (ROOT / "scripts/build_sim.sh").read_text()
HOST_SRC = (ROOT / "hw/src/main/scala/aurora/Host.scala").read_text()

MASK32 = 0xFFFFFFFF
LINE_BYTES = 128
BEAT_BYTES = 64
SECTOR_BYTES = 32
SECTORS = 4
WORDS = 32
WAYS = 2
SETS = (32 * 1024) // (LINE_BYTES * WAYS)
MSHRS = 4
REQ_DEPTH = 4
REPLY_DEPTH = 8
OP_DEPTH = 4


def line_base(addr: int) -> int:
    return addr & ~(LINE_BYTES - 1)


def beat_base(addr: int) -> int:
    return addr & ~(BEAT_BYTES - 1)


def sector_of(addr: int) -> int:
    return (addr >> 5) & 3


def beat_of(addr: int) -> int:
    return (addr >> 6) & 1


def sector_mask_of_sectors(*sectors: int) -> int:
    out = 0
    for s in sectors:
        out |= 1 << s
    return out


class Line:
    def __init__(self, tag: int):
        self.tag = tag
        self.valid = 0
        # Write-through / no-write-allocate: L1 lines are always clean. The
        # explicit field keeps the model's clean invariant testable.
        self.dirty = 0
        self.data = [0] * WORDS

    def word(self, addr: int) -> int:
        return self.data[(addr & (LINE_BYTES - 1)) // 4]


class Mshr:
    def __init__(self, line_addr: int, set_idx: int, way: int, tag: int,
                 desired: int):
        self.line_addr = line_addr
        self.set_idx = set_idx
        self.way = way
        self.tag = tag
        self.desired = desired       # union of requested line sectors
        self.issued = 0              # line sectors covered by enqueued beats
        self.received = 0            # line sectors returned by the responder
        self.poison = 0              # sectors a later write/flush invalidated
        self.data = [0] * WORDS
        self.poisoned_flag = False   # any write/flush poison observed

    def fetch_desired(self, sector_fill: bool) -> int:
        return self.desired if sector_fill else 0xF


class L1D128Model:
    """Cycle-order bounded model with explicit queue/MSHR/memory operations."""

    def __init__(self, sector_fill: bool = False, resp_mask_loss: bool = False):
        self.sector_fill = sector_fill
        self.resp_mask_loss = resp_mask_loss
        self.lines: list[list[Line | None]] = [[None] * WAYS
                                               for _ in range(SETS)]
        self.mshrs: list[Mshr | None] = [None] * MSHRS
        self.req_q: list[dict] = []
        self.reply_q: list[dict] = []
        self.op_q: list[dict] = []
        self.mem_busy: dict | None = None
        # Backing store: 64-byte external beat base -> 16 little-endian words.
        self.backing: dict[int, list[int]] = {}
        self.ext_log: list[dict] = []
        self.counters = {
            "read_reqs": 0, "read_hits": 0, "read_misses": 0,
            "write_reqs": 0, "write_hits": 0, "atomic_reqs": 0,
            "mem_reqs": 0, "mem_bytes": 0,
            "sector_reads": 0, "sector_hits": 0, "sector_misses": 0,
            "evictions": 0, "mshr_allocs": 0, "mshr_merges": 0,
            "mshr_full": 0, "hit_under_miss": 0,
            "sector_fill_reqs": 0, "sector_fill_requested": 0,
            "sector_installs": 0, "sector_partial_fills": 0,
            "writebacks": 0, "flushes": 0, "backpressure": 0,
        }
        self.next_req_id = 1
        self.flush_epoch = 0
        self.logs: list[dict] = []

    # ------------------------------------------------------------- backing
    def backing_line(self, addr: int) -> list[int]:
        base = beat_base(addr)
        return self.backing.setdefault(base, [0] * 16)

    def backing_word(self, addr: int) -> int:
        return self.backing_line(addr)[(addr & 63) // 4]

    def set_backing_word(self, addr: int, value: int) -> None:
        self.backing_line(addr)[(addr & 63) // 4] = value & MASK32

    def init_line128(self, addr: int, lo_seed: int, hi_seed: int) -> None:
        base = line_base(addr)
        self.backing[base] = [(lo_seed + i) & MASK32 for i in range(16)]
        self.backing[base + 64] = [(hi_seed + i) & MASK32
                                   for i in range(16)]

    def write_backing(self, addr: int, data: list[int], strb: int) -> None:
        """Apply a relative-to-addr 64-byte byte-strobed line beat."""
        for i in range(64):
            if not ((strb >> i) & 1):
                continue
            a = addr + i
            words = self.backing_line(a)
            lane = i // 4
            src = data[lane] if lane < len(data) else 0
            shift = 8 * (i & 3)
            off = (a & 63) // 4
            words[off] = ((words[off] & ~(0xFF << shift)) |
                          (src & (0xFF << shift))) & MASK32

    # --------------------------------------------------------------- queues
    def submit(self, req: dict) -> bool:
        if len(self.req_q) >= REQ_DEPTH:
            self.counters["backpressure"] += 1
            return False
        req = dict(req)
        req["id"] = self.next_req_id
        self.next_req_id += 1
        req.setdefault("line", False)
        req.setdefault("write", False)
        req.setdefault("atomic", False)
        req.setdefault("data", 0)
        req.setdefault("strb", 0xF)
        req.setdefault("line_data", [0] * 16)
        req.setdefault("line_strb", (1 << 64) - 1)
        self.req_q.append(req)
        self.counters["read_reqs" if self._is_read(req) else
                      ("atomic_reqs" if req["atomic"] else "write_reqs")] += 1
        return True

    @staticmethod
    def _is_read(req: dict) -> bool:
        return not req["write"] and not req["atomic"]

    def _req_sector_mask(self, req: dict) -> int:
        if req["line"]:
            return sector_mask_of_sectors(2, 3) if beat_of(req["addr"]) \
                else sector_mask_of_sectors(0, 1)
        return 1 << sector_of(req["addr"])

    def _touch_mask(self, req: dict) -> int:
        if req["line"]:
            local = 0
            for sec in range(2):
                bits = (req["line_strb"] >> (sec * SECTOR_BYTES)) & \
                    ((1 << SECTOR_BYTES) - 1)
                if bits:
                    local |= 1 << sec
            return local << (2 if beat_of(req["addr"]) else 0)
        if req["atomic"]:
            mask = 1 << sector_of(req["addr"])
            if req.get("atomic_size", 2) == 3:
                mask |= 1 << sector_of(req["addr"] + 7)
            return mask
        return 1 << sector_of(req["addr"])

    # ------------------------------------------------------------- lookup
    def _set_of(self, line_addr: int) -> int:
        return (line_addr >> 7) % SETS

    def _tag_of(self, line_addr: int) -> int:
        return line_addr >> 7

    def _lookup(self, addr: int):
        base = line_base(addr)
        set_idx = self._set_of(base)
        tag = self._tag_of(base)
        for way, line in enumerate(self.lines[set_idx]):
            if line is not None and line.tag == tag:
                return set_idx, way, line
        return set_idx, None, None

    def _way_reserved(self, set_idx: int, way: int) -> bool:
        return any(m is not None and m.set_idx == set_idx and m.way == way
                   for m in self.mshrs)

    def _pick_victim(self, set_idx: int) -> int | None:
        free = [way for way in range(WAYS)
                if not self._way_reserved(set_idx, way)]
        if not free:
            return None
        # Prefer an empty/invalid way before evicting a valid line.
        for way in free:
            line = self.lines[set_idx][way]
            if line is None or line.valid == 0:
                return way
        return free[0]

    def _mshr_for_line(self, line_addr: int) -> tuple[int, Mshr] | None:
        for idx, m in enumerate(self.mshrs):
            if m is not None and m.line_addr == line_addr:
                return idx, m
        return None

    def _find_merge(self, line_addr: int, req_mask: int):
        for idx, m in enumerate(self.mshrs):
            if m is not None and m.line_addr == line_addr:
                if (m.poison & req_mask) == 0:
                    return idx, m
        return None

    # --------------------------------------------------------- beat issue
    def _pending_beat(self):
        for idx, m in enumerate(self.mshrs):
            if m is None:
                continue
            desired = m.fetch_desired(self.sector_fill)
            unissued = desired & ~m.issued & ~m.received
            if unissued:
                if unissued & 0x3:
                    beat, beat_mask = 0, 0x3
                else:
                    beat, beat_mask = 1, 0xC
                return idx, m, beat, unissued & beat_mask
        return None

    def _enqueue_beat(self, idx: int, m: Mshr, beat: int,
                      mask: int) -> None:
        if len(self.op_q) >= OP_DEPTH:
            self.counters["backpressure"] += 1
            return
        self.op_q.append({
            "kind": "fill", "addr": m.line_addr + (64 if beat else 0),
            "mshr": idx, "line_mask": mask, "beat": beat,
        })
        m.issued |= mask

    def _follow_step(self) -> bool:
        pending = self._pending_beat()
        if pending is None or len(self.op_q) >= OP_DEPTH:
            return False
        idx, m, beat, mask = pending
        self._enqueue_beat(idx, m, beat, mask)
        return True

    # ---------------------------------------------------------- worker
    def _worker_step(self) -> bool:
        if not self.req_q or self._pending_beat() is not None:
            return False
        if len(self.reply_q) >= REPLY_DEPTH:
            return False
        req = self.req_q[0]
        req_mask = self._req_sector_mask(req)
        line_addr = line_base(req["addr"])
        set_idx, way, line = self._lookup(req["addr"])
        hit = (line is not None and (line.valid & req_mask) == req_mask)
        if self._is_read(req):
            self.counters["sector_reads"] += bin(req_mask).count("1")
            if hit:
                self.counters["read_hits"] += 1
                self.counters["sector_hits"] += bin(req_mask).count("1")
                if any(m is not None for m in self.mshrs):
                    self.counters["hit_under_miss"] += 1
                if req["line"]:
                    data = self.beat_words(line, req["addr"])
                else:
                    data = line.word(req["addr"])
                self.reply_q.append({
                    "id": req["id"], "ready": True, "req": req,
                    "data": data, "line": req["line"],
                    "line_data": list(line.data),
                })
                self.req_q.pop(0)
                return True
            self.counters["read_misses"] += 1
            self.counters["sector_misses"] += bin(req_mask).count("1")
            merge = self._find_merge(line_addr, req_mask)
            if merge is not None:
                idx, m = merge
                self.counters["mshr_merges"] += 1
                m.desired |= req_mask
                target = idx
            else:
                if not any(m is None for m in self.mshrs):
                    self.counters["mshr_full"] += 1
                    return False
                if len(self.op_q) >= OP_DEPTH:
                    self.counters["backpressure"] += 1
                    return False
                same = line is not None and line.valid != 0
                target_way = way if same else self._pick_victim(set_idx)
                if target_way is None:
                    self.counters["mshr_full"] += 1
                    return False
                if not same:
                    victim = self.lines[set_idx][target_way]
                    if victim is not None and victim.valid:
                        self.counters["evictions"] += 1
                        # Write-through: victim is clean; no writeback.
                        assert victim.dirty == 0
                        self.counters["writebacks"] += 0
                    self.lines[set_idx][target_way] = Line(self._tag_of(line_addr))
                else:
                    line.tag = self._tag_of(line_addr)
                idx = self.mshrs.index(None)
                target = idx
                desired = req_mask if self.sector_fill else 0xF
                m = Mshr(line_addr, set_idx, target_way,
                         self._tag_of(line_addr), desired)
                self.mshrs[idx] = m
                self.counters["mshr_allocs"] += 1
                # Beat 0 is enqueued immediately by the allocation worker.
                init_beat = 0 if (desired & 0x3) else 1
                init_mask = desired & (0x3 if init_beat == 0 else 0xC)
                self._enqueue_beat(idx, m, init_beat, init_mask)
            self.reply_q.append({
                "id": req["id"], "ready": False, "req": req,
                "line": req["line"], "mshr": target,
                "sector_mask": req_mask,
            })
            self.req_q.pop(0)
            return True
        # Write-through store or uncached atomic: invalidate/poison touched
        # sectors, then enqueue the ordered external operation.
        if len(self.op_q) >= OP_DEPTH:
            self.counters["backpressure"] += 1
            return False
        touch = self._touch_mask(req)
        if line is not None:
            if self._is_read(req) is False and not req["atomic"] and hit:
                self.counters["write_hits"] += 1
            line.valid &= ~touch
        for m in self.mshrs:
            if m is not None and m.line_addr == line_addr:
                m.poisoned_flag = True
                m.poison |= touch
        if req["atomic"]:
            self.op_q.append({"kind": "atomic", "req": req, "addr": req["addr"],
                              "tag": req["id"]})
        else:
            self.op_q.append({"kind": "write", "req": req, "addr": req["addr"],
                              "tag": req["id"]})
        self.reply_q.append({"id": req["id"], "ready": False, "req": req,
                             "line": req["line"], "op_tag": req["id"],
                             "wait_op": True})
        self.req_q.pop(0)
        return True

    def beat_words(self, line: Line, addr: int) -> list[int]:
        off = 16 if beat_of(addr) else 0
        return list(line.data[off:off + 16])

    # --------------------------------------------------------- memory
    def _mem_fire(self) -> bool:
        if self.mem_busy is not None or not self.op_q:
            return False
        op = self.op_q.pop(0)
        if op["kind"] == "fill":
            idx = op["mshr"]
            m = self.mshrs[idx]
            assert m is not None
            desired = m.fetch_desired(self.sector_fill)
            beat_mask = 0x3 if op["beat"] == 0 else 0xC
            fresh = desired & beat_mask & ~m.issued & ~m.received
            # The op's mask was already marked issued on enqueue; any late
            # merge into the same beat widens the shared external request.
            send = op["line_mask"] | fresh
            m.issued |= fresh
            op = dict(op)
            op["send_line_mask"] = send
            local = (send >> (2 if op["beat"] else 0)) & 0x3
            mask_field = local if self.sector_fill else 0x3
            self.ext_log.append({
                "kind": "fill", "addr": op["addr"], "mask": mask_field,
                "line_mask": send, "beat": op["beat"],
            })
            self.counters["mem_reqs"] += 1
            self.counters["mem_bytes"] += 64
            if self.sector_fill:
                self.counters["sector_fill_reqs"] += 1
                self.counters["sector_fill_requested"] += bin(send).count("1")
                if (send & beat_mask) != beat_mask:
                    self.counters["sector_partial_fills"] += 1
        else:
            self.ext_log.append({"kind": op["kind"], "addr": op["addr"]})
            self.counters["mem_reqs"] += 1
            if op["kind"] == "write":
                req = op["req"]
                strb = req["line_strb"] if req["line"] else req["strb"]
                data = req["line_data"] if req["line"] else [req["data"]]
                self.write_backing(op["addr"], data, strb)
                self.counters["mem_bytes"] += bin(strb).count("1")
            else:
                self.counters["mem_bytes"] += 4
        self.mem_busy = op
        return True

    def _mem_complete(self) -> bool:
        op = self.mem_busy
        if op is None:
            return False
        self.mem_busy = None
        if op["kind"] == "fill":
            idx = op["mshr"]
            m = self.mshrs[idx]
            if m is None:
                return True
            beat = op["beat"]
            if self.sector_fill:
                if self.resp_mask_loss:
                    # Bounded partial responder intentionally authorizes only
                    # one local sector at a time to exercise follow-up replay.
                    returned_local = 1 if ((op["line_mask"] >> (2 * beat)) & 1) else 2
                else:
                    returned_local = (op["line_mask"] >> (2 * beat)) & 0x3
            else:
                returned_local = 0x3
            returned_line = returned_local << (2 if beat else 0)
            resp_mask = returned_line & op["send_line_mask"]
            beat_words = list(self.backing_line(op["addr"]))
            off = 16 if beat else 0
            for s in range(SECTORS):
                if resp_mask & (1 << s):
                    local_sec = s - off // 8
                    m.data[8 * s:8 * s + 8] = \
                        beat_words[8 * local_sec:8 * local_sec + 8]
            m.received |= resp_mask
            install = resp_mask & ~m.poison
            received = m.received
            if install:
                set_idx, way, line = self._lookup(m.line_addr)
                if line is None or line.tag != m.tag:
                    # Should already be reserved; be robust to external edits.
                    line = Line(m.tag)
                    self.lines[set_idx][way] = line
                for s in range(SECTORS):
                    if install & (1 << s):
                        line.data[8 * s:8 * s + 8] = \
                            m.data[8 * s:8 * s + 8]
                line.valid |= install
                self.counters["sector_installs"] += bin(install).count("1")
            for reply in self.reply_q:
                if not reply["ready"] and reply.get("mshr") == idx and \
                        (reply["sector_mask"] & ~received) == 0:
                    reply["ready"] = True
                    reply["line_data"] = list(m.data)
                    req = reply["req"]
                    if req["line"]:
                        off = 16 if beat_of(req["addr"]) else 0
                        reply["data"] = list(m.data[off:off + 16])
                    else:
                        reply["data"] = m.data[(req["addr"] & 127) // 4]
            m.issued &= ~op["send_line_mask"]
            desired = m.fetch_desired(self.sector_fill)
            remaining = desired & ~received
            if remaining == 0:
                self.mshrs[idx] = None
        elif op["kind"] == "write":
            for reply in self.reply_q:
                if not reply["ready"] and reply.get("wait_op") and \
                        reply.get("op_tag") == op["tag"]:
                    reply["ready"] = True
                    reply["data"] = 0
        else:
            req = op["req"]
            old = self.backing_word(req["addr"])
            operand = req.get("atomic_data", 0)
            new = (old + operand) & MASK32 if req.get("atomic_op", 0) == 0 \
                else old
            if req.get("atomic_size", 2) == 3:
                self.set_backing_word(req["addr"], new)
                self.set_backing_word(req["addr"] + 4, 0)
            else:
                self.set_backing_word(req["addr"], new)
            for reply in self.reply_q:
                if not reply["ready"] and reply.get("wait_op") and \
                        reply.get("op_tag") == op["tag"]:
                    reply["ready"] = True
                    reply["data"] = old
        return True

    # ---------------------------------------------------------- stepping
    def pump(self, complete_mem: bool = True, limit: int = 2000) -> int:
        steps = 0
        for _ in range(limit):
            progress = False
            if self._pending_beat() is not None:
                if self._follow_step():
                    progress = True
                elif self.mem_busy is None and self._mem_fire():
                    progress = True
                elif self.mem_busy is not None and complete_mem and \
                        self._mem_complete():
                    progress = True
                if not progress:
                    break
                steps += 1
                continue
            if self._worker_step():
                progress = True
            if self.mem_busy is not None and complete_mem:
                if self._mem_complete():
                    progress = True
            if self.mem_busy is None and self._mem_fire():
                progress = True
            if self.mem_busy is not None and complete_mem and \
                    self._mem_complete():
                progress = True
            if not progress:
                break
            steps += 1
        return steps

    def take_response(self, req_id: int):
        for i, reply in enumerate(self.reply_q):
            if reply["id"] == req_id:
                if not reply["ready"]:
                    return None
                return self.reply_q.pop(i)
        return None

    def run_request(self, **req):
        assert self.submit(req), "request queue unexpectedly full"
        rid = self.next_req_id - 1
        self.pump(complete_mem=True)
        out = self.take_response(rid)
        assert out is not None, "request did not complete"
        return out

    def read_word(self, addr: int) -> int:
        return self.run_request(addr=addr)["data"]

    def read_line(self, addr: int) -> list[int]:
        out = self.run_request(addr=addr, line=True)
        assert out["line"]
        return out["data"]

    def write_word(self, addr: int, value: int, strb: int = 0xF) -> None:
        self.run_request(addr=addr, write=True, data=value, strb=strb)

    def write_line(self, addr: int, words: list[int],
                   strb: int = (1 << 64) - 1) -> None:
        self.run_request(addr=addr, write=True, line=True,
                         line_data=list(words), line_strb=strb)

    def atomic_word(self, addr: int, operand: int,
                    size: int = 2) -> int:
        out = self.run_request(addr=addr, atomic=True, atomic_op=0,
                               atomic_size=size, atomic_data=operand)
        return out["data"]

    def flush(self) -> None:
        self.flush_epoch += 1
        self.counters["flushes"] += 1
        for set_idx in range(SETS):
            for line in self.lines[set_idx]:
                if line is not None:
                    line.valid = 0
        for m in self.mshrs:
            if m is not None:
                m.poisoned_flag = True
                m.poison = 0xF


class TestL1Line128Model(unittest.TestCase):
    def test_defaults_opt_in_config_and_rejections(self):
        self.assertRegex(CFG_SRC, r"l1LineBytes: Int = 64")
        self.assertIn('require(l1LineBytes == 64 || l1LineBytes == 128',
                      CFG_SRC)
        self.assertIn("l1Bytes must divide into l1LineBytes x l1Ways", CFG_SRC)
        self.assertIn("128 B L1D line mode requires the serial single-slice "
                      "L2 path", CFG_SRC)
        self.assertIn("128 B L1D line mode with 128 B L2 lines is unsupported "
                      "with sectorFill", CFG_SRC)
        self.assertIn("AURORA_L1_LINE", SIM_SRC)
        self.assertIn("AURORA_L1_LINE", L1GEN_SRC)
        self.assertIn("l1LineBytes: Int = 64", CFG_SRC)
        self.assertIn('L1_LINE="${AURORA_L1_LINE:-64}"', BUILD_SRC)
        self.assertIn("AURORA_L1_LINE=128 is a separate opt-in L1D profile",
                      BUILD_SRC)
        self.assertIn("AURORA_L1_LINE=128 with AURORA_L2_LINE=128 is "
                      "unsupported with AURORA_SECTOR_FILL=1", BUILD_SRC)
        # No new MMIO window is introduced: the existing L1_V2/SECTOR windows
        # report geometry/evidence and default 64 B behavior is untouched.
        self.assertNotIn("0x2940", HOST_SRC)
        self.assertNotIn("L1_LINE128", HOST_SRC)
        self.assertIn("val lineBytes = c.l1LineBytes", MEM_SRC)
        self.assertIn("val is128 = c.l1LineBytes == 128", MEM_SRC)
        self.assertIn("l2LineBytes", CFG_SRC)

    def test_full_128_fill_order_half_hit_and_line_abi(self):
        m = L1D128Model()
        base = 0x400
        m.init_line128(base, 0x1000, 0x2000)
        self.assertEqual(m.read_word(base + 4), 0x1001)
        self.assertEqual([(e["addr"], e["mask"]) for e in m.ext_log],
                         [(base, 3), (base + 64, 3)])
        self.assertEqual(m.counters["read_misses"], 1)
        self.assertEqual(m.counters["mem_reqs"], 2)
        self.assertEqual(m.counters["mem_bytes"], 128)
        _, _, ln = m._lookup(base)
        self.assertIsNotNone(ln)
        self.assertEqual(ln.valid, 0xF)
        self.assertEqual(ln.dirty, 0)
        logs = len(m.ext_log)
        self.assertEqual(m.read_word(base + 64 + 12), 0x2003)
        self.assertEqual(m.read_line(base + 64),
                         [0x2000 + i for i in range(16)])
        self.assertEqual(m.read_line(base),
                         [0x1000 + i for i in range(16)])
        self.assertEqual(len(m.ext_log), logs, "warm high/low half hits")
        self.assertEqual(m.counters["read_hits"], 3)
        self.assertEqual(m.counters["writebacks"], 0)

    def test_partial_sector_writes_and_clean_invariant(self):
        m = L1D128Model()
        base = 0x800
        m.init_line128(base, 0x3000, 0x4000)
        self.assertEqual(m.read_word(base), 0x3000)
        logs = len(m.ext_log)
        m.write_word(base + 4, 0xDEAD0001)
        self.assertEqual(m.backing_word(base + 4), 0xDEAD0001)
        self.assertEqual(m.counters["write_reqs"], 1)
        self.assertEqual(m.counters["write_hits"], 1)
        # Only sector 0 invalidated; sector 1 and both high sectors remain.
        self.assertEqual(m.read_word(base + 32 + 8), 0x300A)
        self.assertEqual(m.read_word(base + 64 + 36), 0x4009)
        self.assertEqual(len(m.ext_log), logs + 1, "only the write op added")
        # Written sector refetches (non-sector-fill fetches both beats).
        self.assertEqual(m.read_word(base + 4), 0xDEAD0001)
        self.assertEqual(len(m.ext_log), logs + 3)
        # Partial high-beat line write touches only its addressed sector.
        pat = [0xABCDEF01] + [0x55550000 + i for i in range(1, 16)]
        m.write_line(base + 64, pat, 0xF)
        self.assertEqual(m.backing_word(base + 64), 0xABCDEF01)
        logs = len(m.ext_log)
        self.assertEqual(m.read_word(base + 64 + 36), 0x4009)
        self.assertEqual(len(m.ext_log), logs, "untouched high sector hit")
        self.assertEqual(m.read_word(base + 64 + 0), 0xABCDEF01)
        self.assertEqual(len(m.ext_log), logs + 2, "touched sector refills")
        # Every line stays clean / write-through: no dirty bits or writebacks.
        for ways in m.lines:
            for ln in ways:
                if ln is not None:
                    self.assertEqual(ln.dirty, 0)
        self.assertEqual(m.counters["writebacks"], 0)

    def test_mshr_same_line_merge_and_upgrade(self):
        m = L1D128Model()
        base = 0xC00
        m.init_line128(base, 0x5000, 0x6000)
        self.assertTrue(m.submit({"addr": base}))
        self.assertTrue(m.submit({"addr": base + 64 + 36}))
        m.pump(complete_mem=False)
        # Let the first beat respond while the second is still queued.
        m.pump(complete_mem=True)
        self.assertEqual([(e["addr"], e["mask"]) for e in m.ext_log],
                         [(base, 3), (base + 64, 3)])
        r1 = m.take_response(1)
        r2 = m.take_response(2)
        self.assertEqual((r1["data"], r2["data"]), (0x5000, 0x6009))
        self.assertEqual(m.counters["mshr_allocs"], 1)
        self.assertGreaterEqual(m.counters["mshr_merges"], 1)

        # Sector-fill coexistence: request one high-beat sector only, then
        # upgrade the same line in place for the adjacent high sector.
        s = L1D128Model(sector_fill=True)
        sb = 0x1000
        s.init_line128(sb, 0xE000, 0xE100)
        self.assertEqual(s.read_word(sb + 64 + 32 + 4), 0xE109)
        self.assertEqual([(e["addr"], e["mask"]) for e in s.ext_log],
                         [(sb + 64, 2)])
        logs = len(s.ext_log)
        self.assertEqual(s.read_word(sb + 64 + 4), 0xE101)
        self.assertEqual(len(s.ext_log), logs + 1)
        self.assertEqual(s.ext_log[-1]["addr"], sb + 64)
        self.assertEqual(s.ext_log[-1]["mask"], 1)
        self.assertEqual(s.counters["evictions"], 0)
        self.assertEqual(s.read_line(sb + 64),
                         [0xE100 + i for i in range(16)])
        self.assertEqual(s.read_word(sb), 0xE000)
        self.assertEqual(s.read_word(sb + 32 + 4), 0xE009)
        self.assertEqual(s.counters["evictions"], 0)

    def test_mshr_late_merge_and_bounded_replay(self):
        # A late merge that adds another sector in the already-issued beat
        # triggers a bounded follow-up fill for that sector.
        s = L1D128Model(sector_fill=True)
        base = 0x1400
        s.init_line128(base, 0x7100, 0x7200)
        self.assertTrue(s.submit({"addr": base + 0}))     # sector 0
        s.pump(complete_mem=False)
        self.assertTrue(s.submit({"addr": base + 4}))     # sector 1 late
        s.pump(complete_mem=True)
        r0 = s.take_response(1)
        r1 = s.take_response(2)
        self.assertEqual((r0["data"], r1["data"]), (0x7100, 0x7101))
        self.assertLessEqual(len(s.ext_log), 2)
        self.assertTrue(all(e["addr"] == base for e in s.ext_log))
        # Bounded partial responder: every response authorizes one sector,
        # and the bounded follow-up eventually delivers both sectors.
        p = L1D128Model(sector_fill=True, resp_mask_loss=True)
        p.init_line128(base + 0x400, 0x8100, 0x8200)
        self.assertTrue(p.submit({"addr": base + 0x400 + 0}))
        self.assertTrue(p.submit({"addr": base + 0x400 + 4}))
        p.pump(complete_mem=False)
        p.pump(complete_mem=True, limit=50)
        rr0 = p.take_response(1)
        rr1 = p.take_response(2)
        self.assertEqual((rr0["data"], rr1["data"]), (0x8100, 0x8101))
        self.assertEqual(p.counters["mshr_allocs"], 1)
        self.assertGreaterEqual(p.counters["mshr_merges"], 1)

    def test_hit_under_miss_flush_epoch_and_write_poison(self):
        m = L1D128Model()
        hbase = 0x2000
        lbase = 0x2400
        m.init_line128(hbase, 0x9000, 0x9100)
        m.init_line128(lbase, 0x9200, 0x9300)
        self.assertEqual(m.read_word(hbase), 0x9000)
        self.assertTrue(m.submit({"addr": lbase + 4}))
        m.pump(complete_mem=False)
        self.assertTrue(m.submit({"addr": hbase + 64 + 8}))
        m.pump(complete_mem=True)
        miss = m.take_response(2)
        hit = m.take_response(3)
        self.assertEqual(hit["data"], 0x9102)
        self.assertEqual(miss["data"], 0x9201)
        self.assertGreater(m.counters["hit_under_miss"], 0)

        # Flush epoch: pre-flush fill still answers its waiter but must not
        # revalidate a line; the next access refills in the new epoch.
        f = L1D128Model()
        fbase = 0x2800
        f.init_line128(fbase, 0xA000, 0xA100)
        self.assertTrue(f.submit({"addr": fbase}))
        f.pump(complete_mem=False)
        f.flush()
        f.pump(complete_mem=True)
        pre = f.take_response(1)
        self.assertEqual(pre["data"], 0xA000)
        _, _, line = f._lookup(fbase)
        self.assertTrue(line is None or line.valid == 0)
        logs = len(f.ext_log)
        self.assertEqual(f.read_word(fbase), 0xA000)
        self.assertEqual(len(f.ext_log), logs + 2)
        self.assertEqual(f.counters["flushes"], 1)

        # Write poisoning: untouched sectors install; touched sector refetches.
        p = L1D128Model()
        pbase = 0x2C00
        p.init_line128(pbase, 0xB000, 0xB100)
        self.assertTrue(p.submit({"addr": pbase}))
        self.assertTrue(p.submit({"addr": pbase + 64}))
        p.pump(complete_mem=False)
        self.assertTrue(p.submit({"addr": pbase, "write": True,
                                   "data": 0x12345678}))
        p.pump(complete_mem=True)
        r0 = p.take_response(1)
        r2 = p.take_response(2)
        rw = p.take_response(3)
        self.assertEqual((r0["data"], r2["data"], rw["data"]),
                         (0xB000, 0xB100, 0))
        logs = len(p.ext_log)
        self.assertEqual(p.read_word(pbase + 64 + 36), 0xB109)
        self.assertEqual(len(p.ext_log), logs, "untouched high sector hit")
        self.assertEqual(p.read_word(pbase), 0x12345678)
        self.assertEqual(len(p.ext_log), logs + 2)
        self.assertEqual(p.backing_word(pbase), 0x12345678)

    def test_request_queue_backpressure_and_error_free_drain(self):
        m = L1D128Model()
        base = 0x4000
        for i in range(12):
            m.init_line128(base + i * 0x200, 0x100 * i, 0x200 * i)
        accepted = []
        for i in range(12):
            ok = m.submit({"addr": base + i * 0x200 + 4})
            if not ok:
                break
            accepted.append(m.next_req_id - 1)
        # The bounded request queue accepts at most REQ_DEPTH before the
        # worker/pump advances it.
        self.assertLessEqual(len(accepted), REQ_DEPTH)
        self.assertGreaterEqual(m.counters["backpressure"], 1)
        # Once drained, the queue accepts the remaining requests and all
        # replies come back in order with exact data.
        m.pump(complete_mem=True)
        ids = []
        for rid in accepted:
            out = m.take_response(rid)
            self.assertIsNotNone(out)
            ids.append(rid)
        for i in range(len(accepted), 12):
            out = m.run_request(addr=base + i * 0x200 + 4)
            self.assertEqual(out["data"], 0x100 * i + 1)
        self.assertEqual(ids, list(range(1, len(accepted) + 1)))

    def test_atomic_and_eviction_clean_behavior(self):
        m = L1D128Model()
        base = 0x6000
        m.init_line128(base, 0xD000, 0xD100)
        self.assertEqual(m.read_line(base + 64),
                         [0xD100 + i for i in range(16)])
        old = m.atomic_word(base + 64 + 8, 5)
        self.assertEqual(old, 0xD102)
        self.assertEqual(m.backing_word(base + 64 + 8), 0xD107)
        self.assertEqual(m.read_word(base + 64 + 8), 0xD107)
        # Two ways per set; third alias evicts cleanly with no writeback.
        set_stride = SETS * LINE_BYTES
        for k, seed in enumerate((0xC000, 0xC200, 0xC400)):
            addr = 0x8000 + k * set_stride
            m.init_line128(addr, seed, seed + 0x100)
            self.assertEqual(m.read_word(addr + 4), seed + 1)
        self.assertGreaterEqual(m.counters["evictions"], 1)
        self.assertEqual(m.counters["writebacks"], 0)


if __name__ == "__main__":
    unittest.main()
