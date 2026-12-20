"""Reference model for Aurora's bounded asynchronous COPY/FILL DMA engine (A5d).

Shares the byte-exact COPY/FILL/list executor in :mod:`copy_engine` and adds
the DMA ring descriptor opcode field (mode bits [9:8]: 0 COPY, 1 FILL), the
same top-level/list-entry validation order and fault codes as the RTL
``DmaEngine``, and the 32-byte little-endian completion-record layout.

The model is deliberately independent of the RTL and is used by
``tests/test_dma_async.py`` and the full-RTL ``tests/run_dma_async_sim.py``
runner to predict byte-exact memory effects and completion records.
"""

from __future__ import annotations

import struct

import copy_engine as ce

DESCRIPTOR_BYTES = 64
COMPLETION_BYTES = 32
COMPLETION_MAGIC = 0x414D4431
MODE_OP_SHIFT = 8
OP_COPY = 0
OP_FILL = 1
OPCODE_COPY = 3
OPCODE_FILL = 4
FAULT_BAD_DESC = ce.FAULT_COPY_BAD_DESC
FAULT_BAD_ARG = ce.FAULT_COPY_BAD_ARG
FAULT_OVERLAP = ce.FAULT_COPY_OVERLAP
FAULT_VM_SRC = ce.FAULT_COPY_VM_SRC
FAULT_VM_DST = ce.FAULT_COPY_VM_DST
FAULT_UNSUPPORTED = 0x5D
FAULT_BAD_CONFIG = 0x5E

FAULT_SRC_OP = 0
FAULT_SRC_CONFIG = 1

CFG_DETAIL_UNSUPPORTED = 1
CFG_DETAIL_RESERVED_CTL = 2
CFG_DETAIL_CFG_BUSY = 3
CFG_DETAIL_WIPE_BUSY = 4
CFG_DETAIL_DOORBELL = 5
CFG_DETAIL_RESERVED_CMD = 6


def encode_dma_descriptor(src: int, dst: int, length: int,
                          pattern: int = 0, mode: int = 0,
                          is_fill: bool = False) -> bytes:
    """Encode a 64-byte DMA COPY/FILL/list descriptor."""
    op = OP_FILL if is_fill else OP_COPY
    return ce.encode_descriptor(src, dst, length, pattern,
                                mode | (op << MODE_OP_SHIFT))


def encode_dma_list_descriptor(list_addr: int, count: int,
                               is_fill: bool = False) -> bytes:
    op = OP_FILL if is_fill else OP_COPY
    words = [0] * 16
    words[6] = ce.MODE_LIST | (op << MODE_OP_SHIFT)
    words[7] = count & 0xFFFFFFFF
    words[8] = list_addr & 0xFFFFFFFF
    words[9] = (list_addr >> 32) & 0xFFFFFFFF
    return struct.pack("<16I", *words)


def words_of(data: bytes) -> list[int]:
    return list(struct.unpack("<16I", data))


def status_word(fault: bool, is_fill: bool, is_list: bool, strict: bool,
                fault_code: int = 0, list_idx: int = 0,
                access: int = 0) -> int:
    return ((1 if fault else 0) |
            ((1 if is_fill else 0) << 1) |
            ((1 if is_list else 0) << 2) |
            ((1 if strict else 0) << 3) |
            ((fault_code & 0xFF) << 8) |
            ((list_idx & 0xFF) << 16) |
            ((access & 0x3) << 24))


def encode_completion_record(status: int, seq: int, desc_addr: int,
                             nbytes: int, fault_addr: int) -> bytes:
    words = [
        COMPLETION_MAGIC,
        status & 0xFFFFFFFF,
        seq & 0xFFFFFFFF,
        desc_addr & 0xFFFFFFFF,
        (desc_addr >> 32) & 0xFFFFFFFF,
        nbytes & 0xFFFFFFFF,
        fault_addr & 0xFFFFFFFF,
        (fault_addr >> 32) & 0xFFFFFFFF,
    ]
    return struct.pack("<8I", *words)


def decode_completion_record(data: bytes) -> dict:
    if len(data) != COMPLETION_BYTES:
        raise ValueError("completion record must be 32 bytes")
    w = struct.unpack("<8I", data)
    return {
        "magic": w[0],
        "status": w[1],
        "fault": w[1] & 1,
        "is_fill": (w[1] >> 1) & 1,
        "is_list": (w[1] >> 2) & 1,
        "strict": (w[1] >> 3) & 1,
        "fault_code": (w[1] >> 8) & 0xFF,
        "list_index": (w[1] >> 16) & 0xFF,
        "access": (w[1] >> 24) & 0x3,
        "seq": w[2],
        "desc_addr": w[3] | (w[4] << 32),
        "bytes": w[5],
        "fault_addr": w[6] | (w[7] << 32),
    }


def validate_descriptor(words: list[int], desc_addr: int = 0,
                        addr_bits: int = 40) -> dict:
    """Validate one 64-byte DMA descriptor/list (matching RTL order)."""
    limit = 1 << addr_bits
    mask = limit - 1
    src = words[0] | (words[1] << 32)
    dst = words[2] | (words[3] << 32)
    length = words[4]
    pattern = words[5]
    mode = words[6]
    list_count = words[7]
    list_addr = words[8] | (words[9] << 32)
    op = (mode >> MODE_OP_SHIFT) & 3
    op_bad = (op >> 1) != 0
    is_fill = op == OP_FILL
    mode_list = bool(mode & 0x2)
    mode_reserved = bool(mode & ~(0x7 | 0x300))
    if is_fill:
        mode_bad = (mode_reserved or op_bad or bool(mode & 0x4) or
                    (mode_list and bool(mode & 0x1)))
    else:
        mode_bad = (mode_reserved or op_bad or bool(mode & 0x1) or
                    (mode_list and bool(mode & 0x4)))
    list_tail_zero = all(w == 0 for w in words[10:16])
    nonlist_zero = all(w == 0 for w in words[7:16])
    list_fields_ok = (src == 0 and dst == 0 and length == 0 and
                      pattern == 0 and list_tail_zero)
    list_end = (list_addr & mask) + list_count * 64
    list_addr_ok = ((list_addr >> addr_bits) == 0 and
                    (list_addr & 0x1F) == 0 and
                    1 <= list_count <= ce.MAX_LIST_ENTRIES and
                    list_end <= limit)
    field_bad = ((mode_bad or not list_fields_ok or not list_addr_ok)
                 if mode_list else
                 (mode_bad or not nonlist_zero or
                  (src != 0 if is_fill else pattern != 0)))
    result = {
        "fault": False, "code": 0, "addr": 0, "access": 0,
        "is_fill": is_fill, "is_list": mode_list,
        "strict": bool(mode & 0x4),
        "src": src, "dst": dst, "length": length, "pattern": pattern,
        "mode": mode, "list_count": list_count, "list_addr": list_addr,
        "byte_fill": bool(is_fill and (mode & 0x1)),
        "desc_addr": desc_addr,
    }
    if field_bad:
        result.update(fault=True, code=FAULT_BAD_DESC,
                      addr=desc_addr, access=1)
        return result
    if mode_list:
        return result
    if (src >> addr_bits) != 0:
        result.update(fault=True, code=FAULT_BAD_ARG, addr=src, access=1)
        return result
    if (dst >> addr_bits) != 0:
        result.update(fault=True, code=FAULT_BAD_ARG, addr=dst, access=2)
        return result
    src_end = (src & mask) + length
    dst_end = (dst & mask) + length
    len_ok = length <= ce.MAX_BYTES
    range_ok = src_end <= limit and dst_end <= limit
    if not len_ok or not range_ok:
        if range_ok:
            bad_addr, access = desc_addr, 1
        else:
            bad_addr = src if src_end > limit else dst
            access = 1 if src_end > limit else 2
        result.update(fault=True, code=FAULT_BAD_ARG,
                      addr=bad_addr, access=access)
        return result
    overlap = (length != 0 and (src & mask) < dst_end and
               (dst & mask) < src_end)
    if overlap and not is_fill and result["strict"]:
        result.update(fault=True, code=FAULT_OVERLAP, addr=dst, access=2)
        return result
    result["overlap"] = overlap
    result["backward"] = (not is_fill and overlap and
                          (dst & mask) > (src & mask))
    return result


def validate_list_descriptor(mem: ce.BoundedMemory, top: dict,
                             addr_bits: int = 40) -> dict:
    """Fetch and validate all list entries (all-or-nothing)."""
    limit = 1 << addr_bits
    mask = limit - 1
    is_fill = top["is_fill"]
    count = top["list_count"]
    entries = []
    total = 0
    seen: list[tuple[int, int]] = []
    for idx in range(count):
        entry_addr = top["list_addr"] + 64 * idx
        raw = mem.get_bytes(entry_addr, 64)
        words = words_of(raw)
        esrc = words[0] | (words[1] << 32)
        edst = words[2] | (words[3] << 32)
        elen = words[4]
        epat = words[5]
        emode = words[6]
        reserved_zero = all(w == 0 for w in words[7:16])
        if is_fill:
            emode_bad = (emode >> 1) != 0
        else:
            emode_bad = ((emode & 0x3) != 0 or (emode >> 3) != 0)
        field_bad = (emode_bad or not reserved_zero or
                     ((esrc != 0) if is_fill else (epat != 0)))
        if field_bad:
            return {"fault": True, "code": FAULT_BAD_DESC,
                    "addr": entry_addr, "access": 1, "list_index": idx,
                    "entries": entries}
        if (esrc >> addr_bits) != 0:
            return {"fault": True, "code": FAULT_BAD_ARG, "addr": esrc,
                    "access": 1, "list_index": idx, "entries": entries}
        if (edst >> addr_bits) != 0:
            return {"fault": True, "code": FAULT_BAD_ARG, "addr": edst,
                    "access": 2, "list_index": idx, "entries": entries}
        esrc_end = (esrc & mask) + elen
        edst_end = (edst & mask) + elen
        range_ok = esrc_end <= limit and edst_end <= limit
        len_ok = elen <= ce.MAX_BYTES
        total_next = total + elen
        if not len_ok or not range_ok or total_next > ce.MAX_BYTES:
            if not range_ok:
                bad_addr = esrc if esrc_end > limit else edst
                access = 1 if esrc_end > limit else 2
            else:
                bad_addr, access = entry_addr, 1
            return {"fault": True, "code": FAULT_BAD_ARG, "addr": bad_addr,
                    "access": access, "list_index": idx,
                    "entries": entries}
        dst = edst & mask
        src = esrc & mask
        if elen != 0:
            for p_dst, p_len in seen:
                if dst < p_dst + p_len and p_dst < dst + elen:
                    return {"fault": True, "code": FAULT_OVERLAP,
                            "addr": edst, "access": 2,
                            "list_index": idx, "entries": entries}
            seen.append((dst, elen))
        overlap = (elen != 0 and src < edst_end and dst < esrc_end)
        if (not is_fill) and (emode & 0x4) and overlap:
            return {"fault": True, "code": FAULT_OVERLAP, "addr": edst,
                    "access": 2, "list_index": idx, "entries": entries}
        total = total_next
        entries.append({
            "src": esrc & mask, "dst": edst & mask, "length": elen,
            "pattern": epat, "mode": emode,
            "byte_fill": bool(is_fill and (emode & 0x1)),
            "backward": ((not is_fill) and overlap and
                         (edst & mask) > (esrc & mask)),
        })
    return {"fault": False, "code": 0, "addr": 0, "access": 0,
            "list_index": 0, "entries": entries}


def run_descriptor(mem: ce.BoundedMemory, desc_bytes: bytes,
                   desc_addr: int, seq: int = 1,
                   addr_bits: int = 40) -> dict:
    """Validate and execute one descriptor; return completion metadata."""
    words = words_of(desc_bytes)
    top = validate_descriptor(words, desc_addr, addr_bits)
    is_fill = top["is_fill"]
    is_list = top["is_list"]
    strict = top["strict"]
    if top["fault"]:
        status = status_word(True, is_fill, is_list, strict,
                             top["code"], 0, top["access"])
        rec = encode_completion_record(status, seq, desc_addr, 0, top["addr"])
        return {"fault": True, "code": top["code"], "addr": top["addr"],
                "access": top["access"], "list_index": 0, "bytes": 0,
                "lines_read": 0, "lines_written": 0, "status": status,
                "record": rec, "is_fill": is_fill, "is_list": is_list,
                "strict": strict, "desc_addr": desc_addr,
                "src": top["src"], "dst": top["dst"],
                "length": top["length"], "pattern": top["pattern"],
                "mode": top["mode"]}
    if not is_list:
        st = {}
        ce.run_copy_fill(mem, is_fill, top["src"], top["dst"],
                         top["length"], top["pattern"],
                         bool(top["byte_fill"]), stats=st,
                         backward=top.get("backward"))
        status = status_word(False, is_fill, False, strict)
        rec = encode_completion_record(status, seq, desc_addr,
                                       top["length"], 0)
        return {"fault": False, "code": 0, "addr": 0, "access": 0,
                "list_index": 0, "bytes": top["length"],
                "lines_read": st["lines_read"],
                "lines_written": st["lines_written"],
                "status": status, "record": rec, "is_fill": is_fill,
                "is_list": False, "strict": strict,
                "desc_addr": desc_addr, "src": top["src"],
                "dst": top["dst"], "length": top["length"],
                "pattern": top["pattern"], "mode": top["mode"]}
    lv = validate_list_descriptor(mem, top, addr_bits)
    if lv["fault"]:
        status = status_word(True, is_fill, True, strict,
                             lv["code"], lv["list_index"], lv["access"])
        rec = encode_completion_record(status, seq, desc_addr, 0, lv["addr"])
        return {"fault": True, "code": lv["code"], "addr": lv["addr"],
                "access": lv["access"], "list_index": lv["list_index"],
                "bytes": 0, "lines_read": 0, "lines_written": 0,
                "status": status, "record": rec, "is_fill": is_fill,
                "is_list": True, "strict": strict, "desc_addr": desc_addr,
                "src": top["src"], "dst": top["dst"],
                "length": top["length"], "pattern": top["pattern"],
                "mode": top["mode"]}
    lines_r = 0
    lines_w = 0
    total = 0
    for e in lv["entries"]:
        st = {}
        ce.run_copy_fill(mem, is_fill, e["src"], e["dst"], e["length"],
                         e["pattern"], e["byte_fill"], stats=st,
                         backward=e["backward"])
        lines_r += st["lines_read"]
        lines_w += st["lines_written"]
        total += e["length"]
    status = status_word(False, is_fill, True, strict)
    rec = encode_completion_record(status, seq, desc_addr, total, 0)
    return {"fault": False, "code": 0, "addr": 0, "access": 0,
            "list_index": 0, "bytes": total, "lines_read": lines_r,
            "lines_written": lines_w, "status": status, "record": rec,
            "is_fill": is_fill, "is_list": True, "strict": strict,
            "desc_addr": desc_addr, "src": top["src"], "dst": top["dst"],
            "length": top["length"], "pattern": top["pattern"],
            "mode": top["mode"]}
