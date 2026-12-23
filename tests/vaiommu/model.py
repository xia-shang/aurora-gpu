"""Independent reference model for the bounded G4.4.4d Vaiommu slice.

Models the host register window (``VAIOMMU_*`` at 0x2a80..0x2abf), Sv39/Sv48
four-level walks, explicit PTE validation/fault attribution, hardware A/D
update (writeback and atomic OR persistence), nested stage-1 PTE GPA->HPA
translation, engine/ASID/VMID/root tags, scoped flush, and bounded scanout
fetch translation. The model is transaction-level: callers invoke host
register operations and inspect the resulting result/status registers and
backing memory.
"""

from __future__ import annotations

CAP = 0
CTL = 1
CMD = 2
DESC = 3
VA_LO = 4
VA_HI = 5
SATP1_LO = 6
SATP1_HI = 7
SATP2_LO = 8
SATP2_HI = 9
CFG = 10
RANGE = 11
STATUS = 12
RESULT_LO = 13
GPA_LO = 14
DIAG = 15
WINDOW_WORDS = 16

ENGINE_CP = 0
ENGINE_CU = 1
ENGINE_DMA = 2
ENGINE_MCU = 3
ENGINE_RASTER = 4
ENGINE_ROP = 5
ENGINE_SCANOUT = 6
ENGINE_LAST = 5

ACCESS_READ = 0
ACCESS_WRITE = 1
ACCESS_EXEC = 2

FMT_RGBA8 = 0
FMT_BGRA8 = 1
FMT_RGB565 = 2
FMT_R8 = 3
FMT_LAST = 3
FEATURE_LINEAR = 0

FAULT_NONE = 0
FAULT_NONCANONICAL = 1
FAULT_INVALID_PTE = 2
FAULT_PERMISSION = 3
FAULT_RESERVED = 4
FAULT_MISALIGNED = 5
FAULT_BAD_SATP = 6
FAULT_AD = 7
FAULT_PRIVILEGE = 8
FAULT_ENGINE = 9
FAULT_S2_CONFIG = 10
FAULT_S2_RANGE = 11
FAULT_NESTED_CONFIG = 12
FAULT_INVALID_LEVEL = 13
FAULT_BAD_ACCESS = 14
FAULT_SCANOUT_FORMAT = 15
FAULT_SCANOUT_FEATURE = 16
FAULT_BAD_RANGE = 17
FAULT_ABORTED = 18
FAULT_BUSY = 19
FAULT_DISABLED = 20
FAULT_BAD_DESC = 21

CAP_VALUE = 0x014040FF
MAX_PAGES = 64
TLB_ENTRIES = 64
PWC_ENTRIES = 32

# PTE flag bits.
PTE_V = 0x001
PTE_R = 0x002
PTE_W = 0x004
PTE_X = 0x008
PTE_U = 0x010
PTE_G = 0x020
PTE_A = 0x040
PTE_D = 0x080


def make_desc(engine=ENGINE_CP, access=ACCESS_READ, user=0,
              ctx=0, asid=0, vmid=0) -> int:
    return ((engine & 7) | ((access & 7) << 3) | ((user & 1) << 6) |
            ((ctx & 0xFF) << 7) | ((asid & 0x1FF) << 15) |
            ((vmid & 0xFF) << 24))


def make_satp(mode: int, root_pa: int, asid: int = 0) -> int:
    return ((mode & 0xF) << 60) | ((asid & 0x1FF) << 44) | (root_pa >> 12)


def make_pte(pa: int, flags: int) -> int:
    return (((pa >> 12) & ((1 << 28) - 1)) << 10) | (flags & 0x3FF)


class Memory:
    """Byte-addressed little-endian backing memory used by the model."""

    def __init__(self, size: int = 0x200000) -> None:
        self.data = bytearray(size)

    def _check(self, addr: int, length: int) -> None:
        if addr < 0 or addr + length > len(self.data):
            raise IndexError(f"memory access out of range: {addr:#x}+{length}")

    def read_bytes(self, addr: int, length: int) -> bytes:
        self._check(addr, length)
        return bytes(self.data[addr:addr + length])

    def write_bytes(self, addr: int, payload: bytes, strb: int | None = None) -> None:
        if strb is None:
            strb = (1 << len(payload)) - 1
        for i, b in enumerate(payload):
            if (strb >> i) & 1:
                self._check(addr + i, 1)
                self.data[addr + i] = b

    def read64(self, addr: int) -> int:
        return int.from_bytes(self.read_bytes(addr, 8), "little")

    def write64(self, addr: int, value: int) -> None:
        self.write_bytes(addr, (value & ((1 << 64) - 1)).to_bytes(8, "little"))

    def read_line(self, addr: int) -> int:
        base = addr & ~63
        return int.from_bytes(self.read_bytes(base, 64), "little")

    def write_line(self, addr: int, data: int, strb: int = (1 << 64) - 1) -> None:
        base = addr & ~63
        payload = int(data).to_bytes(64, "little")
        self.write_bytes(base, payload, strb)

    def atomic(self, addr: int, size: int, op: int, operand: int,
               cmp: int = 0, signed: bool = False) -> int:
        # size encoding: 2=4B, 3=8B; op per AtomOp.
        nbytes = 4 if size == 2 else 8
        old = int.from_bytes(self.read_bytes(addr, nbytes), "little")
        mask = (1 << (8 * nbytes)) - 1
        operand &= mask
        cmp &= mask
        if op == 0:  # ADD
            new = (old + operand) & mask
        elif op == 1:  # MIN
            a = old if not signed else old - (1 << (8 * nbytes - 1))
            b = operand if not signed else operand - (1 << (8 * nbytes - 1))
            new = old if a < b else operand
        elif op == 2:  # MAX
            a = old if not signed else old - (1 << (8 * nbytes - 1))
            b = operand if not signed else operand - (1 << (8 * nbytes - 1))
            new = operand if a < b else old
        elif op == 3:  # AND
            new = old & operand
        elif op == 4:  # OR
            new = old | operand
        elif op == 5:  # XOR
            new = old ^ operand
        elif op == 6:  # EXCH
            new = operand
        elif op == 7:  # CAS
            new = operand if old == cmp else old
        else:
            raise ValueError(f"unsupported atomic op {op}")
        self.write_bytes(addr, new.to_bytes(nbytes, "little"))
        return old


class VaiommuModel:
    def __init__(self, mem: Memory | None = None) -> None:
        self.mem = mem or Memory()
        self.ctl = 0
        self.desc = 0
        self.va_lo = 0
        self.va_hi = 0
        self.satp1_lo = 0
        self.satp1_hi = 0
        self.satp2_lo = 0
        self.satp2_hi = 0
        self.cfg = 0
        self.range = 0
        self.paddr = 0
        self.gpa = 0
        self.done = False
        self.fault = False
        self.fault_code = 0
        self.fault_stage = 0
        self.scanout_done = False
        self.translations = 0
        self.faults = 0
        self.ad_updates = 0
        self.flushes = 0
        self.busy = False
        self.last_mem_reqs: list[dict] = []
        self.scan_beats: list[dict] = []

    # ------------------------------------------------------------ register I/O
    @property
    def va(self) -> int:
        return ((self.va_hi & 0xFFFFFFFF) << 32) | (self.va_lo & 0xFFFFFFFF)

    @property
    def satp1(self) -> int:
        return ((self.satp1_hi & 0xFFFFFFFF) << 32) | (self.satp1_lo & 0xFFFFFFFF)

    @property
    def satp2(self) -> int:
        return ((self.satp2_hi & 0xFFFFFFFF) << 32) | (self.satp2_lo & 0xFFFFFFFF)

    def read(self, idx: int) -> int:
        if idx == CAP:
            return CAP_VALUE
        if idx == CTL:
            return self.ctl & 0x3FF
        if idx == CMD:
            return 0
        if idx == DESC:
            return self.desc & 0xFFFFFFFF
        if idx == VA_LO:
            return self.va_lo & 0xFFFFFFFF
        if idx == VA_HI:
            return self.va_hi & 0xFFFFFFFF
        if idx == SATP1_LO:
            return self.satp1_lo & 0xFFFFFFFF
        if idx == SATP1_HI:
            return self.satp1_hi & 0xFFFFFFFF
        if idx == SATP2_LO:
            return self.satp2_lo & 0xFFFFFFFF
        if idx == SATP2_HI:
            return self.satp2_hi & 0xFFFFFFFF
        if idx == CFG:
            return self.cfg & 0xFFFFFFFF
        if idx == RANGE:
            return self.range & 0xFFFFFFFF
        if idx == STATUS:
            status = 0
            status |= int(bool(self.ctl & 1))
            status |= int(self.busy) << 1
            status |= int(not self.busy) << 2
            status |= int(bool(self.ctl & 2)) << 3
            status |= int(self.done) << 4
            status |= int(self.fault) << 5
            irq = bool((self.ctl & 4) and self.fault)
            status |= int(irq) << 6
            status |= int(self.scanout_done) << 7
            status |= (self.fault_stage & 3) << 8
            status |= ((self.paddr >> 32) & 0xFF) << 16
            status |= (self.fault_code & 0xFF) << 24
            return status & 0xFFFFFFFF
        if idx == RESULT_LO:
            return self.paddr & 0xFFFFFFFF
        if idx == GPA_LO:
            return self.gpa & 0xFFFFFFFF
        if idx == DIAG:
            return (((self.flushes & 0x3F) << 26) |
                    ((self.ad_updates & 0x3F) << 20) |
                    ((self.faults & 0x3F) << 14) |
                    ((self.translations & 0x3F) << 8) |
                    ((self.gpa >> 32) & 0xFF)) & 0xFFFFFFFF
        return 0

    def write(self, idx: int, value: int) -> None:
        value &= 0xFFFFFFFF
        if idx == CTL:
            self.ctl = value & 0x3FF
        elif idx == DESC:
            self.desc = value
        elif idx == VA_LO:
            self.va_lo = value
        elif idx == VA_HI:
            self.va_hi = value
        elif idx == SATP1_LO:
            self.satp1_lo = value
        elif idx == SATP1_HI:
            self.satp1_hi = value
        elif idx == SATP2_LO:
            self.satp2_lo = value
        elif idx == SATP2_HI:
            self.satp2_hi = value
        elif idx == CFG:
            self.cfg = value
        elif idx == RANGE:
            self.range = value
        elif idx == CMD:
            self._command(value)

    # ------------------------------------------------------------- helpers
    def _set_fault(self, code: int, stage: int, gpa: int = 0) -> None:
        self.busy = False
        self.done = False
        self.scanout_done = False
        self.fault = True
        self.fault_code = code & 0xFF
        self.fault_stage = stage & 3
        self.paddr = 0
        self.gpa = gpa & ((1 << 40) - 1)
        self.faults = (self.faults + 1) & 0x3F

    def _set_success(self, paddr: int, gpa: int, scanout: bool = False) -> None:
        self.busy = False
        self.fault = False
        self.fault_code = 0
        self.fault_stage = 0
        self.done = True
        self.scanout_done = bool(scanout)
        self.paddr = paddr & ((1 << 40) - 1)
        self.gpa = gpa & ((1 << 40) - 1)
        if not scanout:
            self.translations = (self.translations + 1) & 0x3F

    @staticmethod
    def _desc_fields(desc: int) -> dict:
        return dict(
            engine=desc & 7, access=(desc >> 3) & 7, user=(desc >> 6) & 1,
            ctx=(desc >> 7) & 0xFF, asid=(desc >> 15) & 0x1FF,
            vmid=(desc >> 24) & 0xFF)

    @staticmethod
    def _vpn_index(va: int, mode48: bool, lvl: int) -> int:
        if mode48:
            if lvl == 3:
                return (va >> 39) & 0x1FF
            if lvl == 2:
                return (va >> 30) & 0x1FF
            if lvl == 1:
                return (va >> 21) & 0x1FF
            return (va >> 12) & 0x1FF
        if lvl == 2:
            return (va >> 30) & 0x1FF
        if lvl == 1:
            return (va >> 21) & 0x1FF
        return (va >> 12) & 0x1FF

    @staticmethod
    def _canonical(va: int, mode48: bool) -> bool:
        if mode48:
            sign = (va >> 47) & 1
            return ((va >> 48) & 0xFFFF) == (0xFFFF if sign else 0)
        sign = (va >> 38) & 1
        return ((va >> 39) & 0x1FFFFFF) == (0x1FFFFFF if sign else 0)

    @staticmethod
    def _leaf_addr(ppn: int, va: int, lvl: int) -> int:
        page = (ppn & ((1 << 28) - 1)) << 12
        if lvl == 0:
            off = va & 0xFFF
        elif lvl == 1:
            off = va & 0x1FFFFF
        elif lvl == 2:
            off = va & 0x3FFFFFFF
        else:
            off = va & 0x7FFFFFFFFF
        return (page | off) & ((1 << 40) - 1)

    @staticmethod
    def _privilege_fault(user: bool, pte_u: bool, exec_: bool, s: bool) -> bool:
        return (not pte_u) if user else (pte_u and (exec_ or not s))

    def _atomic_or64(self, addr: int, mask: int) -> int:
        old = self.mem.read64(addr)
        new = old | mask
        self.mem.write64(addr, new)
        self.last_mem_reqs.append(dict(kind="atomic_or", addr=addr, mask=mask))
        return old

    def _writeback_line_pte(self, line_addr: int, pte_addr: int, new_pte: int) -> int:
        idx = (pte_addr >> 3) & 7
        line = self.mem.read_line(line_addr)
        shift = idx * 64
        mask64 = (1 << 64) - 1
        line = (line & ~(mask64 << shift)) | ((new_pte & mask64) << shift)
        self.mem.write_line(line_addr, line)
        self.last_mem_reqs.append(dict(kind="writeback", addr=line_addr, pte=new_pte))
        return line

    def _persist_pte(self, pte_phys: int, new_pte: int, atomic_mode: bool,
                     line_addr: int | None = None) -> None:
        if atomic_mode:
            mask = (new_pte & PTE_A) | (new_pte & PTE_D)
            # The RTL only ORs A/D bits; other bits are already present.
            self._atomic_or64(pte_phys, mask)
            # OR only sets bits; ensure model memory has new_pte bits.
            cur = self.mem.read64(pte_phys)
            self.mem.write64(pte_phys, cur | mask)
        else:
            la = (line_addr if line_addr is not None else pte_phys & ~63)
            self._writeback_line_pte(la, pte_phys, new_pte)

    # ----------------------------------------------------- stage translation
    def _walk_stage(self, stage: int, input_va: int, write: bool, exec_: bool,
                    user: bool, sum_: bool, mxr: bool, mode48: bool,
                    root_pa: int, asid: int, vmid: int, engine: int,
                    ctx: int, nested: bool, hwad: bool, atomic_mode: bool,
                    ret: str) -> tuple[bool, int, int, int, int]:
        """Return (fault, code, paddr_or_gpa, gpa_evidence, stage_fault)."""
        level = 3 if mode48 else 2
        base = root_pa
        va_index = input_va & ((1 << 48) - 1)
        while True:
            pte_addr = (base + self._vpn_index(input_va, mode48, level) * 8) & ((1 << 40) - 1)
            line_gpa = pte_addr & ~63
            if stage == 1 and nested:
                if (not self._s2_mode48) and ((line_gpa >> 39) & 1):
                    return True, FAULT_S2_RANGE, 0, pte_addr, 2
                # Translate the stage-1 PTE line GPA through stage 2 as a
                # supervisor read (SUM=1, MXR=0, D not required).
                f, c, line_hpa, _gpa_f, _st = self._walk_stage(
                    2, line_gpa, False, False, False, True, False, self._s2_mode48,
                    self._s2_root, asid, vmid, engine, ctx, False, hwad,
                    atomic_mode, "pte")
                if f:
                    # Stage-2 PTE-fetch fault: report the byte PTE GPA.
                    return True, c, 0, pte_addr, 2
                line_phys = line_hpa
            else:
                line_phys = line_gpa if stage == 1 else pte_addr & ~63
            line = self.mem.read_line(line_phys)
            pte = (line >> (((pte_addr >> 3) & 7) * 64)) & ((1 << 64) - 1)
            pte_v = bool(pte & PTE_V)
            p_r = bool(pte & PTE_R)
            p_w = bool(pte & PTE_W)
            p_x = bool(pte & PTE_X)
            p_u = bool(pte & PTE_U)
            p_g = bool(pte & PTE_G)
            p_a = bool(pte & PTE_A)
            p_d = bool(pte & PTE_D)
            leaf = p_r or p_x
            ppn = (pte >> 10) & ((1 << 28) - 1)
            reserved = ((pte >> 38) & 0xFFFF) != 0
            if not pte_v:
                return True, FAULT_INVALID_PTE, 0, self._leaf_addr(ppn, input_va, level), stage
            if p_w and not p_r:
                return True, FAULT_RESERVED, 0, self._leaf_addr(ppn, input_va, level), stage
            if reserved:
                return True, FAULT_RESERVED, 0, self._leaf_addr(ppn, input_va, level), stage
            if leaf:
                misaligned = False
                if level == 1:
                    misaligned = ((pte >> 10) & 0x1FF) != 0
                elif level == 2:
                    misaligned = ((pte >> 10) & 0x3FFFF) != 0
                elif level == 3:
                    misaligned = ((pte >> 10) & 0x7FFFFFF) != 0
                leaf_ev = self._leaf_addr(ppn, input_va, level)
                if misaligned:
                    return True, FAULT_MISALIGNED, 0, leaf_ev, stage
                eff_user = user if stage == 1 else False
                eff_sum = sum_ if stage == 1 else True
                eff_mxr = mxr if stage == 1 else False
                if self._privilege_fault(eff_user, p_u, exec_, eff_sum):
                    return True, FAULT_PRIVILEGE, 0, leaf_ev, stage
                load_ok = p_r or (eff_mxr and p_x)
                perm_ok = ((not exec_) or p_x) and ((not write) or p_w) and \
                    (exec_ or write or load_ok)
                if not perm_ok:
                    return True, FAULT_PERMISSION, 0, leaf_ev, stage
                need_ad = (not p_a) or (write and not p_d)
                if need_ad:
                    if not hwad:
                        return True, FAULT_AD, 0, leaf_ev, stage
                    new_pte = pte | PTE_A | (PTE_D if write else 0)
                    pte_phys = (line_phys + (pte_addr & 63)) & ((1 << 40) - 1)
                    self._persist_pte(pte_phys, new_pte, atomic_mode, line_phys)
                    pte = new_pte
                    self.ad_updates = (self.ad_updates + 1) & 0x3F
                    p_r = True
                    p_a = True
                    p_d = bool(pte & PTE_D)
                out = self._leaf_addr(ppn, input_va, level)
                return False, FAULT_NONE, out, out, 0
            if level == 0:
                return True, FAULT_INVALID_LEVEL, 0, self._leaf_addr(ppn, input_va, level), stage
            if stage == 1:
                self._s1_global = self._s1_global or p_g
            else:
                self._s2_global = self._s2_global or p_g
            level -= 1
            base = (ppn << 12) & ((1 << 40) - 1)

    def _translate_one(self, va: int, write: bool, exec_: bool, user: bool,
                       fields: dict, scanout: bool = False) -> tuple[bool, int, int, int, int]:
        eng = ENGINE_SCANOUT if scanout else fields["engine"]
        asid, vmid, ctx = fields["asid"], fields["vmid"], fields["ctx"]
        self._s1_global = False
        self._s2_global = False
        self._s2_mode48 = self._satp2_mode48
        self._s2_root = self._satp2_root
        sum_val = True if scanout else bool(self.ctl & 0x100)
        mxr_val = False if scanout else bool(self.ctl & 0x200)
        f, c, gpa, ev, st = self._walk_stage(
            1, va, write, exec_, user, sum_val,
            mxr_val, self._satp1_mode48, self._satp1_root,
            asid, vmid, eng, ctx, self._nested, bool(self.ctl & 8),
            bool(self.ctl & 16), "final")
        if f:
            return True, c, st, 0, ev
        if self._s2_en:
            if (not self._satp2_mode48) and ((gpa >> 39) & 1):
                return True, FAULT_S2_RANGE, 2, 0, gpa
            f2, c2, hpa, ev2, st2 = self._walk_stage(
                2, gpa, write, exec_, False, True, False, self._satp2_mode48,
                self._satp2_root, asid, vmid, eng, ctx, False,
                bool(self.ctl & 8), bool(self.ctl & 16), "final")
            if f2:
                return True, c2, 2, 0, ev2
            return False, FAULT_NONE, 0, hpa, gpa
        return False, FAULT_NONE, 0, gpa, gpa

    def _validate_translation(self, fields: dict) -> int:
        if not (self.ctl & 1):
            return FAULT_DISABLED
        if fields["engine"] > ENGINE_LAST:
            return FAULT_ENGINE
        if fields["access"] > ACCESS_EXEC:
            return FAULT_BAD_ACCESS
        m1 = (self.satp1 >> 60) & 0xF
        if m1 not in (8, 9):
            return FAULT_BAD_SATP
        if self.satp1 & (0xFFFF << 28):
            return FAULT_BAD_SATP
        if ((self.satp1 >> 44) & 0x1FF) != 0:
            return FAULT_BAD_SATP
        mode48 = m1 == 9
        if not self._canonical(self.va, mode48):
            return FAULT_NONCANONICAL
        nested = bool(self.ctl & 0x40)
        s2 = bool(self.ctl & 0x20)
        if nested and not s2:
            return FAULT_NESTED_CONFIG
        if s2:
            m2 = (self.satp2 >> 60) & 0xF
            if m2 not in (8, 9):
                return FAULT_S2_CONFIG
            if self.satp2 & (0xFFFF << 28):
                return FAULT_S2_CONFIG
            if ((self.satp2 >> 44) & 0x1FF) != 0:
                return FAULT_S2_CONFIG
        return FAULT_NONE

    def _prepare_satp(self) -> None:
        m1 = (self.satp1 >> 60) & 0xF
        self._satp1_mode48 = (m1 == 9)
        self._satp1_root = ((self.satp1 & ((1 << 28) - 1)) << 12)
        m2 = (self.satp2 >> 60) & 0xF
        self._satp2_mode48 = (m2 == 9)
        self._satp2_root = ((self.satp2 & ((1 << 28) - 1)) << 12)
        self._s2_en = bool(self.ctl & 0x20)
        self._nested = bool(self.ctl & 0x40)

    def _do_translate(self, fields: dict, va: int, write: bool, exec_: bool,
                      user: bool) -> bool:
        self.last_mem_reqs = []
        code = self._validate_translation(fields)
        if code:
            gpa = 0
            # On nested range after a stage-1 leaf, RTL reports the leaf GPA;
            # validation-time nested-without-s2 reports 0.
            if code in (FAULT_DISABLED, FAULT_ENGINE, FAULT_BAD_ACCESS):
                stage = 0
            elif code in (FAULT_NESTED_CONFIG, FAULT_S2_CONFIG, FAULT_S2_RANGE):
                stage = 2
            else:
                stage = 1
            self._set_fault(code, stage, gpa)
            return False
        self._prepare_satp()
        f, c, st, paddr, gpa = self._translate_one(
            va, write, exec_, user, fields, scanout=False)
        if f:
            self._set_fault(c, st, gpa)
            return False
        self._set_success(paddr, gpa)
        return True

    def _do_scanout(self, fields: dict) -> bool:
        self.scan_beats = []
        if not (self.ctl & 1):
            self._set_fault(FAULT_DISABLED, 0, 0)
            return False
        m1 = (self.satp1 >> 60) & 0xF
        if m1 not in (8, 9):
            self._set_fault(FAULT_BAD_SATP, 1, 0)
            return False
        if (self.satp1 & (0xFFFF << 28)) or ((self.satp1 >> 44) & 0x1FF):
            self._set_fault(FAULT_BAD_SATP, 1, 0)
            return False
        mode48 = m1 == 9
        if not self._canonical(self.va, mode48):
            self._set_fault(FAULT_NONCANONICAL, 1, 0)
            return False
        fmt = self.cfg & 0xF
        feat = (self.cfg >> 4) & 0xF
        if fmt > FMT_LAST:
            self._set_fault(FAULT_SCANOUT_FORMAT, 0, 0)
            return False
        if feat != FEATURE_LINEAR:
            self._set_fault(FAULT_SCANOUT_FEATURE, 0, 0)
            return False
        if (self.cfg >> 8) & 0xFFFFFF:
            self._set_fault(FAULT_BAD_DESC, 0, 0)
            return False
        pages = self.range & 0xFF
        if ((self.range >> 8) & 0xFFFFFF) != 0:
            self._set_fault(FAULT_BAD_RANGE, 0, 0)
            return False
        if pages < 1 or pages > MAX_PAGES:
            self._set_fault(FAULT_BAD_RANGE, 0, 0)
            return False
        if (self.va & 0xFFF) != 0:
            self._set_fault(FAULT_BAD_RANGE, 0, 0)
            return False
        start_page = (self.va >> 12) & 0xFFFFFFFFF
        limit = (1 << 36) if mode48 else (1 << 27)
        if (self.va >> 48) != 0 or start_page + pages > limit:
            self._set_fault(FAULT_BAD_RANGE, 0, 0)
            return False
        nested = bool(self.ctl & 0x40)
        s2 = bool(self.ctl & 0x20)
        if nested and not s2:
            self._set_fault(FAULT_NESTED_CONFIG, 2, 0)
            return False
        if s2:
            m2 = (self.satp2 >> 60) & 0xF
            if m2 not in (8, 9) or (self.satp2 & (0xFFFF << 28)) or \
                    ((self.satp2 >> 44) & 0x1FF):
                self._set_fault(FAULT_S2_CONFIG, 2, 0)
                return False
        self._prepare_satp()
        last_paddr = 0
        last_gpa = 0
        for i in range(pages):
            va = self.va + i * 0x1000
            f, c, st, paddr, gpa = self._translate_one(
                va, False, False, False, fields, scanout=True)
            if f:
                self._set_fault(c, st, gpa)
                return False
            last_paddr, last_gpa = paddr, gpa
            self.translations = (self.translations + 1) & 0x3F
            self.scan_beats.append(dict(
                data=self.mem.read_line(paddr & ~63),
                hpa=paddr & ((1 << 40) - 1),
                gpa=gpa & ((1 << 40) - 1),
                page=i, last=(i == pages - 1)))
        self._set_success(last_paddr, last_gpa, scanout=True)
        return True

    def _apply_flush(self, cmd: int) -> None:
        self.flushes = (self.flushes + 1) & 0x3F
        # TLB/PWC caches are not modeled functionally; result semantics are
        # observable through subsequent translations.

    def _command(self, value: int) -> None:
        if value & (1 << 8):
            self.fault = False
            self.fault_code = 0
            self.fault_stage = 0
        if value & (1 << 7):
            # Abort with no active command is a no-op.
            pass
        action = value & 0x7F
        if action == 0:
            return
        if action & (action - 1):
            self._set_fault(FAULT_BAD_DESC, 0, 0)
            return
        if value & 0x3C:  # flush bits 2..5
            stage = (self.range >> 28) & 3
            eng_en = bool((self.range >> 30) & 1)
            eng = self.desc & 7
            f_range_res = ((self.range >> 8) & 0xFFFFF) != 0
            pages = self.range & 0xFF
            pages_ok = 1 <= pages <= MAX_PAGES
            va_ok = True
            if value & (1 << 5):
                va = self.va
                aligned = (va & 0xFFF) == 0
                low = (va >> 48) == 0
                start_page = (va >> 12) & 0xFFFFFFFFF
                end_ok = start_page + pages <= (1 << 36)
                va_ok = aligned and low and pages_ok and end_ok
            eng_ok = (not eng_en) or (eng <= ENGINE_SCANOUT)
            if stage == 3 or f_range_res or not va_ok or not eng_ok:
                self._set_fault(FAULT_BAD_DESC if not eng_ok else FAULT_BAD_RANGE,
                                0, 0)
                return
            self._apply_flush(value)
            return
        if value & (1 << 6):  # fence
            self.fault = False
            self.fault_code = 0
            self.fault_stage = 0
            self.done = True
            return
        if value & 0x3:  # translate or scanout
            if self.busy:
                self._set_fault(FAULT_BUSY, 0, 0)
                return
            self.busy = True
            self.done = False
            self.scanout_done = False
            self.fault = False
            fields = self._desc_fields(self.desc)
            if value & (1 << 1):
                self._do_scanout(fields)
            else:
                access = fields["access"]
                write = access == ACCESS_WRITE
                exec_ = access == ACCESS_EXEC
                self._do_translate(fields, self.va, write, exec_,
                                   bool(fields["user"]))
