"""Tiny clean-room RV32I emitter for directed MCU firmware tests.

Only the handful of integer/load/store/branch instructions needed by the
G4.4.4b MCU aperture differential are emitted. The resulting binary is loaded
into the MCU's private SRAM through the existing host MCU_RAM_* registers by
the simulator's normal `FW` script command; no host shortcut reaches MCU MMIO
or device memory.
"""
from __future__ import annotations

REG = {
    "zero": 0, "ra": 1, "sp": 2, "gp": 3, "tp": 4,
    "t0": 5, "t1": 6, "t2": 7, "s0": 8, "s1": 9,
    "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15,
    "a6": 16, "a7": 17, "s2": 18, "s3": 19, "s4": 20, "s5": 21,
    "s6": 22, "s7": 23, "s8": 24, "s9": 25, "s10": 26, "s11": 27,
    "t3": 28, "t4": 29, "t5": 30, "t6": 31,
}


def r(rd, rs1, rs2, funct3, funct7, opcode):
    return (((funct7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) |
            ((rs1 & 0x1F) << 15) | ((funct3 & 7) << 12) |
            ((rd & 0x1F) << 7) | (opcode & 0x7F))


def i(imm, rs1, funct3, rd, opcode):
    return (((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) |
            ((funct3 & 7) << 12) | ((rd & 0x1F) << 7) | (opcode & 0x7F))


def s(imm, rs2, rs1, funct3, opcode):
    imm &= 0xFFF
    return ((((imm >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) |
            ((rs1 & 0x1F) << 15) | ((funct3 & 7) << 12) |
            ((imm & 0x1F) << 7) | (opcode & 0x7F))


def b(imm, rs2, rs1, funct3, opcode):
    imm &= 0x1FFF
    return ((((imm >> 12) & 1) << 31) |
            (((imm >> 5) & 0x3F) << 25) |
            ((rs2 & 0x1F) << 20) |
            ((rs1 & 0x1F) << 15) |
            ((funct3 & 7) << 12) |
            (((imm >> 1) & 0xF) << 8) |
            (((imm >> 11) & 1) << 7) |
            (opcode & 0x7F))


def u(imm20, rd, opcode):
    return (((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) |
            (opcode & 0x7F))


class Asm:
    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int, int]] = []

    def _rd(self, name) -> int:
        return REG[name] if isinstance(name, str) else int(name)

    def pc(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"duplicate label {name}")
        self.labels[name] = self.pc()

    def addi(self, rd, rs1, imm):
        self.emit(i(imm, self._rd(rs1), 0, self._rd(rd), 0x13))

    def andi(self, rd, rs1, imm):
        self.emit(i(imm, self._rd(rs1), 7, self._rd(rd), 0x13))

    def ori(self, rd, rs1, imm):
        self.emit(i(imm, self._rd(rs1), 6, self._rd(rd), 0x13))

    def slli(self, rd, rs1, shamt):
        self.emit(i(shamt & 0x1F, self._rd(rs1), 1, self._rd(rd), 0x13))

    def srli(self, rd, rs1, shamt):
        self.emit(i(shamt & 0x1F, self._rd(rs1), 5, self._rd(rd), 0x13))

    def add(self, rd, rs1, rs2):
        self.emit(r(self._rd(rd), self._rd(rs1), self._rd(rs2), 0, 0, 0x33))

    def lui(self, rd, imm20):
        self.emit(u(imm20, self._rd(rd), 0x37))

    def lw(self, rd, rs1, imm=0):
        self.emit(i(imm, self._rd(rs1), 2, self._rd(rd), 0x03))

    def sw(self, rs2, rs1, imm=0):
        self.emit(s(imm, self._rd(rs2), self._rd(rs1), 2, 0x23))

    def beq(self, rs1, rs2, label):
        self._branch(0, rs1, rs2, label)

    def bne(self, rs1, rs2, label):
        self._branch(1, rs1, rs2, label)

    def _branch(self, funct3, rs1, rs2, label):
        idx = len(self.words)
        self.emit(b(0, self._rd(rs2), self._rd(rs1), funct3, 0x63))
        self.fixups.append((idx, label, "b"))

    def li(self, rd, value: int) -> None:
        val = value & 0xFFFFFFFF
        lo = val & 0xFFF
        if lo & 0x800:
            lo -= 0x1000
        hi = ((val - lo) >> 12) & 0xFFFFF
        rd_i = self._rd(rd)
        if hi != 0:
            self.lui(rd, hi)
            if lo != 0:
                self.addi(rd, rd, lo)
        else:
            self.addi(rd, "zero", lo)

    def branch_to(self, rs1, rs2, label, funct3=0):
        idx = len(self.words)
        self.emit(b(0, self._rd(rs2), self._rd(rs1), funct3, 0x63))
        self.fixups.append((idx, label, "b"))

    def delay(self, count: int, reg="t6", label_prefix="dly") -> None:
        if count <= 0:
            return
        lbl = f"{label_prefix}_{len(self.words)}"
        self.li(reg, count)
        self.label(lbl)
        self.addi(reg, reg, -1)
        self.bne(reg, "zero", lbl)

    def resolve(self) -> bytes:
        for idx, label, kind in self.fixups:
            if label not in self.labels:
                raise ValueError(f"undefined label {label}")
            target = self.labels[label]
            off = target - idx * 4
            if kind != "b":
                raise AssertionError(kind)
            if off < -4096 or off > 4094 or (off & 1):
                raise ValueError(f"branch out of range: {label} {off}")
            word = self.words[idx]
            # Re-encode B-type offset while preserving rs/funct/opcode.
            rs2 = (word >> 20) & 0x1F
            rs1 = (word >> 15) & 0x1F
            funct3 = (word >> 12) & 7
            self.words[idx] = b(off, rs2, rs1, funct3, 0x63)
        return b"".join(w.to_bytes(4, "little") for w in self.words)
