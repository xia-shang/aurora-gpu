#!/usr/bin/env python3
"""Hand-assemble the first RTL smoke test (no assembler dependency)."""
import os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sw"))
from aurora_asm.isa import Instruction, encode

CLS_ALU, CLS_MEM, CLS_CTRL, CLS_MISC = 0, 2, 3, 4
IADD, SHL = 0, 7
LDG, STG = 0, 1
EXIT = 3
MOV, S2R = 0, 1
TID_X = 2
U32 = 4

def ins(cls, op, rd=0, ra=0, rb=0, rc=0, imm=0, typ=0, immform=False):
    return encode(Instruction(cls=cls, op=op | (0x20 if immform else 0),
                              rd=rd, ra=ra, rb=rb, rc=rc,
                              imm18=imm & 0x3FFFF, typ=typ))

prog = [
    ins(CLS_MISC, S2R, rd=1, imm=TID_X),
    ins(CLS_ALU, SHL, rd=1, ra=1, imm=2, immform=True),
    ins(CLS_MISC, MOV, rd=2, imm=0x1000, immform=True),
    ins(CLS_MISC, MOV, rd=3, imm=0, immform=True),
    ins(CLS_ALU, IADD, rd=4, ra=2, rb=1),
    ins(CLS_MISC, MOV, rd=5, imm=0, immform=True),
    ins(CLS_MEM, LDG, rd=6, ra=4, typ=U32),
    ins(CLS_MISC, MOV, rd=7, imm=0x1100, immform=True),
    ins(CLS_MISC, MOV, rd=8, imm=0, immform=True),
    ins(CLS_ALU, IADD, rd=9, ra=7, rb=1),
    ins(CLS_MISC, MOV, rd=10, imm=0, immform=True),
    ins(CLS_MEM, LDG, rd=11, ra=9, typ=U32),
    ins(CLS_ALU, IADD, rd=12, ra=6, rb=11),
    ins(CLS_MISC, MOV, rd=13, imm=0x1200, immform=True),
    ins(CLS_MISC, MOV, rd=14, imm=0, immform=True),
    ins(CLS_ALU, IADD, rd=15, ra=13, rb=1),
    ins(CLS_MISC, MOV, rd=16, imm=0, immform=True),
    ins(CLS_MEM, STG, ra=15, rb=12, typ=U32),
    ins(CLS_CTRL, EXIT),
]

img = bytearray(0x1400)
for i, w in enumerate(prog):
    struct.pack_into("<Q", img, i * 8, w)
for i in range(32):
    struct.pack_into("<I", img, 0x1000 + 4 * i, i)
    struct.pack_into("<I", img, 0x1100 + 4 * i, 100 + i)
out = sys.argv[1] if len(sys.argv) > 1 else "build/smoke.img"
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "wb").write(img)
print(f"wrote {out}: {len(img)} bytes, {len(prog)} instructions")
