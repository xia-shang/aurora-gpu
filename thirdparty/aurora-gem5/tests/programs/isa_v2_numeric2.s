; isa_v2_numeric2.s -- gem5 arch-gate vector for the AISA v2 G1.3 numerics.
;
; One thread (block 1) exercises the class-7 numeric-format reference slice:
;
;   TF32      F2F.TF32 round + TF322F reinterpretation, 20 binary32 inputs
;   BF16      F2F.BF16 narrow + BF162F widening of the same inputs
;   INT8/4    I2I.S8/U8/S4/U4 saturating conversions, 20 int32 inputs
;   INT4      PACK.S4/U4 and UNPACK.S4/U4 packing order, 4 input pairs
;
; Result layout (0x2000.., expected image produced by the reference emulator
; in sw/aurora_asm/emu.py; nothing here is hand-computed):
;
;   0x2000 + 16*i  F2F.TF32, TF322F, F2F.BF16, BF162F        i = 0..19
;   0x2140 + 16*i  I2I.S8, I2I.U8, I2I.S4, I2I.U4            i = 0..19
;   0x2280 + 24*i  PACK.S4, PACK.U4, UNPACK.S4 pair,
;                  UNPACK.U4 pair                            i = 0..3
;
; The inputs cover zeros/signed zeros, RNE ties (down/up/carry), subnormal
; underflow and the subnormal-to-normal carry, maximum finite, overflow to
; infinity, +/-inf and quiet/signalling NaN payloads; integer saturation is
; covered at every boundary; the four INT4 input pairs cover nibble order,
; saturation in both directions and signed/unsigned interpretation.
    .text
    .kernel isa_v2_numeric2

    ; ------------------------------------------------- TF32 / BF16 widening
    MOV R6, 0x1000
    MOV R7, 0
    MOV R10, 0x2000
    MOV R11, 0
    MOV R20, 20

tf32_loop:
    LDG R1, [R6]
    F2F.TF32 R2, R1
    STG [R10], R2
    TF322F R3, R2
    STG [R10+4], R3
    F2F.BF16 R4, R1
    STG [R10+8], R4
    BF162F R5, R4
    STG [R10+12], R5
    IADD R10, R10, 16
    IADD R6, R6, 4
    ISUB R20, R20, 1
    SETP.NE P0, R20, 0
    @P0 BRA tf32_loop

    ; -------------------------------------------------- integer saturation
    MOV R6, 0x1050
    MOV R7, 0
    MOV R10, 0x2140
    MOV R11, 0
    MOV R20, 20

int_loop:
    LDG R1, [R6]
    I2I.S8 R2, R1
    STG [R10], R2
    I2I.U8 R3, R1
    STG [R10+4], R3
    I2I.S4 R4, R1
    STG [R10+8], R4
    I2I.U4 R5, R1
    STG [R10+12], R5
    IADD R10, R10, 16
    IADD R6, R6, 4
    ISUB R20, R20, 1
    SETP.NE P0, R20, 0
    @P0 BRA int_loop

    ; ---------------------------------------------- INT4 pack/unpack order
    MOV R6, 0x10a0
    MOV R7, 0
    MOV R10, 0x2280
    MOV R11, 0
    MOV R20, 4

pack_loop:
    LDG.64 R2, [R6]
    PACK.S4 R4, R2
    PACK.U4 R5, R2
    STG [R10], R4
    STG [R10+4], R5
    UNPACK.S4 R12, R4
    STG.64 [R10+8], R12
    UNPACK.U4 R14, R5
    STG.64 [R10+16], R14
    IADD R10, R10, 24
    IADD R6, R6, 8
    ISUB R20, R20, 1
    SETP.NE P0, R20, 0
    @P0 BRA pack_loop

    EXIT

    .data
    .org 0x1000
    ; 20 binary32 inputs (0x1000..0x104f)
    .word 0x00000000, 0x80000000, 0x3f800000, 0x3fc00000
    .word 0x3f801000, 0x3f803000, 0x3ffff000, 0x3ffff800
    .word 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000
    .word 0x7fc00000, 0x7fa00001, 0xffc00000, 0x00000001
    .word 0x007fffff, 0x00800000, 0x3eaaaaab, 0x7f7fe000

    ; 20 signed int32 inputs (0x1050..0x109f)
    .word 0, 1, 0xffffffff, 127
    .word 128, 0xffffff80, 0xffffff7f, 255
    .word 256, 0xffffff00, 7, 8
    .word 0xfffffff8, 0xfffffff7, 15, 16
    .word 0xfffffff0, 0x7fffffff, 0x80000000, 0x0000ffff

    ; 4 x 8 signed int8 pack inputs (0x10a0..0x10bf)
    .word 0x07ff0100, 0x08807ff8
    .word 0xf0100ff7, 0xfe029c64
    .word 0x01ff7f80, 0xf708f800
    .word 0xfb05fd03, 0xfa06f50b
