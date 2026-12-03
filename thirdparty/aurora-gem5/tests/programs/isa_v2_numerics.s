; isa_v2_numerics.s -- gem5 arch-gate vector for the AISA v2 narrow formats.
;
; One thread (block 1) loads 32 binary32 values from 0x1000 and, for each,
; stores eight results to 0x2000:
;
;   +0x00 F2F.E4M3   +0x04 F2F.E5M2   +0x08 F2F.F16    +0x0c F2F.BF16
;   +0x10 FP82F.E4M3 +0x14 FP82F.E5M2 +0x18 F2F.F32    +0x1c BF16 widened
;
; Six FP16 add/multiply results follow at 0x2400.  The expected image is
; produced by the reference emulator (sw/aurora_asm/emu.py); nothing here is
; hand-computed.  Inputs cover zeros, signed zeros, normal/subnormal ranges,
; every format's maximum finite value and overflow/tie boundaries, and
; +-inf/NaN.
    .text
    .kernel isa_v2_numerics

    MOV R6, 0x1000
    MOV R7, 0
    MOV R10, 0x2000
    MOV R11, 0
    MOV R20, 32

loop:
    LDG R1, [R6]

    F2F.E4M3 R2, R1
    STG [R10], R2
    F2F.E5M2 R3, R1
    STG [R10+4], R3
    F2F.F16 R4, R1
    STG [R10+8], R4
    F2F.BF16 R5, R1
    STG [R10+12], R5

    FP82F.E4M3 R8, R2
    STG [R10+16], R8
    FP82F.E5M2 R9, R3
    STG [R10+20], R9
    F2F.F32 R12, R4
    STG [R10+24], R12
    SHL R13, R5, 16         ; bfloat16 -> binary32 is an exact left shift
    STG [R10+28], R13

    IADD R10, R10, 32
    IADD R6, R6, 4
    ISUB R20, R20, 1
    SETP.NE P0, R20, 0
    @P0 BRA loop

    ; ---------------------------------------------------------- FP16 arithmetic
    MOV R10, 0x2400
    MOV R11, 0

    MOV R1, 0x3c00          ; 1.0h
    MOV R2, 0x4000          ; 2.0h
    FADD.F16 R3, R1, R2
    STG [R10], R3
    FMUL.F16 R3, R1, R2
    STG [R10+4], R3

    MOV R1, 0x7bff          ; 65504h, maximum finite
    FADD.F16 R3, R1, R1     ; overflows to +inf
    STG [R10+8], R3

    MOV R1, 0x7c00          ; +inf
    MOV R2, 0xfc00          ; -inf
    FADD.F16 R3, R1, R2     ; invalid -> canonical quiet NaN
    STG [R10+12], R3

    MOV R1, 0x3c01          ; 1.0009765625h
    MOV R2, 0x3c00          ; 1.0h; sum is a tie at 2.0 -> even
    FADD.F16 R3, R1, R2
    STG [R10+16], R3

    MOV R1, 0x3555          ; 0.333251953125h
    FMUL.F16 R3, R1, R1
    STG [R10+20], R3

    EXIT

    .data
    .org 0x1000
    .word 0x00000000, 0x80000000, 0x3f800000, 0xbf800000
    .word 0x3fc00000, 0x40100000, 0x3dcccccd, 0x40490fdb
    .word 0x43e00000, 0x43e80000, 0x43f00000, 0x3b000000
    .word 0x3a800000, 0x37800000, 0x37000000, 0x322bcc77
    .word 0x477fe000, 0x477ff000, 0x47600000, 0x476a6000
    .word 0x4e6e6b28, 0x7f800000, 0xff800000, 0x7fc00000
    .word 0x3eaaaaab, 0xbfa00000, 0x3727c5ac, 0x42280000
    .word 0x340637bd, 0x47f12000, 0xc0600000, 0x40e00000
