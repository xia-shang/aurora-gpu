; isa_fp.s -- gem5 arch-gate instruction vector for the AISA FP class.
;
; One thread (block 1) loads five exact binary32 values from 0x1000 and writes
; deterministic results to 0x2000.  Values are chosen so every result is exactly
; representable in binary32; the golden image still comes from the reference
; emulator.
    .text
    .kernel isa_fp

    MOV R6, 0x1000
    MOV R7, 0
    LDG R1, [R6+0]          ; 1.5
    LDG R2, [R6+4]          ; 2.25
    LDG R3, [R6+8]          ; 4.0
    LDG R4, [R6+12]         ; 0.5
    LDG R5, [R6+16]         ; -1.5

    MOV R10, 0x2000
    MOV R11, 0

    FADD R8, R1, R2
    STG [R10], R8
    IADD R10, R10, 4

    FSUB R8, R1, R2
    STG [R10], R8
    IADD R10, R10, 4

    FMUL R8, R1, R2
    STG [R10], R8
    IADD R10, R10, 4

    FFMA R8, R1, R2, R4
    STG [R10], R8
    IADD R10, R10, 4

    FMIN R8, R1, R2
    STG [R10], R8
    IADD R10, R10, 4

    FMAX R8, R1, R2
    STG [R10], R8
    IADD R10, R10, 4

    FDIV R8, R3, R4         ; 4.0 / 0.5 = 8.0
    STG [R10], R8
    IADD R10, R10, 4

    FSQRT R8, R3            ; sqrt(4.0) = 2.0
    STG [R10], R8
    IADD R10, R10, 4

    F2I.S32 R8, R2          ; 2.25 -> 2
    STG [R10], R8
    IADD R10, R10, 4

    F2I.U32 R8, R2
    STG [R10], R8
    IADD R10, R10, 4

    MOV R9, 3
    I2F.S32 R8, R9          ; 3 -> 3.0
    STG [R10], R8
    IADD R10, R10, 4

    I2F.U32 R8, R9
    STG [R10], R8
    IADD R10, R10, 4

    FRCP R8, R3             ; 1/4.0 = 0.25
    STG [R10], R8
    IADD R10, R10, 4

    FRSQ R8, R3             ; 1/sqrt(4.0) = 0.5
    STG [R10], R8
    IADD R10, R10, 4

    FABS R8, R5
    STG [R10], R8
    IADD R10, R10, 4

    FNEG R8, R1
    STG [R10], R8
    IADD R10, R10, 4

    FSETP.LT P0, R1, R2
    FSEL R8, R1, R2, P0
    STG [R10], R8
    IADD R10, R10, 4

    FLO R8, R3
    STG [R10], R8
    IADD R10, R10, 4

    EXIT

    .data
    .org 0x1000
    .word 0x3fc00000        ; 1.5
    .word 0x40100000        ; 2.25
    .word 0x40800000        ; 4.0
    .word 0x3f000000        ; 0.5
    .word 0xbfc00000        ; -1.5
    .word 0
    .word 0
    .word 0
