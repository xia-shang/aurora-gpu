; tex_dref.s -- raw AISA differential for G6.6e depth-compare sampling.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner supplies the image and the
; constant bank:
;   0x1000  48-byte descriptor (rb = 0x900 with the RTL launched --const 0x700)
;   0x1100  32 x {u,v} F32 bits
;   0x1280  32 x reference F32 bits (ra+2)
;   0x4000  depth image (R8/R16/D16/D32, runner-selected format)
;   0x2000  TEX result: 32 x RGBA F32 bits (all four words are the result)
;
; One TEX per lane with the compare reference in ra+2; the runner compares the
; dump word-for-word with the fixed-point emulator (the RTL/emulator contract).

    .text
    .kernel tex_dref
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per (u,v)
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]             ; u bits
    IADD R4, R4, 4
    LDG R7, [R4]             ; v bits
    SHL R2, R1, 2            ; 4 bytes per reference
    MOV R4, 0x1280
    MOV R5, 0
    IADD R4, R4, R2
    LDG R8, [R4]             ; depth reference bits (ra+2)
    MOV R3, 0x900            ; descriptor offset in the constant bank
    TEX R12, R6, R3          ; R12..R15 = compare result F32

    SHL R22, R1, 4           ; 16 bytes per result record
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R12
    IADD R4, R4, 4
    STG [R4], R13
    IADD R4, R4, 4
    STG [R4], R14
    IADD R4, R4, 4
    STG [R4], R15
    EXIT

    .data
    .org 0x4000
tex:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
