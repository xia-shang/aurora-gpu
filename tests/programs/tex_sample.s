; tex_sample.s -- raw AISA differential for the G6.6b RTL texture unit.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner supplies the image and the
; constant bank:
;   .data image (loaded at 0x1000):
;     0x1000  descriptor (rb = 0x900; RTL is launched with --const 0x700, so
;             const+0x900 addresses this descriptor)
;     0x1100  32 x {u,v} F32 bits for TEX
;     0x1200  32 x {x,y} S32 for TLD
;     0x1400  8x8 RGBA8 texels
;     0x2000  TEX result: 32 x RGBA F32 bits (rd..rd+3)
;     0x2400  TLD result: 32 x RGBA F32 bits
;
; Every lane executes one TEX and one TLD and stores the four F32 words.  The
; runner compares the dumped image word-for-word with the fixed-point emulator.

    .text
    .kernel tex_sample
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per (u,v) or (x,y)
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]             ; u bits
    IADD R4, R4, 4
    LDG R7, [R4]             ; v bits
    MOV R3, 0x900            ; descriptor offset in the constant bank
    TEX R8, R6, R3           ; R8..R11 = RGBA F32

    MOV R4, 0x1200
    MOV R5, 0
    IADD R4, R4, R2
    LDG R20, [R4]            ; x
    IADD R4, R4, 4
    LDG R21, [R4]            ; y
    TLD R12, R20, R3         ; R12..R15 = RGBA F32

    SHL R22, R1, 4           ; 16 bytes per result record
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R8
    IADD R4, R4, 4
    STG [R4], R9
    IADD R4, R4, 4
    STG [R4], R10
    IADD R4, R4, 4
    STG [R4], R11

    MOV R4, 0x2400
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
    .org 0x1400
tex:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
