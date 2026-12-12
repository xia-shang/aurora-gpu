; tex_mip.s -- raw AISA differential for the G6.6c mip/trilinear/sRGB TMU.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner supplies the image and the
; constant bank:
;   0x1000  48-byte descriptor (rb = 0x900 with the RTL launched --const 0x700)
;   0x1100  32 x {u,v} F32 bits
;   0x1300  32 x lod F32 bits
;   0x1400  packed RGBA8 mip ladder (8x8, 4x4, 2x2, 1x1)
;   0x2000  TEX result: 32 x RGBA F32 bits (descriptor LOD bias)
;   0x2400  TXL result: 32 x RGBA F32 bits (explicit per-lane LOD)
;
; Every lane executes one TEX and one TXL and stores the four F32 words.  The
; runner compares both dumped records word-for-word with the fixed-point
; emulator.

    .text
    .kernel tex_mip
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per (u,v) or lod
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]             ; u bits
    IADD R4, R4, 4
    LDG R7, [R4]             ; v bits
    MOV R4, 0x1300
    MOV R5, 0
    IADD R4, R4, R2
    LDG R8, [R4]             ; explicit lod bits
    MOV R3, 0x900            ; descriptor offset in the constant bank
    TEX R16, R6, R3          ; R16..R19 = RGBA (descriptor bias); keep R8 lod
    TXL R12, R6, R3          ; R12..R15 = RGBA (explicit lod in R8)

    SHL R22, R1, 4           ; 16 bytes per result record
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R16
    IADD R4, R4, 4
    STG [R4], R17
    IADD R4, R4, 4
    STG [R4], R18
    IADD R4, R4, 4
    STG [R4], R19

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
