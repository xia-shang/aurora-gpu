; tex_tld_rawdepth.s -- raw AISA differential for the bounded B1 raw-depth
; TLD path (compare-enabled D32_SFLOAT 2D/2D-array descriptors).
;
; Launch: grid (1,1,1), block (32,1,1).  Inputs:
;   0x1000  descriptor (rb = 0x900 with the RTL launched --const 0x700)
;   0x1200  32 x {x,y} S32 texel coordinates
;   0x4100  4x4 D32_SFLOAT depth image (runner-selected)
; Output: 0x2000 32 x RGBA F32 bits (raw depth, 0, 0, 1.0).
    .text
    .kernel tex_tld_rawdepth
    S2R R1, %tid.x
    SHL R2, R1, 3
    MOV R4, 0x1200
    MOV R5, 0
    IADD R4, R4, R2
    LDG R20, [R4]
    IADD R4, R4, 4
    LDG R21, [R4]
    MOV R3, 0x900
    TLD R12, R20, R3
    SHL R22, R1, 4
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
    .org 0x4100
tex:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
