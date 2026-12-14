; tex_grad.s -- raw AISA differential for the G6.6f implicit-LOD TMU.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner supplies the image and the
; constant bank:
;   0x1000  five 48-byte descriptors (rb = 0x900/0x930/0x960/0x990/0x9c0 with
;           the RTL launched --const 0x700)
;   0x1100  32 x {u,v} F32 bits
;   0x1300  32 x {ddx_u, ddx_v} F32 bits
;   0x1400  32 x {ddy_u, ddy_v} F32 bits
;   0x1800  packed RGBA8 mip ladder (8x8, 4x4, 2x2, 1x1), solid per level
;   0x2000  five 32-lane result records, 16 bytes each, lane-major (80 B/lane)
;
; Every lane executes one TEX.GRAD per descriptor.  ra..ra+5 carry
; u, v, ddx_u, ddx_v, ddy_u, ddy_v; the TMU computes rho/LOD and the mip pair.
; The runner compares every result word with the fixed-point emulator.

    .text
    .kernel tex_grad
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per (u,v) or derivative pair

    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]             ; u bits
    IADD R4, R4, 4
    LDG R7, [R4]             ; v bits

    MOV R4, 0x1300
    MOV R5, 0
    IADD R4, R4, R2
    LDG R8, [R4]             ; ddx_u
    IADD R4, R4, 4
    LDG R9, [R4]             ; ddx_v

    MOV R4, 0x1400
    MOV R5, 0
    IADD R4, R4, R2
    LDG R10, [R4]            ; ddy_u
    IADD R4, R4, 4
    LDG R11, [R4]            ; ddy_v

    MOV R3, 0x900            ; nearest mip, no trilinear
    TEX.GRAD R12, R6, R3
    MOV R3, 0x930            ; trilinear
    TEX.GRAD R16, R6, R3
    MOV R3, 0x960            ; trilinear + Q4.4 bias (+0.5)
    TEX.GRAD R20, R6, R3
    MOV R3, 0x990            ; trilinear + Q4.4 bias (-0.5)
    TEX.GRAD R24, R6, R3
    MOV R3, 0x9c0            ; trilinear, minLod=1 maxLod=2
    TEX.GRAD R28, R6, R3

    SHL R2, R1, 6            ; lane*64
    SHL R3, R1, 4            ; lane*16
    IADD R2, R2, R3          ; lane*80: five 16-byte records per lane
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R2
    STG [R4], R12
    IADD R4, R4, 4
    STG [R4], R13
    IADD R4, R4, 4
    STG [R4], R14
    IADD R4, R4, 4
    STG [R4], R15
    IADD R4, R4, 4
    STG [R4], R16
    IADD R4, R4, 4
    STG [R4], R17
    IADD R4, R4, 4
    STG [R4], R18
    IADD R4, R4, 4
    STG [R4], R19
    IADD R4, R4, 4
    STG [R4], R20
    IADD R4, R4, 4
    STG [R4], R21
    IADD R4, R4, 4
    STG [R4], R22
    IADD R4, R4, 4
    STG [R4], R23
    IADD R4, R4, 4
    STG [R4], R24
    IADD R4, R4, 4
    STG [R4], R25
    IADD R4, R4, 4
    STG [R4], R26
    IADD R4, R4, 4
    STG [R4], R27
    IADD R4, R4, 4
    STG [R4], R28
    IADD R4, R4, 4
    STG [R4], R29
    IADD R4, R4, 4
    STG [R4], R30
    IADD R4, R4, 4
    STG [R4], R31
    EXIT

    .data
    .org 0x1800
tex:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
