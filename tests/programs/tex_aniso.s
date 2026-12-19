; tex_aniso.s -- raw AISA differential for G6.6o rotated elliptical anisotropy.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner supplies the image and the
; constant bank:
;   0x1000  48-byte descriptor (rb = 0x900 with the RTL launched --const 0x700)
;   0x1100  32 x {u,v} F32 bits
;   0x1300  32 x {ddx_u, ddx_v} F32 bits
;   0x1400  32 x {ddy_u, ddy_v} F32 bits
;   0x1800  packed RGBA8 mip ladder (8x8, 4x4, 2x2, 1x1)
;   0x2000  32 x RGBA result records (16 bytes/lane, lane-major)
;
; Every lane executes one TEX.GRAD with ra..ra+5 carrying u, v, ddx_u, ddx_v,
; ddy_u, ddy_v; the TMU computes the implicit LOD, the derivative-covariance
; eigenvector rotation and the bounded 1/2/4/8-tap elliptical selection.  The runner compares the dumped result words with
; the fixed-point emulator and the directed contract checks.

    .text
    .kernel tex_aniso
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

    MOV R3, 0x900            ; descriptor offset in the constant bank
    TEX.GRAD R12, R6, R3     ; R12..R15 = RGBA result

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
    .org 0x1800
tex:
    .word 0
