; tex_array_aniso.s -- raw AISA differential for array TEX.GRAD anisotropy.
; ra = R4: R4=u, R5=v, R6=ddx_u, R7=ddx_v, R8=ddy_u, R9=ddy_v,
; R11=layer F32 (ra+7); rd R12..R15.
; Inputs: 0x1100 {u,v}, 0x1400 {ddx_u,ddx_v}, 0x1500 {ddy_u,ddy_v},
; 0x1600 layer F32.  Output: 0x2000 RGBA F32 records (16 bytes per lane).
    .text
    .kernel tex_array_aniso
    S2R R1, %tid.x
    SHL R2, R1, 3
    SHL R20, R1, 4
    SHL R21, R1, 2
    MOV R3, 0x900
    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R4, [R28]
    IADD R28, R28, 4
    LDG R5, [R28]
    MOV R28, 0x1400
    MOV R29, 0
    IADD R28, R28, R2
    LDG R6, [R28]
    IADD R28, R28, 4
    LDG R7, [R28]
    MOV R28, 0x1500
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]
    IADD R28, R28, 4
    LDG R9, [R28]
    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R21
    LDG R11, [R28]
    TEX.GRAD R12, R4, R3
    MOV R28, 0x2000
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R12
    IADD R28, R28, 4
    STG [R28], R13
    IADD R28, R28, 4
    STG [R28], R14
    IADD R28, R28, 4
    STG [R28], R15
    EXIT

    .data
    .org 0x1100
array_aniso_data:
    .word 0, 0, 0, 0
