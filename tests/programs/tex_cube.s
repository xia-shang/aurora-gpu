; tex_cube.s -- raw AISA differential for bounded cube/cube-array sampling.
;
; Launch: grid (1,1,1), block (32,1,1).  Descriptor constant bank at 0x900.
; Operand block ra = R8: R8=x, R9=y, R10=ddx_u/lod, R11=ddx_v,
; R12=ddy_u, R13=ddy_v, R14=z (ra+6), R15=layer/cube-index (ra+7);
; destination rd = R16..R19.
; Inputs:
;   0x1100  32 x {x,y} F32 direction
;   0x1200  32 x z F32
;   0x1300  32 x layer F32 (cube array index)
;   0x1400  32 x lod F32
;   0x1500  32 x {ddx_u,ddx_v} F32
;   0x1600  32 x {ddy_u,ddy_v} F32
; Outputs (16 bytes per lane per op):
;   0x2000 TEX, 0x2200 TXL, 0x2400 TEX.GRAD

    .text
    .kernel tex_cube
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per pair
    SHL R20, R1, 4           ; 16 bytes per output record
    SHL R21, R1, 2           ; 4 bytes per scalar
    MOV R3, 0x900            ; descriptor constant-bank offset

    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]            ; x (ra+0)
    IADD R28, R28, 4
    LDG R9, [R28]            ; y (ra+1)

    MOV R28, 0x1200
    MOV R29, 0
    IADD R28, R28, R21
    LDG R14, [R28]           ; z (ra+6)

    MOV R28, 0x1300
    MOV R29, 0
    IADD R28, R28, R21
    LDG R15, [R28]           ; layer F32 bits (ra+7)

    TEX R16, R8, R3
    MOV R28, 0x2000
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R16
    IADD R28, R28, 4
    STG [R28], R17
    IADD R28, R28, 4
    STG [R28], R18
    IADD R28, R28, 4
    STG [R28], R19

    MOV R28, 0x1400
    MOV R29, 0
    IADD R28, R28, R21
    LDG R10, [R28]           ; LOD in ra+2
    TXL R16, R8, R3
    MOV R28, 0x2200
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R16
    IADD R28, R28, 4
    STG [R28], R17
    IADD R28, R28, 4
    STG [R28], R18
    IADD R28, R28, 4
    STG [R28], R19

    MOV R28, 0x1500
    MOV R29, 0
    IADD R28, R28, R2
    LDG R10, [R28]           ; ddx_u
    IADD R28, R28, 4
    LDG R11, [R28]           ; ddx_v
    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R2
    LDG R12, [R28]           ; ddy_u
    IADD R28, R28, 4
    LDG R13, [R28]           ; ddy_v
    TEX.GRAD R16, R8, R3
    MOV R28, 0x2400
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R16
    IADD R28, R28, 4
    STG [R28], R17
    IADD R28, R28, 4
    STG [R28], R18
    IADD R28, R28, 4
    STG [R28], R19
    EXIT

    .data
    .org 0x1100
tex_cube_data:
    .word 0, 0, 0, 0
