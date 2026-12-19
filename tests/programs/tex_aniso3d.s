; tex_aniso3d.s -- raw AISA differential for G6.6p volume/3D anisotropy
; and shadow-compare anisotropy.
;
; Launch: grid (1,1,1), block (32,1,1).  Operand block ra = R4:
;   R4=u/ref? no: R4=u, R5=v, R6=ddx_u, R7=ddx_v, R8=ddy_u, R9=ddy_v,
;   R10=compare reference (ra+6), R11=layer/W F32 (ra+7),
;   rc=R12 -> R12=ddx_w, R13=ddy_w (volume W derivatives).
; rb = R3 descriptor offset; rd = R16..R19.
; Inputs: 0x1100 {u,v}, 0x1300 {ddx_u,ddx_v}, 0x1400 {ddy_u,ddy_v},
; 0x1500 {ddx_w,ddy_w}, 0x1280 reference F32, 0x1600 layer/W F32.
; Output: 0x2000 RGBA F32 records (16 bytes per lane).
    .text
    .kernel tex_aniso3d
    S2R R1, %tid.x
    SHL R2, R1, 3
    SHL R21, R1, 2
    SHL R20, R1, 4
    MOV R3, 0x900

    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R4, [R28]
    IADD R28, R28, 4
    LDG R5, [R28]

    MOV R28, 0x1300
    MOV R29, 0
    IADD R28, R28, R2
    LDG R6, [R28]
    IADD R28, R28, 4
    LDG R7, [R28]

    MOV R28, 0x1400
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]
    IADD R28, R28, 4
    LDG R9, [R28]

    MOV R28, 0x1500
    MOV R29, 0
    IADD R28, R28, R2
    LDG R12, [R28]
    IADD R28, R28, 4
    LDG R13, [R28]

    MOV R28, 0x1280
    MOV R29, 0
    IADD R28, R28, R21
    LDG R10, [R28]

    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R21
    LDG R11, [R28]

    TEX.GRAD R16, R4, R3, R12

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
    EXIT

    .data
    .org 0x1100
aniso3d_data:
    .word 0, 0, 0, 0
