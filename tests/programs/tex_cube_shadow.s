; tex_cube_shadow.s -- raw AISA implicit-LOD cube shadow compare.
;
; Uses the class-5 TEX.CUBE opcode 9 (gradient cube-shadow compare form).
; Operand block ra = R8: R8=x, R9=y, R10..R13=ddx_u/ddx_v/ddy_u/ddy_v,
; R14=z, R15=layer F32; rb = R3 descriptor offset; rc = R4 compare reference.
; Inputs: 0x1100 {x,y}, 0x1200 z, 0x1300 layer F32, 0x1500 {ddx}, 0x1600
; {ddy}, 0x1700 reference F32.  Output: 0x2000 compare result RGBA F32.

    .text
    .kernel tex_cube_shadow
    S2R R1, %tid.x
    SHL R2, R1, 3
    SHL R22, R1, 4
    SHL R21, R1, 2
    MOV R3, 0x900

    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]
    IADD R28, R28, 4
    LDG R9, [R28]

    MOV R28, 0x1200
    MOV R29, 0
    IADD R28, R28, R21
    LDG R14, [R28]

    MOV R28, 0x1300
    MOV R29, 0
    IADD R28, R28, R21
    LDG R15, [R28]

    MOV R28, 0x1500
    MOV R29, 0
    IADD R28, R28, R2
    LDG R10, [R28]
    IADD R28, R28, 4
    LDG R11, [R28]

    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R2
    LDG R12, [R28]
    IADD R28, R28, 4
    LDG R13, [R28]

    MOV R28, 0x1700
    MOV R29, 0
    IADD R28, R28, R21
    LDG R4, [R28]

    TEX.CUBE R16, R8, R3, R4
    MOV R28, 0x2000
    MOV R29, 0
    IADD R28, R28, R22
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
tex_cube_shadow_data:
    .word 0, 0, 0, 0
