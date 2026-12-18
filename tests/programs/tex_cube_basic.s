; tex_cube_basic.s -- raw AISA cube TEX-only differential (formats without
; TXL/TEX.GRAD: integer, BC, ASTC, RGBA8).
;
; ra = R8: R8=x, R13=y?  Use ra=R12: R12=x, R13=y, R18=z (ra+6),
; R19=layer F32 (ra+7); rd=R20..R23?  Register block must fit <=31:
; choose ra=R8: R8=x, R9=y, R14=z, R15=layer; rd=R16..R19.
; Inputs: 0x1100 {x,y}, 0x1200 z, 0x1300 layer F32.
; Output: 0x2000 TEX (16 bytes/lane).

    .text
    .kernel tex_cube_basic
    S2R R1, %tid.x
    SHL R2, R1, 3
    SHL R20, R1, 4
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
    EXIT

    .data
    .org 0x1100
tex_cube_basic_data:
    .word 0, 0, 0, 0
