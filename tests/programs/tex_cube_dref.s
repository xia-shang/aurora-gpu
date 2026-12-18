; tex_cube_dref.s -- raw AISA cube depth-compare TEX (explicit Lod 0).
; ra = R8: R8=x, R9=y, R10=dref (ra+2), R14=z (ra+6), R15=layer (ra+7).
; Inputs: 0x1100 {x,y}, 0x1200 z, 0x1300 layer F32, 0x1700 compare ref F32.
; Output: 0x2000 TEX compare result replicated RGBA F32.

    .text
    .kernel tex_cube_dref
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
    MOV R28, 0x1700
    MOV R29, 0
    IADD R28, R28, R21
    LDG R10, [R28]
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
tex_cube_dref_data:
    .word 0, 0, 0, 0
