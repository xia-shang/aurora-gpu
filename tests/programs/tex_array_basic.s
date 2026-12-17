; tex_array_basic.s -- raw AISA differential for array TEX/TLD (integer,
; RGBA8 and depth-fetch formats that reject LOD/compare features).
;
; ra = R4 for TEX (u R4, v R5, layer F32 R11 = ra+7); rd R12..R15.
; ra = R16 for TLD (x R16, y R17, layer S32 R23 = ra+7); rd R24..R27.
; Inputs: 0x1100 {u,v}, 0x1200 {x,y}, 0x1600 layer F32, 0x1680 layer S32.
; Outputs: 0x2000 TEX, 0x2200 TLD (16 bytes per lane each).

    .text
    .kernel tex_array_basic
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
    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R21
    LDG R11, [R28]
    TEX R12, R4, R3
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

    MOV R28, 0x1200
    MOV R29, 0
    IADD R28, R28, R2
    LDG R16, [R28]
    IADD R28, R28, 4
    LDG R17, [R28]
    MOV R28, 0x1680
    MOV R29, 0
    IADD R28, R28, R21
    LDG R23, [R28]
    TLD R24, R16, R3
    MOV R28, 0x2200
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R24
    IADD R28, R28, 4
    STG [R28], R25
    IADD R28, R28, 4
    STG [R28], R26
    IADD R28, R28, 4
    STG [R28], R27
    EXIT

    .data
    .org 0x1100
array_basic_data:
    .word 0, 0, 0, 0
