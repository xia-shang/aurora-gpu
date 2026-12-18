; tex_array_dref.s -- raw AISA differential for array depth-compare TEX.
;
; ra = R6: R6=u, R7=v, R8=reference (ra+2), R13=layer F32 bits (ra+7);
; rd R24..R27.  Inputs: 0x1100 {u,v}, 0x1700 reference, 0x1600 layer F32.
; Output: 0x2000 compare result records (16 bytes per lane).

    .text
    .kernel tex_array_dref
    S2R R1, %tid.x
    SHL R2, R1, 3
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    IADD R4, R4, 4
    LDG R7, [R4]
    SHL R21, R1, 2
    MOV R4, 0x1700
    MOV R5, 0
    IADD R4, R4, R21
    LDG R8, [R4]
    MOV R4, 0x1600
    MOV R5, 0
    IADD R4, R4, R21
    LDG R13, [R4]
    MOV R3, 0x900
    TEX R24, R6, R3
    SHL R22, R1, 4
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R24
    IADD R4, R4, 4
    STG [R4], R25
    IADD R4, R4, 4
    STG [R4], R26
    IADD R4, R4, 4
    STG [R4], R27
    EXIT

    .data
    .org 0x1100
array_dref_data:
    .word 0, 0, 0, 0
