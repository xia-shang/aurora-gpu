; tex_array.s -- raw AISA differential for bounded 2D array textures.
;
; Launch: grid (1,1,1), block (32,1,1).  The descriptor lives in the constant
; bank at 0x900 (image 0x1000 with --const 0x700).  Same kernel runs TEX, TLD,
; TXL and TEX.GRAD with the layer operand in ra+7:
;   ra = R4: R4=u, R5=v, R6=ddx_u/lod, R7=ddx_v, R8=ddy_u, R9=ddy_v,
;            R11=layer (F32 for TEX/TXL/TEX.GRAD)
;   TLD ra = R16: R16=x, R17=y, R23=layer (signed i32)
;   rd = R12..R15 (TEX/TXL/GRAD), R24..R27 (TLD)
; Image inputs:
;   0x1100  32 x {u,v} F32 bits
;   0x1200  32 x {x,y} S32
;   0x1300  32 x lod F32 bits
;   0x1600  32 x layer F32 bits
;   0x1680  32 x layer S32 bits
;   0x1400  32 x {ddx_u,ddx_v} F32 bits
;   0x1500  32 x {ddy_u,ddy_v} F32 bits
; Output: 16 bytes per lane per op:
;   0x2000 TEX, 0x2200 TLD, 0x2400 TXL, 0x2600 TEX.GRAD

    .text
    .kernel tex_array
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per pair
    SHL R20, R1, 4           ; 16 bytes per output record
    SHL R21, R1, 2           ; 4 bytes per scalar
    MOV R3, 0x900            ; descriptor constant-bank offset

    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R4, [R28]            ; u
    IADD R28, R28, 4
    LDG R5, [R28]            ; v

    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R21
    LDG R11, [R28]           ; layer F32 bits (ra+7)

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
    LDG R16, [R28]           ; x
    IADD R28, R28, 4
    LDG R17, [R28]           ; y
    MOV R28, 0x1680
    MOV R29, 0
    IADD R28, R28, R21
    LDG R23, [R28]           ; layer S32 (ra+7 for TLD)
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

    MOV R28, 0x1300
    MOV R29, 0
    IADD R28, R28, R21
    LDG R6, [R28]            ; LOD in ra+2
    TXL R12, R4, R3
    MOV R28, 0x2400
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R12
    IADD R28, R28, 4
    STG [R28], R13
    IADD R28, R28, 4
    STG [R28], R14
    IADD R28, R28, 4
    STG [R28], R15

    MOV R28, 0x1400
    MOV R29, 0
    IADD R28, R28, R2
    LDG R6, [R28]            ; ddx_u
    IADD R28, R28, 4
    LDG R7, [R28]            ; ddx_v
    MOV R28, 0x1500
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]            ; ddy_u
    IADD R28, R28, 4
    LDG R9, [R28]            ; ddy_v
    TEX.GRAD R12, R4, R3
    MOV R28, 0x2600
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
array_data:
    .word 0, 0, 0, 0
