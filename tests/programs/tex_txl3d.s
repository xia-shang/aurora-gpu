; tex_txl3d.s -- raw AISA differential for G6.6r explicit-LOD 3D sampling.
;
; Launch: grid (1,1,1), block (32,1,1).  Operand block ra = R4:
;   R4=u, R5=v (F32), R6=explicit Lod (F32, ra+2), R7=compare reference
;   (F32, ra+3), R11=volume W (F32, ra+7); rb = R3 descriptor offset;
;   rd = R16..R19.  Inputs: 0x1100 {u,v}, 0x1300 Lod, 0x1280 reference,
;   0x1600 W.  Output: 0x2000 RGBA F32 records (16 bytes per lane).
    .text
    .kernel tex_txl3d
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
    IADD R28, R28, R21
    LDG R6, [R28]

    MOV R28, 0x1280
    MOV R29, 0
    IADD R28, R28, R21
    LDG R7, [R28]

    MOV R28, 0x1600
    MOV R29, 0
    IADD R28, R28, R21
    LDG R11, [R28]

    TXL R16, R4, R3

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
