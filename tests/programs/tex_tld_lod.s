; tex_tld_lod.s -- raw AISA differential for TLD explicit integer Lod.
;
; The test patches the TLD word's imm18 to bit 5 + the GPR holding the
; per-lane signed i32 Lod (R23); with imm18 == 0 the same kernel is the legacy
; mip-0 TLD.  Inputs/outputs in the flat image:
;   0x1000  descriptor (rb = 0x900)
;   0x1100  32 x {x,y} S32
;   0x1300  32 x lod S32
;   0x1400  packed RGBA8 mip ladder (8x8, 4x4, 2x2, 1x1)
;   0x2400  TLD result: 32 x RGBA F32 bits

    .text
    .kernel tex_tld_lod
    S2R R1, %tid.x
    SHL R2, R1, 3
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R16, [R4]            ; x
    IADD R4, R4, 4
    LDG R17, [R4]            ; y
    SHL R22, R1, 2
    MOV R4, 0x1300
    MOV R5, 0
    IADD R4, R4, R22
    LDG R23, [R4]            ; signed i32 Lod
    MOV R3, 0x900            ; descriptor offset in the constant bank
    TLD R12, R16, R3         ; patched: imm18 = 0x20 | 23

    SHL R22, R1, 4
    MOV R4, 0x2400
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R12
    IADD R4, R4, 4
    STG [R4], R13
    IADD R4, R4, 4
    STG [R4], R14
    IADD R4, R4, 4
    STG [R4], R15
    EXIT
