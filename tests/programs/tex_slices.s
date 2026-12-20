; tex_slices.s -- G6.6s four-slot texture requester differential.
; Launch: grid (1,1,1), block (64,1,1) = 2 warps of the default fast CU.
; Requests are assigned round-robin across the four bounded requester slots;
; every lane executes TEX, TLD and TXL and stores each 16-byte RGBA record at
; 0x2000, 0x3000 and 0x4000 + tid*16.
; The runner fills the descriptor/constant bank and compares all lane records
; and the G6.6s TMU_SLICE_* evidence window against the fixed-point emulator.

    .text
    .kernel tex_slices
    S2R R1, %tid.x
    S2R R2, %laneid
    SHL R3, R2, 3            ; 8 bytes per {u,v}
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R3
    LDG R6, [R4]
    IADD R4, R4, 4
    LDG R7, [R4]
    MOV R3, 0x900
    TEX R8, R6, R3

    SHL R22, R1, 4           ; unique 16-byte output record per thread
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R8
    IADD R4, R4, 4
    STG [R4], R9
    IADD R4, R4, 4
    STG [R4], R10
    IADD R4, R4, 4
    STG [R4], R11

    ; TLD: integer x,y per lane.
    SHL R3, R2, 3
    MOV R4, 0x1200
    MOV R5, 0
    IADD R4, R4, R3
    LDG R20, [R4]
    IADD R4, R4, 4
    LDG R21, [R4]
    MOV R3, 0x900
    TLD R12, R20, R3

    MOV R4, 0x3000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R12
    IADD R4, R4, 4
    STG [R4], R13
    IADD R4, R4, 4
    STG [R4], R14
    IADD R4, R4, 4
    STG [R4], R15

    ; TXL: explicit per-lane LOD in ra+2 = R8.
    SHL R3, R2, 2
    MOV R4, 0x1300
    MOV R5, 0
    IADD R4, R4, R3
    LDG R8, [R4]
    SHL R3, R2, 3
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R3
    LDG R6, [R4]
    IADD R4, R4, 4
    LDG R7, [R4]
    MOV R3, 0x900
    TXL R16, R6, R3

    MOV R4, 0x4000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R16
    IADD R4, R4, 4
    STG [R4], R17
    IADD R4, R4, 4
    STG [R4], R18
    IADD R4, R4, 4
    STG [R4], R19
    EXIT

    .data
    .org 0x1800
tex:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
