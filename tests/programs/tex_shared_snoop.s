; tex_shared_snoop.s -- device-write coherence kernel for G6.6q.
; Samples the texel at image 0x1424 (descriptor 8x8 RGBA8 at 0x1400), writes
; the result to 0x2000, lane 0 overwrites that texel with 0x10203040
; (RGBA bytes 0x40,0x30,0x20,0x10), executes a GPU fence, then samples again
; and writes the second result to 0x2400.  The shared L1T must observe the
; device write and return the new texel on the second sample.

    .text
    .kernel tex_shared_snoop
    S2R R1, %tid.x
    SHL R2, R1, 3
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    IADD R4, R4, 4
    LDG R7, [R4]
    MOV R3, 0x900
    TEX R8, R6, R3
    SHL R22, R1, 4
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
    ; Lane 0 writes the new texel word, then fence before re-sampling.
    SETP.EQ P1, R1, 0
    MOV R22, 0x1424
    MOV R23, 0
    MOV R24, 0x10203
    SHL R24, R24, 12
    IADD R24, R24, 0x40
    @P1 STG [R22], R24
    MEMBAR.GPU
    TEX R12, R6, R3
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

    .data
    .org 0x1400
    .word 0, 0, 0, 0
