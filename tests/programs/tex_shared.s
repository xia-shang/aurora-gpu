; tex_shared.s -- simple 8x8 nearest texture sample used by the G6.6q
; shared-L1T raw RTL test.  Lane i samples {u,v} from 0x1100 and writes the
; RGBA F32 result to 0x2000 + i*16; the script dumps lane 0's 16-byte record.
; Descriptor is at constant-bank offset 0x900 (image 0x1000); texels at 0x1400.

    .text
    .kernel tex_shared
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
    EXIT

    .data
    .org 0x1400
    .word 0, 0, 0, 0
