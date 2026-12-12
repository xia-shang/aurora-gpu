; tex_nonuniform.s -- negative G6.6b case: the TEX descriptor offset (rb) must
; be warp-uniform.  Lane i loads 0x900 or 0x948 from the data image, so the
; core must fault with ILLEGAL_INSTRUCTION (code 1) before the TMU starts.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner supplies the .data image at
; 0x1000 and the constant bank (descriptor at 0x900 for the emulator).

    .text
    .kernel tex_nonuniform
    S2R R1, %tid.x
    SHL R2, R1, 3
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    IADD R4, R4, 4
    LDG R7, [R4]
    SHL R2, R1, 2
    MOV R4, 0x1200
    MOV R5, 0
    IADD R4, R4, R2
    LDG R3, [R4]
    TEX R8, R6, R3
    EXIT

    .data
    .org 0x1200
    .word 0x900, 0x948, 0x900, 0x948, 0x900, 0x948, 0x900, 0x948
    .word 0x900, 0x948, 0x900, 0x948, 0x900, 0x948, 0x900, 0x948
    .word 0x900, 0x948, 0x900, 0x948, 0x900, 0x948, 0x900, 0x948
    .word 0x900, 0x948, 0x900, 0x948, 0x900, 0x948, 0x900, 0x948
