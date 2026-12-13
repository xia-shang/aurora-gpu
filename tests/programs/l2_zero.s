; l2_zero.s -- shared-L2 zero/constant sector compression (G4.2b).
;
; Launch: grid (1,1,1), block (16,1,1) so the 16 lanes cover one 64-byte line.
;
; Lane i touches word i of two lines whose backing-store contents are all-zero
; and all-constant. The first read allocates the line and the fill tags both
; 32-byte sectors; the following store writes the same value back, so the
; sectors stay compressed and the L2 elides the data-array write; the re-read
; is served from the tag/value metadata. The lane then stores the re-read
; value to 0x2000 (zero line) and 0x2080 (constant line), so
; tests/run_l2_sim.py proves the reconstruction byte-for-byte against the
; emulator and with the L2 on and off.

    .text
    .kernel l2_zero

    S2R R1, %tid.x
    SHL R2, R1, 2
    MOV R4, 0x3000
    IADD R4, R4, R2
    LDG R6, [R4]            ; allocate the all-zero line (compressed fill)
    STG [R4], R6            ; same value: stays compressed, no array write
    LDG R7, [R4]            ; served from the sector metadata
    MOV R10, 0x2000
    IADD R10, R10, R2
    STG [R10], R7

    MOV R4, 0x3040
    IADD R4, R4, R2
    LDG R8, [R4]            ; allocate the all-constant line
    STG [R4], R8            ; same constant: stays compressed
    LDG R9, [R4]            ; metadata read returns the repeated word
    MOV R12, 0x2080
    IADD R12, R12, R2
    STG [R12], R9
    EXIT

    .data
    .org 0x3000
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .org 0x3040
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
