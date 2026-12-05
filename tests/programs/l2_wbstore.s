; l2_wbstore.s -- word-store merge into a dirty L2 line (G4 regression).
;
; Launch: grid (1,1,1), block (32,1,1).
;
; Every lane reads its word of one 128-byte region (two 64-byte lines), stores
; the value + 100 back to the same word, then re-reads it. The first store is a
; write-through L1D store that hits a clean L2 line, so the L2 must merge a
; 4-bit word strobe at the word's in-line offset and leave the line dirty; the
; re-read then hits the dirty line. Finally the lane writes the re-read value
; to 0x2000+4*lane. The triangle FS kernel exposed an unshifted merge (the
; shaded color landed at line bytes 0..3 instead of word 6) this test pins.

    .text
    .kernel l2_wbstore

    S2R R1, %tid.x
    SHL R2, R1, 2
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; allocate the line
    IADD R6, R6, 100
    STG [R4], R6            ; merge a word into the dirty L2 line
    LDG R7, [R4]            ; read back through L1D miss / L2 dirty hit
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R7
    EXIT

    .data
    .org 0x1000
A:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
