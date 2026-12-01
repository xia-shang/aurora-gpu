; coalesce_mask.s -- inactive lanes and a predicated (partial-mask) store.
;
; Launch: grid (1,1,1), block (24,1,1) so lanes 24..31 are inactive.
; Every active lane loads A[lane] from 0x1000, adds 7 and stores the result
; with an even-lane predicate to 0x2000 + 4*lane. Only 12 of the 24 active
; lanes store, and their words are sparsely spread over two lines, which
; exercises the byte-strobe mask of a coalesced line write.

    .text
    .kernel coalesce_mask

    S2R R1, %tid.x          ; lane
    SHL R2, R1, 2
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    IADD R6, R6, 7
    AND R7, R1, 1
    SETP.EQ P0, R7, 0       ; P0 = (lane is even)
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    @P0 STG [R10], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 200, 201, 202, 203, 204, 205, 206, 207
    .word 208, 209, 210, 211, 212, 213, 214, 215
    .word 216, 217, 218, 219, 220, 221, 222, 223
