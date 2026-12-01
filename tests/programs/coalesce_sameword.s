; coalesce_sameword.s -- broadcast load and same-word store ordering.
;
; Launch: grid (1,1,1), block (32,1,1).
;   1. Every lane loads A[0] (all 32 lanes in one line): the load group is
;      fully coalescable and broadcasts one word to every lane.
;   2. Every lane stores that value to 0x2004 + 4*lane (contiguous, coalesced).
;   3. Every lane stores its lane id to 0x2000: all 32 stores hit the same
;      word, so the coalescer must serialise the group lane by lane and the
;      final value must be the last lane's id (31).

    .text
    .kernel coalesce_sameword

    S2R R1, %tid.x
    MOV R4, 0x1000
    MOV R5, 0
    LDG R6, [R4]            ; all lanes read A[0]
    SHL R2, R1, 2
    MOV R10, 0x2004
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6           ; 0x2004 + 4*lane = A[0]
    MOV R12, 0x2000
    MOV R13, 0
    STG [R12], R1           ; same word from all lanes; lane 31 wins
    EXIT

    .data
    .org 0x1000
A:
    .word 100
