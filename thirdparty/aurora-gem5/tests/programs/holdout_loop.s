; holdout_loop.s -- held-out timing kernel: counted loop with predication.
;
; Launch: grid (1,1,1), block (32,1,1).  Every lane runs the same 24-iteration
; loop (the branch is warp-uniform) but even lanes additionally accumulate
; under a predicate, so the loop body is per-lane predicated work rather than
; a divergent branch.  The v1 RTL raises DIVERGENT_BRANCH for a non-uniform
; BRA.P (docs/01-isa.md §7), so a genuinely divergent loop is outside the
; current RTL contract and is not part of this held-out set.
;
; Result: Y[t] = sum(1..24) + 24 if t is even, else sum(1..24);
;         Y[t] = 0x2000 + 4*t.  Not part of the g8timing-v1 fit set.

    .text
    .kernel holdout_loop

    S2R R1, %tid.x
    MOV R3, 24              ; uniform trip count
    MOV R2, 0               ; accumulator
    AND R4, R1, 1
    SETP.EQ P1, R4, 0       ; even lanes
loop:
    IADD R2, R2, R3
    @P1 IADD R2, R2, 1      ; predicated per-lane work
    IADD R3, R3, -1
    SETP.GT P0, R3, R0
    @P0 BRA loop
    SHL R5, R1, 2
    MOV R6, 0x2000
    MOV R7, 0
    IADD R6, R6, R5
    STG [R6], R2
    EXIT

    .data
    .org 0x2000
Y:
    .org 0x2080
