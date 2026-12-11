; g3_divergence_peel.s -- deep mask-stack LIFO stress vector (G3.3).
;
; One BSSY/BSYNC region, ten nested divergent branches. Each level peels one
; lane into the region's continuation list while the taken path keeps all the
; remaining lanes, so the list holds ten pending masks at once. The old 8-deep
; prototype would have wrapped the counter and lost lanes; the hardware list is
; 32 deep (the architectural bound: pairwise-disjoint non-empty lane sets).
;
;   lane k < 10  -> peeled path, R9 stays 0
;   lane k >= 10 -> innermost taken path, R9 = 0x100
;   after BSYNC, %lanemask must be the full warp mask.
;
; Results at 0x2000 (R9), 0x2100 (%lanemask).
;
; Launch: grid (1,1,1), block (32,1,1).

    .text
    .kernel g3_divergence_peel

    S2R R1, %laneid
    SHL R5, R1, 2
    MOV R9, 0

    BSSY join
    SETP.NE P0, R1, 0
    @P0 BRA l1
    BRA join
l1:
    SETP.NE P0, R1, 1
    @P0 BRA l2
    BRA join
l2:
    SETP.NE P0, R1, 2
    @P0 BRA l3
    BRA join
l3:
    SETP.NE P0, R1, 3
    @P0 BRA l4
    BRA join
l4:
    SETP.NE P0, R1, 4
    @P0 BRA l5
    BRA join
l5:
    SETP.NE P0, R1, 5
    @P0 BRA l6
    BRA join
l6:
    SETP.NE P0, R1, 6
    @P0 BRA l7
    BRA join
l7:
    SETP.NE P0, R1, 7
    @P0 BRA l8
    BRA join
l8:
    SETP.NE P0, R1, 8
    @P0 BRA l9
    BRA join
l9:
    SETP.NE P0, R1, 9
    @P0 BRA body
    BRA join
body:
    IADD R9, R9, 0x100
    BRA join
join:
    BSYNC

    MOV R10, 0x2000
    IADD R10, R10, R5
    STG [R10], R9
    S2R R6, %lanemask
    STG [R10+0x100], R6
    EXIT
