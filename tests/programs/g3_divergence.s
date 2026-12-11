; g3_divergence.s -- G3.3 RTL divergence/reconvergence microbenchmark.
;
; Launch: grid (1,1,1), block (32,1,1). Every lane executes two divergent
; regions and the runner compares the whole output region with the reference
; emulator (sw/aurora_asm/emu.py), which owns the frozen mask-stack semantics.
;
; Phase 1 is the nested-if/else vector from the G1 reference corpus:
;   lane even -> 2 + (0x80 if bit1 clear else 0x40)
;   lane odd  -> 1 + (0x20 if bit1 clear else 0x10)
; and the reconverged %lanemask must be the full warp mask.
;
; Phase 2 is a per-lane PBREAK loop with a different exit iteration per lane:
;   limit = 2 + (lane & 3), counter/limit and sum = limit*(limit-1)/2,
; and the region must reconverge to the full mask again.
;
; Phase 3 exercises predicate inversion (@!P0 BRA) inside a region: even lanes
; fall through (0x10), odd lanes take (0x20), and the mask reconverges.
;
;   results at 0x2000 (phase 1 value), 0x2100 (%lanemask)
;              0x2200 (loop counter), 0x2300 (loop sum), 0x2400 (%lanemask)
;              0x2500 (phase 3 value), 0x2600 (%lanemask)

    .text
    .kernel g3_divergence

    S2R R1, %laneid
    SHL R5, R1, 2               ; byte offset = lane * 4

    ; ---- phase 1: nested divergent if/else -------------------------------
    AND R2, R1, 1
    SETP.EQ P0, R2, 0           ; even lanes
    AND R3, R1, 2
    SETP.EQ P1, R3, 0           ; bit 1 clear
    MOV R4, 0
    BSSY outer_join
    @P0 BRA even_path
    ; ---- odd path ----
    BSSY odd_join
    @P1 BRA odd_b1
    IADD R4, R4, 0x10
    BRA odd_join
odd_b1:
    IADD R4, R4, 0x20
odd_join:
    BSYNC
    IADD R4, R4, 1
    BRA outer_join
    ; ---- even path ----
even_path:
    BSSY even_join
    @P1 BRA even_b1
    IADD R4, R4, 0x40
    BRA even_join
even_b1:
    IADD R4, R4, 0x80
even_join:
    BSYNC
    IADD R4, R4, 2
outer_join:
    BSYNC

    MOV R10, 0x2000
    IADD R10, R10, R5
    STG [R10], R4
    S2R R6, %lanemask
    STG [R10+0x100], R6

    ; ---- phase 2: per-lane PBREAK loop -----------------------------------
    AND R2, R1, 3
    IADD R6, R2, 2              ; per-lane limit = 2..5
    MOV R7, 0                   ; i
    MOV R8, 0                   ; sum
    BSSY loop_done
loop:
    SETP.GE P2, R7, R6
    @P2 PBREAK
    IADD R8, R8, R7
    IADD R7, R7, 1
    BRA loop
loop_done:
    BSYNC

    MOV R10, 0x2200
    IADD R10, R10, R5
    STG [R10], R7
    STG [R10+0x100], R8
    S2R R9, %lanemask
    STG [R10+0x200], R9

    ; ---- phase 3: inverted predicate (@!P0) ------------------------------
    ; P0 is still "lane even". Even lanes must fall through; odd lanes take.
    MOV R4, 0
    BSSY inv_join
    @!P0 BRA inv_odd
    IADD R4, R4, 0x10
    BRA inv_join
inv_odd:
    IADD R4, R4, 0x20
inv_join:
    BSYNC

    MOV R10, 0x2500
    IADD R10, R10, R5
    STG [R10], R4
    S2R R9, %lanemask
    STG [R10+0x100], R9
    EXIT
