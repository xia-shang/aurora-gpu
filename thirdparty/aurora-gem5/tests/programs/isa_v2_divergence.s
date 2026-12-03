; isa_v2_divergence.s -- gem5 arch-gate vector for AISA v2 divergence.
;
; One 32-lane warp exercises the reference mask stack:
;   * a divergent if/else, with a second nested divergent if/else inside each
;     arm (per-lane predicates from %laneid);
;   * BSYNC reconvergence: the full mask is restored at the outer BSYNC;
;   * predicated lanes after reconvergence;
;   * a uniform conditional branch inside a region (no path is split);
;   * eight nested BSSY/BSYNC regions (the architectural depth limit).
;
; Per-lane results (all at 0x2000 + 4*laneid):
;   0x2000  nested if/else value: 1|2 + (0x10|0x20) for odd lanes,
;                                2 + (0x40|0x80) for even lanes
;   0x2080  %lanemask after outer reconvergence = 0xffffffff
;   0x2100  %lanemask at the deepest of 8 nested regions = 0xffffffff
;   0x2180  uniform-branch result = 8 (the skipped path adds nothing)
;   0x2200  predicated result: 0x100 even lanes, 0x200 odd lanes
;
; The expected image is produced by the reference emulator.
    .text
    .kernel isa_v2_divergence

    S2R R1, %laneid
    AND R2, R1, 1
    SETP.EQ P0, R2, 0          ; even lanes
    AND R3, R1, 2
    SETP.EQ P1, R3, 0          ; bit 1 clear
    MOV R4, 0

    BSSY outer_join
    @P0 BRA even_path
    ; ---- odd lanes ----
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
    ; ---- even lanes ----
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

    SHL R5, R1, 2
    MOV R10, 0x2000
    MOV R11, 0
    LEA.64 R12, R10, R5
    STG [R12], R4
    S2R R6, %lanemask
    STG [R12+0x80], R6

    ; Predication still applies per lane under the reconverged mask.
    MOV R9, 0
    @P0 IADD R9, R9, 0x100
    @!P0 IADD R9, R9, 0x200
    STG [R12+0x200], R9

    ; A uniform branch inside a region does not split the mask.
    MOV R8, 0
    SETP.EQ P3, R0, 0
    BSSY u_join
    @P3 BRA u_taken
    IADD R8, R8, 1
    BRA u_join
u_taken:
    IADD R8, R8, 8
u_join:
    BSYNC
    STG [R12+0x180], R8

    ; Eight simultaneously open regions: the architectural depth limit.
    BSSY d7
    BSSY d6
    BSSY d5
    BSSY d4
    BSSY d3
    BSSY d2
    BSSY d1
    BSSY d0
    S2R R7, %lanemask
    STG [R12+0x100], R7
d0:
    BSYNC
d1:
    BSYNC
d2:
    BSYNC
d3:
    BSYNC
d4:
    BSYNC
d5:
    BSYNC
d6:
    BSYNC
d7:
    BSYNC

    EXIT
