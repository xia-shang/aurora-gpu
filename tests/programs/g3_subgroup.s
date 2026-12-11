; g3_subgroup.s -- G3.3b RTL v2 subgroup/warp ops microbenchmark.
;
; Launch: grid (1,1,1), block (32,1,1).  The runner compares the whole output
; region with the frozen reference emulator (sw/aurora_asm/emu.py) and checks
; the per-lane words below.
;
; Phase 1 runs every op over the full 32-lane active mask.  Phase 2 kills lanes
; 16..31 with a predicted KILL, so the same ops run over a 16-lane active mask
; (an "exited/predicated subset" with no open region, which is the only legal
; way to shrink the mask for BALLOT.SYNC).
;
;   0x1000 BALLOT.SYNC (P: lane < 16)      0x1400 BALLOT.SYNC (P: lane < 8)
;   0x1080 MATCH.ANY  (value = lane >> 4)  0x1480 MATCH.ANY  (value = lane >> 2)
;   0x1100 REDUX.ADD  (lane)               0x1500 REDUX.ADD  (lane)
;   0x1180 REDUX.MIN  (lane - 20)          0x1580 REDUX.MIN  (lane - 8)
;   0x1200 REDUX.MAX  (lane - 20)          0x1600 REDUX.MAX  (lane - 8)
;   0x1280 REDUX.AND  (lane >> 4)          0x1680 REDUX.AND  (lane >> 2)
;   0x1300 REDUX.OR   (lane)               0x1700 REDUX.OR   (lane)
;   0x1380 REDUX.XOR  (lane)               0x1780 REDUX.XOR  (lane)
;   0x1800 MATCH.ANY  (divergent path)     0x1880 REDUX.ADD  (divergent path)

    .text
    .kernel g3_subgroup

    S2R R1, %laneid
    SHL R5, R1, 2               ; byte offset = lane * 4

    ; ---- phase 1: full 32-lane active mask --------------------------------
    SETP.LT P0, R1, 16
    BALLOT.SYNC R2, P0
    SHR R3, R1, 4               ; two equal-value groups: 0 and 1
    MATCH.ANY R4, R3
    IADD R6, R1, -20            ; lanes 0..19 negative
    REDUX.ADD UR2, R1
    REDUX.MIN UR3, R6
    REDUX.MAX UR4, R6
    REDUX.AND UR5, R3
    REDUX.OR UR6, R1
    REDUX.XOR UR7, R1
    MOV R7, UR2
    MOV R8, UR3
    MOV R9, UR4
    MOV R10, UR5
    MOV R11, UR6
    MOV R12, UR7

    MOV R20, 0x1000
    IADD R20, R20, R5
    STG [R20], R2
    STG [R20+0x80], R4
    STG [R20+0x100], R7
    STG [R20+0x180], R8
    STG [R20+0x200], R9
    STG [R20+0x280], R10
    STG [R20+0x300], R11
    STG [R20+0x380], R12

    ; ---- phase 1b: MATCH.ANY / REDUX on a divergent path mask ------------
    ; BALLOT.SYNC is illegal here (split region), but MATCH.ANY and REDUX are
    ; defined on the current path mask.  Even and odd lanes each reduce 16
    ; lanes: sum 0..15 = 120, sum 16..31 = 376, groups 0x0000ffff/0xffff0000.
    BSSY div_join
    @P0 BRA div_even
    MATCH.ANY R24, R3
    REDUX.ADD UR14, R1
    MOV R25, UR14
    BRA div_join
div_even:
    MATCH.ANY R24, R3
    REDUX.ADD UR14, R1
    MOV R25, UR14
div_join:
    BSYNC

    MOV R26, 0x1800
    IADD R26, R26, R5
    STG [R26], R24
    STG [R26+0x80], R25

    ; ---- phase 2: 16-lane subset after a predicted KILL -------------------
    SETP.GE P1, R1, 16
    @P1 KILL

    SETP.LT P2, R1, 8
    BALLOT.SYNC R13, P2
    SHR R14, R1, 2              ; four equal-value groups: 0..3
    MATCH.ANY R15, R14
    IADD R16, R1, -8            ; lanes 0..7 negative
    REDUX.ADD UR8, R1
    REDUX.MIN UR9, R16
    REDUX.MAX UR10, R16
    REDUX.AND UR11, R14
    REDUX.OR UR12, R1
    REDUX.XOR UR13, R1
    MOV R17, UR8
    MOV R18, UR9
    MOV R19, UR10
    MOV R21, UR11
    MOV R22, UR12
    MOV R23, UR13

    MOV R30, 0x1400
    IADD R30, R30, R5
    STG [R30], R13
    STG [R30+0x80], R15
    STG [R30+0x100], R17
    STG [R30+0x180], R18
    STG [R30+0x200], R19
    STG [R30+0x280], R21
    STG [R30+0x300], R22
    STG [R30+0x380], R23

    EXIT
