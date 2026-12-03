; isa_v2_subgroup.s -- gem5 arch-gate vector for AISA v2 subgroup/warp ops.
;
; One 32-lane warp exercises the v2 active-mask warp operations
; (docs/16-aisa-v2.md §4.5):
;   * BALLOT.SYNC under a per-lane predicate (lane < 16);
;   * MATCH.ANY grouping lanes by (laneid >> 4);
;   * all six REDUX selectors over the full active mask (ADD/MIN/MAX/AND/OR/
;     XOR), read back through the uniform register file with MOV R, UR;
;   * SHFL.IDX broadcast and SHFL.XOR butterfly (the defined v1 shuffle forms,
;     retained by v2);
;   * MATCH.ANY and REDUX on a divergent path (even/odd lanes), proving that
;     the ops use the issuing instruction's active mask, not the whole warp.
;
; Per-lane results at 0x2000 + 4*laneid:
;   0x000  BALLOT.SYNC R2, P0          = 0x0000ffff
;   0x080  MATCH.ANY R4, (laneid>>4)   = 0x0000ffff (lanes 0-15) /
;                                        0xffff0000 (lanes 16-31)
;   0x100  REDUX.ADD  over the warp    = 496
;   0x180  REDUX.MIN                   = 0
;   0x200  REDUX.MAX                   = 31
;   0x280  REDUX.AND of (laneid>>4)    = 0
;   0x300  REDUX.OR  of laneid         = 31
;   0x380  REDUX.XOR of laneid         = 0
;   0x400  SHFL.IDX broadcast          = 0
;   0x480  SHFL.XOR(laneid, 1)         = laneid ^ 1
;   0x500  MATCH.ANY on the even/odd divergent path:
;             odd lanes  = 0x0000aaaa / 0xaaaa0000 (group 0 / 1)
;             even lanes = 0x00005555 / 0x55550000 (group 0 / 1)
;   0x580  REDUX.ADD on the divergent path: odd = 256, even = 240
;
; The expected image is produced by the reference emulator.
;
; SPDX-License-Identifier: Apache-2.0
    .text
    .kernel isa_v2_subgroup

    S2R R1, %laneid
    SETP.LT P0, R1, 16          ; P0 = lane < 16
    AND R16, R1, 1
    SETP.EQ P1, R16, 0          ; P1 = even lane

    BALLOT.SYNC R2, P0          ; active-mask ballot of P0
    SHR R3, R1, 4               ; group = laneid >> 4
    MATCH.ANY R4, R3            ; ballot of active lanes with the same group

    REDUX.ADD UR2, R1
    MOV R5, UR2
    REDUX.MIN UR2, R1
    MOV R6, UR2
    REDUX.MAX UR2, R1
    MOV R7, UR2
    REDUX.AND UR2, R3
    MOV R8, UR2
    REDUX.OR UR2, R1
    MOV R9, UR2
    REDUX.XOR UR2, R1
    MOV R10, UR2

    SHFL.IDX R11, R1, 0         ; broadcast lane 0's value
    SHFL.XOR R12, R1, 1         ; butterfly

    ; Divergent region: warp-wide ops see only the path's active mask.
    BSSY region_join
    @P1 BRA region_even
    ; ---- odd lanes (16..31) ----
    MATCH.ANY R13, R3
    REDUX.ADD UR3, R1
    MOV R14, UR3
    BRA region_join
region_even:
    ; ---- even lanes (0..30) ----
    MATCH.ANY R13, R3
    REDUX.ADD UR3, R1
    MOV R14, UR3
region_join:
    BSYNC

    SHL R15, R1, 2
    MOV R20, 0x2000
    MOV R21, 0
    LEA.64 R22, R20, R15
    STG [R22+0x000], R2
    STG [R22+0x080], R4
    STG [R22+0x100], R5
    STG [R22+0x180], R6
    STG [R22+0x200], R7
    STG [R22+0x280], R8
    STG [R22+0x300], R9
    STG [R22+0x380], R10
    STG [R22+0x400], R11
    STG [R22+0x480], R12
    STG [R22+0x500], R13
    STG [R22+0x580], R14
    EXIT
