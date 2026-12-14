; cluster_grid.s -- multi-workgroup compute throughput smoke for A3 clusters.
;
; Launch: grid (N,1,1), block (32,1,1). Each workgroup is one warp that runs a
; fixed arithmetic loop and writes one word per lane to C = 0x4000:
;   out[wg*32 + lane] = 48 * (wg*7 + lane + 1)
; The loop is the same for every workgroup, so a 2-CU shader cluster running
; two workgroups concurrently should complete the grid in about half the
; cycles of the 1-CU fast model. The whole output window is compared with the
; reference emulator byte-exactly by tests/run_cluster_sim.py.

    .text
    .kernel cluster_grid

    S2R R1, %tid.x          ; lane
    S2R R2, %ctaid.x        ; workgroup id
    MOV R3, 0               ; accumulator
    MOV R4, 48              ; iteration count
loop:
    IMAD R3, R2, 7, R3      ; acc += wg*7
    IADD R3, R3, R1         ; acc += lane
    IADD R3, R3, 1          ; acc += 1
    IADD R4, R4, -1
    SETP.GT P0, R4, R0
    @P0 BRA loop

    SHL R5, R2, 5           ; wg * 32
    IADD R5, R5, R1         ; flat index
    SHL R6, R5, 2           ; byte offset
    MOV R8, 0x4000          ; C base
    MOV R9, 0
    IADD R8, R8, R6
    STG [R8], R3
    EXIT
