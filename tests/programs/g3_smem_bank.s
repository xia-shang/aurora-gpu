; g3_smem_bank.s -- G3.6 shared-memory bank-conflict microbenchmark.
;
; Launch: grid (1,1,1), block (32,1,1).
; Three shared store/load pairs exercise the banked-array bank probe:
;   1. conflict-free: word address lane          -> banks 0..31, 0 conflicts
;   2. 2-way:         word address (lane&15)+32*(lane>>4) -> two rows per bank
;   3. 32-way:        word address 32*lane       -> all lanes hit bank 0
; The runner checks the data at 0x2000/0x2100/0x2200 and the exact probe
; counters (6 warp accesses, 192 lane-word accesses, 64 conflict cycles).
;
;   0x2000 + 4*i: 100 + i   (conflict-free)
;   0x2100 + 4*i: 200 + i   (2-way)
;   0x2200 + 4*i: 300 + i   (32-way)

    .text
    .kernel g3_smem_bank

    S2R R1, %tid.x

    ; ---- conflict-free: smem[lane] ----
    SHL R2, R1, 2
    MOV R3, 100
    IADD R3, R3, R1
    STS [R2+0], R3
    BAR.SYNC
    LDS R4, [R2+0]
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R4

    ; ---- 2-way: bank = lane&15, row = lane>>4 ----
    AND R6, R1, 15
    SHL R6, R6, 2
    SHR R7, R1, 4
    SHL R7, R7, 7          ; +32 words = +128 bytes
    IADD R6, R6, R7
    MOV R8, 200
    IADD R8, R8, R1
    STS [R6+0], R8
    BAR.SYNC
    LDS R9, [R6+0]
    MOV R12, 0x2100
    MOV R13, 0
    IADD R12, R12, R2
    STG [R12], R9

    ; ---- 32-way: every lane hits bank 0 ----
    SHL R14, R1, 7         ; word 32*lane
    MOV R15, 300
    IADD R15, R15, R1
    STS [R14+0], R15
    BAR.SYNC
    LDS R16, [R14+0]
    MOV R18, 0x2200
    MOV R19, 0
    IADD R18, R18, R2
    STG [R18], R16

    EXIT
