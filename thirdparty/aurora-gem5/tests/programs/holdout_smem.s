; holdout_smem.s -- held-out timing kernel: shared-memory bank conflicts.
;
; Launch: grid (1,1,1), block (32,1,1).  Lane t performs three shared
; store/load pairs with barrier synchronisation:
;   1. conflict-free: word t               -> bank t,       0 conflicts
;   2. 2-way:         word (t & 15) + 32*(t>>4) -> two rows per bank
;   3. 32-way:        word 32*t            -> every lane hits bank 0
; and accumulates the loaded values into Y[t].  The fit set contains only a
; conflict-free reduction (shared_reduce), so this is held out.
;
;   0x2000 + 4*t: (100+t) + (200+t) + (300+t) = 600 + 3*t

    .text
    .kernel holdout_smem

    S2R R1, %tid.x
    SHL R2, R1, 2           ; byte address of word t

    ; ---- conflict-free ----
    MOV R3, 100
    IADD R3, R3, R1
    STS [R2+0], R3
    BAR.SYNC
    LDS R4, [R2+0]

    ; ---- 2-way conflict: bank = t & 15, row = t >> 4 ----
    AND R5, R1, 15
    SHL R5, R5, 2
    SHR R6, R1, 4
    SHL R6, R6, 7          ; +32 words = +128 bytes
    IADD R5, R5, R6
    MOV R7, 200
    IADD R7, R7, R1
    STS [R5+0], R7
    BAR.SYNC
    LDS R8, [R5+0]

    ; ---- 32-way conflict: every lane hits bank 0 ----
    SHL R9, R1, 7          ; word 32*t
    MOV R10, 300
    IADD R10, R10, R1
    STS [R9+0], R10
    BAR.SYNC
    LDS R11, [R9+0]

    IADD R4, R4, R8
    IADD R4, R4, R11
    MOV R12, 0x2000
    MOV R13, 0
    IADD R12, R12, R2
    STG [R12], R4
    EXIT

    .data
    .org 0x2000
Y:
    .org 0x2080
