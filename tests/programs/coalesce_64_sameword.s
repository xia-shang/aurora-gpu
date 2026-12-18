

; coalesce_64_sameword.s -- 64-bit broadcast load, same-address store fallback
; and contiguous 64-bit coalescing in one kernel.
;
; Launch: grid (1,1,1), block (32,1,1).
;   A[0] at 0x1000 (one u64) is broadcast-loaded by all lanes: one line request.
;   All lanes store their lane-adjusted pair to B[0] at 0x2000: same-address
;   64-bit stores fall back to the serialised lane path (lane 31 wins) and
;   issue 64 word stores.  A contiguous 32-lane 64-bit store to C at 0x2100
;   coalesces into four line stores.  The coalesced/off data must match and
;   the coalesced build reduces both L1 and external memory requests.

    .text
    .kernel coalesce_64_sameword

    S2R R1, %tid.x
    MOV R4, 0x1000
    MOV R5, 0
    LDG.U64 R8, [R4]        ; broadcast 64-bit load from A[0]
    IADD R8, R8, R1         ; low word gets lane
    MOV R6, R8
    MOV R7, R9
    MOV R10, 0x2000
    MOV R11, 0
    STG.U64 [R10], R6       ; all lanes same address -> serialised fallback
    SHL R12, R1, 3
    MOV R14, 0x2100
    MOV R15, 0
    IADD R14, R14, R12
    MOV R16, R1
    MOV R17, 0
    STG.U64 [R14], R16      ; contiguous 64-bit store -> four line writes
    EXIT

    .data
    .org 0x1000
A:
    .word 0x89abcdef, 0x01234567
    .org 0x2000
B:
    .word 0, 0
    .org 0x2100
C:
    .word 0, 0
