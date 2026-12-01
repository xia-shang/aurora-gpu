; coalesce_strided.s -- fully scattered accesses (one lane per line).
;
; Launch: grid (1,1,1), block (32,1,1).
; Lane l loads from 0x1000 + 64*l and stores to 0x2000 + 64*l, so every group
; has exactly one lane. The coalescer must fall back to the serialised path:
; the L1 request and memory transaction counts stay identical to the
; non-coalesced build. The input area is zero-filled, so the stored value is
; just the lane id.

    .text
    .kernel coalesce_strided

    S2R R1, %tid.x
    SHL R2, R1, 6           ; lane * 64
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; strided load
    IADD R6, R6, R1
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6           ; strided store
    EXIT
