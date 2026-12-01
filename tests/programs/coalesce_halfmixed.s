; coalesce_halfmixed.s -- mixed coalesced/fallback line groups.
;
; Launch: grid (1,1,1), block (32,1,1).
; Lanes 0..15 load A[l] (4-byte aligned, line 0) and coalesce into one line
; request. Lanes 16..31 load at 0x1000 + 4*l + 2, i.e. unaligned 4-byte loads
; in line 1; the whole line-1 group must fall back to the serialised per-lane
; path (the RTL has no byte-masked word loads). The loaded words are stored to
; 0x2100 + 4*l and the lane id is stored to the contiguous block 0x2000 + 4*l,
; so the store path coalesces in both halves.
;
; 0x2000..0x207f is comparable against the reference emulator; the unaligned
; 0x2100..0x217f words are only required to be identical between the
; coalesced and serialised RTL builds (the pre-existing RTL misaligned-load
; truncation is out of scope, see docs/03-memory-model.md §6).

    .text
    .kernel coalesce_halfmixed

    S2R R1, %tid.x
    SHL R2, R1, 2           ; 4*lane
    SHR R3, R1, 4           ; 0 for lanes 0..15, 1 for 16..31
    SHL R3, R3, 1           ; +2 for the upper half
    IADD R2, R2, R3
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; line 0 aligned, line 1 unaligned
    SHL R2, R1, 2
    MOV R10, 0x2000         ; lane id, contiguous (coalesced store)
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R1
    MOV R12, 0x2100         ; loaded word, contiguous
    MOV R13, 0
    IADD R12, R12, R2
    STG [R12], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 300, 301, 302, 303, 304, 305, 306, 307
    .word 308, 309, 310, 311, 312, 313, 314, 315
    .word 316, 317, 318, 319, 320, 321, 322, 323
    .word 324, 325, 326, 327, 328, 329, 330, 331
