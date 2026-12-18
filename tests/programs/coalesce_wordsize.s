; coalesce_wordsize.s -- sub-32-bit accesses must use the per-lane path.
;
; Launch: grid (1,1,1), block (32,1,1).
; Each lane loads a u16 from 0x1000 + 2*lane, adds 3 and stores the low byte
; to 0x2000 + 4*lane. Both instructions are 1/2-byte accesses (the 64-bit
; coalescer path only covers aligned 32/64-bit global accesses), so the
; coalescer must not group them: the L1 request and memory transaction
; counts are identical to the non-coalesced build, and the data matches the
; reference emulator.
;
; The byte store uses a 4-byte-aligned address on purpose: the pre-existing
; per-lane byte/halfword store path double-applies the sub-word byte offset
; (docs/03-memory-model.md §6), which is independent of coalescing.

    .text
    .kernel coalesce_wordsize

    S2R R1, %tid.x
    SHL R2, R1, 1           ; 2*lane
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG.U16 R6, [R4]        ; 32 x u16 loads, 0x1000..0x103f
    IADD R6, R6, 3
    SHL R2, R1, 2           ; 4*lane
    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG.U8 [R10], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 0x00010000, 0x00030002, 0x00050004, 0x00070006
    .word 0x00090008, 0x000b000a, 0x000d000c, 0x000f000e
    .word 0x00110010, 0x00130012, 0x00150014, 0x00170016
    .word 0x00190018, 0x001b001a, 0x001d001c, 0x001f001e
