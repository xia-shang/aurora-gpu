; isa_v2_mem64.s -- gem5 arch-gate vector for v2 flat 64-bit addressing.
;
; One thread (block 1) exercises LDG.64/STG.64 and the v2 LEA.64 instruction:
; a 32-bit unsigned index is added to a 64-bit base and the 64-bit sum wraps
; modulo 2^64.  Inputs live at 0x1000; every result is written back into the
; same window so a single golden window checks inputs, the store/load
; round-trip and the address arithmetic.
;
;   0x1000  u64 0x0123456789abcdef   (input A)
;   0x1008  u64 0xfedcba9876543210   (input B)
;   0x1010  u64 A, read back from 0x1050 (LDG.64/STG.64 round-trip)
;   0x1018  u64 B, loaded at [base+8]
;   0x1020  u64 A, loaded through LEA.64(base, 0)
;   0x1028  u64 B, loaded through LEA.64(base, 8)
;   0x1030  u64 0x0000000000000010   LEA.64(0xfffffffffffffff0, 0x20)
;   0x1038  u64 0x0000000100000001   LEA.64(0x00000000ffffffff, 2)
;   0x1040  u64 0x0000000080001000   LEA.64(0x1000, 0x80000000) zero-extends
;   0x1048  u64 0x0000000100000fff   LEA.64(0x1000, 0xffffffff) zero-extends
;   0x1050  u64 A stored with STG.64
;
; The expected image is produced by the reference emulator.
    .text
    .kernel isa_v2_mem64

    MOV R4, 0x1000
    MOV R5, 0
    MOV R20, 0x1010          ; result pointer for the 32-bit stores
    MOV R21, 0

    LDG.64 R10, [R4]         ; A
    STG.64 [R4+0x50], R10    ; round-trip A through 0x1050
    LDG.64 R12, [R4+0x50]
    STG [R20], R12
    STG [R20+4], R13

    LDG.64 R14, [R4+8]       ; B through the immediate offset
    STG [R20+8], R14
    STG [R20+12], R15

    MOV R6, 0
    LEA.64 R8, R4, R6        ; A through LEA.64
    LDG.64 R16, [R8]
    STG [R20+16], R16
    STG [R20+20], R17

    MOV R6, 8
    LEA.64 R8, R4, R6        ; B through LEA.64
    LDG.64 R16, [R8]
    STG [R20+24], R16
    STG [R20+28], R17

    ; 64-bit wraparound: 0xfffffffffffffff0 + 0x20
    MOV R4, 15
    NOT R4, R4               ; 0xfffffff0
    MOV R5, 0
    NOT R5, R5               ; 0xffffffff
    MOV R6, 0x20
    LEA.64 R8, R4, R6
    STG [R20+32], R8
    STG [R20+36], R9

    ; 64-bit carry out of the low word: 0xffffffff + 2
    MOV R4, 0
    NOT R4, R4               ; 0xffffffff
    MOV R5, 0
    MOV R6, 2
    LEA.64 R8, R4, R6
    STG [R20+40], R8
    STG [R20+44], R9

    ; The 32-bit index is zero-extended, not sign-extended.
    MOV R4, 0x1000
    MOV R5, 0
    MOV R6, 1
    SHL R6, R6, 31           ; 0x80000000
    LEA.64 R8, R4, R6
    STG [R20+48], R8
    STG [R20+52], R9

    MOV R6, 0
    NOT R6, R6               ; 0xffffffff as an unsigned 32-bit index
    LEA.64 R8, R4, R6
    STG [R20+56], R8
    STG [R20+60], R9

    EXIT

    .data
    .org 0x1000
    .word 0x89abcdef, 0x01234567
    .word 0x76543210, 0xfedcba98
