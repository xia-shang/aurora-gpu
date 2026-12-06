; l2_assoc.s -- G4.2 associativity microbenchmark.
;
; Launch: grid (1,1,1), block (16,1,1) so one warp covers exactly one 64-byte
; line per load.
;
; Four lines at 0x207D00, 0x247D00, 0x287D00 and 0x2C7D00 (stride 256 KiB)
; all map to L2 set 500 and to L1D line 244. The L1D is direct-mapped, so every
; access misses L1D and reaches the L2. A 4-way L2 keeps all four lines after
; the cold pass; the old direct-mapped 4096-line geometry thrashed on every
; line because all four share line index 500.
;
; The warp reads the four lines 32 times. Expected with 4-way (plus a few
; instruction-fetch lines): four cold data misses, ~124 data hits. The runner
; asserts the hit/miss split, the geometry registers, and zero evictions.

    .text
    .kernel l2_assoc

    S2R R1, %tid.x          ; lane
    SHL R2, R1, 2           ; lane*4
    MOV R4, 0x20            ; 0x200000
    SHL R4, R4, 16
    IADD R4, R4, 0x7D00     ; 0x207D00: line 0 base (L2 set 500)
    IADD R4, R4, R2         ; lane word within each line
    MOV R5, 0
    MOV R6, 4               ; 0x40000: 256 KiB stride
    SHL R6, R6, 16          ; (same L2 set / same L1D line index)
    MOV R7, 0
    MOV R10, 0              ; checksum
    MOV R11, 0              ; iteration
    MOV R12, 32
loop:
    LDG R8, [R4]            ; line 0
    IADD R10, R10, R8
    IADD R14, R4, R6        ; line 1
    IADD R15, R5, R7
    LDG R8, [R14]
    IADD R10, R10, R8
    IADD R14, R14, R6       ; line 2
    IADD R15, R15, R7
    LDG R8, [R14]
    IADD R10, R10, R8
    IADD R14, R14, R6       ; line 3
    IADD R15, R15, R7
    LDG R8, [R14]
    IADD R10, R10, R8
    IADD R11, R11, 1
    SETP.LT P0, R11, R12
    @P0 BRA loop

    MOV R4, 0x2000
    IADD R4, R4, R2
    MOV R5, 0
    STG [R4], R10
    EXIT

    .data
    .org 0x207D00
set500a:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .org 0x247D00
set500b:
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    .org 0x287D00
set500c:
    .word 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47
    .org 0x2C7D00
set500d:
    .word 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
