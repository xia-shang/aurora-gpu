; l1_line128.s -- G4.2g.4 directed 128 B L1D line kernel.
;
; Launch: grid (1,1,1), block (64,1,1) -> two resident warps.
;
; A at 0x1000 is one 128-byte line (two 64-byte beats). Warp 0's active lanes
; 0..15 load the low 64 B beat while warp 1's active lanes 0..15 load the high
; 64 B beat (+64) at the same time, so both line requests target the same
; 128-byte L1D line and coalesce/merge in its MSHR. Each warp writes its half
; to C at 0x2000 (two 64 B line-mode stores into one 128 B line) and reloads
; that line to cache it. Thread 0 then performs two partial sector word
; stores (low sector 0 word at 0x2004, high sector 3 word at 0x2064), and
; finally reads untouched sectors 1/2 and touched sectors 0/3 back to D at
; 0x2100..0x210c. Every byte of the dumped region is compared against the
; reference emulator and the L2 on/off runs.

    .text
    .kernel l1_line128

    S2R R1, %tid.x          ; linear thread 0..63
    S2R R2, %warpid         ; warp 0 or 1
    S2R R3, %laneid         ; lane 0..31
    SETP.LT.U32 P0, R3, 16  ; active half of each warp
    SETP.EQ.U32 P1, R1, 0   ; thread 0 only

    SHL R4, R3, 2           ; byte offset within 64 B beat
    SHL R5, R2, 6           ; warp * 64 B beat offset

    MOV R6, 0x1000
    MOV R7, 0
    IADD R6, R6, R5
    IADD R6, R6, R4
    @P0 LDG R8, [R6]        ; low/high 64 B beat of the same 128 B line

    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R5
    IADD R10, R10, R4
    @P0 STG [R10], R8       ; C low/high 64 B line-mode store
    @P0 LDG R9, [R10]       ; allocate/cache the 128 B C line

    MOV R12, 0x2004
    MOV R13, 0
    MOV R14, 0x1234
    @P1 STG [R12], R14      ; partial write: low sector 0 only

    MOV R12, 0x2064
    MOV R13, 0
    MOV R14, 0x5678
    @P1 STG [R12], R14      ; partial write: high sector 3 only

    MOV R6, 0x2100
    MOV R7, 0

    MOV R12, 0x2024         ; C + 36: untouched low sector 1
    MOV R13, 0
    @P1 LDG R14, [R12]
    @P1 STG [R6+0], R14

    MOV R12, 0x2044         ; C + 64 + 4: untouched high sector 2
    MOV R13, 0
    @P1 LDG R14, [R12]
    @P1 STG [R6+4], R14

    MOV R12, 0x2004         ; C + 4: written low sector 0
    MOV R13, 0
    @P1 LDG R14, [R12]
    @P1 STG [R6+8], R14

    MOV R12, 0x2064         ; C + 64 + 36: written high sector 3
    MOV R13, 0
    @P1 LDG R14, [R12]
    @P1 STG [R6+12], R14
    EXIT

    .data
    .org 0x1000
A:
    .word 0x00000010, 0x00000011, 0x00000012, 0x00000013
    .word 0x00000014, 0x00000015, 0x00000016, 0x00000017
    .word 0x00000018, 0x00000019, 0x0000001a, 0x0000001b
    .word 0x0000001c, 0x0000001d, 0x0000001e, 0x0000001f
    .word 0x00000100, 0x00000101, 0x00000102, 0x00000103
    .word 0x00000104, 0x00000105, 0x00000106, 0x00000107
    .word 0x00000108, 0x00000109, 0x0000010a, 0x0000010b
    .word 0x0000010c, 0x0000010d, 0x0000010e, 0x0000010f
    .org 0x2000
C:
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .word 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a, 0x5a5a5a5a
    .org 0x2100
D:
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
