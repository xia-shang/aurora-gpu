; isa_mem64.s -- gem5 arch-gate vector for 64-bit global memory (typ=6).
;
; The 64-bit forms reuse the LDG/STG/LD/ST opcodes with `typ=6`; the mnemonic
; spellings `LDG.64`/`LDG.U64` (and the ST/LD aliases) all encode the same
; word.  Data is an aligned even/odd register pair (low word first) and every
; address is an aligned 64-bit register pair, exactly like the 32-bit forms.
;
; One warp (block 32) copies 32 int64 values and writes three result windows:
;   0x2000  copy of A[i]                (LDG.64 -> STG.64)
;   0x2100  B[i] = A[i] + 1             (STG.64 -> LDG.64)
;   0x2200  B[i+1] read with imm18=8    (LD.64/ST.64 with an offset)
;
; Expected values come from the reference emulator (sw/aurora_asm/golden.py).
    .text
    .kernel isa_mem64

    S2R R1, %tid.x
    SHL R2, R1, 3           ; byte offset 8*i

    ; LDG.64: A[i] is a 64-bit value in the pair R6:R7.
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG.64 R6, [R4]

    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG.64 [R10], R6        ; 0x2000: A[i]

    ; STG.64 / LDG.64 round trip through an independent buffer.
    MOV R8, 0x1200
    MOV R9, 0
    IADD R8, R8, R2
    IADD R6, R6, 1          ; low word + 1 (pair base stays even)
    STG.64 [R8], R6         ; B[i] = A[i] + 1
    LDG.64 R12, [R8]

    MOV R14, 0x2100
    MOV R15, 0
    IADD R14, R14, R2
    STG.64 [R14], R12       ; 0x2100: B[i]

    ; LD.64 / ST.64 (generic aliases) with a non-zero imm18 offset.
    LD.64 R18, [R8+8]       ; B[i+1]
    MOV R20, 0x2200
    MOV R21, 0
    IADD R20, R20, R2
    ST.64 [R20], R18        ; 0x2200: B[i+1]

    EXIT

    .data
    .org 0x1000
A:
    .dword 0x0123456789abcdef
    .dword 0xfedcba9876543210
    .dword 0x00000000deadbeef
    .dword 0xffffffffffffffff
    .dword 0x8000000000000000
    .dword 0x7fffffffffffffff
    .dword 0x1111222233334444
    .dword 0x5555666677778888
    .dword 0x0000000100000000
    .dword 0x0000000000000001
    .dword 0xa5a5a5a5a5a5a5a5
    .dword 0x5a5a5a5a5a5a5a5a
    .dword 0x00000000ffffffff
    .dword 0xffffffff00000000
    .dword 0x0f0f0f0f0f0f0f0f
    .dword 0xf0f0f0f0f0f0f0f0
    .dword 0x123456789abcdef0
    .dword 0x0fedcba987654321
    .dword 0xcafebabedeadbeef
    .dword 0x0000000000000000
    .dword 0xffffffffffffffff
    .dword 0x0123456789abcdef
    .dword 0xfedcba9876543210
    .dword 0x0badf00d0badf00d
    .dword 0x1111111111111111
    .dword 0x2222222222222222
    .dword 0x3333333333333333
    .dword 0x4444444444444444
    .dword 0x5555555555555555
    .dword 0x6666666666666666
    .dword 0x7777777777777777
    .dword 0x8888888888888888
B:
    .org 0x1200
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0
