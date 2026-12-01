; gemm_mma.s -- AISA v1 warp-MMA INT8 GEMM, 16x16x16, one warp, 2 MMA ops.
;
; Launch: grid (1,1,1), block (32,1,1)  (a single warp: MMA is warp-wide).
;
; Semantics:
;   C[i][j] = sum(k = 0..15) A[i][k] * B[k][j]
;   A, B are signed INT8, C is signed INT32, all row-major.
;
; This kernel exists to exercise the class-6 MMA path (docs/mma.md).  The
; scalar matmul_i8.s needs 1236 warp instructions for the same problem; this
; kernel keeps the same cooperative global->shared staging and replaces the
; 16-iteration scalar MAC loop with two MMA.M16N8K16 instructions (one per
; 8-wide N tile).  The default A/B data below is identical to matmul_i8.s, so
; the result (including C[0][0] = -43) must match the scalar kernel exactly.
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  A        16x16 INT8, row-major (256 bytes)
;   0x1100  B        16x16 INT8, row-major (256 bytes)
;   0x1200  GUARD0   u32 = 0xDEADBEEF (must not be touched)
;   0x1204  GUARD1   u32 = 0xCAFEBABE (must not be touched)
;   0x2000  C        16x16 INT32, row-major (1024 bytes)
;   0x2400  GUARD2   u32 = 0x5EED1234 (must not be touched)
;
; Shared memory:
;   0x000..0x0FF  A_s  16x16 INT8 tile, row-major
;   0x100..0x1FF  B_s  16x16 INT8 tile, row-major
;
; Fragment ABI (per lane, lane t = %laneid; see docs/mma.md):
;   A fragment (ra=R4, 2 regs): lane t holds A_s[t/2][8*(t%2) .. +7]
;   B fragment (rb=R12, 1 reg): lane t holds the 4 bytes
;       B_s[t/2][8*n + 4*(t%2) .. +3] for N tile n
;   C/D tile 0 (rc=rd=R20, 4 regs) and tile 1 (rc=rd=R24, 4 regs):
;       lane t accumulates and stores C[t/2][8*n + 4*(t%2) .. +3]
; The A/B bases are checked as the 8-register / 4-register ABI windows
; (ra=R4 -> R4..R11, rb=R12 -> R12..R15); K=16 reads only R4:R5 and R12.
;
; Expected result for the data committed below (checked by
; tests/test_mma_model.py, and identical to matmul_i8.s):
;   C[0][0]   = -43
;   C[0][1]   = 91
;   C[15][15] = -16
;   GUARD0..2 remain 0xDEADBEEF / 0xCAFEBABE / 0x5EED1234.
;
; AISA v1: integer ALU, global/shared memory, BAR.SYNC, MMA.M16N8K16, EXIT.

    .text
    .kernel gemm_mma

    ; ------------------------------------------------------------------
    ; Phase 1: cooperative global -> shared copy.  Each lane moves 8 bytes
    ; (two words) of A and 8 bytes of B.
    ; ------------------------------------------------------------------
    S2R R1, %laneid         ; t = 0..31
    SHL R2, R1, 3           ; byte offset t*8

    MOV R6, A               ; R6:R7 = A base (64-bit global address)
    MOV R7, 0
    IADD R6, R6, R2
    LDG R8, [R6+0]          ; A[t*8 .. t*8+3]
    LDG R9, [R6+4]          ; A[t*8+4 .. t*8+7]
    STS [R2+0], R8          ; A_s[t*8 ..]
    STS [R2+4], R9

    MOV R6, B               ; R6:R7 = B base
    MOV R7, 0
    IADD R6, R6, R2
    LDG R8, [R6+0]
    LDG R9, [R6+4]
    IADD R10, R2, 256       ; B_s follows A_s
    STS [R10+0], R8
    STS [R10+4], R9

    BAR.SYNC

    ; ------------------------------------------------------------------
    ; Phase 2: fragment load + two MMA instructions.
    ; ------------------------------------------------------------------
    LDS R4, [R2+0]          ; A fragment: lo word
    LDS R5, [R2+4]          ;              hi word

    MOV R20, 0              ; C fragment for N tile 0
    MOV R21, 0
    MOV R22, 0
    MOV R23, 0
    MOV R24, 0              ; C fragment for N tile 1
    MOV R25, 0
    MOV R26, 0
    MOV R27, 0

    ; B fragment tile 0: addr = B_s + 8*t - 4*(t%2)
    AND R3, R1, 1
    SHL R3, R3, 2           ; 4*(t%2)
    ISUB R11, R2, R3        ; 8*t - 4*(t%2)
    IADD R11, R11, 256      ; + B_s
    LDS R12, [R11+0]
    MMA.M16N8K16 R20, R4, R12, R20   ; C[:,0:8]  += A @ B[:,0:8]

    ; B fragment tile 1: +8 bytes (columns 8..15)
    LDS R12, [R11+8]
    MMA.M16N8K16 R24, R4, R12, R24   ; C[:,8:16] += A @ B[:,8:16]

    ; ------------------------------------------------------------------
    ; Epilogue: store the two 4-register accumulator blocks, 128-bit per
    ; lane, using four 32-bit STGs (RTL has no 128-bit memory op yet).
    ; C byte offset = 32*t - 16*(t%2) + 32*n.
    ; ------------------------------------------------------------------
    SHL R8, R2, 2           ; 32*t
    AND R3, R1, 1
    SHL R3, R3, 4           ; 16*(t%2)
    ISUB R8, R8, R3
    MOV R6, C
    MOV R7, 0
    IADD R6, R6, R8
    STG [R6+0], R20         ; N tile 0
    STG [R6+4], R21
    STG [R6+8], R22
    STG [R6+12], R23
    IADD R6, R6, 32
    STG [R6+0], R24         ; N tile 1
    STG [R6+4], R25
    STG [R6+8], R26
    STG [R6+12], R27

    EXIT

    .data
    .org 0x1000
A:
    .byte -4, -6, 0, -5, 7, 6, 7, 4, -2, -5, 7, -8, 4, 5, -8, 6
    .byte 0, -1, -5, 2, -8, -8, -8, -8, 4, -2, 5, -8, 8, -1, 6, 7
    .byte -1, 3, -1, -1, 6, 1, -8, 5, -5, -3, 1, -5, 2, 8, 5, 8
    .byte -2, 1, 1, 7, 8, 4, -7, 7, -1, 4, 5, -3, 3, 3, -6, 6
    .byte 8, -5, -3, 8, 4, 3, 7, -8, 7, -7, 1, 4, -3, -3, 8, -1
    .byte -8, -2, -1, 4, 8, 3, 3, 6, 0, -8, 4, 8, -4, 8, -2, 5
    .byte -7, 7, 3, -2, 8, 5, 7, 3, 5, 3, -8, 2, 6, -8, -1, -3
    .byte -3, -6, 0, -7, -6, -6, -8, 6, -8, 0, -1, 0, -5, -3, 3, 1
    .byte -6, -3, -3, 0, 8, -3, 0, 1, 6, 2, 7, 7, -5, -8, 1, 4
    .byte 2, 5, -2, 0, -5, 0, 8, -2, 5, -8, -1, -8, 4, -4, -7, -3
    .byte 6, 8, 5, -1, 8, 6, -1, 8, -8, 4, 2, 5, -7, 1, -4, -2
    .byte -7, 1, -6, -6, 1, 1, -3, 5, 0, -4, -8, -7, -2, 6, -3, 8
    .byte -7, 4, -2, 3, -5, -2, 5, -2, 7, -5, 4, 1, 8, 7, -8, 2
    .byte 4, 1, -8, -3, -2, 2, -4, 2, 5, -2, 0, -5, 4, 3, 7, -1
    .byte -6, -7, -6, -4, -3, -3, -2, 0, 2, 8, 0, 3, 2, 2, -5, 1
    .byte -1, 7, -4, -5, 2, -7, 5, -6, 4, -4, -4, 2, -5, 4, -6, -1
B:
    .byte -7, -6, -6, 3, -3, 1, 0, -2, -7, -3, 5, 4, 8, 3, 6, 8
    .byte 0, -7, -8, 3, 6, 2, 4, 5, 8, -3, -3, -1, -1, -8, -3, 2
    .byte -3, -4, 8, 8, 3, 8, -3, 6, 5, 8, 3, 3, 3, 6, -3, 4
    .byte 6, 8, -1, 7, 0, 7, 8, 8, 3, 6, 6, 3, 6, 7, -1, 2
    .byte -3, 0, 7, 1, 1, 8, 8, 8, 5, 1, -2, 7, 8, 3, -6, 2
    .byte -8, -2, -5, -7, -7, 0, -1, -5, 8, -4, 0, -1, -2, -7, 5, -7
    .byte -7, 3, 3, -3, -1, -8, -6, -5, -6, -8, -7, -8, 3, 0, -4, -3
    .byte -3, 8, -8, 4, -7, -1, -4, -7, -8, 3, -5, 1, 2, 7, -8, 1
    .byte 6, -7, 0, 4, -4, 7, -1, -6, 2, -5, -8, 6, -4, 8, 4, 7
    .byte 8, 2, -4, 2, 0, 0, 5, -8, -4, -7, 0, -7, -4, -3, -3, -5
    .byte 6, -1, 8, -7, -1, -1, 6, -6, 0, -6, -1, 3, 0, 5, 0, 8
    .byte -8, -4, -7, 4, 5, -3, -5, 8, -6, -1, -5, -5, -8, -3, -1, -5
    .byte -2, -8, 8, 6, 6, 1, 4, -2, -2, 5, 5, 8, -8, -7, 5, 8
    .byte -3, -5, 7, 3, -8, 8, -5, 3, 1, 3, 1, -8, 5, -5, -5, 1
    .byte -2, -8, 6, -7, 5, 7, 6, -2, -6, -8, 1, -8, 3, 1, -6, -1
    .byte 7, -2, -5, 3, 4, 6, -4, 3, 4, -5, 0, -5, -5, -6, 2, 4
    .org 0x1200
GUARD0:
    .word 0xDEADBEEF
GUARD1:
    .word 0xCAFEBABE
    .org 0x2000
C:
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .org 0x2400
GUARD2:
    .word 0x5EED1234
