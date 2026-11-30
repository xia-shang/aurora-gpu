; matmul_i8.s -- AISA v1 INT8 matrix multiply, 16x16x16, tiled through shared
; memory, INT32 accumulators.
;
; Launch: grid (1,1,1), block (128,1,1)  (4 warps, what a single workgroup can
; hold: AISA v1 caps a workgroup at 128 threads).
;
; Semantics:
;   C[i][j] = sum(k = 0..15) A[i][k] * B[k][j]
;   A, B are signed INT8 (two's complement), C is signed INT32.
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  A        16x16 INT8, row-major (256 bytes)
;   0x1100  B        16x16 INT8, row-major (256 bytes)
;   0x1200  CHECKSUM u32, initialised to 0; the kernel accumulates sum(C) here
;           with ATOM.ADD (one atomic per output element).
;   0x1204  GUARD0   u32 = 0xDEADBEEF (must not be touched)
;   0x1208  GUARD1   u32 = 0xCAFEBABE (must not be touched)
;   0x2000  C        16x16 INT32, row-major (1024 bytes)
;   0x2400  GUARD2   u32 = 0x5EED1234 (must not be touched)
;
; Shared memory layout (SMEM, 32 KiB available):
;   0x000..0x0FF  A_s  16x16 INT8 tile (row-major, the whole A matrix)
;   0x100..0x1FF  B_s  16x16 INT8 tile (row-major, the whole B matrix)
;   INT8 elements are stored one per byte, so lanes that need neighbouring
;   k/column values hit the same 32-bit shared word: use the byte-granular
;   LDS.S8/STS.U8 forms (the emulator implements them; a real 32-bank smem
;   would broadcast same-word lanes).
;
; Tiling: one workgroup, one 16x16x16 tile.  Phase 1 cooperatively streams A
; and B from global to shared (2 INT8 per thread for each matrix), then
; BAR.SYNC.  Phase 2 is the k-loop: each thread owns two output elements
; (t and t+128) and accumulates 16 MACs per element from shared memory.  The
; whole 16-deep K dimension fits in shared memory, so there is exactly one
; tile: the outer K loop a larger GEMM would need is not present.  For
; M,N,K > 16 the same loop nest is what a multi-tile kernel would run per tile.
;
; Warp-uniformity: every loop bound (k count = 16, the two fixed outputs) is
; data-independent, so the only branch predicates are warp-uniform.  No
; divergent control flow is required.
;
; Expected result for the data committed below (independently recomputed by
; tests/test_ai_kernels.py; this comment documents a spot check):
;   C[0][0]   = -43
;   C[0][1]   = 91
;   C[15][15] = -16
;   sum(C)    = 452  (written to CHECKSUM at 0x1200)
;   GUARD0..2 remain 0xDEADBEEF / 0xCAFEBABE / 0x5EED1234.
;
; AISA v1 only (no TEX/MMA): integer ALU, global/shared/atomic memory, BAR.SYNC.

    .text
    .kernel matmul_i8

    ; ------------------------------------------------------------------
    ; Phase 1: cooperative global -> shared copy of A and B.
    ; Thread t owns INT8 elements 2t and 2t+1 of each 256-byte matrix.
    ; ------------------------------------------------------------------
    S2R R1, %tid.x          ; t = 0..127
    SHL R2, R1, 1           ; byte offset t*2 inside a 256-byte matrix

    MOV R6, A               ; R6:R7 = A base (64-bit global address)
    MOV R7, 0
    MOV R8, R6
    MOV R9, R7
    IADD R8, R8, R2
    LDG.S8 R4, [R8+0]       ; A[2t]
    LDG.S8 R5, [R8+1]       ; A[2t+1]
    STS.U8 [R2+0], R4       ; A_s[2t]
    STS.U8 [R2+1], R5       ; A_s[2t+1]

    MOV R10, B              ; R10:R11 = B base
    MOV R11, 0
    MOV R12, R10
    MOV R13, R11
    IADD R12, R12, R2
    LDG.S8 R4, [R12+0]
    LDG.S8 R5, [R12+1]
    IADD R14, R2, 256       ; B_s lives 256 bytes after A_s
    STS.U8 [R14+0], R4
    STS.U8 [R14+1], R5

    BAR.SYNC                ; A_s/B_s visible to every warp

    ; ------------------------------------------------------------------
    ; Phase 2a: output element idx0 = t (rows 0..7, all 16 columns).
    ; ------------------------------------------------------------------
    AND R15, R1, 15         ; col = t & 15
    AND R16, R1, -16        ; A_s byte offset of the row: (t>>4)*16
    MOV R17, 16             ; k countdown
    MOV R18, 0              ; INT32 accumulator
    MOV R21, R16            ; A_s pointer: &A_s[row][0]
    IADD R22, R15, 256      ; B_s pointer: &B_s[0][col]
loop0:
    LDS.S8 R19, [R21+0]     ; A_s[row][k]
    LDS.S8 R20, [R22+0]     ; B_s[k][col]
    IMAD R18, R19, R20, R18 ; acc += A*B
    IADD R21, R21, 1        ; next k in A_s (row-major)
    IADD R22, R22, 16       ; next k in B_s (row stride 16)
    IADD R17, R17, -1
    SETP.GT P0, R17, R0
    @P0 BRA loop0

    SHL R28, R1, 2          ; byte offset t*4 into C
    MOV R6, C               ; R6:R7 = C base
    MOV R7, 0
    MOV R26, R6
    MOV R27, R7
    IADD R26, R26, R28
    STG [R26], R18          ; C[row][col] = idx0
    MOV R6, CHECKSUM
    MOV R7, 0
    ATOM.ADD R0, [R6], R18  ; checksum += C[idx0] (old value discarded)

    ; ------------------------------------------------------------------
    ; Phase 2b: output element idx1 = t + 128 (rows 8..15).  Since 128 is a
    ; multiple of 16, idx1 has the same column and row base + 128 bytes in A_s.
    ; ------------------------------------------------------------------
    IADD R21, R16, 128      ; &A_s[row+8][0]
    IADD R22, R15, 256      ; &B_s[0][col] again
    MOV R17, 16
    MOV R18, 0
loop1:
    LDS.S8 R19, [R21+0]
    LDS.S8 R20, [R22+0]
    IMAD R18, R19, R20, R18
    IADD R21, R21, 1
    IADD R22, R22, 16
    IADD R17, R17, -1
    SETP.GT P0, R17, R0
    @P0 BRA loop1

    MOV R6, C
    MOV R7, 0
    MOV R26, R6
    MOV R27, R7
    IADD R26, R26, R28
    IADD R26, R26, 512      ; (t+128)*4 = t*4 + 512
    STG [R26], R18
    MOV R6, CHECKSUM
    MOV R7, 0
    ATOM.ADD R0, [R6], R18

    EXIT

    ; ------------------------------------------------------------------
    ; Data.  A and B are the seed-1/seed-2 -8..8 matrices produced by
    ; `python3 -m aurora_asm.examples.matmul_gen --emit-s`; tests may overwrite
    ; them in the image (see matmul_gen.patch_memory).
    ; ------------------------------------------------------------------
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
CHECKSUM:
    .word 0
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
