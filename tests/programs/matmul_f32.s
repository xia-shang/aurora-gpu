; matmul_f32.s -- AISA v1 FP32 matrix multiply, 16x16x16, tiled through
; shared memory, FFMA accumulation (no FDIV anywhere in this kernel).
;
; Launch: grid (1,1,1), block (128,1,1)  (4 warps).
;
; Semantics:
;   C[i][j] = sum(k = 0..15) A[i][k] * B[k][j]
;   A, B, C are binary32 (FADD/FMUL/FFMA only; AISA v1 has no FP immediates).
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  A       16x16 F32, row-major (1024 bytes)
;   0x1400  B       16x16 F32, row-major (1024 bytes)
;   0x1800  GUARD0  u32 = 0xDEADBEEF (must not be touched)
;   0x1804  GUARD1  u32 = 0xCAFEBABE (must not be touched)
;   0x2000  C       16x16 F32, row-major (1024 bytes)
;   0x2400  GUARD2  u32 = 0x5EED1234 (must not be touched)
;
; Shared memory layout (SMEM, 32 KiB available):
;   0x000..0x3FF  A_s  16x16 F32 tile (row-major, 64-byte row stride)
;   0x400..0x7FF  B_s  16x16 F32 tile (row-major, 64-byte row stride)
;
; Tiling: one workgroup, one 16x16x16 tile.  Each of the 128 threads copies two
; consecutive F32 elements of A and of B from global to shared with
; LDG.U64/STS.64 (8 bytes per thread per matrix), then BAR.SYNC.  The k-loop
; follows: each thread owns output elements t and t+128 and performs 16 FFMAs
; per element against the shared tiles.  Because the full K=16 depth fits in
; shared memory the outer K loop of a larger GEMM is not needed; the same
; loop nest runs per K-tile when M,N,K exceed the tile.
;
; Warp-uniformity: all loop bounds are constants, so the single backward
; branch is warp-uniform.  No divergence is required.
;
; Expected result for the data committed below (independently recomputed by
; tests/test_ai_kernels.py; exact in binary32 because inputs are multiples of
; 1/8, products are multiples of 1/64 and every partial sum is representable):
;   C[0][0]   = 13.421875
;   C[0][1]   = 6.453125
;   C[15][15] = 3.109375
;   sum(C)    = -26.484375
;   GUARD0..2 remain 0xDEADBEEF / 0xCAFEBABE / 0x5EED1234.
;
; AISA v1 only (no TEX/MMA).

    .text
    .kernel matmul_f32

    ; ------------------------------------------------------------------
    ; Phase 1: cooperative global -> shared copy.  Thread t copies F32
    ; elements 2t and 2t+1 of each 16x16 matrix.
    ; ------------------------------------------------------------------
    S2R R1, %tid.x          ; t = 0..127
    SHL R2, R1, 3           ; byte offset t*8

    MOV R6, A               ; R6:R7 = A base
    MOV R7, 0
    MOV R8, R6
    MOV R9, R7
    IADD R8, R8, R2
    LDG.U64 R4, [R8]        ; R4:R5 = A[t*2], A[t*2+1]
    STS.64 [R2], R4         ; A_s[t*2], A_s[t*2+1]

    MOV R10, B              ; R10:R11 = B base
    MOV R11, 0
    MOV R12, R10
    MOV R13, R11
    IADD R12, R12, R2
    LDG.U64 R4, [R12]
    IADD R14, R2, 1024      ; B_s at shared offset 1024
    STS.64 [R14], R4

    BAR.SYNC                ; A_s/B_s visible to every warp

    ; ------------------------------------------------------------------
    ; Phase 2a: output element idx0 = t (rows 0..7).
    ; ------------------------------------------------------------------
    AND R15, R1, 15         ; col = t & 15
    AND R16, R1, -16        ; row*16
    SHL R16, R16, 2         ; A_s byte offset of row: row*64
    MOV R17, 16             ; k countdown
    MOV R18, 0              ; +0.0f accumulator
    MOV R21, R16            ; &A_s[row][0]
    SHL R22, R15, 2
    IADD R22, R22, 1024     ; &B_s[0][col]
loop0:
    LDS R19, [R21+0]        ; A_s[row][k]
    LDS R20, [R22+0]        ; B_s[k][col]
    FFMA R18, R19, R20, R18 ; acc = A*B + acc
    IADD R21, R21, 4        ; next k in A_s
    IADD R22, R22, 64       ; next k in B_s (64-byte row stride)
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

    ; ------------------------------------------------------------------
    ; Phase 2b: output element idx1 = t + 128 (rows 8..15).  128 is a
    ; multiple of 16, so the column is unchanged and A_s moves by 8 rows.
    ; ------------------------------------------------------------------
    IADD R21, R16, 512      ; &A_s[row+8][0]
    SHL R22, R15, 2
    IADD R22, R22, 1024     ; &B_s[0][col]
    MOV R17, 16
    MOV R18, 0
loop1:
    LDS R19, [R21+0]
    LDS R20, [R22+0]
    FFMA R18, R19, R20, R18
    IADD R21, R21, 4
    IADD R22, R22, 64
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

    EXIT

    ; ------------------------------------------------------------------
    ; Data.  A and B are the seed-3/seed-4 -2..2 matrices produced by
    ; `python3 -m aurora_asm.examples.matmul_gen --dtype f32 --emit-s`;
    ; tests may overwrite them (matmul_gen.patch_memory).
    ; ------------------------------------------------------------------
    .data
    .org 0x1000
A:
    .word 0xbf800000, 0x3e000000, 0xbf000000, 0x3ec00000, 0x3f000000, 0xbfe00000, 0xc0000000, 0x3fb00000
    .word 0xbf800000, 0xbf900000, 0x40000000, 0xbe000000, 0x3fb00000, 0xbe000000, 0x3f000000, 0xbfb00000
    .word 0x3f000000, 0x3fc00000, 0x3e000000, 0x3f800000, 0x3f200000, 0xbfe00000, 0x3f800000, 0x3ec00000
    .word 0xbf400000, 0xbff00000, 0x3fc00000, 0xbe000000, 0x3f600000, 0x3fc00000, 0x3f600000, 0x3fd00000
    .word 0xbec00000, 0x3fa00000, 0xbe800000, 0x3fe00000, 0x3fc00000, 0xbfd00000, 0xbfc00000, 0xbf900000
    .word 0x3ff00000, 0xbe800000, 0x3f000000, 0xbf400000, 0x00000000, 0xbf000000, 0xbf200000, 0x3ec00000
    .word 0x3ec00000, 0x3fd00000, 0x3f400000, 0x3fe00000, 0x3fb00000, 0x40000000, 0x3f200000, 0xbfb00000
    .word 0x3fc00000, 0x3ff00000, 0x3fd00000, 0x3e800000, 0x3f600000, 0xbf900000, 0x3fb00000, 0x3e800000
    .word 0xbf600000, 0xbfe00000, 0x3fb00000, 0x40000000, 0xbfd00000, 0x3fa00000, 0xbec00000, 0xbfb00000
    .word 0xbf600000, 0x3f900000, 0x3fc00000, 0xbff00000, 0x3f000000, 0xbff00000, 0x3f600000, 0xbf200000
    .word 0x3fc00000, 0x3ff00000, 0x00000000, 0x40000000, 0xbf400000, 0xbfe00000, 0x3ec00000, 0xbff00000
    .word 0xbfa00000, 0xbec00000, 0x3f000000, 0xbfb00000, 0xbff00000, 0x3fc00000, 0xbf400000, 0x3ff00000
    .word 0x3fd00000, 0xbf000000, 0xbe000000, 0x3e000000, 0x3f200000, 0x3ec00000, 0x3e800000, 0x3f000000
    .word 0x3fe00000, 0x00000000, 0xbe800000, 0x3f600000, 0xbf800000, 0xbf400000, 0x3ff00000, 0x3e000000
    .word 0x3e800000, 0xc0000000, 0xbec00000, 0x3ec00000, 0xbff00000, 0x3f000000, 0x3f000000, 0xbfe00000
    .word 0x3f000000, 0xbe000000, 0x3f400000, 0xbf200000, 0x3f600000, 0x3f800000, 0xbff00000, 0xbfe00000
    .word 0x3f400000, 0x3ff00000, 0xbf800000, 0xbe000000, 0x3ec00000, 0xbf400000, 0xbf000000, 0xbf400000
    .word 0xbf000000, 0x3ec00000, 0xbf400000, 0xbf000000, 0x3f900000, 0xbff00000, 0x3e800000, 0x3f800000
    .word 0xbf400000, 0xbf900000, 0x3fa00000, 0xbf800000, 0xbfa00000, 0xbe800000, 0x3f400000, 0xbfd00000
    .word 0xbf400000, 0xbf200000, 0x3fb00000, 0xbe800000, 0x3fb00000, 0xbfb00000, 0xbf200000, 0x3f200000
    .word 0x3fc00000, 0xbe800000, 0xbf900000, 0xbfc00000, 0x3e000000, 0xbfa00000, 0x3fa00000, 0x3fb00000
    .word 0xbfa00000, 0xbf600000, 0x3fa00000, 0x3f200000, 0x3fa00000, 0xbf200000, 0xbfc00000, 0xbf600000
    .word 0x3f900000, 0xbf600000, 0xbf200000, 0xbec00000, 0xbec00000, 0xbec00000, 0x3fd00000, 0xbfb00000
    .word 0xc0000000, 0x3fe00000, 0x3fc00000, 0x40000000, 0xbe800000, 0x3fe00000, 0x3fe00000, 0xbf900000
    .word 0x3f800000, 0x3fb00000, 0x3f200000, 0x3e000000, 0xbf600000, 0xbf200000, 0xbf900000, 0xbfe00000
    .word 0x3ec00000, 0xbf600000, 0x3fa00000, 0xbff00000, 0x3fd00000, 0x3f400000, 0x3fe00000, 0x3fd00000
    .word 0x3fd00000, 0x3e800000, 0xc0000000, 0x3f800000, 0xbfb00000, 0xbf400000, 0x3f200000, 0x3e000000
    .word 0xbec00000, 0x3fe00000, 0x3f000000, 0xbf200000, 0xbf800000, 0x3fc00000, 0xbe000000, 0x3f900000
    .word 0xbf200000, 0xbfa00000, 0x3e000000, 0x3fa00000, 0xbfb00000, 0x3f900000, 0x3fd00000, 0x3fa00000
    .word 0x3fa00000, 0xc0000000, 0x3f000000, 0x3fc00000, 0xbfe00000, 0xbf600000, 0xbf600000, 0x3e000000
    .word 0xbe800000, 0xbe000000, 0x3f900000, 0xc0000000, 0xbfe00000, 0xbfc00000, 0xbfc00000, 0xbfe00000
    .word 0x3ff00000, 0x3fb00000, 0xbfd00000, 0x00000000, 0xbf400000, 0xbf400000, 0xbf200000, 0x3f200000
    ; 16x16 F32, row-major, 256 element(s)
B:
    .word 0xbf800000, 0xbfd00000, 0xbec00000, 0xbfb00000, 0xbfe00000, 0xbec00000, 0x3fd00000, 0x3fa00000
    .word 0x3f800000, 0xbf900000, 0x3e000000, 0xbf600000, 0xbfa00000, 0xbfd00000, 0xbf900000, 0x3fe00000
    .word 0x3fb00000, 0x3fa00000, 0x3fa00000, 0xbfa00000, 0xbf400000, 0x3f000000, 0x3f600000, 0x3fb00000
    .word 0x3fc00000, 0xbfd00000, 0x3ec00000, 0x3f200000, 0x00000000, 0xbfa00000, 0xbe000000, 0xbfd00000
    .word 0x3fe00000, 0x3fc00000, 0x3e800000, 0xbf400000, 0x3fd00000, 0x3e800000, 0x3fc00000, 0x3fb00000
    .word 0x00000000, 0xbec00000, 0x3ec00000, 0xbe800000, 0xbfb00000, 0xbf400000, 0x3fa00000, 0xbff00000
    .word 0xbff00000, 0x3f000000, 0xbf600000, 0x3e000000, 0xbe000000, 0xbf200000, 0x40000000, 0xbfa00000
    .word 0xbec00000, 0xbfa00000, 0x3f000000, 0xbf600000, 0xbf200000, 0x3f800000, 0xbf400000, 0x3e800000
    .word 0x3fd00000, 0xbfd00000, 0xbfe00000, 0xbf900000, 0x3f800000, 0x3f000000, 0xbf800000, 0xbf200000
    .word 0xbfa00000, 0xbe000000, 0xbff00000, 0x3f400000, 0x3fd00000, 0x3ff00000, 0x3f800000, 0x3ff00000
    .word 0xbff00000, 0xbf600000, 0x3ff00000, 0x3f900000, 0xbec00000, 0x3fe00000, 0x3f000000, 0x3fa00000
    .word 0xbf600000, 0xbfa00000, 0xbe800000, 0xbfc00000, 0xbf000000, 0x3ff00000, 0xbf200000, 0xc0000000
    .word 0xbff00000, 0xbfb00000, 0x3f900000, 0xbf000000, 0xbf600000, 0xbfd00000, 0x3ff00000, 0xbe800000
    .word 0xbf900000, 0xbfe00000, 0xbfe00000, 0xbfb00000, 0x3f400000, 0xbfb00000, 0xbff00000, 0x00000000
    .word 0xbf800000, 0x40000000, 0xbfc00000, 0x3e000000, 0x3f900000, 0xbec00000, 0x40000000, 0xbe000000
    .word 0xbf800000, 0xbec00000, 0xbff00000, 0xbec00000, 0xbf800000, 0x3fc00000, 0x3fb00000, 0x00000000
    .word 0xbff00000, 0xbf800000, 0xbf800000, 0xbf900000, 0xbf900000, 0x3fc00000, 0xbfb00000, 0xbfe00000
    .word 0x3fe00000, 0x3e800000, 0x40000000, 0xbec00000, 0x3fd00000, 0x3f200000, 0x3f900000, 0x3f800000
    .word 0x00000000, 0xbfd00000, 0xbf900000, 0x3fc00000, 0x3fd00000, 0x3fe00000, 0xbf200000, 0x3f200000
    .word 0x3fa00000, 0x3f200000, 0x3fa00000, 0x3e000000, 0x3f200000, 0x3f400000, 0xbf600000, 0x3fe00000
    .word 0x3ff00000, 0xbfe00000, 0x3ff00000, 0x3ff00000, 0x3f200000, 0xbff00000, 0x3fd00000, 0xbfc00000
    .word 0x3ff00000, 0x3f200000, 0xbfe00000, 0xbfb00000, 0x3f000000, 0x3e800000, 0x3f800000, 0x3fe00000
    .word 0xbf900000, 0xc0000000, 0x3fe00000, 0xc0000000, 0x3fc00000, 0xbfc00000, 0x3fa00000, 0x3f900000
    .word 0x3fc00000, 0x3e800000, 0x3fc00000, 0xbfa00000, 0x3f200000, 0xbf200000, 0x3fd00000, 0x3f900000
    .word 0xbe000000, 0x3e000000, 0xbff00000, 0xbff00000, 0x3ec00000, 0x00000000, 0x3fc00000, 0x3ec00000
    .word 0xbfc00000, 0xbf000000, 0x3f900000, 0x3e000000, 0xc0000000, 0x3fb00000, 0x3fa00000, 0xbfd00000
    .word 0x3e000000, 0xbf000000, 0x3f900000, 0xbf400000, 0xbf900000, 0x00000000, 0x3ff00000, 0xbfd00000
    .word 0xbfc00000, 0x3f000000, 0x3fc00000, 0x00000000, 0xbe800000, 0x3fb00000, 0x3f900000, 0xbfe00000
    .word 0x3fc00000, 0xbfa00000, 0xbf400000, 0x3fb00000, 0xbe800000, 0x3fa00000, 0xbfb00000, 0x3fc00000
    .word 0xbfa00000, 0xbfb00000, 0x00000000, 0xbf200000, 0x3e000000, 0x3fd00000, 0x3f600000, 0xc0000000
    .word 0xbf400000, 0x3e000000, 0x00000000, 0x3f600000, 0xbe000000, 0xbfe00000, 0xbf800000, 0x3fb00000
    .word 0xbf200000, 0x3f900000, 0x40000000, 0x3f000000, 0x3f400000, 0x3f000000, 0xbf400000, 0x3fd00000
    ; 16x16 F32, row-major, 256 element(s)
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
