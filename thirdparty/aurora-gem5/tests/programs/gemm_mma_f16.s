; gemm_mma_f16.s -- AISA v1 warp-MMA FP16 GEMM, 16x16x16, one warp,
; two MMA.M16N8K16.F16 instructions, cooperative shared-memory staging with
; 128-bit global loads/stores and 64-bit shared-memory pairs.
;
; Launch: grid (1,1,1), block (32,1,1)  (a single warp: MMA is warp-wide).
;
; Semantics:
;   C[i][j] = sum(k = 0..15) A[i][k] * B[k][j]
;   A, B are IEEE binary16, C is binary32, all row-major.
;
; This vector is the gem5-first golden-vector gate for the FP16 MMA
; (docs/mma.md section 6) and, at the same time, exercises the 128-bit
; global/shared-memory path used by cooperative-matrix staging:
;
;   * A and B are copied global -> shared with LDG.128 / two STS.64
;     (16 bytes per lane, 32 lanes = 512 bytes per matrix);
;   * the A fragment is two LDS.64 per lane (16 bytes: 8 halves);
;   * each B N-tile fragment is one LDS.64 per lane (8 bytes: 4 halves);
;   * the two FP32 result blocks are written with STG.128.
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  A        16x16 FP16, row-major (512 bytes)
;   0x1200  B        16x16 FP16, row-major (512 bytes)
;   0x1400  GUARD0   u32 = 0xDEADBEEF (must not be touched)
;   0x1404  GUARD1   u32 = 0xCAFEBABE (must not be touched)
;   0x2000  C        16x16 FP32, row-major (1024 bytes)
;   0x2400  GUARD2   u32 = 0x5EED1234 (must not be touched)
;
; Shared memory:
;   0x000..0x1FF  A_s  16x16 FP16 tile, row-major
;   0x200..0x3FF  B_s  16x16 FP16 tile, row-major
;
; Fragment ABI (per lane t = %laneid; docs/mma.md section 3):
;   A (ra=R4, 4 regs): lane t holds A.flat[8*t .. 8*t+7], two halves per word;
;   B (rb=R12, 2 regs): lane t holds B.flat[4*t .. 4*t+3] for the N tile;
;   C/D (rc=rd=R20/R24, 4 regs): lane t holds C.flat[4*t .. 4*t+3].
;
; Expected results for the committed data (also cross-checked against
; aurora_asm.mma.reference_f16 by tests/test_arch_gate.py):
;   C[0][0] = -0.75, C[0][1] = -0.375, C[15][15] = -3.5, sum(C) = 5.125
;
; AISA v1: integer ALU, 128/64-bit memory, BAR.SYNC, MMA.M16N8K16.F16, EXIT.

    .text
    .kernel gemm_mma_f16

    ; ------------------------------------------------------------------
    ; Phase 1: cooperative global -> shared copy.  Lane t moves 16 bytes
    ; of A and 16 bytes of B with one 128-bit load/store each.
    ; ------------------------------------------------------------------
    S2R R1, %laneid         ; t = 0..31
    SHL R2, R1, 4           ; byte offset t*16

    MOV R6, A               ; R6:R7 = A base (64-bit global address)
    MOV R7, 0
    IADD R6, R6, R2
    LDG.128 R8, [R6+0]      ; R8..R11 = A[t*16 .. t*16+15]
    STS.64 [R2+0], R8       ; A_s[t*16 .. t*16+7]
    STS.64 [R2+8], R10      ; A_s[t*16+8 .. t*16+15]

    MOV R6, B               ; R6:R7 = B base
    MOV R7, 0
    IADD R6, R6, R2
    LDG.128 R8, [R6+0]
    STS.64 [R2+512], R8     ; B_s follows A_s
    STS.64 [R2+520], R10

    BAR.SYNC

    ; ------------------------------------------------------------------
    ; Phase 2: fragment load + two FP16 MMA instructions.
    ; ------------------------------------------------------------------
    LDS.64 R4, [R2+0]       ; A fragment: 4 words = A[t*16..t*16+15]
    LDS.64 R6, [R2+8]
    MOV R20, 0              ; C fragment for N tile 0
    MOV R21, 0
    MOV R22, 0
    MOV R23, 0
    MOV R24, 0              ; C fragment for N tile 1
    MOV R25, 0
    MOV R26, 0
    MOV R27, 0

    ; B fragment tile 0: addr = B_s + 16*t - 8*(t%2)
    AND R3, R1, 1
    SHL R3, R3, 3           ; 8*(t%2)
    ISUB R11, R2, R3        ; 16*t - 8*(t%2)
    IADD R11, R11, 512      ; + B_s
    LDS.64 R12, [R11+0]     ; R12:R13 = B.flat[4*t .. 4*t+3]
    MMA.M16N8K16.F16 R20, R4, R12, R20   ; C[:,0:8]  += A @ B[:,0:8]

    ; B fragment tile 1: columns 8..15 are 16 bytes further into the tile.
    LDS.64 R12, [R11+16]
    MMA.M16N8K16.F16 R24, R4, R12, R24   ; C[:,8:16] += A @ B[:,8:16]

    ; ------------------------------------------------------------------
    ; Epilogue: store the two 4-register FP32 accumulator blocks, 128-bit
    ; per lane.  C byte offset = 32*t - 16*(t%2) + 32*n.
    ; ------------------------------------------------------------------
    SHL R8, R2, 1           ; 32*t
    AND R3, R1, 1
    SHL R3, R3, 4           ; 16*(t%2)
    ISUB R8, R8, R3
    MOV R6, C
    MOV R7, 0
    IADD R6, R6, R8
    STG.128 [R6+0], R20     ; N tile 0
    STG.128 [R6+32], R24    ; N tile 1

    EXIT

    .data
    .org 0x1000
A:
    .word 0xbc00be00, 0x0000b800, 0x3c003800, 0xbe003e00
    .word 0xb800bc00, 0x38000000, 0x3e003c00, 0xbc00be00
    .word 0x0000b800, 0x3c003800, 0xbe003e00, 0xb800bc00
    .word 0x38000000, 0x3e003c00, 0xbc00be00, 0x0000b800
    .word 0x3c003800, 0xbe003e00, 0xb800bc00, 0x38000000
    .word 0x3e003c00, 0xbc00be00, 0x0000b800, 0x3c003800
    .word 0xbe003e00, 0xb800bc00, 0x38000000, 0x3e003c00
    .word 0xbc00be00, 0x0000b800, 0x3c003800, 0xbe003e00
    .word 0xb800bc00, 0x38000000, 0x3e003c00, 0xbc00be00
    .word 0x0000b800, 0x3c003800, 0xbe003e00, 0xb800bc00
    .word 0x38000000, 0x3e003c00, 0xbc00be00, 0x0000b800
    .word 0x3c003800, 0xbe003e00, 0xb800bc00, 0x38000000
    .word 0x3e003c00, 0xbc00be00, 0x0000b800, 0x3c003800
    .word 0xbe003e00, 0xb800bc00, 0x38000000, 0x3e003c00
    .word 0xbc00be00, 0x0000b800, 0x3c003800, 0xbe003e00
    .word 0xb800bc00, 0x38000000, 0x3e003c00, 0xbc00be00
    .word 0x0000b800, 0x3c003800, 0xbe003e00, 0xb800bc00
    .word 0x38000000, 0x3e003c00, 0xbc00be00, 0x0000b800
    .word 0x3c003800, 0xbe003e00, 0xb800bc00, 0x38000000
    .word 0x3e003c00, 0xbc00be00, 0x0000b800, 0x3c003800
    .word 0xbe003e00, 0xb800bc00, 0x38000000, 0x3e003c00
    .word 0xbc00be00, 0x0000b800, 0x3c003800, 0xbe003e00
    .word 0xb800bc00, 0x38000000, 0x3e003c00, 0xbc00be00
    .word 0x0000b800, 0x3c003800, 0xbe003e00, 0xb800bc00
    .word 0x38000000, 0x3e003c00, 0xbc00be00, 0x0000b800
    .word 0x3c003800, 0xbe003e00, 0xb800bc00, 0x38000000
    .word 0x3e003c00, 0xbc00be00, 0x0000b800, 0x3c003800
    .word 0xbe003e00, 0xb800bc00, 0x38000000, 0x3e003c00
    .word 0xbc00be00, 0x0000b800, 0x3c003800, 0xbe003e00
    .word 0xb800bc00, 0x38000000, 0x3e003c00, 0xbc00be00
    .word 0x0000b800, 0x3c003800, 0xbe003e00, 0xb800bc00
    .word 0x38000000, 0x3e003c00, 0xbc00be00, 0x0000b800

    .org 0x1200
B:
    .word 0xb400bc00, 0xbc003800, 0x3800b400, 0xb400bc00
    .word 0xbc003800, 0x3800b400, 0xb400bc00, 0xbc003800
    .word 0x3c003400, 0x3400b800, 0xb8003c00, 0x3c003400
    .word 0x3400b800, 0xb8003c00, 0x3c003400, 0x3400b800
    .word 0x0000ba00, 0xba003a00, 0x3a000000, 0x0000ba00
    .word 0xba003a00, 0x3a000000, 0x0000ba00, 0xba003a00
    .word 0xbc003800, 0x3800b400, 0xb400bc00, 0xbc003800
    .word 0x3800b400, 0xb400bc00, 0xbc003800, 0x3800b400
    .word 0x3400b800, 0xb8003c00, 0x3c003400, 0x3400b800
    .word 0xb8003c00, 0x3c003400, 0x3400b800, 0xb8003c00
    .word 0xba003a00, 0x3a000000, 0x0000ba00, 0xba003a00
    .word 0x3a000000, 0x0000ba00, 0xba003a00, 0x3a000000
    .word 0x3800b400, 0xb400bc00, 0xbc003800, 0x3800b400
    .word 0xb400bc00, 0xbc003800, 0x3800b400, 0xb400bc00
    .word 0xb8003c00, 0x3c003400, 0x3400b800, 0xb8003c00
    .word 0x3c003400, 0x3400b800, 0xb8003c00, 0x3c003400
    .word 0x3a000000, 0x0000ba00, 0xba003a00, 0x3a000000
    .word 0x0000ba00, 0xba003a00, 0x3a000000, 0x0000ba00
    .word 0xb400bc00, 0xbc003800, 0x3800b400, 0xb400bc00
    .word 0xbc003800, 0x3800b400, 0xb400bc00, 0xbc003800
    .word 0x3c003400, 0x3400b800, 0xb8003c00, 0x3c003400
    .word 0x3400b800, 0xb8003c00, 0x3c003400, 0x3400b800
    .word 0x0000ba00, 0xba003a00, 0x3a000000, 0x0000ba00
    .word 0xba003a00, 0x3a000000, 0x0000ba00, 0xba003a00
    .word 0xbc003800, 0x3800b400, 0xb400bc00, 0xbc003800
    .word 0x3800b400, 0xb400bc00, 0xbc003800, 0x3800b400
    .word 0x3400b800, 0xb8003c00, 0x3c003400, 0x3400b800
    .word 0xb8003c00, 0x3c003400, 0x3400b800, 0xb8003c00
    .word 0xba003a00, 0x3a000000, 0x0000ba00, 0xba003a00
    .word 0x3a000000, 0x0000ba00, 0xba003a00, 0x3a000000
    .word 0x3800b400, 0xb400bc00, 0xbc003800, 0x3800b400
    .word 0xb400bc00, 0xbc003800, 0x3800b400, 0xb400bc00

    .org 0x1400
GUARD0:
    .word 0xDEADBEEF
GUARD1:
    .word 0xCAFEBABE

    .org 0x2000
C:
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000
    .word 0x00000000, 0x00000000, 0x00000000, 0x00000000

    .org 0x2400
GUARD2:
    .word 0x5EED1234
