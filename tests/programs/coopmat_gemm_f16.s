; coopmat_gemm_f16.s -- VK_KHR_cooperative_matrix FP16 staging on AISA.
;
; A 16x16x16 FP16 GEMM that uses the exact shared-memory tile layout of the
; Vulkan RefBackend cooperative-matrix lowering
; (sw/vulkan/llvm/llvm_ir_to_aisa.cpp: coop_load/coop_store/coop_muladd):
;
;   * each 16x16 tile is 256 row-major 32-bit slots (1 KiB); the low half of
;     a slot holds one FP16 element;
;   * a lane stages 8 elements per tile at slots e*32 + lane (row-major), so
;     tile slot (r,c) is at byte r*64 + c*4;
;   * the A fragment (4 words) is packed from eight 32-bit slots with LDS and
;     SHL/OR; each B N-tile fragment (2 words) from four slots;
;   * the C accumulator is read with two LDS.64 and the D result written
;     with two STS.64 per N tile;
;   * the result tile is copied to global memory (32-bit slots).
;
; This is deliberately the RefBackend sequence, including LDS.128/STS.128,
; so the RTL system differential covers the FP16 cooperative-matrix staging
; path.  The A/B data is the same as gemm_mma_f16.s, so the result is
; C[0][0] = -0.75, C[0][1] = -0.375, C[15][15] = -3.5, sum(C) = 5.125.
;
; Launch: grid (1,1,1), block (32,1,1).
;
; Memory layout (flat image):
;   0x1000  A        16x16 FP16, row-major (512 bytes)
;   0x1200  B        16x16 FP16, row-major (512 bytes)
;   0x1400  GUARD0   u32 = 0xDEADBEEF
;   0x1404  GUARD1   u32 = 0xCAFEBABE
;   0x2000  C        16x16 FP32, row-major (1024 bytes)
;   0x2400  GUARD2   u32 = 0x5EED1234
;
; Shared memory (1 KiB tiles, row-major 32-bit slots):
;   0x000  A_s      16x16
;   0x400  B_s      16x16
;   0x800  C_s      16x16   (zeroed before the MMA)
;   0xC00  D_s      16x16   (result tile)

    .text
    .kernel coopmat_gemm_f16

    S2R R1, %laneid          ; d
    SHL R3, R1, 2            ; d*4: shared slot byte offset
    SHL R2, R1, 1            ; 2*d: global FP16 byte offset

    ; ---- stage A: slot e*32 + d <- A[e*64 + 2*d] ------------------------
    MOV R6, A
    MOV R7, 0
    IADD R6, R6, R2
    MOV R9, 0                ; A_s = 0
    IADD R9, R9, R3
    LDG.U16 R8, [R6+0]
    STS [R9+0], R8
    LDG.U16 R8, [R6+64]
    STS [R9+128], R8
    LDG.U16 R8, [R6+128]
    STS [R9+256], R8
    LDG.U16 R8, [R6+192]
    STS [R9+384], R8
    LDG.U16 R8, [R6+256]
    STS [R9+512], R8
    LDG.U16 R8, [R6+320]
    STS [R9+640], R8
    LDG.U16 R8, [R6+384]
    STS [R9+768], R8
    LDG.U16 R8, [R6+448]
    STS [R9+896], R8

    ; ---- stage B ---------------------------------------------------------
    MOV R10, B
    MOV R7, 0
    MOV R6, R10
    IADD R6, R6, R2
    MOV R9, 0x400
    IADD R9, R9, R3
    LDG.U16 R8, [R6+0]
    STS [R9+0], R8
    LDG.U16 R8, [R6+64]
    STS [R9+128], R8
    LDG.U16 R8, [R6+128]
    STS [R9+256], R8
    LDG.U16 R8, [R6+192]
    STS [R9+384], R8
    LDG.U16 R8, [R6+256]
    STS [R9+512], R8
    LDG.U16 R8, [R6+320]
    STS [R9+640], R8
    LDG.U16 R8, [R6+384]
    STS [R9+768], R8
    LDG.U16 R8, [R6+448]
    STS [R9+896], R8

    ; ---- zero the C accumulator tile ------------------------------------
    MOV R9, 0x800
    IADD R9, R9, R3
    STS [R9+0], R0
    STS [R9+128], R0
    STS [R9+256], R0
    STS [R9+384], R0
    STS [R9+512], R0
    STS [R9+640], R0
    STS [R9+768], R0
    STS [R9+896], R0

    BAR.SYNC

    ; ---- coop_muladd: A fragment (8 halves, 4 words) --------------------
    SHR R2, R1, 1            ; row
    SHL R2, R2, 6            ; row*64
    AND R3, R1, 1
    SHL R3, R3, 5            ; half*32
    IADD R2, R2, R3          ; A_s byte offset

    MOV R16, 0
    MOV R17, 0
    MOV R18, 0
    MOV R19, 0
    LDS R4, [R2+0]
    OR R16, R16, R4
    LDS R4, [R2+4]
    SHL R4, R4, 16
    OR R16, R16, R4
    LDS R4, [R2+8]
    OR R17, R17, R4
    LDS R4, [R2+12]
    SHL R4, R4, 16
    OR R17, R17, R4
    LDS R4, [R2+16]
    OR R18, R18, R4
    LDS R4, [R2+20]
    SHL R4, R4, 16
    OR R18, R18, R4
    LDS R4, [R2+24]
    OR R19, R19, R4
    LDS R4, [R2+28]
    SHL R4, R4, 16
    OR R19, R19, R4

    ; B and C/D fragment offset: row*64 + half*16.
    SHR R5, R1, 1
    SHL R5, R5, 6
    AND R6, R1, 1
    SHL R6, R6, 4
    IADD R5, R5, R6

    ; ---- N tile 0 --------------------------------------------------------
    MOV R20, 0
    MOV R21, 0
    LDS R4, [R5+0x400]
    OR R20, R20, R4
    LDS R4, [R5+0x404]
    SHL R4, R4, 16
    OR R20, R20, R4
    LDS R4, [R5+0x408]
    OR R21, R21, R4
    LDS R4, [R5+0x40c]
    SHL R4, R4, 16
    OR R21, R21, R4
    LDS.64 R22, [R5+0x800]
    LDS.64 R24, [R5+0x808]
    MMA.M16N8K16.F16 R22, R16, R20, R22
    STS.64 [R5+0xC00], R22
    STS.64 [R5+0xC08], R24

    ; ---- N tile 1 --------------------------------------------------------
    MOV R20, 0
    MOV R21, 0
    LDS R4, [R5+0x420]
    OR R20, R20, R4
    LDS R4, [R5+0x424]
    SHL R4, R4, 16
    OR R20, R20, R4
    LDS R4, [R5+0x428]
    OR R21, R21, R4
    LDS R4, [R5+0x42c]
    SHL R4, R4, 16
    OR R21, R21, R4
    LDS.64 R22, [R5+0x820]
    LDS.64 R24, [R5+0x828]
    MMA.M16N8K16.F16 R22, R16, R20, R22
    STS.64 [R5+0xC20], R22
    STS.64 [R5+0xC28], R24

    ; ---- copy the result tile to global C -------------------------------
    SHL R8, R1, 2            ; d*4
    MOV R12, C
    MOV R13, 0
    IADD R12, R12, R8
    MOV R11, 0xC00
    IADD R11, R11, R8
    LDS R4, [R11+0]
    STG [R12+0], R4
    LDS R4, [R11+128]
    STG [R12+128], R4
    LDS R4, [R11+256]
    STG [R12+256], R4
    LDS R4, [R11+384]
    STG [R12+384], R4
    LDS R4, [R11+512]
    STG [R12+512], R4
    LDS R4, [R11+640]
    STG [R12+640], R4
    LDS R4, [R11+768]
    STG [R12+768], R4
    LDS R4, [R11+896]
    STG [R12+896], R4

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
