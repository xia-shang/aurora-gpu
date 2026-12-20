; coopmat_gemm_int8.s -- VK_KHR_cooperative_matrix staging shape on AISA.
;
; A 16x16x16 INT8 GEMM that uses the exact shared-memory tile layout of the
; Vulkan RefBackend cooperative-matrix lowering
; (sw/vulkan/llvm/llvm_ir_to_aisa.cpp: coop_load/coop_store/coop_muladd):
;
;   * each 16x16 tile is 256 row-major 32-bit slots (1 KiB); the low byte of
;     a slot holds one INT8 element;
;   * a lane stages 8 elements per tile at slots e*32 + lane (row-major), so
;     tile slot (r,c) is at byte r*64 + c*4;
;   * the A fragment is packed from eight 32-bit slots with LDS + shifts;
;   * the two B N-tile fragments are packed from four 32-bit slots each;
;   * the C accumulator is read with two LDS.64 and the D result written
;     with two STS.64 per N tile;
;   * the result tile is copied to global memory (32-bit slots).
;
; This is deliberately the RefBackend sequence, including LDS.128/STS.128,
; so the RTL system differential covers the cooperative-matrix staging path
; and not only the standalone fragment ABI (tests/programs/gemm_mma.s).
;
; Launch: grid (1,1,1), block (32,1,1).
;
; Memory layout (flat image):
;   0x1000  A        16x16 INT8, row-major (256 bytes)
;   0x1100  B        16x16 INT8, row-major (256 bytes)
;   0x1200  GUARD0   u32 = 0xDEADBEEF
;   0x1204  GUARD1   u32 = 0xCAFEBABE
;   0x2000  C        16x16 INT32, row-major (1024 bytes)
;   0x2400  GUARD2   u32 = 0x5EED1234
;
; Shared memory (1 KiB tiles, row-major 32-bit slots):
;   0x000  A_s      16x16
;   0x400  B_s      16x16
;   0x800  C_s      16x16   (zeroed before the MMA)
;   0xC00  D_s      16x16   (result tile)
;
; The A/B data is the same as gemm_mma.s/matmul_i8.s, so the result is
; C[0][0] = -43, C[0][1] = 91, C[15][15] = -16, sum(C) = 452.

    .text
    .kernel coopmat_gemm_int8

    S2R R1, %laneid          ; d
    SHL R3, R1, 2            ; d*4: shared slot byte offset
    MOV R6, A
    MOV R7, 0
    IADD R6, R6, R1          ; global A + d (row-major INT8)

    ; ---- stage A: slot e*32 + d <- A[e*32 + d] -------------------------
    MOV R9, 0                ; A_s = 0
    IADD R9, R9, R3
    LDG.U8 R8, [R6+0]
    STS [R9+0], R8
    LDG.U8 R8, [R6+32]
    STS [R9+128], R8
    LDG.U8 R8, [R6+64]
    STS [R9+256], R8
    LDG.U8 R8, [R6+96]
    STS [R9+384], R8
    LDG.U8 R8, [R6+128]
    STS [R9+512], R8
    LDG.U8 R8, [R6+160]
    STS [R9+640], R8
    LDG.U8 R8, [R6+192]
    STS [R9+768], R8
    LDG.U8 R8, [R6+224]
    STS [R9+896], R8

    ; ---- stage B ---------------------------------------------------------
    MOV R10, B
    MOV R7, 0
    MOV R6, R10
    IADD R6, R6, R1
    MOV R9, 0x400
    IADD R9, R9, R3
    LDG.U8 R8, [R6+0]
    STS [R9+0], R8
    LDG.U8 R8, [R6+32]
    STS [R9+128], R8
    LDG.U8 R8, [R6+64]
    STS [R9+256], R8
    LDG.U8 R8, [R6+96]
    STS [R9+384], R8
    LDG.U8 R8, [R6+128]
    STS [R9+512], R8
    LDG.U8 R8, [R6+160]
    STS [R9+640], R8
    LDG.U8 R8, [R6+192]
    STS [R9+768], R8
    LDG.U8 R8, [R6+224]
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

    ; ---- coop_muladd: A fragment (8 bytes, 2 words) ----------------------
    SHR R2, R1, 1            ; row
    SHL R2, R2, 6            ; row*64
    AND R3, R1, 1
    SHL R3, R3, 5            ; half*32
    IADD R2, R2, R3          ; A_s byte offset

    MOV R16, 0
    MOV R17, 0
    LDS R4, [R2+0]
    OR R16, R16, R4
    LDS R4, [R2+4]
    SHL R4, R4, 8
    OR R16, R16, R4
    LDS R4, [R2+8]
    SHL R4, R4, 16
    OR R16, R16, R4
    LDS R4, [R2+12]
    SHL R4, R4, 24
    OR R16, R16, R4
    LDS R4, [R2+16]
    OR R17, R17, R4
    LDS R4, [R2+20]
    SHL R4, R4, 8
    OR R17, R17, R4
    LDS R4, [R2+24]
    SHL R4, R4, 16
    OR R17, R17, R4
    LDS R4, [R2+28]
    SHL R4, R4, 24
    OR R17, R17, R4

    ; B and C/D fragment offset: row*64 + half*16.
    SHR R5, R1, 1
    SHL R5, R5, 6
    AND R6, R1, 1
    SHL R6, R6, 4
    IADD R5, R5, R6

    ; ---- N tile 0 --------------------------------------------------------
    MOV R20, 0
    LDS R4, [R5+0x400]
    OR R20, R20, R4
    LDS R4, [R5+0x404]
    SHL R4, R4, 8
    OR R20, R20, R4
    LDS R4, [R5+0x408]
    SHL R4, R4, 16
    OR R20, R20, R4
    LDS R4, [R5+0x40c]
    SHL R4, R4, 24
    OR R20, R20, R4
    LDS.64 R22, [R5+0x800]
    LDS.64 R24, [R5+0x808]
    MMA.M16N8K16 R22, R16, R20, R22
    STS.64 [R5+0xC00], R22
    STS.64 [R5+0xC08], R24

    ; ---- N tile 1 --------------------------------------------------------
    MOV R20, 0
    LDS R4, [R5+0x420]
    OR R20, R20, R4
    LDS R4, [R5+0x424]
    SHL R4, R4, 8
    OR R20, R20, R4
    LDS R4, [R5+0x428]
    SHL R4, R4, 16
    OR R20, R20, R4
    LDS R4, [R5+0x42c]
    SHL R4, R4, 24
    OR R20, R20, R4
    LDS.64 R22, [R5+0x820]
    LDS.64 R24, [R5+0x828]
    MMA.M16N8K16 R22, R16, R20, R22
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
