; relu.s -- AISA v1 elementwise ReLU on a signed INT32 buffer, 4 elements/thread.
;
; Launch: grid (1,1,1), block (16,1,1)  (16 threads x 4 elements = 64 elements).
;
; Semantics:
;   Y[i] = max(X[i], 0) for i = 0..63          (signed 32-bit)
;
; Each thread t owns the aligned 16-byte vector X[4t..4t+3], so the kernel
; uses one LDG.128 and one STG.128 per thread (the emulator implements the
; 128-bit forms as four 32-bit registers).  The max is computed per lane with
; the integer MAX instruction, whose default is signed (AISA v1: typ[0] = 0
; means signed; MAX.U would compare unsigned).
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  X       64 x INT32, row-major (256 bytes)
;   0x1100  GUARD0  u32 = 0xDEADBEEF (must not be touched)
;   0x1104  GUARD1  u32 = 0xCAFEBABE (must not be touched)
;   0x2000  Y       64 x INT32, row-major (256 bytes)
;   0x2100  GUARD2  u32 = 0x5EED1234 (must not be touched)
;
; Expected result for the data committed below (X[i] = 3*i - 100):
;   Y[i] = max(3*i - 100, 0);  Y[0..33] = 0, Y[34] = 2, ..., Y[63] = 89.
;   Specifically Y[32] = 0, Y[33] = 0, Y[34] = 2, Y[63] = 89.
;   GUARD0..2 remain 0xDEADBEEF / 0xCAFEBABE / 0x5EED1234.
;
; AISA v1 only (no TEX/MMA); tests patch X with randomized data.

    .text
    .kernel relu

    S2R R1, %tid.x          ; t = 0..15
    SHL R2, R1, 4           ; byte offset 16*t

    MOV R6, X               ; R6:R7 = X base
    MOV R7, 0
    IADD R8, R6, R2
    MOV R9, R7
    LDG.128 R10, [R8]       ; R10..R13 = X[4t..4t+3]

    MAX R10, R10, R0        ; signed max with 0
    MAX R11, R11, R0
    MAX R12, R12, R0
    MAX R13, R13, R0

    MOV R6, Y               ; R6:R7 = Y base
    MOV R7, 0
    IADD R8, R6, R2
    MOV R9, R7
    STG.128 [R8], R10       ; Y[4t..4t+3]
    EXIT

    .data
    .org 0x1000
X:
    .word -100, -97, -94, -91, -88, -85, -82, -79
    .word -76, -73, -70, -67, -64, -61, -58, -55
    .word -52, -49, -46, -43, -40, -37, -34, -31
    .word -28, -25, -22, -19, -16, -13, -10, -7
    .word -4, -1, 2, 5, 8, 11, 14, 17
    .word 20, 23, 26, 29, 32, 35, 38, 41
    .word 44, 47, 50, 53, 56, 59, 62, 65
    .word 68, 71, 74, 77, 80, 83, 86, 89
GUARD0:
    .word 0xDEADBEEF
GUARD1:
    .word 0xCAFEBABE
    .org 0x2000
Y:
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0
    .org 0x2100
GUARD2:
    .word 0x5EED1234
