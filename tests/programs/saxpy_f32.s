; saxpy_f32.s -- AISA v1 FP32 SAXPY over 64 elements, 2 elements/thread.
;
; Launch: grid (1,1,1), block (32,1,1)  (32 threads x 2 elements = 64).
;
; Semantics:
;   Y[i] = a * X[i] + Y[i] for i = 0..63        (binary32, in place)
;
; Each thread t owns elements t and t+32.  The multiply-add is a single FFMA
; (fused multiply-add), so no FDIV is involved and the result is rounded once.
; Values are loaded/scalar-broadcast-free: every lane loads X[i], Y[i] and the
; scalar a from the flat image.
;
; Memory layout (flat image; labels resolve to these addresses):
;   0x1000  X       64 x F32, row-major (256 bytes)
;   0x1100  Y       64 x F32, row-major (256 bytes, updated in place)
;   0x1200  A       F32 scalar
;   0x1204  GUARD0  u32 = 0xDEADBEEF (must not be touched)
;   0x1208  GUARD1  u32 = 0xCAFEBABE (must not be touched)
;   0x120c  GUARD2  u32 = 0x5EED1234 (must not be touched)
;
; Expected result for the data committed below (a = 1.5, X[i] = 0.5*i - 8,
; Y[i] = 1.0, all exact in binary32):
;   Y[i] = 0.75*i - 11;  Y[0] = -11.0, Y[1] = -10.25, ..., Y[63] = 36.25.
;   GUARD0..2 remain 0xDEADBEEF / 0xCAFEBABE / 0x5EED1234.
;
; AISA v1 only (no TEX/MMA); tests patch X, Y and A with randomized data.

    .text
    .kernel saxpy_f32

    S2R R1, %tid.x          ; t = 0..31
    SHL R2, R1, 2           ; byte offset 4*t

    MOV R6, A               ; R6:R7 = &a
    MOV R7, 0
    LDG R8, [R6]            ; a (F32 bits)

    MOV R10, X              ; R10:R11 = X base
    MOV R11, 0
    MOV R12, Y              ; R12:R13 = Y base
    MOV R13, 0

    ; Global addresses live in aligned even/odd register pairs, so X and Y
    ; working addresses use (R14:R15) and (R16:R17) respectively.
    MOV R14, R10            ; R14:R15 = X + 4*t
    MOV R15, R11
    IADD R14, R14, R2
    MOV R16, R12            ; R16:R17 = Y + 4*t
    MOV R17, R13
    IADD R16, R16, R2

    LDG R18, [R14]          ; X[t]
    LDG R19, [R16]          ; Y[t]
    FFMA R18, R8, R18, R19  ; a*X[t] + Y[t]
    STG [R16], R18          ; Y[t] updated in place

    IADD R14, R14, 128      ; &X[t+32]
    IADD R16, R16, 128      ; &Y[t+32]
    LDG R20, [R14]
    LDG R21, [R16]
    FFMA R20, R8, R20, R21
    STG [R16], R20
    EXIT

    .data
    .org 0x1000
X:
    .word 0xc1000000, 0xc0f00000, 0xc0e00000, 0xc0d00000, 0xc0c00000, 0xc0b00000, 0xc0a00000, 0xc0900000
    .word 0xc0800000, 0xc0600000, 0xc0400000, 0xc0200000, 0xc0000000, 0xbfc00000, 0xbf800000, 0xbf000000
    .word 0x00000000, 0x3f000000, 0x3f800000, 0x3fc00000, 0x40000000, 0x40200000, 0x40400000, 0x40600000
    .word 0x40800000, 0x40900000, 0x40a00000, 0x40b00000, 0x40c00000, 0x40d00000, 0x40e00000, 0x40f00000
    .word 0x41000000, 0x41080000, 0x41100000, 0x41180000, 0x41200000, 0x41280000, 0x41300000, 0x41380000
    .word 0x41400000, 0x41480000, 0x41500000, 0x41580000, 0x41600000, 0x41680000, 0x41700000, 0x41780000
    .word 0x41800000, 0x41840000, 0x41880000, 0x418c0000, 0x41900000, 0x41940000, 0x41980000, 0x419c0000
    .word 0x41a00000, 0x41a40000, 0x41a80000, 0x41ac0000, 0x41b00000, 0x41b40000, 0x41b80000, 0x41bc0000
Y:
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
    .word 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000
A:
    .word 0x3fc00000        ; 1.5f
GUARD0:
    .word 0xDEADBEEF
GUARD1:
    .word 0xCAFEBABE
GUARD2:
    .word 0x5EED1234
