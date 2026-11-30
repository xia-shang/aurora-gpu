; saxpy.s -- AISA v1 F32 SAXPY with an explicit loop
;
; Launch: grid (1,1,1), block (1,1,1).  A single thread loops over 32 elements:
;   for (i = 0; i < 32; ++i) y[i] = a * x[i] + y[i];
;
; Inputs (in the .data image, loaded at device address 0):
;   x at 0x1000: 32 x F32, x[i] = i + 1 (1.0 .. 32.0)
;   y at 0x1080: 32 x F32, y[i] = 0.5
;   a at 0x1100: F32, a = 2.5
; Output (in place):
;   y[i] = 2.5 * (i + 1) + 0.5  (3.0, 5.5, 8.0, ... 80.5), all exact in F32.
;
; The loop body is in-routine; the backward branch exercises BRA and SETP.

    .text
    .kernel saxpy

    MOV R10, 0x1100         ; &a
    MOV R11, 0
    LDG R12, [R10]          ; a (F32 bits)
    MOV R6, 0x1000          ; x base pair
    MOV R7, 0
    MOV R8, 0x1080          ; y base pair
    MOV R9, 0
    MOV R1, 0               ; i
    MOV R2, 32              ; N
loop:
    SHL R3, R1, 2           ; byte offset
    MOV R14, R6
    MOV R15, R7
    IADD R14, R14, R3
    LDG R16, [R14]          ; x[i]
    MOV R14, R8
    MOV R15, R9
    IADD R14, R14, R3
    LDG R17, [R14]          ; y[i]
    FMUL R16, R16, R12
    FADD R16, R16, R17
    STG [R14], R16          ; y[i] = a*x[i] + y[i]
    IADD R1, R1, 1
    SETP.LT P0, R1, R2
    @P0 BRA loop
    EXIT

    .data
    .org 0x1000
X:
    .word 0x3f800000, 0x40000000, 0x40400000, 0x40800000
    .word 0x40a00000, 0x40c00000, 0x40e00000, 0x41000000
    .word 0x41100000, 0x41200000, 0x41300000, 0x41400000
    .word 0x41500000, 0x41600000, 0x41700000, 0x41800000
    .word 0x41880000, 0x41900000, 0x41980000, 0x41a00000
    .word 0x41a80000, 0x41b00000, 0x41b80000, 0x41c00000
    .word 0x41c80000, 0x41d00000, 0x41d80000, 0x41e00000
    .word 0x41e80000, 0x41f00000, 0x41f80000, 0x42000000
Y:
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
    .word 0x3f000000, 0x3f000000, 0x3f000000, 0x3f000000
A:
    .word 0x40200000        ; 2.5f
