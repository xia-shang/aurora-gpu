; vecadd.s -- AISA v1 vector add (one thread per element)
;
; Launch: grid (1,1,1), block (32,1,1).
; Inputs (in the .data image, loaded at device address 0):
;   A at 0x1000: 32 x int32, A[i] = i
;   B at 0x1080: 32 x int32, B[i] = 0
; Output:
;   C at 0x2000: 32 x int32, C[i] = A[i] + B[i] = i  (i = 0..31)
;
; This kernel is self-contained: the assembler emits code at address 0 and the
; data image at its assembled address (0x1000), so the same flat image can be
; loaded by both the reference emulator and the RTL testbench.

    .text
    .kernel vecadd

    S2R R1, %tid.x          ; element index
    SHL R2, R1, 2           ; byte offset
    MOV R4, 0x1000          ; A base (low 32 bits), high = 0
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; A[i]

    MOV R8, 0x1080          ; B base
    MOV R9, 0
    IADD R8, R8, R2
    LDG R7, [R8]            ; B[i]

    IADD R6, R6, R7
    MOV R10, 0x2000         ; C base
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6           ; C[i] = A[i] + B[i]
    EXIT

    .data
    .org 0x1000
A:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
B:
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
