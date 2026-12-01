; vecadd.s -- SoC variant of the AISA vector add kernel.
;
; One thread per element, grid (1,1,1), block (32,1,1).
; The firmware fills A (0x10000) and B (0x10080) and checks C (0x11000).
; Code is assembled at address 0 and copied by the firmware to 0x40000, so
; every data address below is absolute.
    .text
    .kernel vecadd

    S2R R1, %tid.x
    SHL R2, R1, 2
    MOV R4, 0x10000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; A[i]

    MOV R8, 0x10080
    MOV R9, 0
    IADD R8, R8, R2
    LDG R7, [R8]            ; B[i]

    IADD R6, R6, R7
    MOV R10, 0x11000
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6           ; C[i] = A[i] + B[i]
    EXIT
