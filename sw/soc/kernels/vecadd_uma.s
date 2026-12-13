; vecadd_uma.s -- SoC vecadd kernel with all three buffers in the UMA/DRAM
; aperture at 0x4000_0000 (G4.6).
;
; One thread per element, grid (1,1,1), block (32,1,1). The buffers are:
;   A = 0x4000_0100, B = 0x4000_0200, C = 0x4000_0400
; The kernel code itself is copied by the firmware to the SRAM at 0x40000, so
; only the data addresses differ from vecadd.s. The 0x4000_0000 base is built
; with MOV+SHL because the MOV immediate field is smaller than 32 bits.
    .text
    .kernel vecadd_uma

    S2R R1, %tid.x
    SHL R2, R1, 2           ; byte offset 4*i

    MOV R4, 1
    SHL R4, R4, 30          ; R4 = 0x40000000 (UMA aperture)
    IADD R4, R4, 0x100      ; A base
    MOV R5, 0               ; high half of the 64-bit address
    IADD R4, R4, R2
    LDG R6, [R4]            ; A[i]

    MOV R8, 1
    SHL R8, R8, 30
    IADD R8, R8, 0x200      ; B base
    MOV R9, 0
    IADD R8, R8, R2
    LDG R7, [R8]            ; B[i]

    IADD R6, R6, R7

    MOV R10, 1
    SHL R10, R10, 30
    IADD R10, R10, 0x400    ; C base
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6           ; C[i] = A[i] + B[i]
    EXIT
