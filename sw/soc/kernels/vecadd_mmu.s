; vecadd_mmu.s -- SoC vecadd kernel that runs through Sv39 page tables.
;
; One thread per element, grid (1,1,1), block (32,1,1). Unlike vecadd.s this
; kernel uses virtual addresses:
;   - A is read through the remapped 4 KiB page  VA 0x4000_0000 -> PA 0x0001_0000
;   - B is read through the identity-mapped 1 GiB leaf at VA 0x0001_0080
;   - C is written through the remapped 4 KiB page VA 0x4000_1000 -> PA 0x0001_1000
; The firmware builds exactly those mappings before launching (SOC_MMU).
    .text
    .kernel vecadd_mmu

    S2R R1, %tid.x
    SHL R2, R1, 2           ; byte offset 4*i

    MOV R4, 1
    SHL R4, R4, 30          ; R4 = 0x40000000 (remapped A page)
    MOV R5, 0               ; high half of the 64-bit VA
    IADD R4, R4, R2
    LDG R6, [R4]            ; A[i], translated

    MOV R8, 0x10080
    MOV R9, 0
    IADD R8, R8, R2
    LDG R7, [R8]            ; B[i], identity-mapped

    IADD R6, R6, R7

    MOV R10, 1
    SHL R10, R10, 30        ; R10 = 0x40000000
    IADD R10, R10, 0x1000   ; VA 0x40001000 (remapped C page)
    MOV R11, 0              ; high half of the 64-bit VA
    IADD R10, R10, R2
    STG [R10], R6           ; C[i], translated
    EXIT
