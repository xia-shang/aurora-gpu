; copy64_mmu.s -- SoC 64-bit global-memory kernel through Sv39 page tables.
;
; One thread per int64 element, grid (1,1,1), block (32,1,1).  Both buffers are
; reached through remapped 4 KiB pages so the LDG.64/STG.64 accesses exercise
; the MMU data path:
;   A2  VA 0x4000_5000 -> PA 0x0001_3000  (read)
;   D   VA 0x4000_6000 -> PA 0x0001_4000  (written)
; The kernel itself is fetched through the identity 1 GiB leaf at PA 0x4_3000
; (SOC_MMU copies it there before the launch).
    .text
    .kernel copy64_mmu

    S2R R1, %tid.x
    SHL R2, R1, 3           ; byte offset 8*i

    MOV R4, 1
    SHL R4, R4, 30          ; R4 = 0x40000000
    IADD R4, R4, 0x5000     ; VA 0x40005000 (remapped A2 page)
    MOV R5, 0
    IADD R4, R4, R2
    LDG.64 R6, [R4]         ; R6:R7 = A2[i]

    MOV R10, 1
    SHL R10, R10, 30
    IADD R10, R10, 0x6000   ; VA 0x40006000 (remapped D page)
    MOV R11, 0
    IADD R10, R10, R2
    STG.64 [R10], R6        ; D[i] = A2[i]
    EXIT
