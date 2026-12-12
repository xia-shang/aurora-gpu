; vecadd_mmu64.s -- 64-element vecadd for the G4.4c two-warp MMU stage.
;
; Runs with block (64,1,1), so both physical warps (tid.x 0..31 and 32..63)
; fetch, translate and access memory. The buffers are disjoint from the
; 32-element vecadd_mmu fixtures so the SoC testbench's final checks of those
; buffers stay valid:
;   - A (64 words) VA 0x4000_4000 -> PA 0x0001_5000 (remapped leaf l0[4])
;   - B (64 words) identity  VA 0x0001_5800 (1 GiB leaf)
;   - C (64 words) VA 0x4000_5000 -> PA 0x0001_6000 (remapped leaf l0[5])
; The firmware copies this kernel to PA 0x40000 and launches it through the
; remapped fetch window VA 0x4000_3000, so both warps also exercise I-fetch
; translation and contend for the shared LSU/fetch MMU arbiter.
    .text
    .kernel vecadd_mmu64

    S2R R1, %tid.x
    SHL R2, R1, 2           ; byte offset 4*i

    MOV R4, 1
    SHL R4, R4, 30          ; R4 = 0x40000000
    IADD R4, R4, 0x4000     ; VA 0x40004000 (remapped A page)
    MOV R5, 0               ; high half of the 64-bit VA
    IADD R4, R4, R2
    LDG R6, [R4]            ; A[i], translated

    MOV R8, 0x15800         ; B page, identity-mapped
    MOV R9, 0
    IADD R8, R8, R2
    LDG R7, [R8]            ; B[i]

    IADD R6, R6, R7

    MOV R10, 1
    SHL R10, R10, 30        ; R10 = 0x40000000
    IADD R10, R10, 0x5000   ; VA 0x40005000 (remapped C page)
    MOV R11, 0              ; high half of the 64-bit VA
    IADD R10, R10, R2
    STG [R10], R6           ; C[i], translated
    EXIT
