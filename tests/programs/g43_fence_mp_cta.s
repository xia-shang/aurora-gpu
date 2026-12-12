; g43_fence_mp_cta.s -- G4.3 first real RTL fence increment (CTA scope).
;
; Launch: grid (1,1,1), block (64,1,1) -> two resident warps on the CU.
; Warp 0 publishes x and a global atomic counter, then a GPU-scope fence, then
; the flag. Warp 1 spins on the flag, acquires with a CTA-scope fence, and
; reads x and the counter. A correct CTA fence makes the flag observation
; imply both prior writes are visible; the forbidden MP-style outcome is
; flag=1 with x=0.
;
;   0x1000 x       u32 = 1 after the store
;   0x1004 flag    u32 = 1 after release
;   0x1040 counter u32 = 1 (writer ATOM.ADD) + 10 (reader lane 0) = 11
;   0x2000 r_x     u32 = 1                 (reader's load after acquire)
;   0x2004 r_cnt   u32 = 1                 (prior atomic visible)
;   0x2008 r_cnt2  u32 = 11                (reader's own atomic visible)
;   0x200c r_flag  u32 = 1                 (the acquired flag value)

    .text
    .kernel g43_fence_mp_cta

    S2R R9, %warpid
    SETP.EQ P0, R9, 0
    @P0 BRA role_p

; ---- warp 1: consumer ------------------------------------------------------
    S2R R6, %laneid
    MOV R7, 0
    SETP.EQ P1, R6, 0          ; only lane 0 contributes the +10 RMW
    MOV R10, 0x1004
    MOV R11, 0
spin:
    LDG R5, [R10]              ; poll the flag
    SETP.NE P0, R5, 0
    @P0 BRA ready
    BRA spin
ready:
    MEMBAR.ACQ_REL.CTA         ; acquire: all prior CTA writes visible
    MOV R12, 0x1000
    MOV R13, 0
    LDG R6, [R12]              ; r_x
    MOV R14, 0x1040
    MOV R15, 0
    LDG R7, [R14]              ; r_cnt
    MOV R3, 10
    @P1 ATOM.ADD R4, [R14], R3 ; counter += 10 (ACQ_REL.GPU)
    MEMBAR.ACQ_REL.CTA
    LDG R8, [R14]              ; r_cnt2
    MOV R20, 0x2000
    MOV R21, 0
    STG [R20], R6
    STG [R20+4], R7
    STG [R20+8], R8
    STG [R20+12], R5
    EXIT

; ---- warp 0: producer ------------------------------------------------------
role_p:
    S2R R6, %laneid
    MOV R7, 0
    SETP.EQ P1, R6, 0          ; only lane 0 contributes the +1 RMW
    MOV R10, 0x1000
    MOV R11, 0
    MOV R2, 1
    LDG R3, [R10]              ; allocate the x line before dirtying it
    STG [R10], R2              ; x = 1
    MOV R12, 0x1040
    MOV R13, 0
    MOV R3, 1
    @P1 ATOM.ADD R4, [R12], R3 ; counter += 1
    MEMBAR.ACQ_REL.CTA         ; make x and counter visible before flag
    MOV R14, 0x1004
    MOV R15, 0
    STG [R14], R2              ; flag = 1
    EXIT
