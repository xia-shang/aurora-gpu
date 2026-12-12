; g43_fence_litmus_mp.s -- G4.3 RTL MP litmus with a GPU-scope fence.
;
; The G1.4 checked-in `litmus_mp_fence.s` uses class-7 RELAXED scoped accesses
; (not decoded by this RTL slice). This is the same MP shape with v1 stores and
; loads so it runs on the existing CU; the fence carries the ordering.
;
;   P: x=1; MEMBAR.ACQ_REL.GPU; flag=1
;   Q: r1=flag; MEMBAR.ACQ_REL.GPU; r2=x
; The forbidden weak outcome is r1=1, r2=0.

    .text
    .kernel g43_fence_litmus_mp

    S2R R9, %warpid
    SETP.EQ P0, R9, 0
    @P0 BRA role_p
    SETP.EQ P0, R9, 1
    @P0 BRA role_q
    EXIT

role_p:
    MOV R10, 0x1000
    MOV R11, 0
    MOV R2, 1
    STG [R10], R2
    MEMBAR.ACQ_REL.GPU
    MOV R12, 0x1004
    MOV R13, 0
    STG [R12], R2
    EXIT

role_q:
    MOV R10, 0x1004
    MOV R11, 0
    LDG R5, [R10]
    MEMBAR.ACQ_REL.GPU
    MOV R12, 0x1000
    MOV R13, 0
    LDG R6, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14], R5
    STG [R14+4], R6
    EXIT
