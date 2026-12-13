; g43_fence_litmus_sb.s -- G4.3 RTL SB litmus with a GPU-scope fence.
;
;   P: x=1; MEMBAR.ACQ_REL.GPU; r1=y
;   Q: y=1; MEMBAR.ACQ_REL.GPU; r2=x
; The forbidden weak outcome is r1=0, r2=0 (store buffering).

    .text
    .kernel g43_fence_litmus_sb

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
    LDG R5, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14], R5
    EXIT

role_q:
    MOV R10, 0x1004
    MOV R11, 0
    MOV R2, 1
    STG [R10], R2
    MEMBAR.ACQ_REL.GPU
    MOV R12, 0x1000
    MOV R13, 0
    LDG R6, [R12]
    MOV R14, 0x2000
    MOV R15, 0
    STG [R14+4], R6
    EXIT
