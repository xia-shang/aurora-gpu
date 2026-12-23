; scaleout_uniform.s -- A3.4c dedicated scalar/uniform scheduler corpus.
; Launch block 32. Exercises the 64-entry uniform register file (UR62/UR63),
; v2-L UMOV/UADD/UCOPY uniform ops, a class-4 UADD, and one UEXP record.
; Output: 0x2000 = low word of UR63 copied to a GPR; export ring record
; (warp=0, tag=0x1234, value=0x1234569d).
    .isa v2
    .text
    .kernel scaleout_uniform
    MOV.U UR1, 0x20
    .align 16
    UMOV.S32 UR62, 0x12345678
    .align 16
    UADD.S32 UR63, UR62, UR1
    .align 16
    UCOPY.S32 UR1, UR63
    MOV R4, UR1
    UADD UR10, UR1, 5
    UEXP UR10, 0x1234
    MOV R20, 0x2000
    MOV R21, 0
    STG [R20], R4
    EXIT
