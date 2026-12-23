; scaleout_uniform128.s -- A3.4c 128-entry dedicated uniform-file corpus.
; Launch block 32. Exercises UR126/UR127, v2-L UNIFORM ops, class-4 UADD
; and one UEXP record. Output 0x2000 = 0x12345698; export record
; (warp=0, tag=0x1234, value=0x1234569d).
    .isa v2
    .text
    .kernel scaleout_uniform128
    MOV.U UR1, 0x20
    .align 16
    UMOV.S32 UR126, 0x12345678
    .align 16
    UADD.S32 UR127, UR126, UR1
    .align 16
    UCOPY.S32 UR1, UR127
    MOV R4, UR1
    UADD UR10, UR1, 5
    UEXP UR10, 0x1234
    MOV R20, 0x2000
    MOV R21, 0
    STG [R20], R4
    EXIT
