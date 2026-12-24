; scaleout_gpr128.s -- A3.4c 128-GPR/wave64 v2-L high-register/vector corpus.
; Launch block 1 (one active lane). Exercises R64..R67, R124..R127 and the
; V16/V28/V31 vector groups (V28..V31 alias R112..R127 at 128 GPRs).
    .isa v2
    .text
    .kernel scaleout_gpr128
    S2R R1, %laneid
    .align 16
    MOV.S32 R64, 0x1111
    .align 16
    MOV.S32 R65, 0x2222
    .align 16
    MOV.S32 R66, 0x3333
    .align 16
    MOV.S32 R67, 0x4444
    .align 16
    MOV.S32 R124, 0x5555
    .align 16
    MOV.S32 R125, 0x6666
    .align 16
    MOV.S32 R126, 0x7777
    .align 16
    MOV.S32 R127, 0x8888
    .align 16
    VADD.S32x4 V28, V16, V31
    MOV R20, 0x100
    MOV R21, 0
    .align 16
    VST.128 [R20], V28
    .align 16
    VLD.128 V4, [R20]
    MOV R22, 0x200
    MOV R23, 0
    .align 16
    VST.128 [R22], V4
    EXIT
