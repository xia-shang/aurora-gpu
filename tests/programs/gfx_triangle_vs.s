; gfx_triangle_vs.s -- Aurora vertex shader for the hardware rasterizer demo.
; Input: 3 vertex attribute records (x,y f32, color RGBA8, z f32) at the base
;        in constant word 6; one record per thread, 16-byte stride.
; Output: 3 packed 32-byte vertex records at the base in constant word 7.
; Constants: 0.5, -0.5, viewport scale, 65536.0, 16777215.0, 1.0,
;            attribute base (integer), packed-output base (integer).
; Launch: grid(1), block(3). Two triangles are drawn with two launches that
; pass different base constants, which keeps the packed triangle layout
; (128-byte stride, three records per triangle) intact.
    .text
    S2R R1, %vertexid
    SHL R2, R1, 4
    LDC R26, [24]          ; attribute-record base
    LDC R27, [28]          ; packed vertex-record base
    MOV R4, R26
    MOV R5, 0
    IADD R4, R4, R2
    LDG R10, [R4+0]
    LDG R11, [R4+4]
    LDG R12, [R4+8]
    LDG R13, [R4+12]
    LDC R20, [0]
    LDC R21, [4]
    LDC R22, [8]
    LDC R23, [12]
    LDC R24, [16]
    FMUL R14, R10, R20
    FADD R14, R14, R20
    FMUL R14, R14, R22
    FMUL R14, R14, R23
    F2I.S32 R14, R14
    FMUL R15, R11, R21
    FADD R15, R15, R20
    FMUL R15, R15, R22
    FMUL R15, R15, R23
    F2I.S32 R15, R15
    FMUL R16, R13, R24
    F2I.S32 R16, R16
    MOV R17, 0x10000
    MOV R4, R27
    MOV R5, 0
    SHL R7, R1, 5
    IADD R4, R4, R7
    STG [R4+0], R14
    STG [R4+4], R15
    STG [R4+8], R16
    STG [R4+12], R17
    STG [R4+16], R12
    EXIT
