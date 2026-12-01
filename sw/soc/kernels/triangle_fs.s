; triangle_fs.s -- SoC fragment shader for the hardware rasterizer demo.
; Fragment records at 0x20000, count at 0x12000. Each thread handles one
; 64-byte fragment record and writes the shaded RGBA8 color to record word 6
; (byte offset 24). The ROP applies the depth test/blend and writes the final
; 128x128 color buffer; the shader never touches the framebuffer.
    .text
    .kernel triangle_fs

    S2R R1, %ctaid.x
    S2R R2, %tid.x
    SHL R3, R1, 5
    IADD R3, R3, R2        ; fragment index
    MOV R4, 0x12000
    MOV R5, 0
    LDG R6, [R4+0]         ; fragment count
    SETP.LT P0, R3, R6
    SHL R7, R3, 6          ; idx * 64
    MOV R8, 2
    SHL R8, R8, 16         ; 0x20000 fragment buffer
    MOV R9, 0
    IADD R8, R8, R7
    @P0 LDG R10, [R8+0]    ; x
    @P0 LDG R11, [R8+4]    ; y
    @P0 LDG R12, [R8+16]   ; color
    SHL R13, R10, 1
    AND R13, R13, 255
    SHL R14, R11, 1
    AND R14, R14, 255
    SHL R14, R14, 8
    OR R13, R13, R14
    AND R15, R12, 255
    SHL R15, R15, 16
    OR R13, R13, R15
    MOV R16, 255
    SHL R16, R16, 24
    OR R13, R13, R16
    @P0 STG [R8+24], R13   ; fragment record word 6 = shaded color
    EXIT
