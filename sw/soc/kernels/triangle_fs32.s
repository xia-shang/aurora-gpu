; triangle_fs32.s -- small 32x32 fragment shader for the SoC triangle test.
; Fragment records at 0x20000, count at 0x12000, framebuffer at 0x200000
; (32x32 BGRA8). The only difference from triangle_fs.s is the row stride.
    .text
    .kernel triangle_fs32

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
    IMUL R17, R11, 32      ; 32-pixel row stride
    IADD R17, R17, R10
    SHL R17, R17, 2
    MOV R18, 0x20
    SHL R18, R18, 16
    MOV R19, 0
    IADD R18, R18, R17
    @P0 STG [R18+0], R13
    EXIT
