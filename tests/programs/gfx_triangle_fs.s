; gfx_triangle_fs.s -- Aurora fragment shader for the ROP demo.
; Each thread handles one 64-byte fragment record at 0x10000, if idx < count.
; count is at 0x3000. The shaded RGBA8 color is written to fragment record
; word 6 (byte offset 24); the ROP applies the depth test and blending and
; writes the final color buffer.
;
; Constant word 0 selects the shading mode:
;   0 -> x/y gradient with the vertex color's low byte as blue (legacy demo)
;   1 -> flat vertex color from fragment word 4 (used by the depth/blend demo,
;        where each triangle carries its own RGBA8 including alpha)
    .text
    S2R R1, %ctaid.x
    S2R R2, %tid.x
    SHL R3, R1, 5
    IADD R3, R3, R2        ; fragment index
    MOV R4, 0x3000
    MOV R5, 0
    LDG R6, [R4+0]         ; fragment count
    SETP.LT P0, R3, R6
    SHL R7, R3, 6          ; idx * 64
    MOV R8, 0x10000
    MOV R9, 0
    IADD R8, R8, R7
    @P0 LDG R10, [R8+0]    ; x
    @P0 LDG R11, [R8+4]    ; y
    @P0 LDG R12, [R8+16]   ; vertex color RGBA8 (word 4)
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
    OR R13, R13, R16       ; gradient shaded color
    LDC R20, [0]           ; shade mode
    SETP.NE P1, R20, 0
    @P1 MOV R13, R12       ; flat: pass through the vertex RGBA8
    @P0 STG [R8+24], R13   ; fragment record word 6 = shaded color
    EXIT
