; gfx_msaa_mrt_fs.s -- fragment shader for the G6.12 raw MRT MSAA demo.
; Each thread handles one 128-byte 4x/8x fragment record at 0x10000. The
; fragment count is at 0x800. The vertex colour (fragment word 4, byte offset
; 16) is transformed into four distinct per-target source words at words 6, 9,
; 10 and 11 (byte offsets 24, 36, 40 and 44) so the batched ROP job can apply
; each target's own blend/mask and resolve to its own 1x image.
    .text
    S2R R1, %ctaid.x
    S2R R2, %tid.x
    SHL R3, R1, 5
    IADD R3, R3, R2        ; fragment index
    MOV R4, 0x800
    MOV R5, 0
    LDG R6, [R4+0]         ; fragment count
    SETP.LT P0, R3, R6
    SHL R7, R3, 7          ; idx * 128 (4x/8x record stride)
    MOV R8, 0x10000
    MOV R9, 0
    IADD R8, R8, R7
    @P0 LDG R10, [R8+16]   ; vertex colour RGBA8 word 4
    MOV R11, R10
    XOR R11, R11, 0x00FF00
    SHL R12, R10, 1
    XOR R13, R10, 0x010101
    @P0 STG [R8+24], R10   ; target 0 word 6
    @P0 STG [R8+36], R11   ; target 1 word 9
    @P0 STG [R8+40], R12   ; target 2 word 10
    @P0 STG [R8+44], R13   ; target 3 word 11
    EXIT
