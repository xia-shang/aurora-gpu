; gfx_msaa_fs.s -- fragment shader for the G6.5 raw MSAA ROP demo.
; Each thread handles one 128-byte 4x/8x fragment record at 0x10000. The
; fragment count is at 0x800. This shader is deliberately flat: it copies the
; analysing vertex colour (fragment word 4, byte offset 16) into the shaded
; colour slot (word 6, byte offset 24) so the ROP can perform the per-sample
; depth/colour writes without a real SPIR-V pipeline.
    .text
    S2R R1, %ctaid.x
    S2R R2, %tid.x
    SHL R3, R1, 5
    IADD R3, R3, R2        ; fragment index
    MOV R4, 0x800
    MOV R5, 0
    LDG R6, [R4+0]         ; fragment count
    SETP.LT P0, R3, R6
    SHL R7, R3, 7          ; idx * 128 (4x record stride)
    MOV R8, 0x10000
    MOV R9, 0
    IADD R8, R8, R7
    @P0 LDG R10, [R8+16]   ; vertex colour RGBA8
    @P0 STG [R8+24], R10   ; shaded colour word 6
    EXIT
