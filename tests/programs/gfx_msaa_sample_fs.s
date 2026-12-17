; gfx_msaa_sample_fs.s -- raw G6.5 per-sample shading fragment shader.
; Each thread handles one 128-byte sample-shaded fragment record at 0x10000.
; The fragment count is at 0x800. The RTL rasterizer emits one record per
; covered sample: side-record word 25 (byte offset 164) is gl_SampleID and
; word 26 (168) is the full pixel coverage mask. The shaded colour for the
; sample is the flat vertex colour (word 4, offset 16) XOR
; (sample_id * 0x010101), so every sample receives a distinct byte pattern.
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
    @P0 LDG R10, [R8+16]   ; flat vertex colour RGBA8 (word 4)
    @P0 LDG R11, [R8+164]  ; sample id (side-record word 25)
    MOV R12, 0x010101
    IMUL R11, R11, R12
    XOR R13, R10, R11
    @P0 STG [R8+24], R13   ; shaded colour word 6
    EXIT
