; tex_cube_fetch.s -- raw AISA differential for bounded cube/cube-array
; integer texel fetch (OpImageFetch lowering through class-5 TLD selector 4).
;
; Operand block ra = R8: R8=u, R9=v, R10=selector (4 = texel fetch; 0..3 is the
; cube gather tap selector), R11=descriptor constant-bank offset (ra+3),
; R14=flattened face/layer selector (ra+6), R23=optional signed i32 Lod named
; by patched imm18 bit 5.  Destination rd = R16..R19.
; Inputs:
;   0x1100  32 x {u,v} S32
;   0x1200  32 x flattened face/layer selector S32
;   0x1300  32 x Lod S32
;   0x1400  32 x TLD selector S32
;   0x1500  cube/cube-array image data (layer-major packed mip ladder)
; Output:
;   0x3000  32 x RGBA (F32 bits or raw integer words)

    .text
    .kernel tex_cube_fetch
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per (u,v) pair
    SHL R21, R1, 2           ; 4 bytes per scalar
    SHL R20, R1, 4           ; 16 bytes per output record

    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]            ; u (ra+0)
    IADD R28, R28, 4
    LDG R9, [R28]            ; v (ra+1)

    MOV R28, 0x1200
    MOV R29, 0
    IADD R28, R28, R21
    LDG R14, [R28]           ; flattened layer (ra+6)

    MOV R28, 0x1300
    MOV R29, 0
    IADD R28, R28, R21
    LDG R23, [R28]           ; signed i32 Lod

    MOV R28, 0x1400
    MOV R29, 0
    IADD R28, R28, R21
    LDG R10, [R28]           ; TLD selector (ra+2)

    MOV R11, 0x900           ; descriptor offset (rb = ra+3)
    TLD R16, R8, R11

    MOV R28, 0x3000
    MOV R29, 0
    IADD R28, R28, R20
    STG [R28], R16
    IADD R28, R28, 4
    STG [R28], R17
    IADD R28, R28, 4
    STG [R28], R18
    IADD R28, R28, 4
    STG [R28], R19
    EXIT
