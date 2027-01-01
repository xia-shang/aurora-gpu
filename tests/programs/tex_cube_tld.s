; tex_cube_tld.s -- raw AISA differential for the bounded cube TLD gather
; tap encoding (class-5 TLD on a cube/cube-array descriptor).
;
; Operand block ra = R8: R8=x direction, R9=y direction, R10=tap selector
; 0..3 in ra+2, R11=descriptor constant-bank offset in ra+3, R14=z direction
; in ra+6, R15=signed i32 cube-array index in ra+7.  Destination rd = R16..R19.
; Inputs:
;   0x1100  32 x {x,y} F32 direction
;   0x1200  32 x z F32
;   0x1300  32 x cube-array index i32 (ignored for a single cube)
;   0x1400  32 x tap selector i32 (0=R, 1=G, 2=B, 3=A)
; Output:
;   0x2000  32 x RGBA F32 bits (or raw D32 depth, 0, 0, 1.0 for a compare
;           D32_SFLOAT descriptor)

    .text
    .kernel tex_cube_tld
    S2R R1, %tid.x
    SHL R2, R1, 3            ; 8 bytes per direction pair
    SHL R20, R1, 4           ; 16 bytes per output record
    SHL R21, R1, 2           ; 4 bytes per scalar
    MOV R11, 0x900           ; descriptor offset (rb = ra+3)

    MOV R28, 0x1100
    MOV R29, 0
    IADD R28, R28, R2
    LDG R8, [R28]            ; x (ra+0)
    IADD R28, R28, 4
    LDG R9, [R28]            ; y (ra+1)

    MOV R28, 0x1200
    MOV R29, 0
    IADD R28, R28, R21
    LDG R14, [R28]           ; z (ra+6)

    MOV R28, 0x1300
    MOV R29, 0
    IADD R28, R28, R21
    LDG R15, [R28]           ; cube index i32 (ra+7)

    MOV R28, 0x1400
    MOV R29, 0
    IADD R28, R28, R21
    LDG R10, [R28]           ; tap selector (ra+2)

    TLD R16, R8, R11
    MOV R28, 0x2000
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

    .data
    .org 0x1100
tex_cube_tld_data:
    .word 0, 0, 0, 0
