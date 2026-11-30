; triangle_vs.s -- placeholder AISA v1 vertex shader (3 vertices)
;
; Launch: grid (1,1,1), block (3,1,1); thread i shades vertex i.
; This is a deliberately simple, self-contained stand-in for the real vertex
; stage: it reads a float2 position and a float4 colour per vertex and writes a
; 32-byte clip-space vertex record {x,y,z,w, r,g,b,a} (all F32).
;
; Inputs (in the .data image, loaded at device address 0):
;   positions at 0x1000:  v0=(1,2) v1=(3,4) v2=(5,6)
;   colours   at 0x1100:  v0=red(1,0,0,1) v1=green(0,1,0,1) v2=blue(0,0,1,1)
;   constants at 0x1200:  0.0f, 1.0f
; Output:
;   records at 0x2000, 32 bytes each:
;     v0: (1,2,0,1, 1,0,0,1)
;     v1: (3,4,0,1, 0,1,0,1)
;     v2: (5,6,0,1, 0,0,1,1)
;
; z is set to 0 and w to 1 (no projection); clipping/rasterisation live in the
; fixed-function pipeline, not here.

    .text
    .kernel triangle_vs

    S2R R1, %tid.x          ; vertex index
    SHL R2, R1, 3           ; position byte offset = i*8
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R10, [R4+0]         ; x
    LDG R11, [R4+4]         ; y

    SHL R3, R1, 4           ; colour byte offset = i*16
    MOV R8, 0x1100
    MOV R9, 0
    IADD R8, R8, R3
    LDG R12, [R8+0]         ; r
    LDG R13, [R8+4]         ; g
    LDG R14, [R8+8]         ; b
    LDG R15, [R8+12]        ; a

    MOV R16, 0x1200
    MOV R17, 0
    LDG R18, [R16+0]        ; 0.0f
    LDG R19, [R16+4]        ; 1.0f

    SHL R20, R1, 5          ; output byte offset = i*32
    MOV R6, 0x2000
    MOV R7, 0
    IADD R6, R6, R20
    STG [R6+0], R10         ; x
    STG [R6+4], R11         ; y
    STG [R6+8], R18         ; z = 0
    STG [R6+12], R19        ; w = 1
    STG [R6+16], R12        ; r
    STG [R6+20], R13        ; g
    STG [R6+24], R14        ; b
    STG [R6+28], R15        ; a
    EXIT

    .data
    .org 0x1000
V:
    .word 0x3f800000, 0x40000000     ; (1,2)
    .word 0x40400000, 0x40800000     ; (3,4)
    .word 0x40a00000, 0x40c00000     ; (5,6)
    .org 0x1100
C:
    .word 0x3f800000, 0x00000000, 0x00000000, 0x3f800000   ; red
    .word 0x00000000, 0x3f800000, 0x00000000, 0x3f800000   ; green
    .word 0x00000000, 0x00000000, 0x3f800000, 0x3f800000   ; blue
    .org 0x1200
K:
    .word 0x00000000, 0x3f800000     ; 0.0f, 1.0f
