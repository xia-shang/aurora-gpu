; tex_cube_tld.s -- raw AISA negative case: a cube descriptor used by TLD must
; fault with descriptor code 1 before any texel access.
    .text
    .kernel tex_cube_tld
    S2R R1, %tid.x
    MOV R3, 0x900
    MOV R4, 0
    MOV R5, 0
    TLD R12, R4, R3
    EXIT

    .data
    .org 0x1100
tex_cube_tld_data:
    .word 0, 0, 0, 0
