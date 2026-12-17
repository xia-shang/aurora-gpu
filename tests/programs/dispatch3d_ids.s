; dispatch3d_ids.s -- 3-D dispatch ID kernel for CP/ring differential.
;
; Kernel A (entry 0) writes packed 2-D/3-D IDs to 0x2000; kernel B
; (entry 0x200) writes the same formula to 0x2400. Every invocation writes
; one word at its x-fastest linear global invocation index:
;   word = cta_x | cta_y<<4 | cta_z<<8 | tid_x<<12 | tid_y<<16 |
;          tid_z<<20 | nctaid_x<<24
; (test dimensions stay below the packed nibble/byte widths).
    .text
    .kernel dispatch3d_ids
kernel_a:
    S2R R1, %tid.x
    S2R R2, %tid.y
    S2R R3, %tid.z
    S2R R4, %ctaid.x
    S2R R5, %ctaid.y
    S2R R6, %ctaid.z
    S2R R7, %ntid.x
    S2R R8, %ntid.y
    S2R R9, %ntid.z
    S2R R10, %nctaid.x
    S2R R11, %nctaid.y
    S2R R12, %nctaid.z
    IMAD R13, R4, R7, R1
    IMAD R14, R5, R8, R2
    IMAD R15, R6, R9, R3
    IMUL R16, R10, R7
    IMUL R17, R11, R8
    IMAD R18, R15, R17, R14
    IMAD R19, R18, R16, R13
    SHL R19, R19, 2
    MOV R20, 0x2000
    MOV R21, 0
    IADD R20, R20, R19
    SHL R22, R5, 4
    IADD R22, R22, R4
    SHL R23, R6, 8
    IADD R22, R22, R23
    SHL R23, R1, 12
    IADD R22, R22, R23
    SHL R23, R2, 16
    IADD R22, R22, R23
    SHL R23, R3, 20
    IADD R22, R22, R23
    SHL R23, R10, 24
    IADD R22, R22, R23
    STG [R20], R22
    EXIT

    .org 0x200
kernel_b:
    S2R R1, %tid.x
    S2R R2, %tid.y
    S2R R3, %tid.z
    S2R R4, %ctaid.x
    S2R R5, %ctaid.y
    S2R R6, %ctaid.z
    S2R R7, %ntid.x
    S2R R8, %ntid.y
    S2R R9, %ntid.z
    S2R R10, %nctaid.x
    S2R R11, %nctaid.y
    S2R R12, %nctaid.z
    IMAD R13, R4, R7, R1
    IMAD R14, R5, R8, R2
    IMAD R15, R6, R9, R3
    IMUL R16, R10, R7
    IMUL R17, R11, R8
    IMAD R18, R15, R17, R14
    IMAD R19, R18, R16, R13
    SHL R19, R19, 2
    MOV R20, 0x2400
    MOV R21, 0
    IADD R20, R20, R19
    SHL R22, R5, 4
    IADD R22, R22, R4
    SHL R23, R6, 8
    IADD R22, R22, R23
    SHL R23, R1, 12
    IADD R22, R22, R23
    SHL R23, R2, 16
    IADD R22, R22, R23
    SHL R23, R3, 20
    IADD R22, R22, R23
    SHL R23, R10, 24
    IADD R22, R22, R23
    STG [R20], R22
    EXIT
