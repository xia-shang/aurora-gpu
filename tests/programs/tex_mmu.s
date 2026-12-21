; tex_mmu.s -- raw AISA differential for the G6.6q.4b opt-in
; MMU-translated texture-address path.
;
; Launch: grid (1,1,1), block (32,1,1), const base 0x700 (script `L`).
; The runner supplies descriptor bytes at 0x1000 (48-byte record + 16-byte
; paging extension at 0x1030), per-lane inputs at 0x1100/0x1200/0x1300 and
; mapped physical texture pages.  Every lane executes one TEX, one TXL and one
; TLD and stores the four result words per instruction at 0x2000, 0x2200 and
; 0x2400 (0x600-byte dump).

    .text
    .kernel tex_mmu
    S2R R1, %tid.x
    SHL R2, R1, 3
    MOV R4, 0x1100
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]             ; u bits
    IADD R4, R4, 4
    LDG R7, [R4]             ; v bits
    MOV R4, 0x1300
    MOV R5, 0
    IADD R4, R4, R2
    LDG R8, [R4]             ; explicit LOD bits (ra+2 for TXL)
    MOV R4, 0x1200
    MOV R5, 0
    IADD R4, R4, R2
    LDG R20, [R4]            ; TLD x
    IADD R4, R4, 4
    LDG R21, [R4]            ; TLD y
    MOV R3, 0x900            ; descriptor offset in the constant bank
    TEX R16, R6, R3          ; R16..R19
    TXL R12, R6, R3          ; R12..R15
    TLD R24, R20, R3         ; R24..R27

    SHL R22, R1, 4
    MOV R4, 0x2000
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R16
    IADD R4, R4, 4
    STG [R4], R17
    IADD R4, R4, 4
    STG [R4], R18
    IADD R4, R4, 4
    STG [R4], R19

    MOV R4, 0x2200
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R12
    IADD R4, R4, 4
    STG [R4], R13
    IADD R4, R4, 4
    STG [R4], R14
    IADD R4, R4, 4
    STG [R4], R15

    MOV R4, 0x2400
    MOV R5, 0
    IADD R4, R4, R22
    STG [R4], R24
    IADD R4, R4, 4
    STG [R4], R25
    IADD R4, R4, 4
    STG [R4], R26
    IADD R4, R4, 4
    STG [R4], R27
    EXIT

    .data
    .org 0x1400
