; coalesce_mixed.s -- mixed line groups of eight lanes.
;
; Launch: grid (1,1,1), block (32,1,1).
; Lane l loads A[(l & 7) + (l >> 3) * 16] from 0x1000 (four partially filled
; 64-byte lines, eight lanes each), XORs 0x5a5 and stores the result to a
; contiguous 128-byte block at 0x2000.
;
; The load path forms four groups (one per source line) while the store path
; forms two groups (one per destination line): both group sizes and both
; partial-line shapes are covered.

    .text
    .kernel coalesce_mixed

    S2R R1, %tid.x          ; lane
    AND R2, R1, 7           ; lane within the line (0..7)
    SHL R2, R2, 2           ; 0, 4, ... 28
    SHR R3, R1, 3           ; source line (0..3)
    SHL R3, R3, 6           ; 0, 64, 128, 192
    IADD R2, R2, R3
    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]
    XOR R6, R6, 0x5a5
    MOV R10, 0x2000         ; contiguous destination
    MOV R11, 0
    SHL R2, R1, 2
    IADD R10, R10, R2
    STG [R10], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007
    .word 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015
    .word 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023
    .word 1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031
    .word 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039
    .word 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047
    .word 1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055
    .word 1056, 1057, 1058, 1059, 1060, 1061, 1062, 1063
