; g3_dual_mem.s -- G3.4 two-warp / two-outstanding-load microbenchmark.
;
; Launch: grid (1,1,1), block (64,1,1) -> two resident warps on the CU.
; Each thread issues two global loads from two independent arrays, adds them,
; and stores the result. With two LSU slots the second warp's first load is
; admitted while the first warp's load is still in the L1D request queue, so
; the scoreboard records at least two outstanding warps. The system runner also
; checks the result against the emulator and compares cycles/stalls with the
; single-slot A/B build.
;
;   A at 0x1000: 64 x int32, A[i] = i
;   B at 0x1400: 64 x int32, B[i] = 1000 + i
;   C at 0x2000: 64 x int32, C[i] = A[i] + B[i] = 1000 + 2*i

    .text
    .kernel g3_dual_mem

    S2R R1, %tid.x
    SHL R2, R1, 2

    MOV R4, 0x1000
    MOV R5, 0
    IADD R4, R4, R2
    LDG R6, [R4]            ; first load

    MOV R8, 0x1400
    MOV R9, 0
    IADD R8, R8, R2
    LDG R10, [R8]           ; second load

    IADD R6, R6, R10

    MOV R12, 0x2000
    MOV R13, 0
    IADD R12, R12, R2
    STG [R12], R6
    EXIT

    .data
    .org 0x1000
A:
    .word 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
    .word 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
    .word 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47
    .word 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63

    .org 0x1400
B:
    .word 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007
    .word 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015
    .word 1016, 1017, 1018, 1019, 1020, 1021, 1022, 1023
    .word 1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031
    .word 1032, 1033, 1034, 1035, 1036, 1037, 1038, 1039
    .word 1040, 1041, 1042, 1043, 1044, 1045, 1046, 1047
    .word 1048, 1049, 1050, 1051, 1052, 1053, 1054, 1055
    .word 1056, 1057, 1058, 1059, 1060, 1061, 1062, 1063
