; isa_misc.s -- gem5 arch-gate instruction vector for AISA MISC/warp ops.
;
; One warp (block 32) writes one word per lane into a series of 0x100-byte
; windows at 0x2000.  Expected values come from the reference emulator.
    .text
    .kernel isa_misc

    S2R R1, %laneid
    SHL R2, R1, 2

    MOV R10, 0x2000
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R1           ; 0x2000: lane id

    S2R R3, %tid.x
    MOV R10, 0x2100
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R3           ; 0x2100: tid.x

    S2R R4, %warpgid
    MOV R10, 0x2200
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R4           ; 0x2200: warp id

    S2R R5, %ntid.x
    MOV R10, 0x2300
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R5           ; 0x2300: blockDim.x

    S2R R6, %nctaid.x
    MOV R10, 0x2400
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R6           ; 0x2400: gridDim.x

    S2R R7, %ctaid.x
    MOV R10, 0x2500
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R7           ; 0x2500: ctaid.x

    S2R R8, %lanemask
    MOV R10, 0x2600
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R8           ; 0x2600: active mask

    SHFL.XOR R9, R1, 1
    MOV R10, 0x2700
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R9           ; 0x2700: laneid ^ 1

    VOTE.BALLOT R12, P4
    MOV R10, 0x2800
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R12          ; 0x2800: ballot of all-true P4

    P2R R13, P4
    MOV R10, 0x2900
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R13          ; 0x2900: P4 as 0/1

    SETP.LT P0, R1, 16
    MOV R14, 0x11
    @P0 MOV R14, 0x22
    MOV R10, 0x2a00
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R14          ; 0x2a00: predicated select

    PRMT R15, R1, R1, R0
    MOV R10, 0x2b00
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R15          ; 0x2b00: byte permute

    MOV.U UR1, 0x1234
    MOV.U UR2, UR1
    IADD R16, UR2, R0
    MOV R10, 0x2c00
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R16          ; 0x2c00: uniform register round-trip

    S2R.64 R18, %clock_lo
    MOV R10, 0x2d00
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R18
    IADD R10, R10, 4
    STG [R10], R19          ; 0x2d00: 64-bit clock

    CS2R R20, %zero
    MOV R10, 0x2e00
    MOV R11, 0
    IADD R10, R10, R2
    STG [R10], R20          ; 0x2e00: CS2R zero

    EXIT
