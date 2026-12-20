; scalar_uniform_export.s -- A3.2 opt-in scalar/uniform datapath and export
; bus corpus. Exercises all eight scalar uniform ALU opcodes (register and
; immediate sources, wrapping arithmetic, logical/arithmetic shifts, UR0
; hardwired zero), stores the four results at 0x2000..0x200f and exports four
; tagged uniform words in order. Launch grid (1,1,1), block (32,1,1).
    .isa v2
    .text
    .kernel scalar_uniform_export
    MOV.U UR1, 0x100
    MOV.U UR2, 7
    UADD UR3, UR1, UR2          ; 0x107
    USUB UR4, UR3, 0x10         ; 0x0f7
    UAND UR5, UR4, 0xff         ; 0x0f7
    UOR  UR6, UR5, 0x100        ; 0x1f7
    UXOR UR7, UR6, 0x0f         ; 0x1f8
    USHL UR8, UR7, 4            ; 0x1f80
    USHR UR9, UR8, 3            ; 0x03f0
    USAR UR10, UR9, 2           ; 0x00fc
    UADD UR11, UR0, 0x55        ; UR0 is hardwired zero -> 0x0055
    MOV R16, UR8
    MOV R17, UR9
    MOV R18, UR10
    MOV R19, UR11
    MOV R20, 0x2000
    MOV R21, 0
    STG.U64 [R20], R16          ; 0x2000 = UR8, 0x2004 = UR9
    STG.U64 [R20+8], R18        ; 0x2008 = UR10, 0x200c = UR11
    UEXP UR8, 0x1001
    UEXP UR9, 0x1002
    UEXP UR10, 0x1003
    UEXP UR11, 0x1004
    EXIT
