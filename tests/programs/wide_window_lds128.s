; wide_window_lds128.s -- 128-bit load destination window overflows the RF.
;
; R30..R33 is out of range, so both the emulator and the RTL raise
; ILLEGAL_INSTRUCTION (ISA fault code 1) at decode.
    .text
    .kernel wide_window_lds128

    MOV R4, 0
    LDS.128 R30, [R4]
    EXIT
