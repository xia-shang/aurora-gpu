; wide_window_stg128.s -- 128-bit store source window overflows the RF.
;
; R30..R33 is out of range, so both the emulator and the RTL raise
; ILLEGAL_INSTRUCTION (ISA fault code 1) at decode.
    .text
    .kernel wide_window_stg128

    MOV R10, 0x2000
    MOV R11, 0
    STG.128 [R10], R30
    EXIT
