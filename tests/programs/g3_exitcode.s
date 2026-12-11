; g3_exitcode.s -- G3.3b per-lane EXIT code / S2R %exitcode microbenchmark.
;
; Lanes 0..15 EXIT with distinct codes (lane + 1); lanes 16..31 stay active,
; read their own %exitcode and %laneid, and store both.  The reference model
; defines %exitcode as 0 for a lane that is still running (an exited lane never
; executes again), so the stored code words are all zero and the emulator's
; per-lane exit_codes map is the authoritative record of the 16 codes.
;
;   0x2000 + 4*lane: S2R %exitcode (0 for the running lanes)
;   0x2080 + 4*lane: %laneid

    .text
    .kernel g3_exitcode

    S2R R1, %laneid
    IADD R2, R1, 1              ; per-lane code = lane + 1
    SETP.LT P0, R1, 16
    @P0 EXIT R2

    S2R R3, %exitcode
    SHL R5, R1, 2
    MOV R10, 0x2000
    IADD R10, R10, R5
    STG [R10], R3
    STG [R10+0x80], R1

    EXIT
