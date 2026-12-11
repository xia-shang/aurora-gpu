; g3_divergence_fault.s -- G3.3 negative RTL vector.
;
; A data-dependent branch with no open BSSY region must fault with
; ILLEGAL_INSTRUCTION (code 1, docs/16 §4.1), not execute one path silently and
; not hang. The system runner checks STATUS.fault and the reported fault code.
;
; Launch: grid (1,1,1), block (32,1,1). No output is written.

    .text
    .kernel g3_divergence_fault

    S2R R1, %laneid
    AND R2, R1, 1
    SETP.EQ P0, R2, 0           ; even lanes take the branch, odd fall through
    @P0 BRA target               ; divergent branch without a BSSY region
    MOV R3, 1
target:
    EXIT
