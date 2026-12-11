; g3_subgroup_fault.s -- negative vector for the v2 subgroup ops.
;
; The first word is a raw REDUX encoding with selector 6 (imm18[2:0] = 6).
; The reference defines selectors 0..5 only, so both models must report
; ILLEGAL_INSTRUCTION (code 1).
;
;   4 22 REDUX.ADD UR2, R1 with imm18 = 6

    .text
    .kernel g3_subgroup_fault

    .dword 0x4581102000000600
    EXIT
