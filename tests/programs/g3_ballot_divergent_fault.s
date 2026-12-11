; g3_ballot_divergent_fault.s -- BALLOT.SYNC convergence guard.
;
; The odd-lane path reaches BALLOT.SYNC while even lanes are parked as a
; pending continuation in the open region, so the warp is split.  The
; reference requires convergent execution and reports ILLEGAL_INSTRUCTION
; (code 1), unlike MATCH.ANY/REDUX which are legal on a diverged warp.

    .text
    .kernel g3_ballot_divergent_fault

    S2R R1, %laneid
    AND R2, R1, 1
    SETP.EQ P0, R2, 0
    BSSY join
    @P0 BRA even
    BALLOT.SYNC R3, P0
    BRA join
even:
    NOP
join:
    BSYNC
    EXIT
