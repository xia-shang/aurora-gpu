# G4.2g bounded memory-controller unit bench

`MemControllerGen` elaborates the opt-in bounded external memory controller
(`hw/src/main/scala/aurora/MemController.scala`) on its own.
`memctl_tb.cpp` drives its 64-byte-line `AuroraMemPort` upstream and models a
flat backing store with a one-cycle external response.

The directed phases check:

* deterministic row-hit (2-cycle) and row-miss (6-cycle) service timing with
  per-bank open-row tracking (`0x19b0` capability/control/counter contract);
* strobed writes, 32-bit and 64-bit atomic RMWs, response id and sector-mask
  sideband preservation;
* priority arbitration (atomic > read > write), open-row preference and
  same-line ordering under priority reordering;
* bounded 4-entry queue occupancy (`maxQueue=4`), queue cycles and same-bank
  conflict evidence;
* periodic refresh active duration, open-row invalidation, forced-refresh
  deferral behind an active access and bounded refresh-busy time;
* aging promotion after the 8-cycle wait threshold;
* transparent bypass when the controller is disabled, re-enable and
  counter-clear semantics;
* a 48-round seeded random read/write/atomic differential against a sequential
  reference model over 48 lines across all four banks/rows/columns, with aging
  and refresh toggled per round.

The default seeded run prints a `memctl-tb summary` line used in
`docs/06-verification.md`; pass `--seed N` for a different random corpus.

## S5.1 multi-outstanding bank-aware extension

`tests/memctl/run.sh --multi` elaborates `MemControllerMultiGen`
(`build/rtl-memctl-multi/MemControllerMulti.sv`) and runs
`memctl_multi_tb.cpp`: four-bank open-row burst with peak outstanding > 1,
row-hit/miss timing and id restoration, priority/row-hit reorder, 8-entry
table backpressure, refresh drain/deferral/active window, disabled bypass,
counter evidence (`peakOutstanding`, `fairnessPicks`, `reorderedGrants`,
`bankReadyWait`) and a seeded random read/write/atomic differential. The
independent cycle model (`memctl_multi_model.py`) calibrates the RTL directed
JSON summary. The default single-outstanding bench remains unchanged.
