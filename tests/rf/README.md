# Banked register-file / operand-collector bench (G3.2/G3.1b)

`run.sh` elaborates `aurora.RfCollectorUnit` and builds `rf_tb.cpp` with
Verilator. The unit shares `RfBankReadScheduler` with `SIMTCore` and checks:

* directed vector-bank arbitration (`addr % banks`, one role per bank per
  cycle), same-bank conflict role/cycle counts, uniform-file and R0 bypass;
* collector capture of per-lane roles across banks, ready-output holding and
  back-pressure when all configured entries are occupied (default 2 banks,
  2 entries);
* 120 seeded randomized role/address/uniform patterns against an independent
  C++ reference model for captured values, reads, conflicts, conflict cycles
  and collection cycles.

```sh
tests/rf/run.sh
SKIP_RTL=1 tests/rf/run.sh
AURORA_RF_BANKS=4 AURORA_OP_COLLECTOR_ENTRIES=1 tests/rf/run.sh
```

The full-core opt-in differential is `tests/run_rf_sim.py`; the default
configuration has `rfBanks=1` and `operandCollectorEntries=0` and elaborates
no collector state.
