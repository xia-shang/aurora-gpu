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


## 64/128-GPR x 64-lane wave64 bench (A3.4b/A3.4c)

`run_wave.sh` elaborates `aurora.RfWaveCollectorUnit` and builds
`rf_wave_tb.cpp` with Verilator for the 64-GPR (`b2e2`, `b4e1`) and 128-GPR
(`g128b2e2`) x 64-lane profiles. It checks:

* per-lane physical storage and 6/7-bit register addressing across all 64
  lanes (`R0` hardwired zero, `R1..R63`/`R1..R127` read/write, `addr % banks`
  arbitration);
* high-register (`R32..R63`/`R32..R127`) collector reads, same-bank
  conflict/replay counts/cycles, uniform/R0 bypass and
  `highReads`/`highWrites` evidence;
* collector entry tags (warp, 6-bit lane), back-pressure and ready-output
  holding;
* 160 seeded randomized requests against an independent C++ reference model.

```sh
tests/rf/run_wave.sh
SKIP_RTL=1 tests/rf/run_wave.sh
AURORA_RF_BANKS=4 AURORA_OP_COLLECTOR_ENTRIES=1 tests/rf/run_wave.sh
AURORA_RF_GPRS=128 tests/rf/run_wave.sh
```

The independent Python model is `tests/rf/rfwave_model.py` (unit tests in
`tests/rf/test_rfwave.py`); the full-RTL differential is
`tests/run_rfwave_sim.py`, using `tests/rf/rfwave64.s` at block 64 and 128.
The documented opt-in build is
`AURORA_RF_GPRS=64 AURORA_RF_WAVE64=1 AURORA_RF_BANKS=2 AURORA_OP_COLLECTOR_ENTRIES=2 JOBS=2 scripts/build_sim.sh`.
