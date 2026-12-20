# L2 unit testbench (G4.2)

`L2Gen` elaborates the shared `L2` on its own (16 KiB, 4-way, 4 MSHRs) and
`l2_tb.cpp` drives it with a pipelined request stream. This is the only place
the MSHR paths are exercised: the integrated device stream is single
outstanding, so one request cannot overlap a fill at the top level.

The bench checks:

* four distinct tags coexisting in one 4-way set, and the warm pass hitting
  without external reads;
* two misses to one line merging into one MSHR fill (`mshrMerges` non-zero,
  exactly one external read);
* a hit serviced while a fill is outstanding and its response overtaking the
  miss (`hitUnderMiss` non-zero);
* a fifth miss waiting when all four MSHR entries are busy (`mshrFull`);
* write-hit merge, dirty writeback on `flush`, `invalidate`, coherent host
  writes through the G4.3 aperture, and an uncached atomic RMW;
* G4.2b: a sub-sector store dirties only one 32-byte sector and its flush
  writes 32 bytes with the clean sector untouched in memory;
* G4.2b: injected SECDED single-bit errors are corrected and logged, and a
  double-bit error is contained (zero-data response, dropped line, sticky
  fault, clean refill after the host clears the fault);
* G4.2b compression: an all-zero and an all-same-word line are represented by
  a per-sector tag/value, reconstruct correctly on read (the fully compressed
  hit also skips the data-array read), a partial write decompresses only the
  touched sector, a same-value store stays compressed and elides the array
  write, flush/atomic writeback expands a dirty compressed sector, and an
  injected fault aimed at a compressed sector is not decoded (no phantom
  correction or fault) while the decompressed sector still corrects.
* G4.2f ECC scrub-on-read (`--scrub` / `--scrub-random`): single-bit injection
  is corrected, raw-sector codewords are repaired in the array and a bounded
  full-line scrub writeback is queued in memory-FIFO order; a stored fault
  repeats correction while scrub is disabled and stops repeating after scrub;
  dirty+corrected lines write back all 64 bytes and leave flush clean;
  concurrent writes, atomics and evictions preserve order/coherence and no
  stale data; double-bit errors still drop the line, raise the sticky fault
  and schedule no scrub; an injected scrub fault latches sticky evidence
  without false completion; a 24-round seeded random mix injects 1-bit/2-bit
  faults across words/sectors with periodic rewrites/flush/refills.
* G4.2f cache-policy hints (`--policy`): no-allocate/write-through keeps
  repeated reads as bypass fills (no MSHR allocation, hits or evictions) while
  a resident line still hits; streaming/evict-first makes a touched line the
  next 4-way victim where default LRU keeps it (measurable extra miss).
  Host MMIO validation/rejection of unsupported values and reserved bits is
  checked by `tests/run_l2_policy_sim.py` (`tests/l2/policy_host.script`).
* G4.2c hashed slices: with `AURORA_L2_SLICES=2`, two lines in the same local
  set but different slices are independent, a writeback/flush in one slice
  leaves the other intact, requests reach both slices, and the per-slice
  request/hit/miss/fill/eviction counters sum to the cache-wide counters.
* A3b pipelined fabric (only when `AURORA_L2_PIPE=1`, or with `--a3b` on a
  serial build): mixed same-line read/write/atomic ordering plus flush, a
  15-request cold burst with the configurable latency model (peak external
  outstanding bounded by min(16, slices*depth); 16-slice pipelined reaches 15),
  out-of-order response-id routing, and per-slice busy/peak/response-cycle
  counters. The serial default run skips these phases so its cycle/counter
  evidence stays byte-for-byte identical.
* G4.2c/A3b scale-out: 1/2/4/8/16 hashed slices (`AURORA_L2_SLICES`), 16-slot
  per-slice counter sums and unused-slot zero checks, `--random` randomized
  read/write/atomic mix vs a sequential reference model (periodic flush and
  invalidate), opt-in even/odd banked storage (`AURORA_L2_BANKED=1`, requires
  `AURORA_L2_PIPE=1`) with a directed fill-vs-opposite-bank slot overlap
  check and bank parallel/conflict counters, and the opt-in FR-FCFS-like
  external scheduler (`AURORA_L2_QOS=1` or host `L2_QOS_CTL`) with same-line/
  atomic ordering under QoS, grant/row/class/age counter checks, and a
  row-locality A/B (`L2_TB_ROW_PENALTY` row model; round-robin vs scheduler).

```sh
tests/l2/run.sh                          # elaborate (1 slice serial), build and run
AURORA_L2_SLICES=8 tests/l2/run.sh       # 8-slice wrapper, separate RTL/obj dirs
AURORA_L2_SLICES=16 tests/l2/run.sh      # opt-in 16-slice wrapper
AURORA_L2_PIPE=1 tests/l2/run.sh         # 1-slice pipelined external port/queue
AURORA_L2_PIPE=1 AURORA_L2_SLICES=8 AURORA_L2_BANKED=1 AURORA_L2_QOS=1 \
  tests/l2/run.sh --random               # banked + QoS + reference-model mix
AURORA_L2_PIPE=1 AURORA_L2_SLICES=16 tests/l2/run.sh --random
SKIP_RTL=1 tests/l2/run.sh --a3b         # run A3b phases on an existing build
SKIP_RTL=1 tests/l2/run.sh --random      # add randomized reference-model phase
tests/l2/run.sh --policy --scrub --scrub-random   # G4.2f policy + scrub tests
SKIP_RTL=1 tests/l2/run.sh --policy --scrub --scrub-random  # reuse existing build
```

`--a3b` / `AURORA_L2_PIPE=1` runs the ordered same-line/atomic, burst,
out-of-order and QoS/banked phases; `--random` runs the 32-round randomized
read/write/atomic reference-model phase. All three are off by default so the
checked-in serial 1-slice cycle evidence (1,064 cycles) stays unchanged.
`--policy` adds the cache-policy data-path phases, `--scrub` enables scrubbing
and runs the directed ECC scrub phases, and `--scrub-random` adds the seeded
random 1-bit/2-bit injection phase; the default `l2_unit_rtl` row keeps scrub
disabled/legacy timing, while the host reset default enables scrub and the
`l2_scrub_policy_rtl` row runs the extended suite (202 checks, 2,123 cycles).

`run.sh` also compiles the L2 set-state macro model
`hw/rtl/l2_state_array.sv` (see `docs/20-block-elaboration.md` §4.3). The
G4.2b data array stores a 39-bit SECDED codeword per 32-bit word; the set-state
macro carries the per-sector compression tag. A sliced build instantiates one
macro per slice.

The opt-in G3.5d bounded sector-fill behavior has its own standalone bench
`tests/sector/run.sh l2` (`AURORA_SECTOR_FILL=1`, 79 checks in 1,615 cycles)
with partial fills/upgrades, mask merge, dirty/atomic/ECC/compression/scrub/
coherence/invalidation preservation and 60 seeded random rounds; the default
serial bench keeps its full-line fill contract and exact timing below.

Last run (after G4.2f): default serial 1-slice 120/120 checks in 1,064 cycles
(unchanged, plus one new clear-counter check); `--policy --scrub
--scrub-random` 202/202 checks in 2,123 cycles (`policy_ef=13 policy_bypass=2
scrub_sched=22 scrub_done=21 scrub_rep=22 scrub_fault=1`, default LRU reread
hit vs evict-first miss, 24 random ECC rounds). Prior scale-out baselines:
serial 16 slices 127/127 checks in 643 cycles (base) / 1,618 with `--random`;
pipelined depth-4 banked+QoS on 1/2/4/8/16 slices 139/156 checks and
2,610/2,302/1,937/1,746/1,664 cycles with `--random`; row-locality A/B
round-robin vs scheduler 76/35, 53/25, 50/22 and 48/21 cycles for 2/4/8/16
slices (1 KiB row penalty 16). G4.2g's opt-in external memory controller is
exercised by its own standalone bench and opt-in full-RTL runner
(`tests/memctl/`, `tests/run_memctl_sim.py`); default L2 bench/RTL is built
with `memCtl=false`. 1-slice baseline summary:

```text
l2-tb summary: cycles=1064 reads=40 hits=13 misses=27 wb=7 mshr_alloc=26
merge=1 full=7 hum=1 evict=1 atom=2 coh_w=2 coh_hit=2 coh_wb=1 coh_inv=2
sector_wb=10 sector_partial=4 ecc_corr=2 ecc_unc=1 ecc_fault=0
comp_sect=10 comp_line=5 decomp=2 comp_avoid_w=16 comp_avoid_r=13
slices=1 slice_req=49/0/0/0
```

## G4.2g.2 128 B line mode bench

`tests/l2/run_128.sh` elaborates `L2Gen` with `AURORA_L2_LINE=128
AURORA_L2_SIDEBAND=1` into `build/rtl-l2-128` and runs `l2_128_tb.cpp`
(16 KiB, 4-way, 128 B lines = 32 sets / four 32 B sectors / two 64 B external
beats). It checks the two-beat fill, low/high half hits and merges,
half/full writeback beat counts, four-sector compression, high-half SECDED
injection/correction and two-beat scrub repair plus double-bit drop, dirty
128 B host coherence, atomic clean-before-RMW ordering, and per-request policy
sideband (explicit default override of global evict-first, no-allocate bypass,
reserved-value loud rejection/counters/clear). The default `tests/l2/run.sh`
bench stays 120/120 checks and 1,064 cycles.
