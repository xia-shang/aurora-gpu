# L1D v2 unit testbench (G3.5)

`L1Gen` elaborates the per-CU `L1D` standalone with the same policy the CU uses:
32 KiB, 2-way set-associative, 256 sets, 64-byte lines with two 32-byte
sectors, exact LRU, four MSHR fill entries and write-through/no-write-allocate.
`l1_tb.cpp` drives a request stream that the integrated single-outstanding LSU
cannot produce, so the MSHR and sector paths are exercised directly.

The bench checks:

* geometry: 256 sets x 2 ways, 4 MSHRs, 64 B lines / 32 B sectors;
* a cold fill followed by a warm hit, with sector read/hit/miss counters;
* both sectors valid after one full-line fill;
* two same-set lines coexisting, LRU eviction of the clean victim and the
  refreshed line staying resident;
* two same-line misses merging into one external fill (`mshrMerges`);
* a hit serviced while a long-latency fill is outstanding
  (`hitUnderMiss`);
* a fifth distinct-line miss waiting for a free MSHR entry (`mshrFull`);
* write-through/no-write-allocate, write-hit invalidation and read-back;
* the 512-bit line-mode read/write ABI;
* an uncached atomic RMW that invalidates the cached line;
* flush dropping the line so the next read refills.

The default bench keeps full-line fills (58/58 checks in 410 cycles). The
opt-in bounded sector-fill behavior is exercised separately by
`tests/sector/run.sh l1` (`AURORA_SECTOR_FILL=1`, 48 checks in 600 cycles)
without changing this default contract.

The opt-in G4.2g.4 128 B line mode is exercised by `l1_128_tb.cpp` /
`tests/l1/run_128.sh` built from `AURORA_L1_LINE=128` (and a second variant
with `AURORA_SECTOR_FILL=1`). It drives two ordered 64 B fill beats per 128 B
miss, half-line hits and line-mode beat ABI, partial-sector write
invalidation preserving clean untouched sectors, MSHR same-line merge and
sector-fill upgrades/replays, hit-under-miss, flush/invalidate poisoning
between beats, request-queue backpressure, eviction and atomic cleanup. The
base variant passes 61/61 checks in 1,291 cycles; the 128 B + sector-fill
variant passes 36/36 checks in 620 cycles (`sector_fill_reqs=27
sector_installs=26 sector_partial=27`). The full-RTL differential is
`tests/run_l1_line128_sim.py`, and the independent Python model is
`tests/test_l1_line128.py`.

```sh
tests/l1/run.sh              # elaborate if needed, build and run
SKIP_RTL=1 tests/l1/run.sh   # reuse hw/build/rtl-l1/L1D.sv
tests/l1/run_128.sh          # 128 B line base + sectorFill variants
SKIP_RTL=1 tests/l1/run_128.sh
```

Last run: 58/58 checks pass in 410 cycles.

```text
l1: sets=256 ways=2 mshr=4 line_bytes=64 sector_bytes=32
l1-tb summary: cycles=410 read_req=29 hit=6 miss=49 sector_r=57 sector_h=7
sector_m=50 evict=2 mshr_alloc=22 mshr_merge=1 mshr_full=26 hum=1 wr=3 wh=2
atom=1 mem_req=26 mem_bytes=1484 ext_reads=22 ext_writes=3 ext_atomics=1
```

## S5.4 write-back L1D opt-in bench

`tests/l1/run_wb.sh [64|128|all]` elaborates `L1Gen` with
`AURORA_L1_WB=1` (elaboration under the shared build lock) and builds the
standalone `l1_wb_tb.cpp` against `L1D`: dirty write-hit merges with no
external write, read-hit visibility, flush writeback/flushDone/backpressure,
dirty-victim eviction writeback, dirty-line writeback before uncached atomic
forwarding, 128 B high-beat line writes and beat-granular writeback, and the
`L1WbStats` counters. Default `run.sh` (write-through) remains 58/58 checks at
410 cycles.
