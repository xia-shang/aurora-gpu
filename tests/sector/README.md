# Sector-fill MSHR unit benches (G3.5d)

`tests/sector/run.sh l1` and `tests/sector/run.sh l2` elaborate the standalone
L1D/L2 with `AURORA_SECTOR_FILL=1` (`AuroraConfig.sectorFill=true`) into
separate RTL/object directories, leaving the default unit builds and checked-in
cycle contracts (L1D 410, L1I 306, L2 1,064 cycles) untouched. The external
memory ABI remains one 64-byte line transaction; the benches drive the
request/response sector masks and model partial responders/backing memory.

* `l1_sector_tb.cpp` (48 checks, 600 cycles, 26 checks in the new sector
  directed phases): one-sector fill/install and later in-place upgrade,
  same-sector merge, same-line different-sector coalescing with union mask
  behind a queued fill, valid-sector hit-under-miss, late-merge replay,
  partial write/atomic invalidation preserving the untouched sector, per-sector
  write poisoning of in-flight fills, flush poisoning and line mode ABI.
* `l2_sector_tb.cpp` (79 checks, 1,615 cycles): partial fill/install and
  in-place upgrade without eviction, concurrent different-sector merge (one
  external fill), same-sector merge, valid-sector hit-under-miss response
  overtaking the miss, dirty-sector preservation across upgrade and 32-byte
  flush, write-miss cleanup and atomic-miss cleanup, partial compression and
  ECC valid-sector masking (no phantom fault), partial scrub writeback mask,
  host coherence and invalidate preservation/refill, plus 60 seeded random
  partial read/write/atomic rounds against the sector-valid reference model.

Run:

```sh
AURORA_SECTOR_FILL=1 tests/sector/run.sh l1
AURORA_SECTOR_FILL=1 tests/sector/run.sh l2
SKIP_RTL=1 tests/sector/run.sh l2   # reuse generated sector-fill RTL
```

Evidence window: `0x1d40..0x1d7c` (`SECTOR_*`, docs/perf.md §3.3, checked by
`tests/test_host_regs.py`); Python model tests in `tests/test_sector_fill.py`.
