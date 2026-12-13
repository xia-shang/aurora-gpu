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

```sh
tests/l2/run.sh              # elaborate, build and run
SKIP_RTL=1 tests/l2/run.sh   # reuse hw/build/rtl-l2/L2.sv
```

`run.sh` also compiles the L2 set-state macro model
`hw/rtl/l2_state_array.sv` (see `docs/20-block-elaboration.md` §4.3). The
G4.2b data array stores a 39-bit SECDED codeword per 32-bit word; the set-state
macro carries the per-sector compression tag.

Last run: all 105 checks pass, 1047 cycles (the added compression phases),
summary:

```text
l2-tb summary: cycles=1047 reads=38 hits=12 misses=26 wb=7 mshr_alloc=25
merge=1 full=7 hum=1 evict=1 atom=2 coh_w=2 coh_hit=2 coh_wb=1 coh_inv=2
sector_wb=10 sector_partial=4 ecc_corr=2 ecc_unc=1 ecc_fault=0
comp_sect=10 comp_line=5 decomp=2 comp_avoid_w=16 comp_avoid_r=13
```
