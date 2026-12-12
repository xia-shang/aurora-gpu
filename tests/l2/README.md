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
  fault, clean refill after the host clears the fault).

```sh
tests/l2/run.sh              # elaborate, build and run
SKIP_RTL=1 tests/l2/run.sh   # reuse hw/build/rtl-l2/L2.sv
```

`run.sh` also compiles the L2 set-state macro model
`hw/rtl/l2_state_array.sv` (see `docs/20-block-elaboration.md` §4.3). The
G4.2b data array stores a 39-bit SECDED codeword per 32-bit word.

Last run: all 66 checks pass, 504 cycles (the added sector/ECC phases), summary:

```text
l2-tb summary: cycles=504 reads=29 hits=8 misses=21 wb=3 mshr_alloc=20
merge=1 full=7 hum=1 evict=1 atom=1 coh_w=2 coh_hit=2 coh_wb=1 coh_inv=2
sector_wb=5 sector_partial=1 ecc_corr=1 ecc_unc=1 ecc_fault=0
```
