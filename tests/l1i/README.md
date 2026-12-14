# L1I v2 unit testbench (G3.5)

`L1IGen` elaborates the per-CU `L1I` standalone with the integrated geometry:
32 KiB, 2-way set-associative, 256 sets, 64-byte lines (the 512-bit L1/L2 fill
ABI), exact LRU and four MSHR fill entries. `l1i_tb.cpp` drives a fetch stream
the single-outstanding core cannot produce, so the MSHR, LRU and flush paths
are exercised directly.

The bench checks:

* geometry: 256 sets x 2 ways, 4 MSHRs, 64 B lines;
* a cold fill followed by a warm hit, with 64-bit instruction-pair data;
* PA tagging: the same physical line hits regardless of the virtual PC;
* two same-set lines coexisting, exact-LRU eviction of the unrefreshed way,
  and the refreshed line surviving;
* two same-line misses merging into one external fill (`mshrMerges`);
* a hit serviced while a long-latency fill is outstanding
  (`hitUnderMiss`);
* a fifth distinct-line miss waiting for a free MSHR entry (`mshrFull`);
* flush poisoning an in-flight fill: the original fetch completes, the line is
  not installed, and the next fetch refills;
* the full 64-byte line: all eight instruction pairs hit after one fill.

```sh
tests/l1i/run.sh              # elaborate if needed, build and run
SKIP_RTL=1 tests/l1i/run.sh   # reuse hw/build/rtl-l1i/L1I.sv
```

Last run: 52/52 checks pass in 306 cycles.

```text
l1i: sets=256 ways=2 mshr=4 line_bytes=64
l1i-tb summary: cycles=306 req=28 hit=11 miss=33 mem_req=16 mem_bytes=1024
line_fills=16 evict=2 mshr_alloc=16 mshr_merge=1 mshr_full=16 hum=1
ext_reads=16 ext_writes=0
```

