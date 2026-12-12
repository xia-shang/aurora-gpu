# TMU unit testbenches (G6.6b increment 1 + G6.6c increment 2)

`TmuGen` elaborates the standalone `TextureUnit` and `TextureCache`.
`run.sh` builds and runs two Verilator benches:

* `tmu_tb.cpp` drives warp requests with descriptors/texels in a fake memory.
  It checks nearest/bilinear, clamp/repeat, TLD, negative and non-uniform
  descriptor faults, the exact channel blend, cache hits and invalidate.
  G6.6c adds TXL nearest-mip selection, trilinear weights, a strided ladder,
  descriptor LOD bias (positive and clamped negative), sRGB decode
  (nearest/bilinear/TLD), loud rejection of integer formats/bad mip
  counts/strides/flags, and cache hits across mips.  The C++ model is the
  normative fixed-point contract (Q16.16, integer blend, shared sRGB ROM).
* `cache_tb.cpp` drives the cache directly (so more than one lookup can be
  outstanding) and checks hit/miss, same-line MSHR merge, MSHR-full stall,
  invalidate and LRU eviction.

```sh
tests/tmu/run.sh              # elaborate, build, run both
SKIP_RTL=1 tests/tmu/run.sh   # reuse hw/build/rtl-tmu/*.sv
```

Last run (one-CU/two-warp SimConfig, 32 lanes, 40-bit addresses):

```text
tmu-tb summary: cycles=1092 mem=68 insts=27 tlds=3 txl=7 texels=189
                bilinear=5 trilinear=8 faults=6 hits=175 misses=68 memReqs=68
cache-tb summary: cycles=91 mem=9 reqs=12 hits=2 misses=9 merge=1 full=4
                  fill=9 evict=2 inv=1
```

The pre-G6.6c LOD-0 subset still runs in 441 cycles with byte-identical
results; the extra cycles are the mip/trilinear/sRGB cases and their 68 line
fills.
