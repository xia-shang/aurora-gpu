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

G6.6h adds the bounded ASTC LDR 4x4/6x6/8x8 differential: directed blocks
from `tests/astc_test_blocks.h` cover void-extent, single/two-partition,
dual-plane, all weight ranges, LDR CEM modes, sRGB, an ASTC mip ladder and the
HDR/partition/reserved/void/grid/weight-stream negative faults.

Last run (one-CU/two-warp SimConfig, 32 lanes, 40-bit addresses):

```text
tmu-tb summary: cycles=12853 mem=586 insts=228 tlds=48 txl=13 texels=3727
                bilinear=64 trilinear=59 faults=36 hits=3597 misses=586
                memReqs=586
cache-tb summary: cycles=91 mem=9 reqs=12 hits=2 misses=9 merge=1 full=4
                  fill=9 evict=2 inv=1
```

The pre-G6.6c LOD-0 subset still runs with byte-identical results; the extra
cycles are the mip/trilinear/sRGB/BC/ASTC cases and their line fills.
