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
G6.6j adds bounded 2D array coverage: layer selection/rounding (`floor(x+0.5)`,
ties/half values, negative/NaN/inf faults), per-layer mips and trilinear TXL,
implicit `TEX.GRAD`, repeat/border inside a layer, TLD integer layer, RGBA8
UINT/SINT, R8 compare (nearest + 2x2 PCF) and BC1 arrays, plus descriptor
validation (layer count 0/65, non-arrayed layer count, reserved bit 28).
G6.6k adds bounded cube/cube-array coverage: six-face/edge/corner directions,
cube TXL trilinear and `TEX.GRAD` anisotropy, cube-array layer selection
(`face + cubeIndex*6`), explicit cube R8 compare nearest/2x2 PCF, cube BC1
bilinear, cube RGBA8_UINT nearest, and code-1 faults for bad cube layer
counts/TLD/compare `TEX.GRAD` plus code-3 faults for zero directions and
out-of-range/NaN/inf cube indices. G6.6n adds seamless cross-face cube
filtering: out-of-face taps map to the adjacent face within the same cube
(cube-array taps never cross cube index), pinned for edges, corners,
cube-array layer 1, trilinear TXL, `TEX.GRAD` anisotropy and R8 shadow compare
with explicit expected blends, plus loud code-1 faults for non-square cube
faces and compare+anisotropy.
G6.6l adds bounded 3D volume coverage: flag bit 28 with depth in `MIP_COUNT`
high 16 bits and W address mode in flags bits 29..30, W (or signed TLD z) in
`ra+7`; nearest slices, trilinear U/V/W (8 taps across two slices), TXL and
`TEX.GRAD` mip depth halving (4/2/1), W repeat/mirror/opaque-white border,
TLD z fetch, RGBA8_UINT nearest/TLD, R8 compare trilinear, plus descriptor
faults (depth 0/257, arrayed, anisotropy, BC) and TLD z code-3 faults.

Last run (one-CU/two-warp SimConfig, 32 lanes, 40-bit addresses):

```text
tmu-tb summary: cycles=18813 mem=1002 insts=311 tlds=59 txl=18 texels=5307
                bilinear=91 trilinear=97 faults=65 hits=4927 misses=1002
                memReqs=1002
cache-tb summary: cycles=91 mem=9 reqs=12 hits=2 misses=9 merge=1 full=4
                  fill=9 evict=2 inv=1
```

The pre-G6.6c LOD-0 subset still runs with byte-identical results; the extra
cycles are the mip/trilinear/sRGB/BC/ASTC cases and their line fills.
