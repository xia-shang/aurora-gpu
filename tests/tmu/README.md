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
G6.6o adds bounded rotated elliptical anisotropy and implicit-LOD cube/cube-
array shadow compare: descriptors encode anisotropy 1/2/4/8 (codes 0..3);
`TEX.GRAD` forms the signed derivative covariance, rotates taps along the
major eigenvector, takes the mip LOD from the minor footprint length and
selects 1/2/4/8 taps from squared-eigenvalue ratio tiers capped by the
descriptor maximum (32 raw bilinear taps per mip, 8 taps for nearest).
Fixed-LOD `TEX`/`TXL` keep the U-axis pattern extended to 8 taps. The
shared exact Q16.16 integer contract is implemented by the RTL TMU, Python
emulator, RefBackend and this bench (`texture_aniso_ellipse` in
`backend.hpp`). `TEX.CUBE` (class-5 opcode 9) carries direction x/y/z, gradients and an `rc` compare
reference for cube/cube-array implicit-LOD shadow compare with seamless
cross-face compare taps; legacy cube compare `TEX.GRAD` (reference slot
conflicts with z), compare+anisotropy and non-cube `TEX.CUBE` fault code 1.

Last run (one-CU/two-warp SimConfig, 32 lanes, 40-bit addresses):

```text
tmu-tb summary: cycles=20047 mem=1052 insts=321 tlds=59 txl=18 texels=6027
                bilinear=96 trilinear=97 faults=67 hits=5617 misses=1052
                memReqs=1052
cache-tb summary: cycles=91 mem=9 reqs=12 hits=2 misses=9 merge=1 full=4
                  fill=9 evict=2 inv=1
```

The pre-G6.6c LOD-0 subset still runs with byte-identical results; the extra
cycles are the mip/trilinear/sRGB/BC/ASTC cases and their line fills.
