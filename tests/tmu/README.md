# TMU unit testbenches (G6.6b increment 1 + G6.6c increment 2 + G6.6q shared L1T + G6.6q.3 shared L0 + G6.6s four requester slices)

`TmuGen` elaborates the standalone `TextureUnit`, the per-CU `TextureCache`,
the opt-in shared `SharedTextureCache` (four tagged requester ports, 16 KiB
2-way, 128 sets, 4 MSHRs), the opt-in `SharedL0TextureCache` (four tagged
requester ports over a tagged downstream L1T-style lookup port, 2 KiB 2-way,
16 sets, 2 MSHRs), the opt-in four-slice `TmuSliceUnit` (four requester
context slots sharing one sampler/cache), the opt-in physical 4-TMU/SM
`TmuPhysicalUnit` (four independent `TextureUnit` samplers; private caches
with a round-robin downstream memory arbiter by default, or four tagged
shared-L0/L1T requester ports under `sharedL1t`/`sharedL0t`/`sharedHier`),
and the G6.9g/rptmux 8- and 16-requester scale-out wrappers
`SharedTextureCache8/16`, `SharedL0TextureCache8/16` and
`SharedL0InstructionCache8/16` (the default 4-port modules and benches keep
their exact names/contracts; the 16-port wrappers are wired for the bounded maximum-port contract and are source/model-covered).  `run.sh` builds and runs three Verilator
benches; `run_slices.sh`, `run_l0.sh`, `run_physical.sh` and `run_shared8.sh`
build/run the bounded slice, shared-L0, physical-TMU and 8-requester scale-out
benches:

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
* `shared_cache_tb.cpp` (G6.6q) drives the four tagged requester ports of
  `SharedTextureCache` with a deterministic memory model.  Directed phases
  cover cross-port hit/miss sharing, cross-port same-line MSHR merge,
  hit-under-miss, MSHR-full stalls/backpressure, per-port response FIFO
  backpressure and ordering, exact 2-way LRU eviction, high address / mip /
  format transaction tags, host and device-write line invalidation (including
  in-flight fill poisoning), and global invalidation.  A seeded randomized
  phase (6,000 rounds, random per-port response backpressure and periodic
  line invalidations) verifies every response's echoed tag/src and raw line
  data, exact completion with no drops, aggregate `reqs = hits + misses +
  merges`, per-port counter sums and bounded memory reads.  The 78 checks pass
  with the summary below.

* `l0_cache_tb.cpp` (G6.6q.3) drives the four tagged requester ports of
  `SharedL0TextureCache` with a deterministic downstream L1T-style line model
  and controllable request/response backpressure.  Directed phases cover cold
  miss + cross-port hit, cross-port same-line MSHR merges (one downstream read),
  hit-under-miss, 2-MSHR-full stalls, 8-entry response-FIFO/outstanding
  backpressure and FIFO order, downstream L1T request backpressure,
  exact 2-way LRU eviction, high-address/mip/format tag distinctness, host and
  device-write line invalidation, in-flight fill poisoning (old accepted
  response still completes, poisoned fill not installed and counted), global
  invalidation, L0-only local invalidation with an in-flight downstream fill
  drained/discarded (counted poisoned, no leak/install) and `perfClear` without
  dropping resident lines.  A seeded
  randomized 6,000-round phase with random downstream latency/ready and
  response backpressure validates echoed tags/src, raw line data, exact
  delivery (no drops), `reqs = hits + misses + merges`, per-port sums and
  bounded downstream reads.  The bench passes **95 checks in 6,789 cycles**.

* `slice_tb.cpp` (G6.6s) drives the four requester context slots of
  `TmuSliceUnit` with a deterministic line-memory model and exact RGBA8/255.0
  lane-0 checks.  Directed phases cover four concurrent contexts, deterministic
  round-robin issue/response order, per-slot request/response/texel/fault
  counters, response-FIFO backpressure without drops, request-stuffer stall
  evidence, a single-slot descriptor fault, and explicit-LOD TXL.  A seeded
  randomized phase issues 240 nearest/TEX/TLD/TXL requests across all slots
  with random response backpressure and checks exact results and per-slot sums.
  The bench passes **263 checks in 2,789 cycles**.

* `physical_tb.cpp` (G6.9g/rptmux S3.4) drives `TmuPhysicalUnit` under the
  opt-in `AURORA_PHYS_TMU=4` profile: four independent `TextureUnit`
  samplers/private caches, four requester contexts, and one round-robin
  single-outstanding memory arbiter.  Directed phases check four concurrent
  contexts, deterministic round-robin issue/response ordering, per-TMU
  request/response/texel/fault counters, response and request backpressure
  without drops, per-TMU cache hits, one slice's descriptor fault isolation,
  explicit-LOD TXL, and arbiter contention/wait/grant/max-wait-age evidence.
  A seeded randomized phase checks exact lane results and per-slice sums.
  The bench passes **267 checks in 816 cycles / 26 memory reads**
  (`reqs/resps/texels 60/60/60 per TMU`, `issue_wait=10`, `req_stall=674`,
  `resp_stall=7`).

* `shared_cache8_tb.cpp` (G6.9g/rptmux S3.5) drives the 8-requester
  `SharedTextureCache8` scale-out wrapper (wide 2-CU / multi-requester
  profile, default 4-port module untouched) with a deterministic memory model.
  Directed phases cover all-8-port same-line miss merging, exact
  req/miss/merge/fill counters, per-port hit responses, held response
  backpressure, 8-entry per-port response-FIFO full stall and tag order,
  host line invalidation/refill, in-flight fill poisoning, global
  invalidation, and per-port counter sums equal to the shared counters.  A
  seeded 4,000-round random phase with random response backpressure and
  periodic line invalidations verifies every tagged response/data/src, no
  drops, bounded memory reads and exact aggregate counters.  The bench passes
  **11 checks / 4,169 cycles**.

* `shared_l0_8_tb.cpp` (G6.9g/rptmux S3.5) is compiled twice against the
  8-requester `SharedL0TextureCache8` (downstream `l1Req`/`l1Resp`) and
  `SharedL0InstructionCache8` (`downReq`/`downResp`) wrappers.  Each bench
  checks all-8-port same-line miss merging (one downstream lookup, exact
  req/miss/merge/fill counters), hit responses under held backpressure,
  8-entry response-FIFO full backpressure and exact tag order, host line
  invalidation refill, in-flight fill poisoning (stale completion still
  delivered but never installed; next lookup refills), global invalidation,
  and a seeded 2,500-round 8-port random phase with backpressure and periodic
  line invalidations verifying exact tag/src/data, one completion per
  accepted request, aggregate `reqs = hits + misses + merges` and per-port
  counter sums.  Both pass **11 checks / 2,653 cycles**.  The matching
  pure-Python multi-requester model in `tests/test_shared_hier_scale.py`
  exercises 8 and 16 requester ports on the same L0 texture/L0 instruction
  transaction models plus combined sharedHier coherence/fetch-order
  invariants.

```sh
tests/tmu/run.sh              # elaborate, build, run all three benches
tests/tmu/run_slices.sh       # build/run only the four-slot requester bench
tests/tmu/run_shared.sh       # build/run only the shared-L1T cache bench
tests/tmu/run_l0.sh           # build/run only the shared-L0 cache bench
tests/tmu/run_physical.sh     # build/run only the physical 4-TMU bench
tests/tmu/run_shared8.sh      # build/run only the 8-requester shared-L1T bench
SKIP_RTL=1 tests/tmu/run.sh   # reuse hw/build/rtl-tmu/*.sv
```

G6.6h/G6.6r adds the bounded ASTC LDR differential for all 14 standard 2D
footprints (4x4,5x4,5x5,6x5,6x6,8x5,8x6,8x8,10x5,10x6,10x8,10x10,12x10,12x12
UNORM/sRGB): directed blocks from `tests/astc_test_blocks.h` cover void-extent,
single/two-partition, dual-plane, all weight ranges, LDR CEM modes, sRGB, an
ASTC mip ladder, per-footprint blocks (including separate width/height infill
scaling) and HDR/partition/reserved/void/grid/weight-stream negative faults
(HDR CEM modes 2/3/7/11/14/15 rejected without the HDR-profile flag). The
bounded raw `run_volsurf_sim.py` row additionally pins 5x4 and
partial-footprint 4x4 images against the fixed point emulator.
G6.6r.2 extends the directed matrix with generic three-partition LDR blocks
(including the fixed shared/alternate CEM layout), the eight bounded
non-standard footprints (6x4,4x6,7x5,8x7,9x8,9x9,11x9,11x11 as UNORM/sRGB
descriptor IDs 44..59; 60..63 reserved), and the opt-in bounded HDR profile
(CEM 2/3/7/11/14/15 plus HDR void-extent on even ASTC descriptors via flag
bit 31, including the CEM15 offset-binary alpha sign-extension block that
decodes to non-saturated alpha 10/11). G6.6r.3 adds generic four-partition
blocks (shared CEM, class/M CEM, HDR profile and non-standard 6x4 footprint)
and the shared 256-block random corpus in `tests/astc_random_blocks.h`
compared C++ model vs Scala-generated RTL. Dual-plane four-partition,
>18-endpoint, HDR-without-flag, odd-format/non-ASTC flag combinations and
reserved footprints remain loud code-1 faults.
G6.6j adds bounded 2D array coverage: layer selection/rounding (`floor(x+0.5)`,
ties/half values, negative/NaN/inf faults), per-layer mips and trilinear TXL,
implicit `TEX.GRAD`, repeat/border inside a layer, TLD integer layer, RGBA8
UINT/SINT, R8 compare (nearest + 2x2 PCF) and BC1 arrays, plus descriptor
validation (layer count 0/65, non-arrayed layer count, reserved bit 28).
G6.6k adds bounded cube/cube-array coverage: six-face/edge/corner directions,
cube TXL trilinear and `TEX.GRAD` anisotropy, cube-array layer selection
(`face + cubeIndex*6`), explicit cube R8 compare nearest/2x2 PCF, cube BC1
bilinear, cube RGBA8_UINT nearest, and code-1 faults for bad cube layer
counts/compare `TEX.GRAD` plus code-3 faults for zero directions and
out-of-range/NaN/inf cube indices.  The bounded cube TLD gather path (direction
x/y/z, tap selector 0..3 in `ra+2`, signed cube index in `ra+7`, descriptor in
`ra+3`) is covered by positive single-cube/cube-array colour and D32 raw-depth
compare-tap model cases with seamless face mapping, plus code-1 invalid
tap-selector faults. G6.6n adds seamless cross-face cube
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
conflicts with z) and non-cube `TEX.CUBE` fault code 1.
G6.6p adds bounded 3D/volume anisotropy and shadow-compare anisotropy:
`TEX.GRAD` on a volume reads optional `rc..rc+1` as raw `(ddx_w, ddy_w)`
(scaled by depth) and combines the rotated UV ellipse taps with centred
Q16.16 W-slice taps selected from `wLen/uvMinor` under a capped total of 4
sub-samples for linear filtering (8 raw fetches each, at most 32 raw taps) or
8 for nearest filtering; the implicit-LOD minor length is `min(uvMinor,wLen)`
when `wLen != 0`; fixed-axis `TEX`/`TXL` volumes cap UV taps by the same
budget with one W slice. Compare+anisotropy is accepted for depth formats on
2D/array/cube/cube-array/volume descriptors: each ellipse/W tap is a nearest
or 2x2 compare/PCF lookup and the 255/0 results average with the same exact
equal-tap weights. The model, RTL TMU, emulator, RefBackend, ICD and compiler
share `texture_aniso_volume()`/`texture_aniso_volume_fixed()` in
`backend.hpp`; integer/compressed/TLD anisotropy, compare on colour, depth
without compare, compare with TLD/TXL (except the bounded B1 raw-depth
D32_SFLOAT 2D/2D-array TLD path, which returns raw depth in channel 0 with
zero G/B and alpha 1.0), legacy cube-compare `TEX.GRAD` without `rc` and
non-cube `TEX.CUBE` still fault code 1. GLSL 450 has no
`sampler3DShadow`; 3D shadow compare is covered by raw/SPIR-V/TMU/RefBackend
contracts, while GLSL `sampler3D` implicit sampling propagates smooth W
gradients into the `rc` pair (`volume_aniso.frag`).
G6.6r.4 adds bounded 2D-slice compressed 3D ASTC volume sampling (standard 2D
footprints 16..43, depth 1..256, depth-halving mips, padded edges, nearest/
linear/trilinear U/V/W, TLD z fetches, sRGB, and code-1 dual-plane/non-standard/
reserved/HDR faults) plus the shared 104-block volume random corpus (21 valid /
83 rejected). G6.6r.6 adds bounded ASTC HDR-profile RGBA16F readback/sampling
via additive internal descriptor formats 64..77: the shared decoder returns
four binary16 words (`lns_to_half` for LNS, exact `unorm16_to_half(C/65536)`
for LDR/CEM14-alpha linear channels, raw HDR void-extent half words, and
`(c<<8)|c` for LDR void-extent), and the TMU/emulator/RefBackend emit exact
binary16->binary32 nearest TEX/TLD results. The bench compares all 14 standard
logical footprints (directed HDR/LDR blocks, four-partition HDR, void-extents,
TEX/TEX.GRAD/TLD) plus a 143-block standard-footprint random corpus (39 valid / 104
rejected, mostly dual-plane/illegal encodings) against the C++ exact model and
pins loud code-1 descriptor faults for reserved IDs 60/63/78, bit31/sRGB/
trilinear/compare/linear/multi-mip/array/cube/volume/anisotropy flags and
dual-plane blocks.

**Batch 14 X1/X2/X5 additions.**  `tmu_tb.cpp` now includes BC1..BC5
2D-slice volume coverage (4x4 blocks, 8/16-byte blocks, nearest/linear/
trilinear per-slice sampling) and a unified matrix-closure block: mip/LOD
clamp and bias edges, opaque-white border with trilinear/anisotropy, 2D-array
R8 shadow compare for all eight compare ops nearest plus linear PCF, and
nineteen loud negative descriptor/format/flag cases (compare on colour, depth
without compare, anisotropy on integer/BC/ASTC/TLD, compare with TLD/TXL
(except bounded D32 raw-depth TLD), non-square cube, minLod>maxLod, reserved
border/flag bits, mip 14, ASTC HDR linear/array, array layer 0/65, compare on
BC).  `run_bw.sh` builds
and runs the new deterministic `bandwidth_tb.cpp` per-CU TextureCache stress
(hot, cold 4 KiB streaming, 33-line same-set conflict thrash, 8-tap
anisotropic/mip footprint) and prints exact cycle/hit/miss/fill/eviction/line-byte counters.

Last run (one-CU/two-warp SimConfig, 32 lanes, 40-bit addresses):

```text
tmu-tb summary: cycles=65008 mem=3186 insts=1125 tlds=702 txl=19 texels=16002
                bilinear=153 trilinear=104 faults=485 hits=15066 misses=3186
                memReqs=3186
cache-tb summary: cycles=91 mem=9 reqs=12 hits=2 misses=9 merge=1 full=4
                  fill=9 evict=2 inv=1
shared-cache-tb summary: cycles=6659 mem=1009 reqs=1473 hits=237 misses=985
                         merge=251 full=3836 fill=979 evict=962 inv=1
                         line_inv=62 host_inv=37 write_inv=25 inv_lines=16
                         hum=237 arb_stall=1258 resp_stall=850
l0-cache-tb summary: cycles=6789 reqs=1333 hits=245 misses=956 merges=132
                     full=3152 fills=955 evict=934 l1_reqs=956 l1_bytes=61184
                     inv=0 line_inv=62 host_inv=37 write_inv=25 inv_lines=14
                     fill_poison=1 hum=245 arb_stall=2082 resp_stall=0
                     l1_stall=5226 (95 checks; final seeded random phase;
                     directed fill poisoning/global+local invalidate/perfClear
                     checks precede it; l1 reads observed 984)
tmu-slice-tb summary: cycles=2789 mem=8 reqs=60/60/60/60
                      resps=60/60/60/60 texels=60/60/60/60
                      faults=0/0/0/0 issue_wait=2393 req_stall=2589
                      resp_stall=3 (263 checks)
```

The pre-G6.6c LOD-0 subset still runs with byte-identical results; the extra
cycles are the mip/trilinear/sRGB/BC/ASTC/anisotropy/compare cases and their
line fills. The G6.6p run added volume/compare anisotropy cases (budget caps,
W slices, fixed-axis volume and 2D/cube/volume compare) for +1,684 cycles /
+53 line reads / +1,100 texel fetches / +7 bilinear lanes / -5 faults
(moved compare+anisotropy and volume-anisotropy descriptor rejections to
accepted positive cases) over the G6.6o summary. The G6.6r run added ASTC
cases for all 14 standard 2D footprints (TLD, nearest/bilinear, non-square
infill and HDR CEM negative faults) for +3,033 cycles / +90 line reads /
+43 instructions / +17 TLDs / +907 texel fetches / +13 bilinear lanes /
+4 faults over G6.6p; the cache bench remains unchanged at 91 cycles /
12 checks and the shared cache bench at 6,659 cycles / 78 checks. The
G6.6r.2 run added the 3-partition, non-standard footprint and HDR-profile
blocks for +5,879 cycles / +171 line reads / +86 instructions / +30 TLDs /
+1,799 texel fetches / +28 bilinear lanes / +2 faults over the G6.6r row;
the cache (91 cycles / 12 checks) and shared-cache (6,659 cycles / 78 checks)
benches are unchanged. The G6.6r.3 run added directed four-partition
shared/class-M/HDR/6x4 blocks and the shared 256-block random corpus
(57 valid / 199 rejected) for +13,841 cycles / +273 instructions / +263 TLDs /
+2,313 texel fetches / +5 bilinear lanes / +201 faults / +2,055 hits /
+804 misses over the G6.6r.2 row; the cache and shared-cache benches stay
unchanged. The G6.6r.4/G6.6r.6 runs add the compressed-volume matrix, the
bounded HDR RGBA16F directed/random matrix (143 random blocks: 39 valid / 104
rejected) and the loud f16 descriptor/flag/dual-plane negatives for the final
65,008-cycle summary above while the cache (91 cycles / 12 checks) and
shared-cache (6,659 cycles / 78 checks) benches stay unchanged.

**Bounded generic-format fetch slice (descriptor IDs 128..153).**  The
additive IDs defined in `sw/vulkan/include/aurora/tex_formats.hpp` cover the
Vulkan 1.1 generic colour/MSAA formats beyond the legacy RGBA8 IDs:
`R5G6B5`/`A1R5G5B5`, `R8`/`R8G8` integer, `A2B10G10R10`, `R16*`/`R16G16*`,
`R16G16B16A16*`, `R32*`, `R32G32*` and `R32G32B32A32*` in UNORM/UINT/SINT/
SFLOAT combinations.  `TextureUnit`, `sw/aurora_asm/emu.py` and RefBackend
decode the same layouts/types: 32-bit output words (IEEE F32 for UNORM/SFLOAT,
zero-/sign-extended raw words for UINT/SINT), absent components default to
(0,0,0,1), CLAMP_TO_BORDER and component swizzle apply, and multisampled TLD
uses the interleaved `(x * samples + sample) * bpp` layout.  The RTL/emulator
slice is bounded to nearest single-mip non-arrayed 2D sampling/fetch and
multisampled TLD fetches (4x/8x); linear/aniso/trilinear/multi-mip/array/
cube/volume/min-max descriptors fault code 1 (the ICD rejects them on the RTL
backend with `VK_ERROR_FEATURE_NOT_PRESENT`) while RefBackend retains its wider
generic-table filtering path.  IDs above 153 and the legacy Vulkan-magic
encoding remain RefBackend-only and fault code 1 on RTL/emulator.  The
standalone `tmu_tb` now covers RGBA16F/R32G32_SFLOAT/A2B10G10R10_UNORM/
R8G8_SINT MSAA fetches, RGBA32F/R32G32_UINT block-texel fetch/sampling,
CLAMP_TO_BORDER and descriptor negatives; `test_msaa` covers generic
`sampler2DMS` formats and `test_maintenance123` covers R32G32*/RGBA32*
block-texel view fetch/sampling on both RefBackend and RTL.
