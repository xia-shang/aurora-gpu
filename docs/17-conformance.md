# 17 — Vulkan conformance subset plan (V5, graphics + general compute)

Status: **tracked harness + bounded local compatibility-run evidence; no
conformance claim.** This document defines the dEQP-VK subset for the
Vulkan 1.1/1.3 **graphics + general-compute** product scope, the
expected-failure policy, and the checked-in harness that runs the subset
against a user-supplied pinned `deqp-vk` (optionally SHA-256-pinned with
`--deqp-sha256`/`DEQP_VK_BIN_SHA256`). Local, non-vendored runs exercised the
tracked 729-case Vulkan 1.1 host subset and targeted official Vulkan 1.1.6.3
feature probes (including depth/stencil resolve, subgroups and multiview);
the full 544,882-test official Vulkan 1.1.6.3 caselist is not run and no
feature is claimed from a partial probe. The release gate records the CTS
rows as `SKIP` without a real result log; a skip is not a pass. The current
Vulkan evidence is the CTest suite, targeted RTL differentials and the
LLVM-compiler gate described in [`05-vulkan.md`](05-vulkan.md) and
[`17-release-gate.md`](17-release-gate.md).

The runnable selection is [`../tests/cts/cases.txt`](../tests/cts/cases.txt)
(Vulkan 1.1 default profile: 750 exact leaf cases 729 `[host]`, 21 `[sim]`; archived Vulkan 1.3 list 817 cases 796 host + 21 sim). It is a **tracked subset**, not
the full Vulkan CTS. The harness is [`../tests/cts/run_cts.py`](../tests/cts/run_cts.py);
its self-test uses [`../tests/cts/fake_deqp.py`](../tests/cts/fake_deqp.py) and
needs no CTS binary.

The advertised API is documented in [`05-vulkan.md`](05-vulkan.md) and
[`../sw/vulkan/README.md`](../sw/vulkan/README.md): Vulkan 1.3 core subset,
one physical device/queue, compute + headless graphics. Only features that
execute on the RTL path (or, for host reference coverage, are explicitly
labelled as the host reference path) may be advertised. Tensor cores, MMA,
`VK_KHR_cooperative_matrix` and LLM acceleration are **legacy, out of scope**
and must not be advertised: the extension is hidden from extension, feature,
property and proc-address queries, and device creation rejects enabling it.
Unsupported work fails at creation time; there is no silent fallback.

## 1. What CTS would and would not prove

| Question | dEQP-VK answers it? | Caveat |
|---|---|---|
| Does the ICD/loader implementation match the selected API subset? | yes, for the selected cases | dEQP is not the entire Vulkan CTS; passing a subset is not conformance |
| Does an advertised feature execute on the RTL path? | only if the case is dispatched with `AURORA_VK_BACKEND=sim` | the RTL path covers compute, triangle/cube graphics and TEX/TLD; host-only features remain labelled as host reference |
| Is the reference backend numerically correct? | yes, for the covered cases | RefBackend results are not RTL evidence |
| Is the driver robust under stress/robustness tests? | no in this subset | robustness/stress is explicitly out of scope |
| Is performance acceptable? | no | CTS is a correctness gate, not a performance measurement |

A CTS subset pass on the `RefBackend` can support an **API** claim. It cannot
support a claim that the RTL executes the same feature. Every advertised
capability still needs a separate RTL execution row, as required by
[`14-verification-plan.md`](14-verification-plan.md) (V5).

## 2. Subset selection

The candidate families are listed in
[`conformance/subset.txt`](conformance/subset.txt). The **tracked** selection
that the harness actually runs is [`../tests/cts/cases.txt`](../tests/cts/cases.txt):
exact leaf case names from the Khronos CTS case lists, bounded and
reviewable. The selection rules are:

1. every advertised extension or core feature has at least one tracked case,
   or the feature is not advertised;
2. a case is included only when its prerequisites are implemented (graphics
   pipeline stages, formats, memory types, descriptor types, image operations);
3. tensor cores, `MMA.*`, `VK_KHR_cooperative_matrix`, FP8/TF32/INT4 tensor
   formats and LLM kernels are out of scope; they are neither advertised nor
   included as expected failures, and the harness rejects such a case name;
4. no case is added because it is expected to pass; the tracked list is
   generated from the feature matrix, not from a result table;
5. the tracked names are resolved against the pinned dEQP build before a run.
   A tracked case that does not run is a harness failure, not a silent skip.
   The candidate families in `subset.txt` remain broader than the current
   tracked set; an untracked family is not evidence.

### 2.1 Tier A — core API / loader (host `RefBackend`)

Purpose: the ICD, loader interface, object lifetime, version and basic copy
semantics. Candidate families:

- `dEQP-VK.api.info.*` — instance/device properties and extension enumeration;
- `dEQP-VK.api.version_check.*` — API version negotiation;
- `dEQP-VK.api.object_management.*` — object create/destroy/lifetime;
- `dEQP-VK.api.copy_and_blit.core.buffer_to_buffer` — the buffer path;
- `dEQP-VK.api.smoke.*` — smoke initialization where the case exists;
- `dEQP-VK.compute.basic.*` — simple compute dispatch with storage buffers,
  including `vkCmdDispatchIndirect` with arguments below the advertised
  `maxComputeWorkGroupCount`;
- `dEQP-VK.subgroups.shuffle.compute.subgrouprotate_*` and
  `dEQP-VK.subgroups.shuffle.compute.subgroupclusteredrotate_*` — bounded
  `VK_KHR_shader_subgroup_rotate` (spec version 2) compute coverage for the
  advertised `shaderSubgroupRotate`/`shaderSubgroupRotateClustered` features,
  excluding `double`/`dvec*` (Float64 is not advertised) and
  `_requiredsubgroupsize` cases (fixed-32 `VK_EXT_subgroup_size_control` is
  now advertised but these probes are not part of the tracked run).
  These cases are **not** added to the checked-in tracked list until a pinned
  dEQP run records their results; no CTS pass is claimed here;
- indirect draw cases in `dEQP-VK.draw.*` that use
  `vkCmdDrawIndirect`/`vkCmdDrawIndexedIndirect` and stay at or below
  `maxDrawIndirectCount = 65535` with `instanceCount = 1` (instancing is not
  advertised);
- `dEQP-VK.ssbo.*` — storage-buffer read/write cases;
- `dEQP-VK.descriptor_indexing.*` — the implemented fixed/variable-count
  storage-buffer descriptor-array, partial-binding and update-after-bind slice
  (runtime and image arrays are not advertised and their cases stay out);
- `dEQP-VK.binding_model.buffer_device_address.*` — bounded G5.xb
  `PhysicalStorageBuffer` scalar/vector compute load/store slice on both
  RefBackend and the RTL SimBackend (atomics, pointer arithmetic/comparison,
  pointer phis and graphics BDA are rejected loudly and are not claimed);
- `dEQP-VK.pipeline.*.compute.*` — compute pipeline creation/binding subset;
- `dEQP-VK.glsl.texture_gather.*` — bounded `shaderImageGatherExtended`
  gather subset: 2D/2D-array non-sparse/non-AMD `basic`, `base_level`,
  `filter_mode`, `offsets`/`offset`/`offset_dynamic` and `swizzle` cases for
  `rgba8` and `depth32f` (including DrefGather on D32), plus the Cube
  (`basic.cube.{rgba8,depth32f}`) `basic`/`filter_mode`/`size_pot`/
  `size_npot`/`no_corners`/`texture_swizzle`/`compare_*` cases
  (CubeArray coverage is verified by compiler/differential tests; the local
  glsl.txt has no cube-array gather leaves).  `rgba8ui`/`rgba8i` feasibility and
  sampled `base_level` (baseMipLevel > 0) views are now covered by the
  multi-mip integer and sampled-view slices; sparse variants and AMD
  bias/LOD variants remain excluded.  Candidate cases only until a pinned
  dEQP run records results;
- `dEQP-VK.glsl.atomic_operations.{add,exchange,min,max}_float32_compute{,_shared}`
  — bounded scalar float32 compute atomics for the advertised
  `VK_EXT_shader_atomic_float` / `VK_EXT_shader_atomic_float2` features:
  proposed candidate leaves are
  `add_float32_compute`, `add_float32_compute_shared`,
  `exchange_float32_compute`, `exchange_float32_compute_shared`,
  `min_float32_compute`, `min_float32_compute_shared`,
  `max_float32_compute`, `max_float32_compute_shared`
  (the local `vk-default/glsl.txt` also lists `*_compute_reference`,
  vertex/fragment/geometry/tessellation/mesh/task and float16/float64
  variants; only the 8 scalar float32 compute/compute_shared leaves are
  proposed for this bounded slice, and the `*_compute_reference` leaves stay
  out until their exact contract is checked against a pinned dEQP build).
  A bounded local RefBackend probe of all 8 leaves passed 8/8 after the
  disjoint-space load-sinking pressure retry; these remain candidate cases
  only until a pinned dEQP run records results and are not added to the
  checked-in tracked list; no CTS pass is claimed.
- `dEQP-VK.glsl.texture_functions.*` — bounded offset/projection plus
  `shaderResourceMinLod` breadth (non-sparse `textureoffset`,
  `texelFetchOffset`, `textureLodOffset`, `textureGradOffset`, `textureProj*`,
  `textureOffsetClamp`, `textureClamp*`, `textureGradClamp*`) on the host
  RefBackend and existing RTL-compatible TEX/TXL/TLD/TEX.GRAD/TEX.CUBE
  lowering; candidate cases only until a pinned dEQP run records results.
  `OpImageFetch`/`texelFetch` constant and dynamic non-integer Lod are
  accepted on 1D/1D-array/2D/2D-array/3D sampled images via `TLD` mip
  selection (`imm18=0x20|GPR`, signed per-lane i32 Lod, out-of-range code-3
  fault) on RefBackend and RTL. A bounded project-specific Cube/CubeArray
  integer `OpImageFetch` extension (integer `ivec3(layer,u,v)` flattened
  face/layer coordinate with explicit constant/dynamic i32 Lod through TLD
  selector 4; not a standard Vulkan/SPIR-V cube fetch form) executes on
  RefBackend, emulator and RTL TMU. Excluded/deferred: integer sampled multi-mip
  `vkCreateImage` cases (existing one-mip integer contract; nonzero fetch Lod
  on non-legacy single-mip integer formats rejects loudly), texel-buffer/multisampled fetch Lod,
  other cube/3D sampling forms outside the bounded slice, sparse cases, and
  `shaderResourceMinLod` feature forms outside the bounded sampled-image
  subset; legacy multi-mip RGBA8 integer sampled images, sampled views with
  `baseMipLevel>0`/`levelCount` subsets and `OpImageQueryLod` on bounded
  spatial coordinates are supported and covered by host/RTL probes rather
  than claimed as full CTS coverage; `imageCubeArray` is advertised/gated and
  cube/cube-array/3D gradient LOD selection is covered by host/RTL probes;
- `dEQP-VK.ycbcr.*` — bounded candidate coverage for the 8-bit 2/3-plane
  formats, core Vulkan 1.1 10/12/16-bit planar formats, the advertised
  `VK_EXT_ycbcr_2plane_444_formats` 2-plane 444 set, all eight single-plane
  packed 4:2:2 formats (8/10/12/16-bit G/B variants) and compatible
  single-plane plane views (format/query/subresource, conversion, filtering
  and plane_view groups); candidate cases only until a pinned dEQP run records
  results. Excluded/deferred: disjoint multi-planar bindings,
  explicit-forced chroma reconstruction, arrays/mips/cube/volume/attachment
  roles and companion single-plane sampling on the RTL backend (RefBackend
  only, RTL rejects the descriptor path loudly);
- `dEQP-VK.synchronization.*` — only the timeline/synchronization2 cases that
  match the advertised feature set.

Swapchain/WSI, sparse, multiview, tessellation, geometry, ray-tracing and video
families are excluded.

### 2.2 Tier B — Vulkan 1.3 graphics + general compute (`AURORA_VK_BACKEND=sim`)

Purpose: the RTL `SimBackend` executes the same graphics and general-compute
work as the advertised path. Candidate families:

- `dEQP-VK.draw.*` — primitive assembly, culling, viewport/scissor and
  top-left raster coverage, plus the bounded indirect draw/indexed-draw path
  (`maxDrawIndirectCount = 65535`, `instanceCount = 1`);
- `dEQP-VK.clipping.user_defined.*` — vertex-only bounded clip/cull distance
  subset (`clip_distance.vert.*`, `clip_cull_distance.vert.*`,
  `clip_distance_dynamic_index.vert.*`, `clip_cull_distance_dynamic_index.vert.*`
  without `_fragmentshader_read`; 32 leaves) after a pinned dEQP run records
  results. Fragment clip/cull reads, tessellation/geometry-stage groups and
  full-family sweeps stay out of scope;
- `dEQP-VK.rasterization.*` — fill rules, interpolation, depth/stencil and
  multisample coverage;
- `dEQP-VK.fragment_operations.*` — early-Z, depth bounds, stencil ops and
  blending;
- `dEQP-VK.pipeline.*.graphics.*` — graphics pipeline creation/binding;
- `dEQP-VK.pipeline.monolithic.input_assembly.primitive_restart.*` — bounded
  `VK_EXT_primitive_topology_list_restart` index-restart subset for
  point/line/triangle lists and line/triangle list-with-adjacency on both
  RefBackend and the RTL SimBackend (UINT8/UINT16/UINT32 `restart_all_*` and
  `restart_disabled_*` list cases, together with the already-supported
  strip/fan restart cases); `patch_list`/tessellation and geometry-dependent
  adjacency cases stay excluded, and candidate cases are not added to the
  tracked list until a pinned dEQP run records results;
- `dEQP-VK.texture.*` and `dEQP-VK.image.*` — sampled images, filtering,
  wrap modes and TEX/TLD paths, including the bounded RGBA8 UINT/SINT
  `usampler2D`/`isampler2D` `texelFetch`, explicit Lod and nearest implicit
  LOD subset (integer sampling is nearest-only with multi-mip packed ladders
  on legacy RGBA8 UINT/SINT/A8B8G8R8 aliases, no linear/trilinear filtering,
  anisotropy or compare; non-legacy integer formats stay single-mip; R8/R8G8 and wider
  integer formats use bounded generic descriptors (nearest single-mip/
  MSAA/block-texel only) and integer attachments are not advertised);
- `dEQP-VK.compute.*` — general compute dispatch, shared memory and barriers,
  including the bounded `vkCmdDispatchIndirect` path;
- `dEQP-VK.subgroups.shuffle.compute.subgrouprotate_*` and
  `dEQP-VK.subgroups.shuffle.compute.subgroupclusteredrotate_*` — the same
  bounded rotate subset executed on `AURORA_VK_BACKEND=sim` (8/16/32/64-bit
  integer, 16/32-bit float, bool scalar/vector; `double`/`dvec*` and
  `_requiredsubgroupsize` excluded), tracked as candidate cases until a pinned
  RTL dEQP run records results; the bounded candidate set now compiles and
  passes on host (including clustered 64-bit vectors through pressure relief);
- `dEQP-VK.ssbo.*` and `dEQP-VK.ubo.*` — storage/uniform buffer paths;
- `dEQP-VK.binding_model.buffer_device_address.*` — only the bounded G5.xb
  compute `PhysicalStorageBuffer` scalar/vector load/store slice (same
  RefBackend/RTL lowering; unsupported pointer arithmetic/atomics/graphics
  forms stay out of the subset);
- `dEQP-VK.descriptor_indexing.*` — the storage-buffer descriptor-array slice
  (the RTL descriptor-array test executes through the same LDC/SETP/MOV
  lowering);
- `dEQP-VK.synchronization.*` — timeline-semaphore/synchronization2 cases on
  the same queue submit path;
- `dEQP-VK.query_pool.*` — timestamp and bounded occlusion create/reset/
  results/availability/begin/end cases (pipeline-statistics creation is
  rejected loudly and those cases stay out of the subset; conditional
  rendering stays out);
- the dynamic-rendering cases that exercise `vkCmdBeginRendering`/
  `vkCmdEndRendering` with one colour + optional D32 depth attachment.

Graphics cases are dispatched through the RTL path and compared with the host
reference where the feature is labelled reference-only. Tensor/cooperative-
matrix cases are not run and are not reported as RTL results.

### 2.3 Synchronization subset (timeline semaphores)

`VK_KHR_timeline_semaphore` is advertised with `timelineSemaphore = VK_TRUE`
and `maxTimelineSemaphoreValueDifference = UINT64_MAX`; the device reports
Vulkan 1.3. The runnable subset that matches that claim is:

- `dEQP-VK.synchronization.semaphore.timeline.*` — host
  `vkSignalSemaphore`/`vkGetSemaphoreCounterValue`/`vkWaitSemaphores`,
  initial values, monotonic signalling, ALL/ANY waits, finite/zero timeout;
- `dEQP-VK.synchronization.timeline.submit.*` — core `vkQueueSubmit` with
  `VkTimelineSemaphoreSubmitInfo` and `vkQueueSubmit2` with
  `VkSemaphoreSubmitInfo`, wait-before-command / signal-after-command order,
  multiple submits chained in one call, binary/timeline mix in one set;
- `dEQP-VK.synchronization.basic.*` and `dEQP-VK.synchronization2.*` cases
  that only use the implemented ordered fence/semaphore and barrier model.

Excluded from the timeline subset: sparse/external semaphore import and
export, swapchain/display semaphores, device-group semaphores, and any case
that expects an asynchronous queue-side wait to remain pending after
`vkQueueSubmit` returns (submission is synchronous here; a wait for a value no
submission can reach fails with `VK_ERROR_DEVICE_LOST` after a 10 s cap). A
binary semaphore passed to a timeline-only entry point, a non-zero binary
`VkSemaphoreSubmitInfo` value, a missing `VkTimelineSemaphoreSubmitInfo`, or a
non-advancing signal value is a loud failure, not an accepted no-op. These
rules are covered by the host `timeline_semaphores` CTest; the same executable
runs as `timeline_semaphores_sim` with `AURORA_VK_BACKEND=sim`, where each
signal is acknowledged by a real CP `FENCE` before the counter is published.

### 2.4 Explicitly out of scope

- Full Vulkan CTS conformance, robustness/stress suites and CTS for
  capabilities that are not advertised.
- Tensor cores, `MMA.*`, `VK_KHR_cooperative_matrix`, FP8/TF32/INT4 tensor
  formats and LLM acceleration (legacy code, not a product feature).
- Display/WSI/swapchain, presentation, sparse resources, multiview,
  tessellation, geometry, ray tracing, mesh/task shaders, video, Vulkan SC,
  GLES.
- Performance, thermal, power and silicon claims.
- Any test that requires a feature the ICD reports false; those cases are
  removed from the subset, not marked expected-failure.

## 3. Expected-failure policy

The tracked list is [`conformance/expected-failures.txt`](conformance/expected-failures.txt).
It is currently **empty**: no CTS run has produced a failure, and an empty list
must not be read as "zero failures".

Format, one entry per line:

```
<case pattern> | <reason> | <owner> | <upstream issue or decision id> | <expiry: commit or release tag>
```

Rules:

1. An entry is allowed only for a real, reproducible failure with a filed
   issue (ICD bug, dEQP bug, or a documented unsupported-feature decision).
   "Known failure" without a reason, an owner and an issue is rejected.
2. A failure not listed is a gate failure. An expected failure that
   unexpectedly passes is reported; `--strict` makes it a gate failure so the
   stale entry is removed in the same change.
3. Wildcards must not hide more than one test family or an unbounded set. The
   harness rejects `*`, `dEQP-VK.*`, and a wildcard entry that matches cases
   from more than one second-level family.
4. Every entry has an expiry (a date, next release or a commit). An expired
   entry is a harness error until re-justified or removed.
5. A feature that is not advertised must not appear as an expected failure;
   remove the case from the subset instead.
6. The list is checked in. Results logs are artifacts, not source: record the
   manifest/log path and hash, not a hand-written "PASS" table.

These rules are enforced by `tests/cts/run_cts.py`, not by convention:

| Condition | Result |
|---|---|
| tracked `Fail` / `NotSupported` / `QualityWarning` / `InternalError` / `Timeout` / `Crash` | `unexpected-failure` → FAIL |
| the same status with a valid expected-failure entry | `expected-failure` → does not fail |
| tracked case missing from dEQP output | `not_run` → FAIL |
| duplicate/conflicting result line for a tracked case | `parse_errors` → FAIL |
| dEQP process exits non-zero even if reported cases passed | policy error → FAIL |
| pinned SHA-256 does not match supplied `deqp-vk` | harness/configuration error (exit 2) before cases run |
| expected entry matches no run case | reported as unused |
| expected entry matches a passing case | `unexpected-pass` reported; `--strict` fails |
| validation-layer error | FAIL even if every case passed |
| no `deqp-vk` binary | SKIP (exit 77), never PASS |
| invalid/expired/over-broad expected entry | harness error (exit 2) |

No expected failure may be used to claim conformance. The release gate remains
`SKIP` until the tracked subset has a real result with no unexplained failure.

## 4. Running it when dEQP is available

dEQP is external and is **not** vendored or downloaded by this repository.
The operator supplies a pinned build; the gate never fetches one.

### 4.1 Build (external, one-time)

Use a pinned dEQP revision and record its commit hash in the run manifest.

```sh
# External checkout, not part of the Aurora tree.
git clone https://github.com/KhronosGroup/VK-GL-CTS.git external/vk-gl-cts
git -C external/vk-gl-cts checkout <pinned-sha>
python3 external/vk-gl-cts/external/fetch_sources.py

cmake -S external/vk-gl-cts -B external/vk-gl-cts/build \
      -DDEQP_TARGET=default -DCMAKE_BUILD_TYPE=Release
cmake --build external/vk-gl-cts/build --target deqp-vk -j"$(nproc)"
```

Validation layers are also external. Install `VK_LAYER_KHRONOS_validation`
for the pinned loader; treat every validation error as a failure.

### 4.2 Run the tracked subset

The harness is the supported entry point; it passes the checked-in list one
case at a time, so there is no wildcard expansion and no silent "the family
did not exist" pass.

```sh
export DEQP_VK_BIN=/path/to/pinned/vk-gl-cts/build/external/vulkancts/modules/vulkan/deqp-vk
# Optional strict binary pin (64 hex SHA-256); a mismatch exits 2 without running:
export DEQP_VK_BIN_SHA256=<pinned-sha256>
ICD="$PWD/build/vulkan/aurora_icd.x86_64.json"

# Tier A: host RefBackend (22 tracked cases)
python3 tests/cts/run_cts.py --backend host --icd "$ICD" --out build/cts/host

# Tier B: RTL SimBackend (21 tracked cases); needs a fresh aurora_sim
python3 tests/cts/run_cts.py --backend sim --sim build/obj_dir/aurora_sim \
    --icd "$ICD" --out build/cts/sim

# Both sections in one report.  If the sim is absent the sim section is not
# run and the harness exits 77/SKIP: passing host cases do not turn the row
# into a pass.
python3 tests/cts/run_cts.py --backend all --out build/cts/all
```

`--deqp PATH` overrides `DEQP_VK_BIN`. `--deqp-sha256 HASH` (or
`DEQP_VK_BIN_SHA256`) pins the supplied binary: a malformed pin or a SHA-256
mismatch is a harness/configuration error (exit 2) and no dEQP case runs. The
runner also accepts the documented external checkout path as a last resort
(`external/vk-gl-cts/build/external/vulkancts/modules/vulkan/deqp-vk`), but an
explicit `--deqp`/`DEQP_VK_BIN` is authoritative: a typo is a SKIP, not a
silent fallback to another CTS build.  When no binary is supplied the report
records `external_blocker = {dependency: DEQP_VK_BIN, status:
external-blocked, conformance_claim: false}` and exits 77; every report also
carries top-level `conformance_claim: false` because this is a tracked subset
harness, never a full conformance verdict. `--deqp-arg` forwards an extra option to
the pinned binary. The default invocation uses a `--deqp-caselist-file` trie
and selects the ICD through `VK_ICD_FILENAMES`, because dEQP-VK 1.3.9.2
rejects repeated `--deqp-case` options and the older `--deqp-vk-icd` switch;
it enables the watchdog and crash handler but does not force validation-layer
enablement (pass `--deqp-arg=--deqp-validation=enable` when layers are
installed). If the pinned build does not accept an option, the run is a FAIL,
not a silently narrowed command. A non-zero dEQP process exit or
duplicate/conflicting per-case result lines are failures, not passes.

Exit codes: `0` PASS, `1` FAIL, `2` harness/configuration error (including a
pin mismatch), `77` SKIP (no binary, or a requested backend that could not
run).

The 18 harness self-tests prove the parser and policy without a real CTS
binary (including pin match/mismatch, invalid pin format, non-zero exit and
duplicate conflicting results):

```sh
python3 -m unittest tests.cts.test_run_cts
# CTest: cts_deqp_api uses the same harness and SKIPs (77) without DEQP_VK_BIN
ctest --test-dir build/vulkan -R '^cts_deqp_api$'
```

### 4.3 Report and result handling

The harness writes `report.json` (`aurora-cts-report/1`) plus the raw
`deqp-<backend>.log` and `TestResults-<backend>.qpa` under `--out`. The report
contains the binary path/SHA-256, `deqp.expected_sha256`/`pin_checked`/
`pin_match`, cases-file and expected-failure hashes, the exact command and
environment, per-case status, counts (including `validation_errors`/
`parse_errors`), expected-failure matches, unexpected passes and validation
errors.

1. Keep the report, QPA log and exact command line under
   `build/cts/<timestamp>/` (git-ignored). Record the path, SHA-256, dEQP
   revision, ICD revision, loader/layer versions and backend.
2. The harness compares every non-pass result with
   [`conformance/expected-failures.txt`]. Every failure must be listed; every
   listed failure that passes is reported (and fails under `--strict`).
3. A validation-layer error is a failure even if the case reports pass.
4. A watchdog timeout or crash is a failure unless it is an already listed,
   reproducible driver bug with an expiry.
5. An expected failure that has expired, or a wildcard that spans families, is
   a harness error before any case runs.
6. Update [`17-release-gate.md`](17-release-gate.md) only from a real report;
   the `deqp-vk-api`/`deqp-vk-sim` rows stay `SKIP` until then. A SKIP is not
   a pass, and the presence of the harness is not a CTS result.

## 5. Current status and V5 gap

| Item | Current |
|---|---|
| dEQP-VK binary | not vendored or downloaded by the gate. Two ignored local checkouts were used only for diagnostics: (1) tag `vulkan-cts-1.3.9.2`, commit `24c1b14`, with a local-only API-version-graph compatibility patch so the system Vulkan loader (1.4.341) is accepted, rebuilt binary SHA-256 `730ea1e3…3a2c4`; (2) official `vulkan-cts-1.1.6.3`, commit `90b2d2a9` (`external/vk-gl-cts/build/.../deqp-vk`, SHA-256 `0d16d054…f2238`), unpatched. The 1.1.6.3 binary cannot accept the 1.4.341 loader for `api.version_check.version` (environment-only failure) and contains only 412 of the 729 tracked host leaves. Without a binary `run_cts.py` emits `CTS: SKIP external-blocked` (exit 77) |
| CTS harness | `tests/cts/run_cts.py`; tracked 750 official 1.3.9.2 cases in the Vulkan 1.1 profile (729 host, 21 fast RTL sim); archived Vulkan 1.3 list 817 cases (796 host, 21 sim); caselist-file trie + `VK_ICD_FILENAMES`; 18 self-tests pass with the fake stub; optional SHA-256 pin (`--deqp-sha256`/`DEQP_VK_BIN_SHA256`) enforced before cases run |
| CTS result | **bounded tracked-subset PASS** in local compatibility runs: RefBackend Vulkan 1.1 profile **729/729 PASS** on the tracked 1.3.9.2 selection (expanded API/copy/blit, draw/raster/culling/scissor, dynamic rendering, render-pass attachment matrix, D16/RGBA32F/BGRA8 formats, descriptor indexing, RowMajor BDA, dynamic state/wideLines, sync/timeline/event/query, compute/SSBO, graphics uniform-block, entry/exit point and image query/layout/transfer/atomic coverage), RTL SimBackend **21/21 PASS** on the fast selection (API/format/feature queries, object management, buffer copies, empty compute/zero-workgroup dispatch, device/host events and binary semaphores). Official 1.1.6.3 local diagnostic runs: the tracked-selection intersection available in 1.1.6.3 was **411/412 PASS**, with only the environment mismatch `api.version_check.version` (loader 1.4.341 vs 1.1.6.3 CTS); targeted 1.1.6.3 probes on the bounded features included depth/stencil-resolve **830 pass / 0 fail / 46 NotSupported** (geometryShader-required cases), subgroup compute **1,314 pass / 0 fail / 93 NotSupported**, and multiview **228 pass / 0 fail / 32 NotSupported**. `conformance_claim=false`; this is not a full Vulkan conformance verdict. Full 256x256 graphics draw cases are tracked on host but omitted from the RTL sim selection because the default `-O0` Verilator model cannot finish them in practical wall time; RTL graphics remains covered by the repository's own graphics differentials. Validation layers are not installed. |
| Expected-failure list | empty; all currently tracked cases pass on their selected backend |
| Validation layer | `VK_LAYER_KHRONOS_validation` is not installed in this environment; validation-layer-clean runs remain a gap |
| CTest | 366 configured entries (210 `SKIP_RETURN_CODE` rows for optional simulator/special-build/CTS and legacy cooperative-matrix memory-model prerequisites): host/API/compute/graphics/texture rows pass, targeted RTL rows pass on the simulator, and `cts_deqp_api` SKIPs without a compatible pinned binary (passes the 729-case tracked Vulkan 1.1 host subset when `DEQP_VK_BIN` points at the local 1.3.9.2 compatibility binary; archived 1.3 list 796 host cases); the unpatched 1.1.6.3 binary has only 412 of those leaves and fails the environment-only version check, so it is used only for targeted 1.1.6.3 probes, not the 729 case subset. See `docs/06-verification.md` as the measured authority; `run_cts.py --api-version 1.3` selects the archived 1.3 list |
| LLVM compiler gate | 4/4 compiler entries pass with LLVM 18 `opt` |
| Cube/cube-array explicit-Lod depth compare | Cube/CubeArray `OpImageSampleDrefExplicitLod` constant/dynamic nonzero Lod lowers through the existing class-5 `TEX.CUBE` compare encoding with per-level synthesized isotropic face-local gradients (`ra+2..ra+5`), compare reference in `rc`, direction in `ra+0/1/6` and clamped cube index in `ra+7`; constant Lod 0 keeps legacy cube `TEX`. Offsets, Sample, projection and raw cube compare+TXL remain loud rejects; non-cube explicit-Lod depth compare uses native compare `TXL` (separate row); no new ISA/descriptor/RTL change. Host `test_llvm_compiler`/`test_textures` cube probes, Python `tests.test_tld_lod` 16/16 and standalone TMU `TEX.CUBE` explicit-Lod cases PASS (`cycles=74653, PASS all checks`); fresh default build/ABI/contracts exact; RTL validation is the standalone TMU bench (no RTL source change) and no full RTL cube graphics differential was run due to O0 throughput; no full CTS claim |
| SFLOAT/RGBA32F blend + wide secondary MRT | Bounded 1× binary32 float colour blending on RGBA32F and SFLOAT targets (R16F/R16G16F/RGBA16F/R32F/R32G32F) for factors 0..14 with ADD/SUBTRACT/REVERSE_SUBTRACT/MIN/MAX, exact 0/1/UNORM-constant handling and RNE binary16 encode, plus a two-line 128-byte 1× fragment record carrying four 16-byte per-target source slots for 1× mixed-width 8/16-byte secondary MRT targets (RGBA16_UNORM/RGBA16F/RGBA32F, including two RGBA32F targets). MSAA float blend, dual-source SRC1 float factors, MSAA secondary wide targets, batched multi-target wide clears, RGBA32F logicOp and wide/atomic/early-Z combinations fault 3/reject loudly; default 134-port ROP ABI/MMIO unchanged. Standalone ROP bench 214/214 jobs PASS, Python ROP model/release-gate 173 tests PASS, host `test_graphics` ROP_FORMATS 31 dumps PASS and `test_vk11_formats_color`/`test_core_raster_rop` PASS; fresh default build ABI/contracts exact (`851.632 s`, Verilator 312.753 MB/77 modules -> 288.260 MB/366 files, 2,898.859 MB alloc); RTL SimBackend `AURORA_VK_ROP_FORMATS` differential **PASS: 31/31 dumps byte-identical to RefBackend (22,336 bytes, 0 differences, 25 real RTL draws/rasters/shades, 56 ROP events)** after removing the record-time RTL float-blend rejection; no full CTS claim |
| Graphics | RTL triangle/cube and TEX/TLD paths via the ICD and `tests/graphics/`/`tests/run_tex_sim.py`; host graphics/texture/MSAA CTests; no CTS result |
| Clip/cull distances | `shaderClipDistance`/`shaderCullDistance` advertised with limits 8/8/8; vertex-only `gl_ClipDistance`/`gl_CullDistance` staged, clipped/interpolated and culled on host RefBackend and RTL PrimitiveAssembler (`clip_distance_host`/`clip_distance_rtl`, `test_primitive_assembler_model`); fragment reads and >8/combined>8 reject loudly; bounded local `clipping.user_defined` leaf proposal (32 host leaves: `clip_distance.vert.1..8`, `clip_cull_distance.vert.*`, and the matching `*_dynamic_index.vert.*` groups without `_fragmentshader_read`) is not yet in the pinned tracked list and has no CTS result |
| Layered framebuffers | Non-multiview 2D/2D_ARRAY layered render-pass and dynamic rendering (inline and bounded secondary command buffers) with `maxFramebufferLayers = 256` (per-layer clear/load/store and colour/depth-stencil resolve loops, base-layer offsets, default relative layer-0 draws, primary layerCount governing shader Layer routing/out-of-range discard/fragment gl_Layer/per-layer RTL ROP jobs, deferred secondary clear-attachment layer validation, loud mismatch rejection). `shaderOutputLayer` and `VK_EXT_shader_viewport_index_layer` are advertised and gated: vertex `BuiltIn Layer` routes primitives to relative layers, fragment `BuiltIn Layer` input stages the selected layer, existing layouts are preserved, and unsupported stages/multiview combinations reject loudly. Host tests, 8-dump ViewportIndex/Layer RTL differential, 16-dump layered/multiview RTL differential (0 diffs), 10-dump secondary (depth delta ≤1) and 20-dump dynamic-secondary (depth delta ≤1) differentials pass (`docs/06` §82/§97/§104); official `shader_layer`/`shader_viewport_index` host probes pass 12/12. Dynamic multiview secondaries and RTL `EarlyFragmentTests`+shader Layer+D32 scratch depth remain loud rejects; no full CTS result |
| Bounded cube/cube-array integer OpImageFetch (project extension) | Bounded project-specific `OpImageFetch` on Cube/CubeArray sampled images (not a standard SPIR-V/GLSL form: standard `Dim=Cube` `OpImageFetch` is invalid) accepts integer `ivec3(layer,u,v)` flattened face/layer coordinates with explicit constant/dynamic i32 Lod and lowers through class-5 TLD selector 4 (`ra+0/1` signed u/v, `ra+2` selector 4, `ra+6` flattened face/layer, `ra+3` descriptor, optional Lod via `imm18=0x20|GPR`). Cube/CubeArray float multi-mip/cube-array, integer UINT/SINT raw words, BC1 and D32 raw depth execute on RefBackend and RTL TMU with loud code-1 selector/offset/Sample rejection and code-3 layer/u/v/Lod bounds faults; no new ISA/MMIO/ABI. Host `test_llvm_compiler`/`test_textures` cube probes, Python `tests.test_tld_lod` 10/10 emulator tests and standalone TMU cube cases pass; fresh default build ABI/contracts exact; RTL SimBackend cube-only run executed four positive cube fetch compute kernels (1,001 cycles each) and the ConstOffset reject, while the full 9-case cube graphics RTL differential was not completed (O0 throughput) and no full CTS claim is made |
| Depth clip enable + EDS3 dynamic depth-clip states | Advertised `VK_EXT_depth_clip_enable` at spec version 1 with `depthClipEnable=TRUE`, dependency metadata, feature query and direct/nested device-create gating; static `VkPipelineRasterizationDepthClipStateCreateInfoEXT` on rasterization pNext validates flags/boolean/duplicate/unknown/extension/feature gating and maps explicit `depthClipEnable` onto the shared host/RTL depth-clamp path (explicit state controls clipping; absent structure keeps core `depthClampEnable` semantics). EDS3 advertises `extendedDynamicState3DepthClipEnable`/`extendedDynamicState3DepthClipNegativeOneToOne=TRUE` with device/pipeline gating, `vkCmdSetDepthClipEnableEXT`/`vkCmdSetDepthClipNegativeOneToOneEXT`, snapshots, reset/secondary and draw-time consumption; composes with `negativeOneToOne`/viewport depth mapping. No RTL source/MMIO/ABI change. Host tests PASS; RTL SimBackend EDS3 differential PASS (17 dumps / 2,176 bytes / 0 differences, 16 RTL draws/rasters, 13 shades, 32 ROP events; static/dynamic depth-clip and composition pairs verified); no full CTS claim |
| `VK_EXT_depth_bias_control` | Spec 1 advertised with all four `VkPhysicalDeviceDepthBiasControlFeaturesEXT` bits (`depthBiasControl`, `leastRepresentableValueForceUnormRepresentation`, `floatRepresentation`, `depthBiasExact`), dependency metadata, feature/extension query and direct/nested gating; static `VkDepthBiasRepresentationInfoEXT` on rasterization pNext and dynamic `vkCmdSetDepthBias2EXT` with sType/duplicate/unknown/boolean/enum/feature validation and snapshots/reset/secondary handling; `FORMAT_EXT`/`FORCE_UNORM_EXT`/`FLOAT_EXT` + `depthBiasExact` execute in shared ICD depth-bias staging on RefBackend and RTL SimBackend with absent/core behavior bit-exact and no RTL source/MMIO/ABI change. Host `host tests PASS (`test_depth_bias`, `test_extensions` 80 advertised, `test_conformance`, `test_dynamic_state_ext`, `test_dynamic_state_eds3`, `test_msaa_breadth`, `test_clip_distance`, `test_vk11_formats_color`, `test_formats_layout`, `test_ycbcr`, `test_textures`, `test_graphics` default + `AURORA_VK_DEPTH_BIAS_CONTROL=1` 14 dumps + depth-clip regression 60 dumps)`; RTL targeted `RTL `test_conformance` PASS (`PASS (RTL backend)`), `test_graphics` `AURORA_VK_DEPTH_BIAS_CONTROL=1 AURORA_VK_GRAPHICS_SIZE=8` RTL SimBackend PASS (14 dumps: colour byte-identical, depth within one 24-bit step/two binary32 ULPs) and targeted RTL harness verified static/dynamic/4x MSAA depths within 4e-7; full 16x16 `test_graphics` RTL mode/`run_depth_bias_rtl.py` not claimed`; no full CTS claim |
| Depth clip control (`VK_EXT_depth_clip_control`) | Advertised at spec version 1 with `depthClipControl=TRUE` and dependency metadata, feature query and direct/nested device-create gating. Static `VkPipelineViewportDepthClipControlCreateInfoEXT::negativeOneToOne` executes on host RefBackend and RTL SimBackend: near clip plane `z >= -w`, far `z <= w`, NDC z `[-1,1]` mapped to `[0,1]` before viewport `minDepth`/`maxDepth`, point/line/triangle clipping, depth test/write/clear and 4x MSAA depth resolve; RTL reuses `ASM_DEPTH_CLAMP` bit1/script depth bit1 with no new MMIO/port/ABI and defaults bit-exact. Host `test_extensions`/`test_conformance`/`test_graphics` (`AURORA_VK_DEPTH_CLIP_CONTROL=1`, 40 colour/depth dump files)/`test_dynamic_state_eds3`/`test_depth_bias`/`test_clip_distance`/`test_msaa_breadth`/`test_dynamic_rendering_resolve` and Python primitive-assembler model PASS; RTL SimBackend differential PASS (60 dumps / 15,360 bytes, colour byte-identical, depth within 1.5 24-bit steps except four clipped-crossing dumps within one Q16.16 depth LSB + 1.5 steps (worst 9.000e-06), 34 RTL draws/rasters, 24 shades, 116 ROP events); no full CTS claim |
| Narrow shadow DrefGather + depth view swizzle | Bounded `OpImageDrefGather` covers R8_UNORM, R16_UNORM, D16_UNORM and D32_SFLOAT 2D/2D-array/Cube/CubeArray shadow images through the raw-depth B1 TLD path across RefBackend, emulator and RTL TMU (R8/R16/D16 zero-extended raw integer channel 0, D32 raw F32 bits, G/B=0, A=1.0). Compiler `@aurora.texture_format` LDC query, UNORM round-half-up clamp01 reference quantisation, exact integer-domain / ordered IEEE D32 compare ops, format-specific border depth, and non-identity depth view swizzle applied to the scalar compare result after raw-depth TLD bypass (raw-depth TLD no longer applies descriptor swizzle). No new ISA opcode/MMIO/descriptor/ABI/format IDs. Host `test_llvm_compiler` PASS (all-op execution, quantisation boundary, border-white, non-identity depth swizzle, volume negative), Python `tests.test_tld_lod` 19/19 PASS, standalone TMU `cycles=74951` PASS; RTL validation is the standalone `tests/tmu` TextureUnit RTL bench plus fresh default build/default contracts; no full RTL `run_tex_sim.py` gather differential was run; no full CTS claim |
| RTL generic-format texture parity | Bounded generic-format decoder across RefBackend/Python emulator/RTL TMU covers additive TMU descriptor IDs `128..163` (IDs 164/165 packed UFLOAT and ID 166 RGBA10x6 follow in the next rows): generic 4x/8x `sampler2DMS` sample-index fetch for supported packed/UNORM/SNORM/UINT/SINT/SFLOAT colour formats beyond legacy RGBA8 and block-texel views (`R16G16B16A16*`, `R32G32*`, `R32G32B32A32*` raw 64/128-bit texel views over size-compatible compressed/raw images); IDs `154..163` add R8_SNORM, R8G8_UNORM/SNORM, canonical R8G8B8A8_SNORM/A8B8G8R8_SNORM, non-compare R16_UNORM, R16_SNORM, R16G16_UNORM/SNORM and R16G16B16A16_UNORM/SNORM with exact SNORM decode and 3-bit kind metadata. Legacy magic encoding, IDs `0..127` and compare-enabled R16_UNORM shadow ID 13 are unchanged; unsupported generic RTL forms (linear/aniso/trilinear, multi-mip, volume, min/max reduction) reject/fault loudly code 1; 2D-array/cube/cube-array nearest single-mip support follows in the generic-array/cube row. Host `test_msaa`/`test_maintenance123`/`test_vk11_formats_color`/`test_conformance`/`test_extensions`/`test_textures`/`test_llvm_compiler` PASS; standalone TMU bench PASS (`cycles=74653, 1,375 insts, 794 TLD/28 TXL`, cache 91/shared cache 6,659); fresh default RTL build exit 0 (`851.632 s`, Verilator 312.753 MB/77 modules -> 288.260 MB/366 files, 2,898.859 MB alloc), ABI `L2 275/GpuMcu 240/CP 439/ROP 134/CU 238`; RTL SimBackend `run_maintenance123_rtl.py` PASS `17 dumps/10,208 bytes/0 diffs, 14 RTL compute dispatches/3 draws` and `AURORA_VK_MSAA_ONLY=fetch` `generic MSAA fetch was not rerun across all 19 formats (the six-format 12-check run covered IDs 128..153; IDs 154..163 are covered by standalone TMU MSAA decode tests and RTL block-texel checks)`; default contracts exact (`1018/6138/3066`, G3 297/max_pending 2, L1 410/306/1064); no full 366-row CTest host sweep rerun; no full CTS claim |
| Packed UFLOAT generic RTL parity | Additive generic TMU descriptor IDs 164 (`B10G11R11_UFLOAT_PACK32`) and 165 (`E5B9G9R9_UFLOAT_PACK32`) share exact packed unsigned-float component decode (zero/subnormal/+inf/canonical NaN/alpha 1.0) across RefBackend, Python emulator and RTL TMU; ICD maps supported sampled/MSAA descriptors to IDs 164/165 on the bounded nearest single-mip 2D/2D-array/cube/cube-array/MSAA path, and RTL rejects linear/anisotropy/trilinear/multi-mip/volume/min-max reduction loudly; IDs above 165 and legacy magic stay RefBackend-only. Host `test_textures` default and `AURORA_VK_PACKED_UFLOAT_ONLY=1` PASS (both formats nearest 2D TEX 64/64 and 2D TLD 16/16 exact, edge words and host linear sample exact), `test_vk11_formats_color`/`test_msaa` PASS, Python `tests.test_tex_minmax` 7/7 PASS (no new test methods); standalone TMU bench PASS (`cycles=76131, 1,428 insts, 811 TLD/28 TXL`, cache 91/6,659); RTL SimBackend `AURORA_VK_BACKEND=sim AURORA_VK_PACKED_UFLOAT_ONLY=1` PASS (64/64 TEX, 16/16 TLD exact both formats; linear and anisotropic RTL samplers rejected `VK_ERROR_FEATURE_NOT_PRESENT`); fresh isolated-worktree default RTL build exit 0 (`626.781 s`, Verilator 312.803 MB/77 modules -> 288.304 MB/366 files, 2,900.098 MB alloc), ABI `L2 275/GpuMcu 240/CP 439/ROP 134/CU 238`, smoke/G3/L1D/L1I/L2 contracts exact; no full CTS claim |
| `VK_EXT_rgba10x6_formats` | Spec 1 advertised with `formatRgba10x6WithoutYCbCrSampler=TRUE`, dependency metadata, direct/nested device gating and `VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16` 8-byte packed 4x10-bit UNORM format/layout/copy/query support (sampled/transfer/blit-source only). Sampled use without YCbCr conversion requires the feature; RefBackend nearest/linear exact and RTL additive generic TMU ID 166 nearest single-mip 2D/2D-array/cube/cube-array TEX/TLD + 2D 4x/8x sampler2DMS; unsupported roles/shapes/copies and RTL generic linear/aniso/trilinear/multi-mip/volume forms reject loudly. Host `host tests PASS (`test_extensions` 79 advertised, `test_conformance`, `test_formats_layout`, `test_ycbcr`, `test_textures` default + `AURORA_VK_RGBA10X6_ONLY=1`, `test_vk11_formats_color`, `test_msaa`; Python `test_tex_minmax` 7/7; standalone TMU `cycles=76675`, 606 faults, all checks PASS)`; standalone TMU PASS (`cycles=76675 ... faults=606`); fresh default RTL build Verilator wall **899.351 s** (`elab=15.847`, `cvt=42.884`, `bld=815.852`; 312.795 MB sources in 77 modules -> 288.308 MB in 366 C++ files; 2,899.078 MB alloc); RTL SimBackend `AURORA_VK_BACKEND=sim AURORA_SIM=build/obj_dir/aurora_sim AURORA_VK_RGBA10X6_ONLY=1 AURORA_VK_GRAPHICS_SIZE=16 build/vulkan_final/test_textures` PASS (nearest 2D TEX 64/64 exact, 2D TLD 4/4 exact, 4x and 8x sampler2DMS TLD exact; linear/anisotropic/trilinear/min-reduction samplers loudly rejected `VK_ERROR_FEATURE_NOT_PRESENT`; real RTL kernels at 2,025/4,073 cycles); `test_conformance` with `AURORA_VK_BACKEND=sim` PASS (`test_conformance: PASS (RTL backend)`); no full CTS claim |
| `VK_EXT_image_sliced_view_of_3d` + bounded 3D storage images | Spec 1 advertised with dependency `(VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1` and `imageSlicedViewOf3D=TRUE`, direct/nested device gating with extension/boolean validation; `VkImageViewSlicedCreateInfoEXT` requires a 3D image and `VK_IMAGE_VIEW_TYPE_3D` view, one mip level, `sliceOffset <` baseMip-adjusted effective depth, non-zero/`VK_REMAINING_3D_SLICES_EXT` `sliceCount`, overflow-safe range, duplicate/unknown pNext rejection; resolved slice fields apply only to `STORAGE_IMAGE` descriptors (base shifted by `sliceOffset*sliceSize`, depth=`sliceCount`) and are ignored for sampled/other descriptors. Bounded 3D storage images (`image3D`/`uimage3D`/`iimage3D`) execute across the existing seventeen storage formats with `ivec3` coordinates, `OpImageRead`/`Write`/`QuerySize` (3 components)/`QueryLevels`, depth in the upper 32 bits of the 32-byte descriptor flags word (`0x1c`, existing offsets unchanged), Z guards and RefBackend/RTL shared guarded `LDG`/`STG` path. 3D `OpImageTexelPointer`/atomics, 3D storage descriptor arrays and multi-mip/multisampled forms reject loudly; no new RTL/ISA/MMIO/ABI port. Host `test_extensions`/`test_info_metadata` PASS (84 advertised extensions), `test_conformance` PASS (`feature/view gating verified`), `test_textures` PASS (R32_UINT/RGBA8_UINT 3D query/read/write/OOB and sliced W/offset/remaining probes), `test_maintenance123`/`test_llvm_compiler`/`test_compiler`/`test_robustness2`/`test_vk11_formats_color`/`test_formats_layout` PASS; RTL SimBackend `run_integer_rtl.py` PASS (0 byte diffs; 16 kernels including six 3D probes at 3,049 cycles each), `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,212 bytes/0 diffs), `run_maintenance123_rtl.py` PASS (15 compute dispatches / 4 draws; 17 dumps / 10,208 bytes, 0 differences); no RTL hardware source change (shared fresh default build/contracts from §124); no full CTS claim |
| `VK_EXT_mutable_descriptor_type` | Spec 1 advertised with dependency metadata `VK_KHR_maintenance3` or Vulkan 1.1 and `mutableDescriptorType=TRUE`, direct/nested device gating with extension/boolean validation; `VkMutableDescriptorTypeCreateInfoEXT` layout/pool validation (layout mutable bindings require non-empty explicit unique allowed lists, non-mutable require empty/absent; pool mutable sizes explicit/no-list universal with subset matching, disjoint/equal overlap and mixed/partial-overlap rejection; nested/invalid/unsupported enums, dynamic buffers, inline uniform blocks, bad pointers/counts, duplicate/unknown pNext reject). Active concrete-type tracking across concrete descriptor writes/type changes/null descriptors, copies between mutable/typed with VUID 04612/04613/04614 validation and per-element type propagation, descriptor arrays/variable counts, pool charge/return on free/reset, consecutive binding spans and runtime consuming-type validation for compute/graphics on RefBackend and RTL SimBackend; per-spec mutable update templates (VUID 04615) and push mutable layouts (VUID 04591) reject. No RTL/ISA/TMU/MMIO/ABI change or CTest rows. Host `test_descriptors11`/`test_extensions`/`test_conformance`/`test_maintenance123`/`test_robustness2`/`test_g5_residual`/`test_llvm_compiler`/`test_compiler`/`test_textures` PASS (85 advertised extensions; `test_info_metadata` default/profile11); RTL SimBackend `run_descriptors11_rtl.py` PASS (22 kernels, 5,688-byte dump, 0 diffs), `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,220 bytes/0 diffs), `run_maintenance123_rtl.py` PASS (15 compute dispatches / 4 draws; 17 dumps / 10,208 bytes, 0 differences); no full CTS claim |
| `VK_EXT_pipeline_creation_feedback` | Spec 1 advertised with no feature struct or dependency metadata on default 1.3 and 1.1/1.0 profiles; core 1.3 `VkPipelineCreationFeedbackCreateInfo` accepted unconditionally, below 1.3 requires the enabled extension (otherwise `VK_ERROR_FEATURE_NOT_PRESENT`); existing null/duplicate/excess-stage/unknown-pNext validation preserved. Successful compute/graphics creations report `VALID_BIT_EXT` with host `steady_clock` nanosecond pipeline duration and per-stage SPIR-V→AISA compile/lower durations (zero stage feedback count, null stage array and multiple pipelines per call handled; failed creations leave feedback untouched). Cache-hit/base-pipeline acceleration flags are never set because the bounded cache has no serialized blobs/hits; no RTL/ISA/TMU/MMIO/ABI change. Host `test_validation_matrix`/`test_extensions`/`test_conformance`/`test_descriptors11`/`test_maintenance123` PASS (86 advertised extensions; `test_info_metadata` default/profile11); RTL SimBackend `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,224-byte dump, 0 RefBackend-vs-RTL byte differences); shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_image_2d_view_of_3d` | Spec 1 advertised with dependency `(VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1` and `image2DViewOf3D`/`sampler2DViewOf3D` features, direct/nested gating with independent boolean/extension validation; `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT` accepted only on 3D images with extension + `image2DViewOf3D` (1D/2D, attachment-without-2D_ARRAY_COMPATIBLE and feature/extension-off reject); single-mip 2D views (2D_ARRAY only with `2D_ARRAY_COMPATIBLE`) reuse maintenance1 slice geometry with mip/slice/format/aspect/swizzle/usage validation and matching format query/ImageFormatProperties2; sampled/combined flagged 2D descriptors require `sampler2DViewOf3D`, storage remains gated on `image2DViewOf3D`, VUID misuse rejects; legacy maintenance1/sliced-view behavior preserved; no RTL/ISA/descriptor/MMIO/ABI change. Host `test_extensions`/`test_info_metadata` PASS (87 advertised extensions; default/profile11), `test_conformance` PASS (`feature/view gating verified`), `test_maintenance123` PASS (`image2dview3d contract PASS`), `test_textures` PASS (default + `AURORA_VK_IMAGE2DVIEW_ONLY=1`); RTL SimBackend `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,236-byte dump, 0 diffs), `run_maintenance123_rtl.py` PASS (19 dumps / 11,488 bytes / 0 RefBackend-vs-RTL differences including 2D-view sampled and storage dumps); shared fresh default RTL build/contracts from §124; no full CTS claim |
| 8-bit stage interface rejection + `shaderInt8` gating | Vulkan VUID-RuntimeSpirv-None-10980 unconditionally forbids 8-bit integer (and floating-point) elements in SPIR-V `Input`/`Output` storage classes; the front end rejects all 8-bit vertex/fragment input/output forms (scalar/vector/array/struct/builtin, with or without `Int8`) with an explicit VUID-RuntimeSpirv-None-10980 diagnostic rather than accepting non-spec stage interfaces. Compiler records `uses_int8_capability` from the SPIR-V `Int8` capability; ICD captures `shaderInt8` from both `VkPhysicalDeviceShaderFloat16Int8Features` and `VkPhysicalDeviceVulkan12Features` and gates legal Int8-capability compute/graphics pipelines on the enabled feature (`VK_ERROR_FEATURE_NOT_PRESENT` when disabled). Existing 32-bit/16-bit stage I/O unchanged; no RTL/ISA/MMIO/ABI change. Host `test_compiler` PASS (`storage_input_output_16: metadata/layout + negatives + 8-bit VUID rejection ok`), `test_llvm_compiler` PASS, `test_io16` PASS (8-bit VUID rejection matrix and shaderInt8 gating), `test_storage16` PASS, `test_extensions`/`test_conformance` PASS (87 advertised extensions; `test_info_metadata` default/profile11); worker targeted CTest 9/9 PASS. RTL SimBackend `run_io16_rtl.py` PASS (13 attachments, 0 byte differences; 8-bit VUID negatives and shaderInt8 feature-gating negatives exercised on both backends; existing f16/i16/u16 stage I/O dumps unchanged); shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_shader_subgroup_uniform_control_flow` | Spec 1 advertised with Vulkan 1.1 dependency metadata (hidden below 1.1), `shaderSubgroupUniformControlFlow=TRUE` feature query, direct/nested device gating with extension/boolean validation and extension-only devices; SPIR-V front end accepts `SPV_KHR_subgroup_uniform_control_flow` and `SubgroupUniformControlFlowKHR` (4421) on compute entry points with SPIR-V 1.3+, `Shader` capability, extension-declaration, operand, duplicate, non-entry and `OpExecutionModeId` validation; records `CompileResult::uses_subgroup_uniform_control_flow` and compute pipeline creation gates on the enabled feature (`VK_ERROR_FEATURE_NOT_PRESENT` when disabled); AISA words remain byte-identical to the same shader without the mode, no runtime reconvergence enforcement/new ISA/RTL/MMIO/ABI. Compute-only per advertised `subgroupSupportedStages` (vertex/fragment reject per VUID 06379), SPIR-V below 1.3 rejected; extension declaration alone accepted without metadata. Host `test_extensions`/`test_info_metadata` PASS (88 advertised extensions; default/profile11), `test_conformance` PASS (`feature/gating verified`), `test_spirv13` PASS, `test_llvm_compiler`/`test_compiler` PASS; worker targeted CTest 6/6 PASS. RTL SimBackend `test_spirv13_rtl` PASS (`spirv13 RTL subgroup_uniform_control_flow: 496`) and `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,244-byte dump, 0 RefBackend-vs-RTL byte differences); shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_image_robustness` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1` on default 1.3 and forced 1.1 profiles; `robustImageAccess` (standalone/EXT feature alias) reported true on both core-1.3 and extension paths (core Vulkan-1.3 aggregate false under forced 1.1 while extension feature true); direct/nested device creation gating on core 1.3 or enabled extension with boolean validation, extension-only devices accepted, feature-without-extension/non-boolean rejected. Existing always-guarded storage-image OOB zero/discard path satisfies enabled semantics on RefBackend and RTL SimBackend; existing core-1.3, `VK_EXT_robustness2` and `VK_EXT_pipeline_robustness` paths unchanged; no RTL/ISA/TMU/MMIO/ABI change. Host `test_extensions`/`test_info_metadata` PASS (89 advertised extensions; default/profile11), `test_conformance` PASS, `test_robust_descriptor` PASS (`VK_EXT_image_robustness: OOB zero/discard exact`), `test_robustness2` PASS (`compute image robust VK_EXT_image_robustness PASS`), `test_validation_matrix` PASS; worker targeted CTest 5/5 PASS. RTL SimBackend `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,252-byte dump, 0 diffs); worker `run_robustness2_rtl.py` PASS (`compute image robust VK_EXT_image_robustness PASS` on SimBackend) and `run_robust_descriptor_rtl.sh` PASS (`VK_EXT_image_robustness: OOB zero/discard exact`, 916 words byte-identical); shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_load_store_op_none` | Spec 1 advertised with no feature struct or extension/version dependencies (store NONE is core Vulkan 1.3); render-pass/RP2 and dynamic-rendering color/depth/stencil attachment fields accept `LOAD_OP_NONE_EXT`/`STORE_OP_NONE_EXT` with extension/API gating (load NONE requires enabled extension; store NONE accepted on 1.3 core or extension), preserving existing CLEAR/LOAD layout/resolve/aspect validation and rejecting invalid enum/gating values loudly. Synchronous direct-write contract: NONE load performs no clear/load access (backing bytes are deterministic poison), no deferred store pass (untouched NONE-store attachments byte-identical; written attachments keep direct render values as permitted DONT_CARE); composes with input/resolve/multi-subpass/depth-stencil aspect/4x MSAA/secondary paths; no new RTL/ISA/descriptor/MMIO/ABI change. Host `test_extensions`/`test_info_metadata` PASS (90 advertised extensions; default/profile11), `test_conformance` PASS (`metadata and load/store gating verified`), `test_maintenance123` PASS (`load_store_op_none contract PASS`), `test_dynamic_rendering_secondary`/`test_dynamic_rendering_resolve`/`test_msaa_breadth` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,252-byte dump, 0 diffs); worker `run_maintenance123_rtl.py` PASS (25 dumps / 12,256 bytes / 0 diffs; 17 RTL compute dispatches, 6 draws; new 8x8 NONE draws 64 fragments, 3,049 FS/2,923 ROP cycles, stencil-aspect clear NONE-load job 875 cycles), `run_dynamic_rendering_secondary_rtl.py` PASS (27 dumps; all 7 new `dynsec_none_*` dumps 0 diffs, pre-existing two depth dumps keep 48-byte/1-step differences each; 18 RTL draws); shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_shader_module_identifier` | Spec 1 advertised with dependency metadata `(((VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1) AND VK_EXT_pipeline_creation_cache_control) OR VK_VERSION_1_3`: available on default Vulkan 1.3 (dependencies promoted to core), and on forced 1.1 requires `VK_EXT_pipeline_creation_cache_control` alongside it. Standalone/EXT `shaderModuleIdentifier` feature query, direct/nested device gating with extension/boolean validation and extension-only devices; `VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT` returns a deterministic 16-byte clean-room algorithm UUID. Both extension commands resolve through device/loader dispatch and return a deterministic 32-byte SHA-256 identifier over algorithm UUID + flags + codeSize + code bytes with unused bytes cleared and module/create-info equivalence; invalid handles/create-info/environment versions reject and clear output. Pipeline-stage identifier pNext validation covers extension/feature gating, size/pointer bounds, `module == VK_NULL_HANDLE`, no combined `VkShaderModuleCreateInfo`, duplicate/unknown pNext, `FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` requirement and specialization info; zero-size identifier remains a normal-module no-op. With no serialized pipeline cache, valid identifier-only stages with the flag return `VK_PIPELINE_COMPILE_REQUIRED`/null pipeline without cache-hit claims, and without the flag reject loudly. Host `test_extensions`/`test_info_metadata` PASS (91 advertised extensions; default/profile11), `test_validation_matrix` PASS, `test_conformance` PASS, `test_loader` PASS (`test_loader: PASS through the system Vulkan loader`), `test_core13_api` PASS; worker targeted CTest 4/4 PASS. RTL SimBackend `run_conformance_rtl.py` with `AURORA_SIM=build/obj_dir/aurora_sim` PASS (4 kernels at 1,001 cycles, 1,260-byte dump, 0 RefBackend-vs-RTL byte differences); no RTL/ISA/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_shader_maximal_reconvergence` | Spec 1 advertised with dependency metadata `VK_VERSION_1_1` and hidden below Vulkan 1.1; standalone `VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::shaderMaximalReconvergence=TRUE` query (never promoted to core Vulkan 1.3), direct/nested device gating with extension/boolean validation and extension-only devices. SPIR-V front end accepts `SPV_KHR_maximal_reconvergence` and `MaximallyReconvergesKHR` (6023) on compute entry points with `Shader` capability/extension/operand/duplicate/non-entry/`OpExecutionModeId` validation, duplicate branch-label checks and structured-CFG multiple-unique-predecessor validation; records `uses_maximal_reconvergence`, gates compute pipeline creation on the feature, and leaves AISA words byte-identical. Existing structured divergence lowering (`BSSY`/`BSYNC`/`PBREAK`) runs the mode shader with the full-wave subgroup result on both backends. Host `test_extensions`/`test_info_metadata` PASS (92 advertised extensions; default/profile11 and profile10 hidden check), `test_conformance` PASS (`feature/gating/dispatch verified (5296)`), `test_spirv13` PASS, `test_llvm_compiler` PASS; worker targeted CTest 6/6 PASS. RTL SimBackend `test_spirv13_rtl` PASS (`spirv13 RTL maximal_reconvergence: 5296`, existing `subgroup_uniform_control_flow: 496` unchanged) and `run_conformance_rtl.py` PASS (4 kernels at 1,001 cycles, 1,268-byte dump, 0 RefBackend-vs-RTL byte differences); no ISA/RTL/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_subpass_merge_feedback` | Spec 2 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1` and standalone `subpassMergeFeedback=TRUE` feature query/direct/nested gating with extension/boolean validation and extension-only devices. `VkRenderPassCreationControlEXT` accepted on `VkRenderPassCreateInfo2`/`VkSubpassDescription2`, `VkRenderPassCreationFeedbackCreateInfoEXT` on render-pass-2 only and `VkRenderPassSubpassFeedbackCreateInfoEXT` on subpass only when extension/feature enabled; duplicate/unknown/cyclic/null/non-boolean and legacy `vkCreateRenderPass` misuse reject. Truthful unmerged feedback: actual `postMergeSubpassCount`, original `postMergeIndex`, `DISALLOWED_EXT` for render-pass/subpass disallow control, `NOT_MERGED_SINGLE_SUBPASS_EXT` for one subpass, `NOT_MERGED_UNSPECIFIED_EXT` otherwise, never `MERGED_EXT`. Host `test_extensions`/`test_info_metadata` PASS (94 advertised extensions; default/profile11), `test_maintenance123` PASS (`subpass_merge_feedback contract PASS`), `test_conformance` PASS (`VK_EXT_subpass_merge_feedback contract verified`), `test_validation_matrix` PASS, `test_loader` PASS; RTL SimBackend `run_conformance_rtl.py` PASS (5 kernels at 1,001 cycles, 1,328-byte dump, 0 diffs) and `run_maintenance123_rtl.py` PASS (27 dumps / 13,536 bytes / 0 diffs, 19 compute dispatches and 6 draws); no RTL/ISA/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_shader_expect_assume` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `shaderExpectAssume=TRUE` query and direct/nested device gating with extension/boolean validation and extension-only devices. SPIR-V front end accepts `SPV_KHR_expect_assume`, `ExpectAssumeKHR` (5629), `OpAssumeTrueKHR` (5630) and `OpExpectKHR` (5631) with extension/capability, type/arity and placement validation; `OpExpectKHR` lowers to identity on `Value`, `OpAssumeTrueKHR` is a no-op hint and AISA is byte-identical to baseline. Records capability/extension metadata and gates pipeline creation on enabled extension/feature; hints not consumed by LLVM optimization. Host `test_extensions`/`test_info_metadata` PASS (94 advertised extensions; default/profile11), `test_conformance` PASS (query and expect/assume dispatch result 7), `test_spirv13` PASS, `test_spirv13_icd` PASS, `test_compiler` PASS, `test_llvm_compiler` PASS. RTL SimBackend `test_spirv13_rtl` PASS (`shader_expect_assume: 7`; existing maximal/subgroup results unchanged) and `run_conformance_rtl.py` PASS (5 kernels at 1,001 cycles, 1,328-byte dump, 0 RefBackend-vs-RTL byte differences); no ISA/RTL/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_image_view_min_lod` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `minLod=TRUE` feature query and direct/nested gating with extension/boolean validation and extension-only devices. `VkImageViewMinLodCreateInfoEXT` validation covers finite/non-negative values, feature/extension gating for non-zero minLod (zero remains core no-op), duplicate/unknown pNext, last-accessible-mip range `baseMipLevel + levelCount - 1` and VUID 06450 input-attachment descriptor writes. Per-view minLod folds into existing shared TEX descriptor Q8.8 `[minLod,maxLod]` fields (view clamp wins over sampler maxLod) for RefBackend/RTL sampling; `OpImageFetch`/gather bindings with `minLodInteger > baseMipLevel` reject loudly; no ISA/RTL/MMIO/ABI change. Host `test_extensions`/`test_info_metadata` PASS (95 advertised extensions; default/profile11), `test_conformance` PASS (`VK_EXT_image_view_min_lod sampling mips 0,2,2,2,2 exact`), `test_textures` PASS (10 cases including view minLod 2 -> 30,60,90; minLod 1.5 trilinear -> 65,105,145; view minLod 2 over sampler maxLod 1 -> 30,60,90; nearest validation/negative matrix), `test_compiler`/`test_validation_matrix`/`test_descriptors11`/`test_loader` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (6 kernels, cycles 1001/3049/1001x4, 1,336-byte dump, 0 RefBackend-vs-RTL diffs); shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_workgroup_memory_explicit_layout` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone feature query `workgroupMemoryExplicitLayout=TRUE` and `workgroupMemoryExplicitLayoutScalarBlockLayout=TRUE`, 8/16-bit access bits FALSE, and direct/nested device gating with extension/boolean validation and extension-only devices; 8/16-bit feature requests reject. SPIR-V 1.4+ `SPV_KHR_workgroup_memory_explicit_layout` with capability 4428 (4429/4430 parsed/gated then rejected), explicit Workgroup Block Offset/ArrayStride/MatrixStride validation (alignment, stride minimums, overlap/tail-padding, scalar-vs-relaxed rules), all-or-none Workgroup Block interface variables and Aliased multi-block rules. Explicit Blocks alias at shared offset 0 with max-block sizing and execute through existing AISA LDS/STS on both backends; legacy AISA unchanged; runtime arrays/arrays of Blocks/`OpPtrAccessChain` on Workgroup and 8/16-bit members reject loudly. Host `test_extensions`/`test_info_metadata` PASS (98 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`VK_KHR_workgroup_memory_explicit_layout query and explicit-layout dispatch exact`), `test_spirv13`/`test_compiler`/`test_llvm_compiler` PASS. RTL SimBackend `test_spirv13_rtl` PASS (`workgroup_explicit_layout: 11`, `workgroup_explicit_layout_alias: 10`) and `run_conformance_rtl.py` PASS (9 kernels, 1,380-byte dump, 0 RefBackend-vs-RTL diffs); no ISA/RTL/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_line_rasterization` / `VK_EXT_line_rasterization` | Both spec 1 aliases advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`; feature query reports `rectangularLines=TRUE`, `bresenhamLines`/`smoothLines`/all stippled bits FALSE and `lineSubPixelPrecisionBits=4`, with direct/nested gating, boolean/unsupported-feature rejection and extension-only devices. Graphics pipeline `VkPipelineRasterizationLineStateCreateInfoKHR/EXT` validation covers feature/extension gating, duplicate/unknown/enum/boolean/factor checks, `DEFAULT`/`RECTANGULAR` mapping to existing RefBackend/RTL line coverage, and loud rejects for `BRESENHAM`/`RECTANGULAR_SMOOTH`/`stippledLineEnable`/`VK_DYNAMIC_STATE_LINE_STIPPLE`. `vkCmdSetLineStippleKHR/EXT` registered in dispatch/metadata with recording/extension/factor `[1,256]` validation and non-observable reset state. Host `test_extensions`/`test_info_metadata` PASS (98 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`VK_KHR_line_rasterization contract verified`), `test_graphics` PASS (default and `AURORA_VK_WIDE_LINES=1`), `test_validation_matrix`/`test_loader`/`test_geometry_staging`/`test_msaa_breadth`/dynamic-state tests PASS. RTL SimBackend `run_wide_lines_rtl.py` PASS (0 byte differences vs host model) and `run_conformance_rtl.py` PASS (9 kernels, cycles 1001/2025/2025/1001/3049/1001x4, 1,380-byte dump, 0 diffs); no ISA/RTL/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_global_priority` / `VK_EXT_global_priority` / `VK_EXT_global_priority_query` | Spec versions 1/2/1 advertised with exact dependency DNF metadata (KHR properties2/1.1; EXT query = EXT priority AND (properties2 OR 1.1); EXT priority featureless). Standalone `globalPriorityQuery=TRUE` feature query and direct/nested device gating with extension/boolean validation and extension-only devices; queue-family properties2/KHR fills `VkQueueFamilyGlobalPriorityPropertiesKHR/EXT` with a continuous MEDIUM-only priority list (`priorityCount=1`, MEDIUM, unused slots zero), rejecting duplicate/unknown pNext. Queue create pNext validates sType/duplicate/unknown/cyclic chains, enum, extension gating, same-family priority consistency, unreported priority (`VK_ERROR_INITIALIZATION_FAILED` with query feature) and above-default denial (`VK_ERROR_NOT_PERMITTED_KHR`); stores priority as a scheduling hint only. Host `test_extensions`/`test_info_metadata` PASS (101 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`VK_KHR_global_priority contract verified`), `test_validation_matrix`/`test_loader`/`test_core11_api` PASS, `AURORA_VK_TEST_PROTECTED_READBACK=1 test_protected_memory` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (9 kernels, 1,420-byte dump, 0 RefBackend-vs-RTL diffs) and `run_protected_memory_rtl.py` PASS (2 RTL kernel events, 1,280-byte dump, 0 diffs); no ISA/RTL/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_pipeline_properties` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `pipelinePropertiesIdentifier=TRUE` feature query and direct/nested gating with extension/boolean validation and extension-only devices. `vkGetPipelinePropertiesEXT` registered in dispatch/function tables/metadata; strict validation of feature/extension gating, `VkPipelineInfoEXT` sType/null-pNext/owned pipeline, required non-null `pPipelineProperties` (VUID-06739), and output `VkPipelinePropertiesIdentifierEXT` sType/null pNext with no write on failure. Identifier is the first 16 bytes of a domain-separated SHA-256 over pipeline monotonic object ID, kind/flags, layout bindings, compiled kernel metadata/code and captured fixed-function state; stable for pipeline lifetime and distinct per object including identical create infos; process-local, not cross-process stable. Host `test_extensions`/`test_info_metadata` PASS (102 advertised extensions; default/profile11), `test_conformance` PASS (`VK_EXT_pipeline_properties contract verified`), `test_validation_matrix` PASS, `test_loader` PASS; RTL SimBackend `test_validation_matrix` PASS (134.35 s) and `run_conformance_rtl.py` PASS (9 kernels, 1,428-byte dump, 0 RefBackend-vs-RTL diffs); no ISA/RTL/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_subgroup_size_control` | Spec 2 advertised with dependency metadata `VK_VERSION_1_1`, hidden below Vulkan 1.1; `subgroupSizeControl=TRUE`, `computeFullSubgroups=TRUE` in standalone and Vulkan 1.3 aggregate features, truthful properties `minSubgroupSize=maxSubgroupSize=32`, `maxComputeWorkgroupSubgroups=4`, `requiredSubgroupSizeStages=COMPUTE_BIT`; direct/nested gating with extension/core-1.3 and boolean validation plus extension-only devices. Pipeline stage `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` validates sType/duplicate/unknown/cyclic pNext, feature/compute-stage gating, power-of-two/fixed-32 range and `ALLOW_VARYING_SUBGROUP_SIZE` conflict; `ALLOW_VARYING`/`REQUIRE_FULL_SUBGROUPS` gated on features, `REQUIRE_FULL` compute-only with local-X multiple and combined bound checks; pipeline metadata stored while AISA/execution unchanged. Host `test_extensions`/`test_info_metadata` PASS (103 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`VK_EXT_subgroup_size_control contract verified`), `test_validation_matrix`/`test_graphics` PASS (including `AURORA_VK_STATE_BREADTH=1`). RTL SimBackend `test_conformance` PASS (`PASS (RTL backend)`, 85.00 s) and `run_conformance_rtl.py` PASS (9 kernels, 1,428-byte dump, 0 RefBackend-vs-RTL diffs); no ISA/RTL/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_pipeline_executable_properties` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `pipelineExecutableInfo=TRUE` query and direct/nested gating with extension/boolean validation and extension-only devices; three query commands registered in dispatch/function tables/metadata. Validation covers feature/extension gating, device-owned pipeline handles, capture create flags, executable index bounds, input/output sType and null pNext, count-only/partial/full arrays with `VK_INCOMPLETE`, destroyed handles and two-pass IR data queries with no writes on failure. Truthful output: one executable per compiled stage (compute or graphics vertex/fragment), bounded NUL-terminated stage/entry-point names, `subgroupSize=32`, five real compile-time UINT64 stats (AISA instruction words/code size/GPRs per lane/shared bytes/subgroup size), and one opaque `AISA binary` IR containing actual compiled AISA words; no fabricated metrics. Host `test_extensions`/`test_info_metadata` PASS (104 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`VK_KHR_pipeline_executable_properties contract verified`), `test_validation_matrix` PASS, `test_loader` PASS; RTL SimBackend `run_conformance_rtl.py` PASS (9 kernels, 1,436-byte dump, 0 RefBackend-vs-RTL diffs); no ISA/RTL/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_astc_decode_mode` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `decodeModeSharedExponent=FALSE` query and direct/nested gating with extension/boolean validation and extension-only devices; unsupported feature request and non-boolean values reject. `VkImageViewASTCDecodeModeEXT` validates extension gating, duplicate/unknown pNext, enum (`R16G16B16A16_SFLOAT`/`R8G8B8A8_UNORM`/`E5B9G9R9_UFLOAT_PACK32`), E5B9G9R9 feature gate, ASTC-only view formats and HDR SFLOAT + R8G8B8A8 rejection. Existing RefBackend/RTL TMU ASTC decode paths reused unchanged for LDR unorm/sRGB and HDR SFLOAT views. Host `test_extensions`/`test_info_metadata` PASS (106 advertised extensions at combined state; default/profile11/profile10), `test_conformance` PASS, `test_textures` ASTC/HDR (`AURORA_VK_ASTC_ONLY=1` 8 cases / 8,192 bytes; `AURORA_VK_ASTC_HDR_ONLY=1` 2 cases / 2,048 bytes) PASS, `test_msaa` edge, `test_formats_layout` and compressed `test_vk11_formats_color` PASS; worker RTL `run_astc_rtl.py`/`run_astc_hdr_rtl.py`/`run_formats_layout_rtl.py` PASS with 0 differences; integrated main `run_conformance_rtl.py` PASS (12 kernels, 1,552-byte dump, 0 diffs); no RTL/ISA/descriptor/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_maintenance6` | Spec 1 advertised with dependency metadata `VK_VERSION_1_1`, hidden below 1.1; standalone `maintenance6=TRUE` query and direct/nested gating with extension/boolean validation and extension-only devices; truthful properties `blockTexelViewCompatibleMultipleLayers=FALSE`, `maxCombinedImageSamplerDescriptorCount=1`, `fragmentShadingRateClampCombinerInputs=FALSE`. `VkBindMemoryStatusKHR` on bind buffer/image memory info pNext validates sType/duplicate/unknown/cycle/pResult, feature/extension gating and continue-all-binds per-bind result reporting. `vkCmdBindDescriptorSets2KHR`/`vkCmdPushConstants2KHR` share bounded legacy execution paths with strict structure/pNext/layout/stage/pointer/firstSet/count/dynamic-offset and push-constant overlap validation; optional push-descriptor *2 commands AND-gated on `VK_KHR_push_descriptor`; EXT descriptor-buffer *2 commands unavailable and direct calls reject; null index binding/zero-index draws handled in RefBackend/RTL ICD glue. Host `test_extensions`/`test_info_metadata` PASS (106 advertised extensions; default/profile11/profile10), `test_conformance`/`test_validation_matrix`/`test_loader`/`test_core11_api`/`test_descriptors11`/`test_push_descriptors`/`test_g5_residual` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (12 kernels, 1,552-byte dump, 0 RefBackend-vs-RTL diffs) and `run_descriptors11_rtl.py` PASS (23 kernels, 6,712-byte dump, 0 diffs); no RTL/ISA/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_memory_priority` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `memoryPriority=TRUE` query and direct/nested gating with extension/boolean validation and extension-only devices. `VkMemoryPriorityAllocateInfoEXT` validates sType/duplicate/unknown/cyclic pNext, extension/feature gating and finite `[0,1]` priority (NaN/±inf/out-of-range rejected per VUID 02602) and stores the hint (default 0.5) without changing allocator eviction/budget behavior; existing external-memory/dedicated/protected/budget paths preserved. `VK_EXT_pageable_device_local_memory` intentionally not advertised (single host-backed UMA heap, no separate host-local paging/migration), so `vkSetDeviceMemoryPriorityEXT` is unregistered. Host `test_extensions`/`test_info_metadata` PASS (107 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`VK_EXT_memory_priority allocation contract verified`), `test_validation_matrix`/`test_external_memory`/`test_robust_descriptor` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (12 kernels, 1,568-byte dump, 0 diffs), `run_external_memory_rtl.py` PASS (960-byte dump, 0 diffs), `run_robust_descriptor_rtl.sh` PASS (`RefBackend vs RTL byte-identical (916 words)`); no RTL/ISA/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_image_compression_control` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `imageCompressionControl=TRUE` query and direct/nested gating with extension/boolean validation and extension-only devices. `VkImageCompressionControlEXT` validates pNext chains, flags (06747), explicit pointer/plane counts (06748/06743/06744) and fixed-rate bits; `DEFAULT`/`DISABLED`/all-`NONE` explicit accepted as uncompressed; fixed-rate default/non-NONE explicit rejected loudly with `VK_ERROR_COMPRESSION_EXHAUSTED_EXT`. Format queries report `DEFAULT/NONE`; `vkGetImageSubresourceLayout2EXT` validates structure/pNext/ownership/aspect/mip/layer and returns legacy-equal layout plus truthful `DISABLED/NONE` compression properties (no writes on failure). Host `test_extensions`/`test_info_metadata` PASS (108 advertised extensions; default/profile11/profile10), `test_loader`/`test_conformance`/`test_validation_matrix`/`test_formats_layout`/`test_ycbcr`/`test_core11_api`/`test_maintenance123` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (12 kernels, 1,620-byte dump, 0 RefBackend-vs-RTL diffs); worker `run_formats_layout_rtl.py` PASS (16 dispatches / 5 draws / 14 dumps, 0 diffs); no RTL/ISA/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_KHR_map_memory2` | Spec 1 advertised with no dependencies/feature struct on all supported profiles; `vkMapMemory2KHR`/`vkUnmapMemory2KHR` registered and loader-resolved. Validation covers pNext chains, flags, ownership, host-visible/non-protected memory, offset/size/`VK_WHOLE_SIZE`/range, mapped-state errors, no-write/state-corruption on failure and loud rejection of placed-memory flags/structs and unmap-reserve flags (`VK_EXT_map_memory_placed` absent, feature bits false). Shared mapping state with legacy map/unmap, tracked mapped range for flush/invalidate containment and `vkFreeMemory` cleanup. Host `test_extensions`/`test_info_metadata` PASS (109 advertised extensions; default/profile11/profile10), `test_loader`/`test_conformance`/`test_validation_matrix`/`test_external_memory`/`test_protected_memory`(`AURORA_VK_TEST_PROTECTED_READBACK=1`)/`test_descriptors11`/`test_g5_residual`/`test_sync_deferred` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (12 kernels, 1,624-byte dump, 0 RefBackend-vs-RTL diffs); worker `run_g5_residual_rtl.py`/`run_external_memory_rtl.py`/`run_protected_memory_rtl.py`/`run_descriptors11_rtl.py` PASS with 0 differences; no RTL/ISA/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_separate_stencil_usage` | Spec 1 advertised with no feature struct/commands/dependencies and visible on all profiles (native Vulkan 1.2+ or enabled extension below 1.2). `VkImageStencilUsageCreateInfo`/EXT on image-create and image-format-properties2 pNext chains validates duplicates/unknown/cyclic chains, flags/02539, combined depth+stencil formats (D24S8/D32S8), 02795-02798 usage/stencilUsage agreement and format usage support. Images store separate stencil usage; aspect-aware view usage/overrides, descriptor/attachment/input-attachment checks (01976), copy/clear/barrier aspect usage validation and imageless-framebuffer inherited usage apply, limited to DS_ATTACHMENT/TRANSFER_SRC/DST/INPUT_ATTACHMENT/TRANSIENT_ATTACHMENT; non-separate behavior unchanged. Host `test_extensions`/`test_info_metadata` PASS (110 advertised extensions), `test_conformance` PASS (`VK_EXT_separate_stencil_usage contract verified`), `test_validation_matrix`/`test_formats_layout`/`test_maintenance123`/`test_core11_api`/`test_core13_api`/`test_dynamic_rendering_resolve`/`test_msaa_breadth` PASS. RTL SimBackend `run_conformance_rtl.py` PASS (12 kernels, 1,672-byte dump, 0 RefBackend-vs-RTL diffs); worker `run_maintenance123_rtl.py`/`run_formats_layout_rtl.py`/`run_core11_api_rtl.py`/`run_dynamic_rendering_resolve_rtl.py`/`run_msaa_breadth_rtl.py` PASS with 0 diffs; no RTL/ISA/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §124; no full CTS claim |
| `VK_EXT_depth_range_unrestricted` | Spec 1 featureless extension advertised on all profiles with no commands/dependencies; removes `[0,1]` viewport depth, depth-bounds and clear-depth limits with finite/min<=max rules, core extension gating and loud rejection for out-of-range D32 viewport/clear values; viewport inverted range accepted and depthClamp uses sorted viewport range; fixed-point out-of-[0,1] fragment depth saturates into bounded 24-bit storage; host RefBackend/RTL PrimitiveAssembler/Python model updated. Host `test_extensions`/`test_info_metadata` PASS (111 advertised extensions; profile10/profile11 children), `test_conformance` PASS (`VK_EXT_depth_range_unrestricted metadata/transform verified`), `test_validation_matrix`/`test_graphics`/`test_core_raster_rop`/`test_dynamic_state*`/`test_depth_bias`/`test_msaa_breadth`/`test_msaa`/`test_render_breadth` PASS; Python `tests.test_primitive_assembler_model tests.test_rasterizer_model` 99 tests PASS; `sbt hw compile` PASS. Worker RTL results: worker `run_conformance_rtl.py` PASS (1,628 bytes, 0 diffs) and depth-range graphics RTL 18 dumps (colour byte-identical, depth worst delta 5.96e-08); integrated conformance RTL PASS (12 kernels, 1,676-byte dump, 0 diffs). Fresh default RTL build PASS (Verilator wall 697.133 s), ABI exact `L2 275/GpuMcu 240/CP 439/ROP 134/CU 238`, smoke 1,018/6,138/3,066 and G3 297/`max_pending=2` exact; default contracts preserved |
| `VK_KHR_shader_relaxed_extended_instruction` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `shaderRelaxedExtendedInstruction=TRUE` query and direct/nested gating with extension/boolean validation/extension-only devices. SPIR-V front end accepts `SPV_KHR_relaxed_extended_instruction`/`OpExtInstWithForwardRefsKHR` (4433, no capability, SPIR-V 1.0+, non-semantic environment), validating OpExtInst-like layout/result types/bounds, non-semantic-set membership, at-least-one-forward-reference, duplicate/self/dangling/out-of-range refs and rejecting forward refs in ordinary non-semantic OpExtInst; validates/eliminates before LLVM with AISA byte-identical and result 7. Pipeline gates extension declaration, opcode use (VUID 10773) and non-semantic info environment (Vulkan 1.3 or `VK_KHR_shader_non_semantic_info`). Host `test_extensions`/`test_info_metadata` PASS (112 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`query and relaxed non-semantic dispatch result 7`), `test_compiler`/`test_llvm_compiler`/`test_spirv13`/`test_spirv13_icd`/`test_validation_matrix` PASS; RTL SimBackend `test_spirv13_rtl` PASS (`shader_relaxed_extended_instruction: 7`), integrated `run_conformance_rtl.py` PASS (13 kernels, 1,684-byte dump, 0 RefBackend-vs-RTL diffs); no ISA/RTL/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §150; no full CTS claim |
| `VK_EXT_shader_replicated_composites` | Spec 1 advertised with dependency metadata `(VK_KHR_get_physical_device_properties2) OR VK_VERSION_1_1`, standalone `shaderReplicatedComposites=TRUE` query and direct/nested gating with extension/boolean validation/extension-only devices. SPIR-V front end accepts `SPV_EXT_replicated_composites`/`ReplicatedCompositesEXT` (6024) and replicate ops 4461/4462/4463 with four-word layout, homogeneous composite top-level type identity, constant-class/operand bounds/duplicates validation and pipeline feature/extension gating; supported forms expand to existing composite operations with AISA byte-identical and compute+graphics execution on RefBackend/RTL. Host `test_extensions`/`test_info_metadata` PASS (113 advertised extensions; default/profile11/profile10), `test_conformance` PASS (`compute forms 291/168/15/60/28/20`, `graphics execution verified`), `test_spirv13`/`test_compiler`/`test_llvm_compiler` PASS; RTL SimBackend `test_spirv13_rtl` PASS (`shader_replicated_composites: 291`) and integrated `run_conformance_rtl.py` PASS (1,692-byte dump, 0 RefBackend-vs-RTL diffs); no ISA/RTL/TMU/MMIO/ABI change; shared fresh default RTL build/contracts from §150; no full CTS claim |
| Generic-format 2D-array/cube texture parity | Additive generic TMU descriptor IDs `128..166` extended from bounded nearest single-mip 2D/MSAA to 2D-array and cube/cube-array nearest single-mip TEX/TLD across RefBackend, Python emulator and RTL TMU, preserving exact UNORM/SNORM/UINT/SINT/SFLOAT/packed-UFLOAT/RGBA10X6 decode and canonical swizzle, layer-major indexing and additive layer-stride mode; RTL generic nearest cube keeps raw out-of-face coordinates for exact seamless edge taps matching RefBackend/emulator. ICD accepts generic 2D-array/cube/cube-array nearest single-mip descriptors and extends `VK_EXT_rgba10x6_formats` query/image/view to 2D-array/cube (2D keeps bounded 4x/8x MSAA; cube/array single-sampled). Generic linear/aniso/trilinear/compare/min-max/multi-mip/volume forms, odd layer counts, invalid cube dimensions, attachment/storage usage and bad indices/layers reject/fault loudly (code 1/3); host RefBackend keeps its wider generic 2D linear/packed-mip path. No new ISA/MMIO/ABI/format IDs or CTest rows. Host `test_textures`/`test_msaa`/`test_vk11_formats_color`/`test_maintenance123`/`test_formats_layout`/`test_conformance`/`test_extensions`/`test_llvm_compiler`/`test_robustness2` PASS (83 advertised extensions); Python `tests.test_tex_minmax` + `tests.test_tld_lod` 26 tests PASS; standalone TMU bench PASS (`cycles=80842`, 1,567 instructions, 844 TLD/68 TXL, 632 faults; cache 91 cycles, shared cache 6,659 cycles/78 checks); fresh default RTL build Verilator wall 685.056 s (312.797 MB/77 modules to 288.311 MB/366 files), ABI exact `L2 275/GpuMcu 240/CP 439/ROP 134/CU 238`, smoke 1,018/6,138/3,066 and G3 297/`max_pending=2` exact; RTL validation is the standalone TMU bench plus fresh build/contracts (full RTL graphics differential not rerun); no full CTS claim |
| `VK_EXT_memory_budget` | Spec 1 advertised with dependency metadata; `VkPhysicalDeviceMemoryBudgetPropertiesEXT` via `vkGetPhysicalDeviceProperties2`/KHR reports single 256 MiB UMA `heapBudget[0]` and exact process-wide live `VkDeviceMemory` `heapUsage[0]` (import/export counted, failed allocation rollback, device teardown cleanup, unsupported heap indices zero) with global heap-bound reservation; host `test_extensions`/`test_conformance`/`test_icd_lifetime`/`test_external_memory` (81 advertised extensions; `test_info_metadata` default/profile11) PASS and RTL-backend `test_conformance` PASS (`PASS (RTL backend)`); no RTL source change, no full CTS claim |
| `VK_EXT_texel_buffer_alignment` | Spec 1 advertised with dependency metadata and `texelBufferAlignment=TRUE`; direct/nested device gating with extension/boolean validation; truthful 16-byte/single-texel uniform/storage properties through standalone/EXT and Vulkan 1.3 aggregate queries; `vkCreateBufferView` enforces core 4-byte alignment feature-off and per-role `min(alignmentBytes, texel element size)` feature-on for bounded formats with loud offset/range/format/usage rejects. Host `test_extensions`/`test_conformance`/`test_texel_buffers`/`test_info_metadata` PASS (82 advertised extensions; feature-on RefBackend execution); RTL differential `run_texel_buffers_rtl.py` PASS (19,456 bytes, 0 RefBackend-vs-RTL byte differences); no RTL source change or full CTS claim |
| `VK_EXT_pipeline_robustness` | Spec 1 advertised with dependency metadata and `pipelineRobustness=TRUE`; direct/nested device gating with extension/boolean validation; truthful properties (storage/uniform/vertex-input `DISABLED`, images `ROBUST_IMAGE_ACCESS_EXT`); `VkPipelineRobustnessCreateInfoEXT` malformed/duplicate/enum/feature/stage-pNext rejects and per-pipeline storage/uniform `DEVICE_DEFAULT`/`DISABLED`/`ROBUST`/`ROBUST2` execution via additive per-class compiler options on RefBackend and RTL; vertex-input robust and image disabled/robust2 requests reject loudly. Host `test_extensions`/`test_conformance`/`test_robustness2`/`test_g5_residual`/`test_compiler`/`test_llvm_compiler`/`test_robust_descriptor`/`test_textures` PASS (83 advertised extensions; `test_info_metadata` default/profile11); RTL backend `test_conformance` PASS and full RTL `test_robustness2` PASS (506.05 s); no RTL source change or full CTS claim |
| Packed single-plane 4:2:2 YCbCr formats | All eight Vulkan 1.1 single-plane packed 4:2:2 UNORM formats (`G8B8G8R8_422_UNORM`/`B8G8R8G8_422_UNORM`, 10/12-bit `_4PACK16` G/B variants, 16-bit `G16B16G16R16_422_UNORM`/`B16G16R16G16_422_UNORM`) across ICD format properties/image-format queries, 2x1 texel-block layout/memory, COLOR-aspect buffer/image and image/image block copies, image views, sampler YCbCr conversion validation, descriptor binding, RefBackend, Python emulator and RTL TMU additive descriptor format IDs `167..174` (`TEXTURE_FORMAT_MAX=174`). Exact 4-byte 8-bit / 8-byte high-bit block decode with G-style `Y0,Cb,Y1,Cr` or B-style `Cb,Y0,Cr,Y1` packing; shared conversion keeps nearest/linear luma/chroma, full/narrow range, BT.601/709/2020, cosited/midpoint, component swizzles, pinned 8-bit round-to-integer and Q16.16 high-bit contracts with CLAMP_TO_EDGE-only samplers. Bounded to 2D single-mip/single-layer 1x sampled/transfer images; attachments/storage/input-attachment/disjoint/1D/3D/array/cube/volume/mips/MSAA/blits/TLD/TEX.CUBE and unsupported descriptors reject loudly; no new ISA/MMIO/ABI. Host `test_ycbcr` PASS (37 records / 37,888-byte output dump: 34 sampling cases including all eight packed formats + 3 plane-view records), `test_formats_layout`/`test_conformance`/`test_extensions`/`test_textures`/`test_vk11_formats_color` PASS (83 advertised extensions); Python `tests.test_ycbcr_model` + `tests.test_tex_minmax` + `tests.test_tld_lod` 33 tests PASS; standalone TMU bench PASS (`cycles=81846`, 1,583 instructions, 845 TLD/68 TXL, 640 faults; cache 91 cycles, shared cache 6,659 cycles/78 checks); fresh default RTL build Verilator wall 784.702 s (312.816 MB/77 modules to 288.335 MB/366 files), ABI exact `L2 275/GpuMcu 240/CP 439/ROP 134/CU 238`, smoke 1,018/6,138/3,066 and G3 297/`max_pending=2` exact; RTL differential `run_ycbcr_rtl.py` PASS (37 cases, 37,888 bytes, 0 RefBackend-vs-RTL byte differences, 38 RTL kernel events); no full CTS claim |
| Dynamic vertex input state | `VK_EXT_vertex_input_dynamic_state` spec 2 advertised with `vertexInputDynamicState` feature gating: `vkCmdSetVertexInputEXT` atomic validation (bindings/attributes/ranges/rates/divisors/strides/locations/formats/offsets), pipeline `VK_DYNAMIC_STATE_VERTEX_INPUT_EXT` with optional/null static `pVertexInputState`, deferred shader-input coverage checks, per-command snapshots reset on command-buffer/pool reset and existing RefBackend/RTL vertex-fetch execution. Bounded 16 bindings/16 attributes and 32-bit vertex formats; `pSizes`/robust vertex fetch and out-of-bounds vertex fetch reject loudly. Host dynamic-state tests and 8-dump/0-diff RTL differential plus targeted official feature/vertex-input probes pass (9 Passed; 2 failures are existing bounded `pSizes`/OOB-vertex-fetch contract rejects); no full CTS claim |
| Depth/stencil input attachments | Render-pass input attachments cover earlier 1× RGBA8_UNORM colour attachments plus bounded depth/stencil aspects for D16_UNORM, D32_SFLOAT, X8_D24_UNORM_PACK32, D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT and S8_UINT on both RefBackend and RTL SimBackend. RTL uses additive TMU format IDs 120..127 with TLD-only linear-layout decode (D16/D24 UNORM to exact RNE binary32, D32 raw bits, S8/D24S8/D32S8 stencil raw byte, alpha 1.0) matching RefBackend; non-TLD, non-canonical flags/mips/layers, unaligned base/pitch, mismatched aspects and MSAA depth input reject loudly. Host multi-subpass/maintenance tests and updated RTL multi-subpass dump/differential cover the new path; no full CTS claim |
| Texture integer formats | RGBA8 UINT/SINT (`R8G8B8A8_UINT/SINT` and A8B8G8R8 aliases) sampled through `usampler2D`/`isampler2D` with raw `uvec4`/`ivec4` results; legacy aliases support packed multi-mip ladders and nearest implicit/explicit LOD plus `texelFetch` (`TEX.GRAD`/`TXL`/`TLD`), while non-legacy integer formats stay single-mip; `texture_integer_rtl` compares RefBackend vs RTL words exactly, and the ICD rejects linear filtering, linear mipmapMode, trilinear, anisotropy, compare, mismatched-format/wrong-view and malformed multi-mip cases loudly. R8/R8G8 and wider integer sampled formats execute through the bounded additive generic descriptor IDs 128..163 (nearest single-mip 2D/2D-array/cube/cube-array/MSAA/block-texel; see generic-array/cube row); integer render targets and storage images beyond the bounded residual storage slice remain out of scope |
| Separate image/sampler descriptors | Non-arrayed separate `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` + `VK_DESCRIPTOR_TYPE_SAMPLER` bindings and SPIR-V `OpTypeSampler`/`OpSampledImage` pairs supported through compiler-allocated merged 48-byte TEX descriptor slots (multiple samplers per image within 32 slots), with immutable samplers, push descriptors, update templates and descriptor copies; RefBackend and RTL SimBackend sample identically with no ISA/descriptor layout change. Separate-sampler arrays, descriptor-array pairings, slot exhaustion and YCbCr separate-sampler combinations reject loudly. Bounded local official host probes pass (mutable/immutable single-descriptor 2D probes; compute/multiple-descriptor/copy cases); no full CTS claim |
| Optional 4444 formats | `VK_EXT_4444_formats` spec 1 advertised with dependency metadata and `formatA4R4G4B4`/`formatA4B4G4R4` feature gating: packed 4-bit UNORM decode/encode for `A4R4G4B4_UNORM_PACK16` and `A4B4G4R4_UNORM_PACK16`, sampled-image nearest/linear, transfer source/destination and blit-source roles on RefBackend and RTL TMU generic-magic decode; attachment/storage/vertex roles and disabled-feature use reject loudly. Official probes: feature query 1/1, unsupported-feature device init 1/1, blit format probes 124 Pass / 0 Fail / 800 NotSupported per format at both 1.1 and 1.3 profiles; no full CTS claim |
| YCbCr planar formats | `VK_KHR_sampler_ycbcr_conversion` covers 8-bit 2/3-plane 420/422/444, the 15 core Vulkan 1.1 10/12/16-bit planar formats (10X6/12X4 16-bit word residual masking, 2-plane 420/422, 3-plane 420/422/444), and the advertised `VK_EXT_ycbcr_2plane_444_formats` 2-plane 444 set (8/10/12/16-bit; `ycbcr2plane444Formats` feature with API 1.0–1.2 extension+feature gating and API 1.3 optional core exposure), conversion objects, full/narrow range RGB/BT.601/709/2020 fixed-point sampling, plane views/copies and companion single-plane plane formats; Q16.16 fractional high-bit filtering with generalized integer span expansion preserves the pinned 8-bit round-to-integer contract. High-bit and 2-plane 444 multi-planar sampling runs on RefBackend and RTL TMU; companion single-plane high-bit plane-view sampling is RefBackend-only with transfer-only format properties and loud RTL rejection. Single-plane packed 4:2:2 formats are covered in the next row; disjoint images, explicit chroma reconstruction, arrays/mips/attachment roles reject loudly. Bounded local host probes pass (2976/2976 high-bit conversion; 279/1644 format/query with 1365 NotSupported; 267/300 plane_view with 33 NotSupported; 2-plane444 selected probe 744 Pass / 0 Fail / 444 NotSupported); no full CTS claim |
| Texture offset/projection/MinLod breadth | Compiler/ICD additions lower `ConstOffset`/`Offset`, `OpImageSampleProj*`, `MinLod` (advertised `shaderResourceMinLod`, gated, constant/dynamic operand via per-selected-mip shader `TXL`/compare `TEX.GRAD`/`TEX.CUBE`), nonzero/dynamic Dref explicit Lod (native compare `TXL` for non-cube 1D/2D/2D-array/3D without Offset/MinLod with reference in `ra+3`, while Offset/MinLod and Cube/CubeArray keep compare `TEX.GRAD`/`TEX.CUBE` synthetic footprints), and shader-side normalized array/cube-array layer clamping onto existing AISA/TEX instructions with no new ISA/TMU/ABI/RTL contract; RefBackend also accepts volume W `MIRROR_CLAMP_TO_EDGE` and exact CLAMP_TO_BORDER on legacy RGBA8/BC. Bounded `OpImageFetch` constant/dynamic non-integer Lod is supported on 1D/1D-array/2D/2D-array/3D sampled images via the existing TLD instruction (`imm18=0x20|GPR`, signed per-lane i32 Lod, selected-mip geometry/bounds, out-of-range code-3 fault; legacy Lod 0/omitted unchanged) on RefBackend and RTL. Sampled views with `baseMipLevel>0`/`levelCount` subsets use view-relative LOD 0 and the backward-compatible `MIP_COUNT` bit-15 layer-stride mode (`MIP_STRIDE` = absolute full-image layer stride) for partial array/cube ranges; `OpImageQueryLod` supports bounded spatial 1D/1DArray/2D/2DArray/3D/Cube/CubeArray and shadow forms with shared isotropic L-infinity or anisotropic minor-axis covariance footprint LOD math (descriptor anisotropy limit, 3D W-min, cube face projection), bias/minLod/maxLod and nearest-vs-linear rounding. Remaining loud rejects/deferred gaps: texel-buffer/multisampled fetch Lod, non-legacy single-mip integer multi-mip use, ConstOffsets/Sample operands, other cube/3D sampling forms outside the bounded slice and multisampled queryLod. Bounded project-specific cube/cube-array integer fetch (flattened `ivec3(layer,u,v)` + explicit i32 Lod via TLD selector 4) executes on RefBackend/emulator/RTL; standard cube direction fetch remains rejected. `imageCubeArray` is now advertised/gated through legacy and Features2 device creation, and cube/cube-array/3D gradient LOD selection (face-local derivative projection, 3D W derivatives, signed Q16.16 LOD) is covered by host/RTL differentials and probes. Bounded host probes are diagnostic only, not a full CTS claim |
| Bounded non-cube compare TXL | Native compare-enabled `TXL` executes for non-cube 1D/2D/2D-array/3D descriptors across RefBackend, Python emulator and RTL TMU with explicit F32 Lod in `ra+2`, compare reference in `ra+3` and a separate `rb` descriptor offset (`R8/R16/D16/D32`, all eight compare ops, nearest and 2x2 linear PCF, packed-mip nearest/trilinear selection, border depth, negative/NaN/inf/large Lod normalization); raw cube/cube-array compare+TXL remains a loud code-1 reject and cube explicit-Lod compare keeps the synthesized `TEX.CUBE` path. Compiler lowers `OpImageSampleDrefExplicitLod` non-cube forms without Offset/MinLod to native intrinsics `@aurora.texture_sample_dref_lod[_array|_3d]`; cube and Offset/MinLod forms keep synthesized compare `TEX.CUBE`/`TEX.GRAD`, constant Lod 0 keeps legacy compare `TEX`. No new ISA opcode, descriptor field, MMIO, ABI or CTest row. Host `test_llvm_compiler`/`test_textures`/`test_conformance`/`test_extensions` PASS (82 advertised extensions), Python `tests.test_tld_lod` 19/19 and 37-test targeted subset PASS; standalone TMU bench PASS (`cycles=78440`, 1,488 instructions, 816 TLD/68 TXL, 605 faults; cache 91 cycles, shared cache 6,659 cycles/78 checks); fresh isolated-worktree default RTL build Verilator wall 658.726 s (312.804 MB/77 modules to 288.308 MB/366 files), ABI exact `L2 275/GpuMcu 240/CP 439/ROP 134/CU 238`, smoke 1,018/6,138/3,066 and G3 297/`max_pending=2` exact; RTL validation is the standalone TMU bench plus fresh build/default contracts (full RTL graphics differential not rerun); no full CTS claim |
| Tensor/cooperative matrix | legacy, out of scope and not advertised; excluded from the tracked list, and the harness rejects such case names |

V5 exit still needs: a pinned (unpatched upstream) dEQP build, full
Vulkan 1.3 **graphics draw** CTS coverage on RTL within practical simulator
time, and validation-layer-clean runs. The current bounded tracked subsets pass
on host and on the fast RTL sim selection, but they are not a full conformance
claim; [`17-release-gate.md`](17-release-gate.md) keeps the
`deqp-vk-api`/`deqp-vk-sim` rows honest about this scope. No board backlog item
remains; this throughput/validation gap is an explicitly deferred external
limit tracked in GitHub Issues
[#1](https://github.com/xia-shang/aurora-gpu/issues/1) and
[#2](https://github.com/xia-shang/aurora-gpu/issues/2).
