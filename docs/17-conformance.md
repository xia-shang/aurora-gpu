# 17 — Vulkan conformance subset plan (V5, graphics + general compute)

Status: **planning document; no CTS run exists.** This document defines the
dEQP-VK subset for the Vulkan 1.3 **graphics + general-compute** product scope,
the expected-failure policy and the command to run it when a dEQP build is
available. It does **not** contain a CTS pass, a subset pass or a conformance
claim. The release gate records the CTS row as `SKIP` until a real result log
exists; a skip is not a pass. The current Vulkan evidence is the CTest suite and
the LLVM-compiler gate described in [`05-vulkan.md`](05-vulkan.md) and
[`17-release-gate.md`](17-release-gate.md).

The advertised API is documented in [`05-vulkan.md`](05-vulkan.md) and
[`../sw/vulkan/README.md`](../sw/vulkan/README.md): Vulkan 1.3 core subset,
one physical device/queue, compute + headless graphics. Only features that
execute on the RTL path (or, for host reference coverage, are explicitly
labelled as the host reference path) may be advertised. Tensor cores, MMA,
`VK_KHR_cooperative_matrix` and LLM acceleration are **legacy, out of scope**
and must not be advertised. Unsupported work fails at creation time; there is
no silent fallback.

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

The subset is deliberately small and is defined in
[`conformance/subset.txt`](conformance/subset.txt). The selection rules are:

1. every advertised extension or core feature has at least one candidate
   case family, or the feature is not advertised;
2. a family is included only when its prerequisites are implemented (graphics
   pipeline stages, formats, memory types, descriptor types, image operations);
3. tensor cores, `MMA.*`, `VK_KHR_cooperative_matrix`, FP8/TF32/INT4 tensor
   formats and LLM kernels are out of scope; they are neither advertised nor
   included as expected failures;
4. no case is added because it is expected to pass; the candidate list is
   generated from the feature matrix, not from a result table;
5. the exact case names are resolved against the pinned dEQP build's case
   list before a run. The patterns are prefixes, not a claim that every
   matching case exists in every dEQP revision.

### 2.1 Tier A — core API / loader (host `RefBackend`)

Purpose: the ICD, loader interface, object lifetime, version and basic copy
semantics. Candidate families:

- `dEQP-VK.api.info.*` — instance/device properties and extension enumeration;
- `dEQP-VK.api.version_check.*` — API version negotiation;
- `dEQP-VK.api.object_management.*` — object create/destroy/lifetime;
- `dEQP-VK.api.copy_and_blit.core.buffer_to_buffer` — the buffer path;
- `dEQP-VK.api.smoke.*` — smoke initialization where the case exists;
- `dEQP-VK.compute.basic.*` — simple compute dispatch with storage buffers;
- `dEQP-VK.ssbo.*` — storage-buffer read/write cases;
- `dEQP-VK.pipeline.*.compute.*` — compute pipeline creation/binding subset;
- `dEQP-VK.synchronization.*` — only the timeline/synchronization2 cases that
  match the advertised feature set.

Swapchain/WSI, sparse, multiview, tessellation, geometry, ray-tracing and video
families are excluded.

### 2.2 Tier B — Vulkan 1.3 graphics + general compute (`AURORA_VK_BACKEND=sim`)

Purpose: the RTL `SimBackend` executes the same graphics and general-compute
work as the advertised path. Candidate families:

- `dEQP-VK.draw.*` — primitive assembly, culling, viewport/scissor and
  top-left raster coverage;
- `dEQP-VK.rasterization.*` — fill rules, interpolation, depth/stencil and
  multisample coverage;
- `dEQP-VK.fragment_operations.*` — early-Z, depth bounds, stencil ops and
  blending;
- `dEQP-VK.pipeline.*.graphics.*` — graphics pipeline creation/binding;
- `dEQP-VK.texture.*` and `dEQP-VK.image.*` — sampled images, filtering,
  wrap modes and TEX/TLD paths;
- `dEQP-VK.compute.*` — general compute dispatch, shared memory and barriers;
- `dEQP-VK.ssbo.*` and `dEQP-VK.ubo.*` — storage/uniform buffer paths;
- `dEQP-VK.synchronization.*` — timeline-semaphore/synchronization2 cases on
  the same queue submit path.

Graphics cases are dispatched through the RTL path and compared with the host
reference where the feature is labelled reference-only. Tensor/cooperative-
matrix cases are not run and are not reported as RTL results.

### 2.3 Explicitly out of scope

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
<case pattern> | <reason> | <upstream issue or decision id> | <expiry: commit or release tag>
```

Rules:

1. An entry is allowed only for a real, reproducible failure with a filed
   issue (ICD bug, dEQP bug, or a documented unsupported-feature decision).
   "Known failure" without a reason and an issue is rejected.
2. A failure not listed is a gate failure. An expected failure that
   unexpectedly passes is a maintenance failure: remove the entry in the same
   change.
3. Wildcards must not hide more than one test family. A wildcard that covers
   an unbounded set is rejected.
4. Every entry has an expiry (next release or a commit). An expired entry is a
   gate failure until re-justified or removed.
5. A feature that is not advertised must not appear as an expected failure;
   remove the case from the subset instead.
6. The list is checked in. Results logs are artifacts, not source: record the
   manifest/log path and hash, not a hand-written "PASS" table.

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

### 4.2 Run Tier A (host/API)

```sh
ICD="$PWD/build/vulkan/aurora_icd.x86_64.json"
OUT="$PWD/build/cts/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"

VK_ICD_FILENAMES="$ICD" \
VK_LOADER_DEBUG=error \
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
external/vk-gl-cts/build/external/vulkancts/modules/vulkan/deqp-vk \
    --deqp-vk-icd="$ICD" \
    --deqp-case='dEQP-VK.api.info.*' \
    --deqp-case='dEQP-VK.api.version_check.*' \
    --deqp-case='dEQP-VK.api.object_management.*' \
    --deqp-case='dEQP-VK.api.copy_and_blit.core.buffer_to_buffer' \
    --deqp-case='dEQP-VK.compute.basic.*' \
    --deqp-case='dEQP-VK.ssbo.*' \
    --deqp-case='dEQP-VK.pipeline.*.compute.*' \
    --deqp-validation=enable \
    --deqp-watchdog=enable \
    --deqp-crashhandler=enable \
    --deqp-log-filename="$OUT/TestResults.qpa"
```

The exact `deqp-vk` path and option names differ between dEQP revisions; check
`deqp-vk --help` for the pinned build. Do not silently drop an option: record
the exact command line in the result manifest. If a case family does not exist
in the pinned build, remove it from the subset file with a note; do not let the
command fail open.

### 4.3 Run Tier B (Vulkan 1.3 graphics + general compute, RTL)

```sh
VK_ICD_FILENAMES="$ICD" \
AURORA_VK_BACKEND=sim \
external/vk-gl-cts/build/external/vulkancts/modules/vulkan/deqp-vk \
    --deqp-vk-icd="$ICD" \
    --deqp-case='dEQP-VK.draw.*' \
    --deqp-case='dEQP-VK.rasterization.*' \
    --deqp-case='dEQP-VK.fragment_operations.*' \
    --deqp-case='dEQP-VK.pipeline.*.graphics.*' \
    --deqp-case='dEQP-VK.texture.*' \
    --deqp-case='dEQP-VK.image.*' \
    --deqp-case='dEQP-VK.compute.*' \
    --deqp-case='dEQP-VK.ssbo.*' \
    --deqp-case='dEQP-VK.ubo.*' \
    --deqp-case='dEQP-VK.synchronization.*' \
    --deqp-validation=enable \
    --deqp-watchdog=enable \
    --deqp-crashhandler=enable \
    --deqp-log-filename="$OUT/TestResults-sim.qpa"
```

Tier B needs a fresh `aurora_sim`; a stale simulator makes the result a SKIP,
not a pass (the same rule as the release gate). Tier B is a Vulkan 1.3
graphics + general-compute functional check; cooperative-matrix/tensor cases
are not run.

### 4.4 Result handling

1. Keep the QPA/XML log and the exact command line under
   `build/cts/<timestamp>/` (git-ignored). Record the path, SHA-256, dEQP
   revision, ICD revision, loader/layer versions and backend.
2. Compare failures with [`conformance/expected-failures.txt`]. Every failure
   must be listed; every listed failure that passes must be removed.
3. A validation-layer error is a failure even if the case reports pass.
4. A watchdog timeout or crash is a failure unless it is an already listed,
   reproducible driver bug with an expiry.
5. Update [`17-release-gate.md`](17-release-gate.md) only from the real log;
   the `deqp-vk` row stays `SKIP` until then.
6. The release gate does not parse QPA in this increment. A future
   `--deqp-result` mode should ingest a machine-readable summary and compare it
   with the expected-failure file; until that exists, the CTS row is manual
   evidence, not an automatic pass.

## 5. Current status and V5 gap

| Item | Current |
|---|---|
| dEQP-VK binary | not present in this environment; not downloaded by the gate |
| CTS result | **none**; no pass/fail is claimed |
| Expected-failure list | empty, because there is no run to derive one from |
| Validation layer | `VK_LAYER_KHRONOS_validation` is not installed in this environment |
| CTest | 12/12 host API/compute + 7/7 host graphics + 8/8 RTL compute/graphics/TMU entries (release gate; RTL rows are stale in a no-rebuild run) |
| LLVM compiler gate | 4/4 compiler entries pass with LLVM 18 `opt` |
| Graphics | RTL triangle/cube and TEX/TLD paths via the ICD and `tests/graphics/`/`tests/run_tex_sim.py`; host graphics/texture/MSAA CTests; no CTS result |
| Tensor/cooperative matrix | legacy, out of scope and not advertised; excluded from the subset and the release denominator |

V5 exit needs: a pinned dEQP build, a tracked **Vulkan 1.3 graphics +
general-compute** subset with a result log, an expected-failure list with no
unexplained failure, and validation-layer-clean runs. None of that exists
today; [`17-release-gate.md`](17-release-gate.md) records the `deqp-vk` row as
`SKIP`.
