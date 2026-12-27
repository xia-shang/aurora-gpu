# 17 — Release and verification gate (P0 graphics de-tensor revision)

Status: **P0 graphics de-tensor revision.** The gate scores the Vulkan 1.3
graphics + general-compute product scope: RTL triangle/cube, textured/MSAA ICD
demos, the RTL texture-unit differential and the TMU module benches are required
rows. Tensor/LLM/MMA/cooperative-matrix assets remain in the tree as **legacy**
but are labelled `legacy`, excluded from the required denominator and not
failed by `--strict`. The gate executes the available evidence, records what is
stale or missing as `SKIP`, and maps each row to V0–V5. It is **not** a release:
V1–V5 are open, the reused build artifacts are older than the checked-out
revision, and there is no CTS, full gem5 calibrated timing-model integration or FPGA evidence (offline recorded-table/event-queue v1–v6 timing evidence exists).
Nothing in this document turns a skip into a pass.

The companion Vulkan subset plan is
[`17-conformance.md`](17-conformance.md). The level definitions and evidence
rules are owned by [`14-verification-plan.md`](14-verification-plan.md); the
phase plan is [`13-real-gpu-roadmap.md` §4](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan),
and the product scope is [`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md).
The G0 harness this gate extends is [`15-g0-baseline.md`](15-g0-baseline.md).

## 1. What the gate does

`scripts/run_release_gate.sh` (Python driver `scripts/release_gate.py`) is the
command-level form of the G8.1 row. On every run it:

1. records the revision (`git rev-parse HEAD`, branch, dirty files, submodule
   SHAs), the host, the tool versions (including `ctest` and LLVM `opt`) and
   the RTL/sim configuration;
2. fingerprints the expected artifacts (path, mtime, size, SHA-256, symlink)
   **and their primary binaries**, and marks an artifact stale when it
   predates the last commit touching the sources it was built from;
3. runs the G0 matrix through `scripts/g0_gate.py` for the rows whose
   artifacts are usable (or reuses a G0 manifest with `--g0-manifest`);
4. adds the release-only rows: the split host API/compute, host
   graphics/texture/MSAA and RTL SimBackend CTest runs, the explicit
   LLVM-compiler CTest gate, the emulator litmus outcome-set gate, the RTL
   triangle/cube graphics demos, the RTL texture differential
   (`tests/run_tex_sim.py`), the TMU module benches (`tests/tmu/run.sh`), the
   G3 and L2 RTL differentials, the gem5 L0 architecture gate, the tracked
   dEQP-VK subset rows (`tests/cts/run_cts.py`; SKIP without `DEQP_VK_BIN`),
   the deterministic release-bundle row (`release_manifest.py bundle
   --verify-twice --skip-if-dirty`; SKIP on a dirty tree) and the V3/V4/V5
   level meta rows;
5. checks a fixed **count contract** per row (for example Python `1341` tests
   with no skip allowance for the legacy MMA suite, CTest `12` host
   API/compute + `7` host graphics + `9` RTL, `4` compiler tests, gem5 `32`
   vectors, `48` MCU stages), so a silently shrunken suite is a failure, not a
   smaller pass;
6. writes `build/release/<UTC timestamp>/manifest.json` with per-row
   PASS/FAIL/SKIP/LEGACY, the observed status for skipped stale rows, the
   V0–V5 mapping, artifact provenance and gaps; exits `0` only when the verdict
   is `PASS`.

The default run **never builds**. The G0 build steps are not invoked, the
required RTL triangle/cube and TMU rows run when their artifacts/tools exist,
and the GPU firmware is treated as an artifact rather than rebuilt. Legacy
tensor/LLM/MMA/cooperative-matrix rows are always listed as `legacy` SKIPs and
never contribute to the denominator, the level status or `--strict`.

## 2. Running it

### 2.1 Prerequisites

- built artifacts under `build/` **or** another checkout's `build/` via
  `--build-dir` (the manifest records that the artifacts are external);
- the pinned submodules for a complete run (`git submodule update --init
  --recursive`); the Python PicoRV32 checks fail without `thirdparty/picorv32`;
- system `ctest`, `make`, `gcc`; LLVM `opt` for the compiler tests (the path is
  baked into the CTest binaries at configure time);
- `sbt` and Verilator for the required TMU module benches (`tests/tmu/run.sh`);
  the RTL texture differential and triangle/cube rows need only
  `build/obj_dir/aurora_sim`;
- a built `gem5.opt` and RISC-V bare-metal GCC for the V3 L0 row. The gate
  accepts an external pinned binary with `--gem5-opt` and `--riscv-bin`; it
  records the binary's SHA-256 and the submodule gitlink, but it cannot prove
  which revision produced an external binary.

### 2.2 Commands

```bash
# Default: existing artifacts, no builds, stale artifacts are SKIPs.
scripts/run_release_gate.sh --build-dir build

# Diagnostic run: execute stale rows for regression signal.  The rows still
# record SKIP with observed_status; stale evidence is never a release pass.
scripts/run_release_gate.sh --build-dir build --run-stale

# Full release policy: no SKIP tolerated.  This needs a fresh in-tree build
# and the checked-out submodules.  The RTL triangle/cube rows are required and
# run by default when the simulator exists.
scripts/run_release_gate.sh --build-dir build --strict

# Reuse an existing G0 manifest (the G0 revision must match HEAD).
scripts/run_release_gate.sh --build-dir build \
    --g0-manifest build/g0/<timestamp>/manifest.json

# Worktree without its own .tools, using the main checkout's built gem5 and
# RISC-V toolchain; the artifacts are still marked external.
scripts/run_release_gate.sh \
    --build-dir /path/to/main/build \
    --gem5-opt /path/to/main/thirdparty/gem5/build/RISCV/gem5.opt \
    --riscv-bin /path/to/main/.tools/riscv/usr/bin

# Optional heavy rows.
scripts/run_release_gate.sh --module-tbs   # standalone Verilator TBs

# Inspect the matrix without running it.
scripts/run_release_gate.sh --list
```

### 2.3 Modes

| Flag | Effect |
|---|---|
| *(none)* | No build. Required graphics/TMU rows run when their artifacts/tools exist; missing/stale rows are SKIPs. Optional and meta rows are SKIPs; legacy rows are not scored. |
| `--build-dir DIR` | Use artifacts from another directory. Project artifacts from outside this worktree are **SKIPs** by default (smoke evidence is not release evidence). |
| `--allow-external-artifacts` | Allow foreign project artifacts to run. They stay marked `external`, force `complete=false`, and are a `--strict` failure. Diagnostic only. |
| `--run-stale` | Execute rows whose artifacts are stale, for diagnosis. The final status remains SKIP with `observed_status` and the stale artifact named. |
| `--slow` | Deprecated compatibility flag. The required `rtl-triangle` and `rtl-cube` rows always run when the simulator exists. |
| `--module-tbs` | Run the standalone SharedMem/MMU/ROP/CP/CP-context TBs. They rebuild RTL; this is the one opt-in heavy row. |
| `--build-firmware` | Let the MCU test rebuild `build/gpu-fw` instead of using the existing image. Requires RISC-V GCC on `PATH`. |
| `--strict` | Any non-legacy SKIP (row, in-suite test, meta or optional row) fails the run. Legacy tensor/MMA rows are exempt. Also fails on a dirty tree, external artifacts, or an unchecked-out `thirdparty/gem5`. |
| `--g0-manifest PATH` | Reuse a G0 manifest instead of running the G0 matrix. A revision mismatch is a gate error. |
| `--only a,b` | Run only the named release rows; everything else is a SKIP. Useful for one-row diagnosis. |
| `--gem5-opt`, `--riscv-bin`, `--tools-dir` | External tool locations; recorded in the manifest. |

### 2.4 Deterministic release-bundle manifest

`scripts/release_manifest.py` is the offline, clean-tree companion to the
execution gate.  It does not run tests and it is **not** a release verdict; it
records the release-bundle source/document/licence inventory and its SHA-256
digests so a bundle can be reproduced and audited.  The runtime gate manifest
(section 4) and the bundle manifest (section 4.1) are separate schemas.

```bash
# Clean-tree check + deterministic manifest (default output under build/).
python3 scripts/release_manifest.py build \
    --out build/release-bundle/manifest.json

# Check the current tree/bundle for missing, modified or unexpected files.
python3 scripts/release_manifest.py verify \
    --manifest build/release-bundle/manifest.json --check-git

# Materialize a byte-reproducible staged bundle plus manifest.json.
python3 scripts/release_manifest.py bundle --out-dir build/release-bundle

# Also write a deterministic normalized source archive and check the archive
# digest twice (normalized mtime/ownership/mode/order).
python3 scripts/release_manifest.py bundle \
    --out-dir build/release-bundle \
    --archive build/release-bundle.tar --verify-twice

# Standalone archive/verification of an existing manifest.
python3 scripts/release_manifest.py archive \
    --manifest build/release-bundle/manifest.json --root . \
    --out build/release-bundle.tar --verify-twice
python3 scripts/release_manifest.py verify \
    --manifest build/release-bundle/manifest.json --root . \
    --archive build/release-bundle.tar --archive-sha256 <sha256> \
    --manifest-sha256 <manifest-sha256> --verify-twice

# Release-gate row form: skips with exit 77 if the worktree is dirty.
python3 scripts/release_manifest.py bundle \
    --out-dir build/release-bundle --archive build/release-bundle.tar \
    --verify-twice --skip-if-dirty

# Include an explicitly built release artifact by hash (repeatable).
python3 scripts/release_manifest.py build \
    --artifact build/obj_dir/aurora_sim \
    --artifact build/gpu-fw/gpu_fw.bin \
    --out build/release-bundle/manifest.json
```

What `build` enforces:

* a clean git tree separating **tracked modifications** and
  **untracked-and-unignored files** from **ignored build/environment artifacts**:
  ignored files such as `.agents/`, `build/`, `*.log`, `*.out`, `.tools/` and
  `.worktrees/` are allowed and never enter the manifest; unknown untracked
  files are still rejected;
* a real `HEAD` commit and the required commit trailer
  `Co-authored-by: dsh deepseek-v4.1-flash <dsh@deepseek.com>` separated by a
  blank line; `--no-trailer` is an explicit diagnostic override;
* required release paths (`LICENSE`, `README.md`, `THIRD_PARTY_NOTICES.md`,
  `docs/06-verification.md`, `docs/17-release-gate.md`,
  `scripts/release_gate.py`, `scripts/release_manifest.py`,
  `scripts/run_release_gate.sh`, `tests/test_release_manifest.py`);
* Apache-2.0-only licensing: `LICENSE` must be Apache-2.0, every
  `SPDX-License-Identifier` present must be exactly `Apache-2.0`, the release
  tool/test carry the header, and source headers may not declare GPL/BSD/MIT/
  proprietary licences or a vendor copyright;
* no forbidden vendor or legacy-accelerator names/blobs: vendor/legacy name
  tokens and binary-blob suffixes are rejected, tracked binary files are
  limited to PNGs under `docs/images/`, and explicit `--artifact` binaries are
  scanned for a small vendor/accelerator marker set; legacy tensor/MMA/LLM
  source assets are excluded from the bundle inventory rather than claimed as
  product scope; tracked symlinks/special files and paths traversing a symlink
  component are rejected instead of followed;
* optional `--scope-prefix PREFIX` checks that files changed by `HEAD` (or
  `--scope-base REF..HEAD`) stay inside the supplied path scope;
* deterministic ordering and output: paths sorted, JSON keys sorted, no
  timestamps, mtimes, hostnames or durations.

`verify` reports four separate categories: tracked modifications, unexpected
untracked-and-unignored files (never blessed, including untracked symlinks),
ignored build/environment artifacts (allowed and counted, never tree dirt), and
manifest drift (missing/extra manifest entries, missing files/artifacts,
SHA-256/size/mode mismatches, missing required licence/notice entries, policy
violations, unsafe paths/symlink escapes, non-sorted manifests and tampered
summary/required metadata).  In a git worktree the classification comes from
git's own tracked/untracked/ignored sets; in a staged bundle it walks files
without following symlinks.  `--check-git` requires no tracked modifications or
untracked-unignored files, a matching HEAD commit/tree and the commit trailer
while allowing ignored environment artifacts.  `bundle` copies the manifest
files with normalized `0` mtimes and `0644`/`0755` modes and writes
`manifest.json`; it verifies the staged manifest file is canonical and
re-reads its canonical SHA-256 twice; `--skip-if-dirty` returns 77 with an
explicit skip line for release-gate orchestration.  An optional archive is a
path-sorted USTAR stream with fixed `0` mtime, `0` uid/gid, empty owner names
and normalized modes, whose SHA-256 digest is reproducible and checked twice;
`verify` can pin both `--manifest-sha256` and `--archive-sha256` and verify
both twice (`--verify-twice`).  Generated bundle output/archives are git-ignored
and never checked in.  A successful bundle manifest does not claim a
pinned dEQP-VK CTS result, FPGA/board evidence or a full SoC artifact matrix.

### 2.5 Clean-room/licence/vendor-name/security audit

`scripts/clean_room_audit.py` is a deterministic static audit over every
git-tracked deliverable and document (schema `aurora-clean-room-audit/1`). It
checks Apache-2.0 licence/notices and that every present SPDX header is
Apache-2.0-only (new audit tooling must carry the header), forbids vendor
tokens in tracked paths/content while allowing generic `bare-metal`/lowercase
`arm`, rejects tracked symlinks and binary blobs outside `docs/images/*.png`,
and flags private-key/credential-shaped secrets. Legacy out-of-product
accelerator assets are counted and path/SPDX-checked; older baseline source
files without SPDX headers are reported as the honest
`spdx_missing_source_files` coverage gap. Policy definitions and intentional
negative-fixture scanner tests are declared `policy_self_files` (including the
release-manifest policy and portable-matrix vendor scanner/tests), while all
other tracked paths/content are scanned. The audit is not legal review or
conformance evidence and does not turn a bundle into a release verdict.

```bash
python3 scripts/clean_room_audit.py --out build/clean-room-audit.json
PYTHONPATH=sw:tests python3 -m unittest tests.test_clean_room_audit
```

## 3. Gate policy

### 3.1 Freshness and provenance

The release gate is stricter than G0 about stale artifacts:

| Situation | Default | `--run-stale` | `--strict` |
|---|---|---|---|
| Artifact newer than its source commit | run | run | run |
| Artifact older than its source commit | **SKIP** with path/mtime/commit | run, but final status **SKIP**; `observed_status` recorded | **FAIL** (skip) |
| Artifact missing | SKIP | SKIP | FAIL |
| Project artifact from outside this worktree | **SKIP** (rebuild here) | same | FAIL |
| Project artifact outside, with `--allow-external-artifacts` | run, `complete=false`, gap | same | FAIL |
| `thirdparty/gem5` not checked out | run external `gem5.opt`, gap | same | FAIL |
| Artifact changes during the run | **FAIL** (concurrent build) | **FAIL** | **FAIL** |
| Worktree dirty | run, `complete=false`, gap | same | FAIL |
| Python suite has skipped tests | PASS if within the documented allowance | same | FAIL (a skip is not a pass) |

`gem5.opt` is treated as a **tool**, not a project artifact: an external
pinned binary may run the L0 arch gate, but it is recorded by SHA-256 and the
build revision is not provable from this worktree. `complete` is `true` only
for a PASS with no SKIPs, no in-suite skips, no stale or external artifact, a
clean tree, all submodules checked out, no artifact changed during the run and
every level PASS. A `PASS` verdict with `complete=false` means "the rows that
could produce evidence passed"; it is not a release.

### 3.2 Count contract

These counts are part of the gate. A change that shrinks the suite, drops a
CTest entry or changes the goldens updates this table **and** the gate in the
same change.

| Row | Expected |
|---|---|
| `python-suite` | 1341 tests, `OK`, 0 skips; the legacy `test_mma_model.py` suite is excluded from this denominator |
| `timing-v7-trace` | PASS line + `gem5 adapter checks=` (offline event-queue trace/replay) |
| `calibration-v7` | `PASS: v7 calibration/holdout report` (explicit fitted/exact/structural annotations) |
| `soc-portable-matrix` | `PORTABLE MATRIX PASS rows=5` (host-side portable/contract checks) |
| `coverage-matrix` | `PASS coverage matrix (14 features, ...)` (positive/negative/combo inventory + gaps) |
| `libaurora-unit` | 415 checks |
| `libaurora-integration` | 109 checks |
| `litmus-emulator` | 54 variants, only permitted outcomes |
| `vulkan-ctest-host` | 12/12 host API + general-compute entries, 100% |
| `vulkan-ctest-graphics` | 7/7 host graphics/texture/MSAA entries, 100% |
| `vulkan-ctest-rtl` | 9/9 RTL SimBackend compute/graphics/TMU entries, 100% |
| `llvm-compiler` | 4/4 compiler entries, 100%, `llvm_compiler` not skipped |
| `rtl-vecadd` | 32/32 words |
| `rtl-atomics` | 1,344/1,344 words |
| `rtl-coalesce` | 9 kernels |
| `rtl-mcu` | 48 named stages |
| `g3-rtl` | `g3_warp_dual` + `g3_smem_bank` PASS |
| `l2-rtl` | 7 kernels |
| `rtl-triangle` / `rtl-cube` | 16,384 RGB pixels each (required) |
| `rtl-tex` | 5 positive TEX/TLD cases exact + 3 fault cases |
| `tmu-unit` | `tmu-tb summary:` + `cache-tb summary:` |
| `soc-default` / `soc-ring` / `soc-mmu` | `soc_tb: PASS` |
| `soc-shared-rtl` | `PASS legacy-shared` + `SOC MATRIX SUMMARY PASS rows=1` (8 evidence + 1 output word; SKIP 77 if firmware/SoC artifacts absent or stale) |
| `gem5-arch-gate` | 32 golden vectors (`0x20`) |
| `deqp-vk-api` | 729 tracked Vulkan 1.1 host cases when `DEQP_VK_BIN` is set; SKIP otherwise |
| `deqp-vk-sim` | 21 tracked sim cases when `DEQP_VK_BIN` and `aurora_sim` exist; SKIP otherwise |

The four legacy tensor/LLM/MMA/cooperative-matrix entries
(`llm_extensions`, `coopmat_lowering`, `demo_llm`, `demo_coopmat`) and the
standalone MMA model/system rows are not part of any count above.

### 3.3 What a skip means

`SKIP(reason)` is an explicit statement that the gate did not produce evidence,
not that the feature is absent. Typical reasons are a stale artifact, a
missing tool, a missing optional build, or an unstarted level. The level table
in the manifest keeps those rows visible; the strict mode turns every non-legacy
one of them into a failure. A `legacy` row is an explicit statement that the
row belongs to the retired tensor/LLM/MMA scope: it stays visible, is excluded
from the required levels and denominator, and `--strict` ignores it.

## 4. The manifest

Schema `aurora-release-manifest/1`, written to
`build/release/<UTC timestamp>/manifest.json` (git-ignored; commit the
summary/hash, not the bulky log tree).

| Field | Content |
|---|---|
| `verdict` | `PASS` iff no scored row failed and no gate/provenance error occurred |
| `complete` | PASS with no skips, no in-suite skips, clean tree, in-tree fresh artifacts, submodules checked out, all levels PASS |
| `mode` | flags, build/out directory, tools, selected G0 rows |
| `revision` | SHA, branch, dirty files, submodule states/SHAs |
| `host`, `tools`, `config` | host, tool versions (including `ctest`, LLVM `opt`, gem5), RTL configuration |
| `artifacts` | per artifact: primary path, files, mtime, size, SHA-256, stale/stale-against, external flag |
| `artifact_changes` | artifacts whose fingerprint changed during the run (a concurrent build); non-empty is a `FAIL` |
| `g0` | G0 manifest path, verdict, summary, reuse/error state |
| `steps` | per row: levels, kind (`core`/`optional`/`meta`/`legacy`), status, `observed_status`, command, requires, counts, `count_check`, log, reason, copied artifacts |
| `levels` | per V-level: `status`, scored rows, informational rows, scope, `closure: open`, missing evidence |
| `summary` | PASS/FAIL/SKIP counts, legacy-row count, in-suite skips, `skip_categories`, `skipped_rows_detail` (id/category/reason), level statuses |
| `skip_category` | per SKIP row: `not_selected`, `meta_open`, `legacy_excluded`, `artifact_missing`, `artifact_stale`, `external_artifact`, `missing_tool`, `slow_opt_in`, `opt_in`, `g0_not_included`, `count_contract`, `strict_policy` or `other` |
| `clean_tree_proof` | HEAD/branch/dirty files/submodules and strict-policy clean-tree enforcement |
| `manifest_reproducibility` | deterministic source/document/licence bundle manifest digest built twice (`manifest_sha256`, files/bytes, `reproducible`, policy issues, `clean_tree`); non-reproducible bundle fails the gate |
| `gaps` | human-readable list: failures, non-legacy skips, stale/external artifacts, unchecked submodules, dirty tree, unstarted levels |

### 4.1 Release-bundle manifest (separate schema)

`scripts/release_manifest.py` writes schema `aurora-release-bundle/1` (default
`build/release-bundle/manifest.json`; git-ignored).  It contains no wall-clock
timestamps: `revision` (commit/tree/subject/trailer/clean), `policy`
(allowlists, required paths, Apache-2.0-only header rule, excluded legacy
count), `summary` (category counts/bytes), `submodules` (gitlinks) and sorted
`files` entries with `path`, `category`, `sha256`, `size`, `executable` and
`required`.  The archive digest is not embedded in the manifest (which would
be self-referential); it is reported by `bundle`/`archive` and can be supplied
to `verify --archive-sha256`.  `tests/test_release_manifest.py` covers modified
tracked files, unexpected untracked files, allowed ignored artifacts,
missing-artifact/licence/notice detection, tampered/stale manifests, symlink
escapes, forbidden vendor/legacy names and blobs, Apache-2.0-only headers,
scope/trailer checks, deterministic ordering and reproducibility across mtime
changes, and the normalized archive digest verified twice.

### 4.2 External-evidence closure ledger

`scripts/evidence_closure.py` (schema `aurora-g8-external-closure/1`) writes
a deterministic offline closure record for the G8 residual scope. It never
runs CTS/FPGA/gem5/board soak and never upgrades a missing prerequisite into a
pass: every `claims.*` flag (`conformance_claim`, `hardware_claim`,
`synthesis_claim`, `board_claim`, `soak_24h_claim`) stays `false`, and each
external item is `external-blocked` when its prerequisite is absent or
`available-not-run` when merely present. The fixed deferred/bounded records
cover the 24 h board-soak proxy (`deferred-bounded-proxy`), flat DRAM/controller
model, scripted-only fault injection and maintenance-based coherence fabric.
The ledger also pins the checked-in default-contract anchors (`1018 / 6138 /
3066`, G3 `297 / max_pending=2`, L1D `410` / L1I `306` / L2 `1064`) and audits
the harness honesty markers in `tests/cts`, `tests/fpga`, `tests/soc` and
`docs/soc.md`. Tampered claim flags, forged statuses, changed counts or missing
referenced evidence are rejected loudly by `--verify-report` and the unit
tests.

```sh
python3 scripts/evidence_closure.py --out build/release/evidence-closure.json
python3 scripts/evidence_closure.py --verify-report build/release/evidence-closure.json
PYTHONPATH=sw:tests python3 -m unittest tests.test_evidence_closure
```

## 5. Current matrix

This table records the required row inventory and the last known status for
each row family. Re-run the gate before quoting any status as evidence; the
Batch-15 release-candidate merged-base host/Python regressions and pre-merge
fresh-build baseline are recorded separately in
[`06-verification.md`](06-verification.md) §13, and a full strict
release-gate run is still not claimed. A previous no-build run on stale
in-tree artifacts had no fresh artifact provenance for every row, so the
corresponding RTL rows were `SKIP`s.

| ID | Levels | Kind | Last status / evidence |
|---|---|---|---|
| `python-suite` | V0 | core | PASS on the 1341-test non-legacy denominator; the legacy MMA model suite is excluded |
| `libaurora-unit` | V0 | core | 415 mock checks |
| `litmus-emulator` | V1 | core | 54 variants, permitted outcomes only; emulator model, **not** RTL memory-model evidence |
| `vulkan-ctest-host` | V5 | core | 12 host API + general-compute entries |
| `vulkan-ctest-graphics` | V5 | core | 7 host graphics/texture/MSAA entries |
| `vulkan-ctest-rtl` | V5 | core | 9 RTL compute/graphics/TMU entries; needs `build/obj_dir/aurora_sim` |
| `llvm-compiler` | V5 | core | 4 compiler entries, `llvm_compiler` must pass (LLVM 18 `opt`) |
| `libaurora-integration` | V2 | core | 109-check expectation |
| `rtl-vecadd` | V2 | core | 32/32-word expectation |
| `rtl-atomics` | V1/V2 | core | 1,344/1,344-word expectation |
| `rtl-coalesce` | V1/V2 | core | 7-kernel expectation |
| `rtl-mcu` | V1/V2 | core | 48-stage expectation |
| `g3-rtl` | V2 | core | `g3_warp_dual`/`g3_smem_bank` expectation |
| `l2-rtl` | V2 | core | 7-kernel expectation |
| `rtl-triangle` | V2 | core | required 16,384-pixel triangle/depth RTL demo |
| `rtl-cube` | V2 | core | required 16,384-pixel cube RTL demo |
| `rtl-tex` | V1/V2 | core | required TEX/TLD RTL-vs-model differential (5 positive + 3 fault cases) |
| `tmu-unit` | V0/V1 | core | required TextureUnit + TextureCache module benches |
| `soc-default` | V2 | core | `soc_tb: PASS` (no in-tree SoC build in the last run) |
| `soc-ring` | V2 | core | `soc_tb: PASS` (no in-tree SoC build in the last run) |
| `soc-mmu` | V2 | core | `soc_tb: PASS` (no in-tree SoC build in the last run) |
| `soc-shared-rtl` | V2 | core | full-system Verilator `legacy-shared` shared-memory/barrier row + summary digest verification; explicit SKIP with `SOC SHARED SKIP` when the fresh firmware/SoC artifacts are absent or stale |
| `gem5-arch-gate` | V3 | core | 32/32 golden vectors; external `gem5.opt` tool, SHA-256 recorded, build revision not provable here |
| `timing-v7-trace` | V3 | core | PASS: offline gem5-style event-queue trace/replay + 16/16 adapter checks (no gem5 binary run) |
| `calibration-v7` | V3 | core | PASS: CPU/CU/L2/DRAM/ROP/TMU fitted/exact bounds + structural CU/DMA/MCU annotations + 5-seed stability |
| `soc-portable-matrix` | V2 | core | PASS: 5 host-side portable/board/fault/24h-plan/FPGA-lint rows (not board/FPGA/soak execution) |
| `coverage-matrix` | V0/V5 | core | PASS: 14 features / 1,074 matched entries / 20 explicit gaps (name-derived inventory, not structural coverage) |
| `module-tbs` | V1 | optional | SharedMem/MMU/ROP/CP/CP-context TBs rebuild RTL; pass `--module-tbs` |
| `python-suite-legacy-mma` | V0 | legacy | excluded MMA model/coopmat suite; not scored |
| `vulkan-ctest-legacy` | V5 | legacy | `llm_extensions`, `coopmat_lowering`, `demo_llm`, `demo_coopmat`; not scored |
| `g5-mma-system` | V2/V5 | legacy | MMA system differential; no MMA build is required |
| `v3-calibrated-timing` | V3 | meta | v1/v2/v3/v4/v5/v6 recorded-table and offline event-queue/coherence timing evidence exists (v5 structural traces, v6 engine/CQ event ordering and recorded-trace replay); full gem5 cache-event integration, DRAM protocol and generalization remain open |
| `fpga-emulation` | V4 | meta | explicit external-blocked record: no synthesis toolchain/board supplied; `tests/fpga/run_fpga_trial.py` records portable constraints audit (82 product files, legacy excluded; `source_tree_sha256=d22853dd5f70def522501e3fe9b9f9d600c2281e4714b0a420bb691109d4bbc3`) and 6-item gap list; no synthesis/bitstream/timing/board-soak evidence |
| `release-bundle` | V5 | core | deterministic manifest + archive digests verified twice; SKIP (77) on dirty tree; `--verify-twice --skip-if-dirty` |
| `deqp-vk-api` | V5 | core | tracked dEQP-VK host subset (22 cases); explicit external-blocked SKIP without a user-supplied `DEQP_VK_BIN` (`conformance_claim=false`); optional SHA-256 pin via `--deqp-sha256`/`DEQP_VK_BIN_SHA256`; non-zero exit/duplicate results fail |
| `deqp-vk-sim` | V5 | core | tracked dEQP-VK RTL graphics/compute subset (21 cases); explicit external-blocked SKIP without `DEQP_VK_BIN`/`aurora_sim`; same SHA-256 pin/exit/duplicate policy; no conformance claim |

### 5.1 Level status

| Level | Gate status | What is actually established |
|---|---|---|
| V0 | **PASS** (partial, closure open) | Python ISA suite and libaurora pass; module TBs/formal/coverage are not in the default run |
| V1 | SKIP (release gate) | litmus passes 54 permitted variants on the emulator (not RTL memory-model evidence); pre-merge fresh default-profile RTL/standalone contracts are recorded in `docs/06` §12/§13, while merged-base fresh default/RTL rerun is blocked by the shared-lock queue and recorded as a gap in §13; full release-gate RTL subsystem rows and RTL memory-model litmus remain open |
| V2 | SKIP (release gate) | merged default fresh build + contracts and host sweep are recorded in `docs/06` §22 (Python 1,300 / non-legacy 1,271; configured CTest 275/165; host 97 PASS + 4 SKIP + 1 honest CTS FAIL; smoke/G3/L1D/L1I/L2 contracts exact); full 275-row CTest, full 14-row SoC rerun, arbitrary fault injection and 24 h soak remain open |
| V3 | SKIP | gem5 **L0** passes 32 vectors; offline recorded-table/event-queue v1–v6 timing evidence exists, but full gem5 event-queue/cache-hierarchy integration remains open |
| V4 | SKIP | external-blocked: no synthesis/FPGA toolchain or board supplied; static portable-constraints audit and explicit gap list only |
| V5 | SKIP (release gate) | configured CTest **364 rows / 209 `SKIP_RETURN_CODE` properties**; targeted host Vulkan/render/compiler/descriptor/query/sync/format rows and the Vulkan 1.1 final host checks pass (see `docs/06` §72-§77); local compatibility run of the tracked Vulkan 1.1 host subset is **729/729 PASS** on the patched 1.3.9.2 binary, and official 1.1.6.3 diagnostic probes pass 411/412 of the available tracked host leaves (only environment `api.version_check.version` fails), 830/876 depth/stencil resolve (0 fail, 46 NotSupported), 1,314 subgroup cases (0 fail, 93 NotSupported) and 228 multiview cases (0 fail, 32 NotSupported); dEQP-VK harness SKIPs (exit 77) without `DEQP_VK_BIN`; full 544,882-test official CTS caselist, RTL graphics-draw CTS throughput and validation-layer-clean conformance remain open |

`V0 = PASS` here means the V0 rows that ran passed. It does **not** mean V0
closure: the missing list in the manifest (`levels.V0.missing`) is the
authority.

### 5.2 Gaps recorded by this run

- A previous no-build run had no in-tree RTL/SoC simulator, SoC firmware or
  `thirdparty/gem5`, so the corresponding rows were SKIPs. The Batch-15 RC
  worktree has a pre-merge fresh default build baseline plus a merged-base fresh
  Vulkan build/CTest configure and host runs recorded in `docs/06` §13; the
  merged-base fresh default/SoC rebuild was blocked by the saturated shared
  build lock (honest gap) and no complete strict release gate run has been
  claimed; project artifacts from another checkout remain rejected by default.
- `thirdparty/gem5` source is present in the RC worktree, but no fresh
  `gem5.opt` binary was rebuilt in the RC run; the V3 L0 architecture gate is
  not claimed as re-run here, and full gem5-integrated calibrated timing
  remains open.
- The legacy MMA model suite is excluded from the Python denominator; no MMA
  skip is counted as evidence.
- Full gem5-integrated calibrated timing (offline v1–v7 recorded-table/event-queue/trace/calibration evidence exists, with an explicit deferred-external integration record), V4 FPGA (external-blocked static feasibility audit + 5-item requirements/missing list) and a real V5 CTS result (explicit external-blocked SKIP) are absent. The CTS harness is hash-pinnable and fails loudly on pin mismatch, non-zero dEQP exit or duplicate/conflicting result lines, but still SKIPs without a user-supplied `DEQP_VK_BIN`; `python3 scripts/clean_room_audit.py` provides the deterministic clean-room/licence/vendor-name/security audit over all tracked deliverables (documented SPDX coverage gap remains for older baseline source files).
- A development diagnostic against the shared main-checkout `build/` executed
  stale rows. The gate now (a) rejects foreign project artifacts unless
  `--allow-external-artifacts` is passed and (b) fails the run if any
  fingerprinted artifact changes during the run. Neither failure is an RTL
  bug; both are provenance failures.

## 6. What remains for G8

### 6.1 To make a release run possible

1. Check out the pinned submodules (`picorv32`, `gem5`).
2. Rebuild at the frozen revision: `scripts/build_sim.sh`,
   `scripts/build_soc.sh`, `scripts/build_gpu_fw.sh`,
   `cmake --build build/vulkan`, run the TMU/TEX benches once with
   `tests/tmu/run.sh`, and build `gem5.opt` with
   `thirdparty/aurora-gem5/tests/build_gem5.sh`.
3. Build and verify the deterministic source/document/licence bundle:
   `python3 scripts/release_manifest.py build --out build/release-bundle/manifest.json`
   and `python3 scripts/release_manifest.py verify --manifest build/release-bundle/manifest.json --check-git`
   (optionally add built artifacts with `--artifact`).
4. Run `scripts/run_release_gate.sh --strict` and require
   `verdict: PASS`, `complete: true`, zero non-legacy skips and no gaps.
5. Only then attach the execution manifest, bundle manifest, CTS result and
   calibration/FPGA reports to the release checklist.

### 6.2 Remaining V2–V5 work

| Level | Remaining work before G8 exit |
|---|---|
| V0 | Module TBs in the default gate, formal properties, coverage, ALU/FPU/L1/L2/scheduler benches, random ISA differential (RTL vs emulator) |
| V1 | CU pipeline, L2 and IOMMU/TMU subsystem TBs, constrained-random, formal arbiters/MMU/ring invariants, RTL litmus (MEMBAR is a no-op today) |
| V2 | Full-system UMA/DRAM, IOMMU, contexts/preemption, fault matrix (AXI/ECC/IOMMU/hang), 24 h soak; the current SoC is 4 MiB on-chip SRAM and a bring-up rasterizer |
| V3 | Wire the event-queue/coherence model into gem5 C++/Python and classic/Ruby caches, build/run pinned gem5 with Aurora overlay and record integrated calibration/held-out error tables; offline v6/v7 models + deferred-external record only (`tests/gem5/run_external_record.py`) |
| V4 | External-blocked: synthesis toolchain/board/emulator not supplied; static portable constraints audit + 5-item resource/flow requirements (`tests/fpga/run_fpga_trial.py`); no bitstream/frequency/utilization/power or 24 h board soak |
| V5 | A real pinned run of the tracked dEQP-VK **Vulkan 1.3 graphics + general-compute** subset with no unexplained failure, a validation-layer-clean result, and RTL graphics/texture/MSAA coverage beyond the current ICD demos; the harness (SHA-256 pin + exit/duplicate checks) and expected-failure policy exist, the result does not |

G8.2–G8.7 remain open. This increment only makes the current evidence
executable, count-checked, provenance-checked and honest about its gaps. The
legacy tensor/LLM/MMA/cooperative-matrix rows are kept visible but are not part
of the product scope, the denominator or the V5 exit criteria.
