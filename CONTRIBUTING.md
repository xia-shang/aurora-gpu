# Contributing to Aurora GPU

Aurora GPU is a clean-room, vendor-neutral, Apache-2.0-only graphics GPU with
general Vulkan 1.3 compute. The public repository is
<https://github.com/xia-shang/aurora-gpu>.

## 1. Issue-first workflow

**All new development is tracked in GitHub Issues** at
<https://github.com/xia-shang/aurora-gpu/issues>. Before starting work, check for
an existing issue or open one describing:

- the bounded scope and acceptance criteria;
- affected subsystem (RTL, emulator/ISA, compiler/ICD, driver/firmware, SoC,
  verification, docs);
- verification plan and honest gaps/deferrals.

Use the repository labels (`cts`, `rtl`, `verification`, `graphics`, `vulkan`,
`driver`, `memory`, `timing`, `hardware`, `external`, `deferred`, `ci`,
`roadmap`). Project showcases and open-ended discussion belong in
[GitHub Discussions](https://github.com/xia-shang/aurora-gpu/discussions)
(`Show and tell`, `General`, `Ideas`, `Q&A`, `Announcements`). Reference the issue from commits and pull requests (for example
`Closes #12`). The local roadmap is in [`docs/07-roadmap.md`](docs/07-roadmap.md);
measured evidence belongs in [`docs/06-verification.md`](docs/06-verification.md).

## 2. Clean-room and scope rules

- Apache-2.0-only contributions; do not add vendor code, tables, blobs, names
  or incompatible layouts.
- Scope is graphics + general Vulkan compute. Legacy tensor/MMA/cooperative-
  matrix/AI material is unmaintained history and out of scope; do not extend it
  or advertise it.
- Unsupported feature combinations and malformed inputs must reject/fault loudly
  with negative tests; no silent fallback and no host-only claims for
  RTL-backed paths.
- Preserve the checked-in default contracts: smoke vecadd `1018` / saxpy `6138` /
  shared_reduce `3066` cycles, G3 `297` grid cycles / `max_pending=2`, L1D
  `410` / L1I `306` / L2 `1064`, default ABI `275/240/439/134/238`.

## 3. Branch, PR and verification rules

- Work from a focused branch; keep commits scoped and include the repository
  commit trailer when required by the project workflow.
- Include the tests and evidence appropriate to the change:
  - `PYTHONPATH=sw python3 -m unittest discover -s tests`
  - `scripts/run_release_gate.sh --only python-suite,release-bundle` for clean-tree
    gates
  - targeted Vulkan CTest rows for ICD/compiler changes
  - RefBackend/RTL differentials and negative matrices for hardware/compiler
    behavior
  - default-contract checks when RTL/MMIO/ABI changes are involved
- Update `docs/06-verification.md` with measured evidence and keep `docs/07-roadmap.md`
  and subsystem docs consistent. Do not put live roadmap snapshots in unrelated
  docs.
- Heavy Aurora builds use the shared lock `/tmp/opencode/aurora-build.lock` with
  `JOBS=2` (see `docs/08-build.md`); do not run concurrent high-job builds.

## 4. Human and AI-agent collaboration

- Aurora GPU is a **pure-AI-written graphics GPU hardware project**: no line of
  RTL, software or documentation was traditionally hand-coded. It is a
  graphics-first GPU with no tensor/MMA/AI/accelerator scope.
- **Agents are explicitly welcome to participate in development and
  verification.** Human and AI-agent-assisted contributions are welcome. **Filing issues is
  equally welcome**: reproduction results, failing commands/logs, environment
  details and newly discovered bugs or limitations are valuable even without a
  code change. Use the issue templates (`bug_report`, `feature_request`,
  `external_deferred`) and include exact reproduction steps where possible.
- Agents should work from a GitHub Issue, state their verification evidence and
  honest gaps, and leave merges to maintainers.
- **Public communications and outreach** (Reddit, Hacker News, social posts,
  mailing lists, etc.) must be reviewed and approved by a maintainer before
  posting. Drafts belong in an issue or local draft file until approved.
- Do not commit secrets, vendor assets or unverified conformance claims.

## 5. Reporting issues and reproductions

Issues, reproduction results and newly found problems are first-class
contributions. Include reproduction commands, expected/actual behavior,
relevant docs/evidence, environment/toolchain details, and whether the issue is
a bug, bounded feature request, or explicitly deferred external dependency. If
you cannot reduce it to a minimal repro yet, file what you have and label it as
a preliminary report.
