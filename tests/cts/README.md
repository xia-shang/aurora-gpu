# tests/cts — Aurora dEQP-VK harness

This directory owns the tracked Vulkan CTS selection for the V5 conformance
row. It does **not** vendor dEQP and does **not** contain a CTS result.

| File | Purpose |
|---|---|
| `cases.txt` | Tracked exact dEQP-VK leaf cases for the Vulkan 1.1 milestone, `[host]` (RefBackend) and `[sim]` (RTL SimBackend): 729 + 21 = 750 cases. |
| `cases-vk11.txt` | Versioned copy of the Vulkan 1.1 tracked list (identical to `cases.txt`). |
| `cases-vk13.txt` | Archived Vulkan 1.3 tracked list from the previous milestone: 796 + 21 = 817 cases. |
| `run_cts.py` | Locates `deqp-vk` (or the freshly built external checkout), optionally enforces `--deqp-sha256`/`DEQP_VK_BIN_SHA256`, selects the API-version profile with `--api-version` (default `1.1`; propagates `AURORA_VK_FORCE_API_VERSION` to the ICD, with `1.3` defaulting to `cases-vk13.txt`), emits a `--deqp-caselist-file` trie (compatible with dEQP-VK 1.3.9.2, which rejects repeated `--deqp-case`), selects the ICD through `VK_ICD_FILENAMES`, runs the tracked cases, parses Pass/Fail/NotSupported/QualityWarning, applies the expected-failure policy, fails on non-zero process exit or duplicate/conflicting result lines, and writes `report.json`. Exits 77 when there is no binary and 2 on pin/config errors. |
| `fake_deqp.py` | Fake dEQP stub used only by the self-test; never a conformance result. |
| `test_run_cts.py` | 23 self-tests for parsing, pinning, process exit, duplicate results, API-version profiles, env propagation, policy, skips and scope. |

Quick use:

```sh
export DEQP_VK_BIN=/path/to/pinned/deqp-vk
python3 tests/cts/run_cts.py --backend host --out build/cts/host
python3 tests/cts/run_cts.py --backend sim --sim build/obj_dir/aurora_sim \
    --out build/cts/sim
python3 tests/cts/run_cts.py --api-version 1.3 --backend host \
    --out build/cts/host-vk13
python3 -m unittest tests.cts.test_run_cts
```

Without `DEQP_VK_BIN` the CTest row `cts_deqp_api` and both release-gate rows
record `SKIP`. A skip is not a pass. The policy and expected-failure format
are in [`../../docs/17-conformance.md`](../../docs/17-conformance.md).
