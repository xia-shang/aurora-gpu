# Aurora GPU — Performance counters and profiling

Status: cycle-accurate hardware counters, a per-workgroup on-chip trace, an
MMIO performance window, the `aurora_sim --perf-trace` JSON writer, and the
Nsight-style `aurora-prof` analyzer are implemented and measured on the
Verilator model. The counters are real RTL state, not estimated from wall-clock
time and not invented by the analysis tool.

This document defines every metric, the register map, the commands, two example
reports (one synthetic, one measured), and the honest limits of what the
current RTL can observe.

**Scope.** These are **bring-up functional counters**, not a PMU and not a
calibrated performance model. They are valid evidence only with the workload,
configuration and measurement method attached. The PMU requirements,
counter-validation method and V3 calibration gate are in
[`14-verification-plan.md`](14-verification-plan.md) §3.4 and §V3; no
performance claim may use this document alone.

**G3 caveat.** The shared-memory bank counters are a *model*: the functional
path still issues one word per cycle through the scalar `SmemReq` port, so a
reported conflict cycle is what a 32-bank port would need, not a measured
saved stall. The scoreboard/scheduler counters are measured RTL state (the
pending cycles are the real latency the owning warp waits).

---

## 1. What is measured, and where

```
AuroraTop
 ├─ SIMTCore  ── cycle counters, stall classes, instruction mix, per-warp issue,
 │              64-entry PC hotspot table                        (per CU)
 ├─ L1D / L1I ── request/hit/miss, L1D sector/MSHR and memory-byte
 │              counters                                         (per CU + aggregate)
 ├─ ComputeUnit─ per-workgroup trace ring (start/end/CU/kernel)  (per CU)
 ├─ L2        ── requests, read hits/misses, write hits/misses, atomics,
 │              writebacks and external-memory bytes              (shared)
 └─ top       ── CU sums, grid/kernel lifetime, external-port traffic
```

* **Cycle-accurate.** Every `cycles`/`inst_executed`/stall/prefetch counter is
  incremented from the same pipeline state that gates issue. Reads happen after
  the kernel (or script) completes, so profiling does not perturb the measured
  run. The simulator additionally records the absolute cycle stamp of every
  workgroup dispatch and completion.
* **On-chip, event-driven.** The PC hotspot table is not PMU sampling: an
  executing instruction increments the exact PC's 16-bit count if its tag is
  resident, otherwise it replaces the next round-robin slot. Counts are exact
  for resident PCs and the reporter says so. See §8.
* **Not measured.** There is no PMU, no clock-domain sampling and no
  per-instruction traced timestamp. The L1D is 32 KiB / 2-way with two 32-byte
  sectors and four MSHR fill entries (G3.5); its sector/MSHR counters are
  exact event counts. The L2 is 4-way set-associative with four
  MSHRs (G4.2), 32-byte sectors, SECDED ECC per 32-bit word and zero/constant
  sector compression (G4.2b); G4.2c optionally elaborates 1, 2, 4, 8 or 16
  hashed slices with per-slice request/hit/miss/fill/eviction counters; A3b
  adds an opt-in pipelined external port/response queue (`AURORA_L2_PIPE=1`)
  with per-slice and cache-wide outstanding/busy/response/stall counters, an
  opt-in banked even/odd slice storage (`AURORA_L2_BANKED=1`, `L2_BANKS=2` and
  two bank-concurrency counters), and an opt-in FR-FCFS-like external-port
  scheduler (`AURORA_L2_QOS=1` / `L2_QOS_CTL`) with row/priority/age/class
  counters. The serial default keeps one single-outstanding external stream
  and `L2_BANKS=0`. **G3.5d** adds opt-in bounded sector-fill MSHRs
  (`AuroraConfig.sectorFill`, `AURORA_SECTOR_FILL=1`, default false) with
  request/response sector masks through the L1D/L2 path and evidence in the
  disjoint `0x1d40..0x1d7c` (`SECTOR_*`) window; default full-line behavior
  and cycles are unchanged. The ECC, sector, compression, per-slice, banked,
  A3b/QoS and sector-fill counters are real (no longer stubs). `lts__*` are
  the L2 boundary; `dram__*` are the external harness memory port.

All performance counters live in the `0x0200..0x12ff`, `0x1300..0x1348`,
`0x13b0..0x13e8`, `0x13f8..0x140c`, `0x1440..0x1450`, `0x1458..0x14df`,
`0x14e0..0x14f4`, `0x1520..0x1558`, `0x1560..0x1598` (L1D v2),
`0x15b0..0x15e8` (L1I v2), `0x15ec..0x15fc` (multi-level Hi-Z evidence),
`0x16c0..0x16dc` (A3b L2 pipe), `0x1b00..0x1cff` (extended 16-slice L2
counters), `0x1d00..0x1d27` (A3b scheduler/bank counters),

`0x1d40..0x1d7c` (G3.5d sector-fill evidence) and
`0x1ed8..0x1efc` (G6.5j wide ROP evidence), `0x20e0..0x20fc` (G6.5j continuation quad evidence),
`0x2660..0x2684` (G6.5j.3 wide early-Z pairing evidence), `0x2720..0x274c` (G6.5j.4a wide 4× MSAA early-Z/Hi-Z grouping evidence), `0x2540..0x258c` (G6.5j.4b opt-in bounded per-fragment atomic colour RMW evidence), `0x20a0..0x20d4` (G3.2/G3.1b banked-RF/operand-collector evidence) and `0x2480..0x24dc` (A3.2 opt-in scalar/uniform datapath and export-bus evidence; zero when the profile is not built) MMIO windows,
are cleared by `PERF_CTL.clear` (the scalar window also has its own CTL clear bit), and
are free-running between clears. A script that runs several kernels can
therefore be sampled once at the end (all counters aggregate) while the trace
still contains every workgroup with its kernel id. The A1a CP-VM evidence
window `0x1600..0x1630` is a separate free-running debug/evidence block owned
by the command processor; it resets with the block reset, not with
`PERF_CTL.clear` (see §3.7 below). The A1b packet-stream capability/counter
window `0x1640..0x165c` is likewise a free-running CP block reset only by the
block reset (see §3.8 below). The A2 firmware queue-scheduler evidence window
`0x1680..0x16ac` mirrors firmware-owned event counters and the CP's
preemption drain cycles; it resets with the MCU/block reset, not with
`PERF_CTL.clear` (see §3.9 below).

---

## 2. Metric definitions

Cycle stamps are **inclusive**: a workgroup launched at cycle `start` and
completed at cycle `end` occupies `end - start + 1` cycles. The GPU window is
`[first_start, last_end]` inclusive. This keeps
`sm__cycles_active <= sm__cycles_elapsed * num_cus`.

### 2.1 GPU / SM

| Metric | Definition |
|---|---|
| `sm__cycles_elapsed` | `last_wg_end - first_wg_start + 1` (GPU timeline window). |
| `sm__cycles_active` | Sum over CUs of cycles with a live workgroup (`started && !done && active != 0`). |
| `sm__cycles_idle` | `elapsed * num_cus - active`, clamped at 0. |
| `sm__cycles_grid` | Top-level `PERF_CYCLES`: sum of grid-lifetime cycles over kernels (legacy MMIO launch path). |
| `sm__cycles_exec` | Cycles in the execute/MMA state (raw per-CU counter). |

Every aggregate global-window counter is the exact 32-bit sum of the matching
per-CU counters over all instantiated CUs (including `numCU=2`); the
`run_cluster_sim.py` wide test checks the sum for cycles, issue, stalls,
instruction mix, L1/L1I, scoreboard, scheduler and shared-memory fields, and
checks that per-CU trace rings and workgroup counts partition the grid's
workgroups across both CUs. `PERF_WARPS_PER_CU` and `CLUSTER_INFO` expose the
configured profile; `smsp__warps_launched` is `warps_per_cu * wgs`.

### 2.2 Scheduler and warp state

| Metric | Definition |
|---|---|
| `smsp__inst_executed` | Warp instructions issued (one issue per CU per cycle maximum). |
| `smsp__issue_active` | Cycles with an issued instruction; equals `inst_executed` because this core issues at most one instruction per cycle. |
| `smsp__issue_slots_available` | Cycles where the scheduler had a ready warp available to issue (`idle && anyReady`). |
| `smsp__warps_active` | Warp-cycles with a non-exited warp (sum of active warp masks per cycle). |
| `smsp__warps_launched` | `warps_per_cu * dispatched_workgroups`. |
| `smsp__warp_issue_stalled_no_ready` | Cycles in the idle state with no ready warp and no barrier waiter. |
| `smsp__warp_issue_stalled_long_scoreboard` | Cycles in the idle state with no ready warp because every remaining eligible warp is blocked by its per-warp memory scoreboard (memory/translation wait). Since G3.1 the LSU runs behind issue, so a memory access by one warp does **not** stall other ready warps. |
| `smsp__warp_issue_stalled_barrier` | Cycles in the idle state with no ready warp because at least one warp is at `BAR.SYNC`. |
| `smsp__warp_issue_stalled_icache` | Cycles in `sFetch` waiting for an instruction-cache response. |
| `smsp__warp_issue_stalled_branch_resolving` | Structurally zero: branches resolve in one execute cycle in this RTL. |
| `issue_or_execute` | Report-only remainder: `active - (no_ready + long_scoreboard + barrier + icache)`. It covers issue-attempt, execute and the completion cycle. |

Derived values computed by `aurora-prof` (never stored in the RTL):

* `issue_rate = inst_executed / cycles_active` (warp instructions per CU cycle,
  0..1 in this single-issue core).
* `issue_slot_utilization = inst_executed / (cycles_active * warps_per_cu)`
  (fraction of the theoretical `warps` issue slots used; the task-level
  "utilization" metric). Maximum is `1/warps_per_cu` because the CU has one
  issue port.
* `achieved_occupancy = warps_active / (cycles_active * warps_per_cu)`.
* `warps_active_avg = warps_active / cycles_active`.
* `memory_throughput = (dram_bytes_read + dram_bytes_write) / elapsed`.

### 2.3 Instruction mix

Counted once per executed warp instruction from the decoded class:
`smsp__inst_executed_op_alu`, `_fp32`, `_lsu`, `_branch` (control),
`_misc`, `_mma`, `_tex`, `_sys`. Their sum equals `smsp__inst_executed`
(checked by the end-to-end test). The bounded class-7 64-bit integer ALU slice
executes as SYS instructions and counts in `_sys`; unimplemented TEX/SYS
encodings still fault but are counted as executed.

### 2.4 Memory and instruction fetch

| Metric | Definition |
|---|---|
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld` | L1D read requests accepted (word and coalesced line requests count once). |
| `..._op_st` | L1D write requests accepted. |
| `..._op_atom` | L1D atomic requests accepted. |
| `l1tex__t_hit_count_pipe_lsu` | Read requests that hit. Writes are write-through and invalidate; they are not counted as hits. |
| `l1tex__t_hit_rate_pipe_lsu` | `read_hits / read_requests` (0 when no reads). |
| `l1tex__t_mem_requests_pipe_lsu` | L1D -> memory requests (line fills, write-through stores, atomics). |
| `l1tex__t_bytes_pipe_lsu` | Bytes of those requests: 64 per fill/line write, strobe count per word write, 4 per atomic. |
| `l1tex__t_sectors_pipe_lsu` | `bytes / 32` (Nsight sector). |
| `l1tex__t_miss_count_pipe_lsu` | L1D read misses. |
| `l1tex__t_write_hit_count_pipe_lsu` | L1D write requests that hit a cached line. |
| `l1tex__t_sector_reads_pipe_lsu` / `_hits` / `_misses` | 32-byte sectors touched by L1D reads, and the hit/miss split. |
| `l1tex__t_evictions_pipe_lsu` | Valid L1D lines evicted by a fill (clean; no writeback). |
| `l1tex__t_mshr_allocs_pipe_lsu` / `_merges` / `_full_cycles` | MSHR fill allocations, same-line merges, and cycles a miss waited for an entry. |
| `l1tex__t_hit_under_miss_pipe_lsu` | L1D hits serviced while any fill was outstanding. |
| `l1tex__data_sets_pipe_lsu` / `_ways` / `_mshr_entries` | L1D geometry (256 / 2 / 4). |
| `l1tex__data_sector_bytes_pipe_lsu` / `_line_bytes` | L1D sector and line size (32 / 64 B). |
| `smsp__inst_fetch_requests` / `_hits` / `_hit_rate` | L1I fetch requests, hits and hit rate. |
| `smsp__inst_fetch_mem_requests` / `_bytes` | L1I line fills and fill bytes. |
| `smsp__inst_fetch_misses` / `_line_fills` / `_evictions` | L1I processed misses, completed external line reads (including a fill discarded by a flush), and valid-line evictions. |
| `smsp__inst_fetch_mshr_allocs` / `_merges` / `_full_cycles` | L1I MSHR allocations, same-line merges, and cycles a miss waited for a free MSHR/way/fill slot. |
| `smsp__inst_fetch_hit_under_miss` | L1I hits processed while a fill was outstanding. |
| `smsp__inst_fetch_sets` / `_ways` / `_mshr_entries` / `_line_bytes` | L1I geometry (256 / 2 / 4 / 64 B). |
| `smsp__scoreboard_pending_cycles` | Sum over cycles of the number of warps with an outstanding memory instruction (per-warp scoreboard occupancy; G3.4 allows up to two warps concurrently). |
| `smsp__scheduler_eligible_warp_cycles` | Sum over cycles of ready-mask popcount; eligible warp-cycles offered to the scheduler. |
| `smsp__membar_gpu_ops` | Completed GPU/SYS-scope `MEMBAR`/`FENCE` handshakes (each one drained and wrote back the L2 and invalidated the L1Ds). CTA-only fences do not increment it. |
| `smsp__membar_gpu_wait_cycles` | Cycles a GPU/SYS fence request was pending for the L2 flush + L1D invalidate. |
| CP-VM counters (`CP_VM_*`, `0x1600..0x1630`) | CP-side page-table translation evidence: requests, TLB hits/misses, walks, walk lines, faults, shootdowns and last-fault code/address. Not part of the `PERF_CTL` clear set; see §3.7. |
| Shared-MMU counters (`SH_MMU_*`, `0x1880..0x18e7`) | Opt-in shared GPU MMU/TLB hierarchy evidence: cross-engine requests, TLB hits/misses, walks, PWC hits, walk lines, faults by CP/CU-data/CU-fetch, shootdowns/flush-all/asid/vmid, invalidated entries, drain cycles/max and last-fault engine/context/ASID/VMID/VA/access. Not cleared by `PERF_CTL.clear`; see §3.7b. |
| `l1tex__data_bank_conflicts_pipe_lsu` | Extra shared-memory bank cycles from the warp-level bank probe (G3.6): `sum(bank_cycles - 1)` over shared instructions. |
| `RF_*` (`0x20a0..0x20d4`) | G3.2/G3.1b opt-in banked vector-RF/operand-collector evidence: vector role reads, uniform/R0 reads, same-bank conflict roles/cycles, collection cycles, entries entered/issued/bypass/stalls/discards, single-cycle banked pair writes and last-entry packed evidence. Zero on the default unbanked build; see §3.20. |
| `lts__t_requests` | Requests accepted by the shared L2 from the device masters. With `--l2 0` this degenerates to the external port count (pre-G4 semantics). |
| `lts__t_hit_count` / `_miss_count` | L2 read hits / read misses. A miss is a line fill; a dirty-victim writeback may add an external write. |
| `lts__t_writebacks` | Dirty lines written back on eviction, before a dirty-line atomic, or by a boundary flush. |
| `lts__t_atomics` | Atomic RMWs forwarded by the L2 to the backing store. |
| `lts__t_sectors` | `(dram_bytes_read + dram_bytes_write) / 32` (external boundary). |
| `dram__bytes_read` | Bytes read from external memory: full 64-byte fills, 4 bytes for an atomic RMW. |
| `dram__bytes_write` | Strobed write-through bytes and full 64-byte dirty writebacks. |

**Fetch stall (G4.4b).** `PERF_FETCH_STALL` counts cycles in the L1I wait state
and, when `useMmu` translation is enabled, the new fetch-translation wait state
(`sIFXlate`) as well. A translated fetch therefore spends at least one MMU
round trip in this bucket in addition to the L1I hit/miss time; the L1I
request/hit/line counters themselves remain measured on the translated PA.

The JSON also carries an explicit `l2` object (`enabled`, `lines`,
`line_bytes`, `requests`, `reads`, `read_hits`, `read_misses`,
`read_hit_rate`, `writes`, `write_hits`, `write_misses`, `atomics`,
`writebacks`, `mem_requests`, `mem_reads`, `mem_writes`, `mem_read_bytes`,
`mem_write_bytes`, `flush_cycles`). The analyzer uses it when present and
falls back to the old top-port numbers for older traces.

### 2.5 Workgroups and kernels

Each CU has a 512-entry trace ring. Dispatching a workgroup records
`{wgId, cuId, kernelId, startCycle}`; completion fills `endCycle` and a fault
bit. Entries also carry a valid bit. The ring saturates (no wrap) and sets a
sticky overflow flag. `kernelId` is incremented on every legacy `CONTROL.start`
write, so VS/FS kernels in one script are distinguishable.

`PERF_KERNELS`, `PERF_LAST_KERNEL_CYCLES` and `PERF_FENCE_CYCLES` describe the
legacy MMIO grid path (start write to grid completion, which is also where
`FENCE_ACK` is latched). The command-processor path still records workgroups and
counters, but does not increment the kernel sequence.

### 2.6 PC hotspots

Per CU, 64 `{pc, count}` entries; an execute event increments the matching tag
or claims the next round-robin slot. Counts saturate at 65535. `aurora-prof`
merges entries by PC across CUs and reports the top PCs. The counts are exact
for PCs that stay resident; this is *not* a sampled instruction trace and not a
Nsight PC-sampling replacement.

---

## 3. MMIO map

### 3.1 Global window (`PERF_BASE = 0x0200`)

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x0200` | `PERF_CTL` | W1P | bit0 clears all counters, traces and PC tables |
| `0x0204` | `PERF_CYCLES` | RO | grid-lifetime cycles (sum over kernels) |
| `0x0208` | `PERF_ISSUED` | RO | issued warp instructions |
| `0x020c` | `PERF_ISSUE_SLOTS` | RO | cycles with a ready warp |
| `0x0210` | `PERF_SCHED_BUBBLE` | RO | no-ready-warp cycles |
| `0x0214` | `PERF_MEM_STALL` | RO | memory-state cycles |
| `0x0218` | `PERF_BAR_STALL` | RO | barrier-stall cycles |
| `0x021c` | `PERF_FETCH_STALL` | RO | instruction-fetch stalls (L1I + fetch translation) |
| `0x0220` | `PERF_EXEC_CYCLES` | RO | execute/MMA cycles |
| `0x0224` | `PERF_BRANCHES` | RO | control instructions |
| `0x0228` | `PERF_FP_INSTS` | RO | FP instructions |
| `0x022c` | `PERF_MEM_INSTS` | RO | memory instructions |
| `0x0230` | `PERF_ALU_INSTS` | RO | ALU instructions |
| `0x0234` | `PERF_MISC_INSTS` | RO | MISC instructions |
| `0x0238` | `PERF_MMA_INSTS` | RO | MMA instructions |
| `0x023c` | `PERF_KERNELS` | RO | completed legacy grids |
| `0x0240` | `PERF_LAST_KERNEL_CYCLES` | RO | last grid duration |
| `0x0244` | `PERF_FENCE_CYCLES` | RO | last grid start -> fence ack |
| `0x0248` | `PERF_LAST_GRID` | RO | last grid workgroup total (product of the x/y/z axes) |
| `0x024c` | `PERF_LAST_BLOCK` | RO | last block thread total |
| `0x0250` | `PERF_NUM_CU` | RO | instantiated CUs |
| `0x0254` | `PERF_WARPS_PER_CU` | RO | warps per CU |
| `0x0258` | `PERF_LANES` | RO | lanes per warp |
| `0x025c` | `PERF_WARPS_ACTIVE` | RO | non-exited warp-cycles |
| `0x0260` | `PERF_WG_TOTAL` | RO | dispatched workgroups (all CUs) |
| `0x0264` | `PERF_MEM_REQS` | RO | top-level requests (both ports) |
| `0x0268` | `PERF_MEM_READS` | RO | top-level reads |
| `0x026c` | `PERF_MEM_WRITES` | RO | top-level writes |
| `0x0270` | `PERF_MEM_READ_BYTES` | RO | top-level read bytes |
| `0x0274` | `PERF_MEM_WRITE_BYTES` | RO | strobed write bytes |
| `0x0278` | `PERF_L1_READ_REQS` | RO | L1D read requests |
| `0x027c` | `PERF_L1_READ_HITS` | RO | L1D read hits |
| `0x0280` | `PERF_L1_WRITE_REQS` | RO | L1D write requests |
| `0x0284` | `PERF_L1_ATOMIC_REQS` | RO | L1D atomics |
| `0x0288` | `PERF_L1_MEM_REQS` | RO | L1D -> memory requests |
| `0x028c` | `PERF_L1_MEM_BYTES` | RO | L1D -> memory bytes |
| `0x0290` | `PERF_I_REQS` | RO | L1I requests |
| `0x0294` | `PERF_I_HITS` | RO | L1I hits |
| `0x0298` | `PERF_I_MEM_REQS` | RO | L1I line fills |
| `0x029c` | `PERF_I_MEM_BYTES` | RO | L1I fill bytes |
| `0x1560` | `L1_READ_MISSES` | RO | L1D read misses (all CUs) |
| `0x1564` | `L1_WRITE_HITS` | RO | L1D write hits (all CUs) |
| `0x1568` | `L1_SECTOR_READS` | RO | L1D 32-byte sectors read |
| `0x156c` | `L1_SECTOR_HITS` | RO | L1D sector reads that hit |
| `0x1570` | `L1_SECTOR_MISSES` | RO | L1D sector reads that missed |
| `0x1574` | `L1_EVICTIONS` | RO | valid L1D lines evicted by fills |
| `0x1578` | `L1_MSHR_ALLOCS` | RO | L1D MSHR fill allocations |
| `0x157c` | `L1_MSHR_MERGES` | RO | L1D misses merged into an in-flight fill |
| `0x1580` | `L1_MSHR_FULL` | RO | cycles a miss waited for an MSHR entry |
| `0x1584` | `L1_HIT_UNDER_MISS` | RO | L1D hits during an outstanding fill |
| `0x1588` | `L1_SETS` | RO | L1D sets (256) |
| `0x158c` | `L1_WAYS` | RO | L1D ways/set (2) |
| `0x1590` | `L1_MSHR_ENTRIES` | RO | L1D MSHR fill entries (4) |
| `0x1594` | `L1_SECTOR_BYTES` | RO | L1D sector size (32) |
| `0x1598` | `L1_LINE_BYTES` | RO | L1D line size (64) |
| `0x15b0` | `L1I_REQS` | RO | L1I fetch requests (all CUs) |
| `0x15b4` | `L1I_HITS` | RO | L1I hits |
| `0x15b8` | `L1I_MISSES` | RO | L1I misses |
| `0x15bc` | `L1I_MEM_REQS` | RO | L1I external line fills |
| `0x15c0` | `L1I_MEM_BYTES` | RO | L1I fill bytes |
| `0x15c4` | `L1I_MSHR_ALLOCS` | RO | L1I MSHR fill allocations |
| `0x15c8` | `L1I_MSHR_MERGES` | RO | L1I fetches merged into an in-flight fill |
| `0x15cc` | `L1I_MSHR_FULL` | RO | cycles a fetch waited for an MSHR/way/fill slot |
| `0x15d0` | `L1I_HIT_UNDER_MISS` | RO | L1I hits with a fill outstanding |
| `0x15d4` | `L1I_LINE_FILLS` | RO | completed L1I line reads (including a poisoned fill) |
| `0x15d8` | `L1I_EVICTIONS` | RO | valid L1I lines evicted |
| `0x15dc` | `L1I_SETS` | RO | L1I sets (256) |
| `0x15e0` | `L1I_WAYS` | RO | L1I ways/set (2) |
| `0x15e4` | `L1I_MSHR_ENTRIES` | RO | L1I MSHR fill entries (4) |
| `0x15e8` | `L1I_LINE_BYTES` | RO | L1I line size (64) |
| `0x02a0` | `PERF_TRACE_CAP` | RO | trace entries per CU (512) |
| `0x02a4` | `PERF_TRACE_OVERFLOW` | RO | any CU trace overflowed |
| `0x02a8` | `PERF_TEX_INSTS` | RO | TEX-class instructions |
| `0x02ac` | `PERF_SYS_INSTS` | RO | SYS-class instructions |
| `0x02b0` | `PERF_KERNEL_ID` | RO | current kernel sequence number |
| `0x02b4` | `PERF_SB_PENDING_CYCLES` | RO | scoreboard pending warp-cycles (all CUs) |
| `0x1434` | `GPU_FENCE_OPS` | RO | completed GPU/SYS-scope fences |
| `0x1438` | `GPU_FENCE_WAIT_CYCLES` | RO | cycles GPU/SYS fences waited for the L2 |
| `0x143c` | `CLUSTER_INFO` | RO | A3 shader-cluster config: `[7:0]=clusterCUs`, `[15:8]=numClusters`, `[31:16]=0` |
| `0x02b8` | `PERF_SCHED_ELIGIBLE` | RO | eligible warp-cycles (all CUs) |
| `0x02bc` | `PERF_SMEM_BANK_CONFLICTS` | RO | shared-memory conflict cycles (all CUs) |

### 3.2 Per-CU window (`0x0300 + 0x100*cu`, up to 16 CUs)

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x000` | cycles active | RO | live-workgroup cycles |
| `0x004` | warps active | RO | non-exited warp-cycles |
| `0x008` | issued | RO | issued instructions |
| `0x00c` | issue slots | RO | cycles with a ready warp |
| `0x010` | scheduler bubble | RO | |
| `0x014` | memory stall | RO | |
| `0x018` | barrier stall | RO | |
| `0x01c` | fetch stall | RO | |
| `0x020` | execute cycles | RO | |
| `0x024` | branches | RO | |
| `0x028` | FP instructions | RO | |
| `0x02c` | memory instructions | RO | |
| `0x030` | ALU instructions | RO | |
| `0x034` | MISC instructions | RO | |
| `0x038` | MMA instructions | RO | |
| `0x03c` | TEX instructions | RO | |
| `0x040` | SYS instructions | RO | |
| `0x044` | workgroups completed | RO | |
| `0x048..0x064` | per-warp issue counts `[0..7]` | RO | warps beyond 8 are not exposed |
| `0x068` | trace count | RO | valid entries |
| `0x06c` | trace capacity | RO | 512 |
| `0x070` | trace overflow | RO | sticky |
| `0x074` | trace index | RW | entry selected for reads |
| `0x078` | trace wgId | RO | |
| `0x07c` | trace kernel/flags | RO | bits 7:0 kernel, 15:8 flags (bit0 valid, bit1 fault) |
| `0x080` | trace start[31:0] | RO | |
| `0x084` | trace start[47:32] | RO | |
| `0x088` | trace end[31:0] | RO | |
| `0x08c` | trace end[47:32] | RO | |
| `0x090` | PC index | RW | 0..63 |
| `0x094` | PC tag | RO | |
| `0x098` | PC count | RO | |
| `0x09c` | valid PC entries | RO | |
| `0x0a0..0x0b4` | L1D counters | RO | read reqs/hits, write reqs, atomics, mem reqs/bytes |
| `0x0b8..0x0c4` | L1I counters | RO | reqs, hits, mem reqs, mem bytes |
| `0x0c8` | scoreboard dispatches | RO | memory instructions dispatched |
| `0x0cc` | scoreboard completes | RO | memory instructions retired |
| `0x0d0` | scoreboard pending cycles | RO | sum of outstanding instructions per warp-cycle |
| `0x0d4` | scoreboard max pending | RO | maximum simultaneously pending warps |
| `0x0d8` | scheduler eligible | RO | eligible warp-cycles (ready-mask popcount) |
| `0x0dc` | scheduler grants | RO | issue grants (equals issued) |
| `0x0e0` | smem bank conflicts | RO | conflict cycles from the bank probe |
| `0x0e4` | smem bank accesses | RO | lane-word accesses observed |
| `0x0e8` | smem bank cycles | RO | bank cycles the 32-bank array would need |
| `0x0ec` | smem warp accesses | RO | shared-memory instructions observed |
| `0x0f0` | texture requests | RO | TMU line lookups accepted (G6.6b) |
| `0x0f4` | texture hits | RO | TMU cache hits |
| `0x0f8` | texture misses | RO | TMU cache line allocations |
| `0x0fc` | texture texels | RO | TEX/TLD texel fetches |

G6.6j array layers reuse the same TMU/cache counters and path (the layer
offset is added to the mip base address; no new performance register).
G6.6l/G6.6p/G6.6q/G6.6r/G6.6r.2/G6.6r.3 volume/TXL 3D, anisotropy,
shared-L1T, all-14 standard ASTC LDR + bounded
non-standard/1..4-partition/HDR-profile decode and partial ASTC copy paths
likewise reuse these counters (and the `L1T_SHARED_*` window when the opt-in
shared cache is enabled); no new TMU perf register or host MMIO window is
added.  G6.6s adds the separate `TMU_SLICE_*`
requester-context window (§3.18a) and keeps the shared sampler/cache totals in
these per-CU rows; G6.6q.3 adds the opt-in `L0T_SHARED_*` shared-L0 window
(§3.18b) above shared L1T; G6.6q.4a adds the opt-in `L0I_SHARED_*` shared L0
instruction-line cache window (§3.18c), reused unchanged by the G6.6q.4c
private-L1I-plus-shared-L0I hierarchy profile (no new window).  The raw `texture_volsurf_diff_sim` row records its cycles
in the G6.6r/G6.6r.2/G6.6r.3 evidence tables in `docs/06-verification.md`.
Reading a trace entry: write the entry index to `0x074`, then read
`0x078..0x08c`. Reading a PC entry: write `0x090`, read `0x094/0x098`.

### 3.3 Shared-L2 window (`L2_BASE = 0x1300`)

Present when the build has `AuroraConfig.useL2` (the default); reads return
zero otherwise. The counters reset on `PERF_CTL.clear` and otherwise
free-run, like the rest of the perf window.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1300` | `L2_CTL` | RW | bit0 enable, bit1 flush (W1P), bit2 invalidate (W1P) |
| `0x1304` | `L2_STATUS` | RO | bit0 enabled, bit1 flush busy, bit2 flush-done sticky |
| `0x1308` | `L2_REQUESTS` | RO | accepted device requests |
| `0x130c` | `L2_READS` | RO | read requests |
| `0x1310` | `L2_READ_HITS` | RO | read hits |
| `0x1314` | `L2_READ_MISSES` | RO | read misses (line fills) |
| `0x1318` | `L2_WRITES` | RO | write requests |
| `0x131c` | `L2_WRITE_HITS` | RO | writes absorbed by a cached line |
| `0x1320` | `L2_WRITE_MISSES` | RO | write-through stores |
| `0x1324` | `L2_ATOMICS` | RO | atomic RMWs forwarded |
| `0x1328` | `L2_WRITEBACKS` | RO | dirty lines written back |
| `0x132c` | `L2_MEM_REQS` | RO | external-memory requests |
| `0x1330` | `L2_MEM_READS` | RO | external reads (fills + atomic RMW) |
| `0x1334` | `L2_MEM_WRITES` | RO | external writes (write-through + writebacks) |
| `0x1338` | `L2_MEM_READ_BYTES` | RO | external read bytes |
| `0x133c` | `L2_MEM_WRITE_BYTES` | RO | external write bytes |
| `0x1340` | `L2_FLUSH_CYCLES` | RO | cycles spent flushing dirty lines |
| `0x1344` | `L2_LINES` | RO | line count (4096 for 256 KiB / 64 B) |
| `0x1348` | `L2_LINE_BYTES` | RO | line size (64) |
| `0x134c` | `L2_SETS` | RO | global set count (1024 at 4-way; per-slice sets = this / `L2_SLICES`) |

G4.2 associativity/MSHR counters live in a second window (`L2_EXT_BASE =
0x13b0`, after the G7 CP-context block); the base window above is unchanged.
G4.3 host-coherence counters continue that window at `0x13d8`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x13b0` | `L2_WAYS` | RO | ways per set (1/2/4) |
| `0x13b4` | `L2_MSHR_ENTRIES` | RO | MSHR fill entries (4) |
| `0x13b8` | `L2_MSHR_ALLOCS` | RO | line-fill MSHR allocations |
| `0x13bc` | `L2_MSHR_MERGES` | RO | requests merged into an in-flight fill |
| `0x13c0` | `L2_MSHR_FULL` | RO | cycles a miss waited for a free MSHR entry |
| `0x13c4` | `L2_HIT_UNDER_MISS` | RO | hits accepted while a fill was outstanding |
| `0x13c8` | `L2_EVICTIONS` | RO | valid lines evicted by a new fill |
| `0x13cc` | `L2_ECC_CORRECTED` | RO | SECDED single-bit corrections logged |
| `0x13d0` | `L2_ECC_UNCORRECTED` | RO | SECDED uncorrectable (double-bit) errors |
| `0x13d4` | `L2_BANKS` | RO | banked SRAM ports: 0 single-port, 2 even/odd banks (`AURORA_L2_BANKED=1`) |
| `0x13d8` | `L2_COH_WRITES` | RO | coherent host writes accepted (G4.3) |
| `0x13dc` | `L2_COH_HITS` | RO | host writes that hit a cached line |
| `0x13e0` | `L2_COH_WRITEBACKS` | RO | dirty lines cleaned before the host store |
| `0x13e4` | `L2_COH_INVALIDATIONS` | RO | cached lines invalidated for the host |
| `0x13e8` | `L2_COH_WAIT_CYCLES` | RO | cycles host stores waited for the L2 drain |
| `0x13f8` | `L2_ECC_CTL` | RW | ECC inject: bit0 arm, bit1 double, bit2 clear fault, [12:3] line bit index (10 bits, covers opt-in 128 B lines) |
| `0x13fc` | `L2_ECC_ADDR` | RW | ECC inject target line address (low 32 bits) |
| `0x1400` | `L2_SECTOR_WRITEBACKS` | RO | 32-byte sectors written back (G4.2b) |
| `0x1404` | `L2_SECTOR_PARTIAL_WRITES` | RO | write hits that dirtied only some sectors |
| `0x1408` | `L2_SECTOR_BYTES` | RO | bytes per sector (32) |
| `0x140c` | `L2_ECC_FAULT` | RO | bit0 sticky uncorrectable ECC fault |
| `0x1440` | `L2_COMP_SECTORS` | RO | 32-byte sectors that became zero/constant compressed |
| `0x1444` | `L2_COMP_LINES` | RO | line fills where every sector was compressed |
| `0x1448` | `L2_COMP_DECOMPRESSIONS` | RO | compressed sectors expanded by a store hit |
| `0x144c` | `L2_COMP_AVOIDED_WRITES` | RO | sector data-array writes elided (metadata instead) |
| `0x1450` | `L2_COMP_AVOIDED_READS` | RO | line data-array reads elided (all sectors metadata) |
| `0x1458` | `L2_SLICES` | RO | configured hashed slices (1/2/4/8/16; `AURORA_L2_SLICES`) |
| `0x1460+i*0x20` | `L2_SLICE*_REQUESTS` | RO | per-slice accepted requests (legacy slices 0..3 alias) |
| `0x1464+i*0x20` | `L2_SLICE*_HITS` | RO | per-slice read+write hits |
| `0x1468+i*0x20` | `L2_SLICE*_MISSES` | RO | per-slice read+write misses |
| `0x146c+i*0x20` | `L2_SLICE*_FILLS` | RO | per-slice line-fill MSHR allocations |
| `0x1470+i*0x20` | `L2_SLICE*_EVICTIONS` | RO | per-slice valid-line evictions |
| `0x1474+i*0x20` | `L2_SLICE*_BUSY_CYCLES` | RO | A3b cycles with a slice request/fill active |
| `0x1478+i*0x20` | `L2_SLICE*_MAX_OUT` | RO | A3b peak external transactions in flight for this slice |
| `0x147c+i*0x20` | `L2_SLICE*_RESP_CYCLES` | RO | A3b summed issue-to-response cycles for this slice |

`i` is the slice index (0..3 in the legacy window; 0..15 slots above
`L2_SLICES` read zero). The extended 16-slot window `0x1b00..0x1cff`
(`L2_SLICE_EX_BASE`, stride `0x20`) exposes the same eight words for every
slice 0..15, so 8/16-slice builds can read all per-slice counters. The scalar
`L2_*` counters above are cache-wide sums, so the per-slice counters sum to
them (except the peak `MAX_OUT`, which is a maximum). A sliced build sets
`L2_SETS` to the global set count; each slice holds `L2_SETS / L2_SLICES` sets.
In the serial default two slices do not change external work: the wrapper
still presents one request at a time to memory, and the measured `cycles=`
field in `tests/run_l2_sim.py` only moves when the host's 1024-cycle STATUS
poll boundary shifts (the RTL `L2_FLUSH_CYCLES` is unchanged). With
`AURORA_L2_PIPE=1` the slices issue/finish external transactions concurrently
and the counters measure the depth and latency overlap.

With the default integrated single-outstanding device stream `L2_MSHR_MERGES`
and `L2_HIT_UNDER_MISS` stay zero by construction: the arbiter cannot present
a second request while a response is outstanding. `tests/l2/` drives the same
L2 standalone with a pipelined stream and checks non-zero merge/hit-under-miss
counters; the A3b pipelined build also allows overlap in the integrated model.

**A3b pipelined L2/fabric window (`L2_PIPE_BASE = 0x16c0`, `0x16c0..0x16dc`).**
First word is the configuration readback, the rest are cache-wide counters
(the same counters are cleared by `PERF_CTL.clear`):

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x16c0` | `L2_PIPE_CFG` | RO | bit0 pipe enabled, `[7:4]` configured depth (1 serial / 2 or 4 pipe), `[12:8]` configured slices (5 bits, covers 16) |
| `0x16c4` | `L2_PIPE_MAX_OUT` | RO | peak external transactions in flight |
| `0x16c8` | `L2_PIPE_BUSY_CYCLES` | RO | cycles with >=1 external transaction in flight |
| `0x16cc` | `L2_PIPE_RESP_CYCLES` | RO | summed issue-to-response latency over completed external transactions |
| `0x16d0` | `L2_PIPE_RESP_COUNT` | RO | completed external responses |
| `0x16d4` | `L2_PIPE_INFLIGHT_CYCLES` | RO | sum of in-flight count per cycle |
| `0x16d8` | `L2_PIPE_CONFLICT_STALLS` | RO | cycles the external head waited on same-line/atomic ordering |
| `0x16dc` | `L2_PIPE_DEPTH_STALLS` | RO | cycles the external head waited on a full pending table |

`L2_PIPE_CFG` is 0x110 on the default serial build (`slices=1`, depth 1,
enabled=0), `0x141`/`0x241`/`0x441`/`0x841`/`0x1041` for pipelined 1/2/4/8/16-
slice builds at depth 4. The per-slice slots at `0x1460` and the extended
window at `0x1b00` also expose busy/max-out/resp-cycle words 5..7. The
Verilator harness `--mem-latency N` option (default 1, the historical
immediate-response timing) lets A3b runs apply a slower external memory so the
pipelined port/response queue is measurably exercised.

**A3b scheduler/bank window (`0x1d00..0x1d27`, `L2_QOS_BASE`).** These
free-running (cleared by `PERF_CTL.clear`) counters/controls expose the
banked-slice and external-port scheduler evidence:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1d00` | `L2_QOS_CTL` | RW | bit0 enable FR-FCFS-like external scheduler (reset follows `AURORA_L2_QOS`) |
| `0x1d04` | `L2_QOS_GRANTS` | RO | external grants while scheduler enabled |
| `0x1d08` | `L2_QOS_ROW_HITS` | RO | grants whose 1 KiB row matched the open row |
| `0x1d0c` | `L2_QOS_ROW_MISSES` | RO | grants that opened a new row |
| `0x1d10` | `L2_QOS_AGE_PICKS` | RO | grants decided by oldest wait age in the same row/class |
| `0x1d14` | `L2_QOS_READ_PICKS` | RO | grants to fill/read transactions |
| `0x1d18` | `L2_QOS_WRITE_PICKS` | RO | grants to writeback/write-through transactions |
| `0x1d1c` | `L2_QOS_ATOMIC_PICKS` | RO | grants to atomic RMW transactions |
| `0x1d20` | `L2_BANK_PARALLEL_CYCLES` | RO | cycles a fill/slot work overlapped in the two banks |
| `0x1d24` | `L2_BANK_CONFLICT_CYCLES` | RO | cycles a slot action was blocked by a fill on the same bank |

The scheduler is active only on the `L2Sliced` multi-slice external port
(2..16 slices); single-slice builds have one FIFO core stream. The window is
disjoint from the existing `0x1880..0x18e7` shared-MMU block and
`tests/test_host_regs.py` pins every offset.

**G3.5d sector-fill evidence window (`0x1d40..0x1d7c`, `SECTOR_BASE`).**
These free-running counters are zero when `sectorFill=false` (the default
build/cycle contract), and reset by `PERF_CTL.clear`:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1d40` | `SECTOR_CFG` | RO | bit0 sectorFill enabled, `[8:1]` sectors per line (2) |
| `0x1d44` | `SECTOR_L1_FILLS` | RO | L1D external fill requests (all CUs) |
| `0x1d48` | `SECTOR_L1_FILL_SECTORS` | RO | sectors requested by those L1D fills |
| `0x1d4c` | `SECTOR_L1_INSTALLS` | RO | sectors installed into L1D |
| `0x1d50` | `SECTOR_L1_REPLAYS` | RO | L1D follow-up fills for late-merged sectors |
| `0x1d54` | `SECTOR_L1_PARTIAL_FILLS` | RO | L1D fills requesting fewer than all sectors |
| `0x1d58` | `SECTOR_L2_READS` | RO | L2 read sectors requested |
| `0x1d5c` | `SECTOR_L2_HITS` | RO | L2 read sectors already valid |
| `0x1d60` | `SECTOR_L2_MISSES` | RO | L2 read sectors not valid |
| `0x1d64` | `SECTOR_L2_FILLS` | RO | L2 fill transactions (including bypass) |
| `0x1d68` | `SECTOR_L2_FILL_SECTORS` | RO | L2 fill sectors requested |
| `0x1d6c` | `SECTOR_L2_INSTALLS` | RO | sectors installed into L2 |
| `0x1d70` | `SECTOR_L2_PARTIAL_FILLS` | RO | L2 fills requesting fewer than all sectors |
| `0x1d74` | `SECTOR_L2_PARTIAL_INSTALLS` | RO | L2 fills installing fewer than all sectors |
| `0x1d78` | `SECTOR_L2_UPGRADES` | RO | L2 in-place fills of a partially valid line |
| `0x1d7c` | `SECTOR_L2_MASK_MERGES` | RO | L2 MSHR merges that widened the sector mask |

The 16 registers are disjoint from `0x1d00..0x1d27` (scheduler/bank) and
`0x1e00..0x1e73` (COPY/FILL); A5d adds `0x2200..0x22cf` (async DMA); A5d.2
adds `0x2360..0x23bf` (physical graphics/compute overlap, §3.23);
`tests/test_host_regs.py` checks both the
disjointness and the `sim/main.cpp` constants. The bounded external contract
is: the line ABI stays 64 B (one backing read per fill); the request mask
selects sectors to fetch/install and the response mask bounds what a requester
may install. L1D fills from L2 return only requested sectors; L2 masks
invalid/unrequested sectors out of ECC decode/scrub and preserves their
valid/dirty/compression state. L1D late sector merges after fill issue use a
bounded replay (one follow-up fill per missing mask); L2 widens a same-line
MSHR mask before response and still issues one external fill. Remaining
limits: no sector-granular external DRAM bandwidth, no separate per-sector
MSHR entry (one line MSHR with a sector mask); the opt-in G4.2g.2 L2 128 B
line mode (§3.23) is a separate serial single-slice mode and is rejected in
combination with sector-fill. The opt-in G4.2g controller (§3.21) keeps the
same 64 B line ABI and rejects its own 128 B control modes loudly; its
counters/full-RTL evidence are separate from the L2 sector-fill window.

`--l2 0` (or `AURORA_L2=0` in the environment) bypasses the cache at run time;
the same binary then runs the pre-G4 path. `AURORA_L2=0` at **build** time
with `scripts/build_sim.sh` elaborates the bypass with no L2 state at all.
See §6.3 for a measured hit/miss report.

### 3.4 Primitive-assembler job window (`ASM_BASE = 0x2000`, G6.1/G6.10)

These are job configuration/status registers, not free-running counters.  The
simulator samples `ASM_STATUS`/`ASM_TRI_COUNT` after the `A` job and reports
the assemble and raster cycle counts separately (the same fields the
graphics tests print).  G6.10 adds the instance loop registers:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2084` | `ASM_INSTANCE_COUNT` | RW | instances the assembler loops over (0 = no-op draw) |
| `0x2088` | `ASM_INSTANCE_STRIDE` | RW | bytes between per-instance vertex-record blocks |

Earlier offsets in the window (`0x2000..0x2080`) hold the clip input, index
fetch, primitive-restart and viewport/cull configuration described in
[`vulkan-rtl-backend.md`](vulkan-rtl-backend.md) §5.  `ASM_TOPOLOGY`
(`0x205c`) is a 4-bit encoding: 0 triangle list, 1 triangle strip, 2 triangle
fan, 3 point list, 4 line list, 5 line strip, 6 line list with adjacency,
7 line strip with adjacency, 8 triangle list with adjacency, 9 triangle strip
with adjacency; values 0..5 are unchanged.  None of these are part of
`PERF_CTL.clear`, because they configure a draw rather than measure it.

G6.11 adds three rasterizer job registers next to the interpolation/sample
controls:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x051c` | `RASTER_PRIMKIND` | RW | 0 triangle, 1 point, 2 line record coverage/interpolation |
| `0x0520` | `RASTER_POINTSIZE` | RW | 16.16 point square side, 1.0..64.0 in 1/16 steps |
| `0x0524` | `RASTER_LINEWIDTH` | RW | 16.16 wide-line width, 1.0..8.0 in 1/16 steps (width 1.0 keeps diamond-exit) |
| `0x0528` | `RASTER_SAMPLE_SHADING` | RW | bit0: per-sample shading at 4×/8× MSAA (one fragment record per covered/selected sample; 1×/other counts fault 2) |
| `0x052c` | `RASTER_SHADED_SAMPLES` | RW | 4-bit count of covered samples shaded per pixel under sample shading (0 = all; 1..samples valid; > samples or non-zero without `RASTER_SAMPLE_SHADING` faults 2) |

`RASTER_INTERP` (`0x0510`) bits 4/5 select G6.5i averaged-centroid
interpolation for RTL varying blocks 0/1 and bits 10/11 select it for G6.2e
blocks 2/3 (rounded Q16.16 average of the covered sample positions; sample
shading overrides centroid with the selected sample position); centroid
without the corresponding interpolation block faults 2. `RASTER_INTERP` bits
6/7 select the G6.2e third/fourth blocks (256-byte triangle record and final
64-byte fragment extension line) and bits 8/9 select noperspective for
blocks 2/3; missing/dense-predecessor combinations fault 2. `RASTER_DERIV`
(`0x0518`) requests the 64-byte derivative line for blocks 0/1: byte 64 at
1× or byte 128 after the MSAA side line at 4×/8× (unchanged when the block
2/3 extension line is present); derivatives require at least one
interpolated block and use the unqualified interpolation plane at the
pixel-centre/selected-sample anchor (centroid does not change the plane).
All six registers are draw configuration, not counters, and are
reset by the next job's `RASTER_START` programming; they do not appear in
`PERF_CTL.clear`. `RASTER_SAMPLE_SHADING` (`0x0528`) and
`RASTER_SHADED_SAMPLES` (`0x052c`) sit in the free slots after
`RASTER_LINEWIDTH` and do not overlap the `0x14e0..0x16ac` counter/state
tail. The sample mask is still the ROP's `ROP_SAMPLE_MASK` (`0x043c`).

### 3.5 ROP v2 window (`ROP_BASE = 0x0400`, G6.4)

The ROP exposes the outcome and cost of its last job. The counters reset on
`ROP_START` and are sampled when `ROP_STATUS` reports done (bit1) or fault
(bit2); they are independent of `PERF_CTL`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x0400` | `ROP_COLOR_FORMAT` | RW | 0 RGBA8, 1 RGB10A2, 2 sRGB8A8, 3 RGBA16 |
| `0x0404` | `ROP_DEPTH_FORMAT` | RW | 0 D24, 1 D24S8, 2 D32 + u8 stencil |
| `0x0408` | `ROP_STENCIL_ENABLE` | RW | bit0 |
| `0x040c` | `ROP_STENCIL_FUNC` | RW | func[2:0], ref[10:3], read mask[18:11], write mask[26:19] |
| `0x0410` | `ROP_STENCIL_OPS` | RW | sfail[2:0], zfail[5:3], zpass[8:6] |
| `0x0414` | `ROP_STENCIL_BASE` | RW | separate u8 stencil buffer (D32; u8/sample at 4×/8×, N-byte aligned) |
| `0x0418` | `ROP_CLEAR` | RW | bit0 colour, bit1 depth, bit2 stencil |
| `0x041c` | `ROP_CLEAR_COLOR0` | RW | raw storage word (RGBA16: `R|G<<16`) |
| `0x0420` | `ROP_CLEAR_COLOR1` | RW | raw storage word (RGBA16: `B|A<<16`) |
| `0x0424` | `ROP_CLEAR_DEPTH` | RW | depth clear value |
| `0x0428` | `ROP_CLEAR_STENCIL` | RW | bits 7:0 |
| `0x042c` | `ROP_CLEARED` | RO | pixels filled by the last fast-clear job |
| `0x0430` | `ROP_CLEAR_LINES` | RO | 64-byte line writes issued by that clear |
| `0x0434` | `ROP_CYCLES` | RO | cycles from `start` to `done` |
| `0x0438` | `ROP_SAMPLES` | RW | 4-bit field: 1 (legacy), 4 or 8 (fixed-pattern MSAA) |
| `0x043c` | `ROP_SAMPLE_MASK` | RW | enabled sample bits `[7:0]` (low N bits at 4x/8x) |
| `0x0440` | `ROP_RESOLVE_BASE` | RW | 1× colour resolve attachment base (matches target 0 format) |
| `0x0444` | `ROP_RESOLVE_ENABLE` | RW | bit0: resolve N×→1× after the fragment stream |
| `0x0448` | `ROP_COLOR_COUNT` | RW | 1..4 batched colour attachments |
| `0x044c`/`0x0450`/`0x0454` | `ROP_COLOR_BASE1..3` | RW | bases of colour targets 1..3 |
| `0x0458`/`0x045c`/`0x0460` | `ROP_COLOR_FORMAT1..3` | RW | target 1..3 format (RGBA16 only for target 0) |
| `0x0464`/`0x0468`/`0x046c` | `ROP_BLEND_MODE1..3` | RW | per-target blend mode |
| `0x0470`/`0x0474`/`0x0478` | `ROP_WRITE_MASK1..3` | RW | per-target channel mask |
| `0x047c`/`0x0480`/`0x0484` | `ROP_CLEAR_COLOR0_1..3` | RW | per-target clear word used by a batched MRT clear |
| `0x0488`/`0x048c`/`0x0490` | `ROP_RESOLVE_BASE1..3` | RW | 1× colour resolve bases for targets 1..3 |
| `0x0494` | `ROP_QUERY_ADDR` | RW | G6.9b occlusion-query result u64 device address (8-byte aligned, 0 = off) |
| `0x0498` | `ROP_QUERY_LAST` | RO | passed-fragment/sample count added by the last normal ROP job (0 for early-Z/clear/off) |
| `0x049c` | `ROP_RESOLVE_DEPTH_MODE` | RW | G6.5c depth resolve mode (3 bits): 0 none, 1 sample-zero, 2 average, 3 min, 4 max |
| `0x04a0` | `ROP_RESOLVE_STENCIL_MODE` | RW | G6.5c stencil resolve mode (3 bits): 0 none, 1 sample-zero, 3 min, 4 max (2 average rejected) |
| `0x04a4` | `ROP_RESOLVE_DEPTH_BASE` | RW | 1× u32 raw-depth resolve output base (4-byte aligned) |
| `0x04a8` | `ROP_RESOLVE_STENCIL_BASE` | RW | 1× u8 stencil resolve output base |

`ROP_CLEARED`/`ROP_CLEAR_LINES` measure the clear's batching: a `P`-pixel
clear of `B` bytes/pixel issues `ceil((base mod 64 + P*B)/64)` line writes
and no reads, instead of `P` fragment iterations. In the directed
40x30 RGBA8 + D32 + stencil clear, 1200 pixels of three targets complete in
846 cycles and 169 line writes, i.e. 1.42 target-pixels/cycle including all
three attachments; the per-fragment path costs 8–10 cycles/pixel. The
default fragment-path throughput is still one pixel per iteration; G6.5j adds
an opt-in bounded dual-lane/quad profile for normal 1× fragments (§3.19),
G6.5j.3 adds opt-in 2/4-lane pairing for 1× non-Hi-Z early-Z groups,
G6.5j.4a adds 2/4-lane grouping for 4×/8× MSAA early-Z/Hi-Z fragment groups,
G6.5j.4c/batch-15 adds bounded 2/4-lane and oct-lane 8-fragment grouping for
4×/8× MSAA normal/MRT fragments (shared counters, unique line loads,
per-sample lane forwarding, union-strobe writes and strict serial fallback;
extended blend/logic runs in the wide paths),
G6.5j.4b/batch-15 adds an opt-in bounded per-fragment atomic colour RMW slice
(RGBA8_UINT/R32_UINT/R16_UINT/R32_SINT/R16_SINT and RGBA16F binary16
ADD/MIN/MAX/EXCH/CAS with group line buffering and strict serial fallback,
§3.19), while full 8-fragment-lane 4×/8× early-Z/Hi-Z grouping, grouped
stencil-shadow mutation and a claimed full 4–8 px/cycle throughput rate
remain open (arbitrary 2D partial clear/resolve rectangles and D32
colour/depth/stencil resolve breadth landed). With
`ROP_SAMPLES = 4` or `8` the depth
array is N × 4 bytes/pixel (N interleaved u32 samples) and each colour target
stores N samples in its own format: 4 bytes/sample for RGBA8/RGB10A2/sRGB8,
8 bytes/sample for RGBA16 (`ROP_COLOR_FORMAT* = 3`), so an RGBA16 pixel is
N × 8 bytes and requires 32/64-byte base alignment at 4×/8×. D24S8 packs
depth+stencil in each sample word and D32S8's separate u8 stencil buffer is N
bytes/pixel at `ROP_STENCIL_BASE` (which must be N-byte aligned at 4×/8×), one
fragment record is 128 bytes (the 64-byte A20 record plus a coverage/sample-
depth side line), and `ROP_RESOLVE_*` appends one read/write pass over the
`width × height` colour resolve targets. Colour resolve is the exact
per-field average `round((s0+...+sN-1)/N)` in the stored representation:
RGBA8/sRGB8_ALPHA8 average each stored 8-bit channel byte (sRGB stays
encoded), RGB10A2 averages its 10:10:10:2 fields, and RGBA16 averages its four
16-bit fields. With `ROP_COLOR_COUNT > 1` the ROP resolves every active
target to its own base (`ROP_RESOLVE_BASE`, then `ROP_RESOLVE_BASE1..3`) in
the same job. `ROP_RESOLVE_DEPTH_MODE`/`ROP_RESOLVE_STENCIL_MODE` append
separate 1× raw-depth u32 and 1× u8 stencil outputs (`ROP_RESOLVE_DEPTH_BASE`/
`ROP_RESOLVE_STENCIL_BASE`) for 4×/8× jobs, including zero-fragment resolve
jobs; the depth modes are sample-zero, average, min and max over the storage
raw depth field (24-bit for D24/D24S8, 32-bit for D32), and stencil supports
sample-zero, min and max (average faults 3); mode 0 for one aspect leaves that
resolve output array untouched. The ICD depth/stencil resolve
path stages per-sample depths to the 24-bit domain and re-encodes D32 outputs
with `depth_from_24`, which is the byte-exact RefBackend/RTL contract.

G6.9/G6.12 MRT reads each fragment record and runs the depth/stencil test once,
then performs one colour read/modify/write per active target and per passing
sample at 4×/8×. For a `P`-pixel, `N`-target draw the fragment path therefore
costs one record read, one depth read (when enabled) and `N` colour line
accesses instead of `N` full fragment-stream replays; the 4-target directed
32×32 1× draw stays within the same per-fragment base cost plus three extra
colour accesses per surviving fragment. At 4×/8× MSAA all active targets may
use any of the four ROP v2 colour formats (RGBA8, RGB10A2, sRGB8_ALPHA8, or
RGBA16 at target 0 only), share the per-sample depth attachment, and each
target applies its own blend mode and write mask per sample. A resolve may
cover all active targets (per-attachment bases); a resolve with
`ROP_SAMPLES = 1`, an RGBA16 secondary target, an out-of-range/stencil-average
resolve mode or stencil resolve with the stencil-less D24 format faults (3)
rather than silently degrading. At 4×/8× the ROP also supports per-sample
stencil (`ROP_STENCIL_*`, `ROP_DEPTH_FORMAT = 1` packed D24S8 or `2` D32S8
separate N-byte stencil) and `ROP_CLEAR` fast clear of 1..4 colour targets in
any supported format and D32_SFLOAT/D24S8/D32S8 depth/stencil; clear line count
scales with the N-sample arrays (`ceil((base mod 64 + P*N*B)/64)` where B is 4
bytes/sample or 8 for RGBA16, and `ceil((base mod 64 + P*N)/64)` for D32S8
stencil). ICD render-pass clears, `vkCmdClear*Image` and dynamic-rendering
clears all use the ROP fast-clear on the RTL path at 4×/8× as well as 1×; a
single batched ROP job writes all targets for a draw.

G6.8 drives these registers from the Vulkan ICD: `vkCmdDraw` copies the
render-pass colour/depth formats and the pipeline blend/stencil/write-mask
state into the `SimBackend` ROP job (the register values above are the same
words), and render-pass `CLEAR` / `vkCmdClear*Image` issue a `clear_mask` job
instead of a host memset. A pipeline that asks for a format, blend factor/op
or stencil combination outside this table fails at creation; the host
reference ROP applies the identical integer rules so ref-vs-RTL output is
byte-exact.

G6.9c conditional rendering is a CP predicate read plus skip state, not a new
pipeline stage: `COND_BEGIN` issues one 64-byte-line read of the 32-bit
predicate word (translated when CP-VM is enabled), and while skipping no
descriptor fetch, launch, rasterizer, fragment shader or ROP job runs for
skipped `DISPATCH`/`DRAW` commands. Fences, head retirement and query commands
still progress; `CP_CTX_COND` reports active/skip/inverted/predicate bits.
The Vulkan SimBackend issues one `COND_BEGIN` (and one `COND_END`) CP script
per begin/end command and skips the corresponding backend work when the CP
decides skip; RefBackend reads the same 32-bit device-memory word. In the
`conditional_rtl` differential each `COND_BEGIN`/`COND_END` command measured
79 CP cycles, and an enabled 8×8 conditional draw still ran raster 1,951 / FS
2,025 / ROP 1,952 cycles while skipped draws emitted no raster/FS/ROP work.

G6.9b occlusion queries use `ROP_QUERY_ADDR` to arm a 64-bit device-memory
result counter on the final ROP job of a draw. The ROP adds its exact
passed-fragment count (1x) or passed-sample count (4x/8x) to the little-endian
u64 with carry, using one line read and one 8-byte-strobed line write on its
single-outstanding memory port; `ROP_QUERY_LAST` reports the added count.
Early-Z/Hi-Z passes never receive the address, so occluded fragments and
tile-skipped fragments cannot increment the counter, and fully occluded draws
(no final ROP job) add zero. A clear or zero-fragment job adds zero and
performs no query memory access. The CP DRAW path supplies the active
per-context query address through `rop.queryAddr`; host-dispatched SimBackend
draws pass the mapped image address as the final `O` script token (index 57).

G6.9g render-pass secondary command buffers add no ROP/CP/RTL command, register
or counter: `vkCmdExecuteCommands` is ICD command-recording state that validates
inheritance and expands accepted secondary draws into the same draw/ROP jobs as
inline draws, so RTL rasterizer/FS/ROP cycle costs and the disjoint MMIO map
(free tail `0x22d0..0x22ff` unused) are unchanged. Bounded host/RTL differential
evidence is `secondary_commands_host` (0.11 s) and `secondary_commands_rtl`
with 10 colour/depth/resolve dumps (1× colour/depth 128 B each; 4×
colour/depth 512 B each plus 128 B resolve): inline==secondary byte-identical
on each backend, RefBackend-vs-RTL colour/resolve 0 byte differences, and depth
within one 24-bit step from the pre-existing fixed-point depth conversion;
`secondary_commands_rtl` ran 8 RTL draws in 711.16 s with raster 1,010 /
assemble+raster 1,943, FS 2,025 or 3,049 and ROP 1,943 or 2,967 cycles per
draw (ordinary RTL draw jobs; no new secondary-command hardware path).

G6.9g.2 multi-subpass render passes and 1× RGBA8_UNORM input/preserve
attachments likewise add no ROP/CP/RTL command, register or counter: subpass
transitions (`vkCmdNextSubpass(2)`) issue a host sequence fence plus tracked
image-layout updates, preserve lists are enforced by validation and untouched
linear image memory, and `subpassInput` reads lower to the existing class-5
`TLD` texel fetch at the current fragment's pixel coordinate. The disjoint MMIO
tail `0x22d0..0x22ff` remains unused and no earlier window changes. Bounded
host/RTL evidence: `multi_subpass_host` 0.26 s and `multi_subpass_rtl`
399.25 s, 8 dumps/1,024 B (3 colour + depth, inline and secondary) with
inline==secondary byte-identical on each backend, 0 RefBackend-vs-RTL colour
byte differences and depth differences bounded by one 24-bit step; 4 RTL draws
of 32 fragments each (subpass 0 MRT+depth: raster 1,943 / FS 3,049 / ROP 2,965
cycles, early-Z on with 980 ez cycles and 1 Hi-Z tile; subpass 1 input
attachment: raster 1,943 / FS 2,025 / ROP 917 cycles, early-Z off), plus
917-cycle clear ROP jobs.

Batch-13 rptmux S3.1–S3.5 keeps the MMIO map unchanged (no new window; free
`0x2a40..0x2a7f` previously left free is now the physical 4-TMU arbitration
evidence window (§3.18d); `VAIOMMU_*` remains at `0x2a80..0x2abc`), and all
checked-in default cycle results are unchanged. Dynamic viewport/scissor, partial render areas,
1..8 subpasses, inherited secondary render area/viewport/scissor, partial
multi-rectangle resolves and aliasing checks (S3.1/S3.2) add no ROP/CP draw
command or register; partial RTL resolves use the existing ROP resolve job
into a scratch destination plus exact rectangle copyback. S3.3 adds additive
internal ASTC HDR RGBA16F descriptor IDs `64..77` (2D) and `78..91` (2D-slice
volumes) with exact integer-LNS→binary16 conversion in the shared
Python/RefBackend/RTL decoder; nearest-only 2D/volume `TEX`/`TLD` restrictions
apply and BC6H/BC7 IDs `92..95` plus true 3D ASTC blocks remain loud
rejections. S3.4 (`AURORA_PHYS_TMU=4`) adds four independent physical
`TextureUnit` samplers with private caches and a deterministic round-robin
single-outstanding memory arbiter; it reuses the existing `TMU_SLICE_*`
window (`0x2160..0x21bf`) for per-TMU request/response/texel/fault/stall
counters (slot `i` == physical TMU `i`) and exposes arbiter
grant/wait/contention/starvation/max-wait-age evidence through the optional
`physTmuStats` CU output used by the standalone bench rather than a new host
window. S3.5 adds `AURORA_SHARED_HIER=1` for the combined shared L0T/L1T +
L0I hierarchy and 8-requester cache wrappers with the default 4-port modules
unchanged. Exact measured standalone/physical/scale-out numbers and default
contract proofs are in docs/06 §9; these opt-in profiles are isolated from the
default build directories and default smoke/G3/L1/L2/timing contracts.

### 3.6 Early-Z and Hi-Z pass (`0x14e0..0x14f4`, `0x150c..0x151c`, `0x15a0..0x15ac`, `0x15ec..0x15fc`, G6.3)

The ROP's test-only early-Z pass has its own control/counter window. It sits at
`0x14e0` because the earlier windows are occupied; the G6.4 ROP v2 registers in
the `0x4xx` range are shadowed by the per-CU perf aperture, so read-back
counters live here.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x14e0` | `ROP_EARLY_Z` | RW | bit0: next ROP job is a test-only early-Z pass |
| `0x14e4` | `ROP_EZ_COUNT_OUT` | RW | u32 address receiving the survivor count (0 = none) |
| `0x14e8` | `ROP_EZ_TESTED` | RO | fragments tested by the last early-Z pass |
| `0x14ec` | `ROP_EZ_REJECTED` | RO | fragments rejected before fragment shading |
| `0x14f0` | `ROP_EZ_SHADED` | RO | fragments surviving to the fragment shader |
| `0x14f4` | `ROP_EZ_CYCLES` | RO | cycles of the last early-Z pass |
| `0x150c` | `ROP_DEPTH_BOUNDS` | RW | bit0: enable Vulkan inclusive depth bounds |
| `0x1510` | `ROP_DEPTH_BOUNDS_MIN` | RW | inclusive lower bound in raw attachment units |
| `0x1514` | `ROP_DEPTH_BOUNDS_MAX` | RW | inclusive upper bound in raw attachment units |
| `0x1518` | `ROP_DEPTH_BIAS` | RW | signed constant depth bias in storage units |
| `0x151c` | `ROP_HIZ` | RW | bit0: build/use the conservative multi-level Hi-Z pyramid |
| `0x15a0` | `ROP_HIZ_TILES` | RO | 8×8 base tiles built by the last early-Z job |
| `0x15a4` | `ROP_HIZ_TILES_REJECTED` | RO | distinct 8×8 base tiles with fragments skipped by Hi-Z |
| `0x15a8` | `ROP_HIZ_FRAGS_SKIPPED` | RO | fragments skipped by a tile rejection |
| `0x15ac` | `ROP_HIZ_CYCLES` | RO | early-Z cycles with Hi-Z enabled (build + lookup) |
| `0x15ec` | `ROP_HIZ_L1_TILES` | RO | 16×16 level-1 tiles built |
| `0x15f0` | `ROP_HIZ_L1_TILES_REJECTED` | RO | distinct 16×16 tiles rejected by Hi-Z |
| `0x15f4` | `ROP_HIZ_L2_TILES` | RO | 32×32 level-2 tiles built |
| `0x15f8` | `ROP_HIZ_L2_TILES_REJECTED` | RO | distinct 32×32 tiles rejected by Hi-Z |
| `0x15fc` | `ROP_HIZ_LEVELS` | RO | pyramid levels built for the last early-Z job (3 when Hi-Z ran) |

The pass reads each 64-byte fragment record and applies the enabled stencil
compare/read mask (on D24S8/D32S8) and depth/bounds compare, compacts survivors
in place, and writes the survivor count to `ROP_EZ_COUNT_OUT` when non-zero. It
never writes colour, depth or stencil, so the normal ROP job still owns every
write (late-Z policy) and the image is unchanged. Stencil-aware early-Z is
restricted to 1× and requires the stencil attachment to be invariant across the
pass (`stencilWriteMask == 0` or all three stencil operations `KEEP`); mutating
stencil combinations, clear/resolve and MSAA fault with code 3 loudly. The
counters persist across a following normal ROP job so the host can read them
after the draw completes; they are replaced by the next early-Z job.

With `ROP_HIZ` set, the same job first rebuilds a job-local conservative
pyramid from the current depth attachment: 8×8 base (up to 256 entries,
128×128), reduced by 2×2 into 16×16 (up to 64) and 32×32 (up to 16) levels
(336 entries total). The tables never cross jobs, so attachment changes and
prior depth writes cannot leave a stale bound. Lookup checks the coarsest
level first and accepts only monotone LESS/LEQUAL/GREATER/GEQUAL compares:
LESS/LEQUAL reject when the final source depth is at/above the tile maximum;
GREATER/GEQUAL reject when it is at/below the tile minimum. Unresolved tiles
fall back to the exact per-fragment test. EQUAL/NOTEQUAL/NEVER, stencil,
clear/resolve, MSAA, a depth-writing job, or a base grid larger than 256 entries
(128×128) fault loudly (`ROP_FAULT=3`). `ROP_EZ_TESTED`, `ROP_EZ_REJECTED` and
`ROP_EZ_SHADED` stay exact; `ROP_HIZ_TILES`/`TILES_REJECTED` keep their 8×8
base semantics and the L1/L2 counters add per-level evidence. Rebuild,
reduction and rejection costs are included in `ROP_EZ_CYCLES`/`ROP_HIZ_CYCLES`.

`ROP_DEPTH_BOUNDS_MIN`/`MAX` are compared inclusively against the final
(format-masked, biased, saturated) depth in both early-Z and the late ROP. The
constant bias is added exactly once; the ICD maps one Vulkan `r` unit to one
stored-depth unit and rejects a non-zero slope factor loudly.

---

### 3.7 Command-processor VM window (`0x1600..0x1630`, A1a)

These registers expose the CP-side Sv39 translation unit used when the active
ring context has `CP_CTX_PT_ENABLE=1` (see `docs/cp-abi.md` §1.2.1/§9.7 and
`docs/mmu-integration.md` §3.7). They are free-running since block reset and
are not cleared by `PERF_CTL.clear`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1600` | `CP_VM_REQUESTS` | RO | CP metadata accesses submitted to the CP-VM unit |
| `0x1604` | `CP_VM_TLB_HITS` | RO | CP-VM TLB hits |
| `0x1608` | `CP_VM_TLB_MISSES` | RO | CP-VM TLB misses entering the walker |
| `0x160c` | `CP_VM_WALKS` | RO | page-table walk sequences started |
| `0x1610` | `CP_VM_WALK_LINES` | RO | PTE line reads issued on the shared-L2 walker master |
| `0x1614` | `CP_VM_FAULTS` | RO | CP-VM translation faults delivered |
| `0x1618` | `CP_VM_FLUSH_ASID_COUNT` | RO | flush-by-ASID pulses applied to CP-VM |
| `0x161c` | `CP_VM_FLUSH_ALL_COUNT` | RO | flush-all pulses applied to CP-VM |
| `0x1620` | `CP_VM_LAST_FAULT_CODE` | RO | bit8 valid, `[7:0]` last detailed walker fault code |
| `0x1624` | `CP_VM_LAST_FAULT_ADDR_LO` | RO | last CP-VM faulting VA `[31:0]` |
| `0x1628` | `CP_VM_LAST_FAULT_ADDR_HI` | RO | last CP-VM faulting VA `[63:32]` |
| `0x162c` | `CP_VM_FLUSH` | W1P | bit0: flush-all CP-VM TLB/PWC |
| `0x1630` | `CP_VM_FLUSH_ASID` | W | pulse CP-VM flush-by-ASID for `wdata[8:0]` |

The legacy physical context path (`ptEnable=0`) bypasses the CP-VM unit, so
these counters stay at zero for existing physical ring traffic.

### 3.7b Shared GPU MMU/TLB hierarchy window (`0x1880..0x18e7`, A1d)

These free-running counters/controls are active when `AuroraConfig.sharedMmu`
(`AURORA_SHARED_MMU=1`) routes CP and CU translation through one central
ASID/VMID-tagged TLB/PWC/walker (`docs/mmu-integration.md` §8). The window is
disjoint from all earlier blocks; `tests/test_host_regs.py` pins every offset
and `sim/main.cpp` constants. Read-only fields are zero in the default
`sharedMmu=false` build; the write controls then only alias the legacy
shootdown controls.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1880` | `SH_MMU_REQUESTS` | RO | accepted requests across CP and CU ports |
| `0x1884` | `SH_MMU_TLB_HITS` | RO | shared TLB hits (including cross-engine hits) |
| `0x1888` | `SH_MMU_TLB_MISSES` | RO | TLB misses entering the walker |
| `0x188c` | `SH_MMU_WALKS` | RO | page-walk sequences started |
| `0x1890` | `SH_MMU_PWC_HITS` | RO | page-walk-cache level hits |
| `0x1894` | `SH_MMU_WALK_LINES` | RO | PTE line reads on the shared walker master |
| `0x1898` | `SH_MMU_FAULTS` | RO | translation faults delivered |
| `0x189c` | `SH_MMU_SHOOTDOWNS` | RO | applied shootdown commands (all/ASID/VMID) |
| `0x18a0` | `SH_MMU_FLUSH_ALL_COUNT` | RO | applied flush-all commands |
| `0x18a4` | `SH_MMU_FLUSH_ASID_COUNT` | RO | applied flush-by-ASID/PASID commands |
| `0x18a8` | `SH_MMU_FLUSH_VMID_COUNT` | RO | applied flush-by-VMID commands |
| `0x18ac` | `SH_MMU_INVALIDATED` | RO | TLB+PWC entries invalidated |
| `0x18b0` | `SH_MMU_DRAIN_CYCLES` | RO | summed request-to-application drain cycles |
| `0x18b4` | `SH_MMU_MAX_DRAIN` | RO | worst observed drain episode |
| `0x18b8` | `SH_MMU_LAST_FAULT_INFO` | RO | bit8 valid, `[7:0]` detailed code, bit9 write, bit10 exec |
| `0x18bc` | `SH_MMU_LAST_FAULT_TAGS` | RO | `[8:0]` ASID/PASID, `[16:9]` VMID, `[21:17]` context, `[23:22]` engine |
| `0x18c0` | `SH_MMU_LAST_FAULT_ADDR_LO` | RO | last faulting VA `[31:0]` |
| `0x18c4` | `SH_MMU_LAST_FAULT_ADDR_HI` | RO | last faulting VA `[63:32]` |
| `0x18c8` | `SH_MMU_FAULT_CP` | RO | CP-attributed faults |
| `0x18cc` | `SH_MMU_FAULT_CU_DATA` | RO | CU load/store-attributed faults |
| `0x18d0` | `SH_MMU_FAULT_CU_FETCH` | RO | CU instruction-fetch-attributed faults |
| `0x18d4` | `SH_MMU_STATUS` | RO | bit0 flush/drain busy, bit1 sharedMmu enabled |
| `0x18d8` | `SH_MMU_FLUSH_ALL` | W1P | bit0: shared flush-all |
| `0x18dc` | `SH_MMU_FLUSH_ASID` | W | shared flush-by-ASID/PASID `wdata[8:0]` |
| `0x18e0` | `SH_MMU_FLUSH_VMID` | W | shared flush-by-VMID `wdata[7:0]` |
| `0x18e4` | `SH_MMU_VMID` | RW | VMID for the legacy host-path CU MMU config |

Per-port counters also drive `CP_VM_*` for the CP port in shared mode; see
`docs/mmu-integration.md` §8.3.

### 3.7c Bounded two-stage translation window (`0x1d80..0x1def`, G4.4 slice)

These free-running counters/controls expose the opt-in two-stage graphics
translator (`TwoStageMmu`, `docs/mmu-integration.md` §9). They live in the
free gap after `SECTOR_END` (`0x1d80`) and before the COPY/FILL window
(`0x1e00`), are zero/disabled at reset, and are not cleared by
`PERF_CTL.clear`. Stage-2-disabled operation issues no stage-2 walker reads
and leaves every stage-2 counter at zero, so existing single-stage graphics
cycle contracts and `GFX_VM_*` values are unchanged.

| Offset | Name | Meaning |
|---|---|---|
| `0x1d98` | `TS_MMU_STATUS` | bit0 stage-2 enable, bit1 stage-2 config valid, bit2 busy, bit3 path available, bit4 nested walk active |
| `0x1d9c` | `TS_MMU_REQUESTS` | accepted graphics translation requests |
| `0x1da0`/`0x1da4` | `TS_MMU_STAGE1_TLB_HITS`/`MISSES` | stage-1 TLB hit/miss counts |
| `0x1da8`/`0x1dac` | `TS_MMU_STAGE2_TLB_HITS`/`MISSES` | stage-2 TLB hit/miss counts |
| `0x1db0`/`0x1db4` | `TS_MMU_STAGE1_WALKS`/`STAGE2_WALKS` | walk starts per stage |
| `0x1db8` | `TS_MMU_WALK_LINES` | stage-1 + stage-2 PTE line reads on the merged L2 path |
| `0x1dbc` | `TS_MMU_TRANSLATIONS` | completed VA->GPA->HPA translations |
| `0x1dc0`/`0x1dc4` | `TS_MMU_STAGE1_FAULTS`/`STAGE2_FAULTS` | faults attributed to each stage |
| `0x1dc8` | `TS_MMU_REJECTS` | stage-2 config/range/nested-config loud rejections (codes 10/11/12) |
| `0x1de8`/`0x1dec` | `TS_MMU_FLUSH_COUNT`/`FLUSH_ASID_COUNT` | applied both-stage flush pulses |

`TS_MMU_LAST_FAULT_*` at `0x1dcc..0x1de3` carries valid/code/write/exec/stage,
the faulting VA, intermediate GPA and ASID/VMID/context/engine/stage tags;
`TS_MMU_CTL` bit1 opts into G4.4.3 nested stage-1 PTE GPA->HPA fetches;
their stage-2 translations share the stage-2 walker/TLB/PWC counters and
`TS_MMU_WALK_LINES` (stage-1 `memS1` beats plus stage-2 `memS2` beats), while
`TS_MMU_TRANSLATIONS` still counts only completed top-level VA->GPA->HPA
requests. `TS_MMU_FLUSH`/`TS_MMU_FLUSH_ASID` at `0x1d90`/`0x1d94` flush the two stages
and `TS_MMU_FAULT_CLEAR` (`0x1de4`) clears sticky fault valid. `TS_MMU_CAP`
(`0x1d80`) reports the feature word `0x0027_191f` in the default per-engine
build and zero in `sharedMmu=true` builds, where an active stage-2 request is
rejected loudly with code 10.

### 3.7d Bounded remote/device-TLB invalidation window (`0x2100..0x215f`, G4.4 continuation)

`DTLB_*` (24 words, disjoint after RF at `0x20d8`) exposes the opt-in
`TlbInvalidation` protocol (`docs/mmu-integration.md` §10). It is zero in
the default build, resets `DTLB_CTL=0` in the `AURORA_TLB_INV=1` build, and
reports capability `0x0140_043f` when present. The window carries
capability/control/doorbell, descriptor TAGS/VA/RANGE/TIMEOUT, status,
queue count/tail/ack/completed, per-scope flush counters (`FLUSH_ALL`,
`FLUSH_ASID`, `FLUSH_VMID`, `FLUSH_VA`), `TIMEOUTS`, `DEFERRALS`, `FAULTS`,
`LAST_FAULT`, `LAST_COMPLETION`, `EPOCH` and `IRQ` mask/pending/W1C. Counters
are free-running (not cleared by `PERF_CTL`); completion/IRQ and timeout/retry
counters are deterministic evidence for full-RTL regression scripts. Existing
`GFX_VM_*`, `TS_MMU_*`, `CP_VM_*`, `SH_MMU_*` flush counters continue to
observe the wired invalidations, and `DeviceIommu` exposes an internal flush
acknowledge (through `GpuMcuIO.iommuInvAck`) rather than a new HOST window.

### 3.8 Command-processor packet-stream and conditional-status window (`0x1640..0x1663`, A1b/G6.9c)

The A1b window exposes the additive packet-stream ABI (`docs/cp-abi.md`
§2.1/§9.8); the G6.9c conditional-status word follows it at `0x1660`. The
block sits in the free tail after the CP-VM block and is selected by
`CP_CTX_SEL` for context-scoped rows. Packet counters are free-running since
block reset and are not cleared by `PERF_CTL.clear`; `CP_CTX_COND` mirrors the
selected context's live conditional state.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1640` | `CP_PKT_CAP` | RO | capability/version: `[7:0]` version 1, `[11:8]` header type 3, `[19:12]` max payload dwords 16 (`0x00010301`) |
| `0x1644` | `CP_PKT_OPCODES` | RO | supported packet opcode bitmap `0x3fff` (NOP/DISPATCH/DRAW/COPY/FILL/FENCE/WAIT/TIMESTAMP/WRITE_REG/QUERY_BEGIN/QUERY_END/COND_BEGIN/COND_END/WAIT_OTHER) |
| `0x1648` | `CP_CTX_RING_MODE` | RW | selected context framing: bit0 0 = legacy ring (reset default), 1 = packet stream |
| `0x164c` | `CP_PKT_PACKETS` | RO | decoded packet commands (header+payload accepted into decode) |
| `0x1650` | `CP_PKT_PAYLOAD_DWORDS` | RO | payload dwords consumed by decoded packets |
| `0x1654` | `CP_PKT_FAULTS` | RO | packet validation faults (`0x4c..0x51`) |
| `0x1658` | `CP_CTX_FAULT_PKT_HDR` | RO | selected context: raw 32-bit header of the last packet validation fault |
| `0x165c` | `CP_CTX_FAULT_PKT_OFF` | RO | selected context: ring byte offset of that faulted packet header |
| `0x1660` | `CP_CTX_COND` | RO | selected context conditional state: bit0 active, bit1 skipping, bit2 latched inverted flag, bit3 last predicate nonzero |

`CP_PKT_PACKETS` and `CP_PKT_PAYLOAD_DWORDS` increment when a validated packet
enters command decode (so a preempted/resumed DISPATCH is counted once);
`CP_PKT_FAULTS` counts validation faults only, not CP-VM faults on packet
fetches (those are in `CP_VM_FAULTS`). Legacy rings leave all three at zero and
pay no packet cycles. No per-packet latency or byte counters exist yet.

### 3.8a Host 3-D launch-shape window (`0x1664..0x1678`)

These six RW registers sit in the free tail between `CP_CTX_COND` and the
firmware scheduler window. They are launch configuration, not counters. The
legacy `GRID`/`BLOCK` words at `0x0018`/`0x001c` stay 1-D totals; writing
`GRID` sets `(GRID_X,1,1)` and writing `BLOCK` sets `(BLOCK_X,1,1)`, so
existing 1-D programs are unchanged. `CONTROL.start` validates the shape
loudly: grid axes `1..65535` with a total product `1..2^32-1`, block axes
`1..128` with a product `1..128`; an invalid start sets the host fault bit
instead of truncating.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1664` | `GRID_X` | RW | workgroups in x (1..65535) |
| `0x1668` | `GRID_Y` | RW | workgroups in y (1..65535) |
| `0x166c` | `GRID_Z` | RW | workgroups in z (1..65535) |
| `0x1670` | `BLOCK_X` | RW | threads per workgroup in x (1..128) |
| `0x1674` | `BLOCK_Y` | RW | threads per workgroup in y (1..128) |
| `0x1678` | `BLOCK_Z` | RW | threads per workgroup in z (1..128) |

### 3.9 GPU MCU firmware queue-scheduler window (`0x1680..0x16ac`, A2)

The A2 scheduler evidence block sits after the A1b packet window. The firmware
writes the values through its extended MCU MMIO (`0x4120..0x414c`), and the MCU
mirrors them read-only to the host. They are event counts/state, not a
calibrated scheduler model; the one cycle measurement is the CP's own
`preemptCycles` drain for the last honored pause.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1680` | `MCU_SCHED_STATE` | RO | `[0]` enabled, `[7:4]` active queue, `[11:8]` last completed queue, `[15:12]` last dispatched queue, `[19:16]` CP-context owner mask |
| `0x1684` | `MCU_SCHED_SUBMITS` | RO | queue doorbells accepted |
| `0x1688` | `MCU_SCHED_DISPATCHES` | RO | queue dispatches/resumes programmed into CP contexts |
| `0x168c` | `MCU_SCHED_COMPLETIONS` | RO | queues completed (head=tail, fence ack reached) |
| `0x1690` | `MCU_SCHED_PREEMPTIONS` | RO | preemption requests honored at a safe point (workgroup boundary for compute DISPATCH, command-boundary fallback for DRAW/unsupported commands) |
| `0x1694` | `MCU_SCHED_FAULTS` | RO | queues removed after a CP fault |
| `0x1698` | `MCU_SCHED_QSTATE` | RO | 4-bit per-queue state for eight queues |
| `0x169c` | `MCU_SCHED_ORDER` | RO | last eight dispatched queue ids, 4 bits each (newest in `[3:0]`) |
| `0x16a0` | `MCU_SCHED_CP_IRQS` | RO | scheduler-owned queue dispatches that observed a CP fence IRQ |
| `0x16a4` | `MCU_SCHED_LAST_FAULT` | RO | `[7:0]` last faulted queue, `[15:8]` CP fault code |
| `0x16a8` | `MCU_SCHED_PREEMPT_INFO` | RO | `[7:0]` last preempted queue, `[15:8]` saved next-WG cursor, `[23:16]` CP preempt status |
| `0x16ac` | `MCU_SCHED_PREEMPT_CYCLES` | RO | CP preempt request-to-pause drain cycles for that preemption |

The counters are incremented by the firmware scheduler loop, so they require
the MCU to be executing (`--gpu-fw` + scheduler mailbox commands); they stay
zero in a host-CP-only run. `MCU_SCHED_CP_IRQS` counts dispatches whose CP
sticky fence IRQ was observed before the firmware drained it, not raw IRQ
edges. Doorbell-to-completion wall cycles can be measured by the host/sim
around the doorbell/query sequence, while `MCU_SCHED_PREEMPT_CYCLES` records
the CP's request-to-pause drain in CP cycles (bounded by one workgroup for a
compute DISPATCH; G7.7 evidence).

### 3.10 Command-processor queue-engine evidence window (`0x16e0..0x1704`, A1c)

The A1c CP window exposes the two engine classes (graphics = shared/legacy 0
plus dedicated graphics 1; compute = dedicated compute 2) and the fair
command-boundary arbiter over the shared single-`DrawEngine` execution path.
Counters are free-running since block reset and are not cleared by
`PERF_CTL.clear`. `CP_CTX_ENGINE` at `0x1740` (selected by `CP_CTX_SEL`) holds
the per-context class (`0` shared/legacy reset default, `1` graphics, `2`
compute, `3` reserved faults `0x56`).

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1740` | `CP_CTX_ENGINE` | RW | selected context engine class: 0 shared/legacy, 1 graphics, 2 compute |
| `0x16e0` | `CP_ENG_STATE` | RO | bit0 graphics runnable, bit1 compute runnable, bit2 active command is compute; `[15:8]` graphics pending context mask, `[23:16]` compute pending context mask |
| `0x16e4` | `CP_ENG_GFX_RETIRED` | RO | graphics-class commands retired |
| `0x16e8` | `CP_ENG_CMP_RETIRED` | RO | compute-class commands retired |
| `0x16ec` | `CP_ENG_GFX_PENDING_CYCLES` | RO | cycles with a runnable graphics-class context |
| `0x16f0` | `CP_ENG_CMP_PENDING_CYCLES` | RO | cycles with a runnable compute-class context |
| `0x16f4` | `CP_ENG_BOTH_PENDING_CYCLES` | RO | cycles both engine classes had runnable work |
| `0x16f8` | `CP_ENG_SWITCHES` | RO | arbitration switches between engine classes at command boundaries |
| `0x16fc` | `CP_ENG_SERIAL_CYCLES` | RO | cycles the active engine blocked a pending command of the other class on the shared execution resource |
| `0x1700` | `CP_ENG_GFX_FAULTS` | RO | graphics-class context faults |
| `0x1704` | `CP_ENG_CMP_FAULTS` | RO | compute-class context faults |

`tests/test_host_regs.py` checks this window is disjoint from the earlier
CP/L2/MCU/L1 windows and that `sim/main.cpp` mirrors every offset. These are
event/occupancy counters, not a calibrated throughput model; the A1c RTL
system test (`tests/run_a1c_engine_sim.py`) proves independent pending, head
and fence progress while documenting that execution still serializes on the
shared `DrawEngine`/raster/ROP path. In that run (`cycles=17871` total) the evidence shows
`both_pending=13251`, `switches=10`, `gfx_retired=6`, `cmp_retired=6` with
real triangle DRAW and vecadd completion in both submission orders.

### 3.11 Kernel command-interface ring evidence window (`0x1710..0x173f`, A1c)

Firmware-owned, host read-only mirrors of the A1c control ring (configured
through MCU mailbox service opcodes `0x70..0x73` over the A2 queue table).
They reset with MCU reset, are not part of `PERF_CTL.clear`, and sit in the
free tail after the CP queue-engine window.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1710` | `KCMD_STATE` | RO | bit0 configured, bit1 pending (`head != tail`), bit2 fault latched, `[7:4]` active-engine mask (bit0 shared, bit1 graphics, bit2 compute), `[15:8]` active queue mask |
| `0x1714` | `KCMD_HEAD` | RO | control ring consumer byte offset |
| `0x1718` | `KCMD_TAIL` | RO | host-committed control ring producer tail |
| `0x171c` | `KCMD_DOORBELLS` | RO | accepted control-ring doorbells |
| `0x1720` | `KCMD_CMDS` | RO | control records processed |
| `0x1724` | `KCMD_FAULTS` | RO | control-record faults latched |
| `0x1728` | `KCMD_LAST_FAULT` | RO | `[7:0]` last fault code, `[15:8]` last processed opcode, `[23:16]` last processed queue id |
| `0x172c` | `KCMD_FAULT_OFF` | RO | ring offset of the last faulted control record |
| `0x1730` | `KCMD_ENGINE_ACTIVE` | RO | active queue mask per engine: `[7:0]` shared, `[15:8]` graphics, `[23:16]` compute |
| `0x1734` | `KCMD_RING_BASE` | RO | configured control ring base low 32 bits |
| `0x1738` | `KCMD_RING_SIZE` | RO | configured control ring size in bytes |
| `0x173c` | `KCMD_LAST_QID` | RO | `[7:0]` last processed queue id, `[15:8]` last processed opcode |

### 3.12 A2b time-slice quantum and host doorbell window (`0x1760..0x178f`)

Firmware-owned time-slice quantum/evidence mirrors and the host/user-mode
doorbell register sit in the free tail between `CP_CTX_ENGINE` (`0x1740`)
and the primitive-assembler window (`0x2000`). The mirrors are written by the
firmware through MCU MMIO `0x4194..0x41b8`; `DOORBELL_PENDING` is the
RTL-latched pending bitmask and `DOORBELL_RING` is the host write trigger.
None of these registers are part of `PERF_CTL.clear`; firmware counters/mirrors
clear with MCU reset and with the scheduler `SCHED_MODE` clear-stats bit.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1760` | `A2B_SCHED_QUANTUM` | RO | configured quantum in MCU clock cycles (`0` = time-slicing off) |
| `0x1764` | `A2B_SCHED_SLICES` | RO | time-slice dispatch/resume events started under a nonzero quantum |
| `0x1768` | `A2B_SCHED_QUANTUM_EXPIRIES` | RO | quantum expiry decisions with an equal-priority same-class peer ready |
| `0x176c` | `A2B_SCHED_SLICE_CYCLES` | RO | measured MCU cycles from slice start to the last expiry/priority-preempt decision |
| `0x1770` | `A2B_SCHED_MAX_SLICE_CYCLES` | RO | worst observed slice length |
| `0x1774` | `A2B_SCHED_PREEMPT_DEFERRED` | RO | command-boundary fallback pauses (DRAW/unsupported commands) |
| `0x1778` | `A2B_DOORBELL_ACCEPTED` | RO | host doorbell requests accepted and armed to READY |
| `0x177c` | `A2B_DOORBELL_INVALID` | RO | well-formed doorbells rejected by queue validation |
| `0x1780` | `A2B_DOORBELL_FAULTS` | RO | malformed doorbell requests (empty queue mask / reserved bits) |
| `0x1784` | `A2B_DOORBELL_LAST` | RO | `[3:0]` queue id (8 = malformed slot), `[7:4]` reason, `[15:8]` owner, `[17:16]` engine |
| `0x1788` | `A2B_DOORBELL_PENDING` | RO | RTL-latched pending mask: bits `0..7` queues, bit `8` malformed request |
| `0x178c` | `A2B_DOORBELL_RING` | W | ring doorbell(s): `[7:0]` queue bitmask, `[9:8]` engine class (0/1/2), `[23:16]` owner token; reserved bits fault |

`A2B_DOORBELL_LAST[7:4]` reasons are `0` accepted, `1` malformed bits/fault,
`2` empty/unmapped queue, `3` queue not in CONFIGURED state, `4` disabled,
`5` owner-token mismatch and `6` engine-class mismatch/invalid class. The
firmware services pending bits from its scheduler loop (and wakes from the
functional idle state), selects each queue's latched owner/engine through the
MCU-internal doorbell registers and acknowledges the bit after service.
Host-visible evidence for time-slicing uses the firmware's `CYCLE_COUNT`
at MCU MMIO `0x4180` for elapsed cycle accounting; the quantum itself is
configured by mailbox `MCU_CMD_SCHED_QUANTUM` (`0x48`). The existing direct
mailbox doorbell (`0x41`) and kernel command-interface ring (`0x71` /
`0x4` record) remain unchanged and share the same queue table and
`SCHED_SUBMITS` counter. The simulator script supports `MB <op> <arg>`
(mailbox command) and `DB <queue-mask> <engine> <owner>` (host doorbell MMIO
write); `tests/run_a2b_sched_sim.py` uses both to drive and verify time-slicing.

### 3.13 A2c firmware packet-producer and boot/rollback window (`0x17a0..0x184f`)

Firmware-owned packet-producer evidence mirrors and persistent boot/update
metadata sit in the free tail after the A2b window and before the assembler
window at `0x2000`; they are not part of `PERF_CTL.clear`. Packet counters
are cleared by firmware boot init and by `SCHED_MODE` clear-stats; boot
slot/rollback metadata
is modeled in RTL registers that survive `MCU_CTL.reset` (firmware reboot)
and initialize only on block/chip reset (factory slot A active/valid/boot_ok,
version `0x74`, rollback floor `0x74`). They are functional evidence, not
latency or secure-boot performance claims.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x17a0` | `A2C_PKT_JOBS` | RO | accepted firmware packet jobs |
| `0x17a4` | `A2C_PKT_BUILT` | RO | packet headers+payloads built by firmware |
| `0x17a8` | `A2C_PKT_DWORDS` | RO | header+payload dwords written by firmware |
| `0x17ac` | `A2C_PKT_LAST` | RO | `[7:0]` kind, `[15:8]` queue id, `[23:16]` error code |
| `0x17b0` | `A2C_PKT_TAIL` | RO | last job committed packet-stream tail bytes |
| `0x17b4` | `A2C_PKT_HEAD` | RO | last observed CP head bytes at a scheduled queue completion |
| `0x17b8` | `A2C_PKT_BASE` | RO | last job ring base low 32 bits |
| `0x17bc` | `A2C_PKT_BYTES` | RO | last job packet-stream byte length |
| `0x17c0` | `A2C_PKT_FENCE` | RO | last job fence sequence low 32 bits |
| `0x17c4..0x17f0` | `A2C_BOOT_SLOT0_*` | RO | slot A flags/version/length/address (0x17c4..0x17d0) and SHA-256 digest words 0..7 (`0x17d4..0x17f0`) |
| `0x17f4..0x1820` | `A2C_BOOT_SLOT1_*` | RO | slot B flags/version/length/address and SHA-256 digest words 0..7 |
| `0x1824` | `A2C_BOOT_ROLLBACK_CTR` | RO | monotonic anti-rollback version floor (highest booted slot version) |
| `0x1828` | `A2C_BOOT_ROLLBACK_COUNT` | RO | rollback events (failed-boot + explicit) |
| `0x182c` | `A2C_BOOT_UPDATE_ACCEPTED` | RO | accepted/staged updates |
| `0x1830` | `A2C_BOOT_UPDATE_REJECTED` | RO | rejected update checks |
| `0x1834` | `A2C_BOOT_DOWNGRADE_REJECTED` | RO | version <= floor rejections |
| `0x1838` | `A2C_BOOT_LAST_STATUS` | RO | `[7:0]` last update/boot status code |
| `0x183c` | `A2C_BOOT_LAST_VERSION` | RO | version of the last update/boot event |
| `0x1840` | `A2C_BOOT_LAST_FAULT` | RO | `[7:0]` code, `[15:8]` slot, `[23:16]` source (0 check, 1 boot, 2 rollback) |
| `0x1844` | `A2C_BOOT_COUNT` | RO | firmware boot entries observed |

Slot flags are bit0 valid, bit1 active, bit2 pending and bit3 boot_ok;
`tests/test_host_regs.py` checks the window is disjoint from all earlier
blocks and that `sim/main.cpp` mirrors the offsets. Firmware packet job,
update-status and rollback semantics are in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §4.7/§4.12/§4.13.

### 3.14 A2d queue-persistence and completion-queue window (`0x1900..0x197f`)

This 32-register window sits after A2c and before the assembler window at
`0x2000`; it is not part of `PERF_CTL.clear`. Persisted slot registers and the
global scheduler enabled/quantum registers survive `MCU_CTL.reset`; completion
config/tail/count/fault and restore evidence are firmware-owned mirrors reset
with the firmware control plane. The window exposes a host slot selector
(`A2D_QDESC_SEL`) for exact persisted-descriptor readback, a host W1P wipe
(`A2D_PERSIST_CTL.bit0`), persistent validity/wipe-count/global-state fields,
per-boot restore counters and last restore fault (`A2D_PERSIST_*`), and the
completion ring configuration, tail/count/sequence, fault latch, last fault
code/source and last record word-1 (`A2D_CQ_*`). Completion records themselves
are little-endian 32-byte entries in device memory written by firmware through
the MCU aperture (optional 64-byte entry stride zero-pads words 8..15), not
host-window counters; the directed test dumps device memory to verify exact
record contents in completion/fault/preempt/reset order. Exact field
encodings, status/flags/payload values, validation error codes and restore
semantics are in [`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1f/§4.14 and
[`cp-abi.md`](cp-abi.md) §9.10. The directed A2d script records 259,629 RTL
cycles (850.01 s direct on the A2e firmware build; one added HWCQ status read
per record) covering seven completion records (six 32-byte phase-1 records for
completion/reset/completion/fault/preempt/resumed-completion and one 64-byte
post-reset record) plus restore/wipe/in-flight-fault evidence.

### 3.15 A2e hardware completion-queue writer window (`0x1a00..0x1a7f`)

This 32-register window sits in the free tail between A2d (`0x197f`) and the
extended L2 slice window (`0x1b00..0x1cff`); it is not part of
`PERF_CTL.clear`. It configures and observes the bounded `GpuMcu` hardware
record writer/DMA path. Host-visible staging/active config (`CFG_*`/active
`BASE_LO/HI`, `SIZE`, `ENTRY_SIZE`), `CTL` enable, `CMD` apply/wipe/reset,
status (`configured`/`enabled`/`busy`/`fault`/`event_done`/`irq_any`/
`irq_line`), ring progress (`TAIL`, `COUNT`, `SEQ`, `LAST_RECORD`), precise
fault evidence (`FAULTS`, `LAST_FAULT` code/source/field,
`FAULT_ADDR_LO/HI`, `FAULT_DATA`), sticky interrupt status/mask/clear, and
DMA/commit diagnostics (`WRITES`, `LAST_CYCLES`, `COMMITS`, `CFG_COUNT`,
`ABORTS`) follow [`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1g/§4.15. The engine
writes the same little-endian 32/64-byte records as A2d (64-byte entries
zero-pad words 8..15) through the existing MCU aperture master and device
IOMMU, one dword per aperture transaction, and raises completion/fault IRQ
status plus the top-level host `io.irq` line when masked (`HWCQ_STATUS.bit7`
reports that line); raw pending is also `MCU_IRQ_STATUS` bit5. Firmware
scheduler events are staged through the MCU mirror block at
`0x5000..0x50ff` when `STATUS.enabled` is set; otherwise the legacy A2d
firmware-written path is unchanged. The base A2e contract is one outstanding
event at a time, no scatter/gather, no multiple rings and no MSI; aborts can
leave partial record bytes but never advance tail/count/sequence/IRQ. The
directed script `tests/run_a2e_hwcq_sim.py` verifies config fault evidence,
exact 32/64-byte records, IRQ status/line, wipe/reconfig/abort and warm-reset
clearing with 207,187 RTL cycles (677.52 s direct), five config faults, 89 DMA
dword writes and one busy-wipe abort; full evidence is recorded in
[`06-verification.md`](06-verification.md).

### 3.15b A2g event-queue and interrupt-coalescing window (`0x1a80..0x1aff`)

This 32-register window sits directly after HWCQ (`0x1a7f`) and before the
extended L2 slice window (`0x1b00..0x1cff`), disjoint from every other host
window (checked by `tests/test_host_regs.py`). It exposes the bounded 8-entry
pending-event FIFO (plus one active DMA record) and completion-IRQ coalescing
extension to the A2e writer: coalescing control/threshold/timer/persist
(`EVQ_CTL`, `EVQ_THRESHOLD`, `EVQ_TIMER`, `EVQ_PERSIST_CTL`), queue/DMA/IRQ
status (`EVQ_STATUS`, `EVQ_QUEUE_COUNT`, `EVQ_QUEUE_DEPTH`), cumulative
enqueue/discard/full-reject/high-water/event/raise/threshold/timer/latency
counters (`EVQ_ENQUEUED`..`EVQ_IRQ_LAST_CYCLES`), W1C alias `EVQ_IRQ_CLEAR`,
and shared event staging/submit registers (`EVQ_EV_*`) that drive the same
validation/FIFO path as the firmware mirror. The exact order/atomic-commit,
full-rejection code 7, firmware backpressure, W1C/mask, abort/wipe/disable/
reset metadata, threshold/timer coalescing (fault IRQ immediate) and opt-in
warm-reset config persistence contract is in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1h/§4.16. The directed script
`tests/run_a2g_evq_sim.py` covers FIFO order/fill/full/backpressure, firmware
kernel-ring reset burst and full-queue backpressure, coalescing/W1C/mask,
abort/wipe/disable/reset metadata, persist on/off behavior and legacy A2d
fallback; measured evidence is in [`06-verification.md`](06-verification.md).

### 3.15a A2f mid-workgroup checkpoint window (`0x1f80..0x1fff`)

This 32-register window sits in the free tail after the shared-L1T
per-requester window (`0x1f40..0x1f7f`) and before the assembler window at
`0x2000`; it is disjoint from every other host window (and from A2g EVQ at
`0x1a80..0x1aff`) and is not cleared by `PERF_CTL.clear`. It configures the
opt-in per-context mid-workgroup checkpoint profile and exposes evidence from
the CU spill/restore path. `A2F_CTL.bit0` is the global profile enable; each
context has a spill base/size and per-context enable through `A2F_CTX_SEL`,
`A2F_SPILL_BASE_LO/HI`, `A2F_SPILL_SIZE` and `A2F_CTX_CTL`. The profile is
off after reset, so default runs issue no spill traffic and preserve all cycle
contracts. `A2F_STATUS` reports enabled/busy/valid-last/fault-latched;
`A2F_FAULT` reports the last rejection/fault code and context; metadata rows
carry the last checkpoint WG/PC/active mask/warp count, state/LDS word counts,
spill bytes/cycles, sequence number, spill base, and last restore WG/PC.
Counters `A2F_CHECKPOINTS`, `A2F_RESTORES`, `A2F_REJECTS`, `A2F_FAULTS`,
`A2F_BYTES_SPILLED` and `A2F_BYTES_RESTORED` are cumulative since reset or
`A2F_CTL.bit1` clear. Spill bytes equal the padded fixed state region
(`13,120` B on the default 1-CU/2-warp build) plus 64-byte-padded touched-LDS
bytes; `A2F_LAST_SMEM_WORDS` is the LDS high-water word count. Exact layout,
rejection code meanings and the memory side-effect contract are in
[`cp-abi.md`](cp-abi.md) §9.6.1; the full-RTL directed/repeated/random evidence
is in [`06-verification.md`](06-verification.md) and
`tests/run_preempt_ckpt_sim.py`.

### 3.16 A5b/A5c bounded COPY/FILL evidence window (`0x1e00..0x1e73`)

This 29-register window sits in the free tail after L2 QoS (`0x1d28`) and
before the assembler window at `0x2000`; it is disjoint from the L2 extended
slice (`0x1b00..0x1cff`), QoS, HWCQ, EVQ, A2d and all earlier CP/L2/MCU/L1 blocks
(checked by `tests/test_host_regs.py`). It exposes the bounded synchronous
COPY/FILL engine integrated into the CP (`CopyEngine.scala`, docs/cp-abi.md
§5.1/§9.11), including byte-granular/memmove and scatter-gather list
evidence. All rows are read-only and reset only with the block reset (not
by `PERF_CTL.clear` or per-context reset):

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1e00` | `COPY_STATUS` | RO | bit0 busy, bit1 last done, bit2 last fault, `[7:4]` last ctx, `[15:8]` last opcode, `[23:16]` most recent fault code, `[25:24]` most recent fault access |
| `0x1e04` | `COPY_CMDS` | RO | started COPY/FILL commands (passed descriptor/argument validation; zero-length included) |
| `0x1e08` | `COPY_BYTES_COPIED` | RO | cumulative COPY bytes completed |
| `0x1e0c` | `COPY_BYTES_FILLED` | RO | cumulative FILL bytes completed |
| `0x1e10` | `COPY_LINE_READS` | RO | cumulative COPY source line reads |
| `0x1e14` | `COPY_LINE_WRITES` | RO | cumulative destination line writes |
| `0x1e18` | `COPY_FAULTS` | RO | cumulative COPY/FILL faults (framing/argument/overlap/CP-VM/timeouts) |
| `0x1e1c` | `COPY_LAST_OP_CTX` | RO | `[7:0]` last opcode, `[11:8]` last ctx, `[12]` last FILL |
| `0x1e20` | `COPY_LAST_SIZE` | RO | last started length bytes |
| `0x1e24`/`0x1e28` | `COPY_LAST_SRC_LO/HI` | RO | last started source address |
| `0x1e2c`/`0x1e30` | `COPY_LAST_DST_LO/HI` | RO | last started destination address |
| `0x1e34` | `COPY_LAST_PATTERN` | RO | last started FILL pattern |
| `0x1e38` | `COPY_LAST_MODE` | RO | last started descriptor mode bits (bit0 FILL byte mode, bit1 list, bit2 strict overlap) |
| `0x1e3c` | `COPY_LAST_FAULT` | RO | `[7:0]` most recent fault code, `[15:8]` opcode, `[19:16]` ctx, `[21:20]` access |
| `0x1e40`/`0x1e44` | `COPY_LAST_FAULT_ADDR_LO/HI` | RO | most recent fault evidence address |
| `0x1e48` | `COPY_LAST_CYCLES` | RO | last started command cycles |
| `0x1e4c` | `COPY_LAST_BYTES` | RO | last started command bytes completed |
| `0x1e50`/`0x1e54` | `COPY_LAST_LINES_READ/WRITTEN` | RO | last started command line counters |
| `0x1e58` | `COPY_LIST_CMDS` | RO | list-mode COPY/FILL commands started |
| `0x1e5c` | `COPY_LIST_ENTRIES` | RO | cumulative completed list entries |
| `0x1e60` | `COPY_LIST_LAST_COUNT` | RO | declared entry count of the most recent list attempt |
| `0x1e64` | `COPY_LIST_LAST_HEAD` | RO | completed entries of the last started list |
| `0x1e68` | `COPY_LIST_LAST_TAIL` | RO | validated entries of the most recent list attempt |
| `0x1e6c` | `COPY_LIST_LAST_STATUS` | RO | `[7:0]` state (0 none,1 validating,2 active,3 done,4 validation fault,5 execution fault), `[15:8]` current/fault entry index, `[23:16]` fault code, `[31:24]` zero |
| `0x1e70` | `COPY_LIST_LAST_BYTES` | RO | bytes completed by the last started list command |

Counters are 32-bit free-running diagnostics, not timing-contract inputs.
Directed evidence lives in the CP bench (`tests/cp/run_copy.sh`), full-RTL
`tests/run_copy_sim.py` (CTest `copy_ring_rtl`), `tests/run_copy_sg_sim.py`
(CTest `copy_sg_rtl`), firmware producer `tests/run_copy_fw_sim.py` (CTest
`copy_fw_rtl`) and Python model `tests/test_copy_engine.py`; exact measured
cycles are recorded in [`06-verification.md`](06-verification.md).

### 3.17 G4.2f L2 cache-policy hints and ECC scrub-on-read window (`0x1980..0x19af`)

This 24-register window sits directly after A2d (`0x1980`) and before the A2e
completion-queue window (`0x1a00`), disjoint from every earlier L2/CP/MCU/L1
window (checked by `tests/test_host_regs.py`). `L2_POLICY_CTL` (`0x1980`,
RW) bits `[1:0]` select the bounded global policy: `0` default (unchanged
write-back/allocate-on-read), `1` streaming/evict-first, `2`
no-allocate/write-through; bit2 is W1P clear sticky fault; value `3`, reserved
bits and any bit above bit2 are rejected loudly without changing the applied
policy and latch `L2_POLICY_STATUS.bit2`, increment `L2_POLICY_FAULTS` and
record the raw word in `L2_POLICY_LAST`. `L2_POLICY_BYPASS_FILLS` and
`L2_POLICY_EVICT_FIRST` are per-slice summed counters (`PERF_CTL.clear`
clears them). `L2_SCRUB_CTL` (`0x1998`) bit0 enables scrub-on-read (reset 1),
bit1 clears sticky scrub fault (W1P), bit2 arms a fault on the next scrub;
reserved bits are rejected into the scrub-fault evidence. `L2_SCRUB_STATUS`
reports bit0 enable, bit1 any queued/in-flight scrub (across slices), bit2
sticky scrub or rejected-control fault. Counters `L2_SCRUB_SCHEDULED`
(queued), `L2_SCRUB_COMPLETED` (successful), `L2_SCRUB_ARRAY_REPAIRS`
(corrected raw codeword repairs) and `L2_SCRUB_FAULTS` (rejected controls +
injected scrub failures) make completion/timeout/ack evidence observable; the
normal bounded flush/fence/coherence drains wait for all scrub writebacks. A
corrected read returns data and schedules one full-line scrub writeback;
double-bit errors still drop the line and schedule no scrub. The external
memory ABI has no write-error return, so a missing scrub completion holds the
bounded busy state/drains like any external write; the injected scrub-fault
path defines the sticky-fault/loud-report behavior. See
[docs/03-memory-model.md](03-memory-model.md) §3 and the G4.2f evidence row in
[docs/06-verification.md](06-verification.md).

### 3.18 G6.6q opt-in shared L1T texture-cache window (`0x1e80..0x1ed7`, `0x1f40..0x1f7f`)

These two windows are present when the build has
`AuroraConfig.sharedL1t` (`AURORA_SHARED_L1T=1`); reads return zero otherwise.
They occupy the free gap between the COPY/FILL window (`0x1e74`) and graphics
VM (`0x1f00`), and the free tail after graphics VM (`0x1f38`) and below the
assembler window (`0x2000`), checked disjoint by `tests/test_host_regs.py`.
The aggregate block `0x1e80..0x1ed7` exposes `L1T_SHARED_CTL` (`0x1e80`: W1P
bit0 global invalidate; RO bit0 enabled, bits `[7:4]` requester count),
`L1T_SHARED_CAPACITY` (bytes), `L1T_SHARED_SETS`, `L1T_SHARED_WAYS`,
`L1T_SHARED_MSHRS`, `L1T_SHARED_REQS`, `L1T_SHARED_HITS`,
`L1T_SHARED_MISSES`, `L1T_SHARED_MERGES`, `L1T_SHARED_MSHR_FULL` (stalled
cycles), `L1T_SHARED_FILLS`, `L1T_SHARED_EVICTIONS`, `L1T_SHARED_MEM_REQS`,
`L1T_SHARED_MEM_BYTES`, `L1T_SHARED_INVALIDATIONS` (global invalidate
events), `L1T_SHARED_LINE_INVALIDATIONS` (host/device line events),
`L1T_SHARED_HOST_INVALIDATIONS`, `L1T_SHARED_WRITE_INVALIDATIONS`,
`L1T_SHARED_INVALIDATED_LINES`, `L1T_SHARED_HIT_UNDER_MISS`,
`L1T_SHARED_ARB_STALL_CYCLES` (blocked behind fill delivery/invalidate) and
`L1T_SHARED_RESP_STALL_CYCLES` (requester response-FIFO backpressure). The
per-requester block `0x1f40..0x1f7f` holds four words (`reqs`, `hits`,
`misses`, `merges`) per requester port 0..3 at stride `0x10`; unused ports
read zero. `PERF_CTL.clear` clears the counters (geometry constants remain).
The per-CU `PERF_CU_TMU_*` rows still report that CU port's request/hit/miss
counts in shared mode.

### 3.18a G6.6s opt-in four-slice texture requester window (`0x2160..0x21bf`)

This 24-word window occupies the reserved free range above the pending ATS
window (`0x2100..0x215f`) and is disjoint from every earlier window (checked by
`tests/test_host_regs.py`); reads return zero unless
`AuroraConfig.tmuSlices > 1` (`AURORA_TMU_SLICES=2|4` or `AURORA_TMU4=1`).
Header words: `TMU_SLICE_CTL` (`0x2160`: RO bit0 enabled, `[7:4]` slices per
CU, `[15:12]` CU count), `TMU_SLICE_SLICES` (`0x2164`), `TMU_SLICE_CUS`
(`0x2168`), `TMU_SLICE_REQS` (`0x216c`), `TMU_SLICE_RESPS` (`0x2170`),
`TMU_SLICE_TEXELS` (`0x2174`), `TMU_SLICE_FAULTS` (`0x2178`) and
`TMU_SLICE_STALLS` (`0x217c`, sum of request-buffer stalls, issue waits
behind the single shared sampler and response backpressure cycles).  Four
per-slice slots at `0x2180 + slice*0x10` hold `reqs`, `resps`, `texels` and
`faults` for slice ids 0..3 aggregated across CUs (unused slice ids read
zero).  `PERF_CTL.clear` clears the counters; the geometry/CTL fields remain.



### 3.18b G6.6q.3 opt-in shared L0 texture-cache window (`0x2600..0x265f`)

This 24-word window occupies the assigned free reservation `0x2600..0x265f`
and is disjoint from `TMU_SLICE_*` (`0x2160..0x21bf`), `L1T_SHARED_*`,
`L2X_*`, `SCALAR_*`, `A2H_*` and every other host aperture (checked by
`tests/test_host_regs.py`). Reads return zero unless the build has
`AuroraConfig.sharedL0t` (`AURORA_SHARED_L0T=1`, which implies
`AURORA_SHARED_L1T=1`). `L0T_SHARED_CTL` (`0x2600`) is W1P bit0: invalidate
L0 lines only (the downstream shared L1T retains its resident lines and
serves the refills as hits; an in-flight downstream L1T lookup is drained and
discarded without install and counted in `L0T_SHARED_FILL_POISONED`); it
reads back RO bit0 enabled and bits `[7:4]`
the number of CU requester ports. `L0T_SHARED_CAPACITY` (`0x2604`, bytes),
`L0T_SHARED_SETS` (`0x2608`), `L0T_SHARED_WAYS` (`0x260c`) and
`L0T_SHARED_MSHRS` (`0x2610`) are geometry constants.

The remaining words expose aggregate evidence: `L0T_SHARED_REQS` (`0x2614`),
`L0T_SHARED_HITS` (`0x2618`), `L0T_SHARED_MISSES` (`0x261c`),
`L0T_SHARED_MERGES` (`0x2620`), `L0T_SHARED_MSHR_FULL` (`0x2624`, stalled
cycles), `L0T_SHARED_FILLS` (`0x2628`), `L0T_SHARED_EVICTIONS` (`0x262c`),
`L0T_SHARED_L1_REQS` (`0x2630`, downstream shared-L1T lookups),
`L0T_SHARED_L1_BYTES` (`0x2634`, 64 B per downstream lookup),
`L0T_SHARED_INVALIDATIONS` (`0x2638`, global invalidate events),
`L0T_SHARED_LINE_INVALIDATIONS` (`0x263c`, host/device line events),
`L0T_SHARED_HOST_INVALIDATIONS` (`0x2640`),
`L0T_SHARED_WRITE_INVALIDATIONS` (`0x2644`),
`L0T_SHARED_INVALIDATED_LINES` (`0x2648`, resident lines and MSHRs dropped),
`L0T_SHARED_FILL_POISONED` (`0x264c`, in-flight fills not installed after a
line invalidate), `L0T_SHARED_HIT_UNDER_MISS` (`0x2650`),
`L0T_SHARED_RESP_STALL_CYCLES` (`0x2654`, upstream request blocked by the
per-port 8-entry response FIFO/outstanding cap),
`L0T_SHARED_L1_STALL_CYCLES` (`0x2658`, pending miss queued behind the
in-flight/fill-delivery slot or downstream L1T request backpressure) and
`L0T_SHARED_ARB_STALL_CYCLES` (`0x265c`, request blocked behind fill
return/delivery or invalidation). `PERF_CTL.clear` clears the counters
(geometry/CTL fields remain). The per-CU `PERF_CU_TMU_*` rows report the CU's
top-of-hierarchy L0 port activity when L0 is enabled, while `L1T_SHARED_*`
reports the shared L1T downstream of L0. With L0 enabled, `TMU_CTL`,
`L2_CTL` invalidate and `L1T_SHARED_CTL` globally invalidate both levels; host
coherent writes and snooped device writes line-invalidate both levels.

### 3.18c G6.6q.4a opt-in shared L0 instruction-cache window (`0x2840..0x289f`)

This 24-word window occupies the assigned free reservation `0x2840..0x289f`
between `DMAQ_*` ending at `0x2840` and `MEMHINT_*` starting at `0x28a0`,
and is disjoint from every other host aperture (checked by
`tests/test_host_regs.py`). Reads return zero unless the build has
`AuroraConfig.sharedL0i` (`AURORA_SHARED_L0I=1`). `L0I_SHARED_CTL` (`0x2840`)
is W1P bit0: L0-only invalidate (drops resident lines and drains/discards any
in-flight downstream lookup without install); bit1: global invalidate (drops
all resident lines/MSHRs/queues and drains/discards any in-flight downstream
lookup without install or leak); and in the G6.6q.4c hierarchy profile
(`sharedL0iHier`/`AURORA_SHARED_L0I_HIER=1`) bit2: L1I-only invalidate (flushes
every private L1I while preserving shared L0I lines; ignored in the flat
profile). It reads back RO bit0 enabled, bits `[7:4]` the number of CU
requester ports, and bit8 hierarchy-enabled. `L0I_SHARED_CAPACITY` (`0x2844`,
bytes), `L0I_SHARED_SETS` (`0x2848`), `L0I_SHARED_WAYS` (`0x284c`) and
`L0I_SHARED_MSHRS` (`0x2850`) are geometry constants.

The remaining words expose aggregate evidence: `L0I_SHARED_REQS` (`0x2854`),
`L0I_SHARED_HITS` (`0x2858`), `L0I_SHARED_MISSES` (`0x285c`),
`L0I_SHARED_MERGES` (`0x2860`), `L0I_SHARED_MSHR_FULL` (`0x2864`, stalled
cycles), `L0I_SHARED_FILLS` (`0x2868`), `L0I_SHARED_EVICTIONS` (`0x286c`),
`L0I_SHARED_DOWN_REQS` (`0x2870`, downstream line lookups),
`L0I_SHARED_DOWN_BYTES` (`0x2874`, 64 B per downstream lookup),
`L0I_SHARED_INVALIDATIONS` (`0x2878`, global/L0-only invalidate events),
`L0I_SHARED_LINE_INVALIDATIONS` (`0x287c`, host/device line events),
`L0I_SHARED_HOST_INVALIDATIONS` (`0x2880`),
`L0I_SHARED_WRITE_INVALIDATIONS` (`0x2884`),
`L0I_SHARED_INVALIDATED_LINES` (`0x2888`, resident lines and MSHRs dropped),
`L0I_SHARED_FILL_POISONED` (`0x288c`, in-flight fills not installed after a
line/local/global invalidate), `L0I_SHARED_HIT_UNDER_MISS` (`0x2890`),
`L0I_SHARED_RESP_STALL_CYCLES` (`0x2894`, upstream request blocked by the
per-port 8-entry response FIFO/outstanding cap),
`L0I_SHARED_DOWN_STALL_CYCLES` (`0x2898`, pending miss queued behind the
in-flight/fill-delivery slot or downstream request backpressure) and
`L0I_SHARED_ARB_STALL_CYCLES` (`0x289c`, request blocked behind fill
return/delivery or invalidation). `PERF_CTL.clear` clears the counters
(geometry/CTL fields remain). In the opt-in profile `L2_CTL` invalidate and
host coherent writes / snooped device writes also invalidate the L0I service;
in the flat profile the per-CU `L1I_V2_*` window reports the CU's L0I
requester-port counters and geometry, while in the G6.6q.4c hierarchy profile
it reports that CU's private coherent L1I counters/geometry and
`L0I_SHARED_*` reports the shared L0I fill level.

### 3.18d G6.9g physical 4-TMU arbitration/contention window (`0x2a40..0x2a7f`)

This 16-word read-only window occupies the free reservation `0x2a40..0x2a7f`
(`END=0x2a80`) between `ROP_FULL_*` (`0x2a00..0x2a3c`) and `VAIOMMU_*`
(`0x2a80..0x2abc`), and is disjoint from every other host aperture (checked by
`tests/test_host_regs.py`). Reads return zero unless the build has
`AuroraConfig.physicalTmus > 1`; writes are ignored. `TMU_ARB_CTL` (`0x2a40`)
reads `[0]` enabled, `[7:4]` physical TMUs per CU and `[15:12]` CU count.
`TMU_ARB_GRANT_CYCLES` (`0x2a44`) sums cycles with at least one accepted
TMU line-read/lookup request; `TMU_ARB_CONTENTION_CYCLES` (`0x2a48`) counts
cycles with two or more TMUs requesting; `TMU_ARB_STARVATION_CYCLES` (`0x2a4c`)
counts cycles with contention and any waiting TMU age >= 31; and
`TMU_ARB_MAX_WAIT_AGE` (`0x2a50`) is the max observed consecutive wait cycles.
The four words at `TMU_ARB_GRANTS_BASE` (`0x2a54`, stride 4) expose per-TMU
accepted grants and `TMU_ARB_WAITS_BASE` (`0x2a64`, stride 4) expose per-TMU
wait cycles; the stable words `0x2a74..0x2a7c` read zero. In the private-cache
profile the observed handshake is the four private caches contending for the
single downstream memory port; in the combined shared-L0/L1T profile it is
the four tagged physical-TMU requester ports into the shared cache service.
`PERF_CTL.clear` clears all counters; geometry/CTL stays. Default builds,
opt-in profiles without physical TMUs and all non-physical builds read zero.

### 3.19 G6.5j opt-in wide ROP profile window (`0x1ed8..0x1efc`, `0x20e0..0x20fc`)

The ten-register pair window occupies the free tail after the G3.5d `SECTOR_*`
block and before the COPY/FILL window at `0x1e00` (disjointness checked by
`tests/test_host_regs.py`). `ROP_WIDE_CFG` reads `{max_frags_per_pair=2,
version=1, max_lanes=2|1, build_supported}`; `ROP_WIDE_CTL` bits `[1:0]` select
the job profile (`0` serial default, `1` wide profile; `2/3` fault 3, and
mode 1 faults 3 on a build with `AuroraConfig.ropWide=false`). The remaining
eight counters are per-job ROP evidence, reset at each `ROP_START` and zero
for mode 0: `ROP_WIDE_JOBS` (job ran with wide mode enabled),
`ROP_WIDE_FAST_JOBS` (at least one dual-lane pair completed),
`ROP_WIDE_PAIRS`, `ROP_WIDE_FAST_FRAGS`,
`ROP_WIDE_FALLBACK_FRAGS` (fragments completed by the serialized path while
wide mode was enabled, including odd tails and ineligible MSAA/early-Z/
resolve/clear/MRT jobs), `ROP_WIDE_HAZARD_PAIRS` (pairs sharing a pixel or an
active attachment line), `ROP_WIDE_COLLISIONS` (same-pixel pairs) and
`ROP_WIDE_COLOR_SKIPS` (zero-write-mask colour RMWs skipped on either path).

The continuation adds the disjoint eight-register quad window at
`0x20e0..0x20fc` (after `RF_END` at `0x20d8`): `ROP_WIDE2_CFG` reads
`{max_frags_per_group=4, version=1, max_lanes=4|1, quad_supported}`,
`ROP_WIDE2_CTL` bits `[1:0]` select the group path (`0` legacy 2-lane pair,
`1` 4-lane quad; `2/3` fault 3 while `ROP_WIDE_CTL` mode 1 is selected), and
the six per-job quad counters are
`ROP_WIDE2_FAST_JOBS` (at least one quad completed), `ROP_WIDE2_QUADS`,
`ROP_WIDE2_FAST_FRAGS` (`4*quads`), `ROP_WIDE2_FALLBACK_FRAGS` (fragments
completed by the serial path in quad group mode, including 1–3 tails and
ineligible jobs), `ROP_WIDE2_HAZARD_QUADS` (quads with any shared pixel or
active attachment line among lanes) and `ROP_WIDE2_COLLISIONS` (quads with at
least one same-pixel lane pair). Legacy pair counters remain pair-only;
`ROP_WIDE_COLOR_SKIPS` counts skips on both paths.
The opt-in build (`AURORA_ROP_WIDE=1 scripts/build_sim.sh`) uses separate
`build/rtl-rop-wide*`/`build/rtl-blocks-rop-wide*`/`build/obj_dir_rop_wide*`
directories; default builds keep `ROP_WIDE_CFG.bit0=0`, all counters zero and
the serial cycle contracts byte-for-byte. Standalone opt-in measurements on
the module bench are 1.06x (independent lines 201->190 cycles), 1.46x
(same-line 201->138), 1.18x (same-pixel collision 123->104), 1.44x/1.45x
(D24S8 101->70 / D32 125->86), 1.23x (all four colour formats 69->56), 1.34x
(odd tail 126->94), 1.20x (query 77->64), 1.28x (bounds/bias 73->57) and 1.13x
(MSAA zero-mask skip 51->45); fallback clear/early-Z/resolve cycles are
unchanged (81/65/1,025), and a sparse mixed lane-pass case is 65 vs 59 cycles.
The continuation quad path (`ROP_WIDE2_CTL` group 1) measures 1.07x
(independent 8 fragments 201->188), 1.73x (same-line 201->116), 1.37x
(same-pixel collisions 159->116), 1.71x (mixed same-line/same-pixel hazard
101->59), 1.71x/1.92x (D24S8 101->59 / D32 125->65 stencil), 1.47x (all four
colour formats 87->59), 1.52x/1.32x (5/7-fragment tails 126->83 / 176->133),
1.26x (query 77->61) and 1.24x (bounds/bias and mixed pass/fail same-line/
same-pixel 73->59) with unchanged fallback cycles for clear/early-Z/MSAA-
resolve and all 83/83 standalone jobs byte-exact.
The full-system opt-in simulator row remains skip-77 until that separate build
is produced; see [docs/06-verification.md](06-verification.md) §9 and
[docs/vulkan-rtl-backend.md](vulkan-rtl-backend.md) §5.9.

The G6.5j.3 continuation adds the disjoint 11-register wide early-Z pairing
window inside the reserved free range `0x2660..0x2688` (within
`0x2660..0x26bf`). `ROP_WIDE3_CFG` reads `{max_frags_per_group=4, version=1,
max_lanes=4|1, build_supported}` (matching `ROP_WIDE2_CFG` geometry);
`ROP_WIDE3_CTL` bits `[1:0]` select `0` serial fallback (reset default), `1`
two-lane pair, `2` four-lane quad; `3` is reserved and faults 3 while
`ROP_WIDE_CTL` mode 1 is selected (ignored in mode 0). Under wide mode 1 the
eight per-job counters reset at each `ROP_START` and read zero for wide3 mode
0: `ROP_WIDE3_JOBS` (wide early-Z selected), `ROP_WIDE3_FAST_JOBS` (at least
one wide early-Z group tested), `ROP_WIDE3_GROUPS`,
`ROP_WIDE3_FAST_FRAGS` (fragments in wide early-Z groups),
`ROP_WIDE3_PASSED_FRAGS` (survivors in wide groups), `ROP_WIDE3_FALLBACK_FRAGS`
(fragments completed by the serial path while wide3 is selected, including
1-lane tails and ineligible Hi-Z/MSAA/clear/normal jobs),
`ROP_WIDE3_HAZARD_GROUPS` (groups sharing a pixel, depth line or separate
stencil line) and `ROP_WIDE3_COLLISIONS` (groups with a same-pixel lane pair).
Eligibility is bounded to 1× non-Hi-Z early-Z jobs: 2/4 consecutive 64-byte
records are loaded into lane registers, each unique depth/optional-stencil line
is read once per group, all lanes' invariant depth/stencil/bounds/bias test is
evaluated in one cycle against the same attachment state (test-only, no
attachment writes), and surviving records are compacted in exact stream order
into `fragBase` with the untouched full 64-byte record bytes. Out-of-range
groups fall back to the serial path at the same index; Hi-Z, 4×/8× MSAA,
clear, resolve and non-early-Z jobs remain on the exact serial path. The
default build and mode 0 read zero counters and keep every cycle contract; the
opt-in standalone bench compares directed and seeded-random early-Z groups
byte-exactly against the independent model, including D24/D24S8/D32 invariant
stencil, all eight depth compares, bounds/bias and same-pixel/same-line
hazards: **277/277 jobs** (directed pair/quad + 80 seeded-random early-Z
trials, 0 failures) with measured directed cycles independent 65→64 (pair
1.02x)/59 (quad 1.10x), same-line 125→106 (1.18x)/88 (1.42x), collision
57→48 (1.19x)/39 (1.46x), D24S8 65→47 (1.38x), D32 81→51 (1.59x),
bounds/bias 57→48 (1.19x)/39 (1.46x), 5/7-record tails 80→78 (1.03x)/
73 (1.10x) and 110→103 (1.07x), with Hi-Z 171, MSAA-early-Z 51 and clear 81
fallback cycles unchanged; see [docs/06-verification.md](06-verification.md)
§9 and [docs/03-memory-model.md](03-memory-model.md) §4.

The G6.5j.4a continuation adds the disjoint 12-register wide 4× MSAA
early-Z/Hi-Z grouping window at `0x2720..0x274c` (inside the assigned
`0x2720..0x277f` reservation, immediately after `A2H_MV_END` and before
`G74_BASE`). `ROP_WIDE4_CFG` reads `{max_frags_per_group=4, version=1,
max_lanes=4|1, build_supported}`; `ROP_WIDE4_CTL` bits `[1:0]` select `0`
serial fallback (reset default), `1` 2-lane pair, `2` 4-lane quad; `3` faults 3
while `ROP_WIDE_CTL` mode 1 is selected (ignored in mode 0). The ten per-job
counters reset at each `ROP_START` and read zero for wide4 mode 0 (and zero on
a default build, where the `wide4Mode` input and ten evidence outputs are
omitted from the ROP block ABI): `ROP_WIDE4_JOBS` (wide4 selected),
`ROP_WIDE4_FAST_JOBS` (at least one wide4 group), `ROP_WIDE4_GROUPS`,
`ROP_WIDE4_FAST_FRAGS` (`2/4 * groups`), `ROP_WIDE4_PASSED_FRAGS`,
`ROP_WIDE4_REJECTED_FRAGS` (passed + rejected = wide-group fragments),
`ROP_WIDE4_FALLBACK_FRAGS` (serial-path fragments while wide4 is selected,
including clear/resolve/MRT/8×/non-early-Z jobs, out-of-range groups and
1..3 tails), `ROP_WIDE4_HAZARD_GROUPS` (groups sharing a pixel, active depth
line or separate stencil line), `ROP_WIDE4_COLLISIONS` (same-pixel lane pair)
and `ROP_WIDE4_HIZ_SKIPS` (wide-group fragments rejected by conservative Hi-Z
tiles, also counted in rejected). Eligibility is bounded to in-bounds 4× MSAA
early-Z fragment jobs with optional Hi-Z and no clear/resolve/MRT/query; each
group loads its 128-byte records, performs whole-group bounds precheck, runs
lane-ordered Hi-Z tile lookup with the exact serial masks/counters, reads each
unique depth/optional-D32-stencil line once for active lanes, evaluates all
lanes' per-sample depth/stencil/bounds/bias tests together and compacts both
64-byte lines of survivors in exact stream order. Directed and seeded-random
standalone measurements are reported in [docs/06-verification.md](06-verification.md)
§9. Measured standalone directed cycles (mode 0 → wide4 pair/quad): independent
81→76/73, same-line/pixel 97→84/77, 5-record tail 120→114/111, 7-record tail
quad 166→157, mixed Hi-Z 360→359/352, D24S8 stencil 374→360, D32 stencil
396→398 and all-Hi-Z-reject 332→334 (bounded near-neutral cases reported
honestly); clear/resolve/MRT/8× fallback cycles and memory are unchanged.

G6.5j.4c reuses `ROP_WIDE4_CTL` bits `[3:2]` for bounded 2/4-lane 8x MSAA
single-target normal-fragment grouping (`0` off/serial, `1` pair, `2` quad,
`3` reserved; bits `[31:4]` reserved, conflict with the 4x early-Z selector
rejected, all ignored in wide mode 0), sharing the ten existing `ROP_WIDE4_*`
counters (`JOBS/FAST_JOBS/GROUPS/FAST_FRAGS/PASSED_FRAGS/REJECTED_FRAGS/
FALLBACK_FRAGS/HAZARD_GROUPS/COLLISIONS/HIZ_SKIPS`; `HIZ_SKIPS` stays 0 for
8x normal jobs). Eligible jobs are in-bounds 8x MSAA single-target normal
fragments with no clear/resolve/alpha/early-Z/Hi-Z/MRT; each unique active
depth/optional-D32-stencil line and each unique passing colour line is loaded
once per group and written once with union strobes, lanes run in strict order
through owner line buffers (later lanes observe earlier same-pixel/same-line
per-sample updates), whole-group bounds precheck falls back to serial at the
same index, and 1..3 tails plus ineligible clear/resolve/MRT/alpha/early-Z/
Hi-Z/1x/4x jobs use the exact serial path with fallback counters. The eight
per-fragment 4×/8× sample test/blend operations and grouped line I/O reduce
shared-line traffic (oct-lane 4×/8× MSAA normal/MRT at selector-3 fills the
8-fragment lane breadth) but this slice still makes no guaranteed full
4–8 px/cycle throughput claim; grouped stencil-shadow mutation remains
serial fallback; measured cycle deltas and byte-exact differentials are in
[docs/06-verification.md](06-verification.md) §9. No new MMIO reservation is
used; `0x2590..0x259f` remains free.

The G6.5j.4b/batch-13 continuation adds the disjoint 20-register atomic
colour RMW window inside the reserved free range `0x2540..0x259f`
(`ROP_ATOM_BASE=0x2540`, `ROP_ATOM_END=0x2590`; `0x2590..0x25a0` remains
free). `ROP_ATOM_CFG` reads `{op_mask=0xff, max_frags_per_group=4, version=1,
format_mask=7 + extended format mask bits[31:24]=0x3f,
build_supported}` (`0x3fff041f` in the opt-in profile, `0` on a default build). `ROP_ATOM_CTL` bits `[1:0]` select `0` off/serial default
(reset), `1` atomic RMW, `2/3` reserved; bits `[31:2]` are reserved.
`ROP_ATOM_OP` bits `[2:0]` select format `0 RGBA8_UINT`, `1 R32_UINT`,
`2 R16_UINT`, `3 R32_SINT`, `4 R16_SINT`, `5` bounded `RGBA16F` (exact
per-lane binary16 ADD/MIN/MAX plus raw 64-bit EXCH/CAS; AND/OR/XOR reserved),
`6/7` reserved; bits `[7:4]` select op `0 ADD`, `1 MIN`, `2 MAX`,
`3 AND`, `4 OR`, `5 XOR`, `6 EXCH`, `7 CAS`, `8..15` reserved; bit 3 and
`[31:8]` are reserved. Reserved/invalid encodings and unsupported mode-1
attachment/job combinations (non-RGBA8 marker, MSAA, MRT, clear, early-Z/
Hi-Z, resolve, alpha, RGBA16F AND/OR/XOR ops) fault 3 before touching
memory; mode 0 ignores format/op/reserved selectors. The RGBA16F arithmetic
contract is exact integer bit-level IEEE-754 binary16 (RN-even, subnormals,
canonical NaN `0x7e00`, minNum/maxNum and signed-zero ordering). The 17 per-job counters
reset at each `ROP_START` and read zero on a default build or mode 0:
`ROP_ATOM_JOBS`, `ROP_ATOM_FAST_JOBS`, `ROP_ATOM_GROUPS`,
`ROP_ATOM_FAST_FRAGS`, `ROP_ATOM_SERIAL_FRAGS`, `ROP_ATOM_FALLBACK_JOBS`/
`FALLBACK_FRAGS` (kept for ABI compatibility and zero under batch-13 loud
rejection), `ROP_ATOM_LINE_LOADS`/`LINE_HITS`/`LINE_WRITES`,
`ROP_ATOM_HAZARD_GROUPS`, `ROP_ATOM_COLLISIONS`, `ROP_ATOM_UPDATES`,
`ROP_ATOM_MASK_SKIPS`, `ROP_ATOM_CAS_OK`/`CAS_FAIL` and `ROP_ATOM_REJECTS`.
The opt-in profile builds into separate `build/rtl-rop-atom*`/
`build/obj_dir_rop_atom` directories; default builds keep the window zero/
inert and all cycles/ABI/pixels unchanged. Exact semantics are in
[docs/03-memory-model.md](03-memory-model.md) §4; evidence is in
[docs/06-verification.md](06-verification.md) §9.

Batch 13 adds the disjoint 16-register `ROP_FULL_*` window at
`0x2a00..0x2a3c` (`END=0x2a40`, inside the assigned free `0x2a00..0x2a3f`
range), gated by the existing opt-in `AURORA_ROP_WIDE` profile. `ROP_FULL_CFG`
reads `0x00ff0181` on opt-in builds and `0` on default builds; default reads
of the window are zero and writes are ignored while the ROP block ABI stays
134 ports. `ROP_FULL_CTL` bits enable extended blend/logic (bit0),
stencil-shadow early-Z/Hi-Z (bit1), arbitrary 2D partial clear/resolve (bit2),
attachment alias rejection (bit3) and the oct-lane selector bits[5:4]
(1 1× normal, 2 1× early-Z/Hi-Z, 3 4×/8× MSAA normal/MRT; selector 3
conflicts with ROP_WIDE4 modes and faults 3); reserved bits fault 3.
`ROP_FULL_BLEND0..3`, `CONST`, `PARTIAL` and `RESOLVE` hold the per-target
blend/logic matrix, RGBA8 constant, partial rectangle and resolve sample
mask/skip-zero bit; arbitrary 2D rectangles use `{h,w,y,x}` with bounds
validation while full-width row bands keep the legacy contiguous path.
Seven per-job counters
(`JOBS/GROUPS/FAST_FRAGS/FALLBACK_FRAGS/HAZARDS/COLLISIONS/REJECTS`) report
the new paths; the 8×/4× MSAA normal MRT path uses `ROP_WIDE4_*` counters
(or `ROP_FULL_*` counters for selector-3 oct grouping). Exact window fields and semantics are in
[docs/03-memory-model.md](03-memory-model.md) §4 and evidence in
[docs/06-verification.md](06-verification.md) §9.

### 3.20 G3.2/G3.1b banked register file / operand collector window (`0x20a0..0x20d4`)

These registers live in the free gap between `SECTOR_END` (`0x2080`) and
`COPY_BASE` (`0x1e00`), disjoint from every other window (checked by
`tests/test_host_regs.py`). On the default build (`rfBanks=1`,
`operandCollectorEntries=0`) `RF_CFG` reads `0x1`, `RF_CTL` reads `0`, and all
counter/evidence registers read zero. The opt-in build is selected with
`AURORA_RF_BANKS=2|4|8` and/or `AURORA_OP_COLLECTOR_ENTRIES=1|2|4`; collector
entries require `rfBanks > 1` and are rejected with `useMmu=true` at
elaboration. Counters are cleared by `PERF_CTL.clear` or a W1P write to
`RF_CTL.bit1`.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x20a0` | `RF_CFG` | RO | `[3:0]` configured banks (1/2/4/8), `[7:4]` collector entries (0/1/2/4), bit8 runtime collector enabled |
| `0x20a4` | `RF_CTL` | RW/W1P | bit0 runtime collector enable (reset 1 when entries configured, else 0); bit1 W1P clear evidence |
| `0x20a8` | `RF_READS` | RO | vector-bank role reads collected (all CUs) |
| `0x20ac` | `RF_UNIFORM_READS` | RO | uniform-file and R0 constant role reads (separate from vector banks) |
| `0x20b0` | `RF_BANK_CONFLICTS` | RO | extra same-bank vector role reads that waited for a later collection cycle |
| `0x20b4` | `RF_CONFLICT_CYCLES` | RO | collection cycles with at least one same-bank losing role |
| `0x20b8` | `RF_COLLECT_CYCLES` | RO | total collector read-schedule cycles (first response batch + replay cycles) |
| `0x20bc` | `RF_COLLECTOR_ENTERED` | RO | instructions captured into a collector entry |
| `0x20c0` | `RF_COLLECTOR_ISSUED` | RO | instructions issued from a ready collector entry into `sExec` |
| `0x20c4` | `RF_COLLECTOR_BYPASS` | RO | opt-in model instructions fetched through the legacy `sIdle->sFetch->sExec` path (collector disabled or no ready entry) |
| `0x20c8` | `RF_COLLECTOR_STALLS` | RO | cycles a ready warp waited in `sIdle` for its prefetch response/collection |
| `0x20cc` | `RF_COLLECTOR_DISCARDS` | RO | stale collector entries dropped when their warp PC changed |
| `0x20d0` | `RF_BANKED_WRITES` | RO | 64-bit pair results committed through even/odd bank write ports in one cycle |
| `0x20d4` | `RF_LAST_INFO` | RO | last completed collection: `[8:0]` needed-role mask, `[12:9]` cycles (saturating), `[20:13]` conflicts, `[24:21]` warp, bit25 valid |

The opt-in profile adds a 41-bit `AuroraConfig` spread
(`rfBanks`, `operandCollectorEntries`) and elaborates `RfBankReadScheduler`
(shared with the standalone `RfCollectorUnit` bench) plus bounded collector
entries in `SIMTCore`: each role is one register read across all 32 lanes;
vector roles map to `addr % rfBanks`, one role per bank per cycle, uniform/R0
roles use the separate read path and complete immediately. A prefetched entry
for a ready non-executing warp has stable PC/predicate/active/mask/register
state until consumed (the scoreboard excludes memory-pending warps), and 64-bit
pair writeback uses the even/odd bank write ports in one cycle instead of
`sAluHi`. The same evidence is emitted in the perf JSON as
`register_file.{cfg,ctl,reads,uniform_reads,bank_conflicts,conflict_cycles,
collect_cycles,collector_entered,collector_issued,collector_bypass,
collector_stalls,collector_discards,banked_writes,last_info}`. With
`RF_CTL.bit0=0` the core uses the legacy fetch state machine while banked pair
writes remain active.

### 3.21 G4.2g opt-in bounded memory-controller window (`0x19b0..0x19ff`)

This 20-register window sits in the free tail between the G4.2f L2 scrub
block (`0x19b0` end) and the A2e hardware completion-queue window (`0x1a00`),
disjoint from every earlier window and the reserved pending atsmmu range
(`0x1d80..0x1def`), checked by `tests/test_host_regs.py`. It is populated only
when the build sets `AuroraConfig.memCtl=true` (`AURORA_MEMCTL=1`; default
false keeps the direct L2/arbiter external port). When not built the window
reads zero and control writes are ignored; when built the profile is a
4-entry/4-bank open-row/refresh/aging controller with the 64-byte-line ABI.

| Offset | Name | R/W | Meaning |
|---|---|---|---|
| `0x19b0` | `MEMCTL_CAP` | RO | bit0 compiled; `[7:4]` queue entries (4); `[11:8]` banks (4); `[15:12]` lines per bank row (4); `[19:16]` row-hit cycles (2); `[23:20]` row-miss extra cycles (4); `[27:24]` reserved (0); `[31:28]` line bytes / 16 (4 = 64 B) |
| `0x19b4` | `MEMCTL_CTL` | RW | bit0 enable, bit1 refresh enable, bit2 aging enable (reset 7 when built); bit3 force-refresh W1P; `[5:4]` line mode (`0`=64 B only, `1`=unsupported 128 B rejected, `2/3` rejected); bit6 clear sticky fault W1P; bit7 clear counters W1P; `[31:8]` reserved reject |
| `0x19b8` | `MEMCTL_STATUS` | RO | bit0 enabled, bit1 busy, bit2 refresh active, bit3 refresh due, bit4 sticky fault; `[11:8]` queued count; `[15:12]` per-bank open-row valid mask; `[17:16]` zero |
| `0x19bc` | `MEMCTL_FAULTS` | RO | rejected control writes (sticky count) |
| `0x19c0` | `MEMCTL_LAST` | RO | last rejected raw control word |
| `0x19c4` | `MEMCTL_REQUESTS` | RO | requests accepted into the controller queue |
| `0x19c8` | `MEMCTL_ROW_HITS` | RO | grants whose bank open row matched |
| `0x19cc` | `MEMCTL_ROW_MISSES` | RO | grants that opened a different row |
| `0x19d0` | `MEMCTL_BANK_CONFLICTS` | RO | same-bank competing queued requests counted at grant |
| `0x19d4` | `MEMCTL_REFRESHES` | RO | refresh intervals started |
| `0x19d8` | `MEMCTL_REFRESH_DEFERRED` | RO | cycles a due refresh waited behind an active transfer |
| `0x19dc` | `MEMCTL_AGING_PICKS` | RO | grants of requests whose wait age reached the 8-cycle threshold |
| `0x19e0` | `MEMCTL_READ_GRANTS` | RO | read (fill) grants |
| `0x19e4` | `MEMCTL_WRITE_GRANTS` | RO | write/writeback/through grants |
| `0x19e8` | `MEMCTL_ATOMIC_GRANTS` | RO | atomic RMW grants |
| `0x19ec` | `MEMCTL_QUEUE_CYCLES` | RO | summed queued-request occupancy cycles |
| `0x19f0` | `MEMCTL_MAX_QUEUE` | RO | peak queued requests (bounded <=4) |
| `0x19f4` | `MEMCTL_ACTIVE_CYCLES` | RO | cycles a service transaction was active |
| `0x19f8` | `MEMCTL_REFRESH_ACTIVE_CYCLES` | RO | cycles refresh was active (4 per refresh) |
| `0x19fc` | `MEMCTL_LAST_ADDR_LO` | RO | low 32 bits of the last granted address |

The controller exposes a compact line-level timing model, not a full DRAM
protocol: one external transaction is in flight at a time, scheduled row-hit
service is 2 cycles and row-miss service 6 cycles (measured 4/8
acceptance-to-response cycles with the fixed queue/port overhead), refresh
lasts 4 cycles per 64-cycle interval, and the queue/aging/refresh numbers are
free-running diagnostics
(cleared by `MEMCTL_CTL.bit7` or block reset, not `PERF_CTL.clear`).
`sim/main.cpp` prints a `memctl:` summary line only on an opt-in build and
exposes scripted host validation through `tests/run_memctl_sim.py`; measured
cycles/counters are in [`06-verification.md`](06-verification.md) §9.

### 3.22 A5d bounded asynchronous COPY/FILL/list DMA window (`0x2200..0x22cf`)

The 52-register `DMA_*` window follows the primitive-assembler aperture
(`0x2000..0x2090`) and is disjoint from every existing window and the reserved
`0x1d80..0x1def` range (`tests/test_host_regs.py`). `DMA_CAP` advertises
version/descriptor/list/64 KiB limits; `DMA_CTL`, `DMA_CMD`, `DMA_STATUS`,
`DMA_IRQ_STATUS/MASK/CLEAR`, the descriptor-ring base/size/tail/head/doorbell
rows, fence sequence/ack, completion-ring base/size/tail/count/sequence/last
record, cumulative completion/abort/fault/byte/line/list counters, last-op/
last-fault evidence, and `DMA_ACTIVE_CYCLES` / `DMA_OVERLAP_COMPUTE_CYCLES` /
`DMA_OVERLAP_GRAPHICS_CYCLES` cycle overlap evidence are defined in
[`cp-abi.md`](cp-abi.md) §9.14. The counter rows are diagnostics (not timing-
contract inputs), reset with the engine reset and are not cleared by
`PERF_CTL.clear`; wipe clears runtime/counters but keeps programmed geometry.
The reset default is disabled with no added memory traffic, preserving all
legacy perf/cycle contracts. Directed full-RTL evidence is `dma_async_rtl`
(`tests/run_dma_async_sim.py`) and model evidence `tests/test_dma_async.py`;
measured overlap/cycle evidence is recorded in [`06-verification.md`](06-verification.md)
§9.

### 3.22a A5d.3 second DMA queue window (`0x27e0..0x283f`)

The 24-register `DMAQ_*` window occupies only the assigned disjoint tail
reservation `0x27e0..0x283f` and is disjoint from the unchanged legacy `DMA_*`
window (`0x2200..0x22cf`), A5d.2 (`0x2360..0x23bf`), L2X (`0x2420..0x247f`),
SCALAR (`0x2480..0x24df`) and A2H (`0x24e0..0x253f`). It is the compact
control/status view of queue 1 in the two-context `DmaEngine`; rows follow
legacy DMA semantics through `DMAQ_CQ_TAIL`, and the final word maps to last
fault (`DMAQ_LAST_FAULT`) with the same packing as `DMA_LAST_FAULT`. Completion
count/sequence are derivable from `DMAQ_CQ_TAIL/32` and `tail/32+1`; full
per-descriptor status/bytes/fault-address evidence is in the device-memory
completion records. Queue 1 has independent ring/CQ geometry, fence ack,
IRQ status/mask/clear, fault latch and doorbell/reject counters; the two queues
share the serialized physical master under fair round-robin descriptor
scheduling, so only one descriptor executes globally and a fault in one queue
does not block the other. Legacy `DMA_ACTIVE_CYCLES`/overlap counters remain
engine-wide. Reset state is disabled with no added traffic, preserving every
checked-in cycle contract; the window is not part of `PERF_CTL.clear`. Exact
layout and semantics are in [`cp-abi.md`](cp-abi.md) §5.1a/§9.14a and
[`03-memory-model.md`](03-memory-model.md) §3.19. Directed full-RTL evidence is
`dma_mq_rtl` (`tests/run_dma_mq_sim.py`), with model/tests
`tests/dma_queues.py` and `tests/test_dma_queues.py`; measured results are in
[`06-verification.md`](06-verification.md) §9. Honest boundary: serialized one
active descriptor, no simultaneous two-queue execution or hardware queue-vs-
queue hazard detector (serialization prevents line races), no cache-policy
sideband, no queue-1 translation (physical-only `0x5d`), and compact queue-1
counter visibility is limited to CQ tail/doorbell/reject/fence/fault rows.

### 3.23 A2h protected queue doorbell and message-interrupt window (`0x24e0..0x253f`)

The 24-register `A2H_*` window lives in the assigned disjoint reservation
`0x24e0..0x253f` and is served by the top-level `ProtectedDoorbell` engine
with its own 64-byte-line master appended after the DMA master. It exposes an
eight-slot hardware-validated queue table (`A2H_Q_SEL`, ring base/size/engine/
write-only owner key, arm/disarm, per-queue state with generation/tail/last
reason), the protected doorbell write/accept counter (`A2H_DB_RING`,
`A2H_DB_ACCEPTED`), single-target message address/data/mask/pending/W1C ack/
delivered rows (`A2H_MSI_*`), and fault evidence (`A2H_FAULTS`,
`A2H_LAST_FAULT`, address lo/hi, data). The reset state is disabled and
masked, emits no memory/arbiter traffic and preserves all legacy perf/cycle
contracts; it is not part of `PERF_CTL.clear`. Exact layout, fault codes and
MSI pending/mask/ack semantics are in [`11-gpu-mcu.md`](11-gpu-mcu.md)
§3.1i/§4.17 and [`cp-abi.md`](cp-abi.md) §9.16. Directed full-RTL evidence is
`a2h_protdoor_rtl` (`tests/run_a2h_protdoor_sim.py`) with model tests
`tests/test_protected_doorbell.py`; measured register/dump differential and
cycle evidence is recorded in [`06-verification.md`](06-verification.md) §9.
A2h.2 extends the same engine with the bounded multi-vector table in §3.27.

### 3.24 A5d.2 physical graphics/compute overlap window (`0x2360..0x23bf`)

The 24-register `A5D2_*` window uses the assigned disjoint reservation after
the A5d DMA window and before the planned ASTC2 slot (`tests/test_host_regs.py`
checks disjointness). `A5D2_CAP` advertises two physical pipelines/two queue
contexts and the hazard guard; `A5D2_CTL.bit0` enables the runtime-opt-in
overlap (reset clear, so default timing is unchanged) and `bit1` clears
evidence/hazard/rejects while idle. `A5D2_STATUS` exposes enabled/parked/
graphics-fixed/graphics-busy/compute-busy/hazard/overlap-seen/reject bits;
`A5D2_REJECTS`/`FAULT`/`LAST_REJECT` record loud host-control rejections
(reserved bits detail 1, write while busy detail 2, read-only write detail 3);
`PARKS`/`PARKED_CYCLES`/`GFX_FIXED_CYCLES`/`OVERLAP_CYCLES`/
`BOTH_BUSY_CYCLES`/`BRAID_RETIRED` measure real parked fixed-function vs
compute-engine concurrency; `HAZARD_COUNT`/`HAZARD_LINE_LO/HI` and
`LAST_PARK_CTX`/`OPCODE` provide hazard/queue evidence. Full semantics live in
[`cp-abi.md`](cp-abi.md) §9.16. Directed full-RTL evidence is
`a5d2_overlap_rtl` (`tests/run_a5d2_overlap_sim.py`) plus the CP bench
`tests/cp/run_overlap.sh` and model `tests/test_overlap.py`; measured counters
are in [`06-verification.md`](06-verification.md) §9.

### 3.25 G4.2g.2 opt-in L2 line/compressed-backing/sideband window (`0x2420..0x247f`)

The 24-register `L2X_*` window occupies the assigned disjoint reservation
`0x2420..0x247f` after the A5d async DMA window; `tests/test_host_regs.py`
pins every offset, disjointness and the `sim/main.cpp` constants. It is
populated only when `AuroraConfig.l2LineBytes != 64` or `l2CompBacking` or
`l2PolicySideband`; default builds read zero and ignore writes. The opt-in
profile (`AURORA_L2_LINE=128 AURORA_L2_COMP_BACKING=1
AURORA_L2_SIDEBAND=1 scripts/build_sim.sh`) elaborates 128 B L2 lines (two
64 B beats), the 8-entry compressed backing sidecar and per-request policy
sideband; `AURORA_L2_LINE={64,128}`, `AURORA_L2_COMP_BACKING={0,1}` and
`AURORA_L2_SIDEBAND={0,1}` are validated at elaboration against unsupported
combinations (slices/pipeline/banked/QoS/sector-fill/memCtl).

| Offset | Name | R/W | Meaning |
|---|---|---|---|
| `0x2420` | `L2X_CAP` | RO | bit0 built, bit1 128 B line, bit2 compressed backing, bit3 sideband, `[7:4]` line bytes/16, `[11:8]` backing entries, `[15:12]` 32 B sectors/line, `[23:16]` zero, `[31:24]` version 1 |
| `0x2424` | `L2X_CTL` | RW | bit0 compressed-backing enable (reset 1 when built), `[5:4]` line mode (`0`=64 B, `1`=128 B; must match compiled geometry, 2/3 reject), bit6 clear sticky fault W1P, bit7 clear extension counters W1P; `[3:1]`/`[31:8]` reserved reject |
| `0x2428` | `L2X_STATUS` | RO | bit0 128 B active, bit1 backing enabled, bit2 sideband built, bit3 sticky fault (control or sideband), bit4 backing busy, bit5 backing draining |
| `0x242c` | `L2X_FAULTS` | RO | rejected `L2X_CTL` write count (sticky) |
| `0x2430` | `L2X_LAST` | RO | last rejected raw `L2X_CTL` word |
| `0x2434` | `L2X_LINE_BYTES` | RO | active line bytes (64/128) |
| `0x2438` | `L2X_LINE_SECTORS` | RO | 32 B sectors per line (2/4) |
| `0x243c` | `L2X_LINE_BEATS` | RO | external 64 B beats per line (1/2) |
| `0x2440` | `L2X_SETS` | RO | L2 sets (per-slice for slice=1) |
| `0x2444` | `L2X_L2_BUSY_CYCLES` | RO | L2 slice busy cycles |
| `0x2448` | `L2X_SIDEBAND_REQS` | RO | accepted requests carrying a non-zero sideband field (cleared by bit7/perf clear) |
| `0x244c` | `L2X_SIDEBAND_REJECTS` | RO | reserved sideband values `4..7` rejected loudly with sticky fault |
| `0x2450` | `L2X_COMP_ENTRIES` | RO | compressed backing table entries (8) |
| `0x2454` | `L2X_COMP_OCCUPANCY` | RO | live compressed entries |
| `0x2458` | `L2X_COMP_PEAK` | RO | peak compressed entries |
| `0x245c` | `L2X_COMP_WRITES` | RO | writes absorbed as compressed metadata |
| `0x2460` | `L2X_COMP_AVOID_WRITES` | RO | backing writes elided |
| `0x2464` | `L2X_COMP_AVOID_WRITE_BYTES` | RO | backing write bytes elided |
| `0x2468` | `L2X_COMP_READ_HITS` | RO | reads served from compressed metadata |
| `0x246c` | `L2X_COMP_AVOID_READS` | RO | backing reads elided |
| `0x2470` | `L2X_COMP_AVOID_READ_BYTES` | RO | backing read bytes elided |
| `0x2474` | `L2X_COMP_EXPANSIONS` | RO | entries expanded to full backing writes |
| `0x2478` | `L2X_COMP_DRAINS` | RO | entries drained at a boundary/coherence expansion |
| `0x247c` | `L2X_COMP_BACKING_REQS` | RO | backing operations forwarded (reads/writes/atomics) |

The 128 B geometry keeps the existing `L2_*`/`L2_EXT_*`/`L2_COMP_*` counters:
fills show two external read beats and `L2_MEM_READ_BYTES = 128` per line,
`L2_LINE_BYTES` reads 128, `L2_SETS` halves to 512 for the default 256 KiB
4-way cache, and `L2_SCRUB_*`/ECC/sector counters retain their semantics over
the four 32 B sectors / 32 words. `L2_ECC_CTL` bit index `[12:3]` widens to
10 bits for the high 64 B half. Compressed backing drains all entries before
a kernel/fence/flush boundary releases and gates host-coherence completion on
expanding the matching line; `L2X_CTL` mismatch/reserved writes reject loudly
with sticky fault/count/last while controls stay. `sim/main.cpp` prints a
`l2x:` summary line and a 24-word MMIO script validates accepted/rejected
encodings; standalone benches `tests/l2/run_128.sh` (128 B L2) and
`tests/l2comp/run.sh` (compressed backing) plus the integrated
`tests/run_l2_line128_sim.py` provide the RTL differential and negative matrix
evidence in [`06-verification.md`](06-verification.md) §9. Limits: 128 B mode
is single-slice serial only (no slices/pipeline/banked/QoS/sector-fill/memCtl),
the compressed backing table is 8 entries of 64 B lines with full-line
zero/constant absorption, and no shader instruction encodes a non-zero
per-request `cachePolicy` yet (the opt-in G4.2g.3 `MEMHINT_*` window emits
COPY/FILL and async DMA request hints; the L2 sideband remains the boundary
contract). Default 64 B builds and every checked-in cycle contract are
unchanged.

## 4. Commands

Build the model (about five minutes; one CU, two warps, MMA off):

```sh
source scripts/env.sh
scripts/build_sim.sh
```

### 4.1 Direct simulator use

```sh
PYTHONPATH=sw python3 -m aurora_asm.assembler tests/programs/vecadd.s \
    -o build/perf/vecadd.hex --image build/perf/vecadd.img

./build/obj_dir/aurora_sim --image build/perf/vecadd.img \
    --grid 1 --block 32 --perf --perf-trace build/perf/vecadd_perf.json
# stderr: perf: sm_active=199 grid_cycles=202 issued=16 issue_rate=0.080 ...
```

`--perf` prints a one-line summary. `--perf-trace PATH` writes the JSON
(`schema: aurora.perf.v1`). Both work with `--script`, in which case one sample
covers every kernel the script runs. The existing `--image/--script/--dump`
behavior is unchanged when neither flag is present.

Assembly + triangle demo with perf:

```sh
PYTHONPATH=sw python3 tests/graphics/run_triangle.py \
    --perf-trace build/perf/triangle_perf.json
# also writes build/perf/triangle_perf_depth.json for the depth demo

python3 tests/graphics/run_triangle.py   # unchanged, no perf window reads
```

### 4.2 `aurora-prof`

The executable is `tools/perf/aurora-prof`; `tools/perf/aurora_perf.py` is both
the library and a runnable equivalent.

```sh
tools/perf/aurora-prof summary  build/perf/vecadd_perf.json
tools/perf/aurora-prof summary  build/perf/vecadd_perf.json --json
tools/perf/aurora-prof timeline build/perf/triangle_perf.json \
    --html build/perf/triangle.html --chrome-trace build/perf/triangle.chrome.json
tools/perf/aurora-prof kernel   build/perf/triangle_perf.json
tools/perf/aurora-prof all      build/perf/triangle_perf.json --html report.html
```

* `summary` — GPU Speed Of Light, scheduler/occupancy, stall table, memory,
  instruction mix, per-CU busy/idle, kernels.
* `timeline` — per-CU busy/idle rows, ASCII overview, workgroup table, GPU gaps;
  `--html` writes a self-contained SVG/HTML timeline with an API row, kernel
  row, per-CU workgroup rows and hover titles (no external JS/CSS);
  `--chrome-trace` writes Perfetto/Chrome JSON (`ts`/`dur` are simulation
  cycles, recorded in the metadata).
* `kernel` — Nsight Compute-style sections: SOL, Occupancy, Scheduler, Warp
  State, Memory Workload, Instruction Mix, Top Hot PCs, Per-CU.
* `all` — summary + kernel; optionally HTML and Chrome trace.
* `--json` emits the derived report as JSON. `--out PATH` also writes text.
* **Exit status 2** for unreadable/invalid JSON, missing required fields,
  workgroup `end < start`, a CU id outside the configured range, or an interval
  beyond `meta.sim_cycles`.

### 4.3 Tests

```sh
PYTHONPATH=sw python3 -m unittest tests.test_perf          # analyzer unit tests
PYTHONPATH=sw python3 -m unittest discover -s tests         # full Python suite
python3 tests/perf/run_perf_sim.py                          # real vecadd + triangle
# or: tests/perf/run_perf.sh
```

`run_perf_sim.py` assembles vecadd, runs the RTL with `--perf-trace`, checks
counter/interval consistency, then runs the full triangle demo (which still
validates every pixel against the models) and analyzes both traces. It prints
SKIP when the simulator is not built.

---

## 5. JSON contract (`aurora.perf.v1`)

```json
{
  "schema": "aurora.perf.v1",
  "meta": {"tool": "aurora_sim", "image": "...", "script": "...",
           "kernel": "vecadd.img", "grid": 1, "block": 32,
           "cycles": 202, "kernels": 1, "last_kernel_cycles": 202,
           "fence_cycles": 202, "kernel_id": 1, "sim_cycles": 1032,
           "gpu_span_start": 22, "gpu_span_end": 223,
           "trace_capacity": 512, "trace_overflow": false},
  "config": {"num_cus": 1, "cluster_cus": 1, "num_clusters": 1,
             "warps_per_cu": 2, "lanes": 32, "trace_capacity": 512},
  "metrics": {"sm__cycles_active": 199, "smsp__inst_executed": 16, "...": 0},
  "cus": [{"cu": 0, "metrics": {"...": 0}, "warp_issued": [16],
           "pc_hist": [[0, 1]], "l1": {"...": 0}, "icache": {"...": 0},
           "trace": {"count": 1, "capacity": 512, "overflow": false}}],
  "scheduler_shell": {"enabled": false, "schedulers": 1,
                      "warps_per_scheduler": 2, "cus": 1,
                      "eligible": [0, 0, 0, 0], "grants": [0, 0, 0, 0],
                      "issues": [0, 0, 0, 0], "stalls": [0, 0, 0, 0]},
  "scale_out": {"schema": "aurora.scale_out.v1", "schedulers": 1,
                "warps_per_scheduler": 2, "scheduler_simd": false,
                "lanes": 32, "gprs": 32, "wave64": false,
                "uniform_regs": 16, "uniform_scheduler": false,
                "scalar_cap": 0, "scalar_cfg": 0, "insts": 0, "...": 0},
  "workgroups": [{"wg": 0, "cu": 0, "kernel": 1, "start": 22, "end": 223,
                  "fault": false}],
  "pc_hist": [[0, 1]],
  "api_spans": []
}
```

The `scheduler_shell` object is populated by the opt-in A3.4a
`AURORA_SCHEDULERS=2|4` profile from an optional top-level debug port (no new
MMIO window; the default `schedulers=1` build omits the port and reports
`enabled: false` with zero arrays). For an opt-in build, `schedulers`,
`warps_per_scheduler` and `cus` report the configured geometry and each
`eligible`/`grants`/`issues`/`stalls` array holds up to four scheduler slots
(unused slots zero), summed across CUs: eligible = ready warp-cycles offered to
that scheduler, grants = enabled cycles with a ready local candidate, issues =
fired shared issue slots won, stalls = ready local candidates not issued
(arbitration or pipeline stall). Their sums match the existing aggregate
`smsp__scheduler_eligible_warp_cycles` and `smsp__inst_executed` counters; the
shell adds no issue slot or MMIO window and leaves all default counters and
ABI unchanged. See docs/06 §9 for the full-RTL differential evidence.

The `scale_out` object is present in the opt-in A3.4c scale-out profiles
(`AURORA_SCALE_OUT=1`; default builds omit it). It records the effective
profile geometry (`schedulers`, `warps_per_scheduler`, `scheduler_simd`,
`lanes`, `gprs`, `wave64`, `uniform_regs`, `uniform_scheduler`) alongside the
existing `SCALAR_*` scalar/uniform and export-ring counters. Inputs come from
the existing `SCALAR_CAP/CFG`, `RF_CFG`/optional top RF-wave ports and the
optional scheduler-shell port; no new MMIO window is added.

`api_spans` is the overlay hook for the software side: a Vulkan/ICD trace can
append `{"name": "vkQueueSubmit", "start": <cycle-or-ns>, "end": ..., "row":
"API"}` entries; `timeline --html` renders them in the API row and
`--chrome-trace` emits them on pid 1, next to GPU kernels/workgroups on pid 2.
If absent, the report explicitly says "API trace not captured" instead of
inventing spans. Keep the same clock unit for both sides.

---

## 6. Real demo report: vecadd (measured, pre-G4 baseline)

> These numbers were captured before the shared L2 was integrated and are kept
> as the comparison baseline. The same command with the current RTL reports the
> additional L2 counters; run it with `--l2 0` to reproduce this baseline.

Command:

```sh
./build/obj_dir/aurora_sim --image build/perf/vecadd.img --grid 1 --block 32 \
    --perf --perf-trace build/perf/vecadd_perf.json
```

```text
=== Aurora GPU summary: vecadd.img ===
grid 1 block 32 | 1 CU x 2 warps x 32 lanes | 1 workgroups | 1 kernel(s)
GPU window 22..223 cycles (202 cycles)

GPU Speed Of Light
  SM active                   199 SM-cycles ( 98.5% of 202 available)
  Issue rate                0.080 warp-inst/cycle (  8.0% of 1/cycle)
  Issue slot util            4.0% (issued / (active x 2 warps))
  Achieved occupancy        50.0% (1.00 active warps/SM of 2)
  Memory throughput         2.53 bytes/cycle (384 read + 128 write)

Warp state (share of SM-active cycles)
  no_ready_warp                 0    0.0%
  long_scoreboard             129   64.8%
  barrier                       0    0.0%
  icache                       38   19.1%
  branch_resolving              0    0.0%
  issue_or_execute             32   16.1%

Memory
  L1D read requests             4  hit rate 0.0%
  L1D write requests            2
  L1D -> memory                 6 requests, 384 bytes
  Top-level port                8 requests, 16 sectors
  L1I                          16 requests, hit rate 87.5%

Instruction mix
  alu               5   31.2%
  lsu               3   18.8%
  branch            1    6.2%
  misc              7   43.8%

Per-CU timeline
  CU0  busy       202 / idle         0 (100.0% busy)  1 workgroups  occupancy  50.0%  issue 0.080/cycle
```

What it says: vecadd is a tiny single-workgroup kernel. The CU is busy for the
whole grid, but only one of the two resident warps ever has active lanes
(`block=32`), so occupancy is exactly 50%. The 16 issued warp instructions are
dominant-cost memory: 64.8% of active cycles are in the in-order memory stall,
19.1% wait on the instruction cache (cold code), and only 16.1% are
issue/execute. The 4 L1D reads are all cold line fills (0% hit) because this
kernel touches each line once; the 6 L1D->memory requests move 384 bytes and
the 2 stores write 128 bytes.

## 6.1 Shared-L2 hit/miss microbenchmark (measured)

`tests/programs/l2_bench.s` reads 768 consecutive 64-byte lines (48 KiB) twice
with 16 active lanes. The G3.5 v2 L1D is 32 KiB / 2-way / 256 sets, so three
lines per set exceed its capacity and every pass misses L1D; the 256 KiB L2
holds all 768 lines, so pass 1 is cold and pass 2 hits. Command:

```sh
python3 tests/run_l2_sim.py
```

Measured on the rebuilt model (one CU, 2 warps, `block=16`):

| Counter | Value |
|---|---|
| L2 requests / reads | 1541 / 1540 |
| Read hits / misses | 768 / 772 |
| External line fills | 772 |
| External read bytes | 49,408 (772 x 64 B) |
| External requests / write bytes | 773 / 64 |
| Writebacks | 0 |
| MSHR fills (allocations) | 772 (one per miss) |
| Cycles, L2 on / bypassed | 115,706 / 108,538 |
| L2 read hits + misses | 1540 (two passes + code fills) |

The 772 misses are the 768 cold data lines plus ~4 code lines; pass 2 turns all
768 data reads into hits, and the 773 external *requests* are 772 64-byte line
fills plus one 64-byte output store. With `--l2 0` the same kernel issues 1540
line reads to the harness memory. The measured cycles are *higher* with the
L2 (about +7.2k, ~4.7 cycles per request): the integrated device stream is
single-outstanding and there is no banking, and the G4.2 slot/MSHR engine adds
a pipeline stage per access; the gain is in external traffic, not latency. No
calibrated bandwidth claim follows from this table.

### 6.2 G4.2 associativity and MSHR evidence (measured)

`tests/programs/l2_assoc.s` reads four lines at `0x207D00 + k*0x40000` 32
times with 16 active lanes. All four map to L2 set 500 and to the same L1D
set, which has only two ways, so the L1D thrashes and the L2 sees every
request. The old direct-mapped 4096-line L2 also aliased all four on line
index 500; the 4-way geometry holds them together.

| Counter | Value |
|---|---|
| L2 reads / hits / misses | 133 / 124 / 9 |
| MSHR allocations | 9 (one per miss) |
| Evictions | 0 |
| External line fills / requests | 9 / 10 (4 data + code, plus one output store) |
| Cycles, L2 on / bypassed | 8,186 / 8,186 |

A direct-mapped L2 would have evicted on each of the 124 later visits, turning
the warm accesses into misses; `run_l2_sim.py` asserts the 124-hit / 9-miss /
0-eviction split and the 4-way geometry registers.

The integrated stream is single outstanding, so MSHR merges and
hit-under-miss cannot occur at the top level (the runner pins those counters at
zero). `tests/l2/` elaborates the same L2 standalone (16 KiB, 4-way, 4 MSHRs)
and drives a pipelined stream: 114/114 checks pass in 1064 cycles (1 slice;
`AURORA_L2_SLICES=2` runs 122/122 in 854 cycles with concurrent per-slice
flush scans and the same behavioural checks; the opt-in 4-slice build passes
122/122 in 728 cycles), including a
four-tag set, two misses merging into one fill, a fifth miss waiting for a free
MSHR, a hit response overtaking a pending fill, sector-granular writeback,
SECDED injection, the zero/constant compression cases and per-slice counter
sums. Measured 1-slice summary:
`reads=40 hits=13 misses=27 wb=7 mshr_alloc=26 merge=1 full=7 hum=1 evict=1
atom=2 sector_wb=10 sector_partial=4 ecc_corr=2 ecc_unc=1 comp_sect=10
comp_line=5 decomp=2 comp_avoid_w=16 comp_avoid_r=13 slices=1
slice_req=49/0/0/0`.

`AURORA_L2_WAYS=1 scripts/build_sim.sh` elaborates the direct-mapped A/B model
from the same source; the default build is 4-way, which is what
`tests/run_l2_sim.py` asserts. `AURORA_L2_SLICES=2` (or `4`) elaborates the
hashed sliced wrapper; 1 (the default) is the monolithic cache. On the
9-kernel integration the 2-slice build keeps every dump byte-identical and the
external request counts identical; `l2_bench` spreads its sequential requests near-evenly
across the two slices and `l2_assoc` still reports 124 hits / 9 misses / 0
evictions. The measured `cycles=` field is unchanged except when the host's
1024-cycle STATUS poll boundary shifts (`l2_zero`, `saxpy`); `L2_FLUSH_CYCLES`
is 781 vs 784, so the external stream remains the throughput limit.

### 6.3 G4.2b zero/constant sector compression (measured)

Each 32-byte sector carries a 2-bit tag (raw / all-zero / all-one-word) in the
`L2StateArray` set word; a constant sector keeps one 32-bit value in the
parallel `compVal` memory. A compressed sector has no data-array codewords, so
the counters below measure **internal data-array traffic elided**, not external
bytes: the backing store stays uncompressed and the L2 still fills/writes full
sectors for it.

Directed bench (`tests/l2/`, same L2: 16 KiB, 4-way, 4 MSHRs), deltas from the
compression phases (`comp_sect=10 comp_line=5 decomp=2 comp_avoid_w=16
comp_avoid_r=13`):

| Event | Count |
|---|---|
| Sectors compressed (raw -> zero/constant) | 10 |
| Fully compressed line fills | 5 |
| Sectors expanded by a store (decompress-on-write) | 2 |
| Sector data-array writes elided | 16 |
| Line data-array reads elided (all sectors metadata) | 13 |

The pre-compression checks are unchanged in behaviour and run the same
phases; the full 114-check 1-slice run takes 1064 cycles (the 2-slice build
runs 122 checks in 854 cycles because each slice scans its own half of the
flush range; the 4-slice build passes 122 checks in 728 cycles). Compression
therefore adds no per-access latency: the classification is combinational on
fill/write and the tag rides in the set word that the hit path already reads.

Integration (`tests/programs/l2_zero.s`, 16 lanes, an all-zero and an
all-constant line read, re-stored with the same value, re-read):

| Counter | Value |
|---|---|
| Sectors compressed | 5 |
| Fully compressed line fills | 2 |
| Decompressions | 0 (the stores wrote the same value) |
| Sector array writes elided | 9 |
| Line array reads elided | 6 |
| External reads / bytes | 5 / 320 (unchanged: uncompressed backing store) |
| Cycles, L2 on / bypassed | 2,042 / 1,018 |

The on/off dumps and the emulator reference are byte-identical. The +1,024
cycles are the same single-outstanding L2 pipeline cost seen by every kernel
(§6.1/§6.2), not a compression cost. The opt-in G4.2g.2 `CompressedBacking`
sidecar (§3.23) adds bounded external write/read elision for all-zero and
all-same-word 64 B lines (8-entry table, drained at boundaries); a general
compressed backing store, framebuffer/DCC metadata and lossy formats are
deferred.

Build-cost note: the G4.2 top elaborates to ~80 MB of SystemVerilog (67 MB of
Verilator sources); the serial `scripts/build_sim.sh` took ~38 min for the
Verilator conversion (171 MB of generated C++ in 60 files). The `-O0` Verilator model is
correspondingly slower than the pre-G4.2 one, which is why the full triangle
ROP pass is not re-run in this revision (the bounded run reached the hardware
rasterizer: 5832 fragments in 48,115 cycles).

### 6.4 G3.4 LSU slot A/B (measured)

`g3_dual_mem.s` runs block 64 (two warps), each thread issuing two global loads
and one store. The checked-in model is `AURORA_LSU_SLOTS=2`; the A/B binary is
built from the same source with `AURORA_LSU_SLOTS=1`:

| Counter / result | 2 slots | 1 slot |
|---|---:|---:|
| kernel grid cycles (`sm__cycles_grid`) | **305** | 445 |
| long-scoreboard stall cycles | **148** | 261 |
| scoreboard `max_pending` (warps) | **2** | 1 |
| scoreboard pending warp-cycles | 348 | 338 |
| dispatches / completes | 6 / 6 | 6 / 6 |
| output words | byte-identical | byte-identical |

The total simulator cycle line includes harness/setup in both builds, so it
stays at 1016; the PMU grid window is the meaningful kernel comparison.
`tests/run_g3_sim.py --baseline-sim <single-slot binary>` enforces the
grid-cycle, stall and `max_pending` differences. The higher pending-warp-cycle
sum is expected: two warps are now genuinely outstanding, while the
single-slot build serialises them. The L1D/shared ports and the L2 are still
single-outstanding, so this is instruction/queue overlap, not cache-level MSHR
concurrency.

**Flow-through queue correction (G3.4c).** The first queue implementation
registered every request, adding one cycle per shared lane request. The
`shared_reduce` smoke kernel (block 32: one 32-lane `STS`, then 32 `LDS`
iterations), regressed from **3,066 to 5,114** total cycles; the PMU grid window
moved 3,041 → 4,098 and `smsp__warp_issue_stalled_long_scoreboard` 2,186 →
3,243, i.e. 1,056 extra cycles for 1,056 shared lane requests plus one. The
queues are now `flow=true`: an empty queue forwards a slot request to the port
in the same cycle, while a non-empty queue still buffers the other slot's
request. `shared_reduce` returns to **3,066** cycles on both the 2-slot and
1-slot builds, with long-scoreboard 2,186, and the dual-slot A/B above still
reaches `max_pending=2`. Global requests get the same one-cycle saving
(`g43_fence_mp` also drops from 4,088 to 3,064 cycles).

### 6.5 G3.5 L1D v2 counters and directed bench (measured)

`tests/l1/run.sh` elaborates the same 32 KiB / 2-way / 4-MSHR L1D the CU uses
and drives a directed request stream the integrated single-outstanding LSU
cannot produce. It passes 58/58 checks in 410 cycles. Summary:

```text
l1: sets=256 ways=2 mshr=4 line_bytes=64 sector_bytes=32
l1-tb summary: cycles=410 read_req=29 hit=6 miss=49 sector_r=57 sector_h=7
sector_m=50 evict=2 mshr_alloc=22 mshr_merge=1 mshr_full=26 hum=1 wr=3 wh=2
atom=1 mem_req=26 mem_bytes=1484 ext_reads=22 ext_writes=3 ext_atomics=1
```

The directed cases isolate: one cold fill then a warm hit; both sectors valid
after a full-line fill; LRU keeping the refreshed line and evicting the clean
victim; two same-line misses merging into one external fill; a hit accepted
while a 40-cycle fill is outstanding (`hum=1`); a fifth distinct-line miss
waiting for a free MSHR (`mshr_full=26` cycles); write-through/no-write-allocate
plus write-hit invalidation; the 512-bit line read/write ABI; atomic-RMW
invalidation; and flush. Integrated smoke/coalescer cycles are unchanged
(vecadd 1,018, shared_reduce 3,066, coalescer cases 1,018 on/off); the L2
integration remains byte-identical and `l2_bench` moves to the 48 KiB working
set in §6.1 because the larger L1 now absorbs a 32 KiB set.

### 6.5b G3.5d sector-fill MSHR benches (opt-in, measured)

`AURORA_SECTOR_FILL=1 tests/sector/run.sh l1|l2` builds the standalone L1D/L2
with bounded sector-fill enabled and drives the directed plus seeded random
benches (`tests/sector/`, also CTest `l1_sectorfill_rtl` / `l2_sectorfill_rtl`).
L1D passes **48/48 checks in 600 cycles** (`fill_reqs=18 fill_sec=22
installs=20 replays=2 partial_fills=14`, 26 checks cover partial one-sector
fill/upgrade, same-sector merge, coalescing to one union-mask fill, valid-
sector hit-under-miss, late-merge replay, partial write/atomic invalidation,
per-sector poisoning and line ABI). L2 passes **79/79 checks in 1,615 cycles**
(directed partial/upgrade/merge/hit-under-miss/dirty-preservation/cleanup/
atomic/compression/ECC/scrub/coherence/invalidate plus 60 seeded random
partial read/write/atomic rounds vs the sector-valid reference model).
Default builds (`sectorFill=false`) are unchanged: L1D 410, L1I 306, L2 1,064
cycles; the new `SECTOR_*` window reads zero and `SECTOR_CFG.bit0=0`. The
Python reference model (`tests/test_sector_fill.py`) and host-window layout
tests pin the bounded contract.

### 6.6 G3.5 L1I v2 counters and directed bench (measured)

`tests/l1i/run.sh` elaborates the same 32 KiB / 2-way / 4-MSHR L1I the CU uses
and drives a directed fetch stream. It passes 52/52 checks in 306 cycles:

```text
l1i: sets=256 ways=2 mshr=4 line_bytes=64
l1i-tb summary: cycles=306 req=28 hit=11 miss=33 mem_req=16 mem_bytes=1024
line_fills=16 evict=2 mshr_alloc=16 mshr_merge=1 mshr_full=16 hum=1
ext_reads=16 ext_writes=0
```

The directed cases isolate: one cold fill then a warm pair hit, with the same
physical line hit from two different virtual PCs (PA tagging); exact-LRU
eviction of the unreferenced way while the refreshed line survives; two
same-line misses merging into one external fill; a hit accepted while a
40-cycle fill is outstanding (`hum=1`); a fifth distinct-line miss waiting for
a free MSHR (`mshr_full=16` cycles); flush poisoning an in-flight fill (the
original fetch completes, the line is not installed, the next fetch refills);
and all eight instruction pairs of a 64 B line hitting after one fill.

The new counters are exposed in the aggregate `0x15b0` window and in the
`--perf-trace` JSON; the existing per-CU `I_REQS/I_HITS/I_MEM_REQS/I_MEM_BYTES`
words are unchanged. On the integrated model the smoke/G3/L2/coalescer data
and random-ISA data match the master run, and no measured kernel cycle count
regresses: vecadd 1,018, saxpy 6,138 and shared_reduce 3,066 are unchanged,
`g3_warp_dual`/`g3_smem_bank`/`g3_divergence` stay at 1,016 cycles and
`g3_dual_mem` improves from 299 to 297 grid cycles (the miss path can issue
its fill in the request-processing cycle through the flow-through queue).
The random ISA differentials show the same one-cycle-per-cold-line-fill
saving: 16x150 int images drop from 10,641 to 10,602 cycles, the fp seeds
0-13 drop the same 39 cycles with identical register/predicate data, and
every 16x150 mem seed is exactly 40 cycles faster (313 instructions = 40
lines; max 30,021 -> 29,981) with identical register and memory words. The
fp seed-14 `P3` mismatch is pre-existing on master `e5cc8b3` and is unchanged
by the L1I increment.

### 6.7 Timing model v4 breadth cross-check over recorded counters (offline)

`thirdparty/aurora-gem5/tests/timing_baseline_v4.json` + `timing_v4.py`
recompute the analytical v4 breadth model directly from the checked-in RTL
counter/bench rows in this document and `docs/06-verification.md`; no gem5 or
Verilator run is required:

```sh
python3 thirdparty/aurora-gem5/tests/timing_v4.py
python3 thirdparty/aurora-gem5/tests/fit_timing_v4.py
```

Measured/model results: L2 slice/fabric/banked/QoS fit MAPE 1.35% / held-out
3.15% (worst −8.5%; 15-request burst 138/75/46/46/46 cycles with peak
outstanding 4/8/15/15/15; row-locality 76/35, 53/25, 50/22, 48/21); memory
controller active cycles exact (standalone 1126 = `3·16 + 7·154`, full-RTL
`l2_wbstore` 44 / `atomic_sum` 548 / `l2_zero` 59; 4/8-cycle latency;
`MEMCTL_CAP=0x40424441`; refresh-active 40; max queue 4); sector-fill
accounting (`installs+replays=22=fill_sectors` with L1 48/600 and L2 79/1,615
fixtures); shared-memory 211 requests = 168×2 + 43×4 = 508 cycles; COPY
`copy_ring` traffic 20 reads / 29 writes / 900 copied / 396 filled / 10
commands exact; TMU sampling formula `10.5156·line + 0.9861·texel + 3086.03`
(fit MAPE 0.27%, held-out G6.6o/p/final +0.22%/+0.01%/−4.80%); ROP default
49.343 cycles/fragment and 0.73185 cycles/clear-pixel with held-out clear
+3.81%, 13 wide pairs 1.06x–1.46x and serialized fallback cycle-equal
(81/65/1,025); banked RF 1,714→1,594 cycles (saved 120, 7.00%, `0x122` config)
exact. Global 64-bit atomic directed/random totals and the COPY CP/SG/FW rows
remain recorded fixtures without a new latency split; v4 is offline over
recorded master `0f635fb` tables and is not a full gem5 cache/event model.
Defaults are unchanged: smoke 1,018/6,138/3,066; G3 `g3_dual_mem` 297 grid
cycles / `max_pending=2`; L1D 410 / L1I 306 / L2 1,064 cycles.

### 6.7.1 Timing model v5 structural event hierarchy (offline)

`thirdparty/aurora-gem5/tests/timing_baseline_v5.json` + `timing_v5.py` +
`fit_timing_v5.py` add a deterministic discrete-event structural cache
hierarchy over the recorded RTL tables; no gem5 or Verilator run is required:

```sh
python3 thirdparty/aurora-gem5/tests/timing_v5.py
python3 thirdparty/aurora-gem5/tests/fit_timing_v5.py
```

Measured/model results: the L2 cold-burst event sub-model is fitted only on
the declared fit rows (pipelined slices 1/2/4, serial slice 1) with
`lookup=1, issue=5, fill_response=1, hit_response=3, mshr_release=12`:
fit MAPE **0.88%** (worst −2.17%, slice-1 135 vs 138, slice-2 76 vs 75,
slice-4 46 vs 46, serial 382 vs 382); held-out slices 8/16 and serial 2/4
exact (held-out MAPE **0.00%**), peak outstanding **4/8/15/15/15** and serial **1**
exact.  The event memory controller reproduces the recorded contract exactly:
`MEMCTL_CAP=0x40424441`, 4/8-cycle single hit/miss latencies, active cycles
1126/44/548/59, refresh-active 40, max queue 4; synthetic queue/refresh
accounting checks `max_queue=2 <= 4`, `refreshes>=1`, deferred refresh>=1 and
`active = 3·hits + 7·misses`.  The synthetic 24-request
L1→L2(slice/bank/MSHR)→controller→DRAM trace produces **364** recorded events
and completes in **537** cycles (L2 MSHRs=2 **647** cycles with MSHR-full
backpressure), with deterministic event order, bounded capacities, same-line
ordering, controller active accounting and DRAM request/response pairing;
separate checks cover L1 MSHR merge and banked parallel/conflict tracking.
The recorded row-locality RTL rows (76/35, 53/25, 50/22, 48/21) remain
fixtures and are not claimed predicted (the simplified event model does not
reproduce the RTL FR-FCFS slot-priority delta); QoS policy ordering and a
synthetic interleaved trace are checked structurally.  This remains offline:
not integrated into gem5's event queue, no coherence/write-back/DRAM protocol,
not RTL measurements for synthetic scenarios and no performance claim.
Defaults are unchanged: smoke 1,018/6,138/3,066; G3 `g3_dual_mem` 297 grid
cycles / `max_pending=2`; L1D 410 / L1I 306 / L2 1,064 cycles.

### 6.7.2 Batch-14 H3 bounded controller trace calibration (measured standalone RTL)

`tests/memclose/h3_dram_trace_tb.cpp` drives the existing opt-in
`MemController` RTL generator (`MemControllerGen`) with deterministic directed
row-locality, priority/aging, refresh/forced-refresh-deferral and five seeded
random request queues (seeds 1, 7, 42, 123, 0x1337). It emits one JSONL record
per scenario with cycles, accepted requests, row hits/misses, bank conflicts,
refresh/deferral counts, aging/class grants, queue occupancy/cycles,
active/refresh-active cycles, grant order and a sequential-reference memory
digest. `tests/memclose/dram_model.py` is an independent cycle model of the
4-entry table, 4-bank open-row/refresh/aging/priority scheduler and 64 B
external harness; `tests/test_memclose_h3.py` checks every recorded row for
exact agreement (cycles, all counters, grant order and digest; 0% error bound,
deterministic repeat) plus conservation `requests = read+write+atomic =
row_hits+row_misses` and `max_queue <= 4`. This calibrates the bounded
open-row/refresh/aging/class-QoS controller with multiple queued requests
(external port remains single-outstanding); it does not claim a full DRAM
bank-group protocol or a new L2 pipe/QoS wrapper calibration.

| scenario | seed | cycles | reqs | row_hit/miss | refresh/defer | aging | grant_order | digest |
|---|---:|---:|---:|---:|---:|---:|---|---|
| row_locality | 1 | 81 | 12 | 4/8 | 0/0 | 0 | `1,2,5,3,4,6,7,8,12,9,10,11` | `bbfcbbb687534dc3` |
| priority_aging | 2 | 49 | 6 | 0/6 | 0/0 | 4 | `1,4,2,3,5,6` | `5370ae273c9b8cc4` |
| refresh_defer | 3 | 66 | 8 | 1/7 | 1/3 | 7 | `1,2,3,4,5,6,7,8` | `772587787bc66eea` |
| seed | 1 | 41 | 5 | 0/5 | 0/0 | 3 | `1,5,2,3,4` | `0c986ef2b68db09d` |
| seed | 7 | 86 | 11 | 2/9 | 1/1 | 9 | `1,2,3,4,5,6,7,8,9,10,11` | `da27d64b630920a0` |
| seed | 42 | 82 | 10 | 1/9 | 1/5 | 0 | `1,2,5,7,3,8,9,4,6,10` | `b7d63b614961c73d` |
| seed | 123 | 57 | 7 | 0/7 | 0/0 | 5 | `1,2,3,4,5,6,7` | `abf114a95e0aa6d1` |
| seed | 4919 | 94 | 11 | 0/11 | 1/1 | 9 | `1,3,2,4,5,6,7,8,9,10,11` | `f8d762de2bfcca5a` |

### 6.8 G5.4 robust access and image descriptor arrays (no new counters)

G5.4 is a compiler/ICD semantics increment, not a memory-hierarchy or RTL
counter change: no new MMIO window or counter block is added.  Robust buffer
access uses the existing predicated `LDG`/`STG`/`ATOM` and ALU/LDC words, so
`inst_executed`, memory-request, line-read/write and busy/idle counters reflect
the extra guard instructions and any selected null-scratch accesses exactly as
executed.  Sampled/storage image descriptor arrays reuse the existing TEX/TLD
and global-memory counters; null sampled images are valid 1x1 TEX descriptors
over a zero device page (ordinary TEX cache/line-read accounting).  The only
RTL change is a SIMTCore latch of the uniform TEX/TXL/TLD descriptor address at
issue (replacing an incorrect operand-vector index by descriptor register
number); it adds no counter or pipeline cycle and keeps every checked-in cycle
contract unchanged.  The
default non-robust compile path is byte/instruction-identical, so every
checked-in cycle contract (smoke 1,018 / 6,138 / 3,066, G3 297/_max_pending=2_,
L1D 410, L1I 306, L2 1,064) is unchanged.  The `robust_descriptor` host/RTL
differential tests verify exact outputs and surface the per-dispatch RTL
cycle count in the normal `aurora-sim: kernel ... cycles=N` line (measured:
eight 5,097-cycle `robust_descriptor` dispatches with one thread each and one
8,169-cycle `image_arrays` dispatch with two threads; 464-word byte-identical
RefBackend/RTL dump).

### 6.9 G5.4.2 runtime descriptor arrays and dynamic offsets (no new counters)

G5.4.2 is also a compiler/ICD descriptor-semantics increment with no new MMIO
window, performance register, ISA word, block port or RTL module.  Runtime
`OpTypeRuntimeArray` descriptors lower to the same bounded constant-bank slot
selection and `LDC`/`SETP`/predicated-`MOV` (or warp-uniform TEX offset)
words as fixed descriptor arrays; the only new metadata is the layout
`descriptorCount` passed to the compiler and `BindingSlot::runtime_array`.
Transient `STORAGE_BUFFER_DYNAMIC` offsets replace the descriptor pair's base
address at submission (the shader executes the same load/store/atomic words),
and dynamic-offset validation happens in host ICD glue before any backend
launch.  Therefore `inst_executed`, memory-request, line-read/write,
cache/TEX and cycle counters reflect only the shader's ordinary memory/texture
traffic, and every checked-in default cycle contract (smoke 1,018 / 6,138 /
3,066, G3 297/`max_pending=2`, L1D 410, L1I 306, L2 1,064) is unchanged.  The
`robust_descriptor` host/RTL differential extends its exact dump with
runtime-array and dynamic-offset dispatches; per-dispatch `aurora-sim: kernel
... cycles=N` lines report their cycle counts.

## 7. Real demo report: triangle (measured, pre-G4 baseline)

> Captured before the L2 integration; `--l2 0` reproduces the same memory
> boundary. See §3.3 and `tests/run_l2_sim.py` for the L2 window and the
> hit/miss microbenchmark.

Command:

```sh
PYTHONPATH=sw python3 tests/graphics/run_triangle.py \
    --perf-trace build/perf/triangle_perf.json
tools/perf/aurora-prof summary build/perf/triangle_perf.json
```

```text
=== Aurora GPU summary: triangle.img ===
grid 183 block 32 | 1 CU x 2 warps x 32 lanes | 184 workgroups | 2 kernel(s)
GPU window 18..173604 cycles (173587 cycles)

GPU Speed Of Light
  SM active               142.89k SM-cycles ( 82.3% of 173.59k available)
  Issue rate                0.041 warp-inst/cycle (  4.1% of 1/cycle)
  Issue slot util            2.1% (issued / (active x 2 warps))
  Achieved occupancy        50.0% (1.00 active warps/SM of 2)
  Memory throughput         8.89 bytes/cycle (1.12M read + 419.97k write)

Warp state (share of SM-active cycles)
  no_ready_warp                 0    0.0%
  long_scoreboard         119.28k   83.5%
  barrier                       0    0.0%
  icache                   11.82k    8.3%
  branch_resolving              0    0.0%
  issue_or_execute         11.79k    8.3%

Memory
  L1D read requests        17.87k  hit rate 67.1%
  L1D write requests        5.84k
  L1D -> memory            11.72k requests, 399.77k bytes
  Top-level port           35.06k requests, 48.24k sectors
  L1I                       5.89k requests, hit rate 99.8%

Instruction mix
  alu           3.12k   52.8%
  fp32             12    0.2%
  lsu           1.11k   18.9%
  branch          184    3.1%
  misc          1.47k   24.9%

Per-CU timeline
  CU0  busy   143.44k / idle    30.15k ( 82.6% busy)  184 workgroups  occupancy  50.0%  issue 0.041/cycle
       gap 581..30729 (30148 cycles)

Kernels
  kernel 1: 563 cycles, 1 workgroups, 18..580
  kernel 2: 142876 cycles, 183 workgroups, 30729..173604
```

The timeline makes the stage structure visible without inventing anything: the
vertex-shader grid (1 workgroup, 563 cycles) finishes at cycle 580, the
rasterizer + host work owns the next 30,148 cycles (the GPU has no resident
workgroup and the trace correctly shows the gap), and the 183 fragment-shader
workgroups run back-to-back from 30,729 to 173,604. 83.5% of the fragment
kernel's active cycles are memory stall: with one in-order issue port, any warp
waiting on L1D blocks the whole CU. The depth demo (`triangle_perf_depth.json`)
reports 3 kernels / 202 workgroups / 157,395 grid cycles.

`tools/perf/aurora-prof timeline ... --html ...` turns exactly this data into a
self-contained Nsight-Systems-style page: API row (placeholder unless
`api_spans` is supplied), GPU kernel row, per-CU workgroup rows, and shaded GPU
gaps. `--chrome-trace` opens in Perfetto/`chrome://tracing`; workgroup events
are on `pid=2, tid=cu+1` and counter snapshots are on `pid=3`.

## 8. Synthetic demo report

The unit tests build a deterministic two-CU trace with known answers. Running
the analyzer on it gives:

```text
=== Aurora GPU summary: synthetic.img ===
grid 5 block 32 | 2 CU x 4 warps x 32 lanes | 5 workgroups | 2 kernel(s)
GPU window 100..900 cycles (801 cycles)

GPU Speed Of Light
  SM active                 1.25k SM-cycles ( 78.3% of 1.60k available)
  Issue rate                0.797 warp-inst/cycle ( 79.7% of 1/cycle)
  Issue slot util           19.9% (issued / (active x 4 warps))
  Achieved occupancy        41.8% (1.67 active warps/SM of 4)
  Memory throughput         6.79 bytes/cycle (3.84k read + 1.60k write)

Warp state (share of SM-active cycles)
  no_ready_warp                30    2.4%
  long_scoreboard             900   71.7%
  barrier                      60    4.8%
  icache                       50    4.0%
  branch_resolving              0    0.0%
  issue_or_execute            215   17.1%

Per-CU timeline
  CU0  busy       683 / idle       118 ( 85.3% busy)  3 workgroups  occupancy  43.9%  issue 0.878/cycle
       gap 401..420 (19 cycles)
       gap 701..800 (99 cycles)
  CU1  busy       572 / idle       229 ( 71.4% busy)  2 workgroups  occupancy  39.3%  issue 0.699/cycle
```

The same fixture drives `tests/test_perf.py`: `issue_rate = 1000/1255`,
`issue_slot_utilization = 1000/(1255*4)`, occupancy `2100/(1255*4)`, and the
stall categories partition the 1,255 active cycles exactly.

---

## 9. Accuracy, sampling and limitations

**Cycle-accurate**

* All counters in §2.1–2.4 and the workgroup trace. The counters are updated
  from the same `state`/issue conditions that control the core.
* The top-level memory counters count real `req.fire` events on both harness
  memory ports, including rasterizer and ROP traffic.
* Workgroup start/end are the exact simulation cycles of dispatch and
  completion (`end` is the cycle the completion handshake fires).

**Approximate / sampled**

* **PC hotspots:** exact counts for the 64 resident PCs per CU, round-robin
  replacement otherwise. Report hot PCs as "top PCs in the tagged table", not
  as a complete instruction histogram.
* **Busy/idle from intervals vs counters:** per-CU busy time is reconstructed
  from inclusive workgroup intervals, while `sm__cycles_active` counts pipeline
  cycles inside a workgroup. They differ by a few cycles per workgroup
  (launch/drain), so the report shows both and uses interval time for
  timeline/idle and the counters for utilization.
* **API spans:** not captured by the RTL. The JSON hook is documented; until
  the Vulkan/ICD trace lands, the API row is explicitly empty.
* **Chrome trace timestamps:** `ts`/`dur` are simulation cycles, not
  nanoseconds; the file's metadata states this. Perfetto shows relative timing
  correctly but not wall-clock units.

**Hard limits of the current RTL**

* The core has one in-order issue port and two memory-instruction slots
  (`AuroraConfig.lsuSlots=2`). Since G3.4 two warps can have a memory
  instruction outstanding at once, and `smsp__scoreboard_pending_cycles`
  counts each pending warp while `max_pending` records the peak number of
  pending warps. The L1D/shared ports and the top arbiter remain
  single-outstanding, so the slots overlap the decode/lane-walk/queue gap
  rather than cache-level MLP (the queued lane requests retire in order).
  Only the owning warps are scoreboard-blocked; other ready warps can issue
  ALU/FP/control work. `long_scoreboard` therefore remains large when a
  workgroup has only one resident warp (e.g. vecadd block 32: 135 of 205
  active cycles, 65.9%) and shrinks as more warps are ready; `no_ready_warp`
  stays near zero. This is the real behaviour of this RTL, not a counter
  artifact.
* The shared-memory bank counters are an architectural model (32 banks x 4 B)
  of the warp address pattern; the scalar port still serialises lanes, so the
  counter does not measure a saved stall. A multi-lane banked port is G3.6
  follow-up work.
* Branch resolution is single-cycle; `branch_resolving` is structurally zero.
* The L2 has set/way/MSHR/eviction, ECC, sector and compression counters
  (G4.2/G4.2b) with opt-in 1/2/4/8/16 hashed-slice and pipeline counters. The
  opt-in `memCtl` external controller adds a separate bounded 4-entry queue /
  4-bank open-row/refresh/aging counter window (§3.21); it has no per-bank
  parallel bandwidth model, no 128 B line ABI and only one external
  transaction in flight. The opt-in G4.2g.2 128 B line/compressed-backing/
  sideband window (§3.23) reports line beats/bytes, backing write/read
  elision and sideband request/reject counts separately. The flush is a linear scan (up to `sets * ways` cycles
  plus one writeback per dirty line). `lts__*` are the L2 boundary and
  `dram__*` the external memory boundary.
* Memory latency is the Verilator harness's fixed 4-cycle model. Absolute
  cycles are simulation numbers, not silicon projections.
* Trace ring: 512 workgroups per CU, saturating with a sticky overflow flag.
  Long scripts/very large grids will lose intervals; the report warns.
* Counters are 32-bit and wrap after ~4.29G cycles; trace start/end are 48-bit.
* One workgroup is resident per CU at a time, so a "per-SM warp occupancy" above
  1 warp for `block=32` cannot happen; block sizes below 32 leave warps with no
  active lanes, which occupancy correctly reports.
* The rasterizer has no per-stage counters; its time appears as GPU gaps in
  the timeline and its traffic in the top-level memory counters. The ROP has
  the job-level window in §3.4 (cycles, passed fragments, cleared pixels and
  clear line writes) but no per-fragment stall breakdown. The fragment
  workgroup count is `ceil(fragments/32)` and is visible in the trace.
* The grid/kernel lifetime registers track the legacy MMIO launch path. For a
  2-D/3-D host launch `PERF_LAST_GRID`/`PERF_LAST_BLOCK` report the total
  product over the axes (for 1-D this equals the legacy value). In
  command-processor mode the workgroup trace and CU counters still work, but
  `PERF_KERNELS`/kernel ids do not advance.

---

## 10. Files

| Path | Purpose |
|---|---|
| `hw/src/main/scala/aurora/SIMTCore.scala` | core counters, instruction mix, PC hotspot table |
| `hw/src/main/scala/aurora/Memory.scala` | L1D v2 sector/MSHR + L1I v2 LRU/MSHR/fill counters |
| `hw/src/main/scala/aurora/L2.scala` | shared write-back L2, flush/invalidate, opt-in 128 B line geometry and per-request policy sideband, L2 counters |
| `hw/src/main/scala/aurora/MemController.scala` | opt-in bounded external memory controller (queue/open-row/refresh/aging/QoS) |
| `hw/src/main/scala/aurora/CompressedBacking.scala` | opt-in 8-entry compressed backing sidecar (zero/constant absorption, read elision, expansion/drain/coherence) |
| `hw/src/main/scala/aurora/ComputeUnit.scala` | per-CU workgroup trace ring, counter bundle |
| `hw/src/main/scala/aurora/AuroraTop.scala` | MMIO window, CU sums, grid/kernel lifetime, master arbitration, L2 boundary flush, top-only DMA/protected-doorbell engines |
| `hw/src/main/scala/aurora/ProtectedDoorbell.scala` | A2h/A2h.2 hardware-protected queue doorbell table, single-vector and bounded multi-vector message-interrupt master |
| `hw/src/main/scala/aurora/Host.scala` | register offsets |
| `sim/main.cpp` | `--perf`, `--perf-trace`, JSON writer |
| `tools/perf/aurora_perf.py` | analyzer library + CLI |
| `tools/perf/aurora-prof` | `aurora-prof` executable |
| `tests/test_perf.py` | synthetic analyzer unit tests |
| `tests/perf/run_perf_sim.py`, `run_perf.sh` | end-to-end vecadd + triangle test |
| `hw/src/main/scala/aurora/DmaEngine.scala` | bounded asynchronous COPY/FILL/list DMA master, completion records/fences/IRQ/overlap evidence |
| `tests/run_g74_svc_sim.py`, `tests/service_split_model.py`, `tests/test_service_split.py` | G7.4 PM/SEC service ownership/access and isolated-evidence model, unit tests and full-RTL differential (`G74_*` `0x2780..0x27df`; 24 read-only registers) |
| `tests/run_a5d2_overlap_sim.py`, `tests/cp/cp_overlap_tb.cpp`, `tests/overlap.py` | A5d.2 full-RTL overlap differential, CP-level overlap bench and independent scheduling/hazard model |
| `tests/run_l2_sim.py` | L2 on/off differential + hit/miss microbenchmark |
| `tests/memctl/run.sh`, `tests/run_memctl_sim.py` | G4.2g standalone controller bench + host MMIO/full-RTL opt-in differential |
| `tests/l2/run_128.sh`, `tests/l2/l2_128_tb.cpp` | G4.2g.2 128 B L2 line/write-back/ECC/compression/atomic/coherence/sideband bench |
| `tests/l2comp/run.sh`, `tests/l2comp/comp_tb.cpp` | G4.2g.2 compressed backing sidecar bench |
| `tests/run_l2_line128_sim.py`, `tests/l2x/host.script` | G4.2g.2 host MMIO + integrated opt-in RTL differential |
| `tests/run_policy_hint_sim.py`, `tests/memhint/host.script`, `tests/test_mem_policy_hints.py` | G4.2g.3 CP COPY/FILL + async DMA request policy hint MMIO/data-path differential and Python model |
| `tests/programs/l2_bench.s` | 768-line (48 KiB) cold/warm L2 microbenchmark |
| `tests/graphics/run_triangle.py` | optional `--perf-trace` for the demo |


### 3.26 A3.2 opt-in scalar/uniform datapath and export-bus window (`0x2480..0x24dc`)

This 24-word window occupies the assigned disjoint `0x2480..0x24df`
reservation; the default build (`scalarExport=false`) reads every word as zero
and ignores writes, keeping all existing host semantics and cycle contracts.
The branch slice is enabled with `AURORA_SCALAR_EXPORT=1` (separate
`build/rtl-scalar`, `build/rtl-blocks-scalar`,
`build/obj_dir_scalar/aurora_sim_scalar`; rejected with `useMmu`, banked RF or
collector entries). It elaborates one 32-bit scalar ALU per CU executing the
bounded class-4 uniform opcodes (`UADD/USUB/UAND/UOR/UXOR/USHL/USHR/USAR`)
once per warp, plus `UEXP` and a round-robin 16-record ordered export ring
(metadata `{seq[7:0], cu[3:0], warp[3:0], tag[15:0]}`, value word). The ring
back-pressures a warp instead of dropping records. CTL mode validation accepts
only mode 0 (scalar/uniform); modes 1..3, reserved CTL bits, out-of-range
`REC_SEL` and malformed POP words reject with sticky fault, fault count, last
fault code and last rejected word; a valid CTL clear pulse resets ring and
scalar/export counters/faults while preserving the requested enable bit.
`PERF_CTL.clear` also clears per-CU scalar counters.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2480` | `SCALAR_CAP` | RO | `[7:0]` version 1, `[15:8]` ring depth 16, `[23:16]` record words 2, `[31:24]` CUs |
| `0x2484` | `SCALAR_CFG` | RO | bit0 profile built, `[15:8]` uniform regs per warp (16), `[23:16]` scalar ALU opcodes (8), `[31:24]` CUs |
| `0x2488` | `SCALAR_CTL` | RW | bit0 enable, `[2:1]` mode (only 0 accepted), bit3 W1P clear ring/counters/faults; reserved bits reject |
| `0x248c` | `SCALAR_STATUS` | RO | bit0 enable, `[2:1]` mode, bit3 sticky host fault, bit4 ring empty, bit5 full, `[15:8]` occupancy |
| `0x2490` | `SCALAR_ACCEPTED` | RO | export records accepted into the ring |
| `0x2494` | `SCALAR_POPPED` | RO | export records popped by the host |
| `0x2498` | `SCALAR_OCCUPANCY` | RO | current ring occupancy (0..16) |
| `0x249c` | `SCALAR_STALLS` | RO | CU request back-pressure cycles while enabled/mode 0 |
| `0x24a0` | `SCALAR_REJECTS` | RO | export-bus requests rejected by an invalid mode |
| `0x24a4` | `SCALAR_FAULTS` | RO | rejected host window writes |
| `0x24a8` | `SCALAR_LAST_FAULT` | RO | `[7:0]` last host fault code (1 CTL, 2 REC_SEL, 3 POP), bit8 sticky |
| `0x24ac` | `SCALAR_LAST_REJECT` | RO | raw last rejected host write word |
| `0x24b0` | `SCALAR_INSTS` | RO | scalar uniform ALU instructions executed (all CUs) |
| `0x24b4` | `SCALAR_READS` | RO | scalar ALU uniform register operand reads (all CUs; UR0/immediate excluded) |
| `0x24b8` | `SCALAR_EXPORTS` | RO | accepted `UEXP` instructions (all CUs) |
| `0x24bc` | `SCALAR_EXPORT_STALLS` | RO | core cycles a `UEXP` waited for bus/ring back-pressure |
| `0x24c0` | `SCALAR_INST_REJECTS` | RO | malformed scalar/export instructions or disabled-bus faults (code 1/8) |
| `0x24c4` | `SCALAR_LAST_INFO` | RO | `[31]` valid, `[30:27]` warp, `[26:25]` kind (0 ALU, 1 export, 2 reject), `[24:20]` opcode, `[19:16]` aux (URd/warp), `[15:0]` result low16/tag |
| `0x24c8` | `SCALAR_HEAD` | RO | ring head index |
| `0x24cc` | `SCALAR_TAIL` | RO | ring tail index |
| `0x24d0` | `SCALAR_REC_SEL` | RW | record selector 0..15 (out-of-range rejects) |
| `0x24d4` | `SCALAR_REC_META` | RO | selected record meta `{seq, cu, warp, tag}` |
| `0x24d8` | `SCALAR_REC_VALUE` | RO | selected record exported word |
| `0x24dc` | `SCALAR_POP` | W1P | bit0 pop ring head (reserved bits reject) |

The full-RTL differential `tests/run_scalar_export_sim.py` checks exact
emulator-vs-RTL words and ordered export records, all counters/rejections,
disabled-bus fault code 8, default-build rejection (code 1, zero window) and
two-warp arbitration. `ScalarSpec` exercises the standalone scalar ALU and
export bus policy; `tests/test_scalar_uniform.py` covers the ISA/emulator
contract and malformed-field fault matrix. Limits: bounded scalar ALU/ring,
not a separate issue port or 64-register uniform file; no compiler lowering
and no per-lane fragment export interpolation path.

### 3.27 A2h.2 bounded multi-vector message-interrupt window (`0x26c0..0x271f`)

The 24-register `A2H_MV_*` window lives in the assigned disjoint free
reservation `0x26c0..0x271f` and is served by the same top-level
`ProtectedDoorbell` engine with its existing 64-byte-line master (no extra
arbiter slot, so default arbitration/cycles are unchanged). Reset state is
disabled and masked (`A2H_MV_CTL=0`, `A2H_MV_VEC_ENABLE=0`,
`A2H_MV_VEC_MASK=0xff`, `A2H_MV_SRC_MASK=0x3ff`, zero pending/delivered), so
the legacy single-vector `A2H_*` window (`0x24e0..0x253f`), all other windows,
A2b firmware doorbell and every checked-in cycle contract are unchanged; it
is not part of `PERF_CTL.clear`.

The table defines eight fixed vectors with validated 32-bit target/data
pairs (`A2H_MV_VEC_SEL/ADDR_LO/ADDR_HI/DATA`), per-vector enable/mask
(`A2H_MV_VEC_ENABLE/MASK`, reset disabled/all-masked), sticky pending/W1C
acknowledge (`A2H_MV_VEC_PENDING/ACK`), selected per-vector delivered count
(`A2H_MV_VEC_DELIVERED`), selected state (`A2H_MV_VEC_STATE`), total
delivered (`A2H_MV_DELIVERED_TOTAL`) and last delivered vector
(`A2H_MV_LAST_VEC`). Ten sources route through the packed
`A2H_MV_SRC_ROUTE` 3-bit-per-source table and `A2H_MV_SRC_MASK` (reset
`0x3ff`): sources 0..7 are accepted protected doorbells per queue slot,
source 8 is any legacy/multi-vector fault pulse and source 9 is a rising
edge of the existing device IRQ line (including A2g HWCQ/EVQ completion IRQ
paths). `A2H_MV_LAST_SOURCE` records the last unmasked routed event. With
`A2H_MV_CTL.bit0` set, the lowest-index eligible vector (pending, enabled,
unmasked, not sent) wins arbitration and issues one real 64-byte-line write
with a single 4-byte word strobe; the legacy single-vector path has priority
when both are eligible and only one write is in flight. Pending stays sticky
and coalesces until per-vector `MV_VEC_ACK` clears pending/sent; unmasked
pending also drives `io.mvIrq` and `A2H_MV_STATUS.bit6`. Loud fault code
`0x69`/source 3 records reserved bits (detail 1), bad target/high word
(detail 2), busy vector target/data/ack writes (detail 3), invalid vector
selector (detail 4) and enable without valid target (detail 5) in
`A2H_MV_FAULTS/LAST_FAULT/FAULT_ADDR_LO/HI/FAULT_DATA`; reset/default builds
remain inactive and cycle-identical. Exact layout/faults are in
[`11-gpu-mcu.md`](11-gpu-mcu.md) §3.1j/§4.18 and
[`cp-abi.md`](cp-abi.md) §9.18. Evidence is the independent model
`tests/multi_vector_irq.py`, model tests `tests/test_multi_vector_irq.py`
and full-RTL differential `a2h2_mvec_rtl`
(`tests/run_a2h2_mvec_sim.py` (CTest `a2h2_mvec_rtl`) PASS 34,115 cycles /
152 register checks / 4 byte-exact dumps: firmware/A2g EVQ IRQ source,
negative/fault/control matrix, legacy coexistence and default cycles
unchanged; measured evidence is recorded in
[`06-verification.md`](06-verification.md) §9.

### 3.28 G4.2g.3 opt-in request cache-policy hint window (`0x28a0..0x28c3`)

The disjoint 9-register `MEMHINT_*` window occupies part of the assigned
`0x28a0..0x28ff` reservation (`0x28a0..0x28c3`) and is populated only when
`AuroraConfig.l2PolicySideband` (`AURORA_L2_SIDEBAND=1`) is built; default
builds read zero and ignore writes. On the opt-in build, the CP COPY/FILL line
adapter and the asynchronous DMA COPY/FILL data-line engine attach the
configured 3-bit policy to `AuroraMemReq.cachePolicy` on COPY/FILL data-line
reads/writes (source uses the read field, destination uses the write field;
CP ring/descriptor/packet/TIMESTAMP, CP-VM page-walk and DMA
descriptor/list/CQ requests stay 0/inherit). Encoding: 0 inherit global,
1 default, 2 evict-first, 3 no-allocate, 4..7 reserved. Reserved control bits
`[31:16]` reject loudly with sticky status/fault count/last raw word while
previous controls remain; reserved policy fields `4..7` are intentionally
forwarded to the L2, which loud-faults them through `L2X_STATUS` bit3 and
`L2X_SIDEBAND_REQS`/`REJECTS` while completing with the global-policy fallback.
`tests/test_host_regs.py` pins every offset, disjointness and the
`sim/main.cpp` constants. Exact RTL evidence is in docs/06 §9 and the
integrated differential `tests/run_policy_hint_sim.py`.

| Offset | Name | R/W | Meaning |
|---|---|---|---|
| `0x28a0` | `MEMHINT_CAP` | RO | bit0 built, bit1 CP COPY/FILL, bit2 DMA COPY/FILL, `[15:8]` policy field width 3, `[23:16]` valid encodings 4, `[31:24]` version 1 |
| `0x28a4` | `MEMHINT_CTL` | RW | bit0 CP enable, bit1 DMA enable, `[4:2]` CP read policy, `[7:5]` CP write policy, `[10:8]` DMA read policy, `[13:11]` DMA write policy, bit14 clear sticky host fault W1P, bit15 clear emission counters W1P; `[31:16]` reserved reject |
| `0x28a8` | `MEMHINT_STATUS` | RO | bit0 built, bit1 CP enable, bit2 DMA enable, bit3 sticky host control fault, bits4..7 CP read/write and DMA read/write policy nonzero |
| `0x28ac` | `MEMHINT_FAULTS` | RO | rejected `MEMHINT_CTL` writes (sticky) |
| `0x28b0` | `MEMHINT_LAST` | RO | last rejected raw `MEMHINT_CTL` word |
| `0x28b4` | `MEMHINT_CP_READ_REQS` | RO | accepted emitted CP COPY/FILL read hints (cleared by CTL bit15) |
| `0x28b8` | `MEMHINT_CP_WRITE_REQS` | RO | accepted emitted CP COPY/FILL write hints |
| `0x28bc` | `MEMHINT_DMA_READ_REQS` | RO | accepted emitted DMA COPY/FILL read hints |
| `0x28c0` | `MEMHINT_DMA_WRITE_REQS` | RO | accepted emitted DMA COPY/FILL write hints |

Limits: bounded master-request emission only; no shader ISA/compiler
instruction encoding or per-command descriptor policy field, no new L1 hint
path, and no claim about silicon bandwidth.

### 3.29 S5.x coarse memfabric evidence/control window (`0x2ac0..0x2aff`)

The disjoint 16-word `FABRIC_*` window is populated only by the opt-in
`AuroraConfig.memFabric` / `AURORA_MEMFABRIC=1` profile; default builds read
zero and ignore writes. It is the assigned free reservation `0x2ac0..0x2aff`
(end `0x2b00`), disjoint from L2X/MEMCTL/MEMHINT/COH_IO and all earlier
windows (`tests/test_host_regs.py`).

| Offset | Name | R/W | Meaning |
|---|---|---|---|
| `0x2ac0` | `FABRIC_CAP` | RO | `[4:0]` five slice-built flags, `[11:8]` version 1; value `0x0000011f` |
| `0x2ac4` | `FABRIC_CTL` | RW | bit0 fabric snoop mode, bit1 general class-2 compression enable (reset = build flag), bit2 clear sticky fault/meta-fault W1P, bit3 inject metadata parity fault at `FABRIC_COMP_ADDR` W1P; `[31:4]` reserved reject; read bit2 = sticky control fault |
| `0x2ac8` | `FABRIC_STATUS` | RO | bit0 MEMCTL busy, bit1 refresh active, `[7:4]` open-row mask, bit8 snoop active, bit9 L1 write-back built, bit10 fabric mode, bit16 sticky fabric fault |
| `0x2acc` | `FABRIC_FAULTS` | RO | rejected FABRIC control writes + compressed metadata faults |
| `0x2ad0` | `FABRIC_LAST` | RO | last rejected raw control word |
| `0x2ad4` | `FABRIC_SNOOP_ADDR_LO` | RW | snoop line address `[31:0]` |
| `0x2ad8` | `FABRIC_SNOOP_ADDR_HI` | RW | snoop line address `[39:32]`; `[31:8]` reserved reject |
| `0x2adc` | `FABRIC_MEMCTL_PACK` | RO | `[7:0]` peak outstanding, `[15:8]` max queue, `[23:16]` reordered grants low8, `[31:24]` fairness picks low8 |
| `0x2ae0` | `FABRIC_MEMCTL_BANK_WAIT` | RO | cycles requests waited on a busy bank |
| `0x2ae4` | `FABRIC_SNOOPS` | RO | clean fabric SNOOP commands completed |
| `0x2ae8` | `FABRIC_POLICY_EMITS` | RO | L2 sideband-carrying requests (mirrors shader policy emission in this profile) |
| `0x2aec` | `FABRIC_L1_WRITEBACKS` | RO | summed L1D writeback requests (all CUs) |
| `0x2af0` | `FABRIC_L1_EVICTIONS` | RO | summed dirty L1D eviction writebacks |
| `0x2af4` | `FABRIC_COMP_GENERAL` | RO | general class-2 compressed writes absorbed by the sidecar |
| `0x2af8` | `FABRIC_COMP_FAULTS` | RO | compressed-backing metadata corruption faults |
| `0x2afc` | `FABRIC_COMP_ADDR` | RW | metadata-injection target address low 32 bits |

All other controls use the existing windows: `MEMCTL_*` (S5.1 capability
`[27:24]=4`), `COH_IO_*` (S5.2 cmd 3 SNOOP in fabric mode and `FABRIC_SNOOPS`),
`L2X_*` (sideband/compressed counters), `L2_POLICY_CTL`, `L2_ECC_*` and
`MEMHINT_*` remain the evidence surfaces; no existing window is redefined.
