# Aurora GPU — MMU Integration

Status: the Sv39-compatible MMU/TLB/page walker is implemented, unit-tested
standalone, and **integrated on the SIMT global data path and the instruction
fetch path**. The **first
MMU v2 (G4.4) increment** adds 9-bit ASIDs, global entries and flush-by-ASID
shootdown, U/S privilege enforcement with SUM/MXR, and an explicit hardware
A/D policy. The **G4.4b instruction-fetch slice** translates every CU fetch
through the same per-CU MMU when `MMU_ENABLE=1`: `pc` stays virtual and the
L1I is indexed/tagged/filled by the translated physical address, so a VA remap
cannot alias the I-cache; code rewritten at the same PA still requires the
documented `MMU_FLUSH`/`MMU_FLUSH_ASID` or launch-time invalidation. LSU and
fetch share one MMU port through a
single-outstanding round-robin `MmuPortArbiter`; fetch faults report ISA code
3 and set `MMU_FAULT` bit 17 (`exec`). This slice is **partial**: the code VA
is 32 bits (`codeAddr + entryPc`), and there is still no fetch uTLB, shared
GPU MMU/PASID, two-stage translation or remote/device TLB shootdown.
The **G7.2 first increment** moves `satp`/`enable` into the hardware CP
contexts (§3.6), so two contexts can run the same kernel over the same VAs
with private page tables; it does not add the missing shared-MMU/PASID or
two-stage features.
**A1a (command-processor virtual memory)** extends per-context Sv39
translation to the CP's own memory traffic (§3.7): ring header fetches,
descriptor reads and `TIMESTAMP` writes. The CP instantiates the shared
walker/TLB/PWC as `CpVMU` and joins its page-table master (`mmuMem`) to the
same merged L2 path as every other device master; context 0's legacy
`ptEnable=0` physical path is unchanged. The architecture reference is
[`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md) (A1a).
**A1d (shared GPU MMU/TLB hierarchy)** adds an opt-in top-level translation
service shared by the CP and every CU (§8). With `AuroraConfig.sharedMmu=true`
(`AURORA_SHARED_MMU=1`) both engines route every request through one
ASID/VMID-tagged 64-entry TLB, 16-entry page-walk cache and single walker;
shootdowns pause the hierarchy, drain the accepted request, invalidate
matching entries across all engines and broadcast applied flush pulses. The
default `sharedMmu=false` build keeps the existing per-CU and CP-VM units and
all checked-in cycle contracts unchanged.
**A1b (packet stream)** reuses the same `CpVMU` for additive packet-stream
rings: each 64-byte line containing a packet header or payload is translated
through the active context's page table when `ptEnable=1`, and a translation
fault reports the ring packet fault `0x49` with the same detailed walker
evidence. Physical packet rings and the legacy ring bypass the unit unchanged.
**A4a/A1e (graphics memory translation)** extends the same per-context Sv39
record and the optional shared hierarchy to the DrawEngine/ROP graphics memory
path (§3.8): every rasterizer, ROP and primitive-assembler line request is
translated when the active CP context has `ptEnable=1` (or when the legacy
host graphics path opts in through `MMU_ENABLE=1`), while `ptEnable=0` remains
a zero-latency combinational physical pass-through and the reset default.
**G4.4c** adds integration-level contention evidence: a real `block=64`
launch (two 32-lane warps) that translates fetch and data on both warps and
writes 64 verified results, plus a sustained 128-round both-valid
`MmuArbiterSpec` run that checks the owner alternates with no starvation.
**G4.4 bounded two-stage slice:** the graphics memory path
(`GfxMemTranslator`, per-engine builds) has an opt-in two-stage Sv39
translator (`TwoStageMmu.scala`): stage 1 maps VA->GPA through the active
graphics `satp` and stage 2 maps GPA->HPA through a second Sv39 root, with a
separate stage-2 walker master and per-stage TLB/PWC/walk counters and fault
attribution (`stage=1`/`stage=2`, codes 10/11/12 for unsupported stage-2
configuration/GPA range/nested config). Stage 2 is disabled at reset
(`TS_MMU_CTL=0`) and the default single-stage path is a combinational
pass-through with unchanged cycle contracts. **G4.4.3 nested continuation:**
`TS_MMU_CTL` bit1 opts into nested stage-1 PTE GPA->HPA fetch translation:
each stage-1 PTE line fetch is translated through the stage-2 Sv39 unit
(reusing stage-2 TLB/PWC, permission checks, flush/epoch behavior and walker
master) before the line is read at the resulting HPA; stage-1 table pointers
and leaf GPAs remain 40-bit guest-physical values and stage-2 page tables stay
physical. The contract, host window `0x1d80..0x1def` and honest limits (no
nested PTE result permission intersection, no ATS/PRI, no two-stage on
CP/CU/MCU) are in §9.

**G4.4.4b (bounded MCU aperture shared-MMU unification)** adds an opt-in
build/profile (`AuroraConfig.mcuSharedMmu` / `AURORA_MCU_SHARED_MMU=1`,
requiring `sharedMmu=true`) that lets the MCU aperture's per-PASID device
IOMMU use the same shared GPU MMU/TLB/PWC service as CP/CU/graphics (§12).
Runtime `IOMMU_CTL` bit1 selects the shared path; the legacy private
`DeviceIommu` path, disabled bypass reset state, firmware image and all
default contracts are unchanged. Requests carry ASID=PASID, an explicit 8-bit
VMID (packed in `IOMMU_PASID[10:3]`), MCU context and engine=3; local table
reloads/IOMMU flushes coordinate with the shared shootdown controller, while
faults are attributed in the shared `SH_MMU_*` window (`0x18e8` adds
`SH_MMU_FAULT_MCU`). Unsupported modes/reserved control bits (code 10),
40-bit aperture overflow (code 11) and non-canonical 40-bit IOVAs (code 1)
fault loudly; there is no ATS/PRI, scanout translation or 48-bit VA.

Every
`ComputeUnit` instantiates one `MMU` in its own clock domain when
`AuroraConfig.useMmu=true`; the LSU translates global `LDG`/`STG`/`LD`/`ST`
virtual addresses before the L1D request, and the page walker reaches memory
through a dedicated per-CU master that joins `AuroraTop`'s existing `io.mem`
port (no new top-level port). The RV32I SoC build enables the MMU and its
`SOC_MMU` firmware runs vecadd through real page tables, including a
deliberate data-fault path plus a remapped-code launch and fetch-fault matrix.

The default config keeps `useMmu=false`, so the standalone GPU simulator keeps
the original physical-address path (no MMU state, no walker master, no added
load/store or fetch latency).

Verification status (this branch):

| Check | Command | Result |
|---|---|---|
| Scala compile | `scripts/sbt.sh hw compile` | pass |
| MMU RTL elaboration | `scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"` | `hw/build/rtl-mmu/MMU.sv` |
| Standalone MMU differential | `python3 tests/mmu/run_mmu.py` | 331/331 requests pass (includes 10 directed exec requests) |
| LSU/fetch MMU arbiter | `scripts/sbt.sh hw "testOnly aurora.MmuArbiterSpec"` | 2 tests pass: owner routing/round-robin and 128 sustained both-valid rounds (64 data + 64 fetch, alternating, no starvation) |
| Device-IOMMU RTL elaboration | `scripts/sbt.sh hw "runMain aurora.DeviceIommuGen build/rtl-iommu"` | `hw/build/rtl-iommu/DeviceIommu.sv` |
| Standalone device-IOMMU differential | `python3 tests/iommu/run_iommu.py` | 150/150 requests pass (2 table loads, 88 faults, 120 random) |
| Device-IOMMU Python model | `PYTHONPATH=sw:tests python3 -m unittest tests.test_iommu_model` | 12 tests pass |
| MCU translated-aperture path | `python3 tests/run_gpu_mcu_sim.py` | PASS, 120 stages, 165,556 cycles on the A2 tree; boot self-test bitmap `0xff` |
| A1a CP-VM directed bench | `tests/cp/run_vm.sh` | PASS, 0 failures, 926 cycles, 10 mem writes, 49 walk lines, 5 flush-asid pulses: legacy physical, VA!=PA ring/descriptor/TIMESTAMP, same-VA isolation, TLB/ASID shootdown, precise faults and recovery |
| A1a CP-VM full RTL | `python3 tests/run_cpvm_sim.py --sim build/obj_dir/aurora_sim` | PASS, vecadd 32/32, ctx0 req=6 hit=3 miss=3 walks=3 lines=5 flushAsid=2, ctx2 fault `0x49`/MMU code 2 + clearFault recovery; `CP_VM_*` window `0x1600..0x1630` |
| A1d shared MMU/TLB unit | `python3 tests/shared_mmu/run_shared_mmu.py` | PASS, 26 requests (CP/CU sharing, PWC reuse, ASID/VMID isolation, global, flush-all/asid/vmid, concurrent drain 20/16 cycles, faults CP=2 CU-data=3 CU-fetch=1) |
| A1d shared MMU/TLB full RTL | `AURORA_SHARED_MMU=1 JOBS=2 scripts/build_sim.sh` + `python3 tests/run_shared_mmu_sim.py --sim build/obj_dir_shared/aurora_sim` | PASS, 4,769 cycles; two contexts same-VA private pages, remap+flush-by-ASID, fault/recovery, legacy physical bypass; shared req=31 hit=25 miss=6 walks=6 pwc=8 lines=8 shootdowns=5 invalidated=37 drain=5/1 |
| G4.4 two-stage unit | `python3 tests/two_stage/run_two_stage.py` | PASS, 22 requests / 371 cycles, stage1 hit=5 miss=14 walk=14, stage2 hit=2 miss=10 walk=10, lines=43, translations=9, stage1 faults=4, stage2 faults=3, rejects=4 |
| G4.4 two-stage model | `PYTHONPATH=sw:tests python3 -m unittest tests.test_two_stage_mmu_model` | 10 tests pass (stage attribution, config/range rejection, seeded random) |
| G4.4 two-stage full RTL | `python3 tests/run_two_stage_sim.py --sim build/obj_dir/aurora_sim` | PASS, raw graphics job byte-exact baseline vs VA->GPA->HPA; stage-2 remap+flush; counters/status; see §9.4 |
| Python tests | `PYTHONPATH=sw python3 -m unittest discover -s tests` | 391 tests, 5 skipped, OK (host-register layout test updated for the `CP_VM_*` window) |
| SoC RTL + Verilator | `scripts/build_soc.sh` | `build/soc_obj/aurora_soc_sim` (Verilator walltime 250.6 s, 1.35 GB allocated) |
| SoC MMU mode | `tests/soc/run_soc.sh --mmu` | PASS, 211,244 cycles, `VECADD OK (mmu)` / `MMU FAULT OK` / `MMU CTX OK` / `IFETCH OK` / `IFETCH FAULT OK` / `MMU 2WARP OK` (see §4) |
| SoC legacy modes | `tests/soc/run_soc.sh` / `--ring` / `--ring-multi` / `--uma` / `--triangle32` / `--ring --triangle32` | PASS: default 10,700 cycles (`VECADD OK`), `--ring` 11,998 (`VECADD OK (ring)`), `--ring-multi` 489,466 (`CP RING MULTI OK`, two contexts + private page tables), `--uma` 18,795 (`UMA OK`), `--triangle32` 111,014 (`TRIANGLE OK`), `--ring --triangle32` 108,258 (`TRIANGLE OK (ring)`) |

The **G4.5 first increment** adds a per-PASID **device IOMMU** on the GPU MCU
aperture (see §7). The MCU aperture was the first device DMA path to leave
the physical-address world; **A1a** (§3.7) subsequently gives the command
processor its own per-context Sv39 translation unit for ring/descriptor/
`TIMESTAMP` traffic, and **A4a/A1e** (§3.8) covers the DrawEngine/ROP
rasterizer, ROP and primitive-assembler memory path through the same
per-context record (or the opt-in shared hierarchy). An independent async
DMA/copy-engine master and scanout remain outside this increment. The
standalone device-IOMMU differential passes 150/150 requests, and the
`--mcu-test` firmware boot self-test plus the host-side translated-aperture
stages pass (see §7.6).

## 1. Module and interface

```scala
class MmuReq extends Bundle {
  val vaddr = UInt(64.W)
  val write = Bool()
  val exec  = Bool()
  val user  = Bool()          // 1 = U-mode, 0 = S-mode
}
class MmuResp extends Bundle {
  val paddr    = UInt(40.W)
  val fault    = Bool()
  val faultCode = UInt(8.W)
}
class MmuFault extends Bundle {
  val valid = Bool()
  val code  = UInt(8.W)
  val addr  = UInt(64.W)
  val write = Bool()
  val exec  = Bool()            // 1 = instruction fetch
}
class MMU(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req   = Flipped(Decoupled(new MmuReq))  // slave: the LSU issues
    val resp  = Decoupled(new MmuResp)          // master: one result
    val mem   = new AuroraMemPort(c)            // master: page-table lines
    val satp  = Input(UInt(64.W))
    val enable = Input(Bool())
    val flush = Input(Bool())
    val flushAsid = Input(Bool())
    val flushAsidVal = Input(UInt(9.W))
    val sum = Input(Bool())
    val mxr = Input(Bool())
  })
}
```

Note the directions: `io.req` is an input (the LSU drives it), `io.resp` is an
output, and `io.mem` is an `AuroraMemPort` master for PTE line reads. The
walker keeps at most one request active and one PTE line read outstanding.
`resp` is valid exactly once per accepted `req`; a fault is a normal response
(`fault=1`), not a hang. `io.req.ready` is low while a translation or a
response is pending, and during a `flush`/`flushAsid` cycle. `flush` drops
every TLB/PWC entry; `flushAsid` drops the non-global entries of
`flushAsidVal`. `sum`/`mxr` are the `sstatus.SUM`/`sstatus.MXR` bits; `user`
on the request selects the requester's privilege.

`MMU` requires `c.addrBits == 40` and `c.dataBits == 512` (one 64-byte line
holds eight PTEs).

## 2. Page-table ABI

### 2.1 Virtual and physical addresses

- `vaddr` is a 64-bit container. The translated virtual address is
  `vaddr[38:0]`; canonical form requires `vaddr[63:39]` to replicate
  `vaddr[38]` (sign extension). A non-canonical address faults.
- 39-bit VA split: `VPN[2]=vaddr[38:30]`, `VPN[1]=vaddr[29:21]`,
  `VPN[0]=vaddr[20:12]`, offset `vaddr[11:0]` (9+9+9+12).
- Physical addresses are 40 bits. Leaf `PPN = pte[37:10]` (28 bits), so
  `PA = PPN << 12 | offset`. `pte[53:38]` must be zero; a non-zero field is a
  reserved-PTE fault. This is the Sv39 PTE layout extended by one physical
  bit (Sv39's `PPN[2]` is `pte[36:28]`; `pte[37]` is otherwise reserved).
- All PTEs and page tables are little-endian: each PTE is **8 bytes**, so
  512 entries occupy a full 4 KiB page and entry `i` is at `base + 8*i`.

### 2.2 `satp`

```
satp[63:60] MODE      8 = Sv39; 0 = bare; other values fault
satp[59:44] ASID      9-bit address-space ID; tags the TLB/PWC (MMU v2)
satp[43:0]  root PPN  root PA = PPN << 12
```

The implemented physical width is 40 bits, so only root PPN bits `[27:0]` are
used and `satp[43:28]` must be zero; otherwise every request faults. The root
table must be 4 KiB aligned (it is, by construction). Bare mode
(`MODE=0`) and `io.enable=0` return `PA = VA[39:0]`; no canonical check is made
in bypass. The ASID does not change a translation by itself — the root PPN
selects the page tables — but it separates TLB/PWC entries, so switching to
another ASID does not alias another address space even without a flush. Reusing
an ASID for a *different* address space requires `MMU_FLUSH_ASID` (or a
flush-all) after the page-table update.

### 2.3 PTE format

| Bits | Field | Meaning |
|---|---|---|
| 0 | V | valid |
| 1 | R | readable leaf |
| 2 | W | writable leaf (`W=1,R=0` is reserved and faults) |
| 3 | X | executable leaf |
| 4 | U | user page; enforced against `MmuReq.user` (see 2.4) |
| 5 | G | global mapping: matches every ASID and survives flush-by-ASID |
| 6 | A | accessed; required for every access |
| 7 | D | dirty; required for writes |
| 9:8 | RSW | ignored |
| 37:10 | PPN | 28 bits; `pte[53:38]` must be zero |
| 63:54 | — | ignored (N/PBMT/reserved) |

A PTE with `R=X=0` is a non-leaf pointer (`V=1` required). A PTE with `R=1`
or `X=1` is a leaf. `A`/`D` follow the implemented **fault-and-software-manage
policy**: they are checked but **not updated by hardware**. A missing `A`, or a
missing `D` on a write, faults with code 7; the software page-table manager
sets the bit, shoots the ASID down (`MMU_FLUSH_ASID`) and retries. The RTL and
the reference model (`tests/test_mmu_model.py`) implement exactly this policy;
there is no PTE write path in the walker. `U` is enforced against the requester
and `G` makes the mapping global (see 2.4/2.6).

### 2.4 Walk and leaf rules

Start at `a = satp PPN << 12`; for `i = 2,1,0` read the 8-byte PTE at
`a + VPN[i]*8`:

1. `V=0` → invalid PTE.
2. `W=1,R=0` → reserved.
3. `pte[53:38] != 0` → reserved (physical address out of range).
4. Leaf (`R|X`): check the privilege (`U`) first, then the access rights,
   then `A`/`D`, then form the PA; the TLB is filled and the response
   returned. Privilege: U-mode may only use U pages (`!U` is
   `FAULT_PRIVILEGE`); S-mode may only execute S pages and may load/store a U
   page only when `sstatus.SUM=1`. An execute-only page is readable by a load
   only when `sstatus.MXR=1`.
   - level 1 (2 MiB): `pte[18:10]` must be zero.
   - level 2 (1 GiB): `pte[27:10]` must be zero.
   - violation → misaligned-superpage fault.
5. Non-leaf: level 0 is a reserved encoding (fault); otherwise
   `a = PPN << 12` and continue.

A 1 GiB leaf is accepted by this implementation and covered by the tests; the
standalone MMU follows the 1G-leaf requirement.

### 2.5 Fault codes

`MmuResp.faultCode` is a detailed code. The CU integration maps any non-zero
code to the ISA page fault (`docs/01-isa.md` §13, code 3), so a kernel does not
observe the distinction on `WgDone`; the detailed code is exported for
verification/debug on `MMU_FAULT`.

| Code | Name | Cause |
|---|---|---|
| 0 | none | success |
| 1 | non-canonical | `vaddr[63:39]` is not a sign extension of bit 38 |
| 2 | invalid PTE | `V=0` at any level |
| 3 | permission | load without R, store without W, exec without X |
| 4 | reserved | `W=1,R=0`, non-leaf at level 0, `pte[53:38]!=0` |
| 5 | misaligned superpage | 2/1 GiB leaf with low PPN bits set |
| 6 | bad satp | unsupported MODE, or root PPN outside the 40-bit PA |
| 7 | A/D | `A=0`, or `D=0` on a write |
| 8 | privilege | U-mode on a supervisor page, or S-mode on a U page without SUM (exec of a U page always faults in S-mode) |

### 2.6 Memory port behaviour for walks

The walker issues **line reads** (`io.mem.req.bits.write=0`) at the 64-byte
line containing the PTE (`Cat(pteAddr[39:6], 0)`), then selects
`resp.data[64*pteAddr[5:3] +: 64]`, i.e. PTEs are packed in little-endian
order within the line (`PTE0` at line bytes 0..7). The memory system must
return the line containing the requested address for an aligned read, exactly
as `L1D`/`L2` already do. Since the G4 L2 integration the walker master joins
the same merged arbiter and its line reads allocate in the shared L2, so
repeated walks over the same page-table line hit there. A walk needs 1–3 line
reads. The page-walk cache (8 entries, fully associative, keyed by
`(ASID, 40-bit PTE address)`; a global PTE matches every ASID) and the TLB
(32 entries, fully associative, 4 KiB/2 MiB/1 GiB tags, caching `ASID`, `G`,
`U`, `R/W/X` and `A/D`) remove most of them. The TLB re-checks privilege,
permissions and `A/D` on a hit.

Shootdown semantics and ordering (MMU v2):

- `MMU_FLUSH` (`io.flush`) clears **every** TLB/PWC entry, including global
  ones. Use it for an address-space teardown or when in doubt.
- `MMU_FLUSH_ASID` (`io.flushAsid` + `io.flushAsidVal`) clears only the
  **non-global** entries of that ASID (SFENCE.VMA-with-`rs2` semantics).
  Global mappings from other ASIDs stay resident.
- Both pulses increment an internal flush epoch. A walk accepted before the
  flush does not refill either array afterwards, so a shootdown cannot be
  undone by a late fill. The response of that in-flight walk still carries the
  pre-flush translation, so the CU must be quiescent (or the translation
  discarded) across a mapping change. `io.req.ready` is held low during the
  flush cycle, so no lookup races the clear.
- Software order for a mapping change: (1) write the new PTE, (2) make the
  write visible to the walker (a device/L2 fence at the boundary),
  (3) `MMU_FLUSH_ASID` for the owning ASID, (4) resume work. For a `satp`
  change, write `SATP_LO`/`SATP_HI` (the ASID is in `SATP_HI[27:12]`) only
  while the GPU is idle, then either rely on the ASID tag (new address space)
  or flush.
- The CU integration pulses `flush` from `MMU_FLUSH` and `flushAsid` from
  `MMU_FLUSH_ASID`; both require a quiescent GPU (after a fence). `MMU_FLUSH`
  also clears the sticky `MMU_FAULT.VALID`.

## 3. Integration into the CU/L1 path (implemented)

### 3.1 `AuroraConfig.useMmu`

`useMmu: Boolean = false`. `false` leaves the original physical path in the
standalone GPU build: `SIMTCore` forms the same 40-bit address, `ComputeUnit`
has a two-input memory arbiter, and no MMU registers or walker master are
elaborated. `SoCGen` sets `useMmu=true` for the RV32I SoC so the `SOC_MMU`
firmware mode can exercise translation; the other SoC firmware modes still
run with `MMU_ENABLE=0` (bypass `PA = VA[39:0]`).

### 3.2 Data path (`SIMTCore`)

- The LSU latches the full 64-bit virtual address of every global memory
  instruction in `memVaddr(l)` (line 8 of the memory class in
  `docs/01-isa.md`: `LDG`, `STG`, `LD`, `ST`). `LDS`/`STS` (shared memory) and
  `LDC` (constant bank) never reach the MMU.
- Per-lane state machine: `sMem` issues one translation (`MmuReq`) when the
  lane is a global access and `xlValid=0`; `sXlate` waits for `MmuResp` and
  latches `xlPaddr`, then returns to `sMem`, which issues the `L1D` request
  with the physical address. `xlValid` is cleared after each lane so a page
  mapping change between accesses is re-walked once the TLB is flushed.
- On `fault=1` the core sets the ISA page fault (`faultReg=1`,
  `faultCodeReg=3`), retires the issuing warp (`active(w) := 0`) and records
  the detailed code, the faulting virtual address and the access type
  (`write`) in a per-launch sticky `MmuFault` bundle. `WgDone.fault/faultCode`
  carries ISA code 3 to the command processor/host.
- Translation is per lane and serialised, matching the existing one-lane-per-
  transaction LSU; other warps keep running through their own `sIdle` slots.
  A TLB miss stalls only the issuing warp.
- 64/128-bit global accesses (`LDG`/`STG` with `typ=6/7`) are supported: the
  LSU translates the lane's base virtual address once and then issues the
  aligned 32-bit word transactions (`memWord = 0..words-1`) at the translated
  physical address plus `4*memWord`.  A naturally aligned 8/16-byte access
  cannot cross a 4 KiB page, so one translation covers every word.  The
  per-word re-walk only re-reads the same translation (the TLB normally hits);
  misaligned wide accesses fault with `MISALIGNED_ACCESS` before translation.

### 3.2.1 Instruction fetch (G4.4b, partial)

- `pc` is virtual everywhere: branch targets, `pc+8`, `pcHist` and debug all
  keep the 32-bit code address. On a fetch, the core issues `MmuReq` with
  `vaddr=zeroExtend(pc)`, `exec=1`, `write=0`, `user=MMU_PRIV[0]`, then waits
  in the added `sIFXlate` state.
- The response's physical address is latched in `ifPaddr`; the L1I request
  carries it on `ICacheReq.paddr`. The L1I indexes, tags, fills and counts
  hits by `paddr` (`pc` remains in the request only for debug).
- A response with `fault=1` sets ISA fault 3, latches `MmuFault` with
  `exec=1`, deactivates every lane/region (kernel abort) and returns to
  `sIdle`. `faultReg` is added to the warp-ready mask so a faulting kernel
  cannot fetch again.
- The L1I has a `flush` input and a fill epoch. `ComputeUnit` asserts it on a
  host MMU flush/shootdown and on a launch while translation is enabled, so
  code rewritten at the same PA cannot be served from a stale line; an
  in-flight pre-flush fill is not allowed to re-validate.
- With `MMU_ENABLE=0` the core bypasses translation and drives
  `paddr=zeroExtend(pc)` exactly as the pre-MMU path did. With
  `useMmu=false` no fetch-MMU ports or state are elaborated.

Limits: only the low 32 bits of `codeAddr + entryPc` form the VA; the 33rd and
higher bits are zero. The fetch stream shares the per-CU MMU/walker with the
LSU; there is no separate fetch uTLB, no shared GPU MMU/PASID, no two-stage
translation and no remote/device shootdown. The L1I is physically tagged but
not coherent: a code rewrite requires the launch/flush path above.

### 3.3 Memory arbitration

The CU has one MMU port shared by the LSU and instruction fetch:

```scala
val mmuArb = Module(new MmuPortArbiter)   // single outstanding, round robin
core.io.mmuReq.get    <> mmuArb.io.dataReq
mmuArb.io.dataResp    <> core.io.mmuResp.get
core.io.ifMmuReq.get  <> mmuArb.io.ifReq
mmuArb.io.ifResp      <> core.io.ifMmuResp.get
mmuArb.io.mmuReq      <> mmu.io.req
mmu.io.resp           <> mmuArb.io.mmuResp
```

The arbiter owns one `busy`/owner register and alternates priority between the
two ports. It accepts exactly one request at a time, buffers the `MmuResp` for
the owner, and asserts that a second request cannot be accepted while one is
outstanding. Fetch therefore adds latency but cannot starve the LSU (or vice
versa).

`MmuArbiterSpec` drives both ports with `valid` held high for 128 rounds. The
MMU accepts one request per three-cycle round trip (accept, buffered response,
owner consume) and the selected owner must alternate Data/If/Data/...; the
test asserts that exactly one port is selected per cycle, the response is
routed only to that owner, every owner differs from the previous one, and the
final data/fetch service counts are 64/64. This covers sustained contention
that the earlier one-request-each directed test did not.

`ComputeUnit` exports the walker as a second memory master:

```scala
val mmuMem = if (c.useMmu) Some(new AuroraMemPort(c)) else None  // walk lines
// inside the CU: mmu.io.mem <-> io.mmuMem (field-by-field; both are masters)
```

`AuroraTop` sizes its primary arbiter as

```scala
val cuMasters = if (c.useMmu) 2 * c.numCU else c.numCU
val arb = Module(new MemArbiter(c, cuMasters + 8))
// CU data/instruction, optional CU walkers, then CP data (`cp.io.mem`),
// MCU data, rasterizer, ROP, MCU IOMMU walkers, assembler and the A1a
// CP-VM walker (`cp.io.mmuMem`); arb.io.out feeds the L2
```

so the walker traffic shares the existing `io.mem` interface: **no new
top-level port**, and since G4 it also shares the L2 with the CUs, CP, MCU and
graphics blocks. The A1a CP-VM walker adds one more input to the same
arbiter, so its PTE line reads also allocate in the shared L2. `MemArbiter`
enforces one outstanding request per master,
which is exactly the walker's contract, and its round-robin width bug for
`n=3` was fixed as part of the earlier integration (the old `(rr + i.U) % n`
wrapped in the `rr` width and could omit a requester, deadlocking the walker).

### 3.4 What is and is not translated

| Access | Translated? | Notes |
|---|---|---|
| `LDG`/`STG`/`LD`/`ST` | yes | per lane, before the L1D request; L1D tags/indexes stay physical |
| instruction fetch | yes (G4.4b) | when `useMmu` and `MMU_ENABLE=1`; `pc` stays virtual, L1I indexes/tags/fills by translated PA; 32-bit code VA only |
| `LDS`/`STS` | no | per-CU shared SRAM, 15-bit offset |
| `LDC` | no | constant bank base comes from the launch descriptor |
| CP ring fetch, packet header/payload line fetch, descriptor read, `TIMESTAMP` write | yes (A1a/A1b) | per active context when `ptEnable=1`; walks on `cp.io.mmuMem` through the shared L2; `ptEnable=0` stays physical identity |
| rasterizer vertex/fragment/count, ROP framebuffer/depth/stencil/resolve/clear/query, primitive-assembler index/vertex/triangle/TV/count | yes (A4a/A1e, §3.8) | per active CP context when `ptEnable=1`; legacy host graphics path uses `MMU_ENABLE`/`SATP` or stays physical at reset; all auxiliary graphics buffers share the same three-port translator; walks on `gfx.io.mmuMem` (or the shared hierarchy) |
| independent async DMA/copy (outside the CP copy/fill command) / scanout / texture auxiliary state | no | outside this increment; copy/fill commands use the CP-VM path |

When translation is disabled (`MMU_ENABLE=0`) or `useMmu=false`, instruction
fetch keeps the original physical/identity path (`PA = zeroExtend(pc)`), so
the standalone simulator remains bit-identical. Because the SoC ROM/SRAM code
window is identity-mapped by the firmware, both the identity and the remapped
code launch are covered in `--mmu` (see §4).

### 3.5 MMU CSR window (`AuroraTop`)

Broadcast to all CUs; 32-bit little-endian registers. The v2 additions are
`MMU_PRIV` at the free slot 0x01dc and `MMU_FLUSH_ASID` at 0x01fc.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| 0x01dc | `MMU_PRIV` | RW | bit0 user (1 = U-mode), bit1 `sstatus.SUM`, bit2 `sstatus.MXR` |
| 0x01e0 | `MMU_ENABLE` | RW | bit0: 1 = translation active; `SATP.MODE` selects Sv39/bare |
| 0x01e4 | `SATP_LO` | RW | `satp[31:0]` (root PPN in `[27:0]`) |
| 0x01e8 | `SATP_HI` | RW | `satp[63:32]`; MODE is bits `[31:28]` (8 = Sv39), ASID is bits `[27:12]` (`satp[59:44]`) |
| 0x01ec | `MMU_FLUSH` | W1P | one-cycle flush to every CU's TLB/PWC; also clears `MMU_FAULT.VALID` and the per-CU fault record |
| 0x01f0 | `MMU_FAULT` | RO | bit0 VALID; bits `[15:8]` detailed MMU code; bit16 access was a write; bit17 access was an instruction fetch (`exec`); bits `[31:24]` ISA fault code reported on `WgDone` (3 for a page fault) |
| 0x01f4 | `MMU_FAULT_ADDR_LO` | RO | faulting virtual address `[31:0]` |
| 0x01f8 | `MMU_FAULT_ADDR_HI` | RO | faulting virtual address `[63:32]` |
| 0x01fc | `MMU_FLUSH_ASID` | W | flush the non-global TLB/PWC entries of `wdata[8:0]` (global entries stay) |

The first page fault after a flush is latched; `MMU_FLUSH` clears `VALID` (the
code/address registers keep the last fault for post-mortem inspection). The
host must program `SATP`/`MMU_ENABLE`/`MMU_PRIV` and pulse `MMU_FLUSH` or
`MMU_FLUSH_ASID` while the CUs are quiescent. `MMU_PRIV` is a per-CU execution
mode, not a per-warp field; a kernel runs entirely in one mode.

### 3.6 Per-context page tables (G7.2 first increment)

The G7 hardware CP now carries a page-table record per ring context:
`ptSatp` (MODE/ASID/root PPN), `ptEnable` and an 8-bit `ptVmid`. The host
programs the selected context through `CP_CTX_PT_ENABLE`, `CP_CTX_PT_SATP_LO`,
`CP_CTX_PT_SATP_HI` and `CP_CTX_PT_VMID` (BAR0 `0x13b0..0x13bc`, see
[`cp-abi.md` §9.4](cp-abi.md#94-per-context-bar0-register-bank-135013ac)); the
MCU sees the same state at aperture offsets `0xd8..0xe4`. Context 0 resets to
`ptEnable=0`, `ptSatp=0`, which is the legacy physical-address path.

When a hardware ring is enabled and at least one context has `ptEnable=1`,
the CP owns the CU MMU address space: `AuroraTop` muxes the executing
context's record onto every CU's `mmuCfg` instead of the global `MMU_*`
window. The mux uses the CP scheduler's `curCtx`, which changes in the idle
state before the incoming context's first header is fetched, so the
satp/enable are stable before any command can launch. Otherwise (all rings
disabled, or no context requests translation) the legacy global window is
still in effect; `--mmu`, the host-path tests and a single-ring driver that
used `MMU_ENABLE` with the CP are unchanged.

Switch rule: the TLB and page-walk cache are ASID-tagged, so cached entries
are reusable exactly while their ASID is still bound to the satp that filled
them. The CP keeps a small direct-mapped ASID→satp shadow. A hit (the incoming
ASID is still bound to the incoming satp) needs no maintenance; a miss (same
ASID repointed at a different root, first use of that ASID, or a shadow
collision) raises a one-cycle `flushAsid` for the incoming ASID before the new
context executes. A collision only adds a safe extra flush, never an alias.
The CP does not issue a full flush, and it cannot fix an ASID the host
repointed behind its back: the host must still use `MMU_FLUSH_ASID` after
changing a page table that an inactive context may have cached.

Isolation property: two contexts may map the same GPU VA to different PAs.
The `--ring-multi` SoC firmware builds two private Sv39 trees, runs the same
`vecadd_mmu` kernel at the same virtual addresses in contexts 0 and 1, and
checks each C buffer against its own A page. The second context deliberately
reuses ASID 3 with a different root, which only works if the CP shoots the
incoming ASID down. A follow-up stage invalidates one context's A leaf: that
context faults with ISA code 3 at its head, while the other context drains and
its output is correct. Evidence is published in the ring evidence block
(offsets `54..71`).

**Still open (not in this increment):** the MMU remains per-engine, so a large
GPU would need a shared GPU MMU/TLB hierarchy with device TLB shootdown; there
is no two-stage (first-level + second-level) translation, no remote/IOMMU
shootdown, no per-context U/S mode (the global `MMU_PRIV` still applies), and
no full context save/restore of RF/shared/scoreboards. The CP only switches at
command boundaries and issues flush-by-ASID (not a full flush) on root/ASID
changes; a driver that needs a flush-all can use `MMU_FLUSH` or the A1a
`CP_VM_FLUSH` control. `ptVmid` is stored and visible but not consumed by the
walker.

### 3.7 CP-side unified virtual memory (A1a)

The A1a increment closes the command processor's physical-address gap while
keeping context 0's legacy ABI byte-for-byte physical:

- **Block:** `CommandProcessor` instantiates the shared Sv39 `MMU` as the
  `CpVMU` module with `satp`/`enable` from the active context's
  `CP_CTX_PT_*` record. Logical CP accesses (ring header line, 32-byte
  descriptor granule, `TIMESTAMP` destination) issue an `MmuReq` and only the
  translated physical address reaches `cp.io.mem`. The walker's PTE reads use
  `cp.io.mmuMem`, wired into `AuroraTop`'s `MemArbiter`/L2 stream (no new
  top-level port, no host shortcut). `ptEnable=0` bypasses the unit on the
  original physical FSM path, so legacy cycles are unchanged.
- **Request policy:** supervisor data accesses (`user=0`, `exec=0`) with
  `SUM=1`, `MXR=0`. Reads require `R`; writes require `W`; `A` is required and
  `D` on writes. `A`/`D` remain fault-and-software-manage. The 40-bit CP VA is
  zero-extended into the 64-bit Sv39 container, so bit 39 set is
  non-canonical (code 1).
- **TLB policy:** the CP-VM unit has its own 32-entry TLB and 8-entry PWC,
  ASID-tagged with `G` support. The CP's 16-entry ASID→satp shadow checks the
  incoming context; a same-ASID root change/first use raises `flushAsid` for
  both CP-VM and the CU MMUs before the first command, while stable/different
  ASIDs reuse tagged entries without a shootdown. Explicit `CP_VM_FLUSH` /
  `CP_VM_FLUSH_ASID` (and legacy `MMU_FLUSH` / `MMU_FLUSH_ASID`) provide
  host-requested shootdown after PTE updates under an unchanged root/ASID.
  Details are in [`cp-abi.md` §1.2.1/§9.7](cp-abi.md#121-cp-side-page-table-translation-a1a).
- **Faults:** distinct CP fault codes `0x49` (ring fetch), `0x4a` (descriptor
  read), `0x4b` (`TIMESTAMP` write), with the detailed walker code in
  `CP_CTX_FAULT_INFO[24:17]`, faulting VA in `CP_CTX_FAULT_ADDR_*`, access
  load/store in `CP_CTX_FAULT_INFO.access`, and the command opcode evidence.
  A fault does not advance the head, issues no physical data access, affects
  only that context and is cleared by `clearFault`/`reset`. CU MMU faults
  remain separate in `MMU_FAULT`/`CU_FAULT`.
- **Evidence:** the free MMIO window `0x1600..0x1633`
  (`CP_VM_REQUESTS`, `CP_VM_TLB_HITS`, `CP_VM_TLB_MISSES`, `CP_VM_WALKS`,
  `CP_VM_WALK_LINES`, `CP_VM_FAULTS`, `CP_VM_FLUSH_ASID_COUNT`,
  `CP_VM_FLUSH_ALL_COUNT`, `CP_VM_LAST_FAULT_*`, `CP_VM_FLUSH`,
  `CP_VM_FLUSH_ASID`) is checked by `tests/test_host_regs.py`.
- **Firmware/MCU:** context 0 remains physical so existing firmware ring code
  works unchanged; the MCU aperture already exposes `CP_CTX_PT_*`/`CP_CTX_SEL`
  if firmware wants to program a translated context.
- **Evidence runs:** `tests/cp/run_vm.sh` (directed, PASS: 0 failures, 926
  cycles, 49 walk lines, 5 flush-asid pulses) and
  `python3 tests/run_cpvm_sim.py --sim build/obj_dir/aurora_sim` (full RTL,
  PASS: vecadd 32/32, ctx0 req=6 hit=3 miss=3 walks=3 lines=5, ctx1 same-VA
  private root, ctx2 fault `0x49`/code 2 + recovery). The CP unit bench stays
  at 131 cycles (physical context 0 unchanged); the multi-context bench grew
  from 1344 to 1480 cycles because its phase-11 translated contexts now
  actually walk identity page tables.

**A1b packet rings** use this same translation path for packet header and
payload line fetches (tested in `tests/cp/run_pkt.sh` and
`tests/run_packet_sim.py`). No separate packet TLB exists; it shares `CpVMU`
with legacy CP metadata traffic.

**Remaining A1a-adjacent gaps at that increment (later closed by A1d/A4a):**
no shared GPU MMU/TLB hierarchy across engines (A1d opt-in landed); no ATS/PRI
or device-TLB shootdown; no two-stage translation; no DMA/copy-engine
translation (rasterizer/ROP translation landed in A4a/A1e below); no
packet-stream ring mode (A1b) or dedicated queue engines (A1c); VMID is a
software tag not yet consumed by the walker in per-engine builds; and CU/CP
TLB shootdown still requires software coordination after a PTE update under an
unchanged root/ASID.

### 3.8 Graphics memory translation (A4a/A1e)

`GfxMemTranslator` (`hw/src/main/scala/aurora/GfxMemTranslator.scala`) is the
single translation enforcement point for the DrawEngine/ROP graphics memory
path. It sits in `AuroraTop` between the rasterizer, ROP and primitive
assembler slave line ports (`in(0)=rasterizer`, `in(1)=ROP`,
`in(2)=primitive assembler`) and the arbiter's three graphics master slots:

- **Physical reset/default path.** With `enable=0` every slave port is a
  combinational pass-through to its physical master port. No state, counter,
  walker master or latency is added, so the legacy graphics cycle/behaviour
  contracts and the default `ptEnable=0` context are unchanged.
- **Per-context opt-in.** With the CP ring path active, `enable`, `satp`,
  `vmid`, `context` and `engine` come from the executing context's existing
  `CP_CTX_PT_ENABLE/SATP_LO/SATP_HI/VMID` record (the same record used by the
  CP-VM unit and CU MMUs), with `context = CP_CTX_ACTIVE`. Mixed rings work:
  a physical context keeps bypass while a translated context translates.
  With the legacy host graphics path (`CP_ENABLE=0` all contexts) the existing
  global `MMU_ENABLE`/`SATP_LO/HI`/`SH_MMU_VMID` window opts in (reset
  `MMU_ENABLE=0` remains physical). The translator is always elaborated in
  the default build, independent of `useMmu`, and does not change the CU
  translation configuration.
- **Coverage.** Every line request on those three ports is translated:
  rasterizer vertex fetch, fragment writes and fragment-count store; ROP
  fragment reads, colour/depth/stencil reads and writes, MRT/resolve/clear,
  early-Z compaction/count, occlusion-query read-modify-write and all
  auxiliary base addresses; primitive-assembler index fetch, vertex-record
  fetch, triangle/transformed-vertex writes and primitive-count store. There
  is no untranslated auxiliary graphics buffer outside this enforcement
  point. The CP's `QUERY_BEGIN` zeroing stores the **logical** query address
  in `queryAddr` so both CP and ROP translate it consistently.
- **Privilege/permissions.** Graphics requests are supervisor data accesses
  (`user=0`, `exec=0`, `SUM=1`, `MXR=0`) using the same Sv39 TLB/PWC/walker,
  `G`/ASID/VMID/global tags, A/D fault-and-software-manage policy and
  superpage rules as §1–§2. One translator request is outstanding at a time,
  accepted round-robin across the three ports; a translation hit/miss follows
  the same walker latency rules as the CP-VM unit. `enable=1` with
  `satp.MODE=0` is bare/bypass through the Sv39 unit; any other non-Sv39
  mode faults code 6.
- **Flush policy.** The same shootdown sources as the CP/CU path feed the
  graphics TLB: `CP_VM_FLUSH`/`CP_VM_FLUSH_ASID`, legacy
  `MMU_FLUSH`/`MMU_FLUSH_ASID`, `SH_MMU_FLUSH_ALL/ASID/VMID` in shared builds,
  and the CP's automatic same-ASID root-change flush. The per-context ASID
  shadow therefore isolates two contexts using the same VA with different
  roots; an explicit flush is required after a PTE update under an unchanged
  root/ASID. `flush`/`flushAsid` propagate the walker epoch rule so an
  in-flight walk cannot refill a stale entry.
- **Fault containment and evidence.** A translation fault suppresses the
  physical request and pulses the owning block's `memFault` input; the block
  stops with its translation-fault code 4 and `DrawEngine` maps it to CP
  fault `0x5c` (`CpFault.GfxVm`), leaving the context head unadvanced. The
  sticky first fault is latched in the `GFX_VM_*` host window
  (`0x1f00..0x1f37`):

  | Offset | Name | Access | Meaning |
  |---|---|---|---|
  | `0x1f00` | `GFX_VM_REQUESTS` | RO | graphics line requests accepted for translation (`enable=1` only) |
  | `0x1f04` | `GFX_VM_TLB_HITS` | RO | graphics TLB hits |
  | `0x1f08` | `GFX_VM_TLB_MISSES` | RO | graphics TLB misses that entered the walker |
  | `0x1f0c` | `GFX_VM_WALKS` | RO | graphics page-walk sequences started |
  | `0x1f10` | `GFX_VM_WALK_LINES` | RO | graphics PTE line reads (`mmuMem` / shared walker) |
  | `0x1f14` | `GFX_VM_FAULTS` | RO | graphics translation faults delivered |
  | `0x1f18` | `GFX_VM_FLUSH_ASID_COUNT` | RO | graphics flush-by-ASID pulses |
  | `0x1f1c` | `GFX_VM_FLUSH_ALL_COUNT` | RO | graphics flush-all pulses |
  | `0x1f20` | `GFX_VM_LAST_FAULT_CODE` | RO | bit8 valid, `[7:0]` detailed walker code (0..8) or 9 = unsupported graphics attribute, bit9 write, `[11:10]` engine (0 rasterizer, 1 ROP, 2 assembler), `[19:12]` CP context |
  | `0x1f24` | `GFX_VM_LAST_FAULT_ADDR_LO` | RO | faulting virtual address `[31:0]` |
  | `0x1f28` | `GFX_VM_LAST_FAULT_ADDR_HI` | RO | faulting virtual address `[63:32]` |
  | `0x1f2c` | `GFX_VM_LAST_FAULT_TAGS` | RO | `[8:0]` ASID, `[16:9]` VMID, `[21:17]` context, `[23:22]` engine |
  | `0x1f30` | `GFX_VM_FAULT_CLEAR` | W1P | bit0: clear sticky `valid` (code/address/tags retained for post-mortem) |
  | `0x1f34` | `GFX_VM_SHARED_FAULT_COUNT` | RO | shared-hierarchy graphics fault count (0 in per-engine builds) |

  `GFX_VM_FAULT_CLEAR` (or a flush-all pulse) clears `valid` while retaining
  the post-mortem fields; recovery is repair the PTE, pulse
  `CP_VM_FLUSH_ASID`/`MMU_FLUSH_ASID` (or the shared flush), clear the CP
  fault and retry. The physical pixel/fragment output is not modified on a
  fault (the blocked write never reaches memory).
- **Shared GPU MMU (`sharedMmu=true`).** In the opt-in shared build the
  translator has no private MMU; it sends `SharedMmuReq` with
  `engine=2 (Graphics)`, the active context's satp/vmid/context, to an extra
  `SharedMmu` client port, and its `GFX_VM_*` TLB/walk counters come from that
  port. Graphics entries share the central 64-entry TLB/16-entry PWC with CP
  and CUs, are invalidated by the same drain-and-broadcast shootdowns, and
  shared fault attribution includes `faultGraphics` (and the `GFX_VM_*`
  evidence record). Per-engine builds keep the private `GfxVMU` instance.
- **Loud rejection / unsupported combinations.** Sv39 translation is
  line-oriented (64-byte request granularity); there is no 128-bit graphics
  translation attribute, vector-memory attribute or second-stage attribute in
  this contract. An `atomic` sideband on a graphics line request is rejected
  loudly with translator code 9 and no physical request, reserved PTE bits
  fault code 4, noncanonical 40-bit VAs fault code 1, and unsupported `satp`
  MODE faults code 6. The CU constant bank (`LDC`) and kernel code/data use
  the CU MMU path (`useMmu=true`) or remain physical in the default build;
  they are not silently treated as translated graphics buffers. Graphics
  request line granularity also means no partial-width/per-lane attributes
  are accepted.
- **Physical-visibility boundary.** Graphics translation changes only the
  physical address used by the rasterizer/ROP/assembler line ports; L2
  coherence/host-write ordering, the ROP/Rasterizer output data layout, the
  1x/4x/8x MSAA fields and all existing graphics pipeline outputs are
  unchanged.

**Evidence (measured on `feature/ropmmu`):**
`tests/gfx_vm/run_gfx_vm.py` is the directed translator bench PASS in 23.97 s
(`cycles=185 requests=9 hits=1 misses=6 walks=6 lines=16 faults=3
flushAsid=4 flushAll=3 walkerLines=16`: bypass, translated
raster/ROP/assembler reads/writes, same-VA root isolation, leaf remap +
flush-by-ASID, code-2 invalid-PTE fault/no physical write/clear/repair
recovery, code-9 unsupported atomic attribute and code-6 bad-satp rejection).
`tests/run_gfxvm_sim.py` is the full-RTL default-simulator test PASS in
228.75 s: physical context 0 baseline (`ptEnable=0`), three translated
contexts with private roots mapping the same VAs to private physical pages,
automatic same-ASID shootdown, explicit leaf remap + flush, rasterizer
vertex-read invalid-PTE fault (code 2, `vfault_info=0x2102`) and ROP
colour-write permission fault after the colour-line read (code 3, write=1,
`wfault_info=0x2703`) with exact `GFX_VM_*` VA/access/context/ASID/VMID/
engine evidence, head preservation, no physical output mutation,
`GFX_VM_FAULT_CLEAR` + PTE repair + flush + `clearFault` recovery, and a raw
legacy-host indexed assembler/raster/ROP index/vertex/triangle/TV/count/
colour/depth/stencil job byte-identical to the physical baseline
(`raw_gfx_req=586`, `phys_frags=8 query=8`, `c1_gfx_req=78 walk=6 lines=8`).
`tests/shared_mmu/run_shared_mmu.py` PASS in 29.66 s covers the shared
hierarchy graphics engine class: 29 requests, hits=9, misses=20, walks=20,
PWC hits=20, walk lines=40, faults=7 (CP=2, CU data=3, CU fetch=1,
graphics=1), with a graphics TLB hit from a compute-filled entry and a
graphics-attributed fault (`faultGraphics=1`). A context reset/clear while a
CP-VM or shared-MMU translation request is in flight now drains the orphan
response instead of wedging the single-response unit. Default physical
contracts and the ROP 1x/4x/8x unit bench remain green (smoke 1,018 / 6,138 /
3,066 cycles; G3 `g3_dual_mem` 297 grid cycles / `max_pending=2`; ROP
120/120 directed + 100/100 random).

## 4. SoC firmware test (`SOC_MMU`)

`sw/soc/main.c` built with `-DSOC_MMU` (produced by `make -C sw/soc` as
`build/soc/soc_mmu.bin`):

1. Builds three 4 KiB tables at PA `0x0005_0000` (root), `0x0005_1000`
   (level 1), `0x0005_2000` (level 0):
   `root[0]` is a **1 GiB identity leaf** for VA `[0, 1 GiB)` → PA
   `[0, 1 GiB)` (covers firmware, GPU code, data buffers and the tables
   themselves); `root[1]` → L1; `l1[0]` → L0; `l0[0]` is a 4 KiB leaf
   `VA 0x4000_0000 → PA 0x0001_0000` (A) and `l0[1]` is a 4 KiB leaf
   `VA 0x4000_1000 → PA 0x0001_1000` (C). `l0[3]` maps the remapped fetch
   window `VA 0x4000_3000 → PA 0x0004_0000` (the code page). `l0[4]`/`l0[5]`
   map the G4.4c two-warp buffers `VA 0x4000_4000 → PA 0x0001_5000` (A) and
   `VA 0x4000_5000 → PA 0x0001_6000` (C). `A`/`D` are pre-set.
2. Sets `SATP_HI = 8 << 28`, `SATP_LO = 0x50`, `MMU_ENABLE = 1`, `MMU_FLUSH = 1`.
3. Copies `vecadd_mmu.s` to `0x4_0000` and launches it with the usual launch
   registers. The kernel reads A through the remapped VA, reads B through the
   identity leaf, and writes C through the remapped VA.
4. Verifies `C[i] == 4*i + 7` physically and that `MMU_FAULT.VALID == 0`.
5. Runs `mmu_fault.s`, which loads from the unmapped VA `0x4000_2000`, and
   checks `STATUS.FAULT`, `MMU_FAULT = 0x0300_0201`
   (ISA 3, invalid PTE 2, read, valid), the faulting address
   `0x4000_2000`, and that `MMU_FLUSH` clears `MMU_FAULT.VALID`.
6. MMU v2 stage (`MMU CTX OK`): builds a second context B at
   `0x0005_3000..0x0005_5000` (`root_b[0]` identity 1 GiB leaf,
   `root_b[1] → l1_b → l0_b`) whose `VA 0x4000_0000/0x4000_1000` leaves point
   at PA `0x0001_2000`/`0x0001_3000`. With context A (ASID 0) warm, it
   switches `SATP_HI/LO` to ASID 1/root B **without flushing** and re-runs
   vecadd: an ASID-blind TLB would keep A's translations and leave context
   B's C page at its sentinel. It switches back to ASID 0 without a flush and
   re-runs, then repoints context B's A leaf at `0x0001_4000`, issues
   `MMU_FLUSH_ASID=1`, and re-runs to show the new mapping is observed (a
   stale ASID-1 entry would still read the old page).
7. Sets `U` on the identity leaf and the two remapped leaves, sets
   `MMU_PRIV.USER`, and runs vecadd in U-mode (passes). It then clears USER
   (S-mode, SUM=0) and expects `STATUS.FAULT` with
   `MMU_FAULT = 0x0300_0801` (ISA 3, privilege 8, read, valid) and a faulting
   VA in the A page. The code/B identity leaf is kept supervisor for this
   stage (only the data leaves are U), so the first fault is the intended data
   access. With `MMU_PRIV.SUM=1` the same U pages become accessible
   again. The final PTE words are restored to the supervisor-only base layout
   for the TB check.
8. G4.4b instruction fetch (`IFETCH OK` / `IFETCH FAULT OK`): launches the
   same vecadd kernel through `VA 0x4000_3000`, which `l0[3]` maps to the code
   page at PA `0x0004_0000`. A fetch path that ignored translation would read
   unmapped SRAM and fail. It then rewrites `l0[3]` and flushes before each of
   four fault launches:
   `X=0` → `MMU_FAULT = 0x0302_0301`; `A=0` → `0x0302_0701`; `V=0` →
   `0x0302_0201`; U code executed in S-mode → `0x0302_0801`. Bit 17 (exec) is
   set and bit 16 (write) is clear in every word; the faulting VA is
   `0x4000_3000`.
9. G4.4c two-warp stage (`MMU 2WARP OK`): with the code leaf back at
   `RX` and the supervisor layout restored, it copies `vecadd_mmu64.s` to
   `PA 0x0004_0000` and launches it at the remapped fetch VA `0x4000_3000`
   with `R_BLOCK=64`. Two 32-lane warps therefore fetch-translate
   independently and each reads 64-element A through `l0[4]`, B through the
   identity leaf, and writes C through `l0[5]`; the per-warp loads/stores and
   fetches contend on the shared `MmuPortArbiter`. The firmware checks all 64
   physical C words (`4*i + 7`), requires no `MMU_FAULT.VALID`, and publishes
   `{0x4733_4401, 64, fence ack, status}` at `0x0000_3060`. The testbench
   re-reads the 64 words through the debug port, checks the evidence block
   and requires the `MMU 2WARP OK` marker.

`tests/soc/soc_tb.cpp --mmu` additionally reads the root/L1/L0 PTE words back
through the debug port and checks them (including `l0[3]`), re-reads the 64
two-warp C words at `0x0001_6000` and the `0x3060` evidence block, and
`tests/test_soc_mmu_layout.py` rebuilds the same image with the independent
Python reference model and checks every translation, including the exec fetch
leaf and the two G4.4c two-warp leaves.

## 5. Deliberate limitations of this increment

- Instruction fetch is translated only when `MMU_ENABLE=1`; the code VA is
  32 bits (`codeAddr + entryPc`), so a kernel must live below 4 GiB. The
  fetch stream uses the shared per-CU MMU/walker, not a dedicated fetch uTLB
  or a shared GPU MMU. There is no two-stage fetch translation (the bounded
  two-stage slice in §9 covers the graphics data ports only) and no
  remote/device fetch-TLB shootdown (the bounded invalidation protocol in §10
  is a later opt-in slice). A code page rewrite is made visible by
  `MMU_FLUSH`/`MMU_FLUSH_ASID` or a launch-time L1I flush, not by hardware
  coherence.
- The ASID is a 9-bit cache tag, not a PASID: there is no per-warp/per-process
  PASID field and no shared GPU MMU (a bounded graphics-path two-stage unit
  landed in §9 without ATS/PRI; the bounded invalidation protocol is in §10). Each CU keeps
  its own TLB/PWC, so a shootdown is broadcast to every CU in the SoC but
  there is no remote/device TLB protocol. G7.2 makes `satp`/`enable` per CP
  context and switches them at command boundaries, but it does not add a
  shared TLB, a PASID table, second-level translation or remote invalidation.
- `A`/`D` use the fault-and-software-manage policy: the walker never writes a
  PTE. The full `MMU_FAULT` detail (code 7) lets a kernel set the bit and
  retry after `MMU_FLUSH_ASID`; the RTL and the reference model agree.
- `MMU_PRIV` (U/S, SUM, MXR) is a per-CU global mode programmed while the GPU
  is quiescent, not a per-dispatch field. A kernel runs entirely in one mode.
- The page-walk cache is per-MMU (per CU), not shared across CUs.
- `satp`/`enable` are no longer only global CSRs: the hardware CP applies the
  active context's record at a command boundary to both the CU MMUs (G7.2)
  and the CP-VM unit (A1a). They are still not per-dispatch descriptor fields,
  the CP only switches at command boundaries, and the host must quiesce a
  context to reprogram its record. Full save and restore of CU/RF/shared/
  scoreboard state is not implemented.
- CP ring/descriptor/`TIMESTAMP` translation is implemented with a per-CP
  TLB/PWC; it is not yet a shared GPU MMU/TLB hierarchy in the default build
  (A1d is opt-in). Rasterizer/ROP and primitive-assembler graphics traffic is
  translated per active context or by the legacy host `MMU_*` opt-in (§3.8),
  but this per-CU slice has no ATS/PRI, remote/device shootdown (bounded
  protocol later in §10), full nested
  two-stage translation on every engine (the bounded graphics data path is in
  §9), independent async DMA/copy-engine master or scanout translation. The CU
  constant bank/kernel code path is covered only by the
  existing CU MMU (`useMmu=true`); in the default build graphics buffers can
  be translated while VS/FS code and constants remain physical identity.
- 64-bit global loads/stores (`LDG.64`, `STG.64`) are not implemented in the
  LSU, so they are not translated.
- Global `ATOM`/`RED` now issue the MMU request with `write=1` (an RMW needs
  write permission, even when a CAS fails) and use the translated physical
  address for the atomic request. Shared `ATOMS` is not translated.
  `LDGSTS`/`LDL`/`STL` do not exist in the CU yet.
- The SoC SRAM is 4 MiB, so the 1 GiB identity leaf effectively wraps above
  the implemented memory; the test only uses the first 4 MiB.
- G4.4c covers contention with a real two-warp launch and a sustained
  both-valid arbiter unit test, but not a fetch-vs-data **fault race** at the
  CU level: both ports can fault in the same window, yet `MMU_FAULT` latches
  only the first fault and the kernel aborts, so a directed race would mostly
  re-test the existing sticky-fault policy. That remains the open item.

### 5.1 gem5 / emulator consistency

This increment changes GPU-MMU RTL and the `satp`/MMU MMIO ABI, not the AISA
instruction set or the golden-vector gate output. The gem5 Aurora model and
the reference AISA emulator do not model GPU page tables at all (no `satp`,
TLB or walker code, and no GPU instruction-fetch translation), so there is no
gem5/emulator page-table or fetch path to update or to keep in sync. The A/D
policy and the fetch permission rules are therefore made consistent between
the two things that *do* model translation: the RTL (`MMU.scala`) and
`tests/test_mmu_model.py`, both fault-and-software-manage. Because no AISA
instruction or golden vector changes, this slice is outside the mandatory
gem5 arch gate; the gate was not run for it and no gem5 evidence is claimed.

## 6. Verification commands

From the repository root:

```bash
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"
python3 tests/mmu/run_mmu.py            # builds the Verilator TB if needed
python3 tests/mmu/run_mmu.py --rebuild  # force RTL + Verilator rebuild
PYTHONPATH=sw:tests python3 -m unittest tests.test_mmu_model tests.test_soc_mmu_layout
PYTHONPATH=sw python3 -m unittest discover -s tests
scripts/build_sim.sh
python3 tests/gfx_vm/run_gfx_vm.py
python3 tests/run_gfxvm_sim.py --sim build/obj_dir/aurora_sim
python3 tests/run_smoke_sim.py
python3 tests/run_g3_sim.py
python3 tests/run_l2_sim.py
python3 tests/run_coalesce_sim.py
scripts/build_soc.sh
tests/soc/run_soc.sh --mmu              # Sv39 vecadd + data/fetch faults + ASID/privilege stages
tests/soc/run_soc.sh                    # legacy physical/MMU-bypass vecadd
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring-multi
tests/soc/run_soc.sh --triangle32
tests/soc/run_soc.sh --ring --triangle32
```

Measured SoC cycles (including firmware load and CPU polling):

| Mode | Cycles | Result |
|---|---|---|
| `--mmu` (Sv39 vecadd + data/fetch faults + ASID/privilege) | 211,244 | `VECADD OK (mmu)`, `MMU FAULT OK`, `MMU CTX OK`, `IFETCH OK`, `IFETCH FAULT OK`, `MMU 2WARP OK` |
| default vecadd (bypass) | 10,700 | `VECADD OK` |
| `--ring` vecadd (bypass) | 11,998 | `VECADD OK (ring)` |
| `--ring-multi` (two CP contexts, private page tables) | 489,466 | `CP RING MULTI OK` (same VA → different PA, fault isolated) |
| `--uma` (CPU+GPU DRAM aperture) | 18,795 | `UMA OK` |
| `--triangle32` (bypass) | 111,014 | `TRIANGLE OK` |
| `--ring --triangle32` (bypass) | 108,258 | `TRIANGLE OK (ring)` |

The fetch-fault evidence words are exact: `X=0` → `0x0302_0301`,
`A=0` → `0x0302_0701`, invalid PTE → `0x0302_0201`, S-mode fetch of U code →
`0x0302_0801`; the faulting VA is `0x4000_3000` and the data-fault word stays
`0x0300_0201` / `0x0300_0801`. The standalone `useMmu=false` regressions keep
their exact prior cycle counts (vecadd 1,018, g3 1,016, coalescer 1,018), so
the bypass path is behaviourally unchanged.

## 7. Device IOMMU (G4.5 first increment)

Status: **RTL-verified on the GPU MCU aperture.** The CU MMU v2 in §1–§5
translates SIMT global loads/stores; A1a (§3.7) adds CP per-context Sv39
translation and A4a/A1e (§3.8) extends translation to the DrawEngine/ROP
graphics memory path. This increment puts a small per-PASID device IOMMU in
front of the MCU aperture and reuses the same walker/TLB instead of writing a
second Sv39 implementation. An independent async DMA/copy engine and scanout
remain physical today; the MCU device IOMMU is not yet unified with the
graphics/CP/CU translation path.

### 7.1 Module and interface

```scala
class DevIommuReq extends Bundle {
  val addr  = UInt(40.W)      // exact IOVA (preserved into the fault record)
  val write = Bool()
  val pasid = UInt(3.W)       // 8 contexts
}
class DevIommuResp extends Bundle {
  val paddr = UInt(40.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}
class DeviceIommu(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req  = Flipped(Decoupled(new DevIommuReq))
    val resp = Decoupled(new DevIommuResp)
    val mem   = new AuroraMemPort(c)  // Sv39 page-table line reads
    val ptMem = new AuroraMemPort(c)  // 64-byte PASID-table line read
    val enable = Input(Bool())
    val flush = Input(Bool())
    val flushPasid = Input(Bool())
    val flushPasidVal = Input(UInt(3.W))
    val tableBase = Input(UInt(40.W))
    val tableSize = Input(UInt(4.W))
    val tableLoad = Input(Bool())
    val tableLoaded = Output(Bool())
    val tableBusy = Output(Bool())
    val fault = Output(new DevIommuFault)  // valid, code, addr, pasid, write
    val faultClear = Input(Bool())
  })
}
```

`req`/`resp` are one-outstanding: the block accepts a request only when nothing
is in flight and returns exactly one response, including on a fault. The two
memory masters are the walker and the PASID-table loader; `AuroraTop` adds both
to the same `MemArbiter` as the CU walkers, CP, MCU data port and graphics
masters, so no top-level memory port is added. `c.addrBits` must be 40 and the
port is 512-bit (eight PTEs per line), exactly like the MMU.

### 7.2 PASID table ABI

The table is a **memory-resident 64-byte line** with eight 8-byte entries
(little-endian), entry `i` at `tableBase + 8*i`:

| Bits | Field |
|---|---|
| 27:0 | root PPN (root PA = PPN << 12, 4 KiB aligned) |
| 30:28 | reserved (ignored) |
| 31 | valid |
| 63:32 | reserved (ignored) |

`tableBase` must be 64-byte aligned; `tableSize` is the number of visible
entries (0..8; a 4-bit register, values above eight behave as eight).
`IOMMU_TABLE_LOAD` reads that one line on `ptMem` and caches all eight entries
in registers; translation never pays a PASID-table walk. While `tableLoaded`
is low (before the first load, or while a reload is in flight) an enabled
request faults with code 9. A completed reload pulses a flush-all, so the
previous table's cached translations cannot survive.

### 7.3 Translation semantics

- `enable=0` is the bring-up bypass: `PA = IOVA[39:0]`. The MCU aperture is
  in this state out of reset and until firmware enables the IOMMU, so SoC
  builds and firmware that never writes `IOMMU_CTL` keep the old behaviour.
- `enable=1`: the request PASID must be `< tableSize` and its entry valid;
  otherwise the response is an immediate fault with code 9. The root PPN
  becomes a synthetic Sv39 `satp`:

  ```
  satp[63:60] = 8 (Sv39)     satp[59:44] = zero-extended PASID (ASID)
  satp[43:28] = 0             satp[27:0]  = PASID-table root PPN
  ```

  That `satp` drives one ordinary `MMU` instance. PTE layout, superpage rules,
  the leaf walk order, permission checks, the fault-and-software-manage A/D
  policy, the 32-entry fully associative TLB (the IOTLB) and the 8-entry
  page-walk cache are therefore the MMU v2 implementation, not a copy. The
  `G` bit and flush-by-ASID semantics also carry over: a global leaf matches
  every PASID, and `IOMMU_FLUSH_PASID` drops only the non-global entries of
  the current PASID.
- A device request is issued as an S-mode access with `SUM=1` and `MXR=1`
  (`MmuReq.user=0, exec=0`): a device may read a U page, an S page and an
  execute-only page, but R/W/X permissions and A/D are still enforced. A
  protection violation and a missing A/D bit return the corresponding MMU
  codes (3 and 7); the device engine sees a contained fault, not a hang.
- The 40-bit IOVA is zero-extended into the MMU's 64-bit VA container. Sv39
  uses `vaddr[38:0]`, so a 39-bit IOVA is translated normally and an IOVA with
  bit 39 set is non-canonical (code 1). The MCU aperture base plus its 28-bit
  offset must therefore stay below 512 GiB when translation is enabled.
- `flush` and `flushPasid` map to the MMU's `flush`/`flushAsid`, including the
  flush-epoch protection against an in-flight walk refilling after the
  shootdown. A table load ORs a flush-all into the same path.

### 7.4 Fault record and codes

The first fault since the last `faultClear` (or since reset) is latched in a
sticky record independent of the response channel:

| Field | Meaning |
|---|---|
| `valid` | a fault has occurred and was not cleared |
| `code` | 0..8 = MMU v2 detail (§2.5), 9 = missing/invalid/not-loaded PASID context |
| `addr` | the exact faulting IOVA (word address, not the 64-byte line) |
| `pasid` | the faulting PASID |
| `write` | the access was a store |

A later *successful* request does not clear `valid`; `faultClear` does. The
code/address/PASID fields retain their last value after the clear (post-mortem
style, matching `MMU_FLUSH`'s handling of `MMU_FAULT`). The MCU aperture maps
a fault to a read of `0xffff_ffff` (a faulting store is dropped) and completes
the core bus cycle, so faulty device DMA is contained.

### 7.5 MCU aperture integration and MMIO

`GpuMcu.scala` instantiates one `DeviceIommu` between the aperture FSM and the
top arbiter. The aperture IOVA is the exact word address
`MEM_BASE + (offset & 0x0fff_ffff)`; the IOMMU translates it, and the
physical line request sent to the arbiter is `paddr[39:6] << 6` with the
original word selected from the returned line. Keeping the low IOVA bits in
the request is what makes the fault address exact. The aperture is
single-outstanding, so the current `IOMMU_PASID` is stable for the whole
access; firmware changes it only while quiescent.

The firmware-visible MMIO map and the mailbox commands (`IOMMU_REG`,
`IOMMU_CLEAR`) are in [docs/11-gpu-mcu.md](11-gpu-mcu.md) §3.4/§4. The host
can therefore read the armed/enabled state, the loaded table, the sticky
fault (code/address/PASID/write) and the firmware self-test bitmap without a
second host register window.

### 7.6 Firmware self-test and host verification

Firmware builds two Sv39 roots and the PASID table at boot, loads the table,
enables translation and runs a directed self-test before `fw_ready`
(docs/11 §4.5). Both roots identity-map the low 2 MiB with a 2 MiB leaf, so
firmware code/data, the existing ring/descriptor buffers and the page tables
themselves keep their original addresses; the remapped window is
`IOVA 0x4000_0000`/`0x4000_1000` → `PA 0x2_0000`/`0x2_1000` (the next L0
entry is deliberately invalid), with the PASID-1 root pointing the first page
at `PA 0x2_2000`. The stages cover:

1. identity write/read;
2. remapped read (sentinel `0x1091_0000`);
3. remapped write observed at the identity PA;
4. a read-only leaf rejecting a store (code 3, exact IOVA);
5. an invalid level-0 PTE (code 2, read returns `0xffff_ffff`);
6. PASID 1 reading a different PA for the same IOVA (isolation);
7. PASID 7 (not in the table) faulting with code 9;
8. flushing PASID 0 after repointing its read-only leaf, then observing the
   store at the new PA (shootdown).

The result bitmap is readable by the host (`MCU_CMD_IOMMU_REG(0xd4)`, expect
`0xff`); the host then sets `MEM_BASE=0x4000_0000` and re-reads the remapped
and read-only IOVAs through `MCU_CMD_MEM_READ`, triggers the invalid-PTE fault,
checks the fault code/address and clears it. Because every existing MCU host
stage uses an identity-mapped address, `--mcu-test`'s old stages keep passing
with translation enabled, and they now also exercise the translated path.

### 7.7 What is and is not claimed

Implemented and verified:

- 8 PASIDs with a memory PASID table, explicit load and per-PASID roots;
- Sv39 translation, permissions, superpages, A/D policy, global leaves and
  the 32-entry IOTLB/page-walk cache reused from MMU v2;
- flush-all and flush-by-PASID (including table reload) with the flush epoch;
- precise, contained faults with code, exact IOVA, PASID and access type;
- MCU aperture integration, firmware boot self-test, host-visible MMIO/mailbox
  status, and host-side translated-aperture/fault stages;
- a standalone Verilator differential (`tests/iommu/`) with an independent
  Python model, directed coverage and a seeded random sequence.

Not claimed (remaining G4.5 / G4):

- **Default builds remain MCU-private.** In the default profile the device
  IOMMU is a private MMU/TLB/PWC instance. The opt-in G4.4.4b profile (§12)
  lets firmware select the shared hierarchy (`IOMMU_CTL` bit1) with
  ASID/VMID tags and coordinated flushes; a future DMA/copy engine and
  scanout remain outside this increment. A1a translates CP ring/descriptor/
  `TIMESTAMP` traffic through the CP-side `CpVMU` unit and the per-context
  `satp`/VMID record (§3.7), and A4a/A1e translates the DrawEngine/ROP
  rasterizer/ROP/assembler traffic through `GfxMemTranslator` (§3.8).
- **No two-stage translation**, no stage-2 IPA→PA, no nested page tables, no
  ATS/PRI, no device-TLB invalidation protocol and no PASID capability
  discovery; no 48-bit IOVA/PA.
- **No shared system MMU/TLB hierarchy in the default build** across engines;
  the opt-in `AURORA_MCU_SHARED_MMU=1` profile (§12) unifies the MCU aperture
  with the existing shared service for CP/CU/graphics and the MCU, but the
  default profile still keeps private MCU/per-CU/CP-VM TLBs.
- The PASID table is a single 64-byte line loaded on demand, not a
  RISC-V-IOMMU device-directory/PASID-table walk per request and not
  extensible past eight contexts.
- Aperture faults return all-ones for reads; there is no per-access error
  status the core can branch on, and no IOVA in the core's own trap record.
- Hardware A/D updates are still not performed (fault-and-software-manage).
- The gem5 MCU model and the AISA emulator are unchanged: this is a
  host/device MMIO/RTL ABI, not an AISA instruction or golden-vector change,
  so no gem5 arch-gate evidence is claimed or required.

### 7.8 Verification commands

From the repository root:

```bash
scripts/sbt.sh hw compile
python3 tests/iommu/run_iommu.py              # elaborate + Verilator + differential
PYTHONPATH=sw:tests python3 -m unittest tests.test_iommu_model
scripts/build_gpu_fw.sh
JOBS=2 scripts/build_sim.sh
python3 tests/run_gpu_mcu_sim.py
PYTHONPATH=sw python3 -m unittest tests.test_gpu_mcu
```


## 8. Shared GPU MMU/TLB hierarchy and cross-engine shootdown (A1d)

Status: **opt-in integration landed and RTL/unit verified.** The default
Aurora simulator keeps `AuroraConfig.sharedMmu=false`, so the existing
per-CU `MMU` instances, the internal `CpVMU` and the MCU device IOMMU are
unchanged and every checked-in cycle contract (vecadd 1,018, g3 1,016/297,
l1/l1i/l2 benches, physical CP context) is bit-identical. Setting
`sharedMmu=true` (which requires `useMmu=true`; `AURORA_SHARED_MMU=1` selects
it in `SimConfig`) replaces the CP and CU translation units with clients of
one shared `SharedMmu` service. Build it into separate outputs with:

```bash
AURORA_SHARED_MMU=1 JOBS=2 scripts/build_sim.sh   # build/obj_dir_shared/aurora_sim
python3 tests/shared_mmu/run_shared_mmu.py        # directed 3-port differential
python3 tests/run_shared_mmu_sim.py --sim build/obj_dir_shared/aurora_sim
```

### 8.1 Module, ports and request tags

`SharedMmu(c, ports)` in `hw/src/main/scala/aurora/SharedMmu.scala` owns the
central 64-entry fully associative TLB, 16-entry page-walk cache, Sv39 walker
and one `AuroraMemPort` page-table master (joined to the existing top
arbiter/L2 slot used by the CP-VM walker). It exposes one Decoupled request
and response port per engine; `AuroraTop` connects port 0 to the CP and ports
`1..numCU` to the CUs (one port per CU after the existing LSU/fetch
`MmuPortArbiter`). `SharedMmuReq` contains the same `vaddr`/`write`/`exec`/
`user` access fields as `MmuReq`, plus:

| Field | Meaning |
|---|---|
| `satp` | Sv39 MODE/ASID(PASID)/root of the owning context |
| `enable`, `sum`, `mxr` | per-context translation enable and SUM/MXR privilege bits |
| `vmid` (8-bit) | per-context VMID cache tag (from `CP_CTX_PT_VMID` for CP-owned contexts or `SH_MMU_VMID` for the legacy host CU path) |
| `context` (8-bit) | CP context index or CU index for attribution |
| `engine` (2-bit) | 0 = CP, 1 = CU (LSU data vs instruction fetch is distinguished by `exec`) |

TLB entries cache `VPN/PPN/page-size`, `ASID(PASID)`, `VMID`, global, and
`U/R/W/X/A/D`; they also store the filling engine/context as provenance.
Non-global entries match only when **both** ASID and VMID match, so two
contexts on the same VA cannot alias even when they share a root. Global
leaves (`G=1`, or descending from a global non-leaf) match every ASID and
VMID. Privilege, permissions and A/D are re-checked on every hit exactly as in
`MMU.scala`; the PTE walk and fault codes (`0..8`) are the same Sv39 model
(including fault-and-software-manage A/D). PWC entries are keyed by
`(ASID, VMID, PTE address)` with the same global rule.

Requests are accepted one at a time in round-robin port order; a response is
returned only to the accepted port. A fill by one engine is therefore visible
to another engine with the same ASID/VMID/root, and the shared walker cannot
race itself across engines.

### 8.2 Shootdown, drain and cross-engine ordering

`flush` (flush-all), `flushAsid`/`flushAsidVal` (flush-by-ASID/PASID; only
non-global entries) and `flushVmid`/`flushVmidVal` (flush-by-VMID; only
non-global entries) can arrive at any time. The service:

1. stops accepting new requests (`req.ready` low) as soon as a flush is
   pending;
2. drains the accepted request through its response handshake (the flush
   remains pending while a walk or unconsumed response is in flight);
3. invalidates the matching TLB and PWC entries, advances the flush epoch and
   records the number of invalidated entries, drain cycles and worst-case
   drain in the evidence window;
4. emits one-cycle `appliedFlush`/`appliedFlushAsid`/`appliedFlushVmid`
   pulses. `AuroraTop` broadcasts these to the CU `mmuCfg` so the L1I is
   flushed and the sticky fault record is cleared, while the CP counts the
   same shootdown in `CP_VM_*`.

A second distinct ASID/VMID while one is already pending conservatively widens
to flush-all. The CP's automatic flush-by-ASID on a same-ASID root change,
the host `CP_VM_FLUSH*`/`MMU_FLUSH*` controls, and the explicit
`SH_MMU_FLUSH_ALL`/`SH_MMU_FLUSH_ASID`/`SH_MMU_FLUSH_VMID` registers all feed
the same service, so one pulse invalidates matching entries filled by either
the CP or a CU. An already accepted pre-flush request still receives its
pre-flush response before the invalidation applies; software must quiesce
work that cannot tolerate that, matching the per-CU MMU contract. A request
that arrives during the drain waits and then walks/fills against the new
mapping; the directed concurrent-drain test verifies this with a root change.

### 8.3 Host window (`0x1880..0x18eb`)

Free tail after the A2c block, before the assembler window; checked disjoint by
`tests/test_host_regs.py` and mirrored in `sim/main.cpp`. In a
`sharedMmu=false` build the read-only fields are zero and the controls are
aliases only for the existing per-CU/CP-VM shootdowns.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1880` | `SH_MMU_REQUESTS` | RO | accepted translation requests across all engines |
| `0x1884` | `SH_MMU_TLB_HITS` | RO | shared TLB hits |
| `0x1888` | `SH_MMU_TLB_MISSES` | RO | TLB misses that enter the walker |
| `0x188c` | `SH_MMU_WALKS` | RO | page-walk sequences started |
| `0x1890` | `SH_MMU_PWC_HITS` | RO | page-walk-cache level hits |
| `0x1894` | `SH_MMU_WALK_LINES` | RO | PTE line reads issued by the shared walker |
| `0x1898` | `SH_MMU_FAULTS` | RO | translation faults delivered |
| `0x189c` | `SH_MMU_SHOOTDOWNS` | RO | applied shootdown commands (all + ASID + VMID) |
| `0x18a0` | `SH_MMU_FLUSH_ALL_COUNT` | RO | applied flush-all commands |
| `0x18a4` | `SH_MMU_FLUSH_ASID_COUNT` | RO | applied flush-by-ASID commands |
| `0x18a8` | `SH_MMU_FLUSH_VMID_COUNT` | RO | applied flush-by-VMID commands |
| `0x18ac` | `SH_MMU_INVALIDATED` | RO | TLB+PWC entries invalidated by shootdowns |
| `0x18b0` | `SH_MMU_DRAIN_CYCLES` | RO | summed cycles from shootdown request to application |
| `0x18b4` | `SH_MMU_MAX_DRAIN` | RO | worst observed drain episode |
| `0x18b8` | `SH_MMU_LAST_FAULT_INFO` | RO | bit8 valid, `[7:0]` detailed MMU code, bit9 write, bit10 exec |
| `0x18bc` | `SH_MMU_LAST_FAULT_TAGS` | RO | `[8:0]` ASID/PASID, `[16:9]` VMID, `[21:17]` context, `[23:22]` engine |
| `0x18c0` | `SH_MMU_LAST_FAULT_ADDR_LO` | RO | last faulting virtual address `[31:0]` |
| `0x18c4` | `SH_MMU_LAST_FAULT_ADDR_HI` | RO | last faulting virtual address `[63:32]` |
| `0x18c8` | `SH_MMU_FAULT_CP` | RO | faults attributed to CP requests |
| `0x18cc` | `SH_MMU_FAULT_CU_DATA` | RO | faults attributed to CU load/store requests |
| `0x18d0` | `SH_MMU_FAULT_CU_FETCH` | RO | faults attributed to CU instruction fetch (`exec=1`) |
| `0x18d4` | `SH_MMU_STATUS` | RO | bit0 flush/drain busy, bit1 `sharedMmu` configured |
| `0x18d8` | `SH_MMU_FLUSH_ALL` | W1P | bit0: shared flush-all |
| `0x18dc` | `SH_MMU_FLUSH_ASID` | W | flush-by-ASID/PASID `wdata[8:0]` |
| `0x18e0` | `SH_MMU_FLUSH_VMID` | W | flush-by-VMID `wdata[7:0]` |
| `0x18e4` | `SH_MMU_VMID` | RW | VMID for the legacy host-path CU MMU config |
| `0x18e8` | `SH_MMU_FAULT_MCU` | RO | faults attributed to MCU aperture engine (`engine=3`) |

The window ends at `0x18ec`; `0x18e8` is the G4.4.4b MCU fault-attribution
counter. `SharedMmuEngine` assigns 0=CP, 1=CU, 2=Graphics and 3=MCU; the
MCU engine class is exercised by the opt-in MCU shared-MMU profile (§12) and
the standalone shared-MMU directed bench.

Per-requester port counters (`requests/hits/misses/walks/pwcHits/walkLines/
faults`) feed `CP_VM_*` for port 0 in shared mode, so the A1a window keeps
working (`tests/run_cpvm_sim.py` passes on the shared build). Existing
`CP_CTX_FAULT_*` and `CU_FAULT*` records still provide per-engine PC/lane/warp/
opcode evidence; `SH_MMU_LAST_FAULT_*` adds VMID/ASID/context/engine and the
fault-class counters distinguish CP, CU data and CU fetch.

### 8.4 Verification evidence and honest limits

- Directed `tests/shared_mmu/run_shared_mmu.py` (3 ports: CP, CU0, CU1)
  passes 40 requests: CP fill/CU hit sharing, PWC reuse across engines,
  same-VA ASID/VMID isolation, global survival and flush-all,
  flush-by-ASID/flush-by-VMID invalidation counting, concurrent
  drain/root-change (drain 20 -> 22 total with the added VA phase, max 16
  cycles on the fixed test memory), CP/CU-data/CU-fetch fault attribution,
  the graphics engine class (engine 2) sharing a compute-filled TLB entry
  plus its own graphics-attributed fault, and a VA-range phase
  (`flushVa=2`: adjacent page/different ASID/different VMID/global entries
  survive, matching range entries miss and matching-ASID/VMID PWC entries
  are conservatively dropped).
- Full `shared_mmu_rtl` (`tests/run_shared_mmu_sim.py`) passes on
  `build/obj_dir_shared/aurora_sim`: two contexts execute the same
  `vecadd_mmu` kernel through private Sv39 trees (CP ring/descriptor/
  TIMESTAMP and CU fetch/load/store all through `SharedMmu`), a leaf remap plus
  explicit `SH_MMU_FLUSH_ASID` is observed by the next run, a CU data fault is
  isolated and recovered after repair+flush, and a `ptEnable=0` legacy context
  adds zero shared requests. Evidence summary (last full shared-build run
  before the graphics client port was added; this slice reran the directed
  unit bench but not a second full Verilator build): shared req=31, hits=25,
  misses=6, walks=6, PWC hits=8, walk lines=8, shootdowns=5, invalidated=37,
  drain=5/1, faults=1 (CU data=1).
- Existing MMU differential (`tests/mmu/run_mmu.py` 331/331), CP benches,
  `cp_vm_rtl`, `packet_ring_rtl`, `preempt_rtl`, `a1c_engines_rtl`, smoke/G3/
  L1/L1I/L2/random memory stay green on the default build with the checked-in
  cycle counts unchanged (vecadd 1,018, saxpy 6,138, shared_reduce 3,066,
  g3_dual_mem 297 / max_pending 2, physical CP 131 cycles). A4a/A1e adds
  `gfx_vm_unit` (directed translator bench) and `gfxvm_rtl` (full-RTL graphics
  translation), plus the graphics-attribution phase in `shared_mmu_unit`.

**Remaining gaps (not claimed):** PCIe-class page-request transport and
exact per-device shootdown outside the bounded invalidation protocol (§10);
full nested page-table translation on every engine
(the bounded graphics-path two-stage slice in §9 covers VA->GPA->HPA with
physical table roots); independent async DMA/copy-engine and scanout
translation; unified MCU `DeviceIommu`/PASID table with this shared hierarchy
(the MCU aperture keeps its private IOTLB); hardware A/D updates;
per-dispatch PASID/VMID fields (the CP applies per-context records at command
boundaries); hardware-protected per-user page-table roots; and a true
multi-walker/multi-outstanding shared hierarchy (the service is one bounded
single-outstanding walker with round-robin clients). The graphics path is no
longer in this list: `GfxMemTranslator` covers the rasterizer, ROP and
primitive-assembler line ports, and graphics requests use the shared
hierarchy port in `sharedMmu=true` builds (with graphics fault attribution
and the `GFX_VM_*` record).


## 9. Bounded two-stage translation (G4.4 slice)

Status: **RTL/model/host verified on the graphics memory path, including the
opt-in G4.4.3 nested stage-1 PTE GPA->HPA walk.** `TwoStageMmu`
(`hw/src/main/scala/aurora/TwoStageMmu.scala`) is wired into
`GfxMemTranslator` for the per-engine (`sharedMmu=false`)
rasterizer/ROP/primitive-assembler line ports. The existing single-stage
graphics translation path (`TS_MMU_CTL=0`, the reset default) remains a
combinational pass-through through stage 1 only: zero extra latency, zero
stage-2 memory requests, zero stage-2 counters and identical `gfx_vm` cycle
behaviour. With `TS_MMU_CTL` bit0 only, stage-1 PTE fetches remain physical
(the original bounded two-stage contract). With bit1 also set (and bit0
required), stage-1 PTE line fetches are guest-physical addresses translated
through stage 2 before the PTE line read. Full ATS/PRI,
remote/device-TLB invalidation (bounded protocol in §10) and two-stage on the
CP/CU/MCU paths remain open and are listed at the end of this section.

### 9.1 Module/request contract

```scala
class TwoStageMmu(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req      = Flipped(Decoupled(new MmuReq))
    val resp     = Decoupled(new TwoStageResp)   // paddr, gpa, fault, faultCode, stage
    val memS1    = new AuroraMemPort(c)          // stage-1 PTE line reads
    val memS2    = new AuroraMemPort(c)          // stage-2 PTE line reads
    val satp     = Input(UInt(64.W))             // stage-1 Sv39 satp
    val enable   = Input(Bool())
    val s2Enable = Input(Bool())
    val s2Satp   = Input(UInt(64.W))             // stage-2 Sv39 satp
    val flush    = Input(Bool())                 // flush both stages
    val flushAsid = Input(Bool())
    val flushAsidVal = Input(UInt(9.W))
    val s2Flush  = Input(Bool())                 // flush stage 2 only
    val sum, mxr = Input(Bool())
    val faultClear = Input(Bool())
    val stats = Output(new TwoStageMmuStats)
  })
}
```

`TwoStageMmu` contains two ordinary Sv39 [[MMU]] instances under the module
name `StageMmu`, so PTE layout, superpage rules, permission/privilege checks,
A/D fault-and-software-manage policy, TLB/PWC sizing and epoch semantics are
the same implementation as §1–§2. The wrapper adds only:

- **Stage-2 enable/config.** With `enable=1` and `s2Enable=0`, requests and
  responses bypass the wrapper combinationally to stage 1 (the single-stage
  default). With `enable=1` and `s2Enable=1`, `s2Satp` must be Sv39
  (`MODE=s2Satp[63:60]==8`) with root PPN inside the 40-bit physical space
  (`s2Satp[43:28]==0`); otherwise the request is rejected before either walk
  with code 10, stage 2, no memory request and `stats.rejects` increment.
  Bare (`MODE=0`) is not accepted as an identity stage 2. `enable=0` bypasses
  both stages with `PA=VA[39:0]` and does not count a translation request.
- **Walk order.** Stage 1 translates `vaddr` through `satp` to a 40-bit GPA.
  If stage 1 faults, the response is `fault=1`, `stage=1`, code 0..8 and
  `gpa=0`; stage 2 is not started. A stage-1 GPA with bit 39 set cannot be
  represented in the 39-bit Sv39 stage-2 input and is rejected with code 11,
  stage 2, `gpa` set and no stage-2 memory request (`stats.rejects`). Otherwise
  stage 2 translates `zeroExtend(gpa)` through `s2Satp`; stage-2 leaves yield
  the final 40-bit HPA. Stage-2 requests are supervisor data accesses
  (`user=0`, `sum=1`, `mxr=0`) carrying the original `write`/`exec` bits, so
  stage-2 R/W/X/A/D are still enforced.
- **Fault attribution.** `TwoStageResp.stage` is 0 on success, 1 for a
  stage-1 fault and 2 for a stage-2 fault or stage-2 configuration/range
  rejection. `TwoStageResp.gpa` is the intermediate GPA (valid on stage-2
  faults/rejections); for a nested stage-1 PTE-fetch fault it is the faulting
  guest-physical PTE byte address. Codes 0..8 are the existing detailed codes;
  10 is `FAULT_S2_CONFIG`, 11 is `FAULT_S2_RANGE`, and 12 is
  `FAULT_NESTED_CONFIG` (nested requested without stage 2 enabled).
- **Flush/epoch.** `flush` clears both stage TLB/PWC arrays (including
  globals), `flushAsid` clears both stages' non-global entries for the ASID,
  and `s2Flush` clears stage 2 only while stage-1 entries survive. Each stage
  keeps its own flush epoch, so an in-flight walk from before a flush cannot
  refill a stale entry. `faultClear`/`flush` drop the sticky `lastFault.valid`
  while retaining code/stage/VA/GPA/access post-mortem fields.
- **Counters.** `stats` exposes `busy`, `requests`, per-stage TLB hits/misses/
  walks, total walk line reads (`memS1`+`memS2`), completed two-stage
  `translations`, `stage1Faults`, `stage2Faults`, configuration/range
  `rejects`, `flushCount`, `flushAsidCount` and the sticky `lastFault` bundle.

### 9.1a Nested stage-1 PTE GPA->HPA continuation (G4.4.3)

`nestedEnable` (host `TS_MMU_CTL` bit1, latched per graphics request in
`GfxMemTranslator`) extends the wrapper with a bounded nested walk:

- **Address model.** Stage-1 `satp` root, non-leaf table pointers and leaves
  are 40-bit guest-physical addresses. Stage-2 page tables remain physical
  memory reached on `memS2`. Bit 39 of any stage-1 PTE fetch or leaf GPA is
  outside the bounded 39-bit Sv39 stage-2 input and is rejected with code 11
  (`stage=2`, `TS_MMU_REJECTS++`) before a memory request; lower 39-bit GPAs
  are sign-extended to their canonical Sv39 container (matching an unsigned
  39-bit VA).
- **PTE fetch translation.** `NestedStageMmu` is the same Sv39 `MMU` core with
  a nested PTE interface. On a stage-1 TLB miss and PWC miss, the walker emits
  the 64-byte PTE line GPA on `pteReq` instead of issuing a physical memory
  request. `TwoStageMmu` translates that line GPA through the stage-2 unit as
  a supervisor read (`user=0`, `sum=1`, `mxr=0`, `write=0`, `exec=0`), so
  stage-2 R/A/permission checks apply, then reads the translated HPA line on
  `memS1` and returns it on `pteResp`. The stage-1 walker then applies the
  exact same Sv39 PTE/leaf checks as the ordinary `MMU` (V/R/W/X/U/G/A/D,
  superpage alignment, reserved encodings). `write`/`exec` of the top-level
  request are not propagated to PTE-fetch reads (a stage-2 `D=0` table leaf is
  valid for nested writes).
- **Caching and flush.** Stage-1 TLB/PWC cache the stage-1 VA->GPA result and
  PTE contents keyed by stage-1 ASID and GPA PTE address; the shared stage-2
  TLB/PWC cache stage-2 translations of both data GPAs and stage-1 table-page
  GPAs. Stage-2 TLB hits/walks and `memS2` beats are included in the existing
  stage-2/walk-line counters; `TS_MMU_TRANSLATIONS` counts only completed
  top-level VA->GPA->HPA requests. `TS_MMU_FLUSH`/`TS_MMU_FLUSH_ASID` reach
  both stages; an in-flight pre-flush walk still returns its response but its
  stage-1 and stage-2 epoch mismatch prevents stale TLB/PWC refills. Stage-2
  data-leaf remap is visible with `s2Flush` while the stage-1 TLB survives;
  changing the stage-2 mapping of a stage-1 page-table GPA requires a
  both-stage flush (or matching ASID flush) and reloads the PTE through the new
  HPA.
- **Fault attribution.** Stage-1 PTE/leaf faults remain `stage=1` with codes
  0..8 and `gpa=0`. A stage-2 translation fault while fetching a stage-1 PTE
  line aborts the stage-1 walk, increments `stage2Faults`, and reports
  `stage=2`, the stage-2 detailed code, and the faulting PTE GPA in
  `resp.gpa`/`lastFault.gpa`. Stage-2 data-leaf faults remain `stage=2` with
  the intermediate data GPA. Nested mode with `s2Enable=0` is rejected loudly
  with code 12 (`stage=2`) and no memory request; bad stage-2 MODE/root
  remains code 10. `sharedMmu=true` builds reject nested graphics requests
  with code 12 (capability bit5 reads 0 there).

### 9.2 Graphics integration and host window (`0x1d80..0x1def`)

`GfxMemTranslator` takes the active context's `s2Enable`/`s2Satp` and latches
them with the existing `satp`/`vmid`/`context` at request acceptance. Its
stage-2 walker is a second `AuroraMemPort` master (`mmuMemS2`) appended to the
existing top `MemArbiter`/L2 stream; the master is idle when stage 2 is off,
so no existing arbitration order changes. The existing `GFX_VM_*` window
continues to report graphics requests/hits/misses/walks/lines/faults (the
hit/miss/walk totals sum both stages when enabled); the new window lives in
the free gap after `SECTOR_END` and before the COPY/FILL window:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x1d80` | `TS_MMU_CAP` | RO | capability/feature word: bit0 present, bit1 Sv39xSv39, bit2 graphics path, bit3 fault-stage, bit4 host flush, bit5 nested stage-1 PTE GPA->HPA walk, `[11:8]` ASID bits=9, `[15:12]` version=1, `[23:16]` max stage-2 VA bits=39 (`0x0027_193f`) |
| `0x1d84` | `TS_MMU_CTL` | RW | bit0: enable stage 2; bit1: nested stage-1 PTE GPA->HPA walk (requires bit0) |
| `0x1d88` | `TS_MMU_S2_SATP_LO` | RW | stage-2 `satp[31:0]` |
| `0x1d8c` | `TS_MMU_S2_SATP_HI` | RW | stage-2 `satp[63:32]` (MODE `[31:28]`, ASID `[27:12]`) |
| `0x1d90` | `TS_MMU_FLUSH` | W1P | bit0: flush both stage TLBs/PWCs |
| `0x1d94` | `TS_MMU_FLUSH_ASID` | W | flush non-global entries of `wdata[8:0]` in both stages |
| `0x1d98` | `TS_MMU_STATUS` | RO | bit0 stage-2 enabled, bit1 stage-2 config valid (Sv39 + root in range), bit2 busy, bit3 path available, bit4 nested walk active |
| `0x1d9c` | `TS_MMU_REQUESTS` | RO | accepted graphics translation requests |
| `0x1da0` | `TS_MMU_STAGE1_TLB_HITS` | RO | stage-1 TLB hits |
| `0x1da4` | `TS_MMU_STAGE1_TLB_MISSES` | RO | stage-1 TLB misses |
| `0x1da8` | `TS_MMU_STAGE2_TLB_HITS` | RO | stage-2 TLB hits |
| `0x1dac` | `TS_MMU_STAGE2_TLB_MISSES` | RO | stage-2 TLB misses |
| `0x1db0` | `TS_MMU_STAGE1_WALKS` | RO | stage-1 walk starts |
| `0x1db4` | `TS_MMU_STAGE2_WALKS` | RO | stage-2 walk starts |
| `0x1db8` | `TS_MMU_WALK_LINES` | RO | total stage-1 + stage-2 PTE line reads |
| `0x1dbc` | `TS_MMU_TRANSLATIONS` | RO | completed VA->GPA->HPA translations |
| `0x1dc0` | `TS_MMU_STAGE1_FAULTS` | RO | faults attributed to stage 1 |
| `0x1dc4` | `TS_MMU_STAGE2_FAULTS` | RO | faults attributed to stage 2 (walker faults) |
| `0x1dc8` | `TS_MMU_REJECTS` | RO | stage-2 config/range/nested-config loud rejections (codes 10/11/12) |
| `0x1dcc` | `TS_MMU_LAST_FAULT_INFO` | RO | bit8 valid, `[7:0]` detailed code, bit9 write, bit10 exec (0 on graphics data path), `[12:11]` stage (0 request reject, 1 stage 1, 2 stage 2) |
| `0x1dd0` | `TS_MMU_LAST_FAULT_VA_LO` | RO | faulting VA `[31:0]` |
| `0x1dd4` | `TS_MMU_LAST_FAULT_VA_HI` | RO | faulting VA `[63:32]` |
| `0x1dd8` | `TS_MMU_LAST_FAULT_GPA_LO` | RO | intermediate GPA `[31:0]` |
| `0x1ddc` | `TS_MMU_LAST_FAULT_GPA_HI` | RO | GPA `[39:32]` zero-extended (faulting PTE GPA for nested PTE-fetch faults) |
| `0x1de0` | `TS_MMU_LAST_FAULT_TAGS` | RO | `[8:0]` ASID, `[16:9]` VMID, `[21:17]` context, `[23:22]` engine, `[25:24]` stage |
| `0x1de4` | `TS_MMU_FAULT_CLEAR` | W1P | bit0: clear sticky fault valid (graphics `GFX_VM_*` valid too; post-mortem retained) |
| `0x1de8` | `TS_MMU_FLUSH_COUNT` | RO | flush-all pulses applied to both stages |
| `0x1dec` | `TS_MMU_FLUSH_ASID_COUNT` | RO | flush-by-ASID pulses applied to both stages |

The window is disjoint from every earlier block and checked by
`tests/test_host_regs.py`; `sim/main.cpp` constants mirror `HostRegs`. The
per-engine `sharedMmu=true` build has no private `TwoStageMmu`; its capability
reads 0 and an enabled `TS_MMU_CTL` stage-2/nested request is rejected loudly
by the graphics translator with code 10/12 rather than silently bypassing
stage 2.

### 9.3 Honest limits / remaining G4.4-G4.5 gaps

Implemented and verified here: two-stage VA->GPA->HPA on the graphics memory
path, separate stage walkers and caches, stage-1/stage-2 fault attribution,
loud rejection of unsupported stage-2 configurations and out-of-range GPAs,
both-stage/asid/stage-2-only flush with epoch protection, host
capability/control/fault/counter window, and default single-stage pass-through
with unchanged existing `gfx_vm` cycle behaviour.

Not claimed: stage-1 and stage-2 permissions are checked independently by each
walker rather than intersected into a nested PTE result; there is no separate
stage-2 PTE-walk cache beyond the per-stage TLB/PWC; the nested walk is
single-outstanding and serializes stage-1 PTE fetches with the primary data
translation; there is no two-stage on CP-VM/CU/MCU paths; no ATS/PRI; no
48-bit VA; no independent async DMA/copy-engine/scanout translation; no
hardware A/D update. (Nested stage-1 PTE GPA->HPA translation is implemented
and opt-in via `TS_MMU_CTL` bit1 as of G4.4.3.)

### 9.4 Verification

- `python3 tests/two_stage/run_two_stage.py` PASS: 47 requests / 1,386 cycles;
  stage-1 hit=7 miss=33 walk=33, stage-2 hit=9 miss=61 walk=61, lines=163
  (`s1lines=64`, `s2lines=99`), translations=20, stage-1 faults=7, stage-2
  faults=9, rejects=9, flush=19, flushAsid=2. Covers the original disabled
  pass-through, VA->GPA->HPA, per-stage TLB/PWC reuse, stage-1/stage-2
  invalid/permission/A-D faults, GPA range code 11, stage-2 MODE/root/bare
  config code 10 with zero memory requests, sticky fault clear/recovery and
  flush-all/asid/stage-2-only remap, plus G4.4.3 nested stage-1 PTE GPA->HPA
  beats (memS1 reads translated HPAs 0x20000/0x21000/0x22000, never GPU GPAs),
  stage-2 PTE-fetch walk/TLB reuse (4 walks on first nested request, stage-2
  TLB hit for the cached L0 table page), stage-1 PWC root/L1 reuse with one
  translated L0 line beat, nested write fetching PTEs as reads through
  stage-2 `R/A`-only (W=0,D=0) table leaves, stage-2 PTE-fetch fault
  attribution (invalid code 2, X-only permission code 3, A=0 code 7, all with
  the faulting PTE GPA in evidence) and PTE-fetch GPA bit-39 code 11, nested
  data stage-1/stage-2 faults, alternate-HPA stage-1 L0 table remap + full
  flush/reload, s2-only data remap with stage-1 TLB survival, flush-by-ASID
  reload, in-flight flush epoch suppression of stale refill, and the nested
  negative matrix (nested-without-stage-2 code 12, bad MODE/root/bare code 10,
  `enable=0` bypass) with zero memory requests.
- `PYTHONPATH=sw:tests python3 -m unittest tests.test_two_stage_mmu_model`
  19 tests pass: original per-stage/random pairs plus nested stage-1 PTE
  GPA->HPA reference checks (table-page remap, PTE-read write semantics,
  stage-1/stage-2 PTE/data fault attribution, code 12/10 config rejects, high
  39-bit GPA canonical sign extension).
- `python3 tests/run_two_stage_sim.py --sim build/obj_dir/aurora_sim` PASS on
  the fresh default build (159.77 s wall direct / CTest `two_stage_rtl`
  166.65 s): capability/reset values, physical raw graphics baseline, stage-1
  VA->GPA plus stage-2 GPA->HPA raw A/O output byte-exact vs baseline,
  stage-2 colour-page remap + `TS_MMU_FLUSH`, counters/walk lines and host
  status config-valid transitions; a real CP->DrawEngine->rasterizer/ROP
  DRAW through both stages; and a stage-2 vertex-leaf fault (code 2, stage 2,
  exact VA/GPA/tags/engine/context in `TS_MMU_LAST_FAULT_*`, CP fault `0x5c`,
  no colour mutation) followed by leaf repair+flush+clear and a recovered
  DRAW matching the healthy run (original raw phase counters
  req=82/s1 hit=72 miss=10 walk=10/s2 hit=72 miss=10 walk=10/lines=28/
  trans=82, fault info `0x1102`, VA `0x40002000`, GPA `0x42000`, tags
  `0x02022203`). The added G4.4.3 nested phase builds fresh stage-1 tables at
  HPAs `0x90000..0x93000` addressed by GPAs `0x60000..0x63000` through a fresh
  stage-2 tree (`N_S2_ROOT=0x94000`), proves nested raw A/O outputs byte-exact
  vs the physical baseline, remaps the stage-1 L0 table GPA to the alternate
  HPA after `TS_MMU_FLUSH` (old colour sentinel untouched, new colour equals
  baseline), and triggers nested-without-stage-2 code-12 rejection through a
  real CP graphics fault (`TS_MMU_REJECTS++`, `TS_MMU_LAST_FAULT_INFO` code 12
  stage 2, CP `0x5c`). Targeted CTest rows PASS: `two_stage_mmu_unit` 22.45 s,
  `gfx_vm_unit` 24.40 s (unchanged 185-cycle single-stage bench), `two_stage_rtl`
  166.65 s and `gfxvm_rtl` 231.71 s. Full build/counts in docs/06.
- Existing `tests/gfx_vm/run_gfx_vm.py` directed bench remains the unchanged
  single-stage contract (`cycles=185 requests=9 hits=1 misses=6 walks=6
  lines=16 faults=3 flushAsid=4 flushAll=3 walkerLines=16`); CTest `gfxvm_rtl`
  PASS 231.71 s on the fresh build and default smoke/G3/L1/L1I/L2 contracts
  are rechecked (smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D/L1I/L2
  410/306/1,064; see docs/06).

## 10. Bounded remote/device-TLB invalidation protocol (G4.4 continuation)

Status: **opt-in RTL/model/directed-bench slice added** with `AuroraConfig.tlbInvalidation`
(`AURORA_TLB_INV=1 scripts/build_sim.sh`, separate `build/rtl-tlb-inv`,
`build/rtl-blocks-tlb-inv`, `build/obj_dir_tlb_inv` directories). The default
build (`tlbInvalidation=false`) does not instantiate `TlbInvalidation`; the
new host window reads zero, writes are ignored, and every existing memory,
translation and cycle contract is unchanged. The opt-in build resets
`DTLB_CTL=0`, so it too is pass-through until software enables the protocol.
This is a bounded invalidation/completion protocol, not a PCIe endpoint and
not a page-request transport.

### 10.1 Module, request queue and ordering

`TlbInvalidation` (`hw/src/main/scala/aurora/TlbInvalidation.scala`) owns a
four-entry FIFO of invalidation descriptors and a deterministic state machine
(`idle -> dispatch -> wait_ack`):

- **Scopes.** `global` (all non-global and global entries; maps to flush-all),
  `VMID` (non-global entries matching the 8-bit VMID), `ASID` (non-global
  entries matching the 9-bit ASID/PASID), and `VA-range` (non-global entries
  matching ASID+VMID whose 4 KiB page interval overlaps `[VA, VA+pages*4KiB)`,
  `1 <= pages <= 64`, VA 8 KiB-aligned? no: 4 KiB-aligned, below the 39-bit
  boundary with no overflow).
- **Descriptor validation.** Reserved `TAGS[31:19]`, VA-range reserved
  `RANGE[31:8]`, unaligned/non-canonical/overflowing VA, `pages=0` or
  `pages>64` reject the doorbell with fault code 1 and do not enqueue,
  mutate the queue, or advance the tail sequence. A doorbell while disabled
  faults code 2. A doorbell when four descriptors are pending faults code 3.
- **Broadcast.** One descriptor is active at a time. It is not broadcast while
  the local drain is busy (`localBusy`); busy wait cycles increment
  `DTLB_DEFERRALS`. Once the drain is idle the descriptor emits a one-cycle
  broadcast on exactly one scope output (`invAll`, `invAsid`/`invAsidVal`,
  `invVmid`/`invVmidVal`, or `invVa`/`invVaVal`/`invVaPages`/`invVaAsid`/
  `invVaVmid`). The active descriptor waits for the consolidated client/device
  acknowledgement (`localAck`).
- **Stale-epoch protection.** Each queued descriptor captures the global
  applied epoch at enqueue. If a global invalidation is applied while it is
  waiting, the descriptor is retired immediately when it reaches the head
  without re-broadcasting, increments the stale counter, sets the stale bit
  in `DTLB_LAST_COMPLETION`, and marks completion. Epoch increments on every
  clean applied descriptor; a global clean descriptor also advances the global
  epoch.
- **Timeout/retry.** `TIMEOUT[15:0]` (zero behaves as one cycle) bounds the
  wait in dispatch (drain) and wait-ack. On expiry, `DTLB_TIMEOUTS` and
  `DTLB_FAULTS` increment and `DTLB_LAST_FAULT` records code 4 (not terminal).
  If retries remain (`TIMEOUT[19:16]`, 0..15), the descriptor re-dispatches
  and rebroadcasts (retry); otherwise it retires with fault code 5, terminal
  flag set, `LAST_COMPLETION` faulted+exhausted, completion advanced, and its
  scope flush counter untouched. `CTL.bit1` withholds acknowledgement
  progression (models a device that has not acknowledged yet) so the timeout/
  retry path is deterministically testable. Failed descriptors do not advance
  the applied epoch or scope counters.
- **Deterministic completion/interrupt.** Descriptors retire in FIFO order.
  `QUEUE_TAIL` is the next enqueue sequence, `QUEUE_ACK` is the completed
  sequence, `QUEUE_COUNT` is 0..4, and `COMPLETED` counts every retired
  descriptor (clean, stale, or faulted). Clean completions increment the
  matching scope counter and set IRQ pending bit 0; every fault event (reject
  or timeout) sets pending bit 1. `DTLB_IRQ` bits `[1:0]` are the RW mask;
  writing 1 to bits `[9:8]` W1C clears completion/fault pending (set wins in
  the same cycle); `STATUS` reports enabled/busy/idle/hold/pending/irq/retry.
  `irq` is the level `CTL.irqEnable && |(pending & mask)`.

### 10.2 Wiring into existing invalidation paths

AuroraTop connects the protocol outputs into the real engines, not a shadow
model:

- **CP-VM, CU MMUs and graphics translator.** Global and VMID scopes flush
  all; ASID and VA-range scopes map to flush-by-ASID with the descriptor ASID
  (per-engine MMUs have no VMID/VA-range filter, so VMID widens to all and
  VA-range conservatively widens a page match to the ASID; the shared
  hierarchy is exact). Graphics `GfxMemTranslator` flush/flushAsid reaches
  both stages of `TwoStageMmu`; `GFX_VM_FLUSH_*` and `TS_MMU_FLUSH_*` counters
  and the sticky fault clear behave exactly as the direct flush controls.
- **Shared hierarchy.** When `sharedMmu=true`, `SharedMmu` receives the exact
  scope and has a new VA-range invalidation (`flushVa`/`flushVaVal`/
  `flushVaPages`/`flushVaAsid`/`flushVaVmid`, `appliedFlushVa*`, stats
  `flushVa`). TLB entries are matched by exact span overlap (4 KiB/2 MiB/1 GiB
  entries); PWC entries are keyed by PTE physical address, so matching
  `(ASID, VMID)` non-global PWC entries are conservatively dropped. Global
  entries survive non-global scopes. A second distinct VA range pending at the
  same time widens to flush-all like the existing ASID/VMID combining rule.
- **Device IOMMU.** `GpuMcuIO` exposes external IOMMU invalidation inputs and
  a one-cycle `iommuInvAck` from `DeviceIommu.flushAck` (asserted one cycle
  after a flush/flushPasid/table-load flush is applied to its TLB/PWC). ASID/
  VA-range with ASID below eight flushes the matching 3-bit PASID; a larger
  ASID, VMID, or global scope conservatively flushes all device-IOMMU entries
  so the acknowledgement still completes. Protocol completion waits for this
  device-MMU ack (and, in shared builds, for the shared hierarchy's
  `appliedFlush*` pulse after drain).
- **Ack consolidation.** The top-level tracker issues the broadcast, waits
  for the device-IOMMU ack and any shared applied-flush pulse, and returns a
  one-cycle `localAck`; a new issue/retry restarts the capture. If a client
  never acknowledges, timeout/retry/terminal-fault semantics above apply.

### 10.3 Host window (`DTLB_*`, `0x2100..0x215f`)

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x2100` | `DTLB_CAP` | RO | bit0 present, bit1 invalidation queue, bit2 timeout/retry, bit3 stale-epoch, bit4 IRQ/completion, bit5 VA-range, `[15:8]` queue depth 4, `[23:16]` max VA pages 64, `[31:24]` version 1 (`0x0140_043f`; reads 0 without the opt-in build) |
| `0x2104` | `DTLB_CTL` | RW | bit0 enable; bit1 hold/defer ack; bit2 IRQ enable |
| `0x2108` | `DTLB_DOORBELL` | W1P | bit0 enqueue the current descriptor |
| `0x210c` | `DTLB_TAGS` | RW | `[1:0]` scope (0 global, 1 VMID, 2 ASID, 3 VA-range), `[10:2]` ASID, `[18:11]` VMID, `[31:19]` reserved zero |
| `0x2110` | `DTLB_VA_LO` | RW | descriptor VA `[31:0]` |
| `0x2114` | `DTLB_VA_HI` | RW | descriptor VA `[63:32]` |
| `0x2118` | `DTLB_RANGE` | RW | `[7:0]` pages 1..64 (VA-range), `[31:8]` reserved zero |
| `0x211c` | `DTLB_TIMEOUT` | RW | `[15:0]` timeout cycles (0 behaves as 1), `[19:16]` max retries, `[31:20]` ignored/reserved |
| `0x2120` | `DTLB_STATUS` | RO | bit0 enabled, bit1 busy, bit2 idle/empty, bit3 hold, bit4 completion IRQ pending, bit5 fault IRQ pending, bit6 IRQ asserted, bit7 retrying |
| `0x2124` | `DTLB_QUEUE_COUNT` | RO | pending descriptors 0..4 |
| `0x2128` | `DTLB_QUEUE_TAIL` | RO | next enqueue sequence (8-bit wrap) |
| `0x212c` | `DTLB_QUEUE_ACK` | RO | completed sequence (8-bit wrap) |
| `0x2130` | `DTLB_COMPLETED` | RO | retired descriptors |
| `0x2134` | `DTLB_FLUSH_ALL` | RO | clean global invalidations applied |
| `0x2138` | `DTLB_FLUSH_ASID` | RO | clean ASID invalidations applied |
| `0x213c` | `DTLB_FLUSH_VMID` | RO | clean VMID invalidations applied |
| `0x2140` | `DTLB_FLUSH_VA` | RO | clean VA-range invalidations applied |
| `0x2144` | `DTLB_TIMEOUTS` | RO | timeout events |
| `0x2148` | `DTLB_DEFERRALS` | RO | active cycles waiting for drain/ack |
| `0x214c` | `DTLB_FAULTS` | RO | fault events (rejects + timeout events) |
| `0x2150` | `DTLB_LAST_FAULT` | RO | `[7:0]` code (1 bad desc, 2 disabled, 3 queue full, 4 ack timeout/retry, 5 retry exhausted), `[15:8]` seq, `[17:16]` scope, bit18 terminal, `[31:24]` attempt number |
| `0x2154` | `DTLB_LAST_COMPLETION` | RO | `[7:0]` seq, `[9:8]` scope, bit10 stale, bit11 faulted, bit12 retry exhausted, `[16:13]` retries used, `[31:24]` epoch |
| `0x2158` | `DTLB_EPOCH` | RO | `[7:0]` current epoch, `[15:8]` last completion epoch, `[23:16]` stale count, `[31:24]` total retries |
| `0x215c` | `DTLB_IRQ` | RW/W1C | read: `[1:0]` mask, `[9:8]` pending; write: `[1:0]` mask, W1C `[9:8]` clear |

The window is disjoint from all earlier blocks (RF ends at `0x20d8`), checked
by `tests/test_host_regs.py` with Simulator constants mirrored in
`sim/main.cpp`.

### 10.4 Verification and honest limits

- Directed `python3 tests/tlb_inv/run_tlb_inv.py` PASS: 92 checks / 178
  cycles covering capability/reset, disabled rejection, all four scope pulses
  and field tags, malformed-descriptor matrix, four-entry queue full and FIFO
  ordering, local-busy deferral, timeout/retry success, retry-exhausted
  terminal fault, stale-epoch suppression, and IRQ mask/W1C.
- Model `PYTHONPATH=sw:tests python3 -m unittest
  tests.test_tlb_invalidation_model` PASS (9 tests, including seeded random
  model invariants and the span-overlap matcher).
- Extended `python3 tests/shared_mmu/run_shared_mmu.py` PASS with VA-range
  phase: 40 requests, flushVa=2, exact TLB range match (adjacent page,
  different ASID/VMID and global leaf survive) and conservative PWC drop.
- Full-RTL `python3 tests/run_tlb_inv_sim.py --sim
  build/obj_dir_tlb_inv/aurora_sim` PASS 30,994 cycles / 1m56.4 s on the
  fresh `AURORA_TLB_INV=1` build (recorded in docs/06 §9): window, scopes,
  malformed matrix, timeout/retry/exhausted, queue full/FIFO, stale epoch,
  IRQ, raw two-stage graphics VA->GPA->HPA byte-exact baseline, stage-2
  colour remap applied by a `DTLB` VA-range invalidation reaching the CP/GFX/
  TS flush paths, and a concurrent 7,323-cycle CP->DrawEngine two-stage DRAW
  with a live invalidation matching the healthy output with zero faults;
  final protocol `completed=14`, `epoch=0x04010c0c`, `timeouts=5`,
  `faults=12`, `deferrals=37`; fresh build ABI `L2 266 / GpuMcu 237 / CP 416
  / ROP 117 / CU 236` and Verilator 426.098 s. Default legacy contracts on
  the opt-in model with `DTLB_CTL=0` stay 1,018/6,138/3,066, G3 297 /
  `max_pending=2`, L1D/L1I/L2 410/306/1,064, two-stage RTL exact and gfxvm
  RTL unchanged.

Not claimed in this slice: PCIe/transport framing, page-request (device->
host page-fault) messages, multi-level/multi-outstanding invalidations,
per-device independent acknowledge ports (single consolidated local ack),
48-bit VA, exact VA-range matching on per-engine CP/CU/graphics MMUs (they
conservatively flush by ASID), exact VA-range PWC matching (PWC is keyed by
PTE address and matching-ASID/VMID entries are dropped), hardware A/D,
nested stage-1 PTE-GPA translation, two-stage on CP/CU/MCU, independent async
DMA/scanout translation, and MCU device-IOMMU unification with the shared
hierarchy.

## 11. Bounded cross-engine coherent I/O invalidation and fence broadcast (G4.4.4a)

Status: **opt-in RTL/model/full-RTL slice added** with `AuroraConfig.cohIo`
(`AURORA_COH_IO=1 JOBS=2 scripts/build_sim.sh`, separate
`build/rtl-cohio`, `build/rtl-blocks-cohio`, `build/obj_dir_cohio`).
The default build (`cohIo=false`) instantiates no coordinator, adds no CU/DMA
ports, reads zero from the `COH_IO_*` window, ignores its writes and leaves
every existing cycle and ABI contract bit-identical. The opt-in profile is a
separate build, not combined with the other opt-in profiles in
`scripts/build_sim.sh`. Even in that build `COH_IO_CTL.bit0` resets clear, so
the runtime path emits no traffic until software enables it.

### 11.1 Module, command/epoch model and ordering

`CohIoCoordinator` (`hw/src/main/scala/aurora/CohIoCoordinator.scala`) owns a
four-entry FIFO of coherence-domain commands and a deterministic state machine
(`idle -> L2 flush (flush/fence only) -> ordered participant dispatch/ack`).
It is a bounded coherence-maintenance coordinator, not a cache-coherent
interconnect or an ATS/PRI endpoint.

- **Explicit domain/epoch descriptor.** `COH_IO_DESC` carries a 2-bit command
  (`0` invalidate, `1` flush, `2` fence; `3` is the reserved/unsupported
  encoding), a 4-bit coherence domain (`0..3` supported; `4..15` rejected
  loudly), an 8-bit request epoch (`[15:8]`) and an 8-bit master mask
  (`[23:16]`; bit0 CP, bit1 CU group, bit2 MCU, bit3 DMA; zero or bits
  `[7:4]` reject loudly). Reserved bits `[7:6]` and `[31:24]` reject loudly.
  Rejections are side-effect-free (no queue move/tail advance) and distinct
  fault codes make the cause explicit: `1` bad descriptor/reserved bits,
  `2` disabled doorbell, `3` queue full, `4` unsupported command,
  `5` unsupported/empty master mask, `8` unsupported domain.
- **Per-domain stale epoch.** Each domain records the last cleanly applied
  epoch. Once a domain has completed once, a queued command with
  `epoch <= domainEpoch` retires stale immediately with no L2 or participant
  traffic, increments the stale counter and sets the completion record's stale
  bit; it does not advance the applied epoch or command counters. A new
  higher epoch in the same domain applies normally; an untouched domain
  applies its first epoch (including `0`).
- **L2 writeback ordering.** `INVALIDATE` never touches the L2;
  `FLUSH`/`FENCE` first join the top-level single-outstanding L2 flush
  sequencer (`l2FlushStart`/`l2FlushDone`, existing boundary-release FSM) so
  every dirty L2 line is written back to the backing store before any local
  cache copy is dropped. When the L2 is absent/bypassed the L2 phase is
  skipped without traffic.
- **Fixed-order participant broadcast and ordered acks.** Participants are
  dispatched one at a time in fixed order CP (master id 1) -> CU group (id 2)
  -> MCU (id 3) -> DMA (id 4). The coordinator pulses `mstStart` and holds
  `mstBusy`/`mstSel` until the selected master returns a one-cycle `mstAck`;
  only then is the next master dispatched. The CP participant flushes the
  CP-VM TLB/PWC and acknowledges once the CP is idle; the CU group broadcasts
  to every CU, flushes each CU's L1D, L1I and private/shared texture invalidate
  path, and acknowledges only once every CU has applied the flush and is
  idle; the MCU participant flushes its device-IOMMU TLB/PWC through the
  existing `iommuInvAll`/`iommuInvAck` path; the DMA participant pulses both
  copy queues' quiescence handshake and acknowledges only when both queues are
  idle (the DMA has no local data cache). Per-master accepted-ack counters
  (`ACK_CP/CU/MCU/DMA`) record every accepted acknowledgement, including a
  re-acknowledgement on a retry.
- **Completion and fence semantics.** A clean command retires only after all
  selected participants acknowledged (and, for flush/fence, after the L2
  writeback completed). `COMPLETED` counts every retired command (clean,
  stale or faulted); `INVALIDATES`/`FLUSHES`/`FENCES` count clean applied
  commands by kind; `FENCE_ACK` publishes the 32-bit `FENCE_SEQ` captured at
  enqueue for a clean fence; `QUEUE_SEQ[7:0]`/`[15:8]` are the next enqueue
  and completed sequence numbers; `LAST_COMPLETION` records sequence, command,
  domain, stale/faulted/exhausted flags, retries used and request epoch; the
  applied epoch advances only on clean completions.
- **Timeout/retry/fault evidence.** `TIMEOUT[15:0]` bounds each L2 flush wait
  and each participant-ack wait (zero behaves as 1), `TIMEOUT[19:16]` is the
  retry budget. `CTL.bit1` withholds acknowledgement progression
  deterministically for tests (models an unresponsive participant). On timeout
  `TIMEOUTS`/`FAULTS` increment and `LAST_FAULT` records code `6` (master id,
  domain, command, attempt, nonterminal); if retries remain the whole command
  restarts from the L2 phase/participant head and re-broadcasts; otherwise it
  retires with code `7`, terminal flag set, completion faulted+exhausted and
  no applied counter/epoch change. `LAST_FAULT` fields are exact:
  `[7:0]` code, `[15:8]` sequence, `[19:16]` master id (`0` none, `1` CP,
  `2` CU, `3` MCU, `4` DMA, `5` L2 flush), `[23:20]` domain,
  `[25:24]` command, bit26 terminal, `[31:27]` attempt.
- **Interrupts.** `COH_IO_IRQ` holds the RW `[1:0]` completion/fault mask and
  W1C pending bits at `[9:8]` (new events win in the same cycle);
  `STATUS` exposes enabled/busy/idle/hold/pending/irq/retrying and the active
  master id at `[11:8]`. The coordinator `irq` is ORed into the top-level
  interrupt line (gated by `CTL.irqEnable` and mask; reset disabled).

### 11.2 Host window (`COH_IO_*`, `0x25a0..0x25ff`)

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x25a0` | `COH_IO_CAP` | RO | bit0 present, bit1 queue, bit2 timeout/retry, bit3 stale-epoch, bit4 IRQ, bit5 flush, bit6 fence, bit7 hold; `[15:8]` queue depth 4, `[23:16]` supported master mask `0x0f`, `[31:24]` version 1 (`0x010f04ff`; zero without the opt-in build) |
| `0x25a4` | `COH_IO_CTL` | RW | bit0 enable; bit1 hold acknowledgement progression; bit2 IRQ enable |
| `0x25a8` | `COH_IO_DOORBELL` | W1P | bit0 enqueue the current descriptor |
| `0x25ac` | `COH_IO_DESC` | RW | `[1:0]` command, `[5:2]` domain, `[7:6]` reserved zero, `[15:8]` epoch, `[23:16]` master mask, `[31:24]` reserved zero |
| `0x25b0` | `COH_IO_TIMEOUT` | RW | `[15:0]` wait cycles (0 behaves as 1), `[19:16]` max retries |
| `0x25b4` | `COH_IO_FENCE_SEQ` | RW | 32-bit fence sequence captured at enqueue |
| `0x25b8` | `COH_IO_FENCE_ACK` | RO | last cleanly completed fence sequence |
| `0x25bc` | `COH_IO_STATUS` | RO | bit0 enabled, bit1 busy, bit2 idle/empty, bit3 hold, bit4 completion IRQ pending, bit5 fault IRQ pending, bit6 IRQ asserted, bit7 retrying, `[11:8]` active master id |
| `0x25c0` | `COH_IO_QUEUE_COUNT` | RO | pending commands 0..4 |
| `0x25c4` | `COH_IO_QUEUE_SEQ` | RO | `[7:0]` next enqueue sequence, `[15:8]` completed sequence |
| `0x25c8` | `COH_IO_COMPLETED` | RO | retired commands (clean, stale or faulted) |
| `0x25cc` | `COH_IO_INVALIDATES` | RO | clean invalidate commands applied |
| `0x25d0` | `COH_IO_FLUSHES` | RO | clean flush commands applied |
| `0x25d4` | `COH_IO_FENCES` | RO | clean fence commands applied |
| `0x25d8` | `COH_IO_ACK_CP` | RO | accepted CP acknowledgements |
| `0x25dc` | `COH_IO_ACK_CU` | RO | accepted CU-master-group acknowledgements |
| `0x25e0` | `COH_IO_ACK_MCU` | RO | accepted MCU acknowledgements |
| `0x25e4` | `COH_IO_ACK_DMA` | RO | accepted DMA acknowledgements |
| `0x25e8` | `COH_IO_TIMEOUTS` | RO | wait timeout events |
| `0x25ec` | `COH_IO_FAULTS` | RO | fault events (rejects + timeout events) |
| `0x25f0` | `COH_IO_LAST_FAULT` | RO | `[7:0]` code, `[15:8]` seq, `[19:16]` master, `[23:20]` domain, `[25:24]` cmd, bit26 terminal, `[31:27]` attempt |
| `0x25f4` | `COH_IO_LAST_COMPLETION` | RO | `[7:0]` seq, `[9:8]` cmd, `[13:10]` domain, bit14 stale, bit15 faulted, bit16 exhausted, `[20:17]` retries used, `[28:21]` request epoch |
| `0x25f8` | `COH_IO_EPOCH` | RO | `[7:0]` applied epoch, `[15:8]` last request epoch, `[23:16]` stale count, `[31:24]` total retries |
| `0x25fc` | `COH_IO_IRQ` | RW/W1C | read `[1:0]` mask, `[9:8]` pending; write `[1:0]` mask, W1C `[9:8]` clear |

The window occupies the assigned disjoint `0x25a0..0x25ff` reservation,
between the A2h doorbell/MSI window (ends `0x2540`) and the shared L0T window
(starts `0x2600`); it is checked by `tests/test_host_regs.py` and mirrored as
`REG_COH_IO_*` in `sim/main.cpp`. Default builds read all zero and ignore
writes. `sim/main.cpp` also adds an async `LA <code> <grid> <block> <const>
<entry>` script command so a directed script can drive host coherence
commands while a real kernel is running; existing script commands are
unchanged.

### 11.3 Integration and opt-in ports

- `ComputeUnitIO` gains optional `cohInvalidate`/`cohAck` inputs only when
  `c.cohIo` is true; the pulse flushes L1D, L1I and the texture cache in each
  CU and acks one cycle after the flush. The default CU port ABI is unchanged.
- `DmaEngine` gains optional `cohInvalidate`/`cohAck` ports only when
  `c.cohIo` is true; the pulse requests quiescence of both copy queues and
  `cohAck` pulses once both queues are idle. The default DMA port ABI is
  unchanged.
- `AuroraTop` wires the coordinator into the existing CP-VM flush
  (`cp.io.vmFlush`), MCU device-IOMMU flush (`mcu.io.iommuInvAll` +
  `iommuInvAck`), CU `cohInvalidate`/`cohAck` and DMA handshake, plus the
  existing L2 flush sequencer (extra mask bit 5; an extra false OR term in the
  default build) and the top interrupt line. No new memory master/arbiter slot
  is added.
- The CU group acknowledgement waits for every CU to have applied the flush and
  for `!cuBusy`, so a command targeting a running CU stays visibly parked on
  active master CU instead of completing early.

### 11.4 Verification and honest limits

- Independent model `tests/test_coh_io_model.py` (12 tests, including seeded
  random invariants) covers domains/epochs, ordering, L2 flush ordering,
  queue full/FIFO, stale suppression, malformed/unsupported matrix, timeout/
  retry/exhausted evidence, L2 flush timeout, IRQ mask/W1C.
- Directed Verilator bench `python3 tests/cohio/run_coh_io.py` builds
  `CohIoCoordinator` and models programmable per-master ack delays and L2
  flush latency, checking dispatch order, exact ack/command/epoch/fault
  counters, queue FIFO, timeout/retry/exhausted faults, L2 timeout master id 5,
  active-master status and IRQ mask/W1C.
- Full-RTL differential `python3 tests/run_coh_io_sim.py --sim
  build/obj_dir_cohio/aurora_sim` on the opt-in build proves: FLUSH writes a
  dirty L2 line to the backing store before participant acks (backing dump
  pre/post); a spinning kernel's cached stale flag/data line survives host
  coherent writes until a CU-participating INVALIDATE drops it, after which
  the kernel completes with the new data byte-exact, while the same script
  excluding the CU participant leaves the kernel running; a FENCE publishes
  `FENCE_ACK`; stale epoch suppresses traffic/counters; a real delay kernel
  parks the ordered-ack command on active master CU with CP acked and
  CU/MCU/DMA counters unchanged until the kernel retires; timeout/retry under
  hold-ack recovers cleanly; a terminal exhausted fault reports exact
  `LAST_FAULT`/`LAST_COMPLETION`/`EPOCH` fields and IRQ W1C. On a default
  build the same script verifies all 24 window words read zero before and
  after writes.

Not claimed in this slice: no coherent fabric/protocol (ACE-Lite/CHI-class or
native), no per-line ownership/sharing state, no ATS/PRI page-request
transport, no full scanout or MCU aperture IOMMU unification with the shared
hierarchy, no 48-bit VA or four-level page-table container, no hardware A/D,
no two-stage translation on CP/CU/MCU, no DMA/copy or scanout translation,
and no weak/TSO visibility model. The coordinator is host-ordered maintenance
across the existing physical/L2 path: it drops local L1D/L1I/TMU copies,
quiesces the copy DMA, flushes CP-VM/MCU IOMMU and L2 writes back, rather than
keeping caches coherent continuously. `FLUSH` and `FENCE` share the same L2
writeback+invalidate path; `FENCE` additionally publishes the captured fence
sequence and has its own clean counter. The default single-CU profile is the
primary verified configuration; the CU-group handshake broadcasts to all CUs
in multi-CU builds but only the default 1-CU build is run in the full-RTL
differential here.

## 12. Bounded MCU aperture/device-IOMMU shared-MMU unification (G4.4.4b)

Status: **opt-in profile, RTL + model verified** (`AuroraConfig.mcuSharedMmu`,
`AURORA_MCU_SHARED_MMU=1`, separate profile directories `build/rtl-mcuio`,
`build/rtl-blocks-mcuio`, `build/obj_dir_mcuio/aurora_sim`). It requires
`sharedMmu=true` at elaboration and adds no new top-level MMIO window, no
memory master and no changed port on the default blocks.

### 12.1 Contract and runtime selection

- The legacy private `DeviceIommu` path remains the reset/default behaviour
  even in the opt-in build: firmware must write `IOMMU_CTL` bit1=1 (shared
  mode, together with bit0=1 enable) to route MCU aperture translations
  through the top-level `SharedMmu` service. `IOMMU_CTL` bit0=0 stays the
  byte-for-byte bypass path (`PA = IOVA[39:0]`) and bypasses the overflow
  check; default firmware and the G4.5 self-test keep using the private path
  unchanged.
- `IOMMU_PASID` packs `PASID[2:0]` (also the shared ASID) and an explicit
  8-bit `VMID` in bits `[10:3]`; bits `[31:11]` are reserved. The MCU
  context tag comes from `CONTEXT_ID[7:0]`, and requests carry
  `engine = 3 (MCU)`. The synthetic Sv39 `satp` remains
  `MODE=8, ASID=PASID, PPN=PASID-table root`.
- `IOMMU_STATUS` keeps its low layout and adds capability bits:
  bit19 = `mcuSharedMmu` built, bit20 = shared mode selected. A rejected
  control write leaves the previous enable/shared mode unchanged and latches
  sticky fault code 10 (`FAULT_UNSUPPORTED_MODE`); `IOMMU_FAULT_CLEAR`
  clears it with the ordinary fault record.
- Device permission policy is preserved from the G4.5 block: supervisor data
  access (`user=0`, `exec=0`) with `SUM=1`/`MXR=1` in both the private MMU and
  shared service. U pages and execute-only pages are readable by the device,
  while R/W/X permission mismatches and missing A/D remain faults 3 and 7.
- The shared TLB/PWC is keyed by `(ASID, VMID, VA)` (global leaves match all
  tags), so MCU fills are reusable by CP/CU/graphics and vice versa when the
  tags and root match; changing `PASID` or `VMID` cannot alias cached entries.
  `AuroraConfig.mcuSharedMmu` requires `sharedMmu=true`, and the normal
  `AURORA_SHARED_MMU` profile rejects the combination in `build_sim.sh` as a
  separate open profile.

### 12.2 Invalidation, flush coordination and root changes

- In shared mode, `IOMMU_TABLE_LOAD` completion pulses a shared flush-all
  (root table changes cannot leave stale translations in any engine);
  `IOMMU_FLUSH` maps to shared flush-all; `IOMMU_FLUSH_PASID` maps to shared
  flush-by-ASID with the current 3-bit PASID zero-extended to the 9-bit ASID.
  Entering shared mode (0->1) also pulses flush-all so entries from a
  previously loaded legacy table cannot be reused.
- Existing shared shootdowns (`SH_MMU_FLUSH_ALL/ASID/VMID`, `CP_VM_FLUSH*`,
  legacy `MMU_FLUSH*`, CP same-ASID root changes, opt-in DTLB/coh paths as
  wired by their profiles) drain and invalidate the same central TLB/PWC, so
  MCU shared entries are dropped by CP/CU/graphics-initiated shootdowns and
  MCU-initiated flushes reach them too. PWC entries matching the ASID/VMID
  are conservatively dropped; the shared drain pauses new requests until the
  invalidation applies, including the request immediately following
  `IOMMU_FLUSH_PASID`.
- External device-IOMMU invalidation inputs (`iommuInvAll/Pasid/Ack`) keep
  their existing legacy/DTLB/coh semantics; the shared profile forwards only
  firmware-local flush/table-reload events into the shared controller to
  avoid double-counting shootdowns already supplied by the top-level shared
  flush wiring.

### 12.3 Fault attribution and unsupported combinations

- The shared window records `SH_MMU_LAST_FAULT_INFO` (code, valid, write,
  exec), `SH_MMU_LAST_FAULT_TAGS` (ASID, VMID, context, engine=3),
  `SH_MMU_LAST_FAULT_ADDR_LO/HI` (exact IOVA) and the new
  `SH_MMU_FAULT_MCU` (`0x18e8`) counter; `DeviceIommu`'s sticky record keeps
  the exact 40-bit IOVA, PASID, access and code for the MCU formula.
- Loud rejection matrix:
  - reserved `IOMMU_CTL` bits `[31:2]`, or selecting shared mode when the
    build lacks `mcuSharedMmu`: sticky fault code 10, no state change;
  - reserved `IOMMU_PASID` bits `[31:11]`: code 10, no state change;
  - missing/unloaded/invalid PASID context: code 9 (shared or legacy);
  - a 40-bit aperture IOVA sum with carry out of bit 39 (`MEM_BASE + offset`
    > 40 bits) in shared mode: code 11 (`FAULT_APERTURE_WIDTH`), no wrap or
    alias;
  - a 40-bit IOVA with bit 39 set: non-canonical IOVA code 1 from the shared
    walker, exact 40-bit address preserved;
  - graphics two-stage/nested requests in the shared hierarchy remain
    rejected loudly by `GfxMemTranslator` (codes 10/12), and MCU has no
    nested two-stage mode.
- Deliberate limits: 3-bit PASID (8 contexts), 8-bit VMID, 39-bit canonical
  Sv39 IOVA within a 40-bit aperture, single-outstanding aperture, no
  PASID-table walk per request, no ATS/PRI or PCIe page-request transport,
  no scanout translation, no 48-bit VA/four-level container, no hardware A/D
  update. The default build/profile, all block ABIs and every checked-in
  cycle contract are unchanged.

### 12.4 Evidence

- Independent model/unit tests: `tests/test_mcu_shared_mmu_model.py` (9 tests:
  config requirement, control/pasid decode rejection, mapped/remapped/unmapped/
  permission/AD/MXR/SUM, ASID/VMID sharing, global leaves and flush scopes,
  VA-range/root-reload, overflow/non-canonical, fault attribution, seeded
  random differential against the independent Sv39 walker).
- Standalone shared-MMU bench updated (`tests/shared_mmu/run_shared_mmu.py`,
  `tb_shared_mmu.cpp`) with an MCU-engine phase (`engine=3` shares a
  CP-fillable TLB entry and increments `faultMCU`/last-fault tags): PASS 43
  requests (`faultMCU=1`, 8 faults, 7 shootdowns).
- Full-RTL differential `tests/mcu/run_mcuio.py` on the opt-in simulator:
  two tiny RV32I firmware images loaded through the normal host RAM path run
  the main aperture mapped/remapped/unmapped/permission/AD/PASID/VMID/root
  change/config-fault/overflow/non-canonical/bypass matrix and a real
  CP-context cross-engine hit/flush scenario. Measured result: PASS main
  (`sh_req=25 hits=10 miss=14 walks=14 lines=27 faultMCU=4 flushAll=3
  flushAsid=1`, 43 result words and five 32-byte memory dumps matching the
  independent model) and PASS cross-engine (`cp_hits=2 walks=2`,
  shared hits 0->2->3, shared walks 0->2->3 across CP fill, MCU re-read and
  host-flush remap; 78.73 s via CTest). Evidence is recorded in
  `docs/06-verification.md`.

## 13. Bounded MMU-translated texture addresses (G6.6q.4b)

**Opt-in profile.** `AuroraConfig.textureMmu` (`AURORA_TEX_MMU=1`, requires
`useMmu=true`; a separate build profile and object directory) lets a texture
descriptor opt into Sv39 guest-VA translation of its sampled/TEX/TLD/TXL line
addresses through the existing per-CU Sv39 MMU (or the A1d `SharedMmu`
service when `sharedMmu=true`) without adding a second TLB/PWC/walker. Default
`textureMmu=false` builds retain physical descriptor-computed fetching and
every checked-in cycle contract. The translation path is bounded: line
granularity is the existing 64-byte texture cache/L1/L2 ABI; the descriptor
record itself stays in the physical constant bank at the physical
`descAddr`; only the computed texel/tap byte addresses are translated. There
is no new memory master or arbiter slot (the existing per-CU MMU walker master
or shared walker master is reused).

**Descriptor paging extension (bytes 48..63).** The existing 48-byte texture
descriptor at `descAddr` is extended by 16 bytes that already fall inside the
two 64-byte cache lines fetched by the descriptor read (the runner/writer
writes them at `descAddr+48`; default descriptors have them zero):

| Word | Bits | Meaning |
|---|---|---|
| `EXT0` | `[27:0]` | root PPN (`root PA = PPN << 12`) |
| `EXT0` | `[31:28]` | reserved zero |
| `EXT1` | `[8:0]` | ASID (placed at `satp[52:44]`, upper ASID bits zero) |
| `EXT1` | `[16:9]` | VMID cache tag |
| `EXT1` | `[18:17]` | mode: `0` physical (all 16 extension bytes must be zero), `1` Sv39 guest-VA translation, `2/3` reserved and rejected loudly |
| `EXT1` | `[31:19]` | reserved zero |
| `EXT2` | `[31:0]` | magic `0x5445584d` ("TEXM") required for mode 1; must be zero for mode 0 |
| `EXT3` | `[31:0]` | reserved zero |

Mode 1 constructs `satp = {MODE=8, 7'b0, ASID[8:0], 16'b0, rootPPN[27:0]}` and
uses supervisor reads (`user=false, sum=true, mxr=false`, write=false,
exec=false) on the per-CU/shared translation ports. `TEX`, `TLD`, `TXL` and
the shared tap path (`TEX.GRAD`/`TEX.CUBE`) translate each computed tap byte
address (`curTapAddr64`) before the cache lookup, so cache lookup/tagging uses
the translated physical address (a VA remap cannot alias cached lines). The
16-byte extension is parsed in the opt-in profile only; disabled/default
builds ignore bytes 48..63 exactly as before.

**Root/ASID/VMID tagging and invalidation.** In a `textureMmu` build the
per-CU MMU and `SharedMmu` TLB/PWC tags gain the request root PPN (and the
local MMU gains VMID matching) in addition to the existing ASID/global tags:
a non-global entry matches only when root, ASID and VMID all match, and a
global leaf still matches every tag. Thus two descriptors may name different
page-table roots under the same ASID/VMID without aliasing even without a
flush. Descriptor extension/format rejects and translation page faults use
the existing texture response codes (code 1 for descriptor/format rejection,
code 3 for an MMU translation fault) and leave the kernel fault record/ISA
path intact; the next request after a response fault returns the unit to
idle (recovery). Existing MMU flush paths (`MMU_FLUSH`, `MMU_FLUSH_ASID`,
shared shootdowns, CP auto-flush) also invalidate the texture cache and the
shared L1T/L0T service in this profile so a leaf-PTE remap + flush refetches
through the new mapping; host coherent writes and device-write snoops retain
their existing line-invalidation hooks.

**Loud rejections.** In mode 1 the descriptor parser rejects (texture fault
code 1, no translation request issued) mode 2/3, non-zero reserved extension
bits, a wrong magic, any non-zero extension on a mode-0 descriptor, and
compressed formats (BC1..BC5 and ASTC, format IDs 4..11 and 16..59). The
bounded translated profile therefore supports the uncompressed RGBA8/depth
format range (including integer nearest/TLD and mip/array/cube/volume
geometry), while compressed descriptors remain physical-only. Setting
`TEX_MMU_CTL.enable=0` rejects a mode-1 descriptor loudly rather than silently
falling back to physical. Malformed base VAs fault through the MMU detailed
codes (noncanonical 1, invalid PTE 2, permission 3, reserved 4, misaligned 5,
bad satp 6, A/D 7, privilege 8), exposed in the evidence window below.

**Host window (`TEX_MMU_*`, `0x268c..0x26bf`, 13 words).** Occupies only the
assigned `0x268c..0x26bf` free reservation after `ROP_WIDE3` (ends `0x2688`)
and before A2h.2 (starts `0x26c0`); default builds read zero and ignore
writes.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x268c` | `TEX_MMU_CAP` | RO | bit0 built, bit1 Sv39, bit2 descriptor root/ASID/VMID, bit3 uncompressed-only, bit4 TEX/TLD/TXL, `[11:8]` ASID bits 9, `[15:12]` version 1, `[23:16]` max VA bits 39, `[31:24]` root PPN bits 28 (`0x1c27191f`) |
| `0x2690` | `TEX_MMU_CTL` | RW/W1P | bit0 enable translation (reset 1 in the opt-in build), bit1 W1P clear sticky last-fault valid; bits `[31:2]` must be zero (writes with reserved bits are ignored) |
| `0x2694` | `TEX_MMU_REQUESTS` | RO | translated texture line requests accepted |
| `0x2698` | `TEX_MMU_MAPPED` | RO | successful translations |
| `0x269c` | `TEX_MMU_TLB_HITS` | RO | TLB hits attributed to texture requests |
| `0x26a0` | `TEX_MMU_WALKS` | RO | TLB misses entering the walker (PWC hits included) |
| `0x26a4` | `TEX_MMU_FAULTS` | RO | translation page faults (TexResp code 3) |
| `0x26a8` | `TEX_MMU_REJECTS` | RO | descriptor/format rejections (TexResp code 1) |
| `0x26ac` | `TEX_MMU_FLUSHES` | RO | MMU flush/flush-ASID pulses applied to the texture path |
| `0x26b0` | `TEX_MMU_LAST_FAULT_INFO` | RO | `[7:0]` detailed code, bit8 valid, `[10:9]` kind (0 translation fault, 1 descriptor/format reject), `[16:11]` lane |
| `0x26b4` | `TEX_MMU_LAST_FAULT_ADDR_LO` | RO | faulting guest VA (translation) or descriptor base (reject), low 32 bits |
| `0x26b8` | `TEX_MMU_LAST_FAULT_ADDR_HI` | RO | high 32 bits |
| `0x26bc` | `TEX_MMU_LAST_FAULT_TAGS` | RO | `[8:0]` ASID, `[16:9]` VMID, `[24:17]` CU index |

Counters are free-running since block reset and summed across CUs; the last
fault is sticky until `TEX_MMU_CTL.bit1` clear (or reset) and reports the
lowest-index valid CU in multi-CU builds. TLB hit/walk attribution snapshots
the shared/per-CU MMU counters around each accepted texture request (the MMU
remains single-outstanding per port, so no other request can interleave);
`MAPPED + FAULTS = REQUESTS` for a run without descriptor rejects. The
existing `SH_MMU_*`/`MMU_FAULT*` windows remain unchanged and continue to
report aggregate/shared-hierarchy and core fault evidence.

**Integration details.** `MmuPortArbiterExt` adds a third single-outstanding
round-robin port to the CU's per-CU MMU (or the CU's existing `SharedMmu`
client port) for texture requests, carrying per-request `satp`/`enable`/
`vmid`/`sum`/`mxr` context; `TextureUnit` (and `TmuSliceUnit`) expose optional
`TexMmuReq`/`MmuResp`/control/stats ports only with `textureMmu=true`, and
`ComputeUnitIO` exposes optional `texMmuCtl`/`texMmuStats` (plus
`sharedMmuStats` for the shared-MMU attribution case). The local per-CU MMU's
`MmuPortCtx` sideband and VMID/root TLB/PWC tags are elaborated only in the
opt-in build. Default CU/block/top port lists and cycle contracts are
unchanged.

**Honest limits.** This slice is a bounded single-outstanding texture-address
translation profile, not physical four-TMU/SM sampler replication and not a
full nested two-stage CP/CU/DMA path: only the texture tap line fetch is
translated (the descriptor record and constant-bank/LDC accesses remain
physical), compressed formats are rejected under translation, there is no
per-descriptor `MMU_ENABLE` register beyond the extension mode/CTL enable, and
the descriptor extension is limited to a 28-bit root PPN/9-bit ASID/8-bit VMID.
`AuroraConfig` continues to reject unsupported profile combinations loudly;
no hardware A/D or PTE writeback is added (A/D remains fault-and-software-
manage). Multi-CU last-fault selection is priority based, and the opt-in
profile's full layout is described in the verification table
`docs/06-verification.md`.

## 14. Bounded ATS/PRI page-request and invalidation service (G4.4.4c)

**Opt-in profile.** `AuroraConfig.atsPri` (`AURORA_ATS_PRI=1`) elaborates the
clean-room bounded `AtsPri` service (`hw/src/main/scala/aurora/AtsPri.scala`)
and its host window `ATSPRI_*` at `0x28c4..0x28ff` (15 32-bit registers; last
word `0x28fc`, end sentinel `0x2900`). The profile is separate: it requires
`useMmu=true`, `sharedMmu=true` and `tlbInvalidation=true` (and rejects
`textureMmu`, `cohIo`, `mcuSharedMmu`, `scalarExport` and other opt-in profile
combinations loudly at elaboration/build time). It builds into
`build/rtl-atspr`, `build/rtl-blocks-atspr` and
`build/obj_dir_atspr/aurora_sim`. Default builds instantiate no module, add no
ports, read every window word as zero and ignore writes, preserving every
checked-in cycle/ABI contract. This is not a PCIe endpoint/TLP transport, a
real host IOMMU, a 48-bit/four-level VA implementation or scanout translation.

### 14.1 Descriptor contract and validation

The service owns a four-entry FIFO of PRG page-request and PRGI
page-request-group invalidation descriptors. Software writes `DESC`, `VA_LO`,
`VA_HI`, `RANGE_TIMEOUT` and rings `DOORBELL`; an accepted descriptor captures
the current `globalEpoch` and is retired in FIFO order. Descriptor fields:

| Field | Bits | Meaning |
|---|---|---|
| opcode | `DESC[1:0]` | `0` PRG page request, `1` PRGI page-request-group invalidation; `2/3` unsupported |
| access | `DESC[4:2]` | `0` read, `1` write, `2` exec; `3..7` unsupported |
| perm | `DESC[8:5]` | `R,W,X,U` page permission bits |
| form | `DESC[10:9]` | `0` bounded PRG/PRGI form; `1..3` unsupported request/response forms |
| scope | `DESC[12:11]` | PRGI: `0` global, `1` VMID, `2` ASID, `3` VA-range; PRG requires `0` |
| ASID | `DESC[21:13]` | 9-bit ASID/PASID |
| VMID | `DESC[29:22]` | 8-bit VMID |
| user | `DESC[30]` | request privilege bit (must equal `perm.U`) |
| reserved | `DESC[31]` | must be zero |
| VA | `VA_HI:VA_LO` | descriptor VA; 4 KiB aligned and low 39-bit canonical (no 48-bit/high-half VA) |
| pages | `RANGE_TIMEOUT[7:0]` | `1..64` 4 KiB pages for PRG or PRGI VA-range; page index plus count must stay inside the 27-bit Sv39 page space |
| timeout | `RANGE_TIMEOUT[23:8]` | wait cycles, `0` behaves as `1` |
| max retries | `RANGE_TIMEOUT[27:24]` | retry budget `0..15` |
| reserved | `RANGE_TIMEOUT[31:28]` | must be zero |

Validation priority at the doorbell is: disabled -> unsupported form ->
unsupported opcode -> unsupported access -> malformed descriptor/range
(reserved bits, PRG scope, alignment/canonical/overflow, page count) -> bad
permission (empty `R/W/X` or `W` without `R`) -> privilege mismatch
(`user != perm.U`) -> requested access not permitted (`read` needs `R`, `write`
needs `W&R`, `exec` needs `X`) -> queue full. A rejected doorbell increments
the fault/reject counters and latches `LAST_FAULT` (code, next sequence,
opcode, scope, terminal, attempt) but never consumes a queue slot, sequence
number or translation/flush traffic.

### 14.2 Execution, response ordering and flush coordination

Each PRG descriptor moves the FIFO head into `sPrgResp` and presents an
ordered response record (`prgValid`/`prgReady` with sequence, ASID, VMID, VA,
pages, access, permission and response code `0` success or `2` response
failure). A response is clean only when accepted while `CTL.hold` is clear;
otherwise backpressure cycles are counted and the wait times out, retries if
the budget remains, or retires as a terminal response-failure fault. PRG
responses are strictly head-only and FIFO-ordered; the next descriptor cannot
start until the current one retires.

Each PRGI descriptor emits one-cycle invalidation broadcasts in the same scope
encoding as the `DTLB` protocol: global (`invAll`), VMID (`invVmid` +
`invVmidVal`), ASID (`invAsid` + `invAsidVal`), or VA-range (`invVa` +
`invVaVal`/`invVaPages`/`invVaAsid`/`invVaVmid`). The top level ORs these
pulses into the existing CP-VM, CU, graphics, SharedMmu and device-IOMMU
flush paths with the same conservative widening as `TlbInvalidation`
(CP/CU/graphics widen VMID to flush-all and VA-range to flush-by-ASID;
the shared hierarchy receives the exact scope; the device IOMMU maps ASID
values below eight to its PASID and otherwise flushes all). `AtsPri` waits for
a consolidated acknowledgement (`MCU device-IOMMU flushAck` plus the
`SharedMmu` applied-flush pulse); `invBusy` (shared-hierarchy drain) and
`startBlock` (a pending/active `TlbInvalidation` queue) defer dispatch and
count backpressure. `TlbInvalidation` has start priority: while a PRGI flush
is active its `localBusy` includes `AtsPri.invActive`, so the two queues
serialize their broadcasts and never interleave. Stale non-global PRGI
descriptors captured before a completed global invalidation retire with no
pulse, increment the stale counter and set the stale completion bit.

### 14.3 Host window (`ATSPRI_*`, `0x28c4..0x28ff`)

The window occupies only the assigned free reservation directly after
`MEMHINT` (ends `0x28c4`) and is disjoint from every other host window; default
builds read zero and ignore writes. `ATSPRI_CTL.bit0` resets clear.

| Offset | Name | Access | Meaning |
|---|---|---|---|
| `0x28c4` | `ATSPRI_CAP` | RO | capability/geometry: bits 0..7 present/PRG/PRGI/retry/timeout/stale/IRQ/flush, `[15:8]` queue depth 4, `[23:16]` max pages 64, `[31:24]` version 1 (`0x0140_04ff`) |
| `0x28c8` | `ATSPRI_CTL` | RW | bit0 enable, bit1 hold response/ack, bit2 IRQ enable |
| `0x28cc` | `ATSPRI_DOORBELL` | W1P | bit0 enqueue current descriptor |
| `0x28d0` | `ATSPRI_DESC` | RW | descriptor opcode/access/perm/form/scope/ASID/VMID/user/reserved |
| `0x28d4` | `ATSPRI_VA_LO` | RW | descriptor VA `[31:0]` |
| `0x28d8` | `ATSPRI_VA_HI` | RW | descriptor VA `[63:32]` |
| `0x28dc` | `ATSPRI_RANGE_TIMEOUT` | RW | pages `[7:0]`, timeout `[23:8]`, max retries `[27:24]`, reserved `[31:28]` |
| `0x28e0` | `ATSPRI_STATUS` | RO | bit0 enabled, bit1 busy, bit2 idle/empty, bit3 hold, bit4 completion IRQ pending, bit5 fault IRQ pending, bit6 IRQ asserted, bit7 retrying, `[11:8]` state (`0` idle, `1` PRG response, `2` invalidation dispatch, `3` invalidation wait-ack) |
| `0x28e4` | `ATSPRI_QUEUE` | RO | `[7:0]` pending count `0..4`, `[15:8]` tail sequence, `[23:16]` completed/head sequence, `[31:24]` peak occupancy |
| `0x28e8` | `ATSPRI_COMPLETED` | RO | retired descriptors (clean, stale or faulted) |
| `0x28ec` | `ATSPRI_COUNTERS` | RO | `[7:0]` clean PRG responses, `[15:8]` clean PRGI invalidations, `[23:16]` timeout events, `[31:24]` retries issued (8-bit wrapping) |
| `0x28f0` | `ATSPRI_EVENTS` | RO | `[7:0]` fault events (rejects + timeout events), `[15:8]` enqueue rejects, `[23:16]` backpressure wait cycles, `[31:24]` stale completions (8-bit wrapping) |
| `0x28f4` | `ATSPRI_LAST_COMPLETION` | RO | `[7:0]` seq, `[9:8]` opcode, `[11:10]` scope, `[13:12]` response code, bit14 stale, bit15 faulted, bit16 exhausted, `[20:17]` retries used, `[31:24]` epoch at completion |
| `0x28f8` | `ATSPRI_LAST_FAULT` | RO | `[7:0]` code (`1` bad desc, `2` disabled, `3` queue full, `4` unsupported form, `5` unsupported opcode, `6` unsupported access, `7` bad permission, `8` privilege, `9` permission, `10` ack timeout, `11` retry exhausted), `[15:8]` seq, `[17:16]` opcode, `[19:18]` scope, bit20 terminal, `[31:24]` attempt |
| `0x28fc` | `ATSPRI_IRQ` | RW/W1C | read: `[1:0]` mask (bit0 completion, bit1 fault), `[9:8]` pending; write: `[1:0]` mask, W1C `[9:8]` clear |

### 14.4 Verification and honest limits

Independent cycle-level model `tests/atspr/model.py` with unit tests
`tests/test_atspr.py` (validation matrix, ordered responses, queue capacity/
peak/backpressure, PRGI scopes/flush ack, stale epoch, response and
invalidation timeout/retry/terminal faults, start-block priority, IRQ mask/W1C
and seeded random FIFO invariants). Standalone Verilator bench
`tests/atspr/run_atspr.py` (`tb_atspr.cpp`) exercises the module directly;
full-RTL differential `tests/run_atspr_sim.py` compares the opt-in simulator
against the independent model cycle-for-cycle for the host-window/PRG/fault
matrix phase and then checks wired SharedMmu/CP/graphics flush counters and
`TlbInvalidation` start-block serialization. Evidence commands and results are
recorded in `docs/06-verification.md`.

**Honest gaps.** This slice is a bounded local page-request/invalidation
service, not a PCIe TLP transport or real host IOMMU: PRG descriptors are
validated and answered with ordered local responses but do not perform a page
table walk or return a translated physical address; PRGI invalidations drive
the existing GPU translation/flush hierarchy only. No 48-bit/four-level VA,
no scanout translation, no hardware A/D update, no multi-queue/outstanding
reordering beyond the four-entry FIFO, no external requester port beyond the
modeled response handshake, and no per-VA-range exact invalidation on the
per-engine CP/CU/graphics MMUs (they keep their conservative widening). The
8-bit evidence counters wrap and are intended for bounded verification runs.

## 15. G4.4.4d bounded 48-bit VA, scanout, hardware A/D, nested two-stage and ATS/PRI transport (`feature/vaiommu`)

This batch adds an opt-in **Vaiommu** service plus an extended **AtsPriVai**
transport view while keeping the default physical/MMU profiles and every
checked-in cycle/ABI contract unchanged. The profile is selected by
`AuroraConfig.vaiommu = true` (`AURORA_VAIOMMU=1`), requires `useMmu`,
`sharedMmu`, `tlbInvalidation` and `atsPri`, and is rejected as a separate
profile with `textureMmu`, `cohIo`, `mcuSharedMmu`, `scalarExport` and the
wide/atomic ROP profiles. Default builds elaborate neither `Vaiommu` nor
`AtsPriVai`: the free `VAIOMMU_*` window reads zero and ignores writes, and
the existing `ATSPRI_*` window keeps its original `AtsPri` behavior.

### 15.1 Host MMIO window (`VAIOMMU_*`, `0x2a80..0x2abf`, 16 words)

The reservation is disjoint from `ATSPRI_*` (`0x28c4..0x28ff`), `DTLB_*`
(`0x2100..0x215f`), `TS_MMU_*` (`0x1d80..0x1def`), `SH_MMU_*`
(`0x1880..0x18eb`) and every other checked-in window; default builds return
zero for all 16 words and ignore writes. `ATSPRI_*` remains at
`0x28c4..0x28ff`; `AtsPriVai` reuses it and adds no new window.

| Word | Name | Access | Contract |
|---|---|---|---|
| 0 | `CAP` | RO | bits 0..7 present/Sv48/four-level/hardware-A/D/nested/scanout/flush/range, `[15:8]` max pages 64, `[23:16]` TLB entries 64, `[31:24]` version 1 (`0x014040ff`) |
| 1 | `CTL` | RW | bit0 enable, bit1 hold response, bit2 IRQ enable, bit3 hardware A/D, bit4 A/D atomic mode (1 = atomic OR64; 0 = full-line writeback), bit5 stage-2 enable, bit6 nested stage-1 PTE GPA translation, bit7 shared cross-engine TLB/PWC tag matching, bit8 SUM, bit9 MXR |
| 2 | `CMD` | W1P | bit0 translate, bit1 scanout, bit2 flush all, bit3 flush ASID, bit4 flush VMID, bit5 flush VA range, bit6 fence, bit7 abort, bit8 clear sticky fault/status; multiple action bits 0..6 in one write reject with `FAULT_BAD_DESC` |
| 3 | `DESC` | RW | `[2:0]` engine (0 CP, 1 CU, 2 DMA, 3 MCU, 4 Raster, 5 ROP; 6 internal scanout, 7 rejected), `[5:3]` access (0 read, 1 write, 2 exec; 3..7 rejected), bit6 user, `[14:7]` context, `[23:15]` ASID/PASID, `[31:24]` VMID |
| 4/5 | `VA_LO/HI` | RW | 64-bit VA container |
| 6/7 | `SATP1_LO/HI` | RW | stage-1 satp; MODE 8 Sv39 or 9 Sv48; root PPN `[27:0]`; `[43:28]` and `[59:44]` must be zero |
| 8/9 | `SATP2_LO/HI` | RW | stage-2 satp (same MODE/root contract) |
| 10 | `CFG` | RW | scanout `[3:0]` format (0 RGBA8, 1 BGRA8, 2 RGB565, 3 R8), `[7:4]` feature (0 linear only), `[31:8]` reserved zero |
| 11 | `RANGE` | RW | `[7:0]` pages 1..64 for VA-range flush/scanout; `[27:8]` reserved zero; flush scope flags `[31:28]`: bit28 stage1-only, bit29 stage2-only (`[29:28]==3` bad), bit30 engine-filter enable, bit31 include-global; translation/scanout require high bits zero |
| 12 | `STATUS` | RO | bit0 enable, bit1 busy, bit2 idle, bit3 hold, bit4 done, bit5 fault, bit6 irq, bit7 scanout-done, `[9:8]` fault stage, `[12:10]` state category, `[23:16]` paddr high, `[31:24]` fault code |
| 13 | `RESULT_LO` | RO | last successful paddr `[31:0]` (zero on fault) |
| 14 | `GPA_LO` | RO | stage-1 GPA `[31:0]` (faulting GPA evidence on fault) |
| 15 | `DIAG` | RO | `[7:0]` GPA high, `[13:8]` translations, `[19:14]` faults, `[25:20]` A/D updates, `[31:26]` flushes (six-bit wrapping) |

### 15.2 S4.1: 48-bit/four-level container and Sv39 compatibility

`s1Mode=8` uses three levels with 9+9+9+12 VA split; `s1Mode=9` uses Sv48
four levels with 9+9+9+9+12 split. Canonical checks require bits `[63:48]`
to replicate bit47 in Sv48 and bits `[63:39]` to replicate bit38 in Sv39
(both low and sign-extended high halves are accepted for translation).
PTE shape remains clean-room Sv39-compatible: `V R W X U G A D`, `PPN[27:0]`
at `[37:10]`, reserved `[53:38]==0`, `W=1,R=0` rejected, and leaves allowed
at 4 KiB, 2 MiB, 1 GiB and (Sv48) 512 GiB with superpage alignment checks.
A non-leaf PTE at level 0 is a loud `FAULT_INVALID_LEVEL` (code 13). Engine 6/7
on a translation descriptor rejects code 9; access 3..7 rejects code 14;
unsupported satp MODE/root/ASID-field bits reject code 6; non-canonical VA
rejects code 1.

The TLB (64 entries) and PWC (32 entries) are fully tagged by stage, MODE,
ASID, VMID, root, engine, context and leaf global/span. Non-global entries
match only when all tags match (or `CTL.bit7` explicitly permits cross-engine
sharing); a `G` leaf matches every ASID/VMID/root/engine within its stage.
Per-engine default matching is proven by the RTL differential. Flush-all/
ASID/VMID/VA-range/engine/stage scopes drain the active request, apply the
invalidation, increment the epoch and `DIAG` flush counter; flush acceptance
increments the epoch immediately so in-flight walks/updates cannot refill or
persist stale TLB/PWC entries. A stage-2 flush conservatively drops all PWC
entries because nested stage-1 PWC entries cache the stage-2-translated HPA
of stage-1 PTE lines.

### 15.3 S4.3: hardware A/D update

With `CTL.bit3=0`, missing `A` (or missing `D` on a write) faults loudly with
code 7 and leaves memory untouched. With `CTL.bit3=1` the walk computes the
leaf update `pte | A | (write ? D : 0)` and persists it before filling the
TLB/PWC; a TLB hit whose cached entry lacks the needed A/D bit performs the
same persistence update on the hit without walking. `CTL.bit4=0` writes the
full modified 64-byte PTE line with full strobes; `CTL.bit4=1` issues a real
64-bit atomic OR (`AtomOp.OR`, size 8 B) at the physical PTE address. The
service tracks the translated physical PTE address even when the stage-1
page-table page lives in GPA space, so nested A/D updates land at the HPA.
If a flush changes the epoch while an update is in flight, the update still
completes in memory but TLB/PWC refill is suppressed; subsequent walks see a
fresh mapping. `FAULT_ABORTED=18`, `FAULT_BUSY=19`, `FAULT_DISABLED=20` and
`FAULT_BAD_DESC=21` complete the validation matrix.

### 15.4 S4.4: nested stage-1 -> stage-2 translation across engine classes

With `CTL.bit5=1`, stage-1 leaf GPAs are translated through the stage-2 unit
(supervisor data, SUM=1/MXR=0, write/exec preserved) to final HPA; with
`CTL.bit6=1`, every stage-1 PTE line fetch is itself translated GPA->HPA
through stage 2 (supervisor read, SUM=1/MXR=0, D not required). Stage-1
tables/pointers/leaves are GPAs while stage-2 tables are physical. Bad stage-2
MODE/root rejects code 10 stage 2; nested without stage 2 rejects code 12;
a stage-1 GPA with bit39 set when stage 2 is Sv39 (bounded 39-bit input)
rejects code 11 with the faulting PTE/leaf GPA. A fault during a stage-2
walk or PTE-fetch stage-2 translation is attributed to stage 2 with the
original VA retained and the faulting PTE/leaf GPA exposed in `GPA_LO`/DIAG.
Stage-1 and stage-2 TLB entries are distinguished by the stage tag; stage-1
leaf TLB entries cache the GPA (so a stage-2 remap+flush can re-translate the
same stage-1 translation), while stage-2 entries cache the final HPA. The
service accepts explicit engine tags for CP (0), CU (1), DMA (2), MCU (3),
Raster (4) and ROP (5) and proves all six in the directed/random differential;
it is a bounded service-level integration, not a claim that every existing
engine datapath was rewired (honest gap in `docs/06-verification.md`).

### 15.5 S4.2: scanout/display translation path

`CMD.bit1` translates and fetches `RANGE.pages` consecutive 4 KiB scanout
pages starting at the page-aligned low-half canonical VA (bounded per-mode
page limit) using engine tag 6 (internal scanout) and supervisor read
permissions, preserving request order in the single memory master and issuing
a 64-byte fetch at each translated HPA. Supported formats are RGBA8, BGRA8,
RGB565 and R8 with the linear feature only. Unsupported format (code 15),
unsupported feature (code 16), reserved CFG/RANGE bits (21/17), pages 0/65
(17), unaligned/overflowing VA (17) and non-canonical VA (1) reject loudly
before any memory fetch; a fault on page N reports stage/code/GPA and leaves
`scanout-done=0`, with earlier completed page translations counted. `CMD.fence`
completes only after drain and clears current fault status; CMD flush
commands may be queued while a scanout is active and apply after drain with
stale-epoch refill suppression.

### 15.6 S4.5: extended ATS/PRI page-request/invalidation/response transport

`AtsPriVai` reuses `ATSPRI_*` and adds bounded transport behavior under
`AURORA_VAIOMMU=1`: a four-entry request FIFO (existing descriptor queue) plus
a four-entry ordered response FIFO decoupling descriptor retirement from the
`prgValid/prgReady` transport handshake, preserving sequence order and tags
(seq/ASID/PASID/VMID/VA/pages/access/permission). `CTL.bit3` is a W1P abort
pulse: a held/active PRG retires as abort with `responseCode=3` (pushed if
the response queue has space), and an active PRGI in dispatch/ack wait
retires with `FAULT_ABORTED=12` without emitting an invalidation pulse.
Existing timeout/retry/terminal-response-failure/validation/four-entry
request-queue-full evidence remains; response-queue full applies backpressure
and uses the same timeout/retry budget. `STATUS[15:12]` reports response queue
count and `[23:16]` peak; `CAP` adds bits 11..13
(`CAP_TRANSPORT|CAP_RESPONSE_QUEUE|CAP_ABORT`, value `0x01403cff`). The
existing `startBlock`/`invBusy`/`invAck` drain coordination serializes with
`TlbInvalidation`/shared-MMU flush hierarchy. This is a bounded local
PCIe-class transport model (no TLPs/PHY, no real host IOMMU, no PASID table
walk in PRG) as recorded in the honest gaps.

### 15.7 Evidence command surface

- `PYTHONPATH=sw:tests python3 -m unittest tests.test_mmu_model tests.test_two_stage_mmu_model tests.test_tlb_invalidation_model tests.test_atspr tests.test_vaiommu_model tests.test_atspri_vai_model tests.test_host_regs tests.test_scope_docs`
- `python3 tests/vaiommu/run_vaiommu.py` (standalone Vaiommu Verilator + independent Python model differential)
- `python3 tests/vaiommu/run_atspri_vai.py` (standalone AtsPriVai Verilator + cycle model differential)
- `AURORA_VAIOMMU=1 JOBS=2 scripts/build_sim.sh` (opt-in full-system profile)
- `python3 tests/run_vaiommu_sim.py --sim build/obj_dir_vaiommu/aurora_sim` (full-RTL window/Sv48/A-D/scanout/fence integration)
- `JOBS=2 scripts/build_sim.sh` (fresh default build; default contracts + `run_vaiommu_sim.py` disabled-window proof)
- `cmake -S sw/vulkan -B build/vulkan -DAURORA_SIM=$PWD/build/obj_dir/aurora_sim` and `ctest --test-dir build/vulkan -R '^(vaiommu_unit|atspri_vai_unit|vaiommu_rtl|vaiommu_opt_rtl)$' --output-on-failure`
- `PYTHONPATH=sw python3 -m unittest discover -s tests`

Standalone unit Tbenches reuse an existing binary only when it is newer than the listed RTL/generator/TB inputs; otherwise they regenerate and compile under the shared build lock. The opt-in full-system build was not run in this batch; the default build proves the disabled window and unchanged contracts while the standalone RTL differentials cover S4.1-S4.5.

## 16. Batch 14 H1/H2 ATS/PRI and two-stage/48-bit race closure (verification-only contract)

No MMIO window, ISA word, block port or RTL/scala source changed for this
closure; default profiles and ABI remain identical. The bounded contracts in
§9 (two-stage/nested translation), §10 (device-TLB invalidation), §12 (MCU
shared MMU) and §14 (ATS/PRI) are exercised by new standalone Verilator
benches in `tests/memclose/` and independent Python models/tests:

- **H1 ATS/PRI race/timeout/retry/per-VMID closure.**
  `tests/memclose/h1_ats_race_tb.cpp` drives `AtsPri` RTL and checks strictly
  ordered head-only PRG response FIFO with stable payload under backpressure
  and no duplicate/late emission after retire; unsupported unordered response
  forms (`DESC.form=1..3`) reject loudly with code `4` without queue/sequence
  movement; response timeout/retry/terminal evidence (code `10`/`11`,
  `LAST_FAULT` attempt/terminal, `LAST_COMPLETION` response `2`/faulted/
  exhausted/retry count); per-VMID PRGI pulses with exact VMID tag interleaved
  with PRGs; global-before-non-global stale epoch suppression with zero pulses;
  duplicate/late invalidation acks ignored while idle; `startBlock`/`invBusy`
  drain/fence deferral and ownership protection once a descriptor is active;
  CTL hold/drain ordering and completion/fault IRQ pending/W1C. The independent
  model is `tests/atspr/model.py` plus the race scoreboard in
  `tests/test_memclose_h1.py` (seeded mixed PRG/PRGI/hold/timeout/start-block
  runs). The RTL service remains a bounded local page-request/invalidation
  service: no unordered-response ingress, no multi-queue reordering beyond the
  four-entry FIFO, no PCIe TLP or page-table walk/translated address return.
- **H2 scanout/engine nested two-stage + 48-bit VA fault/recovery matrix.**
  `tests/memclose/h2_two_stage_race_tb.cpp` drives `TwoStageMmu` RTL and
  checks 48-bit container VAs (bits >= 39 set) reject non-canonical stage-1
  code `1` without a walk and recover on a clean rerun; stage-1/stage-2
  permission (`3`), privilege (`8`), A/D (`7`), invalid-PTE (`2`), reserved
  (`4`), bad-satp (`6`), stage-2 config (`10`) and GPA-bit39 range (`11`)
  faults with per-stage attribution and sticky fault evidence; nested
  GPA->HPA PTE-fetch faults attributed to stage 2 with faulting PTE GPA;
  nested-without-stage-2 (`12`); stage-2-only vs full flush remap, flush-by-
  ASID reload of remapped nested table/leaf mappings, and clean reruns after
  every fault matrix. Independent models/tests are
  `tests/test_two_stage_mmu_model.py` and `tests/test_memclose_h2.py`
  (including a bounded scanout/engine alias wrapper and seeded random
  nested/non-nested fault/recovery matrix). The existing default-simulator
  full-RTL `tests/run_two_stage_sim.py` remains the top-level graphics-path
  evidence. Honest limits remain: v1 translates 39 bits (no Sv48/four-level
  decoder), no scanout pipeline module/top-level port exists (scanout is
  verified at the model/alias contract only), no hardware A/D update and no
  nested two-stage on CP/CU/MCU/DMA; unsupported 48-bit VAs fault loudly.

Measured: H1 standalone RTL bench `PASS h1_ats_race: checks=79 cycles=299`
(model tests 5/5); H2 standalone RTL bench
`PASS h2_two_stage_race: checks=69 cycles=1194 req=49 trans=13 s1fault=15
s2fault=13 rejects=8 flush=10 flushAsid=1` (model tests 5/5; default-sim
`run_two_stage_sim.py` PASS `req=82 s1hit=72 s1miss=10 s1walk=10 s2hit=72
s2miss=10 s2walk=10 lines=28 trans=82 flushes=1 flushAsids=1`).

## 17. Batch-15 residual closure: opt-in SharedMmu Sv48/A-D/precise-PWC, PRG translation and scanout beat stream

Status: **bounded residual implementation and verification closure** (all new
behavior is confined to the existing opt-in `vaiommu` / `AURORA_VAIOMMU=1`
profile and reuses the existing `VAIOMMU_*` `0x2a80..0x2abf` and `ATSPRI_*`
`0x28c4..0x28ff` host windows; no new MMIO reservation, ISA word, default
profile behavior or default block ABI is changed).

Owned files: `hw/src/main/scala/aurora/SharedMmu.scala`,
`hw/src/main/scala/aurora/Vaiommu.scala`,
`hw/src/main/scala/aurora/AtsPri.scala`,
`hw/src/main/scala/aurora/AtsPriVai.scala`,
`hw/src/main/scala/aurora/AuroraTop.scala`,
`hw/src/main/scala/aurora/SharedMmuVaiGen.scala`,
`tests/memres/` (`tb_shared_mmu_vai.cpp`, `run_shared_mmu_vai.py`),
`tests/vaiommu/` (Vaiommu scanout beat + AtsPriVai PRG translation model/bench
updates), `tests/run_vaiommu_sim.py`, `tests/atspr/tb_atspr.cpp`,
`tests/memclose/h1_ats_race_tb.cpp`, `tests/test_memres_residual.py`,
`tests/test_vaiommu_model.py`, `tests/test_atspri_vai_model.py`,
`docs/03-memory-model.md`, `docs/06-verification.md`, `docs/mmu-integration.md`.

### 17.1 R1: SharedMmu Sv48/four-level translation in the actual shared hierarchy

With `c.vaiommu=true` (`AURORA_VAIOMMU=1`), the existing shared GPU MMU/TLB
service accepts `satp.MODE=9` (Sv48) in addition to `MODE=8` (Sv39) for every
shared requester port (CP, CU, graphics translator, and opt-in MCU port). The
walker uses four `9+9+9+9+12` levels, 28-bit PPN (`PPN` at `PTE[37:10]`),
reserved `[53:38]==0`, `W=1,R=0` rejection, 4 KiB/2 MiB/1 GiB/512 GiB leaves
with superpage alignment checks, and two's-complement canonical VA checks
(`bits[63:48]` replicate bit 47 in Sv48; `bits[63:39]` replicate bit 38 in
Sv39). TLB and PWC entries carry the mode tag; a Sv39 and Sv48 request with
the same VA/ASID/VMID cannot alias one another's cached translations. Root
PPN-out-of-range and unsupported MODE still fault code `6`, non-canonical VA
faults code `1`, invalid PTE code `2`, permission code `3`, reserved code `4`,
misaligned superpage code `5`, privilege code `8` and missing A/D code `7`.
Default `sharedMmu` builds (`vaiommu=false`) keep the exact Sv39-only port
list and behavior.

### 17.2 R2: SharedMmu hardware A/D update from the opt-in Vaiommu mode

`Vaiommu` exports its host `CTL.bit3` (hardware A/D enable) and `CTL.bit4`
(64-bit atomic-OR mode) to `SharedMmu` in the `vaiommu` profile. With hardware
A/D disabled, missing `A` or missing `D` on a write faults code `7` and leaves
the PTE backing memory untouched. With it enabled, the shared walker updates
the leaf PTE `pte | A | (write ? D : 0)` through its single memory master on
both a page walk and a TLB hit whose cached entry lacks the required bit:
`CTL.bit4=0` performs a full 64-byte line writeback with full byte strobes;
`CTL.bit4=1` issues a real 64-bit atomic OR at the PTE physical address. The
advance is serialized and the updated bit is returned to the TLB/PWC; a
permission/privilege fault is decided before A/D mutation so negative requests
never modify a PTE. `SharedMmuStats.adUpdates` counts persisted updates.

### 17.3 R3: Precise PWC VA-range invalidation

In the `vaiommu` profile, `flushVa` continues to match TLB entries by exact
cached span overlap and now also matches PWC entries by their recorded leaf
level/VPN span instead of conservatively dropping every PWC entry with the
same `(ASID, VMID)`. PWC entries whose covered VA range lies outside the
requested range survive; entries overlapping it are dropped; drain/epoch and
flush counters are unchanged. Default `sharedMmu` builds retain the prior
conservative PWC drop behavior.

### 17.4 R4: AtsPriVai PRG page-request translation through the shared hierarchy

`AtsPriVai` extends the existing `ATSPRI_CTL` read/write fields with
`engine[6:4]` (0 CP, 1 CU, 2 DMA, 3 MCU, 4 Raster, 5 ROP) and
`translate[7]` (reset 0 preserves the prior bounded transport behavior and
readback). With `CTL.bit7=1`, an accepted PRG descriptor performs ordered
1..64-page translation through a dedicated `SharedMmu` requester port appended
only when `vaiommu` is built; the stage-1 `satp` root/MODE comes from the host
`VAIOMMU_SATP1_*` registers with the PRG descriptor's 9-bit ASID injected into
`satp[52:44]`, VMID comes from the PRG descriptor, SUM/MXR come from
`VAIOMMU_CTL[9:8]`, and engine tags map CP/CU/MCU 1:1 with DMA/Raster/ROP
mapped to the shared graphics class. Each page increments the VA by 4 KiB and
is translated in order; a clean response (`responseCode=0`) returns the first
translated physical address and `pagesDone`; the first translation fault
returns `responseCode=1`, the underlying `SharedMmu` fault code and the number
of pages completed, sets `LAST_FAULT` code `13` (`FAULT_TRANSLATION`), and
does not increment the clean PRG counter. Requesting translation while
`VAIOMMU_CTL` stage 2 or nested mode is enabled rejects the PRG response with
code `1` and local fault `14` (`FAULT_XLATE_UNSUPPORTED`) without issuing a
shared walk; an invalid translate engine (`>5`) rejects at the doorbell with
`LAST_FAULT` code `1` and no queue/sequence movement. Abort during translation
drains the in-flight request and retires with aborted response code `3`.

### 17.5 R5: Vaiommu scanout beat stream and residual closure evidence

`Vaiommu` now exposes a decoupled `scanBeat` output (`512`-bit fetched line,
`40`-bit HPA and GPA, 8-bit zero-based page index, last-page flag). Each
successfully translated scanout page emits exactly one ordered beat after its
64-byte memory read; downstream backpressure stalls the memory response, an
abort suppresses the beat, and format/feature/range/translation faults emit no
beat for the failing page while preserving earlier page beats. The host
window and host-visible status/counters are unchanged. The standalone
Vaiommu model/bench differential checks the beat data/pages/order, and the
opt-in full-system run exercises the PRG translation success/fault/engine
reject paths plus default-profile window/contract proofs. Remaining
non-bounded items are recorded as explicit deferrals in
`docs/06-verification.md` §13 (real PCIe TLPs/PHY/host IOMMU/PASID table,
display tiling/YUV/panel pipeline, per-engine nested-two-stage data-path
rewire beyond the shared hierarchy ports, directory/MESI fabric and lossy
compression/full DRAM PHY, plus external CTS/FPGA).
