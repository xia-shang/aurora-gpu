# Aurora GPU — MMU Integration

Status: the Sv39-compatible MMU/TLB/page walker is implemented, unit-tested
standalone, and **integrated on the SIMT global data and instruction-fetch
paths**. Every `ComputeUnit` instantiates one `MMU` in its own clock domain
when `AuroraConfig.useMmu=true`; the LSU translates global
`LDG`/`STG`/`LD`/`ST` virtual addresses before the L1D request, the SIMTCore
translates every instruction fetch (PC → PA) before the L1I request, and the
page walker reaches memory through a dedicated per-CU master that joins
`AuroraTop`'s existing `io.mem` port (no new top-level port). The RV32I SoC
build enables the MMU and its `SOC_MMU` firmware runs vecadd (plus a 64-bit
`LDG.64`/`STG.64` stage) through real page tables, including a deliberate
data-fault path; the `SOC_MMU_FETCH` firmware executes a kernel whose code page
is **not** identity-mapped and checks the instruction-fetch fault path.

The default config keeps `useMmu=false`, so the standalone GPU simulator keeps
the original physical-address path (no MMU state, no walker master, no added
load/store latency).

Verification status (this branch):

| Check | Command | Result |
|---|---|---|
| Scala compile | `scripts/sbt.sh hw compile` | pass |
| MMU RTL elaboration | `scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"` | `hw/build/rtl-mmu/MMU.sv` |
| Standalone MMU differential | `python3 tests/mmu/run_mmu.py` | 286/286 requests pass |
| Python tests | `PYTHONPATH=sw python3 -m unittest discover -s tests` | 205 tests, 3 skipped, OK |
| SoC RTL + Verilator | `scripts/build_soc.sh` | `build/soc_obj/aurora_soc_sim` |
| SoC MMU mode (data + 64-bit) | `tests/soc/run_soc.sh --mmu` | PASS |
| SoC MMU fetch mode | `tests/soc/run_soc.sh --mmu-fetch` | PASS (non-identity code page + fetch fault) |
| SoC legacy modes | `tests/soc/run_soc.sh` / `--ring` / `--triangle32` / `--ring --triangle32` | PASS (unchanged behaviour through the bypass) |

## 1. Module and interface

```scala
class MmuReq extends Bundle {
  val vaddr = UInt(64.W)
  val write = Bool()
  val exec  = Bool()
}
class MmuResp extends Bundle {
  val paddr    = UInt(40.W)
  val fault    = Bool()
  val faultCode = UInt(8.W)
}
class MMU(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req   = Flipped(Decoupled(new MmuReq))  // slave: the LSU issues
    val resp  = Decoupled(new MmuResp)          // master: one result
    val mem   = new AuroraMemPort(c)            // master: page-table lines
    val satp  = Input(UInt(64.W))
    val enable = Input(Bool())
    val flush = Input(Bool())
  })
}
```

Note the directions: `io.req` is an input (the LSU drives it), `io.resp` is an
output, and `io.mem` is an `AuroraMemPort` master for PTE line reads. The
walker keeps at most one request active and one PTE line read outstanding.
`resp` is valid exactly once per accepted `req`; a fault is a normal response
(`fault=1`), not a hang. `io.req.ready` is low while a translation or a
response is pending, and during the `io.flush` cycle.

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
satp[59:44] ASID      ignored in v1 (TLB is ASID-less)
satp[43:0]  root PPN  root PA = PPN << 12
```

The implemented physical width is 40 bits, so only root PPN bits `[27:0]` are
used and `satp[43:28]` must be zero; otherwise every request faults. The root
table must be 4 KiB aligned (it is, by construction). Bare mode
(`MODE=0`) and `io.enable=0` return `PA = VA[39:0]`; no canonical check is made
in bypass.

### 2.3 PTE format

| Bits | Field | Meaning |
|---|---|---|
| 0 | V | valid |
| 1 | R | readable leaf |
| 2 | W | writable leaf (`W=1,R=0` is reserved and faults) |
| 3 | X | executable leaf |
| 4 | U | user (parsed; v1 request interface has no privilege input) |
| 5 | G | global (parsed; ASID-less v1) |
| 6 | A | accessed; required for every access |
| 7 | D | dirty; required for writes |
| 9:8 | RSW | ignored |
| 37:10 | PPN | 28 bits; `pte[53:38]` must be zero |
| 63:54 | — | ignored (N/PBMT/reserved) |

A PTE with `R=X=0` is a non-leaf pointer (`V=1` required). A PTE with `R=1`
or `X=1` is a leaf. `A`/`D` are checked but **not updated by hardware**: the
software page-table manager must pre-set them, or take the fault and set them
before retrying. `U`/`G` are parsed for future privilege/ASID support but do
not affect v1 translation.

### 2.4 Walk and leaf rules

Start at `a = satp PPN << 12`; for `i = 2,1,0` read the 8-byte PTE at
`a + VPN[i]*8`:

1. `V=0` → invalid PTE.
2. `W=1,R=0` → reserved.
3. `pte[53:38] != 0` → reserved (physical address out of range).
4. Leaf (`R|X`): check the access rights, then `A`/`D`, then form the PA; the
   TLB is filled and the response returned.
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

### 2.6 Memory port behaviour for walks

The walker issues **line reads** (`io.mem.req.bits.write=0`) at the 64-byte
line containing the PTE (`Cat(pteAddr[39:6], 0)`), then selects
`resp.data[64*pteAddr[5:3] +: 64]`, i.e. PTEs are packed in little-endian
order within the line (`PTE0` at line bytes 0..7). The memory system must
return the line containing the requested address for an aligned read, exactly
as `L1D`/`L2` already do. A walk needs 1–3 line reads. The page-walk cache
(8 entries, fully associative, keyed by the 40-bit PTE address) and the TLB
(32 entries, fully associative, 4 KiB/2 MiB/1 GiB tags, caching `R/W/X` and
`A/D`) remove most of them. The TLB re-checks permissions and `A/D` on a hit.

`io.flush` clears both arrays in one cycle. It is intended to be asserted
when the MMU is quiescent (no accepted request in flight); an in-flight walk
completes and may refill the TLB. Asserting `flush` blocks `req.ready` for
that cycle, so no lookup races the clear. The CU integration pulses `flush`
from `MMU_FLUSH` and requires the firmware to write it only while the GPU is
idle (after a fence).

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
- `LDG.64` (`typ=6`) is **not** translated/enabled: the current core steps one
  32-bit word per lane and already faults on `typ=6`/`typ=7`. Supporting 64-bit
  global loads is a follow-up in the LSU, not an MMU change.

### 3.3 Memory arbitration

`ComputeUnit` exports the walker as a second memory master:

```scala
val mmuMem = if (c.useMmu) Some(new AuroraMemPort(c)) else None  // walk lines
// inside the CU: mmu.io.mem <-> io.mmuMem (field-by-field; both are masters)
```

`AuroraTop` sizes its primary arbiter as

```scala
val cuMasters = if (c.useMmu) 2 * c.numCU else c.numCU
val arb = Module(new MemArbiter(c, cuMasters + 1))
arb.io.in(i)            <> cus(i).io.mem
arb.io.in(numCU + i)    <> cus(i).io.mmuMem.get   // when useMmu
arb.io.in(cuMasters)    <> cp.io.mem
```

so the walker traffic shares the existing `io.mem` interface: **no new
top-level port**. `MemArbiter` enforces one outstanding request per master,
which is exactly the walker's contract, and its round-robin width bug for
`n=3` was fixed as part of this integration (the old `(rr + i.U) % n` wrapped
in the `rr` width and could omit a requester, deadlocking the walker).

### 3.4 What is and is not translated

| Access | Translated? | Notes |
|---|---|---|
| `LDG`/`STG`/`LD`/`ST` | yes | per lane, before the L1D request; L1D tags/indexes stay physical |
| `LDS`/`STS` | no | per-CU shared SRAM, 15-bit offset |
| `LDC` | no | constant bank base comes from the launch descriptor |
| instruction fetch | yes | PC is translated before the L1I request; L1I tags/indexes/fills by PA |

### 3.4.1 Instruction-fetch translation (implemented)

The 32-bit code PC is zero-extended into the 64-bit Sv39 VA container
(canonical for the entire 4 GiB code window: `vaddr[63:39]=0` and
`vaddr[38:0]=PC`) and translated with `exec=1` through the **same** per-CU
`MMU` the LSU uses. Fetch and data translation are mutually exclusive states in
`SIMTCore` (`sIdle`/`sFetchXlate` vs `sMem`/`sXlate`), so sharing one MMU costs
no arbitration and no extra walker port. A fetch costs one MMU request per
instruction slot (a TLB hit after the first miss); the serialised LSU already
stalls only the issuing warp, and a fetch stall behaves like the existing
`sFetch` stall.

`ICacheReq` gains a `paddr` field (present only when `c.useMmu`). `L1I` uses it
for the tag, the set index, the 64-byte line fill address and the L1I→memory
request, so a physical line is cached once no matter which VA(s) alias it. The
fault path is in `SIMTCore`, not `ICacheResp`: on `MmuResp.fault=1` the core
sets ISA fault 3 (`WgDone.faultCode=3`), retires the issuing warp, and latches
the detailed MMU code plus the faulting PC in the per-CU `MMU_FAULT*` window
(with `write=0`, and the request carried `exec=1` so `MMU_FAULT` bit 16 stays
clear).

`useMmu=false` is unchanged: `ICacheReq` has no `paddr` field, the fetch state
machine is the original one, and the L1I address is the zero-extended PC.

### 3.5 MMU CSR window (`AuroraTop`)

Broadcast to all CUs, 32-bit little-endian registers at 0x01e0..0x01f8:

| Offset | Name | Access | Meaning |
|---|---|---|---|
| 0x01e0 | `MMU_ENABLE` | RW | bit0: 1 = translation active; `SATP.MODE` selects Sv39/bare |
| 0x01e4 | `SATP_LO` | RW | `satp[31:0]` (root PPN in `[27:0]`) |
| 0x01e8 | `SATP_HI` | RW | `satp[63:32]`; MODE is bits `[31:28]` (8 = Sv39) |
| 0x01ec | `MMU_FLUSH` | W1P | one-cycle flush to every CU's TLB/PWC; also clears `MMU_FAULT.VALID` and the per-CU fault record |
| 0x01f0 | `MMU_FAULT` | RO | bit0 VALID; bits `[15:8]` detailed MMU code; bit16 access was a write; bits `[31:24]` ISA fault code reported on `WgDone` (3 for a page fault) |
| 0x01f4 | `MMU_FAULT_ADDR_LO` | RO | faulting virtual address `[31:0]` |
| 0x01f8 | `MMU_FAULT_ADDR_HI` | RO | faulting virtual address `[63:32]` |

The first page fault after a flush is latched; `MMU_FLUSH` clears `VALID` (the
code/address registers keep the last fault for post-mortem inspection). The
host must program `SATP`/`MMU_ENABLE` and pulse `MMU_FLUSH` while the CUs are
quiescent; changing `satp` while a kernel is running is not supported in v1.

## 4. SoC firmware test (`SOC_MMU`)

`sw/soc/main.c` built with `-DSOC_MMU` (produced by `make -C sw/soc` as
`build/soc/soc_mmu.bin`):

1. Builds three 4 KiB tables at PA `0x0005_0000` (root), `0x0005_1000`
   (level 1), `0x0005_2000` (level 0):
   `root[0]` is a **1 GiB identity leaf** for VA `[0, 1 GiB)` → PA
   `[0, 1 GiB)` (covers firmware, GPU code, data buffers and the tables
   themselves); `root[1]` → L1; `l1[0]` → L0; `l0[0]` is a 4 KiB leaf
   `VA 0x4000_0000 → PA 0x0001_0000` (A) and `l0[1]` is a 4 KiB leaf
   `VA 0x4000_1000 → PA 0x0001_1000` (C). `A`/`D` are pre-set.
2. Sets `SATP_HI = 8 << 28`, `SATP_LO = 0x50`, `MMU_ENABLE = 1`, `MMU_FLUSH = 1`.
3. Copies `vecadd_mmu.s` to `0x4_0000` and launches it with the usual launch
   registers. The kernel reads A through the remapped VA, reads B through the
   identity leaf, and writes C through the remapped VA.
4. Verifies `C[i] == 4*i + 7` physically and that `MMU_FAULT.VALID == 0`.
5. Copies `copy64_mmu.s` to a fresh PA `0x4_3000` and launches it with block
   registers. The kernel reads a 32-element int64 array through the remapped
   VA `0x4000_5000 → PA 0x0001_3000` (`l0[5]`) and writes the copy through
   `VA 0x4000_6000 → PA 0x0001_4000` (`l0[6]`) using `LDG.64`/`STG.64`. The
   firmware checks every 64-bit result word and prints `COPY64 OK (mmu)`.
6. Runs `mmu_fault.s`, which loads from the unmapped VA `0x4000_2000`, and
   checks `STATUS.FAULT`, `MMU_FAULT = 0x0300_0201`
   (ISA 3, invalid PTE 2, read, valid), the faulting address
   `0x4000_2000`, and that `MMU_FLUSH` clears `MMU_FAULT.VALID`.

`tests/soc/soc_tb.cpp --mmu` additionally reads the root/L1/L0 PTE words back
through the debug port and checks them, and `tests/test_soc_mmu_layout.py`
rebuilds the same image with the independent Python reference model and checks
every translation.

### 4.1 Instruction-fetch translation test (`SOC_MMU_FETCH`)

`sw/soc/main.c` built with `-DSOC_MMU -DSOC_MMU_FETCH`
(`build/soc/soc_mmu_fetch.bin`, run with `tests/soc/run_soc.sh --mmu-fetch`):

1. Builds the same root/L1/L0 tables, but `l0[2]` is a **non-identity** 4 KiB
   leaf `VA 0x4000_2000 → PA 0x0004_0000` with `R/W/X/A/D`. The vecadd kernel
   bytes are copied to the physical `0x4_0000` page as usual, and the launch
   register `CODE_ADDR` is the virtual `0x4000_2000`. A core that did not
   translate fetch would read from `PA 0x4000_2000` (outside the 4 MiB SRAM)
   and fail, so the passing run proves fetch translation.
2. Runs the same vecadd workload (A/C through `0x4000_0000`/`0x4000_1000`, B
   through the identity leaf) and checks `C[i] == 4*i + 7`.
3. Launches a kernel at the unmapped VA `0x4000_4000` and checks
   `STATUS.FAULT`, `MMU_FAULT = 0x0300_0201` (ISA 3, invalid PTE 2, exec,
   valid) and the faulting PC, then that `MMU_FLUSH` clears
   `MMU_FAULT.VALID`.

`tests/soc/soc_tb.cpp --mmu-fetch` additionally reads `l0[2]` back and checks
the R/W/X/A/D leaf (`0x...CF`).

## 5. Deliberate v1 limitations

- `U` and `G` are parsed but not enforced: `MmuReq` has no privilege bit and
  the TLB has no ASID. Every request is treated as supervisor-level. Any
  address-space switch must flush.
- `A`/`D` are checked but not updated in hardware; the firmware pre-sets them.
- Instruction fetch is translated, but the L1I is not invalidated on
  `MMU_FLUSH` or on a code rewrite: a kernel that changes an already-fetched
  physical code page must execute from a fresh PA (or wait for an I-cache
  flush control, phase 2). Code VAs are limited to the 32-bit PC window.
- The RTL implements `LDG.64`/`STG.64`/`LD.64`/`ST.64` as two 4-byte word
  transactions (not single-copy atomic). Both halves are translated
  separately; shared/constant `typ=6` and 128-bit forms still fault.
- Global `ATOM`/`RED` now issue the MMU request with `write=1` (an RMW needs
  write permission, even when a CAS fails) and use the translated physical
  address for the atomic request. Shared `ATOMS` is not translated.
  `LDGSTS`/`LDL`/`STL` do not exist in the CU yet.
- The page-walk cache is per-MMU (per CU), not shared across CUs.
- `satp`/`enable` are global CSRs, not per-dispatch descriptor fields; a
  context switch between kernels is only safe while quiescent.
- The SoC SRAM is 4 MiB, so the 1 GiB identity leaf effectively wraps above
  the implemented memory; the test only uses the first 4 MiB.

## 6. Verification commands

From the repository root:

```bash
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"
python3 tests/mmu/run_mmu.py            # builds the Verilator TB if needed
python3 tests/mmu/run_mmu.py --rebuild  # force RTL + Verilator rebuild
PYTHONPATH=sw python3 -m unittest discover -s tests
scripts/build_soc.sh
tests/soc/run_soc.sh --mmu              # Sv39 vecadd + 64-bit + data-fault
tests/soc/run_soc.sh --mmu-fetch        # non-identity code page + fetch fault
tests/soc/run_soc.sh                    # legacy physical/MMU-bypass vecadd
tests/soc/run_soc.sh --ring
tests/soc/run_soc.sh --ring --triangle32
```

Measured SoC cycles (including firmware load and CPU polling):

| Mode | Cycles | Result |
|---|---|---|
| `--mmu` (Sv39 vecadd + fault test) | 72,638 | `VECADD OK (mmu)`, `MMU FAULT OK` |
| default vecadd (bypass) | 11,783 | `VECADD OK` |
| `--ring` vecadd (bypass) | 12,875 | `VECADD OK (ring)` |
| `--triangle32` (bypass) | 150,191 | `TRIANGLE OK` |
| `--ring --triangle32` (bypass) | 145,873 | `TRIANGLE OK (ring)` |

## 7. What remains for a production memory hierarchy

The implemented MMU is a correct, tested Sv39 translator for a single
in-order, single-outstanding SIMT core. It is **not** production memory
hardware; the gaps below are deliberately out of scope for P2 and should not
be read as implied by the passing tests:

- **L1 sectoring / MSHRs.** L1I and L1D are direct-mapped, blocking caches with
  one outstanding L1→memory request per port. There are no sector fills,
  MSHRs/miss queues, hit-under-miss, or multiple outstanding misses; a TLB
  miss or a cache miss stalls the issuing warp (and, for fetches, the slot)
  until it completes.
- **L2 / coherence.** `L2` exists in `Memory.scala` but `AuroraTop` bypasses
  it. There is no inclusive/exclusive policy, no write-back/write-allocate
  choice for the CUs, no cross-CU coherence, and no host CPU coherence.
- **ASIDs / PCID.** `satp.ASID` is ignored, the 32-entry TLB is ASID-less, and
  there is no shootdown protocol: switching address spaces requires a full
  quiescent `MMU_FLUSH`. A future version needs tagged TLB entries, ASID in
  `MmuReq`, and a remote/flush handshake.
- **Privilege.** `U`/`G` PTEs are parsed but not enforced; `MmuReq` carries no
  privilege bit, so every access is treated as supervisor and `SMAP`/`SMEP`
  style separation does not exist.
- **Hardware A/D.** `A`/`D` are checked but never set by hardware; software
  page tables must pre-set them (Svade-style software update only). There is
  no dirty tracking for writeback or page reclaim.
- **Address-space/architecture breadth.** Sv39 only (39 translated bits of the
  40-bit PA container); Sv48/Sv57, PBMT and RSS/ASID extensions are absent.
- **I-cache invalidation.** There is no `fence.i`-equivalent or ITLB
  shootdown, so self-modifying code and remapping an already-fetched physical
  page require executing from a new PA. The SoC tests avoid this by using
  fresh physical code pages.
- **SMMU/IOMMU.** There is no translation for device/host DMA (no
  SMMU/IOMMU, no PCIe ATS/PRI), so the MMU only covers SIMT global and
  instruction accesses; command-processor and host DMA still use physical
  addresses.
- **Atomics / ordering.** RTL atomics are 32-bit only and the SoC AXI bridge's
  RMW is best-effort, not device-scope sequentially consistent; a 64-bit
  global store is two 32-bit word transactions and is not single-copy atomic;
  `MEMBAR` is a no-op.
- **Fault model.** Fault reporting is a per-CU sticky record plus ISA code 3 on
  `WgDone`; the faulting warp is retired. There is no precise per-instruction
  restart, no page-fault queue, and no way to service/fix up and resume.
- **Performance.** I-fetch and data translation share one MMU and serialise;
  there is no L1I prefetch, no walk cache sharing across CUs, and the
  per-CU page-walk cache is only 8 entries.
