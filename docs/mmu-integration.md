# Aurora GPU — MMU Integration

Status: the MMU/TLB/page walker is implemented and unit-tested standalone in
[`hw/src/main/scala/aurora/MMU.scala`](../hw/src/main/scala/aurora/MMU.scala),
but it is **not instantiated in the CU/L1 path** in this branch. This document
defines the page-table ABI and the exact insertion points for enabling
translation in the SIMT cores. `SIMTCore.scala`, `ComputeUnit.scala` and
`AuroraTop.scala` are unchanged.

Verification status (this branch):

| Check | Command | Result |
|---|---|---|
| Scala compile | `scripts/sbt.sh hw compile` | pass |
| RTL elaboration | `scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"` | `hw/build/rtl-mmu/MMU.sv` |
| Reference model tests | `python3 -m unittest tests.test_mmu_model` | 23 tests pass |
| Verilator differential | `python3 tests/mmu/run_mmu.py` | 286/286 requests pass |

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
- All PTEs and page tables are little-endian.

### 2.2 `satp`

```
satp[63:60] MODE      8 = Sv39; 0 = bare; other values fault
satp[59:44] ASID      ignored in v1 (TLB is ASID-less)
satp[43:0]  root PPN  root PA = PPN << 12
```

The implemented physical width is 40 bits, so only root PPN bits `[27:0]` are
used and `satp[43:28]` must be zero; otherwise every request faults. The root
table must be 4 KiB aligned (it is, by construction). Bare mode
(`MODE=0`) and `io.enable=0` return `PA = VA[39:0]` (the current bring-up
bypass); no canonical check is made in bypass.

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

A 1 GiB leaf is accepted by this implementation (and covered by the tests),
although `docs/03-memory-model.md` still lists it as reserved; the standalone
MMU follows the implementation task's 1G requirement.

### 2.5 Fault codes

`MmuResp.faultCode` is a detailed code. The CU integration maps any non-zero
code to the ISA page fault (`docs/01-isa.md` §13, code 3), so a kernel does not
observe the distinction; the codes are for verification and debug.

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
that cycle, so no lookup races the clear. The CU must flush after changing
`satp` or after a page-table update (`CCTL` TLB-invalidate / shootdown
sequence).

## 3. Integration into the CU/L1 path

### 3.1 Current wiring

`ComputeUnit.scala` contains the core, its L1s, shared memory, and a
2-master `MemArbiter`:

```scala
val core = Module(new SIMTCore(c))
val l1d  = Module(new L1D(c))
val l1i  = Module(new L1I(c))
val arb  = Module(new MemArbiter(c, 2))

core.io.dreq <> l1d.io.req      // line 41: 40-bit physical address today
core.io.dresp <> l1d.io.resp
arb.io.in(0) <> l1d.io.mem      // line 48
arb.io.in(1) <> l1i.io.mem      // line 49
io.mem <> arb.io.out            // line 50
```

`SIMTCore` hands complete physical addresses to `L1D`; the global path
truncates the 64-bit pointer at `SIMTCore.scala:433-435`:

```scala
val addr64 = Cat(hi, lo) + d.imm.pad(64).asUInt
memAddr(l) := Mux(isConst, launchReg.constAddr + imm32,
  Mux(isShared, lo + imm32, addr64(c.addrBits - 1, 0)))
```

That truncation is where the virtual address is currently lost.

### 3.2 Data path: translate before L1D

The clean insertion point is the per-lane issue step in the `sMem` state
machine (`SIMTCore.scala:544-624`), immediately before the `io.dreq.valid`
assignment at lines 601-619. Keep `L1D`, `L2`, the `AuroraMemPort` widths, and
the cache tags physical; only the LSU's request address becomes virtual.

Suggested shape (not applied in this branch):

```scala
// Per-CU, instantiated in SIMTCore (or in ComputeUnit, wired into the core).
val mmu = Module(new MMU(c))
mmu.io.satp   := satpReg        // latched from launch/MMIO
mmu.io.enable := mmuEnableReg
mmu.io.flush  := tlbFlush       // CCTL invalidate / satp write, quiescent

// Store the full 64-bit VA for global accesses; do not truncate at line 433:
memVaddr(l) := Mux(isConst, launchReg.constAddr + imm32,
  Mux(isShared, lo + imm32, addr64))     // Vec(L, UInt(64.W))

// New state between sIdle/sMem issue and the L1 request:
is(sTranslate) {
  mmu.io.req.valid      := laneActive
  mmu.io.req.bits.vaddr := memVaddr(laneIdx)
  mmu.io.req.bits.write := isStore
  mmu.io.req.bits.exec  := false.B
  when(mmu.io.resp.fire) {
    when(mmu.io.resp.bits.fault) {
      faultReg      := true.B
      faultCodeReg  := 3.U            // ISA page fault
      active(w)     := 0.U            // or kill only the offending warp
      state         := sIdle
    }.otherwise {
      memPaddr := mmu.io.resp.bits.paddr
      state    := sMem               // L1D sees the physical address
    }
  }
}
```

Concretely, the changes are:

1. **Widen the LSU address storage** to 64 bits for the global path and keep
   the existing 40-bit physical `memAddr` for the translated address (or reuse
   `memAddr` for the paddr and add a parallel `memVaddr`). Shared (`LDS/STS`)
   and constant (`LDC`) accesses bypass translation in v1: shared memory is
   per-CU SRAM indexed by a 15-bit offset, and the constant bank is already a
   device-physical base from the launch descriptor.
2. **Add a translation state** (or fold it into `sMem` before the first
   `dreq`). Because v0.1 already serializes one lane per access, one
   translation per lane is sufficient; there is no need for a request queue.
   `exec=false` for all LSU traffic; instruction fetch is separate (§3.4).
3. **Drive `io.dreq` with `mmu.io.resp.bits.paddr`** instead of the truncated
   `addr`. Everything downstream (L1D tag/index, write-through store to L2,
   `AuroraMemPort`) is unchanged.
4. **Handle faults locally**: do not issue `io.dreq`; latch `faultReg` and
   `faultCodeReg := 3` (ISA page fault), and retire the warp (set
   `active(w) := 0`), matching the existing fault path at
   `SIMTCore.scala:477-482`. The workgroup's `WgDone.fault/faultCode`
   already propagates the CU fault to the command processor.
5. **TLB miss stalls only this warp** because `SIMTCore` is in-order per warp
   and the scheduler only issues warps in `sIdle`; other warps continue. The
   walker's 1-3 line reads add latency to the first access to each page; the
   PWC makes later walks 1 line (or 0 for a TLB hit).

### 3.3 Memory arbitration

The MMU's `io.mem` is one more single-outstanding master. In `ComputeUnit`,
grow the existing arbiter from 2 to 3 masters:

```scala
val arb = Module(new MemArbiter(c, 3))
arb.io.in(0) <> l1d.io.mem
arb.io.in(1) <> l1i.io.mem
arb.io.in(2) <> mmu.io.mem
```

`MemArbiter` already enforces one outstanding request per master, which is
exactly the walker's contract. `AuroraTop.scala:17-22` needs no change: the CU
still exports one `io.mem`, and the walker traffic shares it with the L1s.
The cost is that a walk can delay an L1 refill; the round-robin arbiter and
the PWC keep this bounded. If a dedicated walker port is preferred, expose a
second `AuroraMemPort` from the CU and add it to the top-level arbiter
instead (`AuroraTop.scala:17-22`).

### 3.4 Instruction fetch

`L1I` currently tags/indexes by the 32-bit PC as if it were physical
(`SIMTCore.scala:117-118`, `L1I` in `Memory.scala:242-317`). Enabling
translation for instructions requires translating the fetch PC **before** the
tag lookup, otherwise two virtual aliases of the same physical line would
miss or, worse, a stale tag would hit:

```scala
mmu.io.req.valid      := fetchTranslateReq
mmu.io.req.bits.vaddr := Cat(0.U(32.W), pc(chosen))  // zero-extend
mmu.io.req.bits.exec  := true.B
// then index/tag L1I with the returned 40-bit paddr
// on fault: set ICacheResp.fault (currently hardwired false at
// Memory.scala:274) and retire/kill the warp with ISA fault 3.
```

Because the MMU has one request port and no ASID, sharing it between L1I and
L1D needs a small arbitration point (a 2-input `MemArbiter`-style arbiter, or
two MMU instances with separate TLBs). A pragmatic v1 bring-up is to enable
data translation first and leave instruction fetch physical until the fetch
translation path is wired; that is a documented intermediate state, not a
correct Sv39 configuration (a kernel whose code is not identity-mapped would
not run).

### 3.5 Programming `satp`, `enable`, `flush`

No launch-descriptor or MMIO field exists yet. The recommended ABI:

- Add `MMU_ENABLE`, `MMU_ROOT` (root PA or root PPN) and `MMU_MODE` to the
  control register file / kernel descriptor, or a per-dispatch
  `satp`/`enable` pair in `KernelLaunch`. The CU latches them at
  `io.launch.fire` and drives `mmu.io.satp`/`mmu.io.enable`.
- On `satp`/`enable` change, pulse `mmu.io.flush` for one cycle **before** the
  next request. The current `io.req.ready` gating makes a flush cycle safe.
- Map `CCTL` TLB-invalidate (`docs/01-isa.md` §9, imm18 selector) to
  `io.flush` when the MMU is quiescent (after the fence sequence in
  `docs/03-memory-model.md` §2.1).
- v1 is ASID-less: any address-space switch must flush. A future ASID field
  can remove the flush from context switches.

## 4. Deliberate v1 limitations

- `U` and `G` are parsed but not enforced: `MmuReq` has no privilege bit and
  the TLB has no ASID. Every request is treated as supervisor-level. Adding a
  `user` bit to `MmuReq` and an ASID tag to the TLB are the follow-ups.
- `A`/`D` are checked but not updated in hardware; the OS/driver page-table
  manager must set them, or handle fault code 7.
- A 1 GiB leaf is supported (contrary to the reserved entry in
  `docs/03-memory-model.md`, and required by the MMU task).
- The page-walk cache is per-MMU (per planned CU), not shared across CUs as
  the target table says. Making it shared would wrap N MMUs around one PWC
  and is deferred.
- Atomics/`LDGSTS`/`LDL`/`STL` do not exist in the CU yet; when they do they
  need their own MMU access types (`write` for atomics/RED, plus alignment
  checks).
- The MMU is not instantiated anywhere yet, so `docs/02-architecture.md` and
  `docs/03-memory-model.md` still describe the *current* RTL as having no
  MMU/TLB. The standalone module is verified by `tests/mmu/`.

## 5. Suggested follow-up commits

1. `MmuLsu` wrapper (L1Req -> MMU -> L1D) plus a unit test, without touching
   `SIMTCore`; this gives a reviewable translation block.
2. Wire `MmuLsu` into `SIMTCore`'s `sMem` (data path), add `satp`/`enable`/
   `flush` launch fields, keep `AuroraConfig.useMmu=false` by default so the
   existing system tests are unchanged; add a translation-on kernel test.
3. Instruction-fetch translation and `ICacheResp.fault` propagation.
4. ASID + `user` support, shared PWC, and hardware A/D updates.

## 6. Verification commands

From the repository root:

```bash
scripts/sbt.sh hw compile
scripts/sbt.sh hw "runMain aurora.MMUGen build/rtl-mmu"
python3 -m unittest tests.test_mmu_model
python3 tests/mmu/run_mmu.py            # builds the Verilator TB if needed
python3 tests/mmu/run_mmu.py --rebuild  # force RTL + Verilator rebuild
```

`tests/mmu/run_mmu.py` covers: identity mapping, 4 KiB/2 MiB/1 GiB leaves,
read-only/write-only/exec-only permission faults, invalid and reserved PTEs,
non-leaf at level 2 (normal three-level walk) and at level 0 (reserved),
superpage alignment, `A`/`D` faults, non-canonical VAs, bypass/`MODE 0`/bad
MODE, TLB hit/miss/flush at all three page sizes, page-walk-cache hits,
round-robin TLB replacement pressure, and 200 seeded random differential
requests against `tests/test_mmu_model.py` (canonical/negative/non-canonical
VAs, all page sizes, mixed permissions). The TB also enforces the invariant
that a request performs at most three page-table line reads.
