package aurora

import chisel3._
import chisel3.util._

/** Sv39-compatible MMU: per-CU TLB + page-table walker + page-walk cache.
  *
  * Translation format (see `docs/mmu-integration.md` for the full ABI):
  *
  *  - `vaddr` is a 64-bit address container. Bits `[38:0]` are the virtual
  *    address; bits `[63:39]` must replicate bit 38 (canonical form).
  *  - The virtual page number is split `VPN[2]=vaddr[38:30]`,
  *    `VPN[1]=vaddr[29:21]`, `VPN[0]=vaddr[20:12]` (9+9+9+12).
  *  - PTEs are 8-byte little-endian entries (`V R W X U G A D RSW PPN`).
  *    All page tables have 512 entries and are 4 KiB aligned.
  *  - `PPN = pte[37:10]` (28 bits) so a leaf yields the full 40-bit physical
  *    address `PPN << 12 | page offset`. PTE bits `[53:38]` must be zero.
  *  - A leaf may only appear at level 2 (1 GiB), level 1 (2 MiB) or level 0
  *    (4 KiB). A leaf at level 1 needs `pte[18:10]==0`; at level 2 it needs
  *    `pte[27:10]==0` (superpage alignment). A non-leaf PTE at level 0 faults.
  *  - `W=1,R=0` is reserved.
  *
  * Address-space and privilege support (MMU v2, first increment):
  *
  *  - `satp[59:44]` is the 9-bit ASID. The TLB and page-walk cache are tagged
  *    with it, so changing `satp` to another ASID does not alias another
  *    address space even without a flush. A leaf whose `G` bit is set (or
  *    that descends from a non-leaf with `G=1`) is cached as a global entry
  *    and matches every ASID.
  *  - `io.flush` invalidates every TLB/PWC entry, including global ones.
  *    `io.flushAsid` invalidates the non-global entries of `io.flushAsidVal`
  *    only (SFENCE.VMA-with-ASID semantics). Both pulse a flush epoch so a
  *    walk that was in flight when the flush arrived cannot refill the arrays
  *    with a pre-flush translation. The response of that in-flight walk is
  *    still returned; software must quiesce the CUs before switching `satp`.
  *  - `MmuReq.user` selects U-mode (`1`) or S-mode (`0`). The U bit is
  *    enforced: U-mode may only use U pages, S-mode may only execute S pages
  *    and may only load/store U pages when `io.sum` is set. Loads may use an
  *    execute-only page when `io.mxr` is set (RISC-V MXR). A privilege
  *    mismatch is `FAULT_PRIVILEGE`; an R/W/X mismatch is `FAULT_PERMISSION`.
  *  - `A`/`D` are checked but **not** updated: the implemented hardware A/D
  *    policy is fault-and-software-manage. A missing `A`, or a missing `D` on
  *    a write, faults with `FAULT_AD`; the software page-table manager sets
  *    the bit, shoots the ASID down and retries. TLB entries cache `R/W/X`,
  *    `U`, `A` and `D`, so the checks also apply on a TLB hit.
  *
  * Translation is active when `io.enable` is high and `satp.MODE==8`
  * (Sv39). `satp[63:60]` is MODE, `satp[43:0]` is the root PPN; the root PA
  * is `satp[27:0] << 12` (Sv39 `PPN << 12`, restricted to the implemented
  * 40-bit physical address). `satp[43:28]` must be zero (root outside the
  * 40-bit physical space) or the request faults. MODE 0 (bare) and
  * `io.enable==0` bypass translation with `paddr=vaddr[39:0]`. Any other MODE
  * faults.
  *
  * Faults are returned on `io.resp` (`fault=1`, detailed `faultCode`); the
  * walker stops issuing memory requests as soon as a fault is detected
  * ("saturates"). At most one page-table line read is outstanding.
  *
  * The TLB is fully associative with 32 entries and caches 4 KiB, 2 MiB and
  * 1 GiB translations. The page-walk cache is fully associative with 8
  * entries and is keyed by `(ASID, 40-bit physical PTE address)` (global PTEs
  * match any ASID). Both arrays are tagged by ASID; `io.flush` clears both in
  * one cycle and `io.flushAsid` clears one address space. Both block new
  * requests for that cycle; they do not abort an in-flight walk, but the
  * flush epoch prevents that walk from refilling the arrays.
  */
object MMU {
  val PA_BITS = 40
  val VA_BITS = 39
  val PAGE_SHIFT = 12
  val VPN_BITS = 27
  val PPN_BITS = 28
  val ASID_BITS = 9

  val TLB_ENTRIES = 32
  val PWC_ENTRIES = 8

  // Detailed fault codes. Integration maps any non-zero code to the ISA-level
  // page-fault code 3 (docs/01-isa.md section 13).
  val FAULT_NONE = 0
  val FAULT_NONCANONICAL = 1
  val FAULT_INVALID_PTE = 2
  val FAULT_PERMISSION = 3
  val FAULT_RESERVED = 4
  val FAULT_MISALIGNED = 5
  val FAULT_BAD_SATP = 6
  val FAULT_AD = 7
  val FAULT_PRIVILEGE = 8

  // TLB page-size encoding (equal to the leaf level).
  val SIZE_4K = 0
  val SIZE_2M = 1
  val SIZE_1G = 2
}

/** One virtual-address translation request. `write` and `exec` are mutually
  * exclusive access-type selectors; a request with neither is a load.
  * `user` is the privilege of the requester: `true` = U-mode, `false` =
  * S-mode (the GPU has no M-mode). */
class MmuReq extends Bundle {
  val vaddr = UInt(64.W)
  val write = Bool()
  val exec = Bool()
  val user = Bool()
}

/** Translation result. `paddr` is valid only when `fault` is low. */
class MmuResp extends Bundle {
  val paddr = UInt(MMU.PA_BITS.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}

/** Stage-1 page-table fetch request in nested two-stage mode. `lineAddr` is
  * the guest-physical 64-byte line holding the PTE and `pteAddr` is the
  * guest-physical byte address of the PTE itself (used for precise fault
  * attribution). */
class MmuPteReq extends Bundle {
  val lineAddr = UInt(MMU.PA_BITS.W)
  val pteAddr = UInt(MMU.PA_BITS.W)
}

/** Data returned for a nested stage-1 PTE fetch (the translated 64-byte line). */
class MmuPteResp extends Bundle {
  val data = UInt(512.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}

/** First page fault observed by a CU since the last launch. The CU maps it to
  * ISA fault code 3 (`docs/01-isa.md` §13) and exports the virtual address and
  * access type for the `MMU_FAULT*` CSR window. */
class MmuFault extends Bundle {
  val valid = Bool()
  val code = UInt(8.W)
  val addr = UInt(64.W)
  val write = Bool()
  /** The faulting access was an instruction fetch (`write=0, exec=1`). */
  val exec = Bool()
}

class MMU(c: AuroraConfig, nestedCapable: Boolean = false,
          perRequestCtx: Boolean = false) extends Module {
  import MMU._

  require(c.addrBits == PA_BITS, s"MMU requires addrBits=$PA_BITS (got ${c.addrBits})")
  require(c.dataBits == 512, s"MMU expects 64-byte memory lines (dataBits=512, got ${c.dataBits})")
  /** Per-request descriptor-provided context port/tags are elaborated only for
    * the CU-local MMU in an opt-in `textureMmu` build; CP/graphics/IOMMU MMUs
    * keep their exact original port list and tags. */
  val texCtx = c.textureMmu && perRequestCtx

  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new MmuReq))
    val resp = Decoupled(new MmuResp)
    val mem = new AuroraMemPort(c)
    val satp = Input(UInt(64.W))
    val enable = Input(Bool())
    /** Flush every TLB/PWC entry, including global mappings. */
    val flush = Input(Bool())
    /** Flush the non-global TLB/PWC entries of `flushAsidVal` (SFENCE.VMA
      * with an ASID). Ignored when `flush` is asserted in the same cycle. */
    val flushAsid = Input(Bool())
    val flushAsidVal = Input(UInt(ASID_BITS.W))
    /** sstatus.SUM: S-mode may load/store U pages. */
    val sum = Input(Bool())
    /** sstatus.MXR: a load may read an execute-only page. */
    val mxr = Input(Bool())
    /** Opt-in per-request translation context (G6.6q.4b). Present only in a
      * `textureMmu` build so the shared per-CU MMU can serve descriptor-
      * provided root/ASID/VMID requests alongside the CU data/fetch stream. */
    val ctx = if (texCtx) Some(Input(new MmuPortCtx)) else None
    /** Free-running translation evidence (A1a CP-VM attachment).
      *
      * `statTlbHits`/`statTlbMisses` count translated requests that resolved
      * from the TLB or started a page walk; `statWalks` counts walk starts
      * (a TLB miss that enters the walker, even when a PWC entry satisfies
      * a level); `statFaults` counts fault responses delivered on `resp`.
      * Bypass requests (`enable=0` or bare MODE) are not counted.
      */
    val statTlbHits = Output(UInt(32.W))
    val statTlbMisses = Output(UInt(32.W))
    val statWalks = Output(UInt(32.W))
    val statFaults = Output(UInt(32.W))
    /** Nested two-stage PTE-fetch interface (elaborated only when the unit is
      * instantiated as nested-capable). With `nestedMode=false` every path is
      * the original physical `io.mem` fetch. With `nestedMode=true` each
      * page-table line fetch is emitted on `pteReq` with a guest-physical
      * address and the translated line is returned on `pteResp`; the walker
      * still owns all TLB/PWC/epoch state and checks the returned PTE with the
      * exact same Sv39 rules. `abort` cancels an in-flight walk when the
      * enclosing two-stage wrapper rejects or faults a PTE translation; no
      * response is produced for the aborted request. */
    val nestedMode = if (nestedCapable) Some(Input(Bool())) else None
    val pteReq = if (nestedCapable) Some(Decoupled(new MmuPteReq)) else None
    val pteResp = if (nestedCapable) Some(Flipped(Decoupled(new MmuPteResp))) else None
    val abort = if (nestedCapable) Some(Input(Bool())) else None
  })

  if (nestedCapable) {
    io.pteReq.get.valid := false.B
    io.pteReq.get.bits := 0.U.asTypeOf(new MmuPteReq)
    io.pteResp.get.ready := false.B
  }
  val reqNestedReg =
    if (nestedCapable) Some(RegInit(false.B)) else None
  val reqNested: Bool = reqNestedReg.getOrElse(false.B)
  val satpIn: UInt = if (texCtx) io.ctx.get.satp else io.satp
  val enableIn: Bool = if (texCtx) io.ctx.get.enable else io.enable
  val sumIn: Bool = if (texCtx) io.ctx.get.sum else io.sum
  val mxrIn: Bool = if (texCtx) io.ctx.get.mxr else io.mxr
  val curVmid: UInt = if (texCtx) io.ctx.get.vmid else 0.U(8.W)
  val curRoot: UInt = satpIn(27, 0)
  val reqVmidReg =
    if (texCtx) Some(RegInit(0.U(8.W))) else None
  val reqRootReg =
    if (texCtx) Some(RegInit(0.U(28.W))) else None
  // The per-request context can change while a walk is in progress (the
  // arbiter serves other ports); latch SUM/MXR with the request so the leaf
  // permission checks use the accepted request's context.
  val reqSumReg =
    if (texCtx) Some(RegInit(false.B)) else None
  val reqMxrReg =
    if (texCtx) Some(RegInit(false.B)) else None
  val tlbVmid =
    if (texCtx) Some(Reg(Vec(TLB_ENTRIES, UInt(8.W)))) else None
  val tlbRoot =
    if (texCtx) Some(Reg(Vec(TLB_ENTRIES, UInt(28.W)))) else None
  val pwcVmid =
    if (texCtx) Some(Reg(Vec(PWC_ENTRIES, UInt(8.W)))) else None
  val pwcRoot =
    if (texCtx) Some(Reg(Vec(PWC_ENTRIES, UInt(28.W)))) else None

  // ---------------------------------------------------------------- TLB state
  val tlbValid = RegInit(VecInit(Seq.fill(TLB_ENTRIES)(false.B)))
  val tlbVpn = Reg(Vec(TLB_ENTRIES, UInt(VPN_BITS.W)))
  val tlbPpn = Reg(Vec(TLB_ENTRIES, UInt(PPN_BITS.W)))
  val tlbSize = Reg(Vec(TLB_ENTRIES, UInt(2.W)))
  val tlbAsid = Reg(Vec(TLB_ENTRIES, UInt(ASID_BITS.W)))
  val tlbGlobal = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbU = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbR = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbW = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbX = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbA = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbD = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbRr = RegInit(0.U(log2Ceil(TLB_ENTRIES).W))

  // ------------------------------------------------------- page-walk cache
  val pwcValid = RegInit(VecInit(Seq.fill(PWC_ENTRIES)(false.B)))
  val pwcAddr = Reg(Vec(PWC_ENTRIES, UInt(PA_BITS.W)))
  val pwcPte = Reg(Vec(PWC_ENTRIES, UInt(64.W)))
  val pwcAsid = Reg(Vec(PWC_ENTRIES, UInt(ASID_BITS.W)))
  val pwcGlobal = Reg(Vec(PWC_ENTRIES, Bool()))
  val pwcRr = RegInit(0.U(log2Ceil(PWC_ENTRIES).W))

  // ------------------------------------------------------------ walker state
  val sIdle :: sWalk :: sMemWait :: sCheck :: sResp :: Nil = Enum(5)
  val state = RegInit(sIdle)

  val reqReg = Reg(new MmuReq)
  val respReg = RegInit(0.U.asTypeOf(new MmuResp))
  val level = RegInit(2.U(2.W))
  val tableBase = RegInit(0.U(PA_BITS.W))
  val vpn = RegInit(0.U(VPN_BITS.W))
  val pteReg = RegInit(0.U(64.W))
  val pteAddrReg = RegInit(0.U(PA_BITS.W))
  // ASID of the request being walked; latched at acceptance so a `satp` write
  // during the walk cannot retag the fill.
  val reqAsid = RegInit(0.U(ASID_BITS.W))
  // `G` accumulates down the walk: a non-leaf PTE with G=1 makes every mapping
  // beneath it global.
  val gWalkGlobal = RegInit(false.B)
  // Flush epoch: every flush-all/flush-asid increments it. A walk only refills
  // the TLB/PWC if its epoch still matches, so an in-flight pre-flush walk
  // cannot resurrect a stale entry.
  val flushEpoch = RegInit(0.U(8.W))
  val reqEpoch = RegInit(0.U(8.W))
  // Translation evidence counters (reset only by the block reset).
  val tlbHitCnt = RegInit(0.U(32.W))
  val tlbMissCnt = RegInit(0.U(32.W))
  val walkCnt = RegInit(0.U(32.W))
  val faultCnt = RegInit(0.U(32.W))
  io.statTlbHits := tlbHitCnt
  io.statTlbMisses := tlbMissCnt
  io.statWalks := walkCnt
  io.statFaults := faultCnt

  // ------------------------------------------------------------ TLB lookup
  val satpAsid = satpIn(59, 44)

  def vpnMask(size: UInt): UInt =
    Mux(size === SIZE_4K.U, "h7ffffff".U,
      Mux(size === SIZE_2M.U, "h7fffe00".U, "h7fc0000".U))

  val reqVpn = io.req.bits.vaddr(38, 12)
  val tlbMatch = VecInit((0 until TLB_ENTRIES).map { i =>
    val m = vpnMask(tlbSize(i))
    val asidMatch: Bool =
      if (texCtx)
        tlbAsid(i) === satpAsid && tlbVmid.get(i) === curVmid &&
          tlbRoot.get(i) === curRoot
      else tlbAsid(i) === satpAsid
    tlbValid(i) && (tlbGlobal(i) || asidMatch) &&
      ((tlbVpn(i) & m) === (reqVpn & m))
  }).asUInt
  val tlbHit = tlbMatch.orR
  val tlbHitIdx = PriorityEncoder(tlbMatch)

  val tlbHasFree = !tlbValid.asUInt.andR
  val tlbFillIdx = Mux(tlbHasFree, PriorityEncoder(~tlbValid.asUInt), tlbRr)

  // ------------------------------------------------------ page-walk cache lookup
  val walkVpn = MuxLookup(level, vpn(8, 0))(Seq(
    2.U -> vpn(26, 18),
    1.U -> vpn(17, 9),
    0.U -> vpn(8, 0)
  ))
  val walkPteAddr = Cat(tableBase(39, 12), walkVpn, 0.U(3.W))
  val walkLineAddr = Cat(walkPteAddr(39, 6), 0.U(6.W))

  val pwcMatch = VecInit((0 until PWC_ENTRIES).map { i =>
    val asidMatch: Bool =
      if (texCtx)
        pwcAsid(i) === reqAsid &&
          pwcVmid.get(i) === reqVmidReg.get &&
          pwcRoot.get(i) === reqRootReg.get
      else pwcAsid(i) === reqAsid
    pwcValid(i) && (pwcGlobal(i) || asidMatch) &&
      pwcAddr(i) === walkPteAddr
  }).asUInt
  val pwcHit = pwcMatch.orR
  val pwcHitIdx = PriorityEncoder(pwcMatch)

  val pwcHasFree = !pwcValid.asUInt.andR
  val pwcFillIdx = Mux(pwcHasFree, PriorityEncoder(~pwcValid.asUInt), pwcRr)

  // ------------------------------------------------------------- output wiring
  val flushAny = io.flush || io.flushAsid
  io.req.ready := (state === sIdle) && !flushAny
  io.resp.valid := state === sResp
  io.resp.bits := respReg

  io.mem.req.valid := false.B
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := walkLineAddr
  io.mem.req.bits.data := 0.U
  io.mem.req.bits.strb := 0.U
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy := 0.U
  val nestedActive = if (nestedCapable) reqNested else false.B
  io.mem.resp.ready := (state === sMemWait) && !nestedActive
  if (nestedCapable) {
    io.pteResp.get.ready := (state === sMemWait) && nestedActive
  }

  def respondFault(code: Int): Unit = {
    respReg.paddr := 0.U
    respReg.fault := true.B
    respReg.faultCode := code.U
    state := sResp
  }

  def respondPaddr(paddr: UInt): Unit = {
    respReg.paddr := paddr
    respReg.fault := false.B
    respReg.faultCode := FAULT_NONE.U
    state := sResp
  }

  def acceptPteLine(data: UInt): Unit = {
    val pteSel = MuxLookup(pteAddrReg(5, 3), 0.U(64.W))(
      (0 until 8).map(i => i.U -> data(64 * i + 63, 64 * i))
    )
    pteReg := pteSel
    when(!flushAny && reqEpoch === flushEpoch) {
      pwcValid(pwcFillIdx) := true.B
      pwcAddr(pwcFillIdx) := pteAddrReg
      pwcPte(pwcFillIdx) := pteSel
      pwcAsid(pwcFillIdx) := reqAsid
      if (texCtx) {
        pwcVmid.get(pwcFillIdx) := reqVmidReg.get
        pwcRoot.get(pwcFillIdx) := reqRootReg.get
      }
      // A global PTE may be shared between address spaces; tag it so and the
      // cache ignores the ASID on lookup. Non-global entries stay ASID-tagged.
      pwcGlobal(pwcFillIdx) := pteSel(5)
      pwcRr := Mux(pwcFillIdx === (PWC_ENTRIES - 1).U, 0.U, pwcFillIdx + 1.U)
    }
    state := sCheck
  }

  def leafPaddr(ppn: UInt, vaddr: UInt, leafLevel: UInt): UInt =
    Mux(leafLevel === SIZE_4K.U, Cat(ppn, vaddr(11, 0)),
      Mux(leafLevel === SIZE_2M.U, Cat(ppn(27, 9), vaddr(20, 0)),
        Cat(ppn(27, 18), vaddr(29, 0))))

  // Privilege check for one leaf's U bit, independent of R/W/X.
  def privilegeFault(user: Bool, pU: Bool, exec: Bool, sum: Bool): Bool =
    Mux(user, !pU, pU && (exec || !sum))

  // -------------------------------------------------------------- request path
  val mode = satpIn(63, 60)
  val sv39 = enableIn && (mode === 8.U)
  val badSatp = enableIn && (mode =/= 0.U) && (mode =/= 8.U)
  val satpPpnBad = satpIn(43, 28).orR
  val canonical = (io.req.bits.vaddr(63, 39) === 0.U) ||
    (io.req.bits.vaddr(63, 39) === ((BigInt(1) << 25) - 1).U)

  val hitPaddr = leafPaddr(tlbPpn(tlbHitIdx), io.req.bits.vaddr, tlbSize(tlbHitIdx))
  val hitLoadOk = tlbR(tlbHitIdx) || (mxrIn && tlbX(tlbHitIdx))
  val hitPermOk =
    (!io.req.bits.exec || tlbX(tlbHitIdx)) &&
      (!io.req.bits.write || tlbW(tlbHitIdx)) &&
      (io.req.bits.exec || io.req.bits.write || hitLoadOk)
  val hitPrivFault =
    privilegeFault(io.req.bits.user, tlbU(tlbHitIdx), io.req.bits.exec, sumIn)
  val hitAdOk = tlbA(tlbHitIdx) && (!io.req.bits.write || tlbD(tlbHitIdx))

  when(state === sIdle && io.req.fire) {
    reqReg := io.req.bits
    reqAsid := satpAsid
    reqEpoch := flushEpoch
    if (texCtx) {
      reqVmidReg.get := io.ctx.get.vmid
      reqRootReg.get := satpIn(27, 0)
      reqSumReg.get := io.ctx.get.sum
      reqMxrReg.get := io.ctx.get.mxr
    }
    if (nestedCapable) { reqNestedReg.get := io.nestedMode.get }
    when(!enableIn) {
      // Bring-up bypass: PA = VA[39:0].
      respondPaddr(io.req.bits.vaddr(39, 0))
    }.elsewhen(badSatp || (sv39 && satpPpnBad)) {
      respondFault(FAULT_BAD_SATP)
    }.elsewhen(mode === 0.U) {
      // satp MODE 0 is bare even with the MMU enabled.
      respondPaddr(io.req.bits.vaddr(39, 0))
    }.elsewhen(!canonical) {
      respondFault(FAULT_NONCANONICAL)
    }.elsewhen(tlbHit) {
      tlbHitCnt := tlbHitCnt + 1.U
      when(hitPrivFault) {
        respondFault(FAULT_PRIVILEGE)
      }.elsewhen(!hitPermOk) {
        respondFault(FAULT_PERMISSION)
      }.elsewhen(!hitAdOk) {
        respondFault(FAULT_AD)
      }.otherwise {
        respondPaddr(hitPaddr)
      }
    }.otherwise {
      tlbMissCnt := tlbMissCnt + 1.U
      walkCnt := walkCnt + 1.U
      vpn := reqVpn
      level := 2.U
      tableBase := Cat(satpIn(27, 0), 0.U(12.W))
      gWalkGlobal := false.B
      state := sWalk
    }
  }

  // ------------------------------------------------------------ walker states
  when(state === sWalk) {
    when(pwcHit) {
      pteReg := pwcPte(pwcHitIdx)
      state := sCheck
    }.otherwise {
      if (nestedCapable) {
        when(reqNested) {
          io.pteReq.get.valid := true.B
          io.pteReq.get.bits.lineAddr := walkLineAddr
          io.pteReq.get.bits.pteAddr := walkPteAddr
          when(io.pteReq.get.fire) {
            pteAddrReg := walkPteAddr
            state := sMemWait
          }
        }.otherwise {
          io.mem.req.valid := true.B
          when(io.mem.req.fire) {
            pteAddrReg := walkPteAddr
            state := sMemWait
          }
        }
      } else {
        io.mem.req.valid := true.B
        when(io.mem.req.fire) {
          pteAddrReg := walkPteAddr
          state := sMemWait
        }
      }
    }
  }

  if (nestedCapable) {
    when(state === sMemWait) {
      when(reqNested) {
        when(io.pteResp.get.valid) {
          when(io.pteResp.get.bits.fault) {
            // The wrapper reports the stage-2 fault/rejection itself and
            // aborts this walk without a stage-1 response.
            state := sIdle
          }.otherwise {
            acceptPteLine(io.pteResp.get.bits.data)
          }
        }
      }.elsewhen(io.mem.resp.fire) {
        acceptPteLine(io.mem.resp.bits.data)
      }
    }
  } else {
    when(state === sMemWait && io.mem.resp.fire) {
      acceptPteLine(io.mem.resp.bits.data)
    }
  }

  when(state === sCheck) {
    val pte = pteReg
    val pV = pte(0)
    val pR = pte(1)
    val pW = pte(2)
    val pX = pte(3)
    val pU = pte(4)
    val pG = pte(5)
    val pA = pte(6)
    val pD = pte(7)
    val leaf = pR || pX
    val ppn = pte(37, 10)
    val ppnOutOfRange = pte(53, 38).orR
    val misaligned = Mux(level === 1.U, pte(18, 10).orR,
      Mux(level === 2.U, pte(27, 10).orR, false.B))
    val reqSum: Bool = if (texCtx) reqSumReg.get else io.sum
    val reqMxr: Bool = if (texCtx) reqMxrReg.get else io.mxr
    val privFault = privilegeFault(reqReg.user, pU, reqReg.exec, reqSum)
    val loadOk = pR || (reqMxr && pX)
    val permFault =
      (reqReg.exec && !pX) ||
        (reqReg.write && !pW) ||
        (!reqReg.exec && !reqReg.write && !loadOk)
    val adFault = !pA || (reqReg.write && !pD)
    val entryGlobal = gWalkGlobal || pG

    when(!pV) {
      respondFault(FAULT_INVALID_PTE)
    }.elsewhen(pW && !pR) {
      respondFault(FAULT_RESERVED)
    }.elsewhen(ppnOutOfRange) {
      respondFault(FAULT_RESERVED)
    }.elsewhen(leaf) {
      when(misaligned) {
        respondFault(FAULT_MISALIGNED)
      }.elsewhen(privFault) {
        respondFault(FAULT_PRIVILEGE)
      }.elsewhen(permFault) {
        respondFault(FAULT_PERMISSION)
      }.elsewhen(adFault) {
        respondFault(FAULT_AD)
      }.otherwise {
        when(!flushAny && reqEpoch === flushEpoch) {
          tlbValid(tlbFillIdx) := true.B
          tlbVpn(tlbFillIdx) := vpn
          tlbPpn(tlbFillIdx) := ppn
          tlbSize(tlbFillIdx) := level
          tlbAsid(tlbFillIdx) := reqAsid
          if (texCtx) {
            tlbVmid.get(tlbFillIdx) := reqVmidReg.get
            tlbRoot.get(tlbFillIdx) := reqRootReg.get
          }
          tlbGlobal(tlbFillIdx) := entryGlobal
          tlbU(tlbFillIdx) := pU
          tlbR(tlbFillIdx) := pR
          tlbW(tlbFillIdx) := pW
          tlbX(tlbFillIdx) := pX
          tlbA(tlbFillIdx) := pA
          tlbD(tlbFillIdx) := pD
          tlbRr := Mux(tlbFillIdx === (TLB_ENTRIES - 1).U, 0.U, tlbFillIdx + 1.U)
        }
        respondPaddr(leafPaddr(ppn, reqReg.vaddr, level))
      }
    }.otherwise {
      // Non-leaf. A pointer at the leaf level is a reserved encoding.
      when(level === 0.U) {
        respondFault(FAULT_RESERVED)
      }.otherwise {
        gWalkGlobal := entryGlobal
        level := level - 1.U
        tableBase := Cat(ppn, 0.U(12.W))
        state := sWalk
      }
    }
  }

  when(state === sResp && io.resp.fire) {
    when(respReg.fault) { faultCnt := faultCnt + 1.U }
    state := sIdle
  }

  // Nested wrapper abort: cancel an in-flight walk (stage-2 PTE fetch fault
  // or rejection) without emitting a stage-1 response. The wrapper owns the
  // returned response and fault attribution.
  if (nestedCapable) {
    when(io.abort.get &&
      (state === sWalk || state === sMemWait || state === sCheck)) {
      state := sIdle
    }
  }

  // Invalidate the caches. Flush-all clears everything (global included).
  // Flush-by-ASID follows SFENCE.VMA-with-ASID: only the non-global entries of
  // that address space are dropped. Both bump the epoch so a walk accepted
  // before the flush cannot refill the arrays with a stale translation. The
  // clear is the last connect and wins over a simultaneous fill.
  when(io.flush) {
    for (i <- 0 until TLB_ENTRIES) { tlbValid(i) := false.B }
    for (i <- 0 until PWC_ENTRIES) { pwcValid(i) := false.B }
    flushEpoch := flushEpoch + 1.U
  }.elsewhen(io.flushAsid) {
    for (i <- 0 until TLB_ENTRIES) {
      when(!tlbGlobal(i) && tlbAsid(i) === io.flushAsidVal) { tlbValid(i) := false.B }
    }
    for (i <- 0 until PWC_ENTRIES) {
      when(!pwcGlobal(i) && pwcAsid(i) === io.flushAsidVal) { pwcValid(i) := false.B }
    }
    flushEpoch := flushEpoch + 1.U
  }
}

/** CU-local MMU module name (avoids defining a second `MMU` module alongside
  * the MCU device-IOMMU's `MMU` in the block-elaboration flow). */
class CuMmu(c: AuroraConfig, perRequestCtx: Boolean = false)
    extends MMU(c, perRequestCtx = perRequestCtx) {
  override def desiredName = "CuMmu"
}
