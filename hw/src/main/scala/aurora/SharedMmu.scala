package aurora

import chisel3._
import chisel3.util._

/** Engine classes carried by a shared translation request for attribution. */
object SharedMmuEngine {
  val CP = 0
  val CU = 1
  val Graphics = 2
  val MCU = 3
}

/** One request to the shared GPU translation service (docs/mmu-integration.md §8).
  *
  * The virtual address, access type and privilege fields mirror [[MmuReq]].
  * `satp` carries the MODE/ASID(PASID)/root of the requesting context; `vmid`,
  * `context` and `engine` are cache tags and fault-attribution provenance. A
  * context's ASID/PASID and VMID both have to match for a non-global shared
  * TLB/PWC entry to hit, so two engines cannot alias one another's entries
  * even when they use the same VA. `engine` is 0 for the command processor,
  * 1 for a compute unit, 2 for graphics and 3 for the opt-in MCU aperture.
  */
class SharedMmuReq extends Bundle {
  val vaddr = UInt(64.W)
  val write = Bool()
  val exec = Bool()
  val user = Bool()
  val satp = UInt(64.W)
  val enable = Bool()
  val sum = Bool()
  val mxr = Bool()
  val vmid = UInt(8.W)
  val context = UInt(8.W)
  val engine = UInt(2.W)
}

/** Response from the shared translation service. The request tags are echoed
  * so a client or testbench can attribute a fault without a sideband. */
class SharedMmuResp extends Bundle {
  val paddr = UInt(MMU.PA_BITS.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
  val vaddr = UInt(64.W)
  val write = Bool()
  val exec = Bool()
  val asid = UInt(MMU.ASID_BITS.W)
  val vmid = UInt(8.W)
  val context = UInt(8.W)
  val engine = UInt(2.W)
}

/** Free-running counters captured for one requester port. */
class SharedMmuPortStats extends Bundle {
  val requests = UInt(32.W)
  val tlbHits = UInt(32.W)
  val tlbMisses = UInt(32.W)
  val walks = UInt(32.W)
  val pwcHits = UInt(32.W)
  val walkLines = UInt(32.W)
  val faults = UInt(32.W)
}

/** Free-running shared-hierarchy evidence (reset only by block reset). */
class SharedMmuStats extends Bundle {
  val requests = UInt(32.W)
  val tlbHits = UInt(32.W)
  val tlbMisses = UInt(32.W)
  val walks = UInt(32.W)
  val pwcHits = UInt(32.W)
  val walkLines = UInt(32.W)
  val faults = UInt(32.W)
  val shootdowns = UInt(32.W)
  val flushAll = UInt(32.W)
  val flushAsid = UInt(32.W)
  val flushVmid = UInt(32.W)
  val flushVa = UInt(32.W)
  val invalidated = UInt(32.W)
  val drainCycles = UInt(32.W)
  val maxDrainCycles = UInt(32.W)
  val faultCP = UInt(32.W)
  val faultCUData = UInt(32.W)
  val faultCUFetch = UInt(32.W)
  val faultGraphics = UInt(32.W)
  val faultMCU = UInt(32.W)
  val lastFaultValid = Bool()
  val lastFaultCode = UInt(8.W)
  val lastFaultAddr = UInt(64.W)
  val lastFaultWrite = Bool()
  val lastFaultExec = Bool()
  val lastFaultAsid = UInt(MMU.ASID_BITS.W)
  val lastFaultVmid = UInt(8.W)
  val lastFaultEngine = UInt(2.W)
  val lastFaultContext = UInt(8.W)
}

/** Bounded shared GPU MMU/TLB hierarchy.
  *
  * One instance is shared by the command processor and every compute unit.
  * It owns a central 64-entry fully associative TLB and 16-entry page-walk
  * cache used by all requester ports, a single Sv39 page-table walker and one
  * memory master for PTE line reads. Requests are accepted one at a time in
  * round-robin port order; a response goes only to the accepted port.
  *
  * TLB entries cache VPN/PPN/page-size, ASID(PASID), VMID, global, U/R/W/X/A/D,
  * and the filling engine/context as provenance. Privilege and R/W/X/A/D are
  * re-checked on every hit. A non-global entry matches only when both ASID and
  * VMID match; a global leaf matches every ASID/VMID. PWC entries are keyed by
  * (ASID, VMID, PTE address) with the same global rule.
  *
  * Shootdown (`flush`, `flushAsid`, `flushVmid`) is precise for the hierarchy:
  * new requests are paused, an accepted request is drained through its
  * response, then matching entries are invalidated (or all entries for
  * `flush`), the flush epoch advances, and `appliedFlush*` pulses are emitted
  * for the engines to drop stale I-cache/fault state. Invalidation and drain
  * counters are exposed for verification. The response of an already accepted
  * pre-flush request still carries its pre-flush translation; software must
  * quiesce work that cannot tolerate that, matching the per-CU MMU contract.
  */
class SharedMmu(c: AuroraConfig, ports: Int) extends Module {
  import MMU._

  require(ports >= 1)
  require(c.addrBits == PA_BITS, s"SharedMmu requires addrBits=$PA_BITS")
  require(c.dataBits == 512, "SharedMmu expects 64-byte memory lines")

  val TLB_ENTRIES = 64
  val PWC_ENTRIES = 16
  val portBits = math.max(1, log2Ceil(ports))

  val io = IO(new Bundle {
    val req = Vec(ports, Flipped(Decoupled(new SharedMmuReq)))
    val resp = Vec(ports, Decoupled(new SharedMmuResp))
    val mem = new AuroraMemPort(c)
    val flush = Input(Bool())
    val flushAsid = Input(Bool())
    val flushAsidVal = Input(UInt(ASID_BITS.W))
    val flushVmid = Input(Bool())
    val flushVmidVal = Input(UInt(8.W))
    /** Flush non-global entries matching (ASID, VMID) whose cached VA range
      * overlaps [flushVaVal, flushVaVal + flushVaPages*4KiB). TLB entries are
      * matched exactly by span overlap; PWC entries are keyed by PTE physical
      * address, so matching (ASID, VMID) PWC entries are conservatively
      * dropped. */
    val flushVa = Input(Bool())
    val flushVaVal = Input(UInt(64.W))
    val flushVaPages = Input(UInt(8.W))
    val flushVaAsid = Input(UInt(ASID_BITS.W))
    val flushVaVmid = Input(UInt(8.W))
    val flushBusy = Output(Bool())
    val flushDone = Output(Bool())
    val appliedFlush = Output(Bool())
    val appliedFlushAsid = Output(Bool())
    val appliedFlushAsidVal = Output(UInt(ASID_BITS.W))
    val appliedFlushVmid = Output(Bool())
    val appliedFlushVmidVal = Output(UInt(8.W))
    val appliedFlushVa = Output(Bool())
    val appliedFlushVaVal = Output(UInt(64.W))
    val appliedFlushVaPages = Output(UInt(8.W))
    val appliedFlushVaAsid = Output(UInt(ASID_BITS.W))
    val appliedFlushVaVmid = Output(UInt(8.W))
    val stats = Output(new SharedMmuStats)
    val portStats = Output(Vec(ports, new SharedMmuPortStats))
  })

  // ---------------------------------------------------------------- TLB state
  val tlbValid = RegInit(VecInit(Seq.fill(TLB_ENTRIES)(false.B)))
  val tlbVpn = Reg(Vec(TLB_ENTRIES, UInt(VPN_BITS.W)))
  val tlbPpn = Reg(Vec(TLB_ENTRIES, UInt(PPN_BITS.W)))
  val tlbSize = Reg(Vec(TLB_ENTRIES, UInt(2.W)))
  val tlbAsid = Reg(Vec(TLB_ENTRIES, UInt(ASID_BITS.W)))
  val tlbVmid = Reg(Vec(TLB_ENTRIES, UInt(8.W)))
  val tlbGlobal = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbU = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbR = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbW = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbX = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbA = Reg(Vec(TLB_ENTRIES, Bool()))
  val tlbD = Reg(Vec(TLB_ENTRIES, Bool()))
  // Provenance of the engine/context that filled the entry (not part of the
  // hit key, so engines share translations; recorded for attribution).
  val tlbFillEngine = Reg(Vec(TLB_ENTRIES, UInt(2.W)))
  val tlbFillCtx = Reg(Vec(TLB_ENTRIES, UInt(8.W)))
  val tlbRr = RegInit(0.U(log2Ceil(TLB_ENTRIES).W))
  // G6.6q.4b opt-in descriptor-root tag: a non-global entry matches only when
  // the request root PPN matches too, so descriptors can carry different page
  // tables under the same ASID/VMID without aliasing. Default builds omit it.
  val tlbRoot =
    if (c.textureMmu) Some(Reg(Vec(TLB_ENTRIES, UInt(28.W)))) else None

  // ------------------------------------------------------- page-walk cache
  val pwcValid = RegInit(VecInit(Seq.fill(PWC_ENTRIES)(false.B)))
  val pwcAddr = Reg(Vec(PWC_ENTRIES, UInt(PA_BITS.W)))
  val pwcPte = Reg(Vec(PWC_ENTRIES, UInt(64.W)))
  val pwcAsid = Reg(Vec(PWC_ENTRIES, UInt(ASID_BITS.W)))
  val pwcVmid = Reg(Vec(PWC_ENTRIES, UInt(8.W)))
  val pwcGlobal = Reg(Vec(PWC_ENTRIES, Bool()))
  val pwcRr = RegInit(0.U(log2Ceil(PWC_ENTRIES).W))
  val pwcRoot =
    if (c.textureMmu) Some(Reg(Vec(PWC_ENTRIES, UInt(28.W)))) else None

  // ------------------------------------------------------------ walker state
  val sIdle :: sWalk :: sMemWait :: sCheck :: sResp :: Nil = Enum(5)
  val state = RegInit(sIdle)
  val activePort = RegInit(0.U(portBits.W))
  val rrPort = RegInit(0.U(portBits.W))
  val reqReg = Reg(new SharedMmuReq)
  val respReg = RegInit(0.U.asTypeOf(new SharedMmuResp))
  val level = RegInit(2.U(2.W))
  val tableBase = RegInit(0.U(PA_BITS.W))
  val vpn = RegInit(0.U(VPN_BITS.W))
  val pteReg = RegInit(0.U(64.W))
  val pteAddrReg = RegInit(0.U(PA_BITS.W))
  val reqAsid = RegInit(0.U(ASID_BITS.W))
  val gWalkGlobal = RegInit(false.B)
  val flushEpoch = RegInit(0.U(8.W))
  val reqEpoch = RegInit(0.U(8.W))

  // ------------------------------------------------------ shootdown request
  val pendAll = RegInit(false.B)
  val pendAsid = RegInit(false.B)
  val pendAsidVal = RegInit(0.U(ASID_BITS.W))
  val pendVmid = RegInit(false.B)
  val pendVmidVal = RegInit(0.U(8.W))
  val pendVa = RegInit(false.B)
  val pendVaVal = RegInit(0.U(64.W))
  val pendVaPages = RegInit(0.U(8.W))
  val pendVaAsid = RegInit(0.U(ASID_BITS.W))
  val pendVaVmid = RegInit(0.U(8.W))
  val pendAny = pendAll || pendAsid || pendVmid || pendVa
  val drainCnt = RegInit(0.U(32.W))
  val flushIn = io.flush || io.flushAsid || io.flushVmid || io.flushVa
  val applyFlush = (state === sIdle) && pendAny

  // ------------------------------------------------------- evidence counters
  val reqCnt = RegInit(0.U(32.W))
  val hitCnt = RegInit(0.U(32.W))
  val missCnt = RegInit(0.U(32.W))
  val walkCnt = RegInit(0.U(32.W))
  val pwcHitCnt = RegInit(0.U(32.W))
  val walkLineCnt = RegInit(0.U(32.W))
  val faultCnt = RegInit(0.U(32.W))
  val shootdownCnt = RegInit(0.U(32.W))
  val flushAllCnt = RegInit(0.U(32.W))
  val flushAsidCnt = RegInit(0.U(32.W))
  val flushVmidCnt = RegInit(0.U(32.W))
  val flushVaCnt = RegInit(0.U(32.W))
  val invalidatedCnt = RegInit(0.U(32.W))
  val drainCycleCnt = RegInit(0.U(32.W))
  val maxDrainCnt = RegInit(0.U(32.W))
  val faultCpCnt = RegInit(0.U(32.W))
  val faultCuDataCnt = RegInit(0.U(32.W))
  val faultCuFetchCnt = RegInit(0.U(32.W))
  val faultGraphicsCnt = RegInit(0.U(32.W))
  val faultMcuCnt = RegInit(0.U(32.W))
  val lastValid = RegInit(false.B)
  val lastCode = RegInit(0.U(8.W))
  val lastAddr = RegInit(0.U(64.W))
  val lastWrite = RegInit(false.B)
  val lastExec = RegInit(false.B)
  val lastAsid = RegInit(0.U(ASID_BITS.W))
  val lastVmid = RegInit(0.U(8.W))
  val lastEngine = RegInit(0.U(2.W))
  val lastContext = RegInit(0.U(8.W))

  val portReq = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portHit = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portMiss = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portWalk = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portPwcHit = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portWalkLine = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portFault = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))

  // ------------------------------------------------------ port selection
  val selValid = WireDefault(false.B)
  val selPort = WireDefault(0.U(portBits.W))
  for (k <- (0 until ports).reverse) {
    val idx = ((rrPort +& k.U) % ports.U)(portBits - 1, 0)
    when(io.req(idx).valid) {
      selPort := idx
      selValid := true.B
    }
  }
  val portAccept = (state === sIdle) && !pendAny && !flushIn &&
    selValid
  for (i <- 0 until ports) {
    io.req(i).ready := portAccept && selPort === i.U
    io.resp(i).valid := state === sResp && activePort === i.U
    io.resp(i).bits := respReg
  }
  val reqFire = portAccept && io.req(selPort).ready
  val reqIn = io.req(selPort).bits
  val reqNow = Wire(new SharedMmuReq)
  reqNow := Mux(state === sIdle, reqIn, reqReg)
  val satpAsid = reqNow.satp(59, 44)
  val reqVmid = reqNow.vmid

  // ------------------------------------------------------------ TLB lookup
  def vpnMask(size: UInt): UInt =
    Mux(size === SIZE_4K.U, "h7ffffff".U,
      Mux(size === SIZE_2M.U, "h7fffe00".U, "h7fc0000".U))

  val reqVpn = reqNow.vaddr(38, 12)
  val tlbMatch = VecInit((0 until TLB_ENTRIES).map { i =>
    val m = vpnMask(tlbSize(i))
    val tagMatch: Bool =
      if (c.textureMmu)
        tlbAsid(i) === satpAsid && tlbVmid(i) === reqVmid &&
          tlbRoot.get(i) === reqNow.satp(27, 0)
      else tlbAsid(i) === satpAsid && tlbVmid(i) === reqVmid
    tlbValid(i) && (tlbGlobal(i) || tagMatch) &&
      ((tlbVpn(i) & m) === (reqVpn & m))
  }).asUInt
  val tlbHit = tlbMatch.orR
  val tlbHitIdx = PriorityEncoder(tlbMatch)
  val tlbHasFree = !tlbValid.asUInt.andR
  val tlbFillIdx = Mux(tlbHasFree, PriorityEncoder(~tlbValid.asUInt), tlbRr)

  // ------------------------------------------------------ PWC lookup
  val walkVpn = MuxLookup(level, vpn(8, 0))(Seq(
    2.U -> vpn(26, 18),
    1.U -> vpn(17, 9),
    0.U -> vpn(8, 0)
  ))
  val walkPteAddr = Cat(tableBase(39, 12), walkVpn, 0.U(3.W))
  val walkLineAddr = Cat(walkPteAddr(39, 6), 0.U(6.W))
  val pwcMatch = VecInit((0 until PWC_ENTRIES).map { i =>
    val tagMatch: Bool =
      if (c.textureMmu)
        pwcAsid(i) === reqAsid && pwcVmid(i) === reqReg.vmid &&
          pwcRoot.get(i) === reqReg.satp(27, 0)
      else pwcAsid(i) === reqAsid && pwcVmid(i) === reqReg.vmid
    pwcValid(i) && (pwcGlobal(i) || tagMatch) &&
      pwcAddr(i) === walkPteAddr
  }).asUInt
  val pwcHit = pwcMatch.orR
  val pwcHitIdx = PriorityEncoder(pwcMatch)
  val pwcHasFree = !pwcValid.asUInt.andR
  val pwcFillIdx = Mux(pwcHasFree, PriorityEncoder(~pwcValid.asUInt), pwcRr)

  // ------------------------------------------------------- invalidation set
  // VA-range descriptor: page index interval in 28 bits (Sv39 has 2^27
  // pages); entry spans are 1 / 512 / 262144 pages for 4 KiB / 2 MiB / 1 GiB.
  val vaTargetStart = Cat(0.U(1.W), pendVaVal(38, 12))
  val vaTargetEnd = vaTargetStart + pendVaPages.pad(28)
  def tlbSpan(size: UInt): UInt =
    Mux(size === SIZE_4K.U, 1.U(28.W),
      Mux(size === SIZE_2M.U, 512.U(28.W), 262144.U(28.W)))
  def tlbStart(i: Int): UInt = {
    val vpn = tlbVpn(i)
    val base = Mux(tlbSize(i) === SIZE_4K.U, vpn,
      Mux(tlbSize(i) === SIZE_2M.U, Cat(vpn(26, 9), 0.U(9.W)),
        Cat(vpn(26, 18), 0.U(18.W))))
    Cat(0.U(1.W), base)
  }
  val tlbVaKill = VecInit((0 until TLB_ENTRIES).map { i =>
    val start = tlbStart(i)
    val end = start + tlbSpan(tlbSize(i))
    !tlbGlobal(i) && tlbAsid(i) === pendVaAsid &&
      tlbVmid(i) === pendVaVmid && (start < vaTargetEnd) &&
      (vaTargetStart < end)
  })
  val pwcVaKill = VecInit((0 until PWC_ENTRIES).map { i =>
    !pwcGlobal(i) && pwcAsid(i) === pendVaAsid &&
      pwcVmid(i) === pendVaVmid
  })
  val killTlb = VecInit((0 until TLB_ENTRIES).map { i =>
    tlbValid(i) && (pendAll || (!tlbGlobal(i) &&
      ((pendAsid && tlbAsid(i) === pendAsidVal) ||
       (pendVmid && tlbVmid(i) === pendVmidVal) ||
       (pendVa && tlbVaKill(i)))))
  })
  val killPwc = VecInit((0 until PWC_ENTRIES).map { i =>
    pwcValid(i) && (pendAll || (!pwcGlobal(i) &&
      ((pendAsid && pwcAsid(i) === pendAsidVal) ||
       (pendVmid && pwcVmid(i) === pendVmidVal) ||
       (pendVa && pwcVaKill(i)))))
  })
  val invalNow = PopCount(killTlb.asUInt) + PopCount(killPwc.asUInt)

  // ------------------------------------------------------------- memory port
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
  io.mem.resp.ready := state === sMemWait

  def respondFault(r: SharedMmuReq, code: Int): Unit = {
    respReg.paddr := 0.U
    respReg.fault := true.B
    respReg.faultCode := code.U
    respReg.vaddr := r.vaddr
    respReg.write := r.write
    respReg.exec := r.exec
    respReg.asid := r.satp(59, 44)
    respReg.vmid := r.vmid
    respReg.context := r.context
    respReg.engine := r.engine
    state := sResp
  }

  def respondPaddr(r: SharedMmuReq, paddr: UInt): Unit = {
    respReg.paddr := paddr
    respReg.fault := false.B
    respReg.faultCode := FAULT_NONE.U
    respReg.vaddr := r.vaddr
    respReg.write := r.write
    respReg.exec := r.exec
    respReg.asid := r.satp(59, 44)
    respReg.vmid := r.vmid
    respReg.context := r.context
    respReg.engine := r.engine
    state := sResp
  }

  def leafPaddr(ppn: UInt, vaddr: UInt, leafLevel: UInt): UInt =
    Mux(leafLevel === SIZE_4K.U, Cat(ppn, vaddr(11, 0)),
      Mux(leafLevel === SIZE_2M.U, Cat(ppn(27, 9), vaddr(20, 0)),
        Cat(ppn(27, 18), vaddr(29, 0))))

  def privilegeFault(user: Bool, pU: Bool, exec: Bool, sum: Bool): Bool =
    Mux(user, !pU, pU && (exec || !sum))

  // -------------------------------------------------------------- request path
  val mode = reqNow.satp(63, 60)
  val sv39 = reqNow.enable && (mode === 8.U)
  val badSatp = reqNow.enable && (mode =/= 0.U) && (mode =/= 8.U)
  val satpPpnBad = reqNow.satp(43, 28).orR
  val canonical = (reqNow.vaddr(63, 39) === 0.U) ||
    (reqNow.vaddr(63, 39) === ((BigInt(1) << 25) - 1).U)

  val hitPaddr = leafPaddr(tlbPpn(tlbHitIdx), reqNow.vaddr, tlbSize(tlbHitIdx))
  val hitLoadOk = tlbR(tlbHitIdx) || (reqNow.mxr && tlbX(tlbHitIdx))
  val hitPermOk =
    (!reqNow.exec || tlbX(tlbHitIdx)) &&
      (!reqNow.write || tlbW(tlbHitIdx)) &&
      (reqNow.exec || reqNow.write || hitLoadOk)
  val hitPrivFault =
    privilegeFault(reqNow.user, tlbU(tlbHitIdx), reqNow.exec, reqNow.sum)
  val hitAdOk = tlbA(tlbHitIdx) && (!reqNow.write || tlbD(tlbHitIdx))

  when(reqFire) {
    reqReg := reqIn
    activePort := selPort
    reqAsid := satpAsid
    reqEpoch := flushEpoch
    rrPort := Mux(selPort === (ports - 1).U, 0.U(portBits.W), selPort + 1.U)
    reqCnt := reqCnt + 1.U
    portReq(selPort) := portReq(selPort) + 1.U
    when(!reqIn.enable) {
      respondPaddr(reqIn, reqIn.vaddr(39, 0))
    }.elsewhen(badSatp || (sv39 && satpPpnBad)) {
      respondFault(reqIn, FAULT_BAD_SATP)
    }.elsewhen(mode === 0.U) {
      respondPaddr(reqIn, reqIn.vaddr(39, 0))
    }.elsewhen(!canonical) {
      respondFault(reqIn, FAULT_NONCANONICAL)
    }.elsewhen(tlbHit) {
      hitCnt := hitCnt + 1.U
      portHit(selPort) := portHit(selPort) + 1.U
      when(hitPrivFault) {
        respondFault(reqIn, FAULT_PRIVILEGE)
      }.elsewhen(!hitPermOk) {
        respondFault(reqIn, FAULT_PERMISSION)
      }.elsewhen(!hitAdOk) {
        respondFault(reqIn, FAULT_AD)
      }.otherwise {
        respondPaddr(reqIn, hitPaddr)
      }
    }.otherwise {
      missCnt := missCnt + 1.U
      walkCnt := walkCnt + 1.U
      portMiss(selPort) := portMiss(selPort) + 1.U
      portWalk(selPort) := portWalk(selPort) + 1.U
      vpn := reqVpn
      level := 2.U
      tableBase := Cat(reqIn.satp(27, 0), 0.U(12.W))
      gWalkGlobal := false.B
      state := sWalk
    }
  }

  // ------------------------------------------------------------ walker states
  when(state === sWalk) {
    when(pwcHit) {
      pteReg := pwcPte(pwcHitIdx)
      pwcHitCnt := pwcHitCnt + 1.U
      portPwcHit(activePort) := portPwcHit(activePort) + 1.U
      state := sCheck
    }.otherwise {
      io.mem.req.valid := true.B
      when(io.mem.req.fire) {
        pteAddrReg := walkPteAddr
        state := sMemWait
        walkLineCnt := walkLineCnt + 1.U
        portWalkLine(activePort) := portWalkLine(activePort) + 1.U
      }
    }
  }

  when(state === sMemWait && io.mem.resp.fire) {
    val pteSel = MuxLookup(pteAddrReg(5, 3), 0.U(64.W))(
      (0 until 8).map(i => i.U -> io.mem.resp.bits.data(64 * i + 63, 64 * i))
    )
    pteReg := pteSel
    when(!applyFlush && reqEpoch === flushEpoch) {
      pwcValid(pwcFillIdx) := true.B
      pwcAddr(pwcFillIdx) := pteAddrReg
      pwcPte(pwcFillIdx) := pteSel
      pwcAsid(pwcFillIdx) := reqAsid
      pwcVmid(pwcFillIdx) := reqReg.vmid
      if (c.textureMmu) {
        pwcRoot.get(pwcFillIdx) := reqReg.satp(27, 0)
      }
      pwcGlobal(pwcFillIdx) := pteSel(5)
      pwcRr := Mux(pwcFillIdx === (PWC_ENTRIES - 1).U, 0.U, pwcFillIdx + 1.U)
    }
    state := sCheck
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
    val privFault = privilegeFault(reqReg.user, pU, reqReg.exec, reqReg.sum)
    val loadOk = pR || (reqReg.mxr && pX)
    val permFault =
      (reqReg.exec && !pX) ||
        (reqReg.write && !pW) ||
        (!reqReg.exec && !reqReg.write && !loadOk)
    val adFault = !pA || (reqReg.write && !pD)
    val entryGlobal = gWalkGlobal || pG

    when(!pV) {
      respondFault(reqReg, FAULT_INVALID_PTE)
    }.elsewhen(pW && !pR) {
      respondFault(reqReg, FAULT_RESERVED)
    }.elsewhen(ppnOutOfRange) {
      respondFault(reqReg, FAULT_RESERVED)
    }.elsewhen(leaf) {
      when(misaligned) {
        respondFault(reqReg, FAULT_MISALIGNED)
      }.elsewhen(privFault) {
        respondFault(reqReg, FAULT_PRIVILEGE)
      }.elsewhen(permFault) {
        respondFault(reqReg, FAULT_PERMISSION)
      }.elsewhen(adFault) {
        respondFault(reqReg, FAULT_AD)
      }.otherwise {
        when(!applyFlush && reqEpoch === flushEpoch) {
          tlbValid(tlbFillIdx) := true.B
          tlbVpn(tlbFillIdx) := vpn
          tlbPpn(tlbFillIdx) := ppn
          tlbSize(tlbFillIdx) := level
          tlbAsid(tlbFillIdx) := reqAsid
          tlbVmid(tlbFillIdx) := reqReg.vmid
          if (c.textureMmu) {
            tlbRoot.get(tlbFillIdx) := reqReg.satp(27, 0)
          }
          tlbGlobal(tlbFillIdx) := entryGlobal
          tlbU(tlbFillIdx) := pU
          tlbR(tlbFillIdx) := pR
          tlbW(tlbFillIdx) := pW
          tlbX(tlbFillIdx) := pX
          tlbA(tlbFillIdx) := pA
          tlbD(tlbFillIdx) := pD
          tlbFillEngine(tlbFillIdx) := reqReg.engine
          tlbFillCtx(tlbFillIdx) := reqReg.context
          tlbRr := Mux(tlbFillIdx === (TLB_ENTRIES - 1).U, 0.U, tlbFillIdx + 1.U)
        }
        respondPaddr(reqReg, leafPaddr(ppn, reqReg.vaddr, level))
      }
    }.otherwise {
      when(level === 0.U) {
        respondFault(reqReg, FAULT_RESERVED)
      }.otherwise {
        gWalkGlobal := entryGlobal
        level := level - 1.U
        tableBase := Cat(ppn, 0.U(12.W))
        state := sWalk
      }
    }
  }

  // Response handshake and fault attribution.
  when(state === sResp && io.resp(activePort).ready) {
    when(respReg.fault) {
      faultCnt := faultCnt + 1.U
      portFault(activePort) := portFault(activePort) + 1.U
      lastValid := true.B
      lastCode := respReg.faultCode
      lastAddr := respReg.vaddr
      lastWrite := respReg.write
      lastExec := respReg.exec
      lastAsid := respReg.asid
      lastVmid := respReg.vmid
      lastEngine := respReg.engine
      lastContext := respReg.context
      when(respReg.engine === SharedMmuEngine.CP.U) {
        faultCpCnt := faultCpCnt + 1.U
      }.elsewhen(respReg.engine === SharedMmuEngine.Graphics.U) {
        faultGraphicsCnt := faultGraphicsCnt + 1.U
      }.elsewhen(respReg.engine === SharedMmuEngine.MCU.U) {
        faultMcuCnt := faultMcuCnt + 1.U
      }.elsewhen(respReg.exec) {
        faultCuFetchCnt := faultCuFetchCnt + 1.U
      }.otherwise {
        faultCuDataCnt := faultCuDataCnt + 1.U
      }
    }
    state := sIdle
  }

  // ----------------------------------------------------- shootdown handling
  // Drain: while a flush is pending, wait for the accepted request to finish
  // and its response to be consumed before applying the invalidation.
  when(pendAny && !applyFlush) {
    drainCnt := drainCnt + 1.U
  }
  when(applyFlush) {
    for (i <- 0 until TLB_ENTRIES) {
      when(killTlb(i)) { tlbValid(i) := false.B }
    }
    for (i <- 0 until PWC_ENTRIES) {
      when(killPwc(i)) { pwcValid(i) := false.B }
    }
    flushEpoch := flushEpoch + 1.U
    shootdownCnt := shootdownCnt + pendAll.asUInt + pendAsid.asUInt +
      pendVmid.asUInt + pendVa.asUInt
    when(pendAll) { flushAllCnt := flushAllCnt + 1.U }
    when(pendAsid) { flushAsidCnt := flushAsidCnt + 1.U }
    when(pendVmid) { flushVmidCnt := flushVmidCnt + 1.U }
    when(pendVa) { flushVaCnt := flushVaCnt + 1.U }
    invalidatedCnt := invalidatedCnt + invalNow
    val elapsed = drainCnt + 1.U
    drainCycleCnt := drainCycleCnt + elapsed
    when(elapsed > maxDrainCnt) { maxDrainCnt := elapsed }
    drainCnt := 0.U
    pendAll := false.B
    pendAsid := false.B
    pendVmid := false.B
    pendVa := false.B
  }
  // Latch new shootdown requests; a second distinct ASID/VMID/VA range while
  // one is already pending conservatively widens to a flush-all.
  when(io.flush) { pendAll := true.B }
  when(io.flushAsid) {
    when(pendAsid && pendAsidVal =/= io.flushAsidVal) { pendAll := true.B }
    pendAsid := true.B
    pendAsidVal := io.flushAsidVal
  }
  when(io.flushVmid) {
    when(pendVmid && pendVmidVal =/= io.flushVmidVal) { pendAll := true.B }
    pendVmid := true.B
    pendVmidVal := io.flushVmidVal
  }
  when(io.flushVa) {
    when(pendVa && (pendVaVal =/= io.flushVaVal ||
        pendVaPages =/= io.flushVaPages ||
        pendVaAsid =/= io.flushVaAsid ||
        pendVaVmid =/= io.flushVaVmid)) { pendAll := true.B }
    pendVa := true.B
    pendVaVal := io.flushVaVal
    pendVaPages := io.flushVaPages
    pendVaAsid := io.flushVaAsid
    pendVaVmid := io.flushVaVmid
  }
  // A flush-all makes any queued by-ASID/by-VMID/by-VA request redundant.
  when(pendAll) {
    pendAsid := false.B
    pendVmid := false.B
    pendVa := false.B
  }

  // ------------------------------------------------------------- outputs
  io.flushBusy := pendAny || flushIn || applyFlush
  io.flushDone := applyFlush
  io.appliedFlush := applyFlush && pendAll
  io.appliedFlushAsid := applyFlush && pendAsid
  io.appliedFlushAsidVal := pendAsidVal
  io.appliedFlushVmid := applyFlush && pendVmid
  io.appliedFlushVmidVal := pendVmidVal
  io.appliedFlushVa := applyFlush && pendVa
  io.appliedFlushVaVal := pendVaVal
  io.appliedFlushVaPages := pendVaPages
  io.appliedFlushVaAsid := pendVaAsid
  io.appliedFlushVaVmid := pendVaVmid

  io.stats.requests := reqCnt
  io.stats.tlbHits := hitCnt
  io.stats.tlbMisses := missCnt
  io.stats.walks := walkCnt
  io.stats.pwcHits := pwcHitCnt
  io.stats.walkLines := walkLineCnt
  io.stats.faults := faultCnt
  io.stats.shootdowns := shootdownCnt
  io.stats.flushAll := flushAllCnt
  io.stats.flushAsid := flushAsidCnt
  io.stats.flushVmid := flushVmidCnt
  io.stats.flushVa := flushVaCnt
  io.stats.invalidated := invalidatedCnt
  io.stats.drainCycles := drainCycleCnt
  io.stats.maxDrainCycles := maxDrainCnt
  io.stats.faultCP := faultCpCnt
  io.stats.faultCUData := faultCuDataCnt
  io.stats.faultCUFetch := faultCuFetchCnt
  io.stats.faultGraphics := faultGraphicsCnt
  io.stats.faultMCU := faultMcuCnt
  io.stats.lastFaultValid := lastValid
  io.stats.lastFaultCode := lastCode
  io.stats.lastFaultAddr := lastAddr
  io.stats.lastFaultWrite := lastWrite
  io.stats.lastFaultExec := lastExec
  io.stats.lastFaultAsid := lastAsid
  io.stats.lastFaultVmid := lastVmid
  io.stats.lastFaultEngine := lastEngine
  io.stats.lastFaultContext := lastContext

  for (i <- 0 until ports) {
    io.portStats(i).requests := portReq(i)
    io.portStats(i).tlbHits := portHit(i)
    io.portStats(i).tlbMisses := portMiss(i)
    io.portStats(i).walks := portWalk(i)
    io.portStats(i).pwcHits := portPwcHit(i)
    io.portStats(i).walkLines := portWalkLine(i)
    io.portStats(i).faults := portFault(i)
  }
}
