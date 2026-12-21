package aurora

import chisel3._
import chisel3.util._

/** Device IOMMU: per-PASID Sv39 translation for a device master (G4.5 first
  * increment).
  *
  * The GPU has two kinds of address spaces. The CUs translate their own
  * global loads/stores through a per-CU [[MMU]] (MMU v2), but the MCU
  * aperture, the CP and every other device engine still DMA with physical
  * addresses. This block starts closing that hole with the same page-table
  * format:
  *
  *  - A small **PASID table** in memory describes the page-table root of up
  *    to eight device address spaces. The table is one 64-byte line of eight
  *    8-byte entries (`word0[27:0] = root PPN`, `word0[31] = valid`); it is
  *    loaded into an 8-entry register file with an explicit
  *    `tableLoad` pulse, so a translation never pays a table fetch and the
  *    loader can use its own single-outstanding memory master.
  *  - A request carries a 40-bit IOVA, a write flag and a 3-bit PASID. When
  *    the block is enabled, the PASID selects the root PPN and the request is
  *    handed to an [[MMU]] instance driven with a synthetic Sv39 `satp`
  *    (`MODE=8`, `ASID=PASID`, `PPN=root`). Translation, TLB/page-walk
  *    caching, permission bits and the fault-and-software-managed A/D policy
  *    are therefore **exactly the CU MMU semantics**, not a second
  *    implementation.
  *  - Device requests are treated as supervisor accesses with
  *    `SUM=1`/`MXR=1`: both U and S leaves are usable, but R/W/X permissions
  *    and A/D are still enforced. This matches a device engine acting on
  *    behalf of a process (a device can read a user buffer, but a read-only
  *    mapping still rejects a write).
  *  - The first fault after a clear is latched with the detailed
  *    [[MMU]] code, the exact (word-aligned) IOVA, the PASID and the access
  *    type. Faults are contained: a faulting request completes with
  *    `fault=1`; it never hangs the device. A missing/not-yet-loaded PASID
  *    context faults with [[DeviceIommu.FAULT_PASID]].
  *  - `flush` invalidates every cached translation; `flushPasid` drops the
  *    non-global entries of one PASID (SFENCE.VMA-with-ASID semantics). The
  *    MMU's TLB *is* the device IOTLB (32 entries); the page-walk cache is
  *    keyed by `(PASID, PTE address)`, and a global (`G`) leaf matches every
  *    PASID exactly as in MMU v2.
  *  - Loading a new PASID table pulses a flush-all, so translations from the
  *    previous table cannot survive a reconfiguration.
  *
  * Bringing the MCU aperture under this block ([[GpuMcu]]) gives the firmware
  * a real IOVA→PA path, per-PASID isolation and precise faults. The module is
  * engine-agnostic: the CP can be attached later with its own PASID field.
  *
  * Explicit non-goals of this increment: two-stage (stage-1 + stage-2)
  * translation, ATS/device-TLB invalidation, PCIe/PASID capability discovery,
  * a shared SMMU for every GPU engine, and a memory-resident PASID-table walk
  * per request.
  */
object DeviceIommu {
  val PASID_BITS = 3
  val N_PASID = 1 << PASID_BITS
  /** Largest legal `tableSize` (the register is 4 bits wide). */
  val MAX_PASID = N_PASID

  val FAULT_NONE = MMU.FAULT_NONE
  /** PASID context is outside the table, invalid, or the table is not loaded. */
  val FAULT_PASID = 9
  /** Unsupported IOMMU_CTL/PASID control mode or reserved configuration bits.
    * Also used by hosts that select the opt-in shared mode in a build without
    * `mcuSharedMmu`. */
  val FAULT_UNSUPPORTED_MODE = 10
  /** The 40-bit aperture IOVA sum overflowed the bounded 40-bit width in the
    * opt-in shared path (unsupported wider aperture address). */
  val FAULT_APERTURE_WIDTH = 11
  /** IOMMU_STATUS capability bits (read-only). */
  val STATUS_SHARED_BUILT_BIT = 19
  val STATUS_SHARED_MODE_BIT = 20
}

/** One device translation request. `addr` is the exact (not line-aligned)
  * 40-bit IOVA; it is zero-extended into the MMU's 64-bit VA container, so a
  * 39-bit Sv39 IOVA is usable and an IOVA with bit 39 set faults as
  * non-canonical. */
class DevIommuReq extends Bundle {
  val addr = UInt(MMU.PA_BITS.W)
  val write = Bool()
  val pasid = UInt(DeviceIommu.PASID_BITS.W)
}

class DevIommuResp extends Bundle {
  val paddr = UInt(MMU.PA_BITS.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
}

/** Sticky first-fault record (valid until `faultClear`, independent of the
  * response channel). */
class DevIommuFault extends Bundle {
  val valid = Bool()
  val code = UInt(8.W)
  val addr = UInt(MMU.PA_BITS.W)
  val pasid = UInt(DeviceIommu.PASID_BITS.W)
  val write = Bool()
}

class DeviceIommu(c: AuroraConfig) extends Module {
  import DeviceIommu._
  import MMU._

  val io = IO(new Bundle {
    /** Device translation request/response (one outstanding). */
    val req = Flipped(Decoupled(new DevIommuReq))
    val resp = Decoupled(new DevIommuResp)
    /** Page-table line reads for the internal Sv39 walker. */
    val mem = new AuroraMemPort(c)
    /** PASID-table line read (one 64-byte line holds all eight entries). */
    val ptMem = new AuroraMemPort(c)

    /** Global enable. When low every request bypasses with `PA = IOVA[39:0]`
      * (the existing bring-up behaviour). */
    val enable = Input(Bool())
    /** Flush every cached translation of every PASID. */
    val flush = Input(Bool())
    /** Flush the non-global entries of [[flushPasidVal]]. */
    val flushPasid = Input(Bool())
    val flushPasidVal = Input(UInt(PASID_BITS.W))

    /** PASID table: 64-byte-aligned physical base, number of valid entries
      * and a one-cycle load pulse. `tableSize` is clamped to eight. */
    val tableBase = Input(UInt(PA_BITS.W))
    val tableSize = Input(UInt(4.W))
    val tableLoad = Input(Bool())
    val tableLoaded = Output(Bool())
    val tableBusy = Output(Bool())

    /** Sticky fault record and its clear. */
    val fault = Output(new DevIommuFault)
    val faultClear = Input(Bool())
    /** One-cycle acknowledge after a flush/flushPasid/table-load flush has
      * been applied to the internal TLB/PWC. Used by the opt-in remote
      * device-TLB invalidation protocol. */
    val flushAck = Output(Bool())

    /** G4.4.4b opt-in shared translation-service interface (only when
      * `c.mcuSharedMmu`). When `sharedMode` is set, translated requests use
      * the external [[SharedMmu]] service with engine=MCU, ASID=PASID,
      * explicit 8-bit `sharedVmid`, MCU `sharedContext`, and the synthetic
      * Sv39 root from the loaded PASID table. The legacy private [[MMU]]
      * remains available when `sharedMode` is clear. */
    val sharedReq =
      if (c.mcuSharedMmu) Some(Decoupled(new SharedMmuReq)) else None
    val sharedResp =
      if (c.mcuSharedMmu) Some(Flipped(Decoupled(new SharedMmuResp))) else None
    val sharedMode = if (c.mcuSharedMmu) Some(Input(Bool())) else None
    val sharedVmid = if (c.mcuSharedMmu) Some(Input(UInt(8.W))) else None
    val sharedContext = if (c.mcuSharedMmu) Some(Input(UInt(8.W))) else None
    /** The 40-bit aperture IOVA sum overflowed (shared mode faults code 11). */
    val apertureOverflow =
      if (c.mcuSharedMmu) Some(Input(Bool())) else None
    /** One-cycle pulse when a table load completes while shared mode is
      * selected; the top-level shared hierarchy must apply flush-all. */
    val sharedTableFlush =
      if (c.mcuSharedMmu) Some(Output(Bool())) else None
  })

  // ---------------------------------------------------------- PASID table
  val tabValid = RegInit(VecInit(Seq.fill(N_PASID)(false.B)))
  val tabRoot = RegInit(VecInit(Seq.fill(N_PASID)(0.U(PPN_BITS.W))))
  val loaded = RegInit(false.B)

  val lIdle :: lReq :: lWait :: Nil = Enum(3)
  val lState = RegInit(lIdle)

  io.ptMem.req.valid := lState === lReq
  io.ptMem.req.bits.write := false.B
  io.ptMem.req.bits.addr := Cat(io.tableBase(PA_BITS - 1, 6), 0.U(6.W))
  io.ptMem.req.bits.data := 0.U
  io.ptMem.req.bits.strb := 0.U
  io.ptMem.req.bits.id := 0.U
  io.ptMem.req.bits.atomic := false.B
  io.ptMem.req.bits.atomicOp := 0.U
  io.ptMem.req.bits.atomicSize := 0.U
  io.ptMem.req.bits.atomicData := 0.U
  io.ptMem.req.bits.atomicCmp := 0.U
  io.ptMem.req.bits.atomicSigned := false.B
  io.ptMem.req.bits.sectorMask := MemSector.full(c)
  io.ptMem.req.bits.cachePolicy := 0.U
  io.ptMem.resp.ready := lState === lWait

  val tableLoadStart = io.tableLoad && lState === lIdle
  val tableLoadDone = lState === lWait && io.ptMem.resp.valid
  // Flush acknowledgement: the MMU clears its TLB/PWC at the clock edge of a
  // flush/flushPasid/tableLoadDone cycle, so acknowledge one cycle later.
  val flushAckReg = RegInit(false.B)
  flushAckReg := io.flush || io.flushPasid || tableLoadDone
  io.flushAck := flushAckReg

  when(tableLoadStart) {
    loaded := false.B
    lState := lReq
  }
  when(lState === lReq && io.ptMem.req.fire) {
    lState := lWait
  }
  when(tableLoadDone) {
    // Each entry is two 32-bit words, immediately after the previous entry.
    for (i <- 0 until N_PASID) {
      val word = io.ptMem.resp.bits.data(64 * i + 31, 64 * i)
      tabValid(i) := word(31)
      tabRoot(i) := word(PPN_BITS - 1, 0)
    }
    loaded := true.B
    lState := lIdle
  }

  io.tableLoaded := loaded
  io.tableBusy := lState =/= lIdle

  // ------------------------------------------------------------- page walker
  val mmu = Module(new MMU(c))
  val reqPasid = io.req.bits.pasid
  val ctxValid = loaded && (reqPasid < io.tableSize) && tabValid(reqPasid)
  val isBypass = !io.enable
  val useShared = if (c.mcuSharedMmu) io.sharedMode.get else false.B
  val overflowFault =
    if (c.mcuSharedMmu) useShared && io.apertureOverflow.get else false.B
  val isImmFault = io.enable && (!ctxValid || overflowFault)
  val imm = isBypass || isImmFault
  val immFaultCode =
    Mux(useShared && overflowFault && ctxValid,
      FAULT_APERTURE_WIDTH.U, FAULT_PASID.U)

  // Immediate results (bypass or missing PASID context) still need a one-cycle
  // register so the response handshake stays a normal Decoupled transfer and
  // cannot collide with an in-flight MMU/shared walk.
  val immPendReg = RegInit(false.B)
  val immRespReg = RegInit(0.U.asTypeOf(new DevIommuResp))
  val immReqReg = RegInit(0.U.asTypeOf(new DevIommuReq))
  val mmuReqReg = RegInit(0.U.asTypeOf(new DevIommuReq))

  // A synthetic Sv39 satp: MODE=8, ASID=PASID ([59:44], upper bits zero),
  // root PPN in [27:0] and [43:28] zero. This is the only coupling between a
  // PASID and the MMU/shared service: the rest of the translation is the
  // shared MMU contract.
  val syntheticSatp =
    Cat(8.U(4.W), 0.U(13.W), reqPasid, 0.U(16.W), tabRoot(reqPasid))
  mmu.io.satp := syntheticSatp
  mmu.io.enable := io.enable
  mmu.io.flush := io.flush || tableLoadDone
  mmu.io.flushAsid := io.flushPasid && !io.flush
  mmu.io.flushAsidVal := Cat(0.U(6.W), io.flushPasidVal)
  mmu.io.sum := true.B
  mmu.io.mxr := true.B

  val backendReqValid = WireDefault(false.B)
  val backendReqReady = WireDefault(false.B)
  val backendRespValid = WireDefault(false.B)
  val backendRespPaddr = WireDefault(0.U(PA_BITS.W))
  val backendRespFault = WireDefault(false.B)
  val backendRespCode = WireDefault(0.U(8.W))
  val backendReqFire = WireDefault(false.B)
  val backendRespFire = WireDefault(false.B)

  val legacyReqValid = io.req.valid && !imm && !immPendReg && !useShared
  mmu.io.req.valid := legacyReqValid
  mmu.io.req.bits.vaddr := Cat(0.U(24.W), io.req.bits.addr)
  mmu.io.req.bits.write := io.req.bits.write
  mmu.io.req.bits.exec := false.B
  mmu.io.req.bits.user := false.B

  if (c.mcuSharedMmu) {
    val sreq = io.sharedReq.get
    val sresp = io.sharedResp.get
    sreq.valid := io.req.valid && !imm && !immPendReg && useShared
    sreq.bits.vaddr := Cat(0.U(24.W), io.req.bits.addr)
    sreq.bits.write := io.req.bits.write
    sreq.bits.exec := false.B
    sreq.bits.user := false.B
    sreq.bits.satp := syntheticSatp
    sreq.bits.enable := true.B
    sreq.bits.sum := true.B
    sreq.bits.mxr := true.B
    sreq.bits.vmid := io.sharedVmid.get
    sreq.bits.context := io.sharedContext.get
    sreq.bits.engine := SharedMmuEngine.MCU.U(2.W)
    sresp.ready := io.resp.ready && !immPendReg && useShared
    io.sharedTableFlush.get := tableLoadDone && useShared
    backendReqValid := Mux(useShared, sreq.valid, legacyReqValid)
    backendReqReady := Mux(useShared, sreq.ready, mmu.io.req.ready)
    backendRespValid := Mux(useShared, sresp.valid, mmu.io.resp.valid)
    backendRespPaddr :=
      Mux(useShared, sresp.bits.paddr, mmu.io.resp.bits.paddr)
    backendRespFault :=
      Mux(useShared, sresp.bits.fault, mmu.io.resp.bits.fault)
    backendRespCode :=
      Mux(useShared, sresp.bits.faultCode, mmu.io.resp.bits.faultCode)
    backendReqFire := Mux(useShared, sreq.fire, mmu.io.req.fire)
    backendRespFire := Mux(useShared, sresp.fire, mmu.io.resp.fire)
  } else {
    backendReqValid := legacyReqValid
    backendReqReady := mmu.io.req.ready
    backendRespValid := mmu.io.resp.valid
    backendRespPaddr := mmu.io.resp.bits.paddr
    backendRespFault := mmu.io.resp.bits.fault
    backendRespCode := mmu.io.resp.bits.faultCode
    backendReqFire := mmu.io.req.fire
    backendRespFire := mmu.io.resp.fire
  }

  io.req.ready := !immPendReg && Mux(imm, !immPendReg, backendReqReady)

  when(io.req.fire) {
    when(imm) {
      immPendReg := true.B
      immReqReg := io.req.bits
      immRespReg.paddr := Mux(isBypass, io.req.bits.addr, 0.U)
      immRespReg.fault := isImmFault
      immRespReg.faultCode := Mux(isImmFault, immFaultCode, MMU.FAULT_NONE.U)
    }
  }
  when(backendReqFire) { mmuReqReg := io.req.bits }

  io.resp.valid := immPendReg || backendRespValid
  io.resp.bits.paddr :=
    Mux(immPendReg, immRespReg.paddr, backendRespPaddr)
  io.resp.bits.fault :=
    Mux(immPendReg, immRespReg.fault, backendRespFault)
  io.resp.bits.faultCode :=
    Mux(immPendReg, immRespReg.faultCode, backendRespCode)
  mmu.io.resp.ready := io.resp.ready && !immPendReg && !useShared
  when(immPendReg && io.resp.fire) { immPendReg := false.B }

  // ---------------------------------------------------------- fault record
  val faultValid = RegInit(false.B)
  val faultCode = RegInit(0.U(8.W))
  val faultAddr = RegInit(0.U(PA_BITS.W))
  val faultPasid = RegInit(0.U(PASID_BITS.W))
  val faultWrite = RegInit(false.B)

  when(io.faultClear) { faultValid := false.B }
  when(backendRespFire && backendRespFault) {
    faultValid := true.B
    faultCode := backendRespCode
    faultAddr := mmuReqReg.addr
    faultPasid := mmuReqReg.pasid
    faultWrite := mmuReqReg.write
  }
  when(immPendReg && io.resp.fire && immRespReg.fault) {
    faultValid := true.B
    faultCode := immRespReg.faultCode
    faultAddr := immReqReg.addr
    faultPasid := immReqReg.pasid
    faultWrite := immReqReg.write
  }

  io.fault.valid := faultValid
  io.fault.code := faultCode
  io.fault.addr := faultAddr
  io.fault.pasid := faultPasid
  io.fault.write := faultWrite

  // ------------------------------------------------------------- walker port
  // Both sides are masters; connect field by field (bulk `<>` would fight
  // over the response-channel direction).
  io.mem.req.valid := mmu.io.mem.req.valid
  io.mem.req.bits := mmu.io.mem.req.bits
  mmu.io.mem.req.ready := io.mem.req.ready
  mmu.io.mem.resp.valid := io.mem.resp.valid
  mmu.io.mem.resp.bits := io.mem.resp.bits
  io.mem.resp.ready := mmu.io.mem.resp.ready
}
