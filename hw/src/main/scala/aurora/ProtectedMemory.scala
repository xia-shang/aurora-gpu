package aurora

import chisel3._
import chisel3.util._

/** Hardware protected-device-memory marking and access filter.
  *
  * The engine sits in series between the global memory arbiter and the L2 /
  * external memory path and enforces the bounded Vulkan 1.1 protected-memory
  * access contract at the device memory fabric boundary:
  *
  *   - up to 64 configured protected address ranges (64-byte line granular);
  *   - an unprotected request (any read, write or atomic) whose line address
  *     falls inside a protected range is blocked and answered with a zeroed
  *     response, and counts as a fault;
  *   - a protected request that writes (or performs an atomic RMW) outside
  *     every protected range is blocked and answered with a zeroed response,
  *     and counts as a fault;
  *   - protected reads of unprotected memory remain allowed.
  *
  * Default reset state is disabled (`CTL.bit0 = 0`): the memory path is a
  * combinational pass-through and the checked-in default cycle contracts are
  * unchanged.  When enabled the filter serializes one request at a time so a
  * blocked request's synthesized zero response cannot reorder against a
  * downstream response.  The window lives at `0x2f00..0x2f3f` (16 32-bit
  * registers), disjoint from every other host MMIO window:
  *
  *   0x2f00 CAP            RO [7:0] version 1, [15:8] ranges 64, [31:16] "PM"
  *   0x2f04 CTL            RW bit0 enable, bit1 force protected, bit2 use CP
  *                            context mask, bit3 W1P clear faults/last fault
  *   0x2f08 STATUS         RO [0] enable, [1] force, [2] ctx mode,
  *                            [3] fault latched, [15:8] valid range count
  *   0x2f0c FAULTS         RO cumulative config + access violations
  *   0x2f10 LAST_FAULT     RO [7:0] code (1=unprotected->protected,
  *                            2=protected write->unprotected,
  *                            3=config), [15:8] source/master/range sel,
  *                            bit16 write, [23:17] detail (range index or
  *                            config reason 1..6)
  *   0x2f14 FAULT_ADDR_LO  RO faulting line address [31:0]
  *   0x2f18 FAULT_ADDR_HI  RO faulting line address [63:32]
  *   0x2f1c FAULT_DATA     RO raw config write data (0 for access faults)
  *   0x2f20 RANGE_SEL      RW selected range 0..63
  *   0x2f24 RANGE_BASE_LO  RW selected range base [31:0] (staged)
  *   0x2f28 RANGE_BASE_HI  RW selected range base [63:32] (staged)
  *   0x2f2c RANGE_SIZE     RW selected range byte size (staged)
  *   0x2f30 RANGE_CMD      W bit0 commit, bit1 clear (read 0)
  *   0x2f34 RANGE_STATE    RO selected range valid bit
  *   0x2f38 CTX_PROT_MASK  RW CP context index -> protected request mask
  *   0x2f3c reserved       RO 0, writes ignored
  *
  * Range configuration is validated at commit: base must be 64-byte aligned
  * and < 2^addrBits, size non-zero, 64-byte aligned and contained in the
  * physical address space, and ranges must not overlap.  Invalid writes latch
  * a config fault (code 3) with the raw write data in FAULT_DATA and leave the
  * active table unchanged.
  */
class ProtectedMemory(c: AuroraConfig) extends Module {
  require(c.addrBits >= 32 && c.addrBits <= 40,
    "ProtectedMemory supports 32..40-bit physical addresses")
  require(c.dataBits == 512, "ProtectedMemory expects 64-byte memory lines")

  val NumRanges = 64
  val SelBits = 6
  val AddrLimit: BigInt = BigInt(1) << c.addrBits
  val CapValue: BigInt = 0x504d4001L // "PM", 64 ranges, version 1

  val io = IO(new Bundle {
    /** Host CSR slave (top gates hostWr to this window). */
    val hostWr = Input(Bool())
    val hostAddr = Input(UInt(16.W))
    val hostWdata = Input(UInt(32.W))
    val hostRdata = Output(UInt(32.W))
    /** Upstream memory master (the global arbiter output). */
    val up = Flipped(new AuroraMemPort(c))
    /** Downstream memory port (the L2 / external memory path). */
    val down = new AuroraMemPort(c)
    /** Arbiter-selected master index for fault attribution. */
    val reqOwner = Input(UInt(8.W))
    /** Active CP ring context (used by CTL.bit2 context protection mode). */
    val ctxId = Input(UInt(8.W))
  })

  // ------------------------------------------------------------- control state
  val ctlEnable = RegInit(false.B)
  val ctlForce = RegInit(false.B)
  val ctlCtxMode = RegInit(false.B)
  val faults = RegInit(0.U(32.W))
  val faultLatched = RegInit(false.B)
  val lastFault = RegInit(0.U(32.W))
  val faultAddrLo = RegInit(0.U(32.W))
  val faultAddrHi = RegInit(0.U(32.W))
  val faultData = RegInit(0.U(32.W))
  val ctxProtMask = RegInit(0.U(32.W))

  // ------------------------------------------------------------ range table
  val rangeSel = RegInit(0.U(SelBits.W))
  val stageBase = RegInit(0.U(64.W))
  val stageSize = RegInit(0.U(32.W))
  val rangeBase = RegInit(VecInit(Seq.fill(NumRanges)(0.U(64.W))))
  val rangeSize = RegInit(VecInit(Seq.fill(NumRanges)(0.U(32.W))))
  val rangeValid = RegInit(VecInit(Seq.fill(NumRanges)(false.B)))

  val word = io.hostAddr(5, 2)
  val wdata = io.hostWdata

  def latchFault(code: UInt, source: UInt, wr: Bool, detail: UInt,
                 addr: UInt, data: UInt): Unit = {
    faults := faults + 1.U
    faultLatched := true.B
    lastFault := Cat(0.U(8.W), detail.pad(7), wr, source.pad(8),
                     code.pad(8))
    faultAddrLo := addr.pad(64)(31, 0)
    faultAddrHi := addr.pad(64)(63, 32)
    faultData := data.pad(32)
  }

  // Commit validation for the selected range entry.
  val limit65 = AddrLimit.U(65.W)
  val sum65 = stageBase +& stageSize.pad(64)
  val baseBad = stageBase(5, 0) =/= 0.U ||
    stageBase >= AddrLimit.U(64.W)
  val sizeBad = stageSize === 0.U || stageSize(5, 0) =/= 0.U
  val overflowBad = sum65 > limit65
  val overlapVec = VecInit(Seq.tabulate(NumRanges) { j =>
    val otherEnd = rangeBase(j) +& rangeSize(j).pad(64)
    rangeValid(j) &&
      (j.U(SelBits.W) =/= rangeSel) &&
      (stageBase.pad(65) < otherEnd) &&
      (rangeBase(j).pad(65) < sum65)
  })
  val overlapBad = overlapVec.asUInt.orR

  // --------------------------------------------------------- host register IO
  when(io.hostWr) {
    switch(word) {
      is(1.U) { // CTL
        when(wdata(31, 4) =/= 0.U) {
          latchFault(3.U, 0.U, false.B, 2.U, 0.U(64.W), wdata)
        }.otherwise {
          ctlEnable := wdata(0)
          ctlForce := wdata(1)
          ctlCtxMode := wdata(2)
          when(wdata(3)) {
            faults := 0.U
            faultLatched := false.B
            lastFault := 0.U
            faultAddrLo := 0.U
            faultAddrHi := 0.U
            faultData := 0.U
          }
        }
      }
      is(8.U) { // RANGE_SEL
        when(wdata >= NumRanges.U) {
          latchFault(3.U, 0.U, false.B, 1.U, 0.U(64.W), wdata)
        }.otherwise {
          rangeSel := wdata(SelBits - 1, 0)
          stageBase := rangeBase(wdata(SelBits - 1, 0))
          stageSize := rangeSize(wdata(SelBits - 1, 0))
        }
      }
      is(9.U) { // RANGE_BASE_LO
        stageBase := Cat(stageBase(63, 32), wdata)
      }
      is(10.U) { // RANGE_BASE_HI
        stageBase := Cat(wdata, stageBase(31, 0))
      }
      is(11.U) { // RANGE_SIZE
        stageSize := wdata
      }
      is(12.U) { // RANGE_CMD
        when(wdata(31, 2) =/= 0.U || (wdata(0) && wdata(1))) {
          latchFault(3.U, rangeSel, false.B, 6.U, 0.U(64.W), wdata)
        }.otherwise {
          when(wdata(1)) {
            rangeValid(rangeSel) := false.B
            rangeBase(rangeSel) := 0.U
            rangeSize(rangeSel) := 0.U
            stageBase := 0.U
            stageSize := 0.U
          }.elsewhen(wdata(0)) {
            when(baseBad) {
              latchFault(3.U, rangeSel, false.B, 3.U, 0.U(64.W), wdata)
              stageBase := rangeBase(rangeSel)
              stageSize := rangeSize(rangeSel)
            }.elsewhen(sizeBad || overflowBad) {
              latchFault(3.U, rangeSel, false.B, 4.U, 0.U(64.W), wdata)
              stageBase := rangeBase(rangeSel)
              stageSize := rangeSize(rangeSel)
            }.elsewhen(overlapBad) {
              latchFault(3.U, rangeSel, false.B, 5.U, 0.U(64.W), wdata)
              stageBase := rangeBase(rangeSel)
              stageSize := rangeSize(rangeSel)
            }.otherwise {
              rangeBase(rangeSel) := stageBase
              rangeSize(rangeSel) := stageSize
              rangeValid(rangeSel) := true.B
            }
          }
        }
      }
      is(14.U) { // CTX_PROT_MASK
        ctxProtMask := wdata
      }
    }
  }

  val validBits = rangeValid.asUInt
  val validCount = PopCount(validBits)
  val rdata = WireDefault(0.U(32.W))
  switch(word) {
    is(0.U) { rdata := CapValue.U(32.W) }
    is(1.U) {
      rdata := Cat(0.U(28.W), ctlCtxMode, ctlForce, ctlEnable)
    }
    is(2.U) {
      rdata := Cat(0.U(16.W), validCount.pad(8), 0.U(4.W), faultLatched,
                   ctlCtxMode, ctlForce, ctlEnable)
    }
    is(3.U) { rdata := faults }
    is(4.U) { rdata := lastFault }
    is(5.U) { rdata := faultAddrLo }
    is(6.U) { rdata := faultAddrHi }
    is(7.U) { rdata := faultData }
    is(8.U) { rdata := rangeSel.pad(32) }
    is(9.U) { rdata := stageBase(31, 0) }
    is(10.U) { rdata := stageBase(63, 32) }
    is(11.U) { rdata := stageSize }
    is(12.U) { rdata := 0.U }
    is(13.U) { rdata := Cat(0.U(31.W), rangeValid(rangeSel)) }
    is(14.U) { rdata := ctxProtMask }
  }
  io.hostRdata := rdata

  // ------------------------------------------------------- access checking
  val req = io.up.req
  val reqAddr = req.bits.addr
  val reqAddr64 = reqAddr.pad(64)
  val reqWrite = req.bits.write || req.bits.atomic

  val hitVec = VecInit(Seq.tabulate(NumRanges) { i =>
    val otherEnd = rangeBase(i) +& rangeSize(i).pad(64)
    rangeValid(i) &&
      reqAddr64 >= rangeBase(i) &&
      reqAddr64 < otherEnd(63, 0)
  })
  val inProtected = hitVec.asUInt.orR
  val hitIdx = PriorityEncoder(hitVec.asUInt)

  val ctxBit = Mux(io.ctxId(7, 5) === 0.U,
                   ctxProtMask(io.ctxId(4, 0)), false.B)
  val protectedMaster = ctlForce || (ctlCtxMode && ctxBit)

  val unprotectedToProtected = ctlEnable && inProtected && !protectedMaster
  val protectedWriteUnprotected =
    ctlEnable && !inProtected && protectedMaster && reqWrite
  val accessViolation = unprotectedToProtected || protectedWriteUnprotected
  val violationCode = Mux(unprotectedToProtected, 1.U, 2.U)
  val violationDetail = Mux(unprotectedToProtected, hitIdx.pad(7), 0.U(7.W))

  // --------------------------------------------------- serialized memory path
  val busy = RegInit(false.B)
  val synth = RegInit(false.B)
  val synthId = RegInit(0.U(4.W))

  // Defaults: disabled = combinational pass-through; enabled branches override.
  io.down.req.valid := io.up.req.valid
  io.down.req.bits := io.up.req.bits
  io.up.req.ready := io.down.req.ready
  io.down.resp.ready := io.up.resp.ready
  io.up.resp.valid := io.down.resp.valid
  io.up.resp.bits := io.down.resp.bits

  when(!ctlEnable) {
    busy := false.B
    synth := false.B
  }.otherwise {
    // Serialized, one-outstanding filtered path.
    io.down.req.valid := false.B
    io.down.req.bits := io.up.req.bits
    io.up.req.ready := false.B
    io.down.resp.ready := false.B
    io.up.resp.valid := false.B
    io.up.resp.bits.data := 0.U
    io.up.resp.bits.id := synthId
    io.up.resp.bits.sectorMask := MemSector.full(c)

    when(!busy) {
      when(io.up.req.valid) {
        when(accessViolation) {
          io.up.req.ready := true.B
          synthId := io.up.req.bits.id
          busy := true.B
          synth := true.B
          latchFault(violationCode, io.reqOwner, reqWrite,
                     violationDetail, reqAddr64, 0.U(32.W))
        }.otherwise {
          io.down.req.valid := true.B
          io.up.req.ready := io.down.req.ready
          when(io.down.req.ready) {
            busy := true.B
            synth := false.B
          }
        }
      }
    }.otherwise {
      when(synth) {
        io.up.resp.valid := true.B
        io.up.resp.bits.data := 0.U
        io.up.resp.bits.id := synthId
        io.up.resp.bits.sectorMask := MemSector.full(c)
        when(io.up.resp.ready) {
          busy := false.B
          synth := false.B
        }
      }.otherwise {
        io.up.resp.valid := io.down.resp.valid
        io.up.resp.bits := io.down.resp.bits
        io.down.resp.ready := io.up.resp.ready
        when(io.down.resp.valid && io.up.resp.ready) {
          busy := false.B
        }
      }
    }
  }
}
