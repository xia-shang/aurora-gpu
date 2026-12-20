package aurora

import chisel3._
import chisel3.util._

/** G4.2g.2 bounded compressed backing sidecar.
  *
  * Sits on the external 64-byte beat port behind the serial L2 (or its
  * bypass) and keeps a small fully-associative table of all-zero and
  * all-same-word lines. A full-line write to such a line is absorbed into
  * table metadata instead of reaching the backing store; a later read of the
  * line returns the reconstructed 64-byte beat without a backing read.
  *
  * Coherence is explicit and bounded: partial writes merge with the
  * reconstructed entry; an entry that is no longer compressible, an atomic,
  * eviction, drain, disabled-path drain or host-coherence request expands the
  * line to an ordinary full-line backing write before completion. The
  * backend ABI stays one 64-byte/512-bit beat, as does every other master's
  * port; unsupported combinations with sliced/pipelined/banked/QoS/sector-
  * fill/memory-controller profiles are rejected in AuroraConfig.
  */
class CompressedBackingStats extends Bundle {
  val entries = UInt(32.W)
  val occupancy = UInt(32.W)
  val peak = UInt(32.W)
  val compressedWrites = UInt(32.W)
  val avoidedWrites = UInt(32.W)
  val avoidedWriteBytes = UInt(32.W)
  val readHits = UInt(32.W)
  val avoidedReads = UInt(32.W)
  val avoidedReadBytes = UInt(32.W)
  val expansions = UInt(32.W)
  val evictions = UInt(32.W)
  val drainEntries = UInt(32.W)
  val backingReqs = UInt(32.W)
  val backingReads = UInt(32.W)
  val backingWrites = UInt(32.W)
  val backingReadBytes = UInt(32.W)
  val backingWriteBytes = UInt(32.W)
  val activeCycles = UInt(32.W)
  val busy = Bool()
  val draining = Bool()
}

class CompressedBackingIO(c: AuroraConfig) extends Bundle {
  val in = Flipped(new AuroraMemPort(c))
  val out = new AuroraMemPort(c)
  val enable = Input(Bool())
  val drainStart = Input(Bool())
  val drainBusy = Output(Bool())
  val drainDone = Output(Bool())
  val cohValid = Input(Bool())
  val cohAddr = Input(UInt(c.addrBits.W))
  val l2CohDone = Input(Bool())
  val cohDone = Output(Bool())
  val clearCounters = Input(Bool())
  val stats = Output(new CompressedBackingStats)
}

class CompressedBacking(c: AuroraConfig) extends Module {
  val io = IO(new CompressedBackingIO(c))
  val lineBytes = c.dataBits / 8
  require(lineBytes == 64, "CompressedBacking operates on the 64-byte beat ABI")
  val lineBits = c.dataBits
  val lineOffBits = log2Ceil(lineBytes)
  val words = lineBits / 32
  val entries = 8
  val idxBits = log2Ceil(entries)
  val tagBits = c.addrBits - lineOffBits

  def lineTagOf(a: UInt): UInt = a(c.addrBits - 1, lineOffBits)
  def lineBaseOfT(t: UInt): UInt = Cat(t, 0.U(lineOffBits.W))
  def fullSectorMask: UInt = MemSector.full(c)

  // -------------------------------------------------------------- table state
  val tValid = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val tAddr = RegInit(VecInit(Seq.fill(entries)(0.U(tagBits.W))))
  val tZero = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val tVal = RegInit(VecInit(Seq.fill(entries)(0.U(32.W))))
  val tAge = RegInit(VecInit(Seq.fill(entries)(0.U(8.W))))

  val anyValid = tValid.asUInt.orR
  val occupied = PopCount(tValid)
  val freeVec = VecInit(tValid.map(!_))
  val freeAny = freeVec.asUInt.orR
  val freeIdx = PriorityEncoder(freeVec).pad(idxBits)
  val maxAge = VecInit((0 until entries).map(i =>
    Mux(tValid(i), tAge(i), 0.U(8.W)))).reduce((a, b) => Mux(a >= b, a, b))
  val victimVec = VecInit((0 until entries).map(i =>
    tValid(i) && tAge(i) === maxAge))
  val victimIdx = PriorityEncoder(victimVec).pad(idxBits)

  def reconstruct(idx: UInt): UInt =
    Mux(tZero(idx), 0.U(lineBits.W), Fill(words, tVal(idx)))
  def classify(data: UInt): (Bool, Bool, UInt) = {
    val zero = data === 0.U(lineBits.W)
    val w0 = data(31, 0)
    val same = (1 until words)
      .map(i => data(32 * i + 31, 32 * i) === w0).reduce(_ && _)
    (zero, zero || same, w0)
  }
  def mergeLine(base: UInt, data: UInt, strb: UInt): UInt = {
    val mergedWords = Seq.tabulate(words) { w =>
      Cat(Seq.tabulate(4) { b =>
        val i = w * 4 + b
        Mux(strb(i), data(8 * i + 7, 8 * i), base(8 * i + 7, 8 * i))
      }.reverse)
    }
    Cat(mergedWords.reverse)
  }
  def expandReq(idx: UInt): AuroraMemReq = {
    val r = Wire(new AuroraMemReq(c))
    r := 0.U.asTypeOf(new AuroraMemReq(c))
    r.write := true.B
    r.addr := lineBaseOfT(tAddr(idx))
    r.data := reconstruct(idx)
    r.strb := Fill(lineBytes, 1.U(1.W))
    r.id := 0.U
    r.sectorMask := fullSectorMask
    r
  }
  def fullWriteReq(addr: UInt, data: UInt, id: UInt): AuroraMemReq = {
    val r = Wire(new AuroraMemReq(c))
    r := 0.U.asTypeOf(new AuroraMemReq(c))
    r.write := true.B
    r.addr := Cat(addr(c.addrBits - 1, lineOffBits), 0.U(lineOffBits.W))
    r.data := data
    r.strb := Fill(lineBytes, 1.U(1.W))
    r.id := id
    r.sectorMask := fullSectorMask
    r
  }
  def touch(idx: UInt): Unit = {
    for (i <- 0 until entries) {
      when(i.U === idx) {
        tAge(i) := 0.U
      }.elsewhen(tValid(i) && tAge(i) =/= 255.U) {
        tAge(i) := tAge(i) + 1.U
      }
    }
  }
  def storeEntry(idx: UInt, tag: UInt, zero: Bool, value: UInt): Unit = {
    tValid(idx) := true.B
    tAddr(idx) := tag
    tZero(idx) := zero
    tVal(idx) := value
    touch(idx)
  }

  // --------------------------------------------------------------- FSM state
  val sIdle :: sOutReq :: sOutWait :: sInResp :: Nil = Enum(4)
  val state = RegInit(sIdle)
  val outReqReg = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))
  val inRespReg = RegInit(0.U.asTypeOf(new AuroraMemResp(c)))
  val holdReq = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))
  val pendingAction = RegInit(0.U(3.W))
  val pendingIdx = RegInit(0.U(idxBits.W))
  val savedZero = RegInit(false.B)
  val savedVal = RegInit(0.U(32.W))
  val cohDoneReg = RegInit(false.B)
  val drainActive = RegInit(false.B)
  val drainDoneReg = RegInit(false.B)

  val paForward = 0.U(3.W)
  val paEvictAlloc = 1.U(3.W)
  val paExpandAtomic = 2.U(3.W)
  val paDrain = 3.U(3.W)
  val paCoh = 4.U(3.W)

  val inLineTag = lineTagOf(io.in.req.bits.addr)
  val hitVec = VecInit((0 until entries).map(i =>
    tValid(i) && tAddr(i) === inLineTag))
  val hit = hitVec.asUInt.orR
  val hitIdx = PriorityEncoder(hitVec).pad(idxBits)
  val cohTag = lineTagOf(io.cohAddr)
  val cohMatchVec = VecInit((0 until entries).map(i =>
    tValid(i) && tAddr(i) === cohTag))
  val cohMatch = cohMatchVec.asUInt.orR
  val cohIdx = PriorityEncoder(cohMatchVec).pad(idxBits)
  val cohWaiting = io.cohValid && io.l2CohDone && !cohDoneReg

  val inIsAtomic = io.in.req.bits.atomic
  val inIsWrite = io.in.req.bits.write && !io.in.req.bits.atomic
  val inStrb = io.in.req.bits.strb
  val inData = io.in.req.bits.data
  val inZero = inData === 0.U(lineBits.W)
  val inW0 = inData(31, 0)
  val inSame = (1 until words)
    .map(i => inData(32 * i + 31, 32 * i) === inW0).reduce(_ && _)
  val inCompressible = inStrb.andR && (inZero || inSame)
  val hitBase = reconstruct(hitIdx)
  val hitMerged = mergeLine(hitBase, inData, inStrb)
  val (hitMZero, hitMComp, hitMVal) = classify(hitMerged)

  val bypass = state === sIdle && !drainActive && !io.enable && !anyValid
  val acceptActive = state === sIdle && !drainActive && !cohWaiting &&
    (io.enable || !anyValid)

  // ------------------------------------------------------------ event wires
  val evCompWrite = WireDefault(false.B)
  val evAvoidWrite = WireDefault(false.B)
  val evAvoidWriteBytes = WireDefault(0.U(32.W))
  val evReadHit = WireDefault(false.B)
  val evAvoidRead = WireDefault(false.B)
  val evAvoidReadBytes = WireDefault(0.U(32.W))
  val evExpand = WireDefault(false.B)
  val evEvict = WireDefault(false.B)
  val evDrainEntry = WireDefault(false.B)
  val evBackReq = WireDefault(false.B)
  val evBackRead = WireDefault(false.B)
  val evBackWrite = WireDefault(false.B)
  val evBackReadBytes = WireDefault(0.U(32.W))
  val evBackWriteBytes = WireDefault(0.U(32.W))

  // --------------------------------------------------------------- IO wiring
  io.in.req.ready := false.B
  io.in.resp.valid := false.B
  io.in.resp.bits := 0.U.asTypeOf(new AuroraMemResp(c))
  io.out.req.valid := false.B
  io.out.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
  io.out.resp.ready := false.B
  when(bypass) {
    io.in.req.ready := io.out.req.ready
    io.out.req.valid := io.in.req.valid
    io.out.req.bits := io.in.req.bits
    io.out.resp.ready := io.in.resp.ready
    io.in.resp.valid := io.out.resp.valid
    io.in.resp.bits := io.out.resp.bits
  }.otherwise {
    when(state === sIdle) {
      io.in.req.ready := acceptActive
      when(drainActive) {
        when(anyValid) {
          io.in.req.ready := false.B
        }
      }.elsewhen(cohWaiting) {
        io.in.req.ready := false.B
      }
    }
    when(state === sOutReq) {
      io.out.req.valid := true.B
      io.out.req.bits := outReqReg
    }
    when(state === sOutWait) {
      io.out.resp.ready := true.B
    }
    when(state === sInResp) {
      io.in.resp.valid := true.B
      io.in.resp.bits := inRespReg
    }
  }
  io.drainBusy := drainActive
  io.drainDone := drainDoneReg
  io.cohDone := cohDoneReg

  // ------------------------------------------------------------- sequential
  when(!io.cohValid) { cohDoneReg := false.B }
  when(cohWaiting && !cohMatch && !drainActive && state === sIdle) {
    cohDoneReg := true.B
  }
  drainDoneReg := false.B
  when(io.drainStart) {
    drainActive := true.B
    drainDoneReg := false.B
  }

  switch(state) {
    is(sIdle) {
      when(!bypass) {
      when(drainActive) {
        when(anyValid) {
          outReqReg := expandReq(victimIdx)
          pendingIdx := victimIdx
          pendingAction := paDrain
          state := sOutReq
        }.otherwise {
          drainActive := false.B
          drainDoneReg := true.B
        }
      }.elsewhen(!io.enable && anyValid) {
        drainActive := true.B
      }.elsewhen(cohWaiting) {
        when(cohMatch) {
          outReqReg := expandReq(cohIdx)
          pendingIdx := cohIdx
          pendingAction := paCoh
          state := sOutReq
        }.otherwise {
          cohDoneReg := true.B
        }
      }.elsewhen(acceptActive && io.in.req.valid) {
        when(inIsAtomic) {
          when(hit) {
            holdReq := io.in.req.bits
            pendingIdx := hitIdx
            outReqReg := expandReq(hitIdx)
            pendingAction := paExpandAtomic
            state := sOutReq
            evExpand := true.B
          }.otherwise {
            outReqReg := io.in.req.bits
            pendingAction := paForward
            state := sOutReq
          }
        }.elsewhen(inIsWrite) {
          when(hit) {
            when(hitMComp) {
              storeEntry(hitIdx, tAddr(hitIdx), hitMZero, hitMVal)
              inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
              inRespReg.id := io.in.req.bits.id
              inRespReg.sectorMask := fullSectorMask
              state := sInResp
              evCompWrite := true.B
              evAvoidWrite := true.B
              evAvoidWriteBytes := PopCount(inStrb).pad(32)
            }.otherwise {
              // The merged line is no longer compressible: expand to the
              // backing store as a full line and drop the metadata entry.
              tValid(hitIdx) := false.B
              outReqReg := fullWriteReq(io.in.req.bits.addr, hitMerged,
                io.in.req.bits.id)
              pendingAction := paForward
              state := sOutReq
              evExpand := true.B
            }
          }.elsewhen(inCompressible) {
            when(freeAny) {
              storeEntry(freeIdx, inLineTag, inZero, inW0)
              inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
              inRespReg.id := io.in.req.bits.id
              inRespReg.sectorMask := fullSectorMask
              state := sInResp
              evCompWrite := true.B
              evAvoidWrite := true.B
              evAvoidWriteBytes := PopCount(inStrb).pad(32)
            }.otherwise {
              holdReq := io.in.req.bits
              savedZero := inZero
              savedVal := inW0
              pendingIdx := victimIdx
              outReqReg := expandReq(victimIdx)
              pendingAction := paEvictAlloc
              state := sOutReq
              evExpand := true.B
              evEvict := true.B
            }
          }.otherwise {
            outReqReg := io.in.req.bits
            pendingAction := paForward
            state := sOutReq
          }
        }.otherwise {
          // Read.
          when(hit) {
            inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
            inRespReg.data := hitBase
            inRespReg.id := io.in.req.bits.id
            inRespReg.sectorMask := fullSectorMask
            touch(hitIdx)
            state := sInResp
            evReadHit := true.B
            evAvoidRead := true.B
            evAvoidReadBytes := lineBytes.U(32.W)
          }.otherwise {
            outReqReg := io.in.req.bits
            pendingAction := paForward
            state := sOutReq
          }
        }
      }
      }
    }
    is(sOutReq) {
      when(io.out.req.ready) {
        state := sOutWait
        evBackReq := true.B
        when(outReqReg.write) {
          evBackWrite := true.B
          evBackWriteBytes := PopCount(outReqReg.strb).pad(32)
        }.otherwise {
          evBackRead := true.B
          evBackReadBytes := Mux(outReqReg.atomic,
            Mux(outReqReg.atomicSize === 3.U, 8.U(32.W), 4.U(32.W)),
            lineBytes.U(32.W))
        }
      }
    }
    is(sOutWait) {
      when(io.out.resp.valid) {
        switch(pendingAction) {
          is(paForward) {
            inRespReg := io.out.resp.bits
            state := sInResp
          }
          is(paEvictAlloc) {
            storeEntry(pendingIdx, lineTagOf(holdReq.addr), savedZero, savedVal)
            inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
            inRespReg.id := holdReq.id
            inRespReg.sectorMask := fullSectorMask
            state := sInResp
            evCompWrite := true.B
            evAvoidWrite := true.B
            evAvoidWriteBytes := PopCount(holdReq.strb).pad(32)
          }
          is(paExpandAtomic) {
            tValid(pendingIdx) := false.B
            outReqReg := holdReq
            pendingAction := paForward
            state := sOutReq
          }
          is(paDrain) {
            tValid(pendingIdx) := false.B
            evExpand := true.B
            evDrainEntry := true.B
            state := sIdle
          }
          is(paCoh) {
            tValid(pendingIdx) := false.B
            cohDoneReg := true.B
            evExpand := true.B
            evDrainEntry := true.B
            state := sIdle
          }
        }
      }
    }
    is(sInResp) {
      when(io.in.resp.ready) { state := sIdle }
    }
  }

  // --------------------------------------------------------------- counters
  val stPeak = RegInit(0.U(32.W))
  val stCompWrites = RegInit(0.U(32.W))
  val stAvoidWrites = RegInit(0.U(32.W))
  val stAvoidWriteBytes = RegInit(0.U(32.W))
  val stReadHits = RegInit(0.U(32.W))
  val stAvoidReads = RegInit(0.U(32.W))
  val stAvoidReadBytes = RegInit(0.U(32.W))
  val stExpansions = RegInit(0.U(32.W))
  val stEvictions = RegInit(0.U(32.W))
  val stDrainEntries = RegInit(0.U(32.W))
  val stBackReqs = RegInit(0.U(32.W))
  val stBackReads = RegInit(0.U(32.W))
  val stBackWrites = RegInit(0.U(32.W))
  val stBackReadBytes = RegInit(0.U(32.W))
  val stBackWriteBytes = RegInit(0.U(32.W))
  val stActiveCycles = RegInit(0.U(32.W))
  val stBusy = state =/= sIdle || drainActive
  when(io.clearCounters) {
    stPeak := 0.U
    stCompWrites := 0.U
    stAvoidWrites := 0.U
    stAvoidWriteBytes := 0.U
    stReadHits := 0.U
    stAvoidReads := 0.U
    stAvoidReadBytes := 0.U
    stExpansions := 0.U
    stEvictions := 0.U
    stDrainEntries := 0.U
    stBackReqs := 0.U
    stBackReads := 0.U
    stBackWrites := 0.U
    stBackReadBytes := 0.U
    stBackWriteBytes := 0.U
    stActiveCycles := 0.U
  }.otherwise {
    when(occupied > stPeak) { stPeak := occupied }
    when(evCompWrite) { stCompWrites := stCompWrites + 1.U }
    when(evAvoidWrite) { stAvoidWrites := stAvoidWrites + 1.U }
    stAvoidWriteBytes := stAvoidWriteBytes + evAvoidWriteBytes
    when(evReadHit) { stReadHits := stReadHits + 1.U }
    when(evAvoidRead) { stAvoidReads := stAvoidReads + 1.U }
    stAvoidReadBytes := stAvoidReadBytes + evAvoidReadBytes
    when(evExpand) { stExpansions := stExpansions + 1.U }
    when(evEvict) { stEvictions := stEvictions + 1.U }
    when(evDrainEntry) { stDrainEntries := stDrainEntries + 1.U }
    when(evBackReq) { stBackReqs := stBackReqs + 1.U }
    when(evBackRead) { stBackReads := stBackReads + 1.U }
    when(evBackWrite) { stBackWrites := stBackWrites + 1.U }
    stBackReadBytes := stBackReadBytes + evBackReadBytes
    stBackWriteBytes := stBackWriteBytes + evBackWriteBytes
    when(stBusy) { stActiveCycles := stActiveCycles + 1.U }
  }

  io.stats.entries := entries.U(32.W)
  io.stats.occupancy := occupied.pad(32)
  io.stats.peak := stPeak
  io.stats.compressedWrites := stCompWrites
  io.stats.avoidedWrites := stAvoidWrites
  io.stats.avoidedWriteBytes := stAvoidWriteBytes
  io.stats.readHits := stReadHits
  io.stats.avoidedReads := stAvoidReads
  io.stats.avoidedReadBytes := stAvoidReadBytes
  io.stats.expansions := stExpansions
  io.stats.evictions := stEvictions
  io.stats.drainEntries := stDrainEntries
  io.stats.backingReqs := stBackReqs
  io.stats.backingReads := stBackReads
  io.stats.backingWrites := stBackWrites
  io.stats.backingReadBytes := stBackReadBytes
  io.stats.backingWriteBytes := stBackWriteBytes
  io.stats.activeCycles := stActiveCycles
  io.stats.busy := stBusy
  io.stats.draining := drainActive
}
