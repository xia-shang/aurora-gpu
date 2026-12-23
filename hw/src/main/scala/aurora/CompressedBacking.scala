package aurora

import chisel3._
import chisel3.util._

/** G4.2g.2 / S5.5 bounded compressed backing sidecar.
  *
  * Sits on the external 64-byte beat port behind the serial L2 (or its
  * bypass) and keeps a small fully-associative table of compressed lines.
  * The base format is zero and all-same-word (class 0/1).  The opt-in S5.5
  * general format adds class 2 (alternating word pair: even words = v1, odd
  * words = v2), giving bounded 4:1 metadata compression for framebuffer-like
  * patterns.  A full-line write to an eligible line is absorbed into table
  * metadata instead of reaching the backing store; a later read of the line
  * returns the reconstructed 64-byte beat without a backing read.
  *
  * Coherence and fallback are explicit: partial writes merge with the
  * reconstructed entry; an entry that is no longer compressible, an atomic,
  * eviction, drain, disabled-path drain or host-coherence request expands the
  * line to an ordinary full-line backing write before completion.  Policy
  * sideband: no-allocate falls back to forwarding/expanding instead of
  * allocating a compressed entry; evict-first allocates with the oldest age.
  *
  * Metadata integrity: every entry carries a parity/checksum over tag, class
  * and values.  A corrupted entry (or reserved class 3) is never silently
  * reconstructed: the sidecar drops it, raises a sticky loud fault with count,
  * code and line address, and forwards the triggering request to the backing
  * store.  The backend ABI stays one 64-byte/512-bit beat.
  */
class CompressedBackingStats(c: AuroraConfig) extends Bundle {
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
  // S5.5 general compression / policy / metadata-fault evidence.
  val generalWrites = UInt(32.W)
  val generalReads = UInt(32.W)
  val policyFallbacks = UInt(32.W)
  val metaFaults = UInt(32.W)
  val metaFault = Bool()
  val metaFaultCode = UInt(8.W)
  val metaFaultAddr = UInt(c.addrBits.W)
  val corruptDrops = UInt(32.W)
}

private object CompressedBackingConst {
  val MetaFaultCorrupt = 1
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
  /** S5.5 general class-2 compression enable (runtime FABRIC_CTL bit1). */
  val generalEnable = Input(Bool())
  /** Global L2 policy encoding (0 default, 1 evict-first, 2 no-allocate). */
  val policy = Input(UInt(2.W))
  /** Inject a metadata parity fault at `metaInjectAddr` (or next store). */
  val metaInject = Input(Bool())
  val metaInjectAddr = Input(UInt(c.addrBits.W))
  val metaFaultClear = Input(Bool())
  val metaFault = Output(Bool())
  val metaFaults = Output(UInt(32.W))
  val metaFaultCode = Output(UInt(8.W))
  val metaFaultAddr = Output(UInt(c.addrBits.W))
  val stats = Output(new CompressedBackingStats(c))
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

  // Compression classes: 0 zero, 1 constant word, 2 alternating word pair,
  // 3 raw/uncompressed/invalid (never stored valid in the table).
  val clsZero = 0.U(2.W)
  val clsConst = 1.U(2.W)
  val clsAlt2 = 2.U(2.W)
  val clsRaw = 3.U(2.W)

  // -------------------------------------------------------------- table state
  val tValid = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val tAddr = RegInit(VecInit(Seq.fill(entries)(0.U(tagBits.W))))
  val tClass = RegInit(VecInit(Seq.fill(entries)(0.U(2.W))))
  val tVal1 = RegInit(VecInit(Seq.fill(entries)(0.U(32.W))))
  val tVal2 = RegInit(VecInit(Seq.fill(entries)(0.U(32.W))))
  val tParity = RegInit(VecInit(Seq.fill(entries)(0.U(32.W))))
  val tAge = RegInit(VecInit(Seq.fill(entries)(0.U(8.W))))
  val injectNext = RegInit(false.B)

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

  def metaParity(tag: UInt, cls: UInt, v1: UInt, v2: UInt): UInt = {
    val t32 = tag(31, 0)
    val hi = if (tagBits > 32) tag(tagBits - 1, 32).pad(32) else 0.U(32.W)
    val raw = t32 ^ (t32 >> 7) ^ (t32 << 11) ^ hi ^ Cat(0.U(30.W), cls) ^
      v1 ^ (v2 << 3) ^ (v2 >> 5) ^ "ha5a5a5a5".U(32.W)
    raw(31, 0)
  }
  def entryCorrupt(idx: UInt): Bool =
    tValid(idx) && (tClass(idx) === clsRaw ||
      tParity(idx) =/= metaParity(tAddr(idx), tClass(idx), tVal1(idx),
        tVal2(idx)))

  def reconstruct(idx: UInt): UInt = {
    val altWords = Seq.tabulate(words) { w =>
      if ((w & 1) == 0) tVal1(idx) else tVal2(idx)
    }
    Mux(tClass(idx) === clsZero, 0.U(lineBits.W),
      Mux(tClass(idx) === clsConst, Fill(words, tVal1(idx)),
        Cat(altWords.reverse)))
  }
  def classify(data: UInt): (UInt, UInt, UInt) = {
    val zero = data === 0.U(lineBits.W)
    val w0 = data(31, 0)
    val w1 = data(63, 32)
    val same = (1 until words)
      .map(i => data(32 * i + 31, 32 * i) === w0).reduce(_ && _)
    val altOk = (2 until words).map { i =>
      val expect = if ((i & 1) == 0) w0 else w1
      data(32 * i + 31, 32 * i) === expect
    }.reduce(_ && _) && (w0 =/= w1)
    val generalOk = io.generalEnable && altOk
    val cls = Mux(zero, clsZero,
      Mux(same, clsConst, Mux(generalOk, clsAlt2, clsRaw)))
    (cls, w0, w1)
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
  def storeEntry(idx: UInt, tag: UInt, cls: UInt, v1: UInt, v2: UInt,
                 evictFirst: Bool): Unit = {
    val p = metaParity(tag, cls, v1, v2)
    val corruptNow = injectNext || io.metaInject ||
      (io.metaInject && lineTagOf(io.metaInjectAddr) === tag)
    tValid(idx) := true.B
    tAddr(idx) := tag
    tClass(idx) := cls
    tVal1(idx) := v1
    tVal2(idx) := v2
    tParity(idx) := Mux(corruptNow, p ^ 1.U, p)
    touch(idx)
    when(evictFirst) { tAge(idx) := 255.U }
    when(corruptNow) { injectNext := false.B }
  }

  // Metadata fault evidence.
  val metaFaultReg = RegInit(false.B)
  val metaFaultCnt = RegInit(0.U(32.W))
  val metaFaultCode = RegInit(0.U(8.W))
  val metaFaultAddr = RegInit(0.U(c.addrBits.W))
  def raiseMetaFault(addr: UInt): Unit = {
    metaFaultReg := true.B
    metaFaultCnt := metaFaultCnt + 1.U
    metaFaultCode := CompressedBackingConst.MetaFaultCorrupt.U(8.W)
    metaFaultAddr := addr
  }

  // --------------------------------------------------------------- FSM state
  val sIdle :: sOutReq :: sOutWait :: sInResp :: Nil = Enum(4)
  val state = RegInit(sIdle)
  val outReqReg = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))
  val inRespReg = RegInit(0.U.asTypeOf(new AuroraMemResp(c)))
  val holdReq = RegInit(0.U.asTypeOf(new AuroraMemReq(c)))
  val pendingAction = RegInit(0.U(3.W))
  val pendingIdx = RegInit(0.U(idxBits.W))
  val savedClass = RegInit(0.U(2.W))
  val savedVal1 = RegInit(0.U(32.W))
  val savedVal2 = RegInit(0.U(32.W))
  val savedEvictFirst = RegInit(false.B)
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
  val hitMatch = hitVec.asUInt.orR
  val hitIdx = PriorityEncoder(hitVec).pad(idxBits)
  val hitCorrupt = hitMatch && entryCorrupt(hitIdx)
  val hit = hitMatch && !hitCorrupt
  val cohTag = lineTagOf(io.cohAddr)
  val cohMatchVec = VecInit((0 until entries).map(i =>
    tValid(i) && tAddr(i) === cohTag))
  val cohMatch = cohMatchVec.asUInt.orR
  val cohIdx = PriorityEncoder(cohMatchVec).pad(idxBits)
  val cohCorrupt = cohMatch && entryCorrupt(cohIdx)
  val cohWaiting = io.cohValid && io.l2CohDone && !cohDoneReg

  val inIsAtomic = io.in.req.bits.atomic
  val inIsWrite = io.in.req.bits.write && !io.in.req.bits.atomic
  val inStrb = io.in.req.bits.strb
  val inData = io.in.req.bits.data
  val (inClass, inV1, inV2) = classify(inData)
  val inCompressible = inStrb.andR && inClass =/= clsRaw

  // Effective policy normalization from global encoding (0 default,
  // 1 evict-first, 2 no-allocate) and sideband (0 inherit, 1 default,
  // 2 evict-first, 3 no-allocate; reserved 4..7 fall back to no-allocate).
  val sideRaw = io.in.req.bits.cachePolicy
  val effPolicy: UInt = Mux(sideRaw === 0.U || sideRaw >= 4.U, io.policy,
    Mux(sideRaw === 1.U, 0.U(2.W),
      Mux(sideRaw === 2.U, 1.U(2.W), 2.U(2.W))))
  val effNoAlloc = effPolicy === 2.U
  val effEvictFirst = effPolicy === 1.U

  val hitBase = reconstruct(hitIdx)
  val hitMerged = mergeLine(hitBase, inData, inStrb)
  val (hitMClass, hitMV1, hitMV2) = classify(hitMerged)
  val hitMComp = hitMClass =/= clsRaw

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
  val evGeneralWrite = WireDefault(false.B)
  val evGeneralRead = WireDefault(false.B)
  val evPolicyFallback = WireDefault(false.B)
  val evCorruptDrop = WireDefault(false.B)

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
        when(anyValid) { io.in.req.ready := false.B }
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
  io.metaFault := metaFaultReg
  io.metaFaults := metaFaultCnt
  io.metaFaultCode := metaFaultCode
  io.metaFaultAddr := metaFaultAddr

  // ------------------------------------------------------------- sequential
  when(!io.cohValid) { cohDoneReg := false.B }
  when(cohWaiting && !cohMatch && !drainActive && state === sIdle) {
    cohDoneReg := true.B
  }
  when(io.metaFaultClear) { metaFaultReg := false.B }
  when(io.metaInject) {
    // Corrupt a matching live entry directly; otherwise mark the next store.
    val injectMatch = VecInit((0 until entries).map(i =>
      tValid(i) && tAddr(i) === lineTagOf(io.metaInjectAddr))).asUInt.orR
    for (i <- 0 until entries) {
      when(tValid(i) && tAddr(i) === lineTagOf(io.metaInjectAddr)) {
        tParity(i) := tParity(i) ^ 1.U
      }
    }
    when(!injectMatch) { injectNext := true.B }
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
          when(entryCorrupt(victimIdx)) {
            raiseMetaFault(lineBaseOfT(tAddr(victimIdx)))
            tValid(victimIdx) := false.B
            evCorruptDrop := true.B
            evDrainEntry := true.B
          }.otherwise {
            outReqReg := expandReq(victimIdx)
            pendingIdx := victimIdx
            pendingAction := paDrain
            state := sOutReq
          }
        }.otherwise {
          drainActive := false.B
          drainDoneReg := true.B
        }
      }.elsewhen(!io.enable && anyValid) {
        drainActive := true.B
      }.elsewhen(cohWaiting) {
        when(cohMatch) {
          when(cohCorrupt) {
            raiseMetaFault(lineBaseOfT(tAddr(cohIdx)))
            tValid(cohIdx) := false.B
            evCorruptDrop := true.B
            evDrainEntry := true.B
            cohDoneReg := true.B
          }.otherwise {
            outReqReg := expandReq(cohIdx)
            pendingIdx := cohIdx
            pendingAction := paCoh
            state := sOutReq
          }
        }.otherwise {
          cohDoneReg := true.B
        }
      }.elsewhen(acceptActive && io.in.req.valid) {
        when(hitCorrupt) {
          // Corrupt metadata is a loud fault and never silently decoded.
          raiseMetaFault(lineBaseOfT(tAddr(hitIdx)))
          tValid(hitIdx) := false.B
          evCorruptDrop := true.B
          outReqReg := io.in.req.bits
          pendingAction := paForward
          state := sOutReq
        }.elsewhen(inIsAtomic) {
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
            when(effNoAlloc) {
              // No-allocate write hit: fall back to a full backing write.
              tValid(hitIdx) := false.B
              outReqReg := fullWriteReq(io.in.req.bits.addr,
                mergeLine(hitBase, inData, inStrb), io.in.req.bits.id)
              pendingAction := paForward
              state := sOutReq
              evExpand := true.B
              evPolicyFallback := true.B
            }.elsewhen(hitMComp) {
              storeEntry(hitIdx, tAddr(hitIdx), hitMClass, hitMV1, hitMV2,
                effEvictFirst)
              inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
              inRespReg.id := io.in.req.bits.id
              inRespReg.sectorMask := fullSectorMask
              state := sInResp
              evCompWrite := true.B
              evAvoidWrite := true.B
              evAvoidWriteBytes := PopCount(inStrb).pad(32)
              when(hitMClass === clsAlt2) { evGeneralWrite := true.B }
            }.otherwise {
              tValid(hitIdx) := false.B
              outReqReg := fullWriteReq(io.in.req.bits.addr, hitMerged,
                io.in.req.bits.id)
              pendingAction := paForward
              state := sOutReq
              evExpand := true.B
            }
          }.elsewhen(inCompressible && !effNoAlloc) {
            when(freeAny) {
              storeEntry(freeIdx, inLineTag, inClass, inV1, inV2,
                effEvictFirst)
              inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
              inRespReg.id := io.in.req.bits.id
              inRespReg.sectorMask := fullSectorMask
              state := sInResp
              evCompWrite := true.B
              evAvoidWrite := true.B
              evAvoidWriteBytes := PopCount(inStrb).pad(32)
              when(inClass === clsAlt2) { evGeneralWrite := true.B }
            }.elsewhen(entryCorrupt(victimIdx)) {
              raiseMetaFault(lineBaseOfT(tAddr(victimIdx)))
              evCorruptDrop := true.B
              storeEntry(victimIdx, inLineTag, inClass, inV1, inV2,
                effEvictFirst)
              inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
              inRespReg.id := io.in.req.bits.id
              inRespReg.sectorMask := fullSectorMask
              state := sInResp
              evEvict := true.B
              evCompWrite := true.B
              evAvoidWrite := true.B
              evAvoidWriteBytes := PopCount(inStrb).pad(32)
              when(inClass === clsAlt2) { evGeneralWrite := true.B }
            }.otherwise {
              holdReq := io.in.req.bits
              savedClass := inClass
              savedVal1 := inV1
              savedVal2 := inV2
              savedEvictFirst := effEvictFirst
              pendingIdx := victimIdx
              outReqReg := expandReq(victimIdx)
              pendingAction := paEvictAlloc
              state := sOutReq
              evExpand := true.B
              evEvict := true.B
            }
          }.otherwise {
            when(effNoAlloc && inCompressible) { evPolicyFallback := true.B }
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
            when(tClass(hitIdx) === clsAlt2) { evGeneralRead := true.B }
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
            storeEntry(pendingIdx, lineTagOf(holdReq.addr), savedClass,
              savedVal1, savedVal2, savedEvictFirst)
            inRespReg := 0.U.asTypeOf(new AuroraMemResp(c))
            inRespReg.id := holdReq.id
            inRespReg.sectorMask := fullSectorMask
            state := sInResp
            evCompWrite := true.B
            evAvoidWrite := true.B
            evAvoidWriteBytes := PopCount(holdReq.strb).pad(32)
            when(savedClass === clsAlt2) { evGeneralWrite := true.B }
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
  val stGeneralWrites = RegInit(0.U(32.W))
  val stGeneralReads = RegInit(0.U(32.W))
  val stPolicyFallbacks = RegInit(0.U(32.W))
  val stCorruptDrops = RegInit(0.U(32.W))
  val stBusy = state =/= sIdle || drainActive
  when(io.clearCounters) {
    stPeak := 0.U; stCompWrites := 0.U; stAvoidWrites := 0.U
    stAvoidWriteBytes := 0.U; stReadHits := 0.U; stAvoidReads := 0.U
    stAvoidReadBytes := 0.U; stExpansions := 0.U; stEvictions := 0.U
    stDrainEntries := 0.U; stBackReqs := 0.U; stBackReads := 0.U
    stBackWrites := 0.U; stBackReadBytes := 0.U; stBackWriteBytes := 0.U
    stActiveCycles := 0.U; stGeneralWrites := 0.U; stGeneralReads := 0.U
    stPolicyFallbacks := 0.U; stCorruptDrops := 0.U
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
    when(evGeneralWrite) { stGeneralWrites := stGeneralWrites + 1.U }
    when(evGeneralRead) { stGeneralReads := stGeneralReads + 1.U }
    when(evPolicyFallback) { stPolicyFallbacks := stPolicyFallbacks + 1.U }
    when(evCorruptDrop) { stCorruptDrops := stCorruptDrops + 1.U }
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
  io.stats.generalWrites := stGeneralWrites
  io.stats.generalReads := stGeneralReads
  io.stats.policyFallbacks := stPolicyFallbacks
  io.stats.metaFaults := metaFaultCnt
  io.stats.metaFault := metaFaultReg
  io.stats.metaFaultCode := metaFaultCode
  io.stats.metaFaultAddr := metaFaultAddr
  io.stats.corruptDrops := stCorruptDrops
}
