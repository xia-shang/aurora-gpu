package aurora

import chisel3._
import chisel3.util._

/** One tagged request to the shared read-only L1T texture cache.
  *
  * `tag` is an explicit requester transaction tag echoed in the matching
  * response; `addr` is the physical byte address of the 64-byte line lookup.
  */
class SharedTexReq(c: AuroraConfig) extends Bundle {
  val addr = UInt(c.addrBits.W)
  val tag = UInt(8.W)
}

/** Tagged response from the shared L1T texture cache.
  *
  * `line` is the whole 64-byte line, `tag` echoes the requester's transaction
  * tag and `src` names the requester port that originated the lookup.  The
  * explicit tags let a multi-TMU/shared service route in-order responses and
  * let verification correlate each response with its request.
  */
class SharedTexResp(c: AuroraConfig) extends Bundle {
  val line = UInt(c.dataBits.W)
  val tag = UInt(8.W)
  val src = UInt(4.W)
}

/** Free-running counters for one shared L1T requester port. */
class SharedTexPortStats extends Bundle {
  val reqs = UInt(32.W)
  val hits = UInt(32.W)
  val misses = UInt(32.W)
  val merges = UInt(32.W)
}

/** Free-running aggregate shared L1T evidence (cleared by `perfClear`). */
class SharedTexStats extends Bundle {
  val reqs = UInt(32.W)
  val hits = UInt(32.W)
  val misses = UInt(32.W)
  val merges = UInt(32.W)
  val mshrFullCycles = UInt(32.W)
  val fills = UInt(32.W)
  val evictions = UInt(32.W)
  val memReqs = UInt(32.W)
  val memBytes = UInt(32.W)
  val invalidations = UInt(32.W)
  val lineInvalidations = UInt(32.W)
  val hostInvalidations = UInt(32.W)
  val writeInvalidations = UInt(32.W)
  val invalidatedLines = UInt(32.W)
  val hitUnderMiss = UInt(32.W)
  val arbStallCycles = UInt(32.W)
  val respStallCycles = UInt(32.W)
}

/** Shared read-only L1T texture cache service (G6.6q, opt-in).
  *
  * One bounded set-associative cache and MSHR pool is shared by all requester
  * ports (the CU TMUs).  Requests on each port are tagged (`tag`) and accepted
  * in round-robin order once the target port has response-queue space and the
  * lookup can either hit, merge into an in-flight MSHR for the same 64-byte
  * line, or allocate a free MSHR.  Hits, same-line merges and hit-under-miss
  * are shared across ports; a fill delivers one tagged response per pending
  * lookup through per-port response FIFOs, with backpressure counted instead
  * of dropping requests.
  *
  * Capacity, associativity and MSHR count are bounded by
  * `AuroraConfig.sharedL1tBytes/sharedL1tWays/sharedL1tMshrEntries`.  The line
  * is 64 bytes to match the existing texture unit and L1/L2 512-bit transfer
  * ABI.  Tag = physical line address above the set index, so mip levels,
  * layers and image formats are naturally distinguished by their computed
  * addresses.
  *
  * Coherence: a global invalidate (`io.invalidate`) drops all resident lines
  * and MSHRs; a line invalidate (`io.invalidateAddrValid`) drops the matching
  * resident line and poisons a matching in-flight fill so stale data cannot be
  * installed after a host or device write.  `io.invalidateAddrKind` selects
  * the host (1) or device-write (2) evidence counter.  In-flight fills that
  * were already accepted complete their original tagged responses (bounded
  * pre-invalidate semantics matching the per-CU cache contract), but never
  * re-install a stale line.
  */
class SharedTextureCache(c: AuroraConfig, ports: Int) extends Module {
  require(ports >= 1 && ports <= 16, "SharedTextureCache supports 1..16 requesters")
  require(c.sharedL1t, "SharedTextureCache requires AuroraConfig.sharedL1t = true")

  val lineBytes = 64
  val words = lineBytes / 4
  val offBits = 6
  val ways = c.sharedL1tWays
  val sets = c.sharedL1tBytes / (lineBytes * ways)
  val lines = sets * ways
  val mshrN = c.sharedL1tMshrEntries
  require(ways == 1 || ways == 2 || ways == 4, "sharedL1tWays must be 1, 2 or 4")
  require((sets & (sets - 1)) == 0 && sets >= 1, "shared L1T sets must be a power of two")
  require((lines & (lines - 1)) == 0, "shared L1T line count must be a power of two")
  require(c.dataBits == lineBytes * 8, "shared L1T expects 64-byte (512-bit) lines")

  val idxBits = math.max(1, log2Ceil(sets))
  val wayBits = math.max(1, log2Ceil(ways))
  val lineBits = log2Ceil(lines)
  val tagBits = c.addrBits - offBits - idxBits
  val portBits = math.max(1, log2Ceil(ports))
  val mshrBits = math.max(1, log2Ceil(mshrN))
  val ageBits = math.max(1, log2Ceil(ways))

  val fifoDepth = 8
  val fifoBits = log2Ceil(fifoDepth)
  val pendingDepth = 16
  val pendingIdxBits = log2Ceil(pendingDepth)
  val pendingCountBits = log2Ceil(pendingDepth + 1)

  def lineIdx(set: UInt, way: UInt): UInt =
    if (ways == 1) set else Cat(set, way)
  def setOf(addr: UInt): UInt = addr(offBits + idxBits - 1, offBits)
  def tagOf(addr: UInt): UInt = addr(c.addrBits - 1, offBits + idxBits)
  def lineOf(addr: UInt): UInt =
    Cat(addr(c.addrBits - 1, offBits), 0.U(offBits.W))
  def pendSlot(m: UInt, k: UInt): UInt = {
    val w = math.max(1, log2Ceil(mshrN * pendingDepth))
    (m * pendingDepth.U + k)(w - 1, 0)
  }

  val io = IO(new Bundle {
    val req = Vec(ports, Flipped(Decoupled(new SharedTexReq(c))))
    val resp = Vec(ports, Decoupled(new SharedTexResp(c)))
    val mem = new AuroraMemPort(c)
    val invalidate = Input(Bool())
    val invalidateAddr = Input(UInt(c.addrBits.W))
    val invalidateAddrValid = Input(Bool())
    val invalidateAddrKind = Input(UInt(2.W))
    val perfClear = Input(Bool())
    val stats = Output(new SharedTexStats)
    val portStats = Output(Vec(ports, new SharedTexPortStats))
  })

  // ---------------------------------------------------------- cache arrays
  val data = Reg(Vec(lines, Vec(words, UInt(32.W))))
  val tags = Reg(Vec(lines, UInt(tagBits.W)))
  val vbits = RegInit(VecInit(Seq.fill(lines)(false.B)))
  // Exact LRU rank per way: 0 = MRU, ways-1 = LRU, maintained only for valid
  // ways of each set.
  val age = RegInit(VecInit(Seq.fill(lines)(0.U(ageBits.W))))

  // ------------------------------------------------------------ MSHR state
  val mshrValid = RegInit(VecInit(Seq.fill(mshrN)(false.B)))
  val mshrAddr = Reg(Vec(mshrN, UInt(c.addrBits.W)))
  val mshrIssued = RegInit(VecInit(Seq.fill(mshrN)(false.B)))
  val mshrPoison = RegInit(VecInit(Seq.fill(mshrN)(false.B)))
  val mshrPendCount =
    RegInit(VecInit(Seq.fill(mshrN)(0.U(pendingCountBits.W))))
  val mshrPendingPort =
    Reg(Vec(mshrN * pendingDepth, UInt(portBits.W)))
  val mshrPendingTag = Reg(Vec(mshrN * pendingDepth, UInt(8.W)))
  val memOutstanding = RegInit(false.B)
  val outIdx = RegInit(0.U(mshrBits.W))

  // Fill delivery shifts one pending tagged response per cycle into the
  // requesting port's response FIFO.  New requests are held off while a fill
  // is draining so the FIFO has a single write port.
  val deliverPort = Reg(Vec(pendingDepth, UInt(portBits.W)))
  val deliverTag = Reg(Vec(pendingDepth, UInt(8.W)))
  val deliverData = Reg(UInt(c.dataBits.W))
  val deliverHead = RegInit(0.U(pendingIdxBits.W))
  val deliverCount = RegInit(0.U(pendingCountBits.W))

  // ------------------------------------------------- per-port response FIFOs
  val respQ = Reg(Vec(ports, Vec(fifoDepth, UInt(c.dataBits.W))))
  val respQTag = Reg(Vec(ports, Vec(fifoDepth, UInt(8.W))))
  val respHead = RegInit(VecInit(Seq.fill(ports)(0.U(fifoBits.W))))
  val respTail = RegInit(VecInit(Seq.fill(ports)(0.U(fifoBits.W))))
  val respCount =
    RegInit(VecInit(Seq.fill(ports)(0.U((fifoBits + 1).W))))
  // Outstanding accepted requests per requester (responses not yet consumed).
  val outstanding =
    RegInit(VecInit(Seq.fill(ports)(0.U((fifoBits + 1).W))))

  // ----------------------------------------------------- per-port lookup
  val portHit = Wire(Vec(ports, Bool()))
  val portHitWay = Wire(Vec(ports, UInt(wayBits.W)))
  val portMerge = Wire(Vec(ports, Bool()))
  val portMergeIdx = Wire(Vec(ports, UInt(mshrBits.W)))
  val portCan = Wire(Vec(ports, Bool()))

  val invSet = setOf(io.invalidateAddr)
  val invTag = tagOf(io.invalidateAddr)
  val invLine = lineOf(io.invalidateAddr)

  for (r <- 0 until ports) {
    val reqSet = setOf(io.req(r).bits.addr)
    val reqTag = tagOf(io.req(r).bits.addr)
    val reqLine = lineOf(io.req(r).bits.addr)
    val hitVec = VecInit((0 until ways).map { w =>
      val li = lineIdx(reqSet, w.U(wayBits.W))
      vbits(li) && tags(li) === reqTag
    })
    portHit(r) := hitVec.asUInt.orR
    portHitWay(r) := PriorityEncoder(hitVec.asUInt).pad(wayBits)

    val mergeVec = VecInit((0 until mshrN).map { i =>
      mshrValid(i) && !mshrPoison(i) && mshrAddr(i) === reqLine &&
        mshrPendCount(i) < pendingDepth.U
    })
    portMerge(r) := mergeVec.asUInt.orR
    portMergeIdx(r) := PriorityEncoder(mergeVec.asUInt).pad(mshrBits)

    val freeAny = !mshrValid.asUInt.andR
    val respRoom = outstanding(r) < fifoDepth.U
    portCan(r) := respRoom && (portHit(r) || portMerge(r) || freeAny)
  }

  val freeAnyGlobal = !mshrValid.asUInt.andR
  val freeMshrIdx = PriorityEncoder(~mshrValid.asUInt).pad(mshrBits)

  // ------------------------------------------------------ round-robin grant
  val rr = RegInit(0.U(portBits.W))
  val deliverActive = deliverCount =/= 0.U
  val fillReturnNow = memOutstanding && io.mem.resp.valid
  val acceptAllowed = !deliverActive && !io.invalidate &&
    !io.invalidateAddrValid && !fillReturnNow
  val elig = if (ports == 1) {
    VecInit(Seq(io.req(0).valid && portCan(0)))
  } else {
    VecInit((0 until ports).map(r => {
      val idx = ((rr +& r.U) % ports.U)(portBits - 1, 0)
      io.req(idx).valid && portCan(idx)
    }))
  }
  val anyEligible = acceptAllowed && elig.asUInt.orR
  val rotOffset = PriorityEncoder(elig.asUInt)
  val grantIdx = ((rr +& rotOffset) % ports.U)(portBits - 1, 0)
  val grantFire = anyEligible
  for (r <- 0 until ports) {
    io.req(r).ready := anyEligible && (grantIdx === r.U)
  }

  val selAddr = (if (ports == 1) io.req(0).bits.addr else io.req(grantIdx).bits.addr)
  val selTag = (if (ports == 1) io.req(0).bits.tag else io.req(grantIdx).bits.tag)
  val selLine = lineOf(selAddr)
  val selSet = setOf(selAddr)
  val selHit = if (ports == 1) portHit(0) else portHit(grantIdx)
  val selHitWay = if (ports == 1) portHitWay(0) else portHitWay(grantIdx)
  val selHitLineIdx = lineIdx(selSet, selHitWay)
  val selMerge = if (ports == 1) portMerge(0) else portMerge(grantIdx)
  val selMergeIdx =
    if (ports == 1) portMergeIdx(0) else portMergeIdx(grantIdx)

  val hitPush = grantFire && selHit
  val selHitData = data(selHitLineIdx).asUInt

  // Hit-under-miss evidence: a hit accepted while any MSHR/fill is in flight.
  val missActive = mshrValid.asUInt.orR || memOutstanding

  // ------------------------------------------------------------ memory read
  val issueVec = VecInit((0 until mshrN).map(i =>
    mshrValid(i) && !mshrIssued(i)))
  val issueValid = issueVec.asUInt.orR
  val issueIdx = PriorityEncoder(issueVec.asUInt).pad(mshrBits)
  io.mem.req.valid := issueValid && !memOutstanding && !deliverActive &&
    !io.invalidate
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := Cat(
    Mux(issueValid, mshrAddr(issueIdx), 0.U(c.addrBits.W))(
      c.addrBits - 1, offBits), 0.U(offBits.W))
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
  io.mem.resp.ready := memOutstanding
  val memReqFire = io.mem.req.valid && io.mem.req.ready
  val memRespFire = fillReturnNow

  // Fill install target (chosen from current invalid way / LRU rank).
  val fillAddr = mshrAddr(outIdx)
  val fillSet = setOf(fillAddr)
  val fillTag = tagOf(fillAddr)
  val fillValidVec = VecInit((0 until ways).map(w =>
    vbits(lineIdx(fillSet, w.U(wayBits.W)))))
  val fillHasInvalid = !fillValidVec.asUInt.andR
  val fillInvalidWay = PriorityEncoder(~fillValidVec.asUInt).pad(wayBits)
  val fillAges = VecInit((0 until ways).map(w =>
    age(lineIdx(fillSet, w.U(wayBits.W)))))
  val fillBetter = VecInit((0 until ways).map { w =>
    val others = (0 until ways).filter(_ != w)
    if (others.isEmpty) true.B
    else others.map(o =>
      !fillValidVec(o) || fillAges(w) >= fillAges(o)).reduce(_ && _)
  })
  val fillLruWay = PriorityEncoder(fillBetter.asUInt).pad(wayBits)
  val fillWay = Mux(fillHasInvalid, fillInvalidWay, fillLruWay)
  val fillLineIdx = lineIdx(fillSet, fillWay)
  val fillVictimValid = fillValidVec.zipWithIndex.map { case (v, w) =>
    v && fillWay === w.U(wayBits.W)
  }.reduce(_ || _)
  val fillLineInvalidated = io.invalidateAddrValid && invLine === fillAddr
  val fillInstall = memRespFire && mshrValid(outIdx) &&
    !mshrPoison(outIdx) && !io.invalidate && !fillLineInvalidated

  // ---------------------------------------------- response output + pushes
  val deliverPush = deliverActive
  val deliverTarget = deliverPort(deliverHead)

  for (r <- 0 until ports) {
    io.resp(r).valid := respCount(r) =/= 0.U
    io.resp(r).bits.line := respQ(r)(respHead(r))
    io.resp(r).bits.tag := respQTag(r)(respHead(r))
    io.resp(r).bits.src := r.U(4.W)
  }

  // ---------------------------------------------------------- LRU helpers
  def touchWay(set: UInt, way: UInt): Unit = {
    val oldAge = age(lineIdx(set, way))
    for (w <- 0 until ways) {
      val li = lineIdx(set, w.U(wayBits.W))
      when(w.U === way) {
        age(li) := 0.U
      }.otherwise {
        when(vbits(li) && age(li) < oldAge) {
          age(li) := age(li) + 1.U
        }
      }
    }
  }
  def installAge(set: UInt, way: UInt): Unit = {
    for (w <- 0 until ways) {
      val li = lineIdx(set, w.U(wayBits.W))
      when(w.U === way) {
        age(li) := 0.U
      }.otherwise {
        when(vbits(li)) {
          when(age(li) < (ways - 1).U(ageBits.W)) {
            age(li) := age(li) + 1.U
          }
        }
      }
    }
  }

  // ------------------------------------------------------ sequential state
  when(grantFire) {
    rr := Mux(grantIdx === (ports - 1).U, 0.U, grantIdx + 1.U)
    when(selHit) {
      touchWay(selSet, selHitWay)
    }.elsewhen(selMerge) {
      val slot = pendSlot(selMergeIdx,
        mshrPendCount(selMergeIdx)(pendingIdxBits - 1, 0))
      mshrPendingPort(slot) := grantIdx
      mshrPendingTag(slot) := selTag
      mshrPendCount(selMergeIdx) := mshrPendCount(selMergeIdx) + 1.U
    }.otherwise {
      val slot = pendSlot(freeMshrIdx, 0.U)
      mshrValid(freeMshrIdx) := true.B
      mshrAddr(freeMshrIdx) := selLine
      mshrIssued(freeMshrIdx) := false.B
      mshrPoison(freeMshrIdx) := false.B
      mshrPendCount(freeMshrIdx) := 1.U
      mshrPendingPort(slot) := grantIdx
      mshrPendingTag(slot) := selTag
    }
  }

  // Per-port FIFO push/pop and outstanding bookkeeping.
  for (r <- 0 until ports) {
    val pushHitR = hitPush && grantIdx === r.U
    val pushDelR = deliverPush && deliverTarget === r.U
    val pushR = pushHitR || pushDelR
    val popR = io.resp(r).fire
    val reqFireR = grantFire && grantIdx === r.U
    when(pushR) {
      respQ(r)(respTail(r)) := Mux(pushDelR, deliverData, selHitData)
      respQTag(r)(respTail(r)) :=
        Mux(pushDelR, deliverTag(deliverHead), selTag)
      respTail(r) := respTail(r) + 1.U
    }
    when(popR) {
      respHead(r) := respHead(r) + 1.U
    }
    when(pushR && !popR) {
      respCount(r) := respCount(r) + 1.U
    }.elsewhen(!pushR && popR) {
      respCount(r) := respCount(r) - 1.U
    }
    when(reqFireR && !popR) {
      outstanding(r) := outstanding(r) + 1.U
    }.elsewhen(!reqFireR && popR) {
      outstanding(r) := outstanding(r) - 1.U
    }
  }

  // Fill delivery pops one tagged response per cycle.
  when(deliverPush) {
    deliverHead := deliverHead + 1.U
    when(deliverCount === 1.U) {
      deliverCount := 0.U
    }.otherwise {
      deliverCount := deliverCount - 1.U
    }
  }

  // Issue one line read at a time.
  when(memReqFire) {
    memOutstanding := true.B
    outIdx := issueIdx
    mshrIssued(issueIdx) := true.B
  }

  // Memory response: install (unless poisoned/invalidated) and stage all
  // pending tagged responses for the fill.
  when(memRespFire) {
    memOutstanding := false.B
    when(mshrValid(outIdx)) {
      when(fillInstall) {
        val fillWords = VecInit(Seq.tabulate(words)(i =>
          io.mem.resp.bits.data(32 * i + 31, 32 * i)))
        data(fillLineIdx) := fillWords
        tags(fillLineIdx) := fillTag
        vbits(fillLineIdx) := true.B
        installAge(fillSet, fillWay)
      }
      for (j <- 0 until pendingDepth) {
        when(j.U < mshrPendCount(outIdx)) {
          deliverPort(j) := mshrPendingPort(pendSlot(outIdx, j.U))
          deliverTag(j) := mshrPendingTag(pendSlot(outIdx, j.U))
        }
      }
      deliverHead := 0.U
      deliverCount := mshrPendCount(outIdx)
      deliverData := io.mem.resp.bits.data
      mshrValid(outIdx) := false.B
      mshrIssued(outIdx) := false.B
      mshrPoison(outIdx) := false.B
      mshrPendCount(outIdx) := 0.U
    }
  }

  // Line invalidation from a coherent host write or a snooped device write:
  // drop the resident line and poison any matching in-flight fill.  Placed
  // after the fill install so invalidation wins over a same-cycle fill.
  when(io.invalidateAddrValid && !io.invalidate) {
    for (s <- 0 until sets; w <- 0 until ways) {
      val li = lineIdx(s.U(idxBits.W), w.U(wayBits.W))
      when(invSet === s.U && vbits(li) && tags(li) === invTag) {
        vbits(li) := false.B
      }
    }
    for (i <- 0 until mshrN) {
      when(mshrValid(i) && mshrAddr(i) === invLine && !mshrPoison(i)) {
        mshrPoison(i) := true.B
      }
    }
  }

  // Global invalidate (TMU_CTL / host L1T control / L2 invalidate): drop all
  // resident and pending state.  In-flight external memory responses are
  // still drained by the mem port and ignored.
  when(io.invalidate) {
    for (i <- 0 until lines) { vbits(i) := false.B }
    for (i <- 0 until mshrN) {
      mshrValid(i) := false.B
      mshrIssued(i) := false.B
      mshrPoison(i) := false.B
      mshrPendCount(i) := 0.U
    }
    deliverCount := 0.U
    deliverHead := 0.U
    for (r <- 0 until ports) {
      respCount(r) := 0.U
      respHead(r) := 0.U
      respTail(r) := 0.U
      outstanding(r) := 0.U
    }
  }

  // --------------------------------------------------------------- counters
  val stReqs = RegInit(0.U(32.W))
  val stHits = RegInit(0.U(32.W))
  val stMisses = RegInit(0.U(32.W))
  val stMerges = RegInit(0.U(32.W))
  val stMshrFull = RegInit(0.U(32.W))
  val stFills = RegInit(0.U(32.W))
  val stEvicts = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemBytes = RegInit(0.U(32.W))
  val stInv = RegInit(0.U(32.W))
  val stLineInv = RegInit(0.U(32.W))
  val stHostInv = RegInit(0.U(32.W))
  val stWriteInv = RegInit(0.U(32.W))
  val stInvLines = RegInit(0.U(32.W))
  val stHUM = RegInit(0.U(32.W))
  val stArbStall = RegInit(0.U(32.W))
  val stRespStall = RegInit(0.U(32.W))

  val portReqs = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portHits = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portMisses = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))
  val portMerges = RegInit(VecInit(Seq.fill(ports)(0.U(32.W))))

  val anyValidReq = VecInit((0 until ports).map(r => io.req(r).valid)).asUInt.orR
  val respStallNow = (0 until ports).map(r =>
    io.req(r).valid && outstanding(r) >= fifoDepth.U).reduce(_ || _)
  val mshrFullNow = (0 until ports).map { r =>
    io.req(r).valid && outstanding(r) < fifoDepth.U && !portHit(r) &&
      !portMerge(r) && !freeAnyGlobal
  }.reduce(_ || _) && !deliverActive && !io.invalidate &&
    !io.invalidateAddrValid
  val arbStallNow = anyValidReq && (deliverActive || io.invalidate ||
    io.invalidateAddrValid) && !io.invalidate

  // Lines/mshrs actually dropped by a global or line invalidation.
  val globalDropCount = PopCount(vbits.asUInt) +
    PopCount(mshrValid.asUInt) + deliverCount
  val lineDropLines = (for (s <- 0 until sets; w <- 0 until ways) yield {
    val li = lineIdx(s.U(idxBits.W), w.U(wayBits.W))
    ((invSet === s.U) && vbits(li) && tags(li) === invTag).asUInt
  }).reduce(_ +& _)
  val lineDropMshrs = (0 until mshrN).map { i =>
    (mshrValid(i) && mshrAddr(i) === invLine && !mshrPoison(i)).asUInt
  }.reduce(_ +& _)
  val lineDrops = lineDropLines +& lineDropMshrs

  val invLineNow = io.invalidateAddrValid && !io.invalidate
  val invKindHost = invLineNow && io.invalidateAddrKind === 1.U
  val invKindWrite = invLineNow && io.invalidateAddrKind === 2.U

  when(io.perfClear) {
    stReqs := 0.U; stHits := 0.U; stMisses := 0.U; stMerges := 0.U
    stMshrFull := 0.U; stFills := 0.U; stEvicts := 0.U; stMemReqs := 0.U
    stMemBytes := 0.U; stInv := 0.U; stLineInv := 0.U; stHostInv := 0.U
    stWriteInv := 0.U; stInvLines := 0.U; stHUM := 0.U
    stArbStall := 0.U; stRespStall := 0.U
    for (r <- 0 until ports) {
      portReqs(r) := 0.U; portHits(r) := 0.U
      portMisses(r) := 0.U; portMerges(r) := 0.U
    }
  }.otherwise {
    when(grantFire) {
      stReqs := stReqs + 1.U
      when(selHit) {
        stHits := stHits + 1.U
        when(missActive) { stHUM := stHUM + 1.U }
      }.elsewhen(selMerge) {
        stMerges := stMerges + 1.U
      }.otherwise {
        stMisses := stMisses + 1.U
      }
      for (r <- 0 until ports) {
        when(grantIdx === r.U) {
          portReqs(r) := portReqs(r) + 1.U
          when(selHit) {
            portHits(r) := portHits(r) + 1.U
          }.elsewhen(selMerge) {
            portMerges(r) := portMerges(r) + 1.U
          }.otherwise {
            portMisses(r) := portMisses(r) + 1.U
          }
        }
      }
    }
    when(mshrFullNow) { stMshrFull := stMshrFull + 1.U }
    when(memReqFire) {
      stMemReqs := stMemReqs + 1.U
      stMemBytes := stMemBytes + lineBytes.U
    }
    when(fillInstall) {
      stFills := stFills + 1.U
      when(fillVictimValid) { stEvicts := stEvicts + 1.U }
    }
    when(io.invalidate) {
      stInv := stInv + 1.U
      stInvLines := stInvLines + globalDropCount.pad(32)
    }
    when(invLineNow) {
      stLineInv := stLineInv + 1.U
      stInvLines := stInvLines + lineDrops.pad(32)
    }
    when(invKindHost) { stHostInv := stHostInv + 1.U }
    when(invKindWrite) { stWriteInv := stWriteInv + 1.U }
    when(arbStallNow) { stArbStall := stArbStall + 1.U }
    when(respStallNow) { stRespStall := stRespStall + 1.U }
  }

  io.stats.reqs := stReqs
  io.stats.hits := stHits
  io.stats.misses := stMisses
  io.stats.merges := stMerges
  io.stats.mshrFullCycles := stMshrFull
  io.stats.fills := stFills
  io.stats.evictions := stEvicts
  io.stats.memReqs := stMemReqs
  io.stats.memBytes := stMemBytes
  io.stats.invalidations := stInv
  io.stats.lineInvalidations := stLineInv
  io.stats.hostInvalidations := stHostInv
  io.stats.writeInvalidations := stWriteInv
  io.stats.invalidatedLines := stInvLines
  io.stats.hitUnderMiss := stHUM
  io.stats.arbStallCycles := stArbStall
  io.stats.respStallCycles := stRespStall
  for (r <- 0 until ports) {
    io.portStats(r).reqs := portReqs(r)
    io.portStats(r).hits := portHits(r)
    io.portStats(r).misses := portMisses(r)
    io.portStats(r).merges := portMerges(r)
  }
}
