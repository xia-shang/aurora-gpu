package aurora

import _root_.circt.stage.ChiselStage
import chisel3._
import chisel3.util._

/** One tagged request to the shared read-only L0 instruction-line cache.
  *
  * `tag` is an explicit requester transaction tag echoed in the matching
  * response; `addr` is the physical byte address of the 64-byte line lookup.
  */
class SharedL0IReq(c: AuroraConfig) extends Bundle {
  val addr = UInt(c.addrBits.W)
  val tag = UInt(8.W)
}

/** Tagged response from the shared L0 instruction-line cache.
  *
  * `line` is the whole 64-byte line, `tag` echoes the requester's transaction
  * tag and `src` names the requester port that originated the lookup.
  */
class SharedL0IResp(c: AuroraConfig) extends Bundle {
  val line = UInt(c.dataBits.W)
  val tag = UInt(8.W)
  val src = UInt(4.W)
}

/** Free-running counters for one shared L0 instruction requester port. */
class SharedL0IPortStats extends Bundle {
  val reqs = UInt(32.W)
  val hits = UInt(32.W)
  val misses = UInt(32.W)
  val merges = UInt(32.W)
}

/** Free-running evidence for the opt-in shared read-only L0 instruction cache. */
class SharedL0IStats extends Bundle {
  val reqs = UInt(32.W)
  val hits = UInt(32.W)
  val misses = UInt(32.W)
  val merges = UInt(32.W)
  val mshrFullCycles = UInt(32.W)
  val fills = UInt(32.W)
  val evictions = UInt(32.W)
  val downReqs = UInt(32.W)
  val downBytes = UInt(32.W)
  val invalidations = UInt(32.W)
  val lineInvalidations = UInt(32.W)
  val hostInvalidations = UInt(32.W)
  val writeInvalidations = UInt(32.W)
  val invalidatedLines = UInt(32.W)
  val fillPoisoned = UInt(32.W)
  val hitUnderMiss = UInt(32.W)
  val arbStallCycles = UInt(32.W)
  val respStallCycles = UInt(32.W)
  val downStallCycles = UInt(32.W)
}

/** G6.6q.4a/q.4c bounded shared read-only L0 instruction-line cache (opt-in).
  *
  * This service sits behind the CU instruction-fetch hierarchy.  In the flat
  * G6.6q.4a profile each CU routes instruction fetch directly through this one
  * shared service instead of its private L1I.  In the G6.6q.4c hierarchy
  * profile (`sharedL0iHier`) each CU keeps its coherent private L1I and only
  * L1I line misses issue tagged lookups here, so the service is the shared
  * read-only L0 fill level behind the private per-CU instruction caches.
  * Each requester sends tagged 64-byte instruction-line lookups to L0I, and
  * misses issue a single tagged line lookup on the downstream
  * L1I-style requester port.  It is a bounded
  * set-associative cache (default 2 KiB, 2-way, 16 sets, 2 MSHRs) with exact
  * per-set LRU, cross-port hits, same-line MSHR merges, hit-under-miss,
  * per-port 8-entry response FIFOs and request backpressure instead of drops.
  * A fill drains its tagged responses one per cycle.
  *
  * The cache tag is the physical 64-byte line address (`addr[39:13]` plus set
  * index `addr[12:6]`).  Requests carry an 8-bit explicit transaction tag and
  * responses echo `tag` and `src`.
  *
  * Coherence is explicit and hierarchical: a global invalidate drops all
  * resident lines, MSHRs, fill deliveries and per-port response queues; a host
  * coherent-write aperture or snooped device write drops the matching resident
  * line and poisons a matching in-flight fill so stale code is never installed
  * (already-accepted pre-invalidate responses complete with their original
  * line, matching the existing downstream line-service contract, while
  * poisoned fills are counted).  Both global and L0-only invalidates drain
  * an in-flight downstream lookup and discard its response without install or
  * leak, so the single-outstanding downstream bridge never strands.
  * Downstream lookups are single-outstanding with tag echo;
  * `downStallCycles` counts pending misses waiting behind the in-flight
  * downstream fill/delivery or downstream request backpressure.
  */
class SharedL0InstructionCache(c: AuroraConfig, ports: Int) extends Module {
  require(ports >= 1 && ports <= 16, "SharedL0InstructionCache supports 1..16 requesters")
  require(c.sharedL0i, "SharedL0InstructionCache requires sharedL0i = true")
  require(c.dataBits == 64 * 8, "shared L0I expects 64-byte (512-bit) lines")

  val lineBytes = 64
  val words = lineBytes / 4
  val offBits = 6
  val ways = c.sharedL0iWays
  val sets = c.sharedL0iBytes / (lineBytes * ways)
  val lines = sets * ways
  val mshrN = c.sharedL0iMshrEntries
  require(ways == 1 || ways == 2 || ways == 4, "sharedL0iWays must be 1, 2 or 4")
  require((sets & (sets - 1)) == 0 && sets >= 1,
    "shared L0I sets must be a power of two")
  require((lines & (lines - 1)) == 0, "shared L0I line count must be a power of two")
  require(c.sharedL0iMshrEntries >= 2 && c.sharedL0iMshrEntries <= 8,
    "sharedL0iMshrEntries must be between 2 and 8")

  val idxBits = math.max(1, log2Ceil(sets))
  val wayBits = math.max(1, log2Ceil(ways))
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
    val req = Vec(ports, Flipped(Decoupled(new SharedL0IReq(c))))
    val resp = Vec(ports, Decoupled(new SharedL0IResp(c)))
    /** Downstream tagged line-lookup requester port (one outstanding lookup). */
    val downReq = Decoupled(new SharedL0IReq(c))
    val downResp = Flipped(Decoupled(new SharedL0IResp(c)))
    val invalidate = Input(Bool())
    /** Invalidate L0 only while preserving/draining an in-flight downstream
      * lookup (used by L0I_SHARED_CTL bit0). */
    val invalidateLocal = Input(Bool())
    val invalidateAddr = Input(UInt(c.addrBits.W))
    val invalidateAddrValid = Input(Bool())
    val invalidateAddrKind = Input(UInt(2.W))
    val perfClear = Input(Bool())
    val stats = Output(new SharedL0IStats)
    val portStats = Output(Vec(ports, new SharedL0IPortStats))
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
  val mshrPendingPort = Reg(Vec(mshrN * pendingDepth, UInt(portBits.W)))
  val mshrPendingTag = Reg(Vec(mshrN * pendingDepth, UInt(8.W)))
  val downOutstanding = RegInit(false.B)
  val downDiscard = RegInit(false.B)
  val outIdx = RegInit(0.U(mshrBits.W))
  val downTag = RegInit(0.U(8.W))
  val downTagNext = RegInit(0.U(8.W))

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
  val anyInv = io.invalidate || io.invalidateLocal
  val invKindNow = io.invalidateAddrValid && !anyInv
  val invHostNow = invKindNow && io.invalidateAddrKind === 1.U
  val invWriteNow = invKindNow && io.invalidateAddrKind === 2.U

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
  val downRespTagOk = io.downResp.bits.tag === downTag
  val fillReturnNow = downOutstanding && io.downResp.valid && downRespTagOk
  val acceptAllowed = !deliverActive && !anyInv &&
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
  val missActive = mshrValid.asUInt.orR || downOutstanding

  // ----------------------------------------------------------- downstream port
  val issueVec = VecInit((0 until mshrN).map(i =>
    mshrValid(i) && !mshrIssued(i)))
  val issueValid = issueVec.asUInt.orR
  val issueIdx = PriorityEncoder(issueVec.asUInt).pad(mshrBits)
  // Do not gate the downstream request on invalidateAddrValid: the snooped
  // write invalidation is derived from the merged arbiter request, which in
  // turn includes this downstream bridge request, so that would form a
  // combinational loop.  A same-cycle line invalidation still poisons the
  // MSHR below and prevents a stale install.
  io.downReq.valid := issueValid && !downOutstanding && !deliverActive &&
    !anyInv
  io.downReq.bits.addr := Cat(
    Mux(issueValid, mshrAddr(issueIdx), 0.U(c.addrBits.W))(
      c.addrBits - 1, offBits), 0.U(offBits.W))
  io.downReq.bits.tag := downTagNext
  // Consume the matching downstream response; keep the bridge draining even
  // during a global invalidate so its single outstanding transaction is
  // discarded rather than abandoned.
  io.downResp.ready := downOutstanding
  val downReqFire = io.downReq.valid && io.downReq.ready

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
  val fillLineInvalidated = io.invalidateAddrValid && !anyInv &&
    invLine === fillAddr
  val fillPoisonNow = fillReturnNow &&
    (io.invalidate || downDiscard || io.invalidateLocal ||
      (mshrValid(outIdx) &&
        (mshrPoison(outIdx) || fillLineInvalidated)))
  val fillInstall = fillReturnNow && mshrValid(outIdx) &&
    !mshrPoison(outIdx) && !fillLineInvalidated && !anyInv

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

  // Issue one downstream line read at a time.
  when(downReqFire) {
    downOutstanding := true.B
    outIdx := issueIdx
    downTag := downTagNext
    downTagNext := downTagNext + 1.U
    mshrIssued(issueIdx) := true.B
  }

  // Downstream response: install (unless poisoned/invalidated) and stage all
  // pending tagged responses for the fill.
  when(fillReturnNow) {
    downOutstanding := false.B
    downDiscard := false.B
    when(!downDiscard && !anyInv) {
      when(mshrValid(outIdx)) {
        when(fillInstall) {
          val fillWords = VecInit(Seq.tabulate(words)(i =>
            io.downResp.bits.line(32 * i + 31, 32 * i)))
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
        deliverData := io.downResp.bits.line
        mshrValid(outIdx) := false.B
        mshrIssued(outIdx) := false.B
        mshrPoison(outIdx) := false.B
        mshrPendCount(outIdx) := 0.U
      }
    }
  }

  // Line invalidation from a coherent host write or a snooped device write:
  // drop the resident line and poison any matching in-flight fill.  Placed
  // after the fill install so invalidation wins over a same-cycle fill.
  when(io.invalidateAddrValid && !anyInv) {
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

  // Local invalidate (L0I_SHARED_CTL bit0): drop L0I resident/MSHR/FIFO state
  // but keep any in-flight downstream lookup draining; its eventual response
  // is consumed and discarded without install (fill poisoning counted) so the
  // downstream requester port never leaks an unconsumed response.
  when(io.invalidateLocal && !io.invalidate) {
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
    when(downOutstanding && !fillReturnNow) { downDiscard := true.B }
  }

  // Global invalidate: drop all resident/MSHR/pending/fill state and per-port
  // response queues.  Any in-flight downstream lookup is still drained and
  // discarded (like the local invalidate) so the downstream bridge never
  // leaks or strands an unconsumed response.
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
    when(downOutstanding && !fillReturnNow) { downDiscard := true.B }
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
  val stDownReqs = RegInit(0.U(32.W))
  val stDownBytes = RegInit(0.U(32.W))
  val stInv = RegInit(0.U(32.W))
  val stLineInv = RegInit(0.U(32.W))
  val stHostInv = RegInit(0.U(32.W))
  val stWriteInv = RegInit(0.U(32.W))
  val stInvLines = RegInit(0.U(32.W))
  val stFillPoison = RegInit(0.U(32.W))
  val stHUM = RegInit(0.U(32.W))
  val stArbStall = RegInit(0.U(32.W))
  val stRespStall = RegInit(0.U(32.W))
  val stDownStall = RegInit(0.U(32.W))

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
  }.reduce(_ || _) && !deliverActive && !anyInv &&
    !io.invalidateAddrValid && !fillReturnNow
  val arbStallNow = anyValidReq && (deliverActive || fillReturnNow ||
    anyInv || io.invalidateAddrValid) && !anyInv
  val downStallNow = issueValid && (downOutstanding || deliverActive ||
    !io.downReq.ready) && !anyInv

  // Lines/MSHRs actually dropped by a global or line invalidation.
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

  when(io.perfClear) {
    stReqs := 0.U; stHits := 0.U; stMisses := 0.U; stMerges := 0.U
    stMshrFull := 0.U; stFills := 0.U; stEvicts := 0.U
    stDownReqs := 0.U; stDownBytes := 0.U; stInv := 0.U; stLineInv := 0.U
    stHostInv := 0.U; stWriteInv := 0.U; stInvLines := 0.U
    stFillPoison := 0.U; stHUM := 0.U; stArbStall := 0.U
    stRespStall := 0.U; stDownStall := 0.U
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
    when(downReqFire) {
      stDownReqs := stDownReqs + 1.U
      stDownBytes := stDownBytes + lineBytes.U
    }
    when(fillInstall) {
      stFills := stFills + 1.U
      when(fillVictimValid) { stEvicts := stEvicts + 1.U }
    }
    when(fillPoisonNow) { stFillPoison := stFillPoison + 1.U }
    when(anyInv) {
      stInv := stInv + 1.U
      stInvLines := stInvLines + globalDropCount.pad(32)
    }
    when(invKindNow) {
      stLineInv := stLineInv + 1.U
      stInvLines := stInvLines + lineDrops.pad(32)
    }
    when(invHostNow) { stHostInv := stHostInv + 1.U }
    when(invWriteNow) { stWriteInv := stWriteInv + 1.U }
    when(arbStallNow) { stArbStall := stArbStall + 1.U }
    when(respStallNow) { stRespStall := stRespStall + 1.U }
    when(downStallNow) { stDownStall := stDownStall + 1.U }
  }

  io.stats.reqs := stReqs
  io.stats.hits := stHits
  io.stats.misses := stMisses
  io.stats.merges := stMerges
  io.stats.mshrFullCycles := stMshrFull
  io.stats.fills := stFills
  io.stats.evictions := stEvicts
  io.stats.downReqs := stDownReqs
  io.stats.downBytes := stDownBytes
  io.stats.invalidations := stInv
  io.stats.lineInvalidations := stLineInv
  io.stats.hostInvalidations := stHostInv
  io.stats.writeInvalidations := stWriteInv
  io.stats.invalidatedLines := stInvLines
  io.stats.fillPoisoned := stFillPoison
  io.stats.hitUnderMiss := stHUM
  io.stats.arbStallCycles := stArbStall
  io.stats.respStallCycles := stRespStall
  io.stats.downStallCycles := stDownStall
  for (r <- 0 until ports) {
    io.portStats(r).reqs := portReqs(r)
    io.portStats(r).hits := portHits(r)
    io.portStats(r).misses := portMisses(r)
    io.portStats(r).merges := portMerges(r)
  }
}


/** Converts the shared L0I tagged line-lookup port to one read-only 64-byte
  * line request on the top-level merged memory path.  The L0I service itself
  * allows only one downstream lookup outstanding, so this bridge needs no
  * extra request table or tag table.
  */
class SharedL0ILineBridge(c: AuroraConfig) extends Module {
  require(c.sharedL0i, "SharedL0ILineBridge requires sharedL0i = true")
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new SharedL0IReq(c)))
    val resp = Decoupled(new SharedL0IResp(c))
    val mem = new AuroraMemPort(c)
  })

  val busy = RegInit(false.B)
  val tagReg = RegInit(0.U(8.W))

  io.mem.req.valid := io.req.valid && !busy
  io.req.ready := !busy && io.mem.req.ready
  io.mem.req.bits := 0.U.asTypeOf(new AuroraMemReq(c))
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := Cat(
    io.req.bits.addr(c.addrBits - 1, 6), 0.U(6.W))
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

  io.mem.resp.ready := busy
  io.resp.valid := busy && io.mem.resp.valid
  io.resp.bits.line := io.mem.resp.bits.data
  io.resp.bits.tag := tagReg
  io.resp.bits.src := 0.U

  when(io.req.fire) {
    busy := true.B
    tagReg := io.req.bits.tag
  }
  when(io.resp.fire) { busy := false.B }
}

/** Bridges one CU's private [[L1I]] line-fill port to one tagged requester
  * port of the top-level [[SharedL0InstructionCache]] (G6.6q.4c hierarchy).
  *
  * L1I already keeps its own request/reply queue and MSHRs and uses a
  * single-outstanding external fill stream, so this adapter forwards one
  * 64-byte line read at a time with an 8-bit tag and echoes the returned line
  * to L1I.  When a shared-L0-only or global invalidate drops the L0 response
  * queues, any accepted L1I fill is replayed from the stored address instead
  * of stranding the L1I MSHR; a matching line invalidation does not drop the
  * response (the L1I itself poisons the matching fill and does not install
  * stale data).
  */
class L1ISharedL0IAdapter(c: AuroraConfig) extends Module {
  require(c.sharedL0iHier, "L1ISharedL0IAdapter requires sharedL0iHier = true")
  val io = IO(new Bundle {
    val l1Req = Flipped(Decoupled(new AuroraMemReq(c)))
    val l1Resp = Decoupled(new AuroraMemResp(c))
    val l0Req = Decoupled(new SharedL0IReq(c))
    val l0Resp = Flipped(Decoupled(new SharedL0IResp(c)))
    /** Pulse from the top when L0I drops accepted requests/responses
      * (global or L0-only invalidate). */
    val l0Invalidate = Input(Bool())
    val stats = Output(new Bundle {
      val reqs = UInt(32.W)
      val replays = UInt(32.W)
      val stalls = UInt(32.W)
    })
  })

  val pending = RegInit(false.B)
  val replay = RegInit(false.B)
  val l0Outstanding = RegInit(false.B)
  val storedAddr = RegInit(0.U(c.addrBits.W))
  val pendingTag = RegInit(0.U(8.W))
  val nextTag = RegInit(0.U(8.W))

  val lineReqAddr = Cat(io.l1Req.bits.addr(c.addrBits - 1, 6),
    0.U(6.W))
  val l0TagMatch = io.l0Resp.bits.tag === pendingTag
  val respDeliver = pending && l0Outstanding && !io.l0Invalidate &&
    io.l0Resp.valid && l0TagMatch && io.l1Resp.ready

  val canForward = !pending && !io.l0Invalidate
  val canReplay = pending && replay && !io.l0Invalidate && !l0Outstanding
  io.l0Req.valid := (canForward && io.l1Req.valid) || canReplay
  io.l0Req.bits.addr := Mux(canReplay, storedAddr, lineReqAddr)
  io.l0Req.bits.tag := nextTag
  io.l1Req.ready := canForward && io.l0Req.ready
  val l0ReqFire = io.l0Req.valid && io.l0Req.ready

  io.l1Resp.valid := pending && l0Outstanding && !io.l0Invalidate &&
    io.l0Resp.valid && l0TagMatch
  io.l1Resp.bits.data := io.l0Resp.bits.line
  io.l1Resp.bits.id := 0.U
  io.l1Resp.bits.sectorMask := MemSector.full(c)
  io.l0Resp.ready := pending && l0Outstanding && !io.l0Invalidate &&
    l0TagMatch && io.l1Resp.ready

  val stReqs = RegInit(0.U(32.W))
  val stReplays = RegInit(0.U(32.W))
  val stStalls = RegInit(0.U(32.W))

  when(io.l0Invalidate) {
    when(pending && l0Outstanding) {
      l0Outstanding := false.B
      replay := true.B
    }
  }.otherwise {
    when(l0ReqFire) {
      when(pending && replay) {
        replay := false.B
        l0Outstanding := true.B
        pendingTag := nextTag
        nextTag := nextTag + 1.U
        stReplays := stReplays + 1.U
      }.otherwise {
        pending := true.B
        replay := false.B
        l0Outstanding := true.B
        storedAddr := lineReqAddr
        pendingTag := nextTag
        nextTag := nextTag + 1.U
        stReqs := stReqs + 1.U
      }
    }
    when(respDeliver) {
      pending := false.B
      l0Outstanding := false.B
      replay := false.B
    }
  }
  when(io.l1Req.valid && !io.l1Req.ready && !io.l0Invalidate) {
    stStalls := stStalls + 1.U
  }
  io.stats.reqs := stReqs
  io.stats.replays := stReplays
  io.stats.stalls := stStalls
}

/** Elaborate the standalone G6.6q.4a shared L0I line cache for its directed
  * multi-port Verilator bench (default 2 KiB, 2-way, 16 sets, 2 MSHRs,
  * four requester ports).  Run via `tests/l0i/run.sh`.
  */
object L0IGen extends App {
  val out = args.headOption.getOrElse("build/rtl-l0i")
  val c = AuroraConfig.default.copy(
    sharedL0i = true,
    sharedL0iBytes = 2 * 1024,
    sharedL0iWays = 2,
    sharedL0iMshrEntries = 2)
  println(s"[aurora] elaborating SharedL0InstructionCache (4 requester ports) -> $out " +
    s"(bytes=${c.sharedL0iBytes}, ways=${c.sharedL0iWays}, " +
    s"mshrs=${c.sharedL0iMshrEntries})")
  ChiselStage.emitSystemVerilogFile(new SharedL0InstructionCache(c, 4),
    Array("--target-dir", out))
}
