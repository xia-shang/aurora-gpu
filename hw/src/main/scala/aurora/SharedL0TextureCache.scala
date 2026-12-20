package aurora

import chisel3._
import chisel3.util._

/** Free-running evidence for the opt-in shared read-only L0 texture cache. */
class SharedL0TexStats extends Bundle {
  val reqs = UInt(32.W)
  val hits = UInt(32.W)
  val misses = UInt(32.W)
  val merges = UInt(32.W)
  val mshrFullCycles = UInt(32.W)
  val fills = UInt(32.W)
  val evictions = UInt(32.W)
  val l1Reqs = UInt(32.W)
  val l1Bytes = UInt(32.W)
  val invalidations = UInt(32.W)
  val lineInvalidations = UInt(32.W)
  val hostInvalidations = UInt(32.W)
  val writeInvalidations = UInt(32.W)
  val invalidatedLines = UInt(32.W)
  val fillPoisoned = UInt(32.W)
  val hitUnderMiss = UInt(32.W)
  val arbStallCycles = UInt(32.W)
  val respStallCycles = UInt(32.W)
  val l1StallCycles = UInt(32.W)
}

/** G6.6q.3 bounded shared read-only L0 texture line cache (opt-in).
  *
  * This service sits in front of the cross-CU [[SharedTextureCache]] (L1T):
  * each CU texture requester port (including the four-slice requester contexts
  * of that CU) sends tagged 64-byte line lookups to L0, and L0 misses issue a
  * single tagged line read to the downstream L1T requester port.  It is a
  * smaller, bounded set-associative cache (default 2 KiB, 2-way, 16 sets,
  * 2 MSHRs) with exact per-set LRU, cross-port hits, same-line MSHR merges,
  * hit-under-miss, per-port 8-entry response FIFOs and request backpressure
  * instead of drops.  A fill drains its tagged responses one per cycle.
  *
  * The cache tag is the physical 64-byte line address (`addr[39:13]` plus set
  * index `addr[12:6]`).  Requests carry an 8-bit explicit transaction tag and
  * responses echo `tag` and `src`.
  *
  * Coherence is explicit and hierarchical: a global invalidate drops all
  * resident lines, MSHRs, fill deliveries and per-port response queues; a host
  * coherent-write aperture or snooped device write drops the matching resident
  * line and poisons a matching in-flight fill so stale data is never installed
  * (already-accepted pre-invalidate responses complete with their original
  * data, matching the existing shared L1T contract, while poisoned fills are
  * counted).  Downstream L1T lookups are single-outstanding per cycle range
  * with tag echo; `l1StallCycles` counts pending misses waiting behind the
  * in-flight L1T fill/delivery or L1T request backpressure.
  */
class SharedL0TextureCache(c: AuroraConfig, ports: Int) extends Module {
  require(ports >= 1 && ports <= 16, "SharedL0TextureCache supports 1..16 requesters")
  require(c.sharedL0t && c.sharedL1t,
    "SharedL0TextureCache requires sharedL0t and sharedL1t")
  require(c.dataBits == 64 * 8, "shared L0T expects 64-byte (512-bit) lines")

  val lineBytes = 64
  val words = lineBytes / 4
  val offBits = 6
  val ways = c.sharedL0tWays
  val sets = c.sharedL0tBytes / (lineBytes * ways)
  val lines = sets * ways
  val mshrN = c.sharedL0tMshrEntries
  require(ways == 1 || ways == 2 || ways == 4, "sharedL0tWays must be 1, 2 or 4")
  require((sets & (sets - 1)) == 0 && sets >= 1,
    "shared L0T sets must be a power of two")
  require((lines & (lines - 1)) == 0, "shared L0T line count must be a power of two")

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
    val req = Vec(ports, Flipped(Decoupled(new SharedTexReq(c))))
    val resp = Vec(ports, Decoupled(new SharedTexResp(c)))
    /** Downstream tagged L1T requester port (one outstanding lookup). */
    val l1Req = Decoupled(new SharedTexReq(c))
    val l1Resp = Flipped(Decoupled(new SharedTexResp(c)))
    val invalidate = Input(Bool())
    /** Invalidate L0 only while preserving/draining an in-flight downstream
      * L1T lookup (used by L0T_SHARED_CTL). */
    val invalidateLocal = Input(Bool())
    val invalidateAddr = Input(UInt(c.addrBits.W))
    val invalidateAddrValid = Input(Bool())
    val invalidateAddrKind = Input(UInt(2.W))
    val perfClear = Input(Bool())
    val stats = Output(new SharedL0TexStats)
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
  val l1RespTagOk = io.l1Resp.bits.tag === downTag
  val fillReturnNow = downOutstanding && io.l1Resp.valid && l1RespTagOk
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

  // ---------------------------------------------------- downstream L1T port
  val issueVec = VecInit((0 until mshrN).map(i =>
    mshrValid(i) && !mshrIssued(i)))
  val issueValid = issueVec.asUInt.orR
  val issueIdx = PriorityEncoder(issueVec.asUInt).pad(mshrBits)
  io.l1Req.valid := issueValid && !downOutstanding && !deliverActive &&
    !anyInv && !io.invalidateAddrValid
  io.l1Req.bits.addr := Cat(
    Mux(issueValid, mshrAddr(issueIdx), 0.U(c.addrBits.W))(
      c.addrBits - 1, offBits), 0.U(offBits.W))
  io.l1Req.bits.tag := downTagNext
  // Consume the matching downstream response; gate off during a global
  // invalidate because both levels are flushed on that edge.
  io.l1Resp.ready := downOutstanding && !io.invalidate
  val l1ReqFire = io.l1Req.valid && io.l1Req.ready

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
  val fillPoisonNow = fillReturnNow && !io.invalidate &&
    (downDiscard || io.invalidateLocal ||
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

  // Issue one downstream L1T line read at a time.
  when(l1ReqFire) {
    downOutstanding := true.B
    outIdx := issueIdx
    downTag := downTagNext
    downTagNext := downTagNext + 1.U
    mshrIssued(issueIdx) := true.B
  }

  // Downstream L1T response: install (unless poisoned/invalidated) and stage
  // all pending tagged responses for the fill.
  when(fillReturnNow) {
    downOutstanding := false.B
    downDiscard := false.B
    when(!downDiscard && !anyInv) {
      when(mshrValid(outIdx)) {
        when(fillInstall) {
          val fillWords = VecInit(Seq.tabulate(words)(i =>
            io.l1Resp.bits.line(32 * i + 31, 32 * i)))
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
        deliverData := io.l1Resp.bits.line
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

  // Local invalidate (L0T_SHARED_CTL): drop L0 resident/MSHR/FIFO state but
  // keep any in-flight downstream L1T lookup draining; its eventual response
  // is consumed and discarded without install (fill poisoning counted) so the
  // shared L1T requester port never leaks an unconsumed response.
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

  // Global invalidate: drop all resident/MSHR/pending/fill state and clear
  // the downstream in-flight marker (the shared L1T service is flushed on the
  // same edge, matching the existing hierarchy contract).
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
    downOutstanding := false.B
    downDiscard := false.B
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
  val stL1Reqs = RegInit(0.U(32.W))
  val stL1Bytes = RegInit(0.U(32.W))
  val stInv = RegInit(0.U(32.W))
  val stLineInv = RegInit(0.U(32.W))
  val stHostInv = RegInit(0.U(32.W))
  val stWriteInv = RegInit(0.U(32.W))
  val stInvLines = RegInit(0.U(32.W))
  val stFillPoison = RegInit(0.U(32.W))
  val stHUM = RegInit(0.U(32.W))
  val stArbStall = RegInit(0.U(32.W))
  val stRespStall = RegInit(0.U(32.W))
  val stL1Stall = RegInit(0.U(32.W))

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
  val l1StallNow = issueValid && (downOutstanding || deliverActive ||
    !io.l1Req.ready) && !anyInv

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
    stL1Reqs := 0.U; stL1Bytes := 0.U; stInv := 0.U; stLineInv := 0.U
    stHostInv := 0.U; stWriteInv := 0.U; stInvLines := 0.U
    stFillPoison := 0.U; stHUM := 0.U; stArbStall := 0.U
    stRespStall := 0.U; stL1Stall := 0.U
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
    when(l1ReqFire) {
      stL1Reqs := stL1Reqs + 1.U
      stL1Bytes := stL1Bytes + lineBytes.U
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
    when(l1StallNow) { stL1Stall := stL1Stall + 1.U }
  }

  io.stats.reqs := stReqs
  io.stats.hits := stHits
  io.stats.misses := stMisses
  io.stats.merges := stMerges
  io.stats.mshrFullCycles := stMshrFull
  io.stats.fills := stFills
  io.stats.evictions := stEvicts
  io.stats.l1Reqs := stL1Reqs
  io.stats.l1Bytes := stL1Bytes
  io.stats.invalidations := stInv
  io.stats.lineInvalidations := stLineInv
  io.stats.hostInvalidations := stHostInv
  io.stats.writeInvalidations := stWriteInv
  io.stats.invalidatedLines := stInvLines
  io.stats.fillPoisoned := stFillPoison
  io.stats.hitUnderMiss := stHUM
  io.stats.arbStallCycles := stArbStall
  io.stats.respStallCycles := stRespStall
  io.stats.l1StallCycles := stL1Stall
  for (r <- 0 until ports) {
    io.portStats(r).reqs := portReqs(r)
    io.portStats(r).hits := portHits(r)
    io.portStats(r).misses := portMisses(r)
    io.portStats(r).merges := portMerges(r)
  }
}
