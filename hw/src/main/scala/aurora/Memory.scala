package aurora

import chisel3._
import chisel3.util._

/** The two-input arbiter inside a [[ComputeUnit]], emitted under its own module
  * name.
  *
  * In the monolithic build firtool names the first-elaborated two-input
  * arbiter `MemArbiter` and the top's wider one `MemArbiter_1`. In the block
  * flow the top and `CU.sv` are separate firtool runs, so each would define a
  * module called `MemArbiter` and Verilator would reject the duplicate
  * definition. Overriding `desiredName` renames only the module symbol
  * (function, ports and hierarchy are unchanged); the top keeps `MemArbiter`
  * for its own arbiter. See docs/20-block-elaboration.md §7.
  */
class CuMemArbiter(c: AuroraConfig) extends MemArbiter(c, 3) {
  override def desiredName = "CuMemArbiter"
}

/** Round-robin arbiter for N memory masters.
  *
  * With `AuroraConfig.l2Pipe = false` this is the original single-outstanding
  * arbiter: one request in flight, one response register, and every existing
  * cycle contract is unchanged. With `l2Pipe = true` (A3b) an 8-entry pending
  * table lets multiple masters keep requests in flight to the pipelined
  * L2/fabric. The downstream 4-bit id is the table slot; the original master
  * id is saved and restored on the response, so each master's own request
  * tags survive an arbitrary interleaving.
  */
class MemArbiter(c: AuroraConfig, n: Int) extends Module {
  val io = IO(new Bundle {
    val in = Vec(n, Flipped(new AuroraMemPort(c)))
    val out = new AuroraMemPort(c)
    val dbgBusy = Output(Bool())
    val dbgOwner = Output(UInt(log2Ceil(n).W))
    val dbgRespValid = Output(UInt(n.W))
    /** Combinational owner index of the request currently presented on out. */
    val reqOwner = Output(UInt(log2Ceil(n).W))
  })

  val reqs = VecInit(io.in.map(_.req.valid))
  val rr = RegInit(0.U(log2Ceil(n).W))
  // Widen the add before the modulo: with a 2-bit `rr` and n=3 the
  // fixed-width `rr + i` wraps before `% n`, which drops one requester from
  // the rotation (and deadlocks when `rr` lands on that slot). The last
  // requester in the rotated order wins, matching the pre-A3b selection
  // exactly; compute it without a self-referential priority wire.
  val rrReqs = VecInit(Seq.tabulate(n) { i =>
    val idx = ((rr +& i.U) % n.U)(log2Ceil(n) - 1, 0)
    reqs(idx)
  })
  val sel = Wire(UInt(log2Ceil(n).W))
  sel := rr
  for (i <- 0 until n) {
    val idx = ((rr +& i.U) % n.U)(log2Ceil(n) - 1, 0)
    val later = if (i == n - 1) false.B
      else rrReqs.asUInt(n - 1, i + 1).orR
    when(rrReqs(i) && !later) { sel := idx }
  }

  io.reqOwner := sel
  if (c.l2Pipe) {
    val depth = 8
    val slotBits = log2Ceil(depth)
    val tblValid = RegInit(VecInit(Seq.fill(depth)(false.B)))
    val tblOwner = RegInit(VecInit(
      Seq.fill(depth)(0.U(log2Ceil(n).W))))
    val tblOrigId = RegInit(VecInit(Seq.fill(depth)(0.U(4.W))))
    val freeVec = VecInit(tblValid.map(!_))
    val freeAny = freeVec.asUInt.orR
    val freeIdx = PriorityEncoder(freeVec).pad(slotBits)

    io.out.req.valid := freeAny && reqs(sel)
    io.out.req.bits := io.in(sel).req.bits
    io.out.req.bits.id := freeIdx.pad(4)
    for (i <- 0 until n) {
      io.in(i).req.ready := freeAny && (sel === i.U) && io.out.req.ready
    }

    val respSlot = io.out.resp.bits.id(slotBits - 1, 0)
    val respKnown = io.out.resp.valid && tblValid(respSlot)
    val respOwner = tblOwner(respSlot)
    for (i <- 0 until n) {
      io.in(i).resp.valid := respKnown && (respOwner === i.U)
      io.in(i).resp.bits := io.out.resp.bits
      io.in(i).resp.bits.id := tblOrigId(respSlot)
    }
    io.out.resp.ready := respKnown &&
      VecInit(io.in.map(_.resp.ready))(respOwner)

    when(io.out.req.fire) {
      tblValid(freeIdx) := true.B
      tblOwner(freeIdx) := sel
      tblOrigId(freeIdx) := io.in(sel).req.bits.id
      rr := Mux(sel === (n - 1).U, 0.U, sel + 1.U)
    }
    when(io.out.resp.fire) {
      tblValid(respSlot) := false.B
    }
    io.dbgBusy := tblValid.asUInt.orR
    io.dbgOwner := respOwner
    io.dbgRespValid := Cat(io.out.resp.valid, 0.U((n - 1).W))
  } else {
    val busy = RegInit(false.B)
    val respValid = RegInit(false.B)
    val owner = RegInit(0.U(log2Ceil(n).W))
    val respReg = Reg(new AuroraMemResp(c))

    io.out.req.valid := !busy && !respValid && reqs(sel)
    io.out.req.bits := io.in(sel).req.bits
    for (i <- 0 until n) {
      io.in(i).req.ready :=
        (!busy && !respValid && (sel === i.U)) && io.out.req.ready
      io.in(i).resp.valid := respValid && (owner === i.U)
      io.in(i).resp.bits := respReg
    }
    io.out.resp.ready := busy

    when(io.out.req.fire) {
      busy := true.B
      owner := sel
      rr := Mux(sel === (n - 1).U, 0.U, sel + 1.U)
    }
    when(io.out.resp.fire) {
      busy := false.B
      respValid := true.B
      respReg := io.out.resp.bits
    }
    when(respValid && io.in(owner).resp.ready) {
      respValid := false.B
    }

    io.dbgBusy := busy
    io.dbgOwner := owner
    io.dbgRespValid := Cat(respValid, 0.U((n - 1).W))
  }
}

/** Per-CU L1 data cache, G3.5 v2: 32 KiB, 2-way set-associative, 64-byte
  * lines with two 32-byte sectors by default, write-through / no-write-allocate.
  *
  * The default line stays 64 B because the existing L1/L2 transfer ABI is one
  * 512-bit line read/write (`AuroraMemPort.data` plus `L1Req.lineData`). The
  * G4.2g.4 opt-in `AuroraConfig.l1LineBytes = 128` mode (`AURORA_L1_LINE=128`)
  * layers 128-byte / four-32-byte-sector L1D lines over that same 64 B beat
  * ABI: a miss issues two ordered low-then-high 64 B fill beats, `L1Req.line`
  * selects the addressed 64 B beat, per-sector MSHR merge/upgrade and
  * write-through sector invalidation/poisoning apply across all four sectors,
  * and lines remain clean (no write-back L1D). Unsupported combinations reject
  * loudly in `AuroraConfig`. The bounded v2 increment implements 2 ways,
  * per-sector valid bits, exact LRU, four MSHR fill entries (merge and
  * hit-under-miss), write-through stores and a request queue so a hit can be
  * accepted while a fill is outstanding.
  *
  * Policy and structure:
  *
  *  - 32 KiB / (64 B x 2) = 256 sets. `l1Ways` is fixed at 2 in the current
  *    increment.
  *  - Each way has two 32-byte sector-valid bits (four in the opt-in 128 B
  *    line mode). A full-line fill installs the requested sectors; the 128 B
  *    mode installs each received 64 B beat's sectors and wakes waiters whose
  *    requested sectors are covered. A read requires the sector(s) it touches
  *    to be valid. Sector hit/miss counters show the granularity.
  *  - Write-through, no write allocate: a write hit invalidates the line and
  *    forwards the store; a write miss forwards it without allocating. There
  *    is no dirty data, so evictions are clean and need no writeback.
  *  - `l1MshrEntries` (default 4) track full-line fills. A second miss to a
  *    line already covered by an MSHR merges into it; a request that hits
  *    while any fill is outstanding is served as hit-under-miss. A miss that
  *    cannot allocate an MSHR (or has no unreserved way in its set) waits and
  *    counts `mshrFull` cycles.
  *  - An in-order reply queue preserves the `L1Resp` contract (which has no
  *    request id): hits behind an older miss are serviced and buffered, then
  *    returned in request order. The external memory stream stays
  *    single-outstanding with one in-order fill/store/atomic operation at a
  *    time. A fill whose line was invalidated by a later write/atomic/flush is
  *    marked poisoned and is delivered to its original waiters but not
  *    installed, so stale data cannot survive a write.
  */
class L1D(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new L1Req(c)))
    val resp = Decoupled(new L1Resp(c))
    val mem = new AuroraMemPort(c)
    val perfClear = Input(Bool())
    /** Drop every line and block an in-flight pre-flush fill from
      * re-validating. The L1D is write-through by default, so a flush never
      * loses data; with the opt-in `l1WriteBack` option the flush drains dirty
      * lines through the memory port first and asserts `flushDone`. */
    val flush = Input(Bool())
    /** S5.4 write-back option status/completion (ports only in opt-in mode). */
    val flushBusy = if (c.l1WriteBack) Some(Output(Bool())) else None
    val flushDone = if (c.l1WriteBack) Some(Output(Bool())) else None
    val wbStats = if (c.l1WriteBack) Some(Output(new L1WbStats)) else None
    /** Cycle-accurate L1D traffic counters for the perf window (docs/perf.md).
      * `readHits` counts read requests that hit; a write hit is still
      * write-through and is counted as a memory request, not as a read hit. */
    val stats = Output(new Bundle {
      val readReqs = UInt(32.W)
      val readHits = UInt(32.W)
      val readMisses = UInt(32.W)
      val writeReqs = UInt(32.W)
      val writeHits = UInt(32.W)
      val atomicReqs = UInt(32.W)
      val memReqs = UInt(32.W)
      val memBytes = UInt(32.W)
      // G3.5 v2 sector and MSHR counters.
      val sectorReads = UInt(32.W)
      val sectorHits = UInt(32.W)
      val sectorMisses = UInt(32.W)
      val evictions = UInt(32.W)
      val mshrAllocs = UInt(32.W)
      val mshrMerges = UInt(32.W)
      val mshrFull = UInt(32.W)
      val hitUnderMiss = UInt(32.W)
      val sets = UInt(32.W)
      val ways = UInt(32.W)
      val mshrEntries = UInt(32.W)
      val sectorBytes = UInt(32.W)
      val lineBytes = UInt(32.W)
      // G3.5d opt-in sector-fill evidence (all zero when sectorFill=false).
      val sectorFillReqs = UInt(32.W)
      val sectorFillRequested = UInt(32.W)
      val sectorInstalls = UInt(32.W)
      val sectorReplays = UInt(32.W)
      val sectorPartialFills = UInt(32.W)
    })
  })

  // ------------------------------------------------------------- geometry
  val is128 = c.l1LineBytes == 128
  val lineBytes = c.l1LineBytes
  require(lineBytes == 64 || lineBytes == 128,
    "L1D line must be 64 or 128 bytes")
  val lineBits = lineBytes * 8
  val words = lineBytes / 4
  val beatBytes = c.dataBits / 8
  val beatBits = c.dataBits
  val beats = lineBytes / beatBytes
  val beatOffBits = log2Ceil(beatBytes)
  val beatWords = beatBytes / 4
  require(beats == 1 || beats == 2, "L1D supports one or two 64-byte beats")
  val sectorBytes = 32
  val sectors = lineBytes / sectorBytes
  require(sectors >= 1 && lineBytes % sectorBytes == 0,
    "L1D line must be a multiple of the 32-byte sector")
  val ways = c.l1Ways
  require(ways == 2, "the first L1D v2 increment implements 2-way assoc")
  require(c.l1Bytes % (lineBytes * ways) == 0,
    "l1Bytes must divide into lineBytes x l1Ways")
  val sets = c.l1Bytes / (lineBytes * ways)
  require(sets >= 2 && (sets & (sets - 1)) == 0,
    "l1Bytes / (lineBytes x l1Ways) must be a power of two >= 2")
  val idxBits = log2Ceil(sets)
  val offBits = log2Ceil(lineBytes)
  val sectorOffBits = log2Ceil(sectorBytes)
  val tagBits = c.addrBits - offBits - idxBits
  val wayBits = math.max(log2Ceil(ways), 1)
  val wordBits = log2Ceil(words)
  val sectorWidth = sectorBytes * 8
  val wordsPerSector = sectorBytes / 4
  val sectorIdxBits = log2Ceil(sectors)
  // G3.5d helpers: line part selection and sector-mask from a byte address.
  def mergeSectorLine(oldLine: UInt, freshLine: UInt, mask: UInt): UInt =
    Cat(Seq.tabulate(sectors) { sec =>
      val hi = (sec + 1) * sectorWidth - 1
      val lo = sec * sectorWidth
      Mux(mask(sec), freshLine(hi, lo), oldLine(hi, lo))
    }.reverse)
  def addrSectorMask(a: UInt): UInt = {
    val sel = a(sectorOffBits + sectorIdxBits - 1, sectorOffBits)
    (1.U(sectors.W) << sel)(sectors - 1, 0)
  }
  def strobeSectorMask(strb: UInt): UInt =
    VecInit(Seq.tabulate(sectors)(sec =>
      strb((sec + 1) * sectorBytes - 1, sec * sectorBytes).orR)).asUInt
  // A 128 B line write still carries the existing 64 B `lineStrb` beat, so
  // map its two local sector strobes onto the addressed 64 B half of the
  // 128 B line. Default 64 B behavior delegates to the original helper.
  def lineStrobeSectorMask(a: UInt, strb: UInt): UInt =
    if (is128) {
      val local = VecInit(Seq.tabulate(2)(sec =>
        strb((sec + 1) * sectorBytes - 1, sec * sectorBytes).orR)).asUInt
      Mux(a(beatOffBits), Cat(local, 0.U(2.W)), Cat(0.U(2.W), local))
    } else strobeSectorMask(strb)
  val fullSectorMask0 = ((1 << sectors) - 1).U(sectors.W)

  val mshrEntries = c.l1MshrEntries
  require(mshrEntries >= 2 && mshrEntries <= 8,
    "l1MshrEntries must be between 2 and 8")
  val mshrBits = math.max(log2Ceil(mshrEntries), 1)

  // Queue depths are deliberately small and bounded: the request queue holds
  // a burst while the reply head waits for an older fill, and the reply queue
  // buffers hit-under-miss completions until their turn.
  val reqDepth = 4
  val replyDepth = 8
  val opDepth = 4
  val replyBits = log2Ceil(replyDepth)
  val opTagBits = 8

  // -------------------------------------------------------------- entries
  class MshrEntry extends Bundle {
    val valid = Bool()
    val lineAddr = UInt(c.addrBits.W)
    val set = UInt(idxBits.W)
    val way = UInt(wayBits.W)
    val tag = UInt(tagBits.W)
    val poisoned = Bool()
    // G3.5d sector-fill state.
    val sectorMask = UInt(sectors.W)
    val issuedMask = UInt(sectors.W)
    val receivedMask = UInt(sectors.W)
    val poisonMask = UInt(sectors.W)
    val lineData = UInt(lineBits.W)
    val replay = Bool()
  }
  class MemOp extends Bundle {
    val kind = UInt(2.W)             // 0 fill, 1 write-through, 2 atomic
    val addr = UInt(c.addrBits.W)
    val data = UInt(c.dataBits.W)
    val strb = UInt((c.dataBits / 8).W)
    val mshrIdx = UInt(mshrBits.W)
    val sectorMask = UInt(sectors.W)
    val tag = UInt(opTagBits.W)
    val atomicOp = UInt(3.W)
    val atomicSize = UInt(2.W)
    val atomicData = UInt(64.W)
    val atomicCmp = UInt(64.W)
    val atomicSigned = Bool()
    val cachePolicy = UInt(3.W)
  }
  class ReplyEntry extends Bundle {
    val valid = Bool()
    val ready = Bool()
    val line = Bool()
    val wordIdx = UInt(wordBits.W)
    val lineData = UInt(lineBits.W)
    val wordData = UInt(64.W)
    val useWordData = Bool()
    val waitMshr = Bool()
    val mshrIdx = UInt(mshrBits.W)
    val waitOp = Bool()
    val opTag = UInt(opTagBits.W)
    val sectorMask = UInt(sectors.W)
    // 64 B beat selector for a 128 B line-mode reply; absent in default 64 B
    // builds so their RTL/ABI stay unchanged.
    val beat = if (is128) Some(Bool()) else None
  }

  // -------------------------------------------------------------- arrays
  val data = SyncReadMem(sets * ways, Vec(words, UInt(32.W)))
  val tags = RegInit(VecInit(Seq.fill(sets)(VecInit(
    Seq.fill(ways)(0.U(tagBits.W))))))
  // Per-sector valid bits: bit s is the 32-byte sector at line offset 32*s.
  val validMask = RegInit(VecInit(Seq.fill(sets)(VecInit(
    Seq.fill(ways)(0.U(sectors.W))))))
  // One LRU bit per set: the way to evict on the next allocation. A hit/refresh
  // points it at the other way.
  val lru = RegInit(VecInit(Seq.fill(sets)(0.U(wayBits.W))))
  // S5.4 opt-in write-back dirty tracking: one dirty bit per 32 B sector.
  // Remains all-zero in the default write-through build.
  val dirtyMask = RegInit(VecInit(Seq.fill(sets)(VecInit(
    Seq.fill(ways)(0.U(sectors.W))))))
  val mshrs = RegInit(VecInit(Seq.fill(mshrEntries)(
    0.U.asTypeOf(new MshrEntry))))

  // S5.4 write-back state: pending write-hit merge, dirty victim writeback,
  // and flush scan/writeback FSM. All of these are gated by c.l1WriteBack so
  // the default write-through build keeps its exact cycle behavior.
  val wbPending = RegInit(false.B)
  val wbReq = RegInit(0.U.asTypeOf(new L1Req(c)))
  val wbIdx = RegInit(0.U(idxBits.W))
  val wbWay = RegInit(0.U(wayBits.W))
  // Dirty line writer used for dirty victim eviction and for atomic/store
  // forwarding on a line that still holds dirty sectors.
  val vicActive = RegInit(false.B)
  val vicStage = RegInit(0.U(1.W)) // 0 read wait, 1 emit writeback beats
  val vicSet = RegInit(0.U(idxBits.W))
  val vicWay = RegInit(0.U(wayBits.W))
  val vicDirty = RegInit(0.U(sectors.W))
  val vicLineAddr = RegInit(0.U(c.addrBits.W))
  val vicBeatMask = RegInit(0.U(2.W))
  val vicData = RegInit(0.U(lineBits.W))
  val vicForFlush = RegInit(false.B)
  // Flush FSM: latches a flush pulse, waits for in-flight fills/ops to drain,
  // scans the array writing back every dirty line, then pulses flushDone.
  val wbFlushActive = RegInit(false.B)
  val wbFlushPending = RegInit(false.B)
  val wbFlushState = RegInit(0.U(3.W)) // 0 idle,1 waitDrain,2 scan,3 readWait,4 emit,5 drainOps,6 done
  val wbFlushIdx = RegInit(0.U((idxBits + wayBits + 1).W))
  val wbFlushData = RegInit(0.U(lineBits.W))
  val wbFlushDirty = RegInit(0.U(sectors.W))
  val wbFlushBeatMask = RegInit(0.U(2.W))
  val wbFlushAddr = RegInit(0.U(c.addrBits.W))
  val wbFlushSet = RegInit(0.U(idxBits.W))
  val wbFlushWay = RegInit(0.U(wayBits.W))
  val wbFlushDoneReg = RegInit(false.B)
  val wbMemPending = RegInit(0.U(4.W))
  val wbWriteHitCnt = RegInit(0.U(32.W))
  val wbDirtySectorCnt = RegInit(0.U(32.W))
  val wbEvictCnt = RegInit(0.U(32.W))
  val wbEvictSectorCnt = RegInit(0.U(32.W))
  val wbFlushCnt = RegInit(0.U(32.W))
  val wbFlushSectorCnt = RegInit(0.U(32.W))
  val wbReqCnt = RegInit(0.U(32.W))
  val wbBytesCnt = RegInit(0.U(32.W))
  val wbFlushDoneCnt = RegInit(0.U(32.W))

  // Request queue. Flow-through so an empty queue adds no accept latency.
  val reqQ = Module(new Queue(new L1Req(c), reqDepth, flow = true,
    hasFlush = false))
  val wbFlushBlock = c.l1WriteBack.B && (wbFlushActive || io.flush)
  reqQ.io.enq.valid := io.req.valid && !wbFlushBlock
  reqQ.io.enq.bits := io.req.bits
  io.req.ready := reqQ.io.enq.ready && !wbFlushBlock

  // Reply queue: in-order return, out-of-order completion.
  val replyValid = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyReady = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyLine = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyWordIdx = RegInit(VecInit(Seq.fill(replyDepth)(0.U(wordBits.W))))
  val replyLineData = RegInit(VecInit(Seq.fill(replyDepth)(0.U(lineBits.W))))
  val replyBeatOpt: Option[Vec[Bool]] =
    if (is128) Some(RegInit(VecInit(Seq.fill(replyDepth)(false.B)))) else None
  val replyWordData = RegInit(VecInit(Seq.fill(replyDepth)(0.U(64.W))))
  val replyUseWordData = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyWaitMshr = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyMshrIdx = RegInit(VecInit(Seq.fill(replyDepth)(0.U(mshrBits.W))))
  val replyWaitOp = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyOpTag = RegInit(VecInit(Seq.fill(replyDepth)(0.U(opTagBits.W))))
  val replySectorMask = RegInit(VecInit(Seq.fill(replyDepth)(0.U(sectors.W))))
  val replyHead = RegInit(0.U(replyBits.W))
  val replyCount = RegInit(0.U((replyBits + 1).W))
  val replySpace = replyCount < replyDepth.U
  val replyHeadValid = replyValid(replyHead)
  val replyHeadReady = replyReady(replyHead)
  val replyPop = WireDefault(false.B)

  io.resp.valid := replyHeadValid && replyHeadReady
  io.resp.bits.line := replyLine(replyHead)
  val replyLineFull = replyLineData(replyHead)
  io.resp.bits.lineData := (if (is128) {
    val rb = replyBeatOpt.get
    Mux(rb(replyHead), replyLineFull(lineBits - 1, c.dataBits),
      replyLineFull(c.dataBits - 1, 0))
  } else replyLineFull)
  val replySelectedWord = Mux(replyUseWordData(replyHead),
    replyWordData(replyHead)(31, 0),
    VecInit(Seq.tabulate(words)(i => replyLineFull(32 * i + 31,
      32 * i)))(replyWordIdx(replyHead)))
  io.resp.bits.data := replySelectedWord
  io.resp.bits.dataHi := Mux(replyUseWordData(replyHead),
    replyWordData(replyHead)(63, 32), 0.U)

  // Operation queue: fills, write-through stores and atomics are issued in
  // request-processing order onto the single external stream.
  val opQ = Module(new Queue(new MemOp, opDepth, flow = true, hasFlush = false))
  opQ.io.enq.valid := false.B
  opQ.io.enq.bits := 0.U.asTypeOf(new MemOp)
  val replayVec = VecInit((0 until mshrEntries).map(m =>
    mshrs(m).valid && mshrs(m).replay))
  val replayAny = replayVec.asUInt.orR
  val replayIdx = PriorityEncoder(replayVec).pad(mshrBits)
  // 128 B line mode: a miss tracks four 32 B sectors across two ordered
  // 64 B beats. Any MSHR with fetched-but-unissued sectors in either beat is
  // served one beat at a time (low beat first) before the request worker
  // advances, so a line's two beats stay contiguous and ordered in opQ.
  val pendingBeatVec = VecInit((0 until mshrEntries).map { m =>
    if (is128) {
      val desired = if (c.sectorFill) mshrs(m).sectorMask else fullSectorMask0
      val unissued = desired & ~mshrs(m).issuedMask & ~mshrs(m).receivedMask
      mshrs(m).valid && unissued.orR
    } else false.B
  })
  val pendingBeatAny = pendingBeatVec.asUInt.orR
  val pendingBeatIdx = PriorityEncoder(pendingBeatVec).pad(mshrBits)
  val pendingBeatSel = if (is128) {
    val m = mshrs(pendingBeatIdx)
    val desired = if (c.sectorFill) m.sectorMask else fullSectorMask0
    val unissued = desired & ~m.issuedMask & ~m.receivedMask
    (unissued & "b0011".U(4.W)) === 0.U
  } else false.B
  val pendingBeatMask = if (is128) {
    val m = mshrs(pendingBeatIdx)
    val desired = if (c.sectorFill) m.sectorMask else fullSectorMask0
    val unissued = desired & ~m.issuedMask & ~m.receivedMask
    Mux(pendingBeatSel, "b1100".U(4.W), "b0011".U(4.W)) & unissued
  } else 0.U(sectors.W)

  // ------------------------------------------------------------ request view
  val req = reqQ.io.deq.bits
  // Line address for tag/MSHR/fill use is aligned to the L1D line (64 B or
  // opt-in 128 B), including a word-mode lane address.
  val reqLineAddr = Cat(req.addr(c.addrBits - 1, offBits), 0.U(offBits.W))
  val reqIdx = reqLineAddr(offBits + idxBits - 1, offBits)
  val reqTag = reqLineAddr(c.addrBits - 1, offBits + idxBits)
  val reqWordIdx = Mux(req.line, 0.U, req.addr(offBits - 1, 2))
  val reqSector = req.addr(offBits - 1, sectorOffBits)
  val reqBeat = if (is128) req.addr(beatOffBits) else false.B
  val fullSectorMask = fullSectorMask0
  val reqSectorMask = Mux(req.line,
    if (is128) Mux(req.addr(beatOffBits), "b1100".U(4.W), "b0011".U(4.W))
    else fullSectorMask,
    (1.U(sectors.W) << reqSector))

  // A read hits when every touched sector is valid and the tag matches.
  val readHitWayVec = VecInit((0 until ways).map { w =>
    ((validMask(reqIdx)(w) & reqSectorMask) === reqSectorMask) &&
      (tags(reqIdx)(w) === reqTag)
  })
  val readHit = readHitWayVec.asUInt.orR
  val readHitWay = PriorityEncoder(readHitWayVec)
  // Writes/atomics only need an existing line to invalidate.
  val anyHitWayVec = VecInit((0 until ways).map { w =>
    validMask(reqIdx)(w).orR && (tags(reqIdx)(w) === reqTag)
  })
  val anyHit = anyHitWayVec.asUInt.orR
  val anyHitWay = PriorityEncoder(anyHitWayVec)

  // S5.4 write-back helpers: touched-sector mask and hit classification.
  val wbTouchMaskReq = if (c.l1WriteBack) {
    Mux(req.line,
      if (is128) lineStrobeSectorMask(req.addr, req.lineStrb)
      else strobeSectorMask(req.lineStrb),
      Mux(req.atomic,
        Mux(req.atomicSize === 3.U,
          addrSectorMask(req.addr) | addrSectorMask(req.addr + 7.U),
          addrSectorMask(req.addr)),
        reqSectorMask))
  } else 0.U(sectors.W)
  val wbWriteHit = c.l1WriteBack.B && req.write && !req.atomic && anyHit &&
    ((wbTouchMaskReq & ~validMask(reqIdx)(anyHitWay)) === 0.U)
  val wbDirtyHit = c.l1WriteBack.B && anyHit && !wbWriteHit &&
    (req.atomic || req.write) && dirtyMask(reqIdx)(anyHitWay).orR

  // ------------------------------------------------------------- MSHR view
  val mshrAnyValid = VecInit(mshrs.map(_.valid)).asUInt.orR
  val mshrFreeVec = VecInit(mshrs.map(m => !m.valid))
  val mshrFree = mshrFreeVec.asUInt.orR
  val mshrFreeIdx = PriorityEncoder(mshrFreeVec)
  val mshrMergeVec = VecInit(mshrs.map(m =>
    m.valid &&
      (if (is128) ((m.poisonMask & reqSectorMask) === 0.U)
       else if (c.sectorFill) !m.poisoned &&
         ((m.poisonMask & reqSectorMask) === 0.U)
       else !m.poisoned) &&
      (m.lineAddr === reqLineAddr)))
  val mshrMerge = mshrMergeVec.asUInt.orR
  val mshrMergeIdx = PriorityEncoder(mshrMergeVec)
  // A partial line already holding this tag is upgraded in place under
  // sector fill rather than evicted as a victim.
  val sameLineWayVec = VecInit((0 until ways).map(w =>
    validMask(reqIdx)(w).orR && (tags(reqIdx)(w) === reqTag)))
  val sameLinePresent = sameLineWayVec.asUInt.orR
  val sameLineWay = PriorityEncoder(sameLineWayVec).pad(wayBits)

  // Ways reserved by an in-flight fill cannot be victims for another miss.
  // Express the reserved bit as an OR over the MSHR entries to avoid a dynamic
  // write (and any combinational self-reference) into a wire vector.
  def wayReserved(w: Int): Bool =
    VecInit((0 until mshrEntries).map { m =>
      mshrs(m).valid && (mshrs(m).set === reqIdx) && (mshrs(m).way === w.U)
    }).asUInt.orR ||
      (c.l1WriteBack.B && vicActive && (vicSet === reqIdx) &&
        (vicWay === w.U))
  val victimInvalid = VecInit((0 until ways).map { w =>
    !wayReserved(w) && (validMask(reqIdx)(w) === 0.U)
  })
  val victimFree = VecInit((0 until ways).map { w => !wayReserved(w) })
  val anyVictim = victimFree.asUInt.orR
  val victimWay = Wire(UInt(wayBits.W))
  victimWay := lru(reqIdx)
  for (w <- 0 until ways) {
    when(victimInvalid(w)) { victimWay := w.U }
  }
  when(!victimFree(lru(reqIdx))) {
    for (w <- 0 until ways) {
      when(victimFree(w)) { victimWay := w.U }
    }
  }
  val victimWasValid = validMask(reqIdx)(victimWay).orR
  val sectorExisting = if (is128 || c.sectorFill) sameLinePresent else false.B
  val sectorTargetWay = Mux(sectorExisting, sameLineWay, victimWay)
  val sectorTargetReserved = VecInit((0 until ways).map(w =>
    wayReserved(w) && (sectorTargetWay === w.U))).asUInt.orR
  val targetAvailable = Mux(sectorExisting, !sectorTargetReserved, anyVictim)
  val allocEvicts = Mux(sectorExisting, false.B, victimWasValid)

  // ------------------------------------------------------------- hit path
  // A response from the external port completes an operation on this edge;
  // stall the request worker for that cycle so it cannot merge into an MSHR
  // that is being retired, or observe a line before its fill installs. In the
  // pipelined A3b build only a response addressed to a live pending entry can
  // complete an operation.
  val memRespFire = WireDefault(false.B)
  val memRespOp = WireDefault(0.U.asTypeOf(new MemOp))
  val memRespBusy = if (c.l2Pipe) memRespFire else io.mem.resp.valid
  val hitPending = RegInit(false.B)
  val hitReply = RegInit(0.U.asTypeOf(new ReplyEntry))
  val reqPresent = reqQ.io.deq.valid && !hitPending && !wbPending &&
    !memRespBusy && !(c.l1WriteBack.B && (vicActive || wbFlushActive))
  val reqIsRead = !req.write && !req.atomic
  val isReadHit = reqIsRead && readHit
  val needMshr = reqIsRead && !readHit && !mshrMerge
  // Avoid a same-cycle push and pop: the simple single-pointer reply queue
  // would otherwise have to reconcile two `replyCount` writers.
  val followStall =
    if (is128) pendingBeatAny
    else if (c.sectorFill) replayAny
    else false.B
  val canProcess = reqPresent && replySpace && !replyPop && !followStall
  val canEnqOp = opQ.io.enq.ready
  val victimDirtyNow = if (c.l1WriteBack)
    dirtyMask(reqIdx)(sectorTargetWay) else 0.U(sectors.W)
  val needVictimWb = c.l1WriteBack.B && needMshr && !mshrMerge &&
    targetAvailable && !sectorExisting && victimWasValid &&
    victimDirtyNow.orR && canEnqOp
  val canAlloc = needMshr && mshrFree && targetAvailable && canEnqOp &&
    !needVictimWb

  // Single synchronous data-array read port. Only a hit uses it; the result is
  // consumed in the following cycle when the hit reply is pushed.
  val readAddr = WireDefault(0.U(log2Ceil(sets * ways).W))
  when(canProcess && isReadHit) {
    readAddr := reqIdx * ways.U + readHitWay
  }
  val rdata = data.read(readAddr)
  val rdataLine = rdata.asUInt

  // S5.4 write-hit merge wires (computed from the registered request and the
  // synchronous data-array read result of the previous cycle).
  val wbByteOff = wbReq.addr(offBits - 1, 0)
  val wbDataWide: UInt = if (is128) {
    Mux(wbReq.line,
      Mux(wbReq.addr(beatOffBits),
        Cat(wbReq.lineData, 0.U((lineBits - c.dataBits).W)),
        Cat(0.U((lineBits - c.dataBits).W), wbReq.lineData)),
      (wbReq.data.pad(lineBits) << (wbByteOff * 8.U))(lineBits - 1, 0))
  } else {
    Mux(wbReq.line, wbReq.lineData,
      (wbReq.data.pad(lineBits) << (wbByteOff * 8.U))(lineBits - 1, 0))
  }
  val wbStrbWide: UInt = if (is128) {
    Mux(wbReq.line,
      Mux(wbReq.addr(beatOffBits),
        Cat(wbReq.lineStrb, 0.U((lineBytes / 2).W)),
        Cat(0.U((lineBytes / 2).W), wbReq.lineStrb)),
      (wbReq.strb.pad(lineBytes) << wbByteOff)(lineBytes - 1, 0))
  } else {
    Mux(wbReq.line, wbReq.lineStrb,
      (wbReq.strb.pad(lineBytes) << wbByteOff)(lineBytes - 1, 0))
  }
  val wbMerged: UInt = Cat(Seq.tabulate(words) { w =>
    Cat(Seq.tabulate(4) { b =>
      val i = w * 4 + b
      Mux(wbStrbWide(i), wbDataWide(8 * i + 7, 8 * i),
        rdataLine(8 * i + 7, 8 * i))
    }.reverse)
  }.reverse)
  val wbTouchMaskWide: UInt = VecInit(Seq.tabulate(sectors) { sec =>
    wbStrbWide((sec + 1) * sectorBytes - 1, sec * sectorBytes).orR
  }).asUInt
  val wbPush = wbPending && replySpace && !replyPop && !memRespBusy

  // Helper to launch a dirty-line writeback (victim eviction or dirty
  // store/atomic forwarding). The reads/writes are registered and serialized
  // with the request worker by `vicActive`.
  def startVictimWb(setIdx: UInt, wayIdx: UInt, dirty: UInt,
                    lineAddr: UInt): Unit = {
    val lowDirty = if (sectors >= 2) dirty(1, 0).orR else false.B
    val highDirty = if (is128) dirty(3, 2).orR else false.B
    vicActive := true.B
    vicStage := 0.U
    vicSet := setIdx
    vicWay := wayIdx
    vicDirty := dirty
    vicLineAddr := lineAddr
    vicBeatMask := (if (is128) Cat(highDirty, lowDirty)
      else Cat(0.U(1.W), lowDirty))
    vicData := 0.U
    vicForFlush := false.B
    readAddr := (setIdx * ways.U + wayIdx)
  }

  // Combinational template for the reply produced by this cycle's worker.
  val curReply = WireDefault(0.U.asTypeOf(new ReplyEntry))
  if (is128) { curReply.beat.get := reqBeat }
  val nextOpTag = RegInit(0.U(opTagBits.W))
  val reqPop = WireDefault(false.B)
  reqQ.io.deq.ready := reqPop
  when(canProcess) {
    when(isReadHit) {
      // Start the data-array read; the reply is pushed next cycle.
      curReply.valid := true.B
      curReply.ready := true.B
      curReply.line := req.line
      curReply.wordIdx := reqWordIdx
      curReply.sectorMask := reqSectorMask
      hitReply := curReply
      lru(reqIdx) := Mux(readHitWay === 0.U, 1.U, 0.U)
      hitPending := true.B
      reqPop := true.B
    }.elsewhen(c.l1WriteBack.B && req.write && !req.atomic && wbWriteHit) {
      // S5.4 write-back write hit: read the line, merge bytes and mark the
      // touched sectors dirty next cycle; no external memory request.
      readAddr := reqIdx * ways.U + anyHitWay
      wbReq := req
      wbIdx := reqIdx
      wbWay := anyHitWay
      wbPending := true.B
      wbWriteHitCnt := wbWriteHitCnt + 1.U
      lru(reqIdx) := Mux(anyHitWay === 0.U, 1.U, 0.U)
      reqPop := true.B
    }.elsewhen(reqIsRead) {
      // Read miss: merge into an existing fill or allocate a new MSHR. The
      // reply is pushed below and marked ready when the fill returns.
      when(needVictimWb) {
        val victimLineAddr = Cat(tags(reqIdx)(sectorTargetWay), reqIdx,
          0.U(offBits.W))
        startVictimWb(reqIdx, sectorTargetWay, victimDirtyNow,
          victimLineAddr)
      }.elsewhen(mshrMerge || canAlloc) {
        val target = Mux(mshrMerge, mshrMergeIdx, mshrFreeIdx)
        when(!mshrMerge) {
          // Reserve the victim way immediately so a second miss in the set
          // cannot pick the same way before the fill returns.
          val initDesired = if (is128) {
            if (c.sectorFill) reqSectorMask else fullSectorMask
          } else reqSectorMask
          val initBeatSel = if (is128) {
            (initDesired & "b0011".U(4.W)) === 0.U
          } else false.B
          val initBeatMask = if (is128) {
            Mux(initBeatSel, "b1100".U(4.W), "b0011".U(4.W)) & initDesired
          } else reqSectorMask
          mshrs(target).valid := true.B
          mshrs(target).lineAddr := reqLineAddr
          mshrs(target).set := reqIdx
          mshrs(target).way := sectorTargetWay
          mshrs(target).tag := reqTag
          mshrs(target).poisoned := false.B
          mshrs(target).sectorMask := initDesired
          mshrs(target).issuedMask := (if (is128) initBeatMask else 0.U)
          mshrs(target).receivedMask := 0.U
          mshrs(target).poisonMask := 0.U
          mshrs(target).lineData := 0.U
          mshrs(target).replay := false.B
          if (is128) {
            when(!sameLinePresent) {
              validMask(reqIdx)(sectorTargetWay) := 0.U
            }
          } else if (c.sectorFill) {
            when(sameLinePresent) {
              // Upgrade the partial line in place; preserve its valid sectors.
            }.otherwise {
              validMask(reqIdx)(sectorTargetWay) := 0.U
            }
          } else {
            validMask(reqIdx)(sectorTargetWay) := 0.U
          }
          lru(reqIdx) := Mux(sectorTargetWay === 0.U, 1.U, 0.U)
          opQ.io.enq.valid := true.B
          opQ.io.enq.bits.kind := 0.U
          opQ.io.enq.bits.addr := (if (is128)
            reqLineAddr + Mux(initBeatSel, beatBytes.U(c.addrBits.W),
              0.U(c.addrBits.W))
            else reqLineAddr)
          opQ.io.enq.bits.data := 0.U
          opQ.io.enq.bits.strb := 0.U
          opQ.io.enq.bits.mshrIdx := target
          opQ.io.enq.bits.sectorMask := initBeatMask
          opQ.io.enq.bits.tag := 0.U
          opQ.io.enq.bits.atomicOp := 0.U
          opQ.io.enq.bits.atomicSize := 0.U
          opQ.io.enq.bits.atomicData := 0.U
          opQ.io.enq.bits.atomicCmp := 0.U
          opQ.io.enq.bits.atomicSigned := false.B
          opQ.io.enq.bits.cachePolicy := req.cachePolicy
        }.otherwise {
          if (is128) {
            mshrs(target).sectorMask := mshrs(target).sectorMask | reqSectorMask
          } else if (c.sectorFill) {
            mshrs(target).sectorMask := mshrs(target).sectorMask | reqSectorMask
          }
        }
        curReply.valid := true.B
        curReply.line := req.line
        curReply.wordIdx := reqWordIdx
        curReply.waitMshr := true.B
        curReply.mshrIdx := target
        curReply.sectorMask := reqSectorMask
        reqPop := true.B
      }
    }.otherwise {
      // Write-through store or uncached atomic: invalidate the line and any
      // in-flight fill for it, then enqueue the external operation. In
      // write-back mode a line holding dirty sectors is written back first.
      when(c.l1WriteBack.B && wbDirtyHit) {
        val hitLineAddr = Cat(tags(reqIdx)(anyHitWay), reqIdx, 0.U(offBits.W))
        startVictimWb(reqIdx, anyHitWay, dirtyMask(reqIdx)(anyHitWay),
          hitLineAddr)
      }.elsewhen(canEnqOp) {
        val writeTouchMask128 = if (is128) {
          Mux(req.line, lineStrobeSectorMask(req.addr, req.lineStrb),
            Mux(req.atomic,
              Mux(req.atomicSize === 3.U,
                addrSectorMask(req.addr) | addrSectorMask(req.addr + 7.U),
                addrSectorMask(req.addr)),
              reqSectorMask))
        } else 0.U(sectors.W)
        if (is128) {
          // 128 B line mode keeps write-through/no-write-allocate behavior
          // but invalidates/poisons only the touched 32 B sector(s) so
          // untouched sectors remain valid and clean.
          when(anyHit) {
            validMask(reqIdx)(anyHitWay) :=
              validMask(reqIdx)(anyHitWay) & ~writeTouchMask128
            dirtyMask(reqIdx)(anyHitWay) :=
              dirtyMask(reqIdx)(anyHitWay) & ~writeTouchMask128
          }
          for (m <- 0 until mshrEntries) {
            when(mshrs(m).valid && (mshrs(m).lineAddr === reqLineAddr)) {
              mshrs(m).poisoned := true.B
              mshrs(m).poisonMask := mshrs(m).poisonMask | writeTouchMask128
            }
          }
        } else if (c.sectorFill) {
          val touchMask = Mux(req.line, strobeSectorMask(req.lineStrb),
            Mux(req.atomic,
              Mux(req.atomicSize === 3.U,
                addrSectorMask(req.addr) | addrSectorMask(req.addr + 7.U),
                addrSectorMask(req.addr)),
              reqSectorMask))
          when(anyHit) {
            validMask(reqIdx)(anyHitWay) :=
              validMask(reqIdx)(anyHitWay) & ~touchMask
            dirtyMask(reqIdx)(anyHitWay) :=
              dirtyMask(reqIdx)(anyHitWay) & ~touchMask
          }
          for (m <- 0 until mshrEntries) {
            when(mshrs(m).valid && (mshrs(m).lineAddr === reqLineAddr)) {
              mshrs(m).poisoned := true.B
              mshrs(m).poisonMask := mshrs(m).poisonMask | touchMask
            }
          }
        } else {
          when(anyHit) {
            validMask(reqIdx)(anyHitWay) := 0.U
            dirtyMask(reqIdx)(anyHitWay) := 0.U
          }
          for (m <- 0 until mshrEntries) {
            when(mshrs(m).valid && (mshrs(m).lineAddr === reqLineAddr)) {
              mshrs(m).poisoned := true.B
            }
          }
        }
        opQ.io.enq.valid := true.B
        opQ.io.enq.bits.kind := Mux(req.atomic, 2.U, 1.U)
        opQ.io.enq.bits.addr := req.addr
        opQ.io.enq.bits.data := Mux(req.line, req.lineData,
          req.data.pad(c.dataBits))
        opQ.io.enq.bits.strb := Mux(req.line, req.lineStrb,
          req.strb.pad(c.dataBits / 8))
        opQ.io.enq.bits.mshrIdx := 0.U
        opQ.io.enq.bits.sectorMask :=
          (if (is128) writeTouchMask128 else 0.U)
        opQ.io.enq.bits.tag := nextOpTag
        opQ.io.enq.bits.atomicOp := req.atomicOp
        opQ.io.enq.bits.atomicSize := req.atomicSize
        opQ.io.enq.bits.atomicData := req.atomicData
        opQ.io.enq.bits.atomicCmp := req.atomicCmp
        opQ.io.enq.bits.atomicSigned := req.atomicSigned
        opQ.io.enq.bits.cachePolicy := req.cachePolicy
        curReply.valid := true.B
        curReply.line := req.line
        curReply.wordIdx := reqWordIdx
        curReply.useWordData := req.atomic
        curReply.waitOp := true.B
        curReply.opTag := nextOpTag
        curReply.sectorMask := reqSectorMask
        nextOpTag := nextOpTag + 1.U
        reqPop := true.B
      }
    }
  }

  if (is128) {
    // Issue the next low-to-high 64 B beat for an MSHR with unissued sectors.
    // The worker is stalled while any beat is pending, keeping the two beats
    // of a line contiguous/ordered and providing bounded backpressure when
    // opQ is full. Do not enqueue a follow-up beat in the same cycle as a
    // memory response so the response's received/issued update has a single
    // writer per MSHR register.
    when(pendingBeatAny && !memRespBusy && opQ.io.enq.ready &&
         !(c.l1WriteBack.B && (vicActive || wbFlushActive))) {
      opQ.io.enq.valid := true.B
      opQ.io.enq.bits := 0.U.asTypeOf(new MemOp)
      opQ.io.enq.bits.kind := 0.U
      opQ.io.enq.bits.addr := mshrs(pendingBeatIdx).lineAddr +
        Mux(pendingBeatSel, beatBytes.U(c.addrBits.W), 0.U(c.addrBits.W))
      opQ.io.enq.bits.mshrIdx := pendingBeatIdx
      opQ.io.enq.bits.sectorMask := pendingBeatMask
      mshrs(pendingBeatIdx).issuedMask :=
        mshrs(pendingBeatIdx).issuedMask | pendingBeatMask
    }
  } else if (c.sectorFill) {
    // Follow-up fill for sectors that arrived after the in-flight fill was
    // issued. Bound: at most one replay op waits in opQ per MSHR.
    when(replayAny && opQ.io.enq.ready &&
         !(c.l1WriteBack.B && (vicActive || wbFlushActive))) {
      opQ.io.enq.valid := true.B
      opQ.io.enq.bits := 0.U.asTypeOf(new MemOp)
      opQ.io.enq.bits.kind := 0.U
      opQ.io.enq.bits.addr := mshrs(replayIdx).lineAddr
      opQ.io.enq.bits.mshrIdx := replayIdx
      opQ.io.enq.bits.sectorMask :=
        mshrs(replayIdx).sectorMask & ~mshrs(replayIdx).receivedMask
      mshrs(replayIdx).replay := false.B
    }
  }

  // Push a hit reply the cycle after its data-array read.
  val pushHit = hitPending && replySpace && !replyPop
  when(pushHit) { hitPending := false.B }

  // One enqueue site for the reply array: a miss/store/atomic reply from the
  // worker, or a completed hit reply. They are mutually exclusive because the
  // worker is stalled while a hit is pending.
  val replyPush = WireDefault(false.B)
  val replyPushBits = WireDefault(0.U.asTypeOf(new ReplyEntry))
  val wbBlockedResp = c.l1WriteBack.B &&
    ((req.write && !req.atomic && wbWriteHit) || wbDirtyHit)
  when(canProcess && !isReadHit &&
       ((reqIsRead && !readHit && !needVictimWb && (mshrMerge || canAlloc)) ||
        (!reqIsRead && !wbBlockedResp && canEnqOp))) {
    replyPush := true.B
    replyPushBits := curReply
  }
  when(pushHit) {
    replyPush := true.B
    replyPushBits := hitReply
    replyPushBits.lineData := rdata.asUInt
  }
  when(wbPush) {
    replyPush := true.B
    val wr = WireDefault(0.U.asTypeOf(new ReplyEntry))
    wr.valid := true.B
    wr.ready := true.B
    wr.line := wbReq.line
    wr.wordIdx := Mux(wbReq.line, 0.U, wbReq.addr(offBits - 1, 2))
    wr.sectorMask := wbTouchMaskWide
    if (is128) { wr.beat.get := wbReq.addr(beatOffBits) }
    replyPushBits := wr
    wbPending := false.B
    data.write(wbIdx * ways.U + wbWay,
      VecInit(Seq.tabulate(words)(w => wbMerged(32 * w + 31, 32 * w))),
      (0 until words).map(_ => true.B))
    dirtyMask(wbIdx)(wbWay) := dirtyMask(wbIdx)(wbWay) | wbTouchMaskWide
    wbDirtySectorCnt := wbDirtySectorCnt +
      PopCount(wbTouchMaskWide & ~dirtyMask(wbIdx)(wbWay)).pad(32)
  }

  // --------------------------------------------------------- memory engine
  val opDeq = opQ.io.deq
  val memFire = io.mem.req.fire
  val fillSendMask = opDeq.bits.sectorMask |
    (mshrs(opDeq.bits.mshrIdx).sectorMask &
      ~mshrs(opDeq.bits.mshrIdx).receivedMask)
  if (!is128 && c.sectorFill) {
    when(memFire && (opDeq.bits.kind === 0.U)) {
      mshrs(opDeq.bits.mshrIdx).issuedMask := fillSendMask
    }
  }

  io.mem.req.bits.write := opDeq.bits.kind === 1.U
  io.mem.req.bits.addr := opDeq.bits.addr
  io.mem.req.bits.data := opDeq.bits.data
  io.mem.req.bits.strb := opDeq.bits.strb
  io.mem.req.bits.atomic := opDeq.bits.kind === 2.U
  io.mem.req.bits.atomicOp := opDeq.bits.atomicOp
  io.mem.req.bits.atomicSize := opDeq.bits.atomicSize
  io.mem.req.bits.atomicData := opDeq.bits.atomicData
  io.mem.req.bits.atomicCmp := opDeq.bits.atomicCmp
  io.mem.req.bits.atomicSigned := opDeq.bits.atomicSigned
  // G3.5d: fills carry the current MSHR sector mask (union of coalesced
  // same-line requests); writes/atomics carry their touched sectors. With the
  // feature disabled the legacy full-line mask is sent.
  io.mem.req.bits.sectorMask := (if (is128) {
    if (c.sectorFill) {
      val lineMask = opDeq.bits.sectorMask
      Mux(opDeq.bits.addr(beatOffBits), lineMask(3, 2), lineMask(1, 0))
    } else MemSector.full(c)
  } else if (c.sectorFill)
    Mux(opDeq.bits.kind === 0.U, fillSendMask,
      Mux(opDeq.bits.kind === 1.U, strobeSectorMask(opDeq.bits.strb),
        addrSectorMask(opDeq.bits.addr + Mux(opDeq.bits.atomicSize === 3.U,
          7.U, 0.U)) | addrSectorMask(opDeq.bits.addr)))
  else MemSector.full(c))
  io.mem.req.bits.cachePolicy := opDeq.bits.cachePolicy
  opQ.io.deq.ready := memFire

  if (c.l2Pipe) {
    // A3b: up to four operations may be outstanding on the L1D memory port.
    // The pending slot index is carried in the request id and returned with
    // the response; the arbiter/L2 preserve it end to end.
    val pendDepth = 4
    val pendBits = log2Ceil(pendDepth)
    val pendValid = RegInit(VecInit(Seq.fill(pendDepth)(false.B)))
    val pendOp = RegInit(VecInit(
      Seq.fill(pendDepth)(0.U.asTypeOf(new MemOp))))
    val freeVec = VecInit(pendValid.map(!_))
    val freeAny = freeVec.asUInt.orR
    val freeIdx = PriorityEncoder(freeVec).pad(pendBits)
    val respSlot = io.mem.resp.bits.id(pendBits - 1, 0)
    val respMatch = pendValid(respSlot) && io.mem.resp.valid
    io.mem.req.valid := freeAny && opDeq.valid
    io.mem.req.bits.id := freeIdx.pad(4)
    io.mem.resp.ready := pendValid(respSlot)
    memRespFire := respMatch
    memRespOp := pendOp(respSlot)
    when(memFire) {
      pendValid(freeIdx) := true.B
      pendOp(freeIdx) := opDeq.bits
    }
    when(respMatch) {
      pendValid(respSlot) := false.B
    }
  } else {
    val memBusy = RegInit(false.B)
    val memOp = RegInit(0.U.asTypeOf(new MemOp))
    io.mem.req.valid := !memBusy && opDeq.valid
    io.mem.req.bits.id := 0.U
    io.mem.resp.ready := memBusy
    when(memFire) {
      memBusy := true.B
      memOp := opDeq.bits
    }
    memRespFire := memBusy && io.mem.resp.valid
    memRespOp := memOp
    when(memRespFire) { memBusy := false.B }
  }

  val fillWords = VecInit(Seq.tabulate(beatWords)(i =>
    io.mem.resp.bits.data(32 * i + 31, 32 * i)))
  when(memRespFire) {
    when(memRespOp.kind === 0.U) {
      // Fill: install requested sectors unless a later invalidate poisoned it.
      val idx = memRespOp.mshrIdx
      val set = mshrs(idx).set
      val way = mshrs(idx).way
      if (is128) {
        // One ordered 64 B beat of a 128 B line fill. The beat address bit
        // selects the low/high half of the four-sector line; the 2-bit
        // response mask maps to the corresponding line sector bits. Received
        // sectors are merged into the full 128 B line and wake every waiter
        // whose requested sectors are now covered. Poisoned sectors are
        // delivered to the original waiters but never installed.
        val beat = memRespOp.addr(beatOffBits)
        val returnedLocal = Mux(io.mem.resp.bits.sectorMask.orR,
          io.mem.resp.bits.sectorMask, "b11".U(2.W))
        val returnedLine = Mux(beat, Cat(returnedLocal, 0.U(2.W)),
          Cat(0.U(2.W), returnedLocal))
        val respMask = returnedLine & memRespOp.sectorMask
        val beatData = io.mem.resp.bits.data
        val freshLine = Mux(beat,
          Cat(beatData, 0.U((lineBits - beatBits).W)),
          Cat(0.U((lineBits - beatBits).W), beatData))
        val mergedData = mergeSectorLine(mshrs(idx).lineData,
          freshLine, respMask)
        val received = mshrs(idx).receivedMask | respMask
        val installMask = respMask & ~mshrs(idx).poisonMask
        when(installMask.orR) {
          val beatWordsVec = VecInit(Seq.tabulate(beatWords)(i =>
            beatData(32 * i + 31, 32 * i)))
          val fillWordsLine = VecInit(Seq.tabulate(words) { i =>
            if (i < beatWords) {
              Mux(beat, 0.U(32.W), beatWordsVec(i))
            } else {
              Mux(beat, beatWordsVec(i - beatWords), 0.U(32.W))
            }
          })
          data.write(set * ways.U + way, fillWordsLine,
            (0 until words).map(i => installMask(i / wordsPerSector)))
          tags(set)(way) := mshrs(idx).tag
          validMask(set)(way) := validMask(set)(way) | installMask
          dirtyMask(set)(way) := dirtyMask(set)(way) & ~installMask
          lru(set) := Mux(way === 0.U, 1.U, 0.U)
        }
        for (i <- 0 until replyDepth) {
          when(replyValid(i) && !replyReady(i) && replyWaitMshr(i) &&
               (replyMshrIdx(i) === idx) &&
               ((replySectorMask(i) & ~received) === 0.U)) {
            replyLineData(i) := mergedData
            replyReady(i) := true.B
          }
        }
        mshrs(idx).receivedMask := received
        mshrs(idx).lineData := mergedData
        mshrs(idx).issuedMask :=
          mshrs(idx).issuedMask & ~memRespOp.sectorMask
        val desired = if (c.sectorFill) mshrs(idx).sectorMask
          else fullSectorMask
        val remaining = desired & ~received
        when(remaining === 0.U) {
          mshrs(idx).valid := false.B
          mshrs(idx).replay := false.B
        }
      } else if (c.sectorFill) {
        val returnedMask = Mux(io.mem.resp.bits.sectorMask.orR,
          io.mem.resp.bits.sectorMask, MemSector.full(c))
        val respMask = returnedMask & mshrs(idx).issuedMask
        val mergedData = mergeSectorLine(mshrs(idx).lineData,
          io.mem.resp.bits.data, respMask)
        val received = mshrs(idx).receivedMask | respMask
        val installMask = respMask & ~mshrs(idx).poisonMask
        when(installMask.orR) {
          data.write(set * ways.U + way, fillWords,
            (0 until words).map(i => installMask(i / wordsPerSector)))
          tags(set)(way) := mshrs(idx).tag
          validMask(set)(way) := validMask(set)(way) | installMask
          dirtyMask(set)(way) := dirtyMask(set)(way) & ~installMask
          lru(set) := Mux(way === 0.U, 1.U, 0.U)
        }
        for (i <- 0 until replyDepth) {
          when(replyValid(i) && !replyReady(i) && replyWaitMshr(i) &&
               (replyMshrIdx(i) === idx) &&
               ((replySectorMask(i) & ~received) === 0.U)) {
            replyLineData(i) := mergedData
            replyReady(i) := true.B
          }
        }
        mshrs(idx).receivedMask := received
        mshrs(idx).lineData := mergedData
        val remaining = mshrs(idx).sectorMask & ~received
        when(remaining === 0.U) {
          mshrs(idx).valid := false.B
          mshrs(idx).replay := false.B
        }.otherwise {
          mshrs(idx).replay := true.B
        }
      } else {
        when(!mshrs(idx).poisoned) {
          data.write(set * ways.U + way, fillWords)
          tags(set)(way) := mshrs(idx).tag
          validMask(set)(way) := fullSectorMask
          dirtyMask(set)(way) := 0.U
          lru(set) := Mux(way === 0.U, 1.U, 0.U)
        }
        for (i <- 0 until replyDepth) {
          when(replyValid(i) && !replyReady(i) && replyWaitMshr(i) &&
               (replyMshrIdx(i) === idx)) {
            replyLineData(i) := io.mem.resp.bits.data
            replyReady(i) := true.B
          }
        }
        mshrs(idx).valid := false.B
      }
    }.otherwise {
      for (i <- 0 until replyDepth) {
        when(replyValid(i) && !replyReady(i) && replyWaitOp(i) &&
             (replyOpTag(i) === memRespOp.tag)) {
          replyReady(i) := true.B
          when(memRespOp.kind === 2.U) {
            replyWordData(i) := io.mem.resp.bits.data(63, 0)
          }
        }
      }
    }
  }

  // ------------------------------------------------------------- S5.4 writeback engine
  // Track external operations in flight so flush and drain can wait for all
  // writebacks to complete before reporting completion.
  when(memFire && !memRespFire) {
    wbMemPending := wbMemPending + 1.U
  }.elsewhen(memRespFire && !memFire && wbMemPending =/= 0.U) {
    wbMemPending := wbMemPending - 1.U
  }

  def dirtyStrobeFor(secMask: UInt, beat: Bool): UInt = {
    val pair: UInt = if (is128) {
      Mux(beat, secMask(3, 2), secMask(1, 0))
    } else secMask
    // 64-byte beat: two 32-byte sectors.
    Cat(Seq.tabulate(64) { i => pair(i / 32) }.reverse)
  }

  when(vicActive) {
    when(vicStage === 0.U) {
      vicData := rdataLine
      vicStage := 1.U
    }.otherwise {
      val beatNow = PriorityEncoder(vicBeatMask).pad(1)
      val beatLow = beatNow === 0.U
      val beatData: UInt = if (is128)
        Mux(beatLow, vicData(c.dataBits - 1, 0),
          vicData(lineBits - 1, c.dataBits))
      else vicData(c.dataBits - 1, 0)
      val beatStrb = dirtyStrobeFor(vicDirty, beatNow =/= 0.U)
      val beatAddr = vicLineAddr +
        Mux(beatLow, 0.U(c.addrBits.W),
          beatBytes.U(c.addrBits.W))
      val followEnqBusy = if (is128) (pendingBeatAny && !memRespBusy)
        else if (c.sectorFill) replayAny else false.B
      when(opQ.io.enq.ready && !followEnqBusy) {
        opQ.io.enq.valid := true.B
        opQ.io.enq.bits := 0.U.asTypeOf(new MemOp)
        opQ.io.enq.bits.kind := 1.U
        opQ.io.enq.bits.addr := beatAddr
        opQ.io.enq.bits.data := beatData
        opQ.io.enq.bits.strb := beatStrb
        opQ.io.enq.bits.tag := nextOpTag
        opQ.io.enq.bits.cachePolicy := 0.U
        nextOpTag := nextOpTag + 1.U
        wbReqCnt := wbReqCnt + 1.U
        wbBytesCnt := wbBytesCnt + PopCount(beatStrb).pad(32)
        val beatBit = Mux(beatNow === 0.U, 1.U(2.W), 2.U(2.W))
        val nextMask = vicBeatMask & ~beatBit
        when(nextMask === 0.U) {
          validMask(vicSet)(vicWay) := 0.U
          dirtyMask(vicSet)(vicWay) := 0.U
          vicActive := false.B
          when(vicForFlush) {
            wbFlushCnt := wbFlushCnt + 1.U
            wbFlushSectorCnt := wbFlushSectorCnt +
              PopCount(vicDirty).pad(32)
            wbFlushIdx := wbFlushIdx + 1.U
            wbFlushState := 2.U
          }.otherwise {
            wbEvictCnt := wbEvictCnt + 1.U
            wbEvictSectorCnt := wbEvictSectorCnt + PopCount(vicDirty).pad(32)
          }
        }.otherwise {
          vicBeatMask := nextMask
        }
      }
    }
  }

  wbFlushDoneReg := false.B
  when(c.l1WriteBack.B) {
    when(io.flush && !wbFlushActive) {
      wbFlushActive := true.B
      wbFlushState := 1.U
      wbFlushIdx := 0.U
      for (m <- 0 until mshrEntries) {
        when(mshrs(m).valid) {
          mshrs(m).poisoned := true.B
          mshrs(m).poisonMask := fullSectorMask
        }
      }
    }
    switch(wbFlushState) {
      is(1.U) { // waitDrain
        when(!mshrAnyValid && !wbPending && !vicActive && !hitPending &&
             !opQ.io.deq.valid && wbMemPending === 0.U) {
          wbFlushState := 2.U
          wbFlushIdx := 0.U
        }
      }
      is(2.U) { // scan
        when(wbFlushIdx >= (sets * ways).U) {
          wbFlushState := 5.U
        }.otherwise {
          val flat = wbFlushIdx
          val wSet = (flat >> wayBits)(idxBits - 1, 0)
          val wWay = flat(wayBits - 1, 0)
          val vmask = validMask(wSet)(wWay)
          val dmask = dirtyMask(wSet)(wWay)
          when(vmask.orR && dmask.orR) {
            val wLineAddr = Cat(tags(wSet)(wWay), wSet, 0.U(offBits.W))
            startVictimWb(wSet, wWay, dmask, wLineAddr)
            vicForFlush := true.B
            wbFlushState := 4.U
          }.otherwise {
            when(vmask.orR) {
              validMask(wSet)(wWay) := 0.U
              dirtyMask(wSet)(wWay) := 0.U
            }
            wbFlushIdx := wbFlushIdx + 1.U
          }
        }
      }
      is(4.U) { // waitVic
        when(!vicActive) {
          // victim engine already advanced wbFlushIdx and returned to scan
        }
      }
      is(5.U) { // drainOps
        when(!mshrAnyValid && !wbPending && !vicActive &&
             !opQ.io.deq.valid && wbMemPending === 0.U) {
          wbFlushActive := false.B
          wbFlushState := 0.U
          wbFlushDoneReg := true.B
          wbFlushDoneCnt := wbFlushDoneCnt + 1.U
        }
      }
      is(0.U) {}
      is(3.U) {}
      is(6.U) {}
    }
  }

  // ------------------------------------------------------------- flush
  if (!c.l1WriteBack) {
    when(io.flush) {
      for (s <- 0 until sets) {
        for (w <- 0 until ways) { validMask(s)(w) := 0.U }
      }
      for (m <- 0 until mshrEntries) {
        when(mshrs(m).valid) {
          mshrs(m).poisoned := true.B
          mshrs(m).poisonMask := fullSectorMask
        }
      }
    }
  } else {
    io.flushBusy.get := wbFlushActive
    io.flushDone.get := wbFlushDoneReg
  }

  // ---------------------------------------------------------- reply array
  when(io.resp.fire) {
    replyPop := true.B
    replyValid(replyHead) := false.B
    replyReady(replyHead) := false.B
    replyHead := replyHead + 1.U
    replyCount := replyCount - 1.U
  }
  when(replyPush) {
    val tail = (replyHead +& replyCount)(replyBits - 1, 0)
    replyValid(tail) := true.B
    replyReady(tail) := replyPushBits.ready
    replyLine(tail) := replyPushBits.line
    replyWordIdx(tail) := replyPushBits.wordIdx
    replyLineData(tail) := replyPushBits.lineData
    replyWordData(tail) := replyPushBits.wordData
    replyUseWordData(tail) := replyPushBits.useWordData
    replyWaitMshr(tail) := replyPushBits.waitMshr
    replyMshrIdx(tail) := replyPushBits.mshrIdx
    replyWaitOp(tail) := replyPushBits.waitOp
    replyOpTag(tail) := replyPushBits.opTag
    replySectorMask(tail) := replyPushBits.sectorMask
    if (is128) { replyBeatOpt.get(tail) := replyPushBits.beat.get }
    replyCount := replyCount + 1.U
  }

  // ------------------------------------------------------------ counters
  val stReadReqs = RegInit(0.U(32.W))
  val stReadHits = RegInit(0.U(32.W))
  val stReadMisses = RegInit(0.U(32.W))
  val stWriteReqs = RegInit(0.U(32.W))
  val stWriteHits = RegInit(0.U(32.W))
  val stAtomicReqs = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemBytes = RegInit(0.U(32.W))
  val stSectorReads = RegInit(0.U(32.W))
  val stSectorHits = RegInit(0.U(32.W))
  val stSectorMisses = RegInit(0.U(32.W))
  val stEvictions = RegInit(0.U(32.W))
  val stMshrAllocs = RegInit(0.U(32.W))
  val stMshrMerges = RegInit(0.U(32.W))
  val stMshrFull = RegInit(0.U(32.W))
  val stHitUnderMiss = RegInit(0.U(32.W))
  val stSectorFillReqs = RegInit(0.U(32.W))
  val stSectorFillRequested = RegInit(0.U(32.W))
  val stSectorInstalls = RegInit(0.U(32.W))
  val stSectorReplays = RegInit(0.U(32.W))
  val stSectorPartialFills = RegInit(0.U(32.W))
  when(io.perfClear) {
    stReadReqs := 0.U
    stReadHits := 0.U
    stReadMisses := 0.U
    stWriteReqs := 0.U
    stWriteHits := 0.U
    stAtomicReqs := 0.U
    stMemReqs := 0.U
    stMemBytes := 0.U
    stSectorReads := 0.U
    stSectorHits := 0.U
    stSectorMisses := 0.U
    stEvictions := 0.U
    stMshrAllocs := 0.U
    stMshrMerges := 0.U
    stMshrFull := 0.U
    stHitUnderMiss := 0.U
    stSectorFillReqs := 0.U
    stSectorFillRequested := 0.U
    stSectorInstalls := 0.U
    stSectorReplays := 0.U
    stSectorPartialFills := 0.U
  }.otherwise {
    when(io.req.fire) {
      when(io.req.bits.atomic) { stAtomicReqs := stAtomicReqs + 1.U }
        .elsewhen(io.req.bits.write) { stWriteReqs := stWriteReqs + 1.U }
        .otherwise { stReadReqs := stReadReqs + 1.U }
    }
    // Hit/miss/sector/MSHR events are counted when the request is processed.
    // In 128 B mode gate on an actual request pop so a miss stalled behind
    // opQ/MSHR backpressure is not counted repeatedly; default 64 B timing
    // and counter behavior stay unchanged.
    when(canProcess && (if (is128) reqPop else true.B)) {
      when(reqIsRead) {
        stSectorReads := stSectorReads + PopCount(reqSectorMask).pad(32)
        when(readHit) {
          stReadHits := stReadHits + 1.U
          stSectorHits := stSectorHits + PopCount(reqSectorMask).pad(32)
          when(mshrAnyValid) { stHitUnderMiss := stHitUnderMiss + 1.U }
        }.otherwise {
          stReadMisses := stReadMisses + 1.U
          stSectorMisses := stSectorMisses + PopCount(reqSectorMask).pad(32)
          when(mshrMerge) {
            stMshrMerges := stMshrMerges + 1.U
          }.elsewhen(mshrFree && targetAvailable) {
            stMshrAllocs := stMshrAllocs + 1.U
            when(allocEvicts) { stEvictions := stEvictions + 1.U }
          }
        }
      }.otherwise {
        when(req.write && anyHit) { stWriteHits := stWriteHits + 1.U }
      }
    }
    // A queued miss that cannot allocate an MSHR (table full or both ways of
    // its set reserved) counts every waited cycle.
    when(canProcess && reqIsRead && !readHit && !mshrMerge &&
         !(mshrFree && targetAvailable)) {
      stMshrFull := stMshrFull + 1.U
    }
    when(memFire) {
      stMemReqs := stMemReqs + 1.U
      val fillBytes = if (is128) beatBytes.U(32.W) else lineBytes.U(32.W)
      stMemBytes := stMemBytes + Mux(opDeq.bits.kind === 1.U,
        PopCount(opDeq.bits.strb).pad(32),
        Mux(opDeq.bits.kind === 2.U,
          Mux(opDeq.bits.atomicSize === 3.U, 8.U(32.W), 4.U(32.W)),
          fillBytes))
      if (c.sectorFill) {
        when(opDeq.bits.kind === 0.U) {
          val fm = if (is128) opDeq.bits.sectorMask else fillSendMask
          stSectorFillReqs := stSectorFillReqs + 1.U
          stSectorFillRequested := stSectorFillRequested + PopCount(fm).pad(32)
          val fullForBeat = if (is128) {
            val beatMask = Mux(opDeq.bits.addr(beatOffBits),
              "b1100".U(4.W), "b0011".U(4.W))
            (fm & beatMask) =/= beatMask
          } else fm =/= fullSectorMask
          when(fullForBeat) {
            stSectorPartialFills := stSectorPartialFills + 1.U
          }
        }
      }
    }
    if (c.sectorFill) {
      when(memRespFire && (memRespOp.kind === 0.U)) {
        val idx = memRespOp.mshrIdx
        if (is128) {
          val beat = memRespOp.addr(beatOffBits)
          val returnedLocal = Mux(io.mem.resp.bits.sectorMask.orR,
            io.mem.resp.bits.sectorMask, "b11".U(2.W))
          val returnedLine = Mux(beat, Cat(returnedLocal, 0.U(2.W)),
            Cat(0.U(2.W), returnedLocal))
          val respMask = returnedLine & memRespOp.sectorMask
          stSectorInstalls := stSectorInstalls +
            PopCount(respMask & ~mshrs(idx).poisonMask).pad(32)
        } else {
          val returnedMask = Mux(io.mem.resp.bits.sectorMask.orR,
            io.mem.resp.bits.sectorMask, MemSector.full(c))
          val respMask = returnedMask & mshrs(idx).issuedMask
          stSectorInstalls := stSectorInstalls +
            PopCount(respMask & ~mshrs(idx).poisonMask).pad(32)
        }
      }
      if (!is128) {
        when(replayAny && opQ.io.enq.ready) {
          stSectorReplays := stSectorReplays + 1.U
        }
      }
    }
  }
  io.stats.readReqs := stReadReqs
  io.stats.readHits := stReadHits
  io.stats.readMisses := stReadMisses
  io.stats.writeReqs := stWriteReqs
  io.stats.writeHits := stWriteHits
  io.stats.atomicReqs := stAtomicReqs
  io.stats.memReqs := stMemReqs
  io.stats.memBytes := stMemBytes
  io.stats.sectorReads := stSectorReads
  io.stats.sectorHits := stSectorHits
  io.stats.sectorMisses := stSectorMisses
  io.stats.evictions := stEvictions
  io.stats.mshrAllocs := stMshrAllocs
  io.stats.mshrMerges := stMshrMerges
  io.stats.mshrFull := stMshrFull
  io.stats.hitUnderMiss := stHitUnderMiss
  io.stats.sets := sets.U
  io.stats.ways := ways.U
  io.stats.mshrEntries := mshrEntries.U
  io.stats.sectorBytes := sectorBytes.U
  io.stats.lineBytes := lineBytes.U
  io.stats.sectorFillReqs := stSectorFillReqs
  io.stats.sectorFillRequested := stSectorFillRequested
  io.stats.sectorInstalls := stSectorInstalls
  io.stats.sectorReplays := stSectorReplays
  io.stats.sectorPartialFills := stSectorPartialFills
  if (c.l1WriteBack) {
    val dirtyLines = (0 until sets).map { s =>
      (0 until ways).map { w =>
        Mux(dirtyMask(s)(w).orR, 1.U(32.W), 0.U(32.W))
      }.reduce(_ +& _)
    }.reduce(_ +& _)
    io.wbStats.get.writeHits := wbWriteHitCnt
    io.wbStats.get.dirtySectors := wbDirtySectorCnt
    io.wbStats.get.evictionWritebacks := wbEvictCnt
    io.wbStats.get.evictionSectors := wbEvictSectorCnt
    io.wbStats.get.flushWritebacks := wbFlushCnt
    io.wbStats.get.flushSectors := wbFlushSectorCnt
    io.wbStats.get.writebackReqs := wbReqCnt
    io.wbStats.get.writebackBytes := wbBytesCnt
    io.wbStats.get.flushCount := wbFlushDoneCnt
    io.wbStats.get.dirtyLineCount := dirtyLines(31, 0)
  }

}

/** Optional per-line coherent invalidation port for the private L1I used by
  * the G6.6q.4c private-L1I-over-shared-L0I hierarchy. */
class L1ILineInvalidate(c: AuroraConfig) extends Bundle {
  val valid = Bool()
  val addr = UInt(c.addrBits.W)
}

/** Per-CU instruction cache, G3.5 v2: 32 KiB, 2-way set-associative, 64-byte
  * lines, exact LRU and four MSHR fill entries.
  *
  * The line stays 64 B because the L1/L2 transfer ABI is one 512-bit line
  * (`AuroraMemPort.data`), exactly like the L1D: a 128 B I-line would need two
  * external line transactions per fill and a new L2-side contract, so it is
  * deferred. The bounded v2 increment instead implements the rest of the L1I
  * target: 32 KiB / (64 B x 2) = 256 sets, two ways, exact per-set LRU,
  * `l1iMshrEntries` fill entries with same-line merge, a request queue that
  * accepts a new fetch while a fill is outstanding, hit-under-miss, and a
  * flush that invalidates resident lines and poisons in-flight fills.
  *
  * Request/reply contract:
  *
  *  - `ICacheResp` has no request id, so replies are returned strictly in
  *    request order. Hits and merges complete out of order into a small reply
  *    array and become visible at the head; the core's per-warp in-order fetch
  *    therefore cannot observe a reply for a later fetch first.
  *  - The external memory stream remains single-outstanding: at most one fill
  *    is on `io.mem` at a time, in request-processing order. Multiple MSHRs
  *    only let miss timing overlap in the L1I; they do not add L2 concurrency.
  *  - A fill whose line was invalidated by a flush is marked poisoned and is
  *    delivered to its original waiters but not installed, so stale code
  *    cannot survive the flush. The L1I is PA-indexed/tagged, so a VA remap
  *    cannot alias a stale line.
  */
class L1I(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new ICacheReq(c)))
    val resp = Decoupled(new ICacheResp)
    val mem = new AuroraMemPort(c)
    val perfClear = Input(Bool())
    /** Drop every valid line and poison in-flight fills. The L1I is
      * PA-indexed/tagged, so a VA remap cannot alias a stale line; this
      * handles code rewritten at the same PA and launch. Replies for fetches
      * accepted before the flush still complete (a runtime MMU flush must not
      * strand the core), but their lines are not installed. */
    val flush = Input(Bool())
    /** G6.6q.4c hierarchy only: coherent host/device line invalidation. */
    val lineInvalidate =
      if (c.sharedL0iHier) Some(Input(new L1ILineInvalidate(c))) else None
    val stats = Output(new Bundle {
      val reqs = UInt(32.W)
      val hits = UInt(32.W)
      val memReqs = UInt(32.W)
      val memBytes = UInt(32.W)
      // G3.5 v2 L1I counters.
      val misses = UInt(32.W)
      val lineFills = UInt(32.W)
      val evictions = UInt(32.W)
      val mshrAllocs = UInt(32.W)
      val mshrMerges = UInt(32.W)
      val mshrFull = UInt(32.W)
      val hitUnderMiss = UInt(32.W)
      val sets = UInt(32.W)
      val ways = UInt(32.W)
      val mshrEntries = UInt(32.W)
      val lineBytes = UInt(32.W)
    })
  })

  // ------------------------------------------------------------- geometry
  val lineBytes = 64
  val words = lineBytes / 4
  val ways = c.l1iWays
  require(ways == 2, "the first L1I v2 increment implements 2-way assoc")
  require(c.l1iBytes % (lineBytes * ways) == 0,
    "l1iBytes must divide into 64 B x l1iWays")
  val sets = c.l1iBytes / (lineBytes * ways)
  require(sets >= 2 && (sets & (sets - 1)) == 0,
    "l1iBytes / (64 x l1iWays) must be a power of two >= 2")
  val idxBits = log2Ceil(sets)
  val offBits = log2Ceil(lineBytes)
  val tagBits = c.addrBits - offBits - idxBits
  val wayBits = math.max(log2Ceil(ways), 1)
  // Two instructions are returned per fetch, so a request names a 3-bit pair
  // index inside the 64 B line.
  val pairBits = offBits - 3
  require(pairBits >= 1, "the L1I line must hold multiple instruction pairs")

  val mshrEntries = c.l1iMshrEntries
  require(mshrEntries >= 2 && mshrEntries <= 8,
    "l1iMshrEntries must be between 2 and 8")
  val mshrBits = math.max(log2Ceil(mshrEntries), 1)

  // Bounded queues: requests accepted during a fill, and out-of-order
  // completions waiting for their in-order turn.
  val reqDepth = 4
  val replyDepth = 8
  val opDepth = 4
  val replyBits = log2Ceil(replyDepth)

  // -------------------------------------------------------------- entries
  class MshrEntry extends Bundle {
    val valid = Bool()
    val lineAddr = UInt(c.addrBits.W)
    val set = UInt(idxBits.W)
    val way = UInt(wayBits.W)
    val tag = UInt(tagBits.W)
    val poisoned = Bool()
  }
  class FillOp extends Bundle {
    val addr = UInt(c.addrBits.W)
    val mshrIdx = UInt(mshrBits.W)
  }
  class ReplyEntry extends Bundle {
    val valid = Bool()
    val ready = Bool()
    val pair = UInt(pairBits.W)
    val inst = UInt(64.W)
    val waitMshr = Bool()
    val mshrIdx = UInt(mshrBits.W)
  }

  // -------------------------------------------------------------- arrays
  val data = SyncReadMem(sets * ways, Vec(words, UInt(32.W)))
  val tags = RegInit(VecInit(Seq.fill(sets)(VecInit(
    Seq.fill(ways)(0.U(tagBits.W))))))
  val valid = RegInit(VecInit(Seq.fill(sets)(VecInit(
    Seq.fill(ways)(false.B)))))
  // One exact-LRU bit per set, pointing at the next victim.
  val lru = RegInit(VecInit(Seq.fill(sets)(0.U(wayBits.W))))
  val mshrs = RegInit(VecInit(Seq.fill(mshrEntries)(
    0.U.asTypeOf(new MshrEntry))))

  // Request queue: flow-through so an empty queue adds no accept latency.
  val reqQ = Module(new Queue(new ICacheReq(c), reqDepth, flow = true,
    hasFlush = false))
  reqQ.io.enq.valid := io.req.valid
  reqQ.io.enq.bits := io.req.bits
  io.req.ready := reqQ.io.enq.ready

  // Reply queue: in-order return, out-of-order completion.
  val replyValid = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyReady = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyPair = RegInit(VecInit(Seq.fill(replyDepth)(0.U(pairBits.W))))
  val replyInst = RegInit(VecInit(Seq.fill(replyDepth)(0.U(64.W))))
  val replyWaitMshr = RegInit(VecInit(Seq.fill(replyDepth)(false.B)))
  val replyMshrIdx = RegInit(VecInit(Seq.fill(replyDepth)(0.U(mshrBits.W))))
  val replyHead = RegInit(0.U(replyBits.W))
  val replyCount = RegInit(0.U((replyBits + 1).W))
  val replySpace = replyCount < replyDepth.U
  val replyHeadValid = replyValid(replyHead)
  val replyHeadReady = replyReady(replyHead)
  val replyPop = WireDefault(false.B)

  io.resp.valid := replyHeadValid && replyHeadReady
  io.resp.bits.inst := replyInst(replyHead)
  io.resp.bits.fault := false.B

  // Fill queue: one external line read at a time, in processing order.
  val opQ = Module(new Queue(new FillOp, opDepth, flow = true,
    hasFlush = false))
  opQ.io.enq.valid := false.B
  opQ.io.enq.bits := 0.U.asTypeOf(new FillOp)

  // ------------------------------------------------------------ request view
  val req = reqQ.io.deq.bits
  val reqLineAddr = Cat(req.paddr(c.addrBits - 1, offBits), 0.U(offBits.W))
  val reqIdx = reqLineAddr(offBits + idxBits - 1, offBits)
  val reqTag = reqLineAddr(c.addrBits - 1, offBits + idxBits)
  val reqPair = req.paddr(offBits - 1, 3)

  val hitWayVec = VecInit((0 until ways).map { w =>
    valid(reqIdx)(w) && (tags(reqIdx)(w) === reqTag)
  })
  val hit = hitWayVec.asUInt.orR
  val hitWay = PriorityEncoder(hitWayVec)

  // ------------------------------------------------------------- MSHR view
  val mshrAnyValid = VecInit(mshrs.map(_.valid)).asUInt.orR
  val mshrFreeVec = VecInit(mshrs.map(m => !m.valid))
  val mshrFree = mshrFreeVec.asUInt.orR
  val mshrFreeIdx = PriorityEncoder(mshrFreeVec)
  val mshrMergeVec = VecInit(mshrs.map(m =>
    m.valid && !m.poisoned && (m.lineAddr === reqLineAddr)))
  val mshrMerge = mshrMergeVec.asUInt.orR
  val mshrMergeIdx = PriorityEncoder(mshrMergeVec)

  // Ways reserved by an in-flight fill cannot be victims for another miss.
  def wayReserved(w: Int): Bool =
    VecInit((0 until mshrEntries).map { m =>
      mshrs(m).valid && (mshrs(m).set === reqIdx) && (mshrs(m).way === w.U)
    }).asUInt.orR
  val victimInvalid = VecInit((0 until ways).map { w =>
    !wayReserved(w) && !valid(reqIdx)(w)
  })
  val victimFree = VecInit((0 until ways).map { w => !wayReserved(w) })
  val anyVictim = victimFree.asUInt.orR
  val victimWay = Wire(UInt(wayBits.W))
  victimWay := lru(reqIdx)
  for (w <- 0 until ways) {
    when(victimInvalid(w)) { victimWay := w.U }
  }
  when(!victimFree(lru(reqIdx))) {
    for (w <- 0 until ways) {
      when(victimFree(w)) { victimWay := w.U }
    }
  }
  val victimWasValid = valid(reqIdx)(victimWay)

  // ------------------------------------------------------------- hit path
  // A response from the external port completes a fill on this edge; stall
  // the request worker for that cycle so it cannot merge into an MSHR that is
  // being retired, or observe a line before its fill installs.
  val memRespFire = WireDefault(false.B)
  val memRespOp = WireDefault(0.U.asTypeOf(new FillOp))
  val memRespBusy = if (c.l2Pipe) memRespFire else io.mem.resp.valid
  val hitPending = RegInit(false.B)
  val hitReply = RegInit(0.U.asTypeOf(new ReplyEntry))
  val reqPresent = reqQ.io.deq.valid && !hitPending && !memRespBusy
  val needMshr = !hit && !mshrMerge
  // Avoid a same-cycle push and pop: the single-pointer reply queue would
  // otherwise have to reconcile two `replyCount` writers.
  val canProcess = reqPresent && replySpace && !replyPop
  val canEnqOp = opQ.io.enq.ready
  val canAlloc = needMshr && mshrFree && anyVictim && canEnqOp

  // Single synchronous data-array read port. Only a hit uses it; the result is
  // consumed in the following cycle when the hit reply is pushed.
  val readAddr = WireDefault(0.U(log2Ceil(sets * ways).W))
  when(canProcess && hit) {
    readAddr := reqIdx * ways.U + hitWay
  }
  val rdata = data.read(readAddr)

  val curReply = WireDefault(0.U.asTypeOf(new ReplyEntry))
  val reqPop = WireDefault(false.B)
  reqQ.io.deq.ready := reqPop
  when(canProcess) {
    when(hit) {
      // Start the data-array read; the reply is pushed next cycle.
      curReply.valid := true.B
      curReply.ready := true.B
      curReply.pair := reqPair
      hitReply := curReply
      lru(reqIdx) := Mux(hitWay === 0.U, 1.U, 0.U)
      hitPending := true.B
      reqPop := true.B
    }.elsewhen(mshrMerge || canAlloc) {
      // Read miss: merge into an existing fill or allocate a new MSHR. The
      // reply waits for the fill to return and is marked ready there.
      val target = Mux(mshrMerge, mshrMergeIdx, mshrFreeIdx)
      when(!mshrMerge) {
        // Reserve the victim way immediately so a second miss in the set
        // cannot pick the same way before the fill returns.
        mshrs(target).valid := true.B
        mshrs(target).lineAddr := reqLineAddr
        mshrs(target).set := reqIdx
        mshrs(target).way := victimWay
        mshrs(target).tag := reqTag
        mshrs(target).poisoned := false.B
        valid(reqIdx)(victimWay) := false.B
        lru(reqIdx) := Mux(victimWay === 0.U, 1.U, 0.U)
        opQ.io.enq.valid := true.B
        opQ.io.enq.bits.addr := reqLineAddr
        opQ.io.enq.bits.mshrIdx := target
      }
      curReply.valid := true.B
      curReply.pair := reqPair
      curReply.waitMshr := true.B
      curReply.mshrIdx := target
      reqPop := true.B
    }
  }

  // Push a hit reply the cycle after its data-array read.
  val pushHit = hitPending && replySpace && !replyPop
  when(pushHit) { hitPending := false.B }

  val replyPush = WireDefault(false.B)
  val replyPushBits = WireDefault(0.U.asTypeOf(new ReplyEntry))
  when(canProcess && !hit && (mshrMerge || canAlloc)) {
    replyPush := true.B
    replyPushBits := curReply
  }
  when(pushHit) {
    replyPush := true.B
    replyPushBits := hitReply
    replyPushBits.inst := Cat(rdata((hitReply.pair << 1) | 1.U),
      rdata(hitReply.pair << 1))
  }

  // --------------------------------------------------------- memory engine
  val opDeq = opQ.io.deq
  val memFire = io.mem.req.fire

  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := opDeq.bits.addr
  io.mem.req.bits.data := 0.U
  io.mem.req.bits.strb := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.req.bits.sectorMask := MemSector.full(c)
  io.mem.req.bits.cachePolicy := 0.U
  opQ.io.deq.ready := memFire

  if (c.l2Pipe) {
    // A3b: up to four line fills may be outstanding on the L1I memory port.
    val pendDepth = 4
    val pendBits = log2Ceil(pendDepth)
    val pendValid = RegInit(VecInit(Seq.fill(pendDepth)(false.B)))
    val pendOp = RegInit(VecInit(
      Seq.fill(pendDepth)(0.U.asTypeOf(new FillOp))))
    val freeVec = VecInit(pendValid.map(!_))
    val freeAny = freeVec.asUInt.orR
    val freeIdx = PriorityEncoder(freeVec).pad(pendBits)
    val respSlot = io.mem.resp.bits.id(pendBits - 1, 0)
    val respMatch = pendValid(respSlot) && io.mem.resp.valid
    io.mem.req.valid := freeAny && opDeq.valid
    io.mem.req.bits.id := freeIdx.pad(4)
    io.mem.resp.ready := pendValid(respSlot)
    memRespFire := respMatch
    memRespOp := pendOp(respSlot)
    when(memFire) {
      pendValid(freeIdx) := true.B
      pendOp(freeIdx) := opDeq.bits
    }
    when(respMatch) {
      pendValid(respSlot) := false.B
    }
  } else {
    val memBusy = RegInit(false.B)
    val memOp = RegInit(0.U.asTypeOf(new FillOp))
    io.mem.req.valid := !memBusy && opDeq.valid
    io.mem.req.bits.id := 0.U
    io.mem.resp.ready := memBusy
    when(memFire) {
      memBusy := true.B
      memOp := opDeq.bits
    }
    memRespFire := memBusy && io.mem.resp.valid
    memRespOp := memOp
    when(memRespFire) { memBusy := false.B }
  }

  val fillWords = VecInit(Seq.tabulate(words)(i =>
    io.mem.resp.bits.data(32 * i + 31, 32 * i)))
  val fillDone = memRespFire
  val lineInvValid = io.lineInvalidate.map(_.valid).getOrElse(false.B)
  val lineInvAddr = io.lineInvalidate.map(_.addr).getOrElse(0.U(c.addrBits.W))
  val lineInvLine = Cat(lineInvAddr(c.addrBits - 1, offBits),
    0.U(offBits.W))
  val lineInvSet = lineInvLine(offBits + idxBits - 1, offBits)
  val lineInvTag = lineInvLine(c.addrBits - 1, offBits + idxBits)
  when(fillDone) {
    val idx = memRespOp.mshrIdx
    val set = mshrs(idx).set
    val way = mshrs(idx).way
    val invSameFill = lineInvValid && lineInvLine === mshrs(idx).lineAddr
    when(!mshrs(idx).poisoned && !invSameFill) {
      data.write(set * ways.U + way, fillWords)
      tags(set)(way) := mshrs(idx).tag
      valid(set)(way) := true.B
      lru(set) := Mux(way === 0.U, 1.U, 0.U)
    }
    for (i <- 0 until replyDepth) {
      when(replyValid(i) && !replyReady(i) && replyWaitMshr(i) &&
           (replyMshrIdx(i) === idx)) {
        replyInst(i) := Cat(fillWords((replyPair(i) << 1) | 1.U),
          fillWords(replyPair(i) << 1))
        replyReady(i) := true.B
      }
    }
    mshrs(idx).valid := false.B
  }

  // G6.6q.4c coherent line invalidation: drop the matching private line and
  // poison matching in-flight fills (already-accepted requests still complete
  // with their original line, like the L0I and L1I flush contracts).
  when(lineInvValid) {
    for (w <- 0 until ways) {
      when(valid(lineInvSet)(w) && tags(lineInvSet)(w) === lineInvTag) {
        valid(lineInvSet)(w) := false.B
      }
    }
    for (m <- 0 until mshrEntries) {
      when(mshrs(m).valid && mshrs(m).lineAddr === lineInvLine) {
        mshrs(m).poisoned := true.B
      }
    }
  }

  // ------------------------------------------------------------- flush
  // Drop resident lines and poison in-flight fills. This is the last connect,
  // so it also wins over a fill installing in the same cycle.
  when(io.flush) {
    for (s <- 0 until sets) {
      for (w <- 0 until ways) { valid(s)(w) := false.B }
    }
    for (m <- 0 until mshrEntries) {
      when(mshrs(m).valid) { mshrs(m).poisoned := true.B }
    }
  }

  // ---------------------------------------------------------- reply array
  when(io.resp.fire) {
    replyPop := true.B
    replyValid(replyHead) := false.B
    replyReady(replyHead) := false.B
    replyHead := replyHead + 1.U
    replyCount := replyCount - 1.U
  }
  when(replyPush) {
    val tail = (replyHead +& replyCount)(replyBits - 1, 0)
    replyValid(tail) := true.B
    replyReady(tail) := replyPushBits.ready
    replyPair(tail) := replyPushBits.pair
    replyInst(tail) := replyPushBits.inst
    replyWaitMshr(tail) := replyPushBits.waitMshr
    replyMshrIdx(tail) := replyPushBits.mshrIdx
    replyCount := replyCount + 1.U
  }

  // ------------------------------------------------------------ counters
  val stReqs = RegInit(0.U(32.W))
  val stHits = RegInit(0.U(32.W))
  val stMisses = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemBytes = RegInit(0.U(32.W))
  val stLineFills = RegInit(0.U(32.W))
  val stEvictions = RegInit(0.U(32.W))
  val stMshrAllocs = RegInit(0.U(32.W))
  val stMshrMerges = RegInit(0.U(32.W))
  val stMshrFull = RegInit(0.U(32.W))
  val stHitUnderMiss = RegInit(0.U(32.W))
  when(io.perfClear) {
    stReqs := 0.U
    stHits := 0.U
    stMisses := 0.U
    stMemReqs := 0.U
    stMemBytes := 0.U
    stLineFills := 0.U
    stEvictions := 0.U
    stMshrAllocs := 0.U
    stMshrMerges := 0.U
    stMshrFull := 0.U
    stHitUnderMiss := 0.U
  }.otherwise {
    when(io.req.fire) { stReqs := stReqs + 1.U }
    // Hit/miss/MSHR events are counted when the request is processed, so the
    // split always matches the requests that actually reached the array.
    when(canProcess) {
      when(hit) {
        stHits := stHits + 1.U
        when(mshrAnyValid) { stHitUnderMiss := stHitUnderMiss + 1.U }
      }.otherwise {
        stMisses := stMisses + 1.U
        when(mshrMerge) {
          stMshrMerges := stMshrMerges + 1.U
        }.elsewhen(canAlloc) {
          stMshrAllocs := stMshrAllocs + 1.U
          when(victimWasValid) { stEvictions := stEvictions + 1.U }
        }
      }
    }
    // A queued miss that cannot allocate an MSHR (table full, no unreserved
    // way, or the fill queue is full) counts every waited cycle.
    when(canProcess && !hit && !mshrMerge && !canAlloc) {
      stMshrFull := stMshrFull + 1.U
    }
    when(memFire) {
      stMemReqs := stMemReqs + 1.U
      stMemBytes := stMemBytes + lineBytes.U(32.W)
    }
    // Completed external line reads, including a fill discarded by a flush.
    when(fillDone) { stLineFills := stLineFills + 1.U }
  }
  io.stats.reqs := stReqs
  io.stats.hits := stHits
  io.stats.memReqs := stMemReqs
  io.stats.memBytes := stMemBytes
  io.stats.misses := stMisses
  io.stats.lineFills := stLineFills
  io.stats.evictions := stEvictions
  io.stats.mshrAllocs := stMshrAllocs
  io.stats.mshrMerges := stMshrMerges
  io.stats.mshrFull := stMshrFull
  io.stats.hitUnderMiss := stHitUnderMiss
  io.stats.sets := sets.U
  io.stats.ways := ways.U
  io.stats.mshrEntries := mshrEntries.U
  io.stats.lineBytes := lineBytes.U

}

/** 32 KiB shared memory, physically split into 32 interleaved 4-byte banks
  * (G3.6).
  *
  * Bank selection is address bits `[6:2]` and the row is the remaining high
  * address bits, so consecutive words land in consecutive banks — the same
  * mapping the LSU-side [[SmemBankProbe]] uses. The port is still the v1
  * single-word `SmemReq` contract (one access per cycle, one-cycle read
  * latency); consequently a scalar access can never conflict. The bank probe
  * reports what a warp-wide access would cost. Atomically read-modify-write
  * semantics are unchanged.
  */
class SharedMem(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new SmemReq(c)))
    val resp = Decoupled(new SmemResp)
  })

  val words = c.smemBytes / 4
  val banks = c.smemBanks
  val bankBits = log2Ceil(banks)
  val wordsPerBank = words / banks
  val mem = Seq.fill(banks)(SyncReadMem(wordsPerBank, UInt(32.W)))
  val pend = RegInit(false.B)
  val raddr = Reg(UInt(log2Ceil(words).W))
  val pendAtomic = RegInit(false.B)
  val pendAtomicWide = RegInit(false.B)
  val pendAtomicPhase = RegInit(0.U(2.W))
  val pendAtomicOp = RegInit(0.U(3.W))
  val pendAtomicData = RegInit(0.U(64.W))
  val pendAtomicCmp = RegInit(0.U(64.W))
  val pendAtomicSigned = RegInit(false.B)
  val oldLo = RegInit(0.U(32.W))
  val oldHi = RegInit(0.U(32.W))
  val atomicWrote = RegInit(false.B)

  val wideAtomic = pendAtomicWide && pendAtomic
  // Synchronous read address: 32-bit requests and the first cycle of a
  // 64-bit atomic read the low word; the second cycle of a 64-bit atomic
  // presents the adjacent high word.
  val readIdx = Mux(!pend, io.req.bits.addr >> 2,
    Mux(wideAtomic && pendAtomicPhase === 0.U, raddr + 1.U, raddr))
  // The synchronous read port registers its row; register the matching bank
  // select as well so a 64-bit access can switch from the low word to the
  // adjacent high word across cycles without mixing the two banks.
  val readBank = RegInit(0.U(bankBits.W))
  readBank := readIdx(bankBits - 1, 0)
  val readRow = readIdx >> bankBits.U
  val rdataBank = VecInit(mem.map(_.read(readRow)))
  val rdata = rdataBank(readBank)

  // The single-outstanding shared-memory port serialises every access, so
  // the 64-bit atomic RMW is one indivisible transaction at the SharedMem
  // boundary even though it reads/updates two 32-bit banks in sequence.
  // 32-bit atomics keep the original one-cycle read/modify/write timing.
  val wideRespond = !wideAtomic || pendAtomicPhase === 2.U
  io.req.ready := !pend
  io.resp.valid := pend && wideRespond
  io.resp.bits.data := Mux(wideAtomic, oldLo, rdata)
  io.resp.bits.dataHi := Mux(wideAtomic, oldHi, 0.U)

  when(io.req.fire) {
    pend := true.B
    raddr := io.req.bits.addr >> 2
    pendAtomic := io.req.bits.atomic
    pendAtomicWide := io.req.bits.atomic && io.req.bits.atomicSize === 3.U
    pendAtomicPhase := 0.U
    pendAtomicOp := io.req.bits.atomicOp
    pendAtomicData := io.req.bits.atomicData
    pendAtomicCmp := io.req.bits.atomicCmp
    pendAtomicSigned := io.req.bits.atomicSigned
    oldLo := 0.U
    oldHi := 0.U
    atomicWrote := false.B
    when(io.req.bits.write && !io.req.bits.atomic) {
      val wordIdx = io.req.bits.addr >> 2
      val bank = wordIdx(bankBits - 1, 0)
      val row = wordIdx >> bankBits.U
      for (b <- 0 until banks) {
        when(bank === b.U) { mem(b).write(row, io.req.bits.data) }
      }
    }
  }

  // 64-bit atomic read pipeline: phase 0 captures the low word while the high
  // word is presented to the read port; phase 1 captures the high word and
  // performs the 64-bit RMW; phase 2 holds the old pair for the response.
  when(pend && wideAtomic && !atomicWrote) {
    when(pendAtomicPhase === 0.U) {
      oldLo := rdata
      pendAtomicPhase := 1.U
    }.elsewhen(pendAtomicPhase === 1.U) {
      oldHi := rdata
      val old64 = Cat(rdata, oldLo)
      val new64 = AtomicALU64(pendAtomicOp, old64, pendAtomicData,
        pendAtomicCmp, pendAtomicSigned)
      val loBank = raddr(bankBits - 1, 0)
      val loRow = raddr >> bankBits.U
      val hiIdx = raddr + 1.U
      val hiBank = hiIdx(bankBits - 1, 0)
      val hiRow = hiIdx >> bankBits.U
      for (b <- 0 until banks) {
        when(loBank === b.U) { mem(b).write(loRow, new64(31, 0)) }
        when(hiBank === b.U) { mem(b).write(hiRow, new64(63, 32)) }
      }
      pendAtomicPhase := 2.U
      atomicWrote := true.B
    }
  }

  when(pend && pendAtomic && !pendAtomicWide && !atomicWrote) {
    val bank = raddr(bankBits - 1, 0)
    val row = raddr >> bankBits.U
    val newData = AtomicALU(pendAtomicOp, rdata, pendAtomicData(31, 0),
      pendAtomicCmp(31, 0), pendAtomicSigned)
    for (b <- 0 until banks) {
      when(bank === b.U) { mem(b).write(row, newData) }
    }
    atomicWrote := true.B
  }
  when(pend && io.resp.ready && wideRespond) { pend := false.B }
}
