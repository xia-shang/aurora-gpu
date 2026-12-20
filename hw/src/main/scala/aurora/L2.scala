package aurora

import chisel3._
import chisel3.util._

/** Shared GPU L2 cache (G4.2): set-associative, write-back, with a small
  * miss-status holding register (MSHR) table and hit-under-miss.
  *
  * Geometry and policy:
  *
  *  - `AuroraConfig.l2Ways` (default 4, 1/2/4 supported) ways per set, 64-byte
  *    lines, `l2Bytes / (lineBytes * ways)` sets. `ways = 1` reproduces the
  *    old direct-mapped geometry (for an A/B build).
  *  - Exact age-based LRU: `age(w)` is 0 for the most-recently-used way and
  *    `ways - 1` for the least-recently-used one. A victim is the unreserved
  *    way with the largest age; invalid ways are preferred. Age state is a
  *    heuristic only and never affects functional results.
  *  - Write-back with allocate-on-read; a write that hits a line merges its
  *    byte strobes and marks the line dirty. A store miss is write-through and
  *    does not allocate, exactly like the G4 slice this replaces.
  *  - Atomics are uncached read-modify-writes forwarded to the backing store;
  *    a matching dirty line is written back and invalidated first. Atomics are
  *    serialised with respect to the rest of the request stream.
  *  - `flush` walks the array and writes dirty lines back before pulsing
  *    `flushDone`; `invalidate` drops every line (used by the out-of-band
  *    Verilator host after it has flushed).
  *
  * MSHRs and concurrency:
  *
  *  - `AuroraConfig.l2MshrEntries` (default 4) fill slots track in-flight line
  *    fills. A request that misses a line already covered by an MSHR attaches
  *    to that entry instead of issuing a second fill (merging); a request that
  *    hits while any fill is outstanding is a hit-under-miss.
  *  - Up to `l2MshrEntries + 2` requests are accepted before their responses
  *    are returned. Responses carry the original 4-bit `id` and may be
  *    returned out of request order; every device master (and the
  *    [[MemArbiter]]) holds a single request in flight, so the integrated
  *    stream still observes one request at a time. The wider acceptance
  *    window exists so the MSHR logic is useful and testable
  *    (`tests/l2/`), and so a future pipelined arbiter can use it without
  *    changing the cache.
  *  - Outstanding memory transactions (fills, writebacks, write-through
  *    stores, atomics) are issued one at a time through a single in-order
  *    queue. In-order issue keeps same-address writeback/fill and store/fill
  *    pairs correct.
  *
  * Slicing (G4.2c): this class is one slice. `AuroraConfig.l2Slices` sets how
  * many slices the top-level module owns; a slice's `sliceIdx` selects the
  * address bits used as its slice id. Slice `s` owns the line addresses whose
  * low line-index bits equal `s`, so the global line count and capacity are
  * unchanged and each slice has `l2Bytes / l2Slices` of storage with its own
  * tags, data array, MSHRs, compression values and ECC state. `l2Slices = 1`
  * (the default) reproduces the monolithic cache exactly. The wrapper
  * [[L2Sliced]] dispatches requests by the same hash, arbitrates the slices'
  * memory traffic onto the single external port, and combines their counters.
  *
  * G4.2b adds two orthogonal features:
  *
  *  - **32-byte sectors.** Every 64-byte line carries two sector-valid and
  *    two sector-dirty bits. A fill installs both sectors (the backing store
  *    always returns a full line). A write marks only the sectors its byte
  *    strobes touch dirty. Dirty writeback sends a 32-byte-granular byte
  *    strobe, so a line whose other sector is clean does not rewrite it.
  *    There is no sector-fill MSHR yet: a miss still fetches the full line.
  *  - **SECDED ECC per 32-bit word** (39,32: 32 data, 6 Hamming, 1 overall),
  *    held alongside the data in the array. Decode corrects a single-bit
  *    error, logs it in `eccCorrected`, and returns corrected data;
  *    uncorrectable (double-bit) errors increment `eccUncorrected`, drop the
  *    line (so corrupt data is never written back), and set the sticky
  *    `eccFault` reported in `L2_STATUS`. The host injection registers
  *    (`L2_ECC_CTL`/`L2_ECC_ADDR`) flip bits in the stored codeword before
  *    decode to exercise both paths. G4.2f scrub-on-read repairs corrected
  *    raw-sector codewords in the array and queues one bounded full-line
  *    corrective writeback (`kScrub`) in the FIFO memory transaction queue
  *    (ordered with writes/atomics/evictions/flush/coherence), with host
  *    enable/inject/clear control and pending/completion/fault counters.
  *  - **G4.2f bounded cache-policy hints.** `io.policy` is the validated
  *    global policy: 0 default (existing LRU/write-back allocation), 1
  *    streaming/evict-first (accessed way parked at the oldest age), 2
  *    no-allocate/write-through (read misses bypass allocation and MSHRs,
  *    returns the backing line directly; resident hits still hit). Reserved
  *    value 3 is rejected by the host validation block before reaching the
  *    cache.
  *  - **Zero/constant sector compression.** Each sector carries a 2-bit tag
  *    (raw / all-zero / all-same-word) in the set-state macro and a constant
  *    sector keeps one 32-bit value in `compVal`, read in parallel with the
  *    line. A compressed sector has no data-array codewords (decode skips it,
  *    so stale words cannot raise phantom ECC errors), a store decompresses
  *    it first, and a store that writes the same zero/constant back keeps it
  *    compressed and elides the array write. A fully compressed line also
  *    suppresses the data-array read. Flush/eviction/atomic/coherence
  *    writebacks expand dirty sectors into the uncompressed backing store.
  *    The counters are `compSectors`, `compLines`, `compDecompressions`,
  *    `compAvoidedWrites` and `compAvoidedReads` (`0x1440..0x1450`).
  */
class L2(c: AuroraConfig, sliceIdx: Int = 0) extends Module with L2Ports {
  // The named IO is shared with the block-elaboration blackbox (BlockIO.scala);
  // see docs/20-block-elaboration.md for the port ABI.
  val io = IO(new L2IO(c))

  // ------------------------------------------------------------ geometry
  // G4.2g.2: the internal line can be 64 B (default) or opt-in 128 B while the
  // device/backing ABI stays one 64-byte/512-bit beat. A 128 B line is split
  // into two 64 B external beats by the serial pending engine below; only
  // single-slice serial configurations are supported (validated in config and
  // re-checked here loudly).
  val lineBytes = c.l2LineBytes
  val lineBits = lineBytes * 8
  val extLineBytes = c.dataBits / 8
  require(lineBytes == 64 || lineBytes == 128,
    "l2LineBytes must be 64 or 128")
  require(lineBytes % extLineBytes == 0,
    "L2 line size must be a multiple of the external beat")
  val beats = lineBytes / extLineBytes
  require(beats == 1 || beats == 2,
    "L2 supports one or two external beats per line")
  require(beats == 1 || (!c.l2Pipe && c.l2Slices == 1 && !c.sectorFill),
    "128 B L2 line mode requires single-slice serial non-sector-fill mode")
  val words = lineBytes / 4
  val ways = c.l2Ways
  require(ways == 1 || ways == 2 || ways == 4,
    "l2Ways must be 1, 2 or 4 in this slice")
  require(c.l2Bytes >= lineBytes * ways && c.l2Bytes % (lineBytes * ways) == 0,
    "l2Bytes must be a positive multiple of lineBytes * l2Ways")
  val slices = c.l2Slices
  require(slices >= 1 && slices <= 16 &&
    (slices & (slices - 1)) == 0,
    "l2Slices must be a power of two in 1..16")
  require(sliceIdx >= 0 && sliceIdx < slices,
    "L2 slice index must be in [0, l2Slices)")
  require(c.l2Bytes % slices == 0, "l2Bytes must divide evenly across slices")
  val totalSets = c.l2Bytes / (lineBytes * ways)
  require(totalSets >= 2 && (totalSets & (totalSets - 1)) == 0,
    "l2Bytes / (lineBytes * l2Ways) must be a power of two >= 2")
  require(totalSets % slices == 0, "the set count must divide across slices")
  val sets = totalSets / slices
  require(sets >= 2 && (sets & (sets - 1)) == 0,
    "sets per slice must be a power of two >= 2")
  val logSlices = log2Ceil(slices)
  val offBits = log2Ceil(lineBytes)
  val setBits = log2Ceil(sets)
  val idxBits = log2Ceil(sets * ways)
  // The slice id sits between the byte offset and the per-slice set index, so
  // a line address selects (slice, set) with no overlap and the tag carries
  // every remaining high bit. Slices therefore reconstruct the full external
  // address without a separate sideband.
  val tagBits = c.addrBits - offBits - logSlices - setBits
  require(tagBits > 0, "address is too small for the L2 tag")
  val wayBits = math.max(log2Ceil(ways), 1)
  val logWays = log2Ceil(ways)
  val ageBits = math.max(log2Ceil(ways), 1)
  val totalLines = sets * ways
  // G4.2b: two 32-byte sectors per 64-byte line and SECDED per 32-bit word.
  val sectorBytes = 32
  val sectors = lineBytes / sectorBytes
  require(lineBytes % sectorBytes == 0 && sectors >= 1,
    "line size must be a multiple of the 32-byte sector")
  val sectorBits = log2Ceil(sectorBytes)
  val wordsPerSector = sectorBytes / 4
  // G4.2b compression: one 2-bit tag per sector (0 raw, 1 all-zero, 2 all
  // same word) plus one 32-bit value for the constant form. With 128 B lines
  // there are four sectors, two per 64 B external beat. Bounded memory-side
  // representation only: the optional compressed backing sidecar is a
  // separate module behind the external port.
  val compBits = 2
  val compRaw = 0.U(compBits.W)
  val compZero = 1.U(compBits.W)
  val compConst = 2.U(compBits.W)
  val compStateBits = sectors * compBits
  require(sectors * wordsPerSector == words, "sector/word geometry")
  val eccDataBits = 32
  val eccParityBits = 7          // six Hamming + one overall (SECDED)
  val eccBits = eccDataBits + eccParityBits
  // Codeword bit 0 is the overall parity, bits 1..38 are Hamming positions;
  // the powers of two are parity, the rest carry the 32 data bits in order.
  val eccParityPos = Seq(1, 2, 4, 8, 16, 32)
  val eccDataPos = (1 until eccBits).filterNot(eccParityPos.contains)
  require(eccDataPos.length == eccDataBits, "SECDED position map")
  val eccDataPosVec = VecInit(eccDataPos.map(_.U(log2Ceil(eccBits).W)))

  val mshrEntries = c.l2MshrEntries
  require(mshrEntries >= 1 && mshrEntries <= 8,
    "l2MshrEntries must be between 1 and 8")
  val mshrBits = math.max(log2Ceil(mshrEntries), 1)
  // A couple of request slots beyond the MSHR table let a miss that finds the
  // table full wait in a slot instead of blocking the whole port, and give the
  // hit-under-miss path something to do.
  val slots = mshrEntries + 2
  val slotBits = log2Ceil(slots)

  // A3b banked slice storage: even/odd set banks with independent state and
  // line-data ports. Disabled by default (single bank, pre-A3b timing).
  val banked = c.l2Banked
  require(!banked || c.l2Pipe, "l2Banked requires l2Pipe=true")
  val numBanks = if (banked) 2 else 1
  val setsPerBank = sets / numBanks
  require(!banked || (sets % 2 == 0 && setsPerBank >= 2 &&
    (setsPerBank & (setsPerBank - 1)) == 0),
    "banked L2 requires at least two sets per bank (power of two)")
  val linesPerBank = totalLines / numBanks
  val bankSetBits = math.max(log2Ceil(setsPerBank), 1)
  val bankIdxBits = math.max(log2Ceil(linesPerBank), 1)
  def bankOfSet(set: UInt): UInt =
    if (banked) set(0) else 0.U(1.W)
  def bankSet(set: UInt): UInt =
    if (banked) set(setBits - 1, 1) else set
  def bankLineIndex(set: UInt, way: UInt): UInt = {
    val bs = bankSet(set)
    if (banked) (bs * ways.U + way)(bankIdxBits - 1, 0)
    else (set * ways.U + way)(idxBits - 1, 0)
  }
  def bankOfLineIndex(li: UInt): UInt =
    if (banked) {
      if (logWays > 0) li(logWays) else li(0)
    } else 0.U(1.W)
  def lineToBankAddr(li: UInt): UInt =
    if (banked) {
      val hi = li(idxBits - 1, logWays + 1)
      if (logWays > 0) Cat(hi, li(logWays - 1, 0)) else hi
    } else li
  // G4.2f policy decode (host validates and never forwards reserved 3).
  // G4.2g.2: when the per-request sideband is enabled, each slot carries its
  // effective policy captured at accept; default builds keep the live global
  // policy path and exact timing.
  val policyEvictFirst = io.policy === 1.U
  val policyNoAlloc = io.policy === 2.U
  def effEvictFirst(p: UInt): Bool =
    if (c.l2PolicySideband) p === 1.U else io.policy === 1.U
  def effNoAlloc(p: UInt): Bool =
    if (c.l2PolicySideband) p === 2.U else io.policy === 2.U

  // ------------------------------------------------------------- arrays
  // The 64-byte line data is a synchronous-read SRAM indexed by
  // `set * ways + way`, with the SECDED code stored next to each 32-bit word.
  // The per-set replacement state (tags/sector valid/sector dirty/age) lives
  // in an external macro with one wide state word per set, two combinational
  // read ports and one clocked write port, so firtool no longer elaborates the
  // huge register array (see L2Array.scala and
  // docs/20-block-elaboration.md §4.3).
  // With banked storage each even/odd set bank has its own data, compression
  // value and state macro, giving independent ports per bank.
  val dataBanks = Seq.tabulate(numBanks) { _ =>
    SyncReadMem(if (banked) linesPerBank else totalLines,
      Vec(words, UInt(eccBits.W)))
  }
  // Compression values (one 32-bit word per sector) live in a second
  // synchronous memory read with the same address as the data array; only the
  // constant form uses the value, the zero form does not. The tags themselves
  // are part of the set state below so the hit path knows a line is fully
  // compressed without an extra lookup cycle.
  val compValBanks = Seq.tabulate(numBanks) { _ =>
    SyncReadMem(if (banked) linesPerBank else totalLines,
      Vec(sectors, UInt(32.W)))
  }
  val wayStateBits = tagBits + sectors * (2 + compBits) + ageBits
  val setStateBits = ways * wayStateBits
  val stateBanks = Seq.tabulate(numBanks) { _ =>
    val m = Module(new L2StateArray(
      if (banked) setsPerBank else sets, ways, sectors, tagBits, ageBits,
      compBits))
    m.io.clock := clock
    m.io.reset := reset.asBool
    m.io.we := false.B
    m.io.waddr := 0.U(bankSetBits.W)
    m.io.wdata := 0.U(setStateBits.W)
    m.io.clear := false.B
    m.io.r0_addr := 0.U(bankSetBits.W)
    m.io.r1_addr := 0.U(bankSetBits.W)
    m
  }
  // Per-bank state write/clear controls, driven by the slot, fill, flush and
  // coherence engines below. In banked mode two engines can target different
  // banks in the same cycle; same-bank slot/fill collisions are interlocks.
  val stateWe = Wire(Vec(numBanks, Bool()))
  val stateWAddr = Wire(Vec(numBanks, UInt(bankSetBits.W)))
  val stateWData = Wire(Vec(numBanks, UInt(setStateBits.W)))
  val stateClear = WireDefault(false.B)
  for (b <- 0 until numBanks) {
    stateWe(b) := false.B
    stateWAddr(b) := 0.U(bankSetBits.W)
    stateWData(b) := 0.U(setStateBits.W)
  }
  def stateWrite(bank: UInt, addr: UInt, data: UInt): Unit = {
    for (b <- 0 until numBanks) {
      when(if (numBanks == 1) true.B else bank === b.U) {
        stateWe(b) := true.B
        stateWAddr(b) := bankSet(addr)
        stateWData(b) := data
      }
    }
  }
  def dataWrite(set: UInt, way: UInt, wdata: Vec[UInt],
                wmask: Seq[Bool]): Unit = {
    val bank = bankOfSet(set)
    val baddr = bankLineIndex(set, way)
    for (b <- 0 until numBanks) {
      when(if (numBanks == 1) true.B else bank === b.U) {
        dataBanks(b).write(baddr, wdata, wmask)
      }
    }
  }
  def compWrite(set: UInt, way: UInt, vals: Vec[UInt]): Unit = {
    val bank = bankOfSet(set)
    val baddr = bankLineIndex(set, way)
    for (b <- 0 until numBanks) {
      when(if (numBanks == 1) true.B else bank === b.U) {
        compValBanks(b).write(baddr, vals)
      }
    }
  }
  def compWriteMask(set: UInt, way: UInt, vals: Vec[UInt],
                    mask: Seq[Bool]): Unit = {
    val bank = bankOfSet(set)
    val baddr = bankLineIndex(set, way)
    for (b <- 0 until numBanks) {
      when(if (numBanks == 1) true.B else bank === b.U) {
        compValBanks(b).write(baddr, vals, mask)
      }
    }
  }
  for (b <- 0 until numBanks) {
    stateBanks(b).io.we := stateWe(b)
    stateBanks(b).io.waddr := stateWAddr(b)
    stateBanks(b).io.wdata := stateWData(b)
    stateBanks(b).io.clear := stateClear
  }
  val dirtyCount = RegInit(0.U(log2Ceil(totalLines + 1).W))
  // G4.2b counters/fault inputs for the slot engine (summed below).
  val eccCorrInc = WireDefault(0.U(5.W))
  val eccUncInc = WireDefault(0.U(5.W))
  val sectorPartialInc = WireDefault(false.B)
  val sectorWbInc = WireDefault(0.U(sectors.W))
  val eccFaultReg = RegInit(false.B)
  // G4.2f ECC scrub events and G4.2g.2 sideband events (summed into counters
  // below).
  val policyEvictFirstInc = WireDefault(false.B)
  val policyBypassInc = WireDefault(false.B)
  val sidebandReqInc = WireDefault(false.B)
  val sidebandRejectInc = WireDefault(false.B)
  val sidebandFaultReg = RegInit(false.B)
  val scrubSchedInc = WireDefault(false.B)
  val scrubCompleteInc = WireDefault(false.B)
  val scrubFaultInc = WireDefault(false.B)
  val scrubArrayRepairInc = WireDefault(false.B)
  val eccScrubFaultReg = RegInit(false.B)
  val scrubPending = RegInit(0.U(8.W))
  // Compression event masks for the counters (one event per cycle).
  val compNewSlotMask = WireDefault(0.U(sectors.W))
  val compNewFillMask = WireDefault(0.U(sectors.W))
  val compLineEvent = WireDefault(false.B)
  val compDecompMask = WireDefault(0.U(sectors.W))
  val compAvoidedWrSlotMask = WireDefault(0.U(sectors.W))
  val compAvoidedWrFillMask = WireDefault(0.U(sectors.W))
  val compAvoidedRdEvent = WireDefault(false.B)
  // G3.5d sector-fill evidence event wires.
  val sectorMaskMergeInc = WireDefault(false.B)
  val sectorUpgradeInc = WireDefault(false.B)
  val sectorPartialInstallInc = WireDefault(false.B)
  val sectorInstallCount = WireDefault(0.U(8.W))
  val sectorFillMaskForStats = WireDefault(0.U(sectors.W))
  val sectorPartialFillInc = WireDefault(false.B)

  // A set word packs one {tag, sector valid, sector dirty, sector compression
  // tag, age} record per way, way 0 in the low bits (the Verilog model writes
  // way `w` at `w * wayStateBits`).
  def setWay(word: UInt, w: Int): UInt =
    word((w + 1) * wayStateBits - 1, w * wayStateBits)
  def wayAt(word: UInt, w: UInt): UInt =
    VecInit(Seq.tabulate(ways)(i => setWay(word, i)))(w)
  def wayTag(ws: UInt): UInt = ws(tagBits - 1, 0)
  def wayValidVec(ws: UInt): UInt =
    ws(tagBits + sectors - 1, tagBits)
  def wayDirtyVec(ws: UInt): UInt =
    ws(tagBits + 2 * sectors - 1, tagBits + sectors)
  def wayCompVec(ws: UInt): UInt =
    ws(tagBits + 2 * sectors + compStateBits - 1, tagBits + 2 * sectors)
  def wayValid(ws: UInt): Bool = wayValidVec(ws).orR
  def wayDirty(ws: UInt): Bool = wayDirtyVec(ws).orR
  def wayAge(ws: UInt): UInt =
    ws(tagBits + 2 * sectors + compStateBits + ageBits - 1,
      tagBits + 2 * sectors + compStateBits)
  def packWay(tag: UInt, validVec: UInt, dirtyVec: UInt, compVec: UInt,
              age: UInt): UInt = Cat(age, compVec, dirtyVec, validVec, tag)
  def allSectors(b: Bool): UInt = Fill(sectors, b)
  def updateWayVec(word: UInt, way: UInt, tag: UInt, validVec: UInt,
                   dirtyVec: UInt, compVec: UInt): UInt =
    VecInit(Seq.tabulate(ways) { w =>
      Mux(way === w.U,
        packWay(tag, validVec, dirtyVec, compVec, wayAge(setWay(word, w))),
        setWay(word, w))
    }).asUInt
  /** Rewrite one way, leaving every other way (and this way's age) alone. */
  def updateWay(word: UInt, way: UInt, tag: UInt, valid: Bool, dirty: Bool,
                compVec: UInt): UInt =
    updateWayVec(word, way, tag, allSectors(valid), allSectors(dirty), compVec)
  /** Rewrite one way and age-touch the whole set: the accessed way becomes
    * MRU (age 0) and every other way ages by one (saturating at ways - 1).
    */
  def placeWayVec(word: UInt, way: UInt, tag: UInt, validVec: UInt,
                  dirtyVec: UInt, compVec: UInt, evictFirst: Bool): UInt = {
    val maxAge = (ways - 1).U(ageBits.W)
    VecInit(Seq.tabulate(ways) { w =>
      val ws = setWay(word, w)
      val oldAge = wayAge(ws)
      val isSel = way === w.U
      // Default policy promotes the accessed way to MRU and ages the rest.
      // Streaming/evict-first marks the accessed way as the oldest victim
      // and leaves the other ways' ages unchanged (bounded replacement hint).
      val newAge = Mux(evictFirst,
        Mux(isSel, maxAge, oldAge),
        Mux(isSel, 0.U(ageBits.W),
          Mux(oldAge === maxAge, maxAge, oldAge + 1.U)))
      Mux(isSel, packWay(tag, validVec, dirtyVec, compVec, newAge),
        packWay(wayTag(ws), wayValidVec(ws), wayDirtyVec(ws),
          wayCompVec(ws), newAge))
    }).asUInt
  }
  def touchWayVec(word: UInt, way: UInt, tag: UInt, validVec: UInt,
                  dirtyVec: UInt, compVec: UInt): UInt =
    placeWayVec(word, way, tag, validVec, dirtyVec, compVec, false.B)
  def touchWay(word: UInt, way: UInt, tag: UInt, valid: Bool, dirty: Bool,
               compVec: UInt): UInt =
    touchWayVec(word, way, tag, allSectors(valid), allSectors(dirty), compVec)
  def placeWay(word: UInt, way: UInt, tag: UInt, valid: Bool, dirty: Bool,
               compVec: UInt, evictFirst: Bool): UInt =
    placeWayVec(word, way, tag, allSectors(valid), allSectors(dirty),
      compVec, evictFirst)

  /** Sector containing `a` and the one-hot mask selecting it. */
  def sectorOf(a: UInt): UInt = a(sectorBits + log2Ceil(sectors) - 1,
    sectorBits)
  def sectorMask(a: UInt): UInt =
    (1.U(sectors.W) << sectorOf(a))(sectors - 1, 0)
  def strobeSectors(strb: UInt): UInt =
    VecInit(Seq.tabulate(sectors)(s =>
      strb((s + 1) * sectorBytes - 1, s * sectorBytes).orR)).asUInt
  /** Byte strobe selecting only the sectors marked dirty. */
  def dirtyStrobe(dirtyVec: UInt): UInt =
    VecInit(Seq.tabulate(sectors)(s =>
      Fill(sectorBytes, dirtyVec(s)))).asUInt

  // ------------------------------------------- zero/constant compression
  // Each sector carries a 2-bit tag: raw (the data array holds it), all-zero,
  // or all-same-word (the value memory holds the repeated word). A compressed
  // sector has no valid codewords in the data array, so decode skips it.
  def sectorOfLine(line: UInt, s: Int): UInt =
    line((s + 1) * sectorBytes * 8 - 1, s * sectorBytes * 8)
  def compTagOf(vec: UInt, s: Int): UInt =
    vec((s + 1) * compBits - 1, s * compBits)
  /** Classify one sector: returns (tag, repeated word). */
  def compressSector(sec: UInt): (UInt, UInt) = {
    val w0 = sec(31, 0)
    val same = (1 until wordsPerSector)
      .map(i => sec(32 * i + 31, 32 * i) === w0).reduce(_ && _)
    val zero = sec === 0.U
    (Mux(zero, compZero, Mux(same, compConst, compRaw)), w0)
  }
  /** Rebuild one sector from its tag/value, leaving raw data untouched. */
  def expandSector(raw: UInt, tag: UInt, value: UInt): UInt =
    Mux(tag === compZero, 0.U,
      Mux(tag === compConst, Fill(wordsPerSector, value), raw))
  /** Rebuild a whole line from the raw (ECC-decoded) data and the tags. */
  def expandLine(raw: UInt, tagVec: UInt, values: Vec[UInt]): UInt =
    Cat(Seq.tabulate(sectors)(s =>
      expandSector(sectorOfLine(raw, s), compTagOf(tagVec, s), values(s)))
      .reverse)
  /** True when every sector is valid and represented by metadata alone. */
  def allSectorsCompressed(tagVec: UInt, validVec: UInt): Bool =
    (0 until sectors)
      .map(s => validVec(s) && compTagOf(tagVec, s) =/= compRaw)
      .reduce(_ && _)
  /** Treat invalid sectors as metadata-only so stale array words cannot raise
    * phantom ECC errors or expand stale data in a partially filled line. */
  def validCompVec(tagVec: UInt, validVec: UInt): UInt =
    Cat(Seq.tabulate(sectors)(sec =>
      Mux(validVec(sec), compTagOf(tagVec, sec), compZero)).reverse)

  // ------------------------------------------------------- SECDED (39,32)
  /** Encode 32 data bits into a 39-bit SECDED codeword. */
  def eccEncode32(d: UInt): UInt = {
    // Index 0 is the overall parity bit; Hamming position p (1..38) is bit p.
    val code = Array.fill[Bool](eccBits)(false.B)
    for (i <- 0 until eccDataBits) { code(eccDataPos(i)) = d(i) }
    for (p <- eccParityPos) {
      val contrib = (0 until eccDataBits)
        .filter(i => (eccDataPos(i) & p) != 0)
        .map(i => d(i))
      code(p) = contrib.reduce(_ ^ _)
    }
    // SECDED overall bit: parity over the 32 data and 6 Hamming bits.
    code(0) = code.drop(1).reduce(_ ^ _)
    VecInit(code.toSeq).asUInt
  }
  /** Decode a codeword: (data, single-bit/overall corrected, double-bit). */
  def eccDecode32(raw: UInt): (UInt, Bool, Bool) = {
    val code = raw(eccBits - 1, 0)
    val syndrome = (1 until eccBits).foldLeft(0.U(log2Ceil(eccBits).W)) {
      case (s, p) => Mux(code(p), s ^ p.U, s)
    }
    val overallBad = (0 until eccBits).map(i => code(i)).reduce(_ ^ _)
    val single = syndrome =/= 0.U && overallBad
    val double = syndrome =/= 0.U && !overallBad
    val fixed = WireDefault(code)
    when(single) { fixed := code ^ (1.U(eccBits.W) << syndrome) }
    val data = VecInit(eccDataPos.map(p => fixed(p))).asUInt
    val corrected = single || (syndrome === 0.U && overallBad)
    (data, corrected, double)
  }
  /** Decode a raw line into (512-bit data, corrected count, bad count).
    *
    * Compressed sectors are skipped: their data-array words are stale by
    * design (the tag/value is the canonical copy), so decoding them would
    * report phantom ECC errors. `decodeLine` expands the compressed sectors
    * from metadata after the raw sectors have been decoded.
    */
  def eccDecodeLine(raw: UInt, compVec: UInt): (UInt, UInt, UInt) = {
    val decoded = Seq.tabulate(words)(i => {
      val compressed = compTagOf(compVec, i / wordsPerSector) =/= compRaw
      val (data, corr, bad) =
        eccDecode32(raw((i + 1) * eccBits - 1, i * eccBits))
      (data, Mux(compressed, false.B, corr), Mux(compressed, false.B, bad))
    })
    val data = Cat(decoded.map(_._1).reverse)
    val corrected = decoded.map(_._2.asUInt).reduce(_ +& _)
    val bad = decoded.map(_._3.asUInt).reduce(_ +& _)
    (data, corrected, bad)
  }
  /** Decode + expand one line: (data, corrected count, bad count). */
  def decodeLine(raw: UInt, compVec: UInt, values: Vec[UInt])
      : (UInt, UInt, UInt) = {
    val (data, corrected, bad) = eccDecodeLine(raw, compVec)
    (expandLine(data, compVec, values), corrected, bad)
  }
  /** Flip one (or two) data bits of a stored line before decode. */
  def injectLine(raw: UInt, bitIdx: UInt, double: Bool): UInt = {
    val lineWidth = words * eccBits
    val wordBits = math.max(log2Ceil(words), 1)
    val wordSel = bitIdx(4 + wordBits, 5)
    val b0 = bitIdx(4, 0)
    val b1 = (b0 + 1.U)(4, 0)
    def flipIdx(b: UInt): UInt =
      wordSel * eccBits.U + eccDataPosVec(b)
    val mask = (1.U(lineWidth.W) << flipIdx(b0)) |
      Mux(double, 1.U(lineWidth.W) << flipIdx(b1),
        0.U(lineWidth.W))
    raw ^ mask
  }

  // ------------------------------------------------------- address helpers
  // `sliceOf` returns the slice id bits (between the byte offset and the
  // per-slice set index); `setOf` is the set index inside this slice.
  def sliceOf(a: UInt): UInt =
    if (logSlices == 0) 0.U else a(offBits + logSlices - 1, offBits)
  def setOf(a: UInt): UInt =
    a(offBits + logSlices + setBits - 1, offBits + logSlices)
  def tagOf(a: UInt): UInt = a(c.addrBits - 1, offBits + logSlices + setBits)
  def lineBase(a: UInt): UInt = Cat(a(c.addrBits - 1, offBits), 0.U(offBits.W))
  def lineIndex(set: UInt, way: UInt): UInt =
    (set * ways.U + way)(idxBits - 1, 0)
  /** Reconstruct the full external line address from this slice's tag, set
    * and its fixed slice id (used for eviction, flush and atomic writebacks).
    */
  def lineOfTagSet(tag: UInt, set: UInt): UInt = {
    val sliceBits =
      if (logSlices == 0) Seq.empty[Bits] else Seq(sliceIdx.U(logSlices.W))
    // Address order is [tag][set][slice][byte offset]: the slice id is the low
    // line-index bit, the per-slice set index sits above it.
    Cat(Seq(tag, set) ++ sliceBits ++ Seq(0.U(offBits.W)))
  }

  // --------------------------------------------------------- request slots
  /** One in-flight device request. `state` drives the slot engine. */
  class L2Slot extends Bundle {
    val valid = Bool()
    val id = UInt(4.W)
    val addr = UInt(c.addrBits.W)
    val write = Bool()
    val atomic = Bool()
    val sectorMask = UInt(sectors.W)
    val data = UInt(c.dataBits.W)
    val strb = UInt((c.dataBits / 8).W)
    val atomicOp = UInt(3.W)
    val atomicSize = UInt(2.W)
    val atomicData = UInt(64.W)
    val atomicCmp = UInt(64.W)
    val atomicSigned = Bool()
    val effPolicy = UInt(2.W)
    val state = UInt(4.W)
    val way = UInt(wayBits.W)
    val mshr = UInt(mshrBits.W)
    val victimDirty = Bool()
    val victimDirtyVec = UInt(sectors.W)
    val compVec = UInt(compStateBits.W)
    val compVals = Vec(sectors, UInt(32.W))
    val victimCompVec = UInt(compStateBits.W)
    val allCompressed = Bool()
    val rdata = UInt(lineBits.W)
    val respData = UInt(lineBits.W)
    val eccCorrected = UInt(5.W)
    val eccBad = UInt(5.W)
    // G4.2f: whether this read-hit decode came from an armed injection and
    // which bit was flipped (used to persist the fault when scrub is off and
    // to prove the scrub repair when it is on).
    val injected = Bool()
    val injectBit = UInt(10.W)
    val scrubData = UInt(lineBits.W)
    val scrubToAtomic = Bool()
    val scrubMask = UInt(sectors.W)
  }
  val slotT = new L2Slot
  val sl = RegInit(VecInit(Seq.fill(slots)(0.U.asTypeOf(slotT))))

  val (qIdle :: qLookup :: qReadWait :: qReadHit :: qReadVictim :: qEmitFill ::
    qWaitMshr :: qNeedMshr :: qNeedWay :: qAtomicIssue :: qWaitMem :: qResp ::
    qScrubWait :: qCleanWb :: qCleanIssue :: Nil) = Enum(15)

  // --------------------------------------------------------------- MSHRs
  val mshrValid = RegInit(VecInit(Seq.fill(mshrEntries)(false.B)))
  val mshrSet = RegInit(VecInit(Seq.fill(mshrEntries)(0.U(setBits.W))))
  val mshrTag = RegInit(VecInit(Seq.fill(mshrEntries)(0.U(tagBits.W))))
  val mshrWay = RegInit(VecInit(Seq.fill(mshrEntries)(0.U(wayBits.W))))
  // G3.5d: sectors this fill will fetch/install (union of coalesced misses).
  val mshrMask = RegInit(VecInit(Seq.fill(mshrEntries)(0.U(sectors.W))))
  // G4.2g.2: per-request effective policy captured into the MSHR at
  // allocation so fill install uses the requesting slot's policy.
  val mshrPolicy = RegInit(VecInit(Seq.fill(mshrEntries)(0.U(2.W))))

  def mshrMatches(set: UInt, tag: UInt): Vec[Bool] =
    VecInit(Seq.tabulate(mshrEntries)(i =>
      mshrValid(i) && mshrSet(i) === set && mshrTag(i) === tag))
  def wayReserved(set: UInt, way: UInt): Bool =
    VecInit(Seq.tabulate(mshrEntries)(i =>
      mshrValid(i) && mshrSet(i) === set && mshrWay(i) === way))
      .asUInt.orR

  /** Pick a victim way for `set` (whose state word is `word`): free ways
    * first (not reserved by an MSHR), then the unreserved way with the oldest
    * age. Returns `(hasVictim, way)`.
    */
  def pickVictim(set: UInt, word: UInt): (Bool, UInt) = {
    val free = VecInit(Seq.tabulate(ways)(w =>
      !wayValid(setWay(word, w)) && !wayReserved(set, w.U)))
    val validNotReserved = VecInit(Seq.tabulate(ways)(w =>
      wayValid(setWay(word, w)) && !wayReserved(set, w.U)))
    val maxAge = VecInit(Seq.tabulate(ways)(w =>
      Mux(validNotReserved(w), wayAge(setWay(word, w)), 0.U(ageBits.W))))
      .reduce((a, b) => Mux(a >= b, a, b))
    val lru = VecInit(Seq.tabulate(ways)(w =>
      validNotReserved(w) && wayAge(setWay(word, w)) === maxAge))
    val has = free.asUInt.orR || lru.asUInt.orR
    val way = Mux(free.asUInt.orR, PriorityEncoder(free).pad(wayBits), PriorityEncoder(lru).pad(wayBits))
    (has, way)
  }

  // ---------------------------------------------------- memory transaction
  // kind: 0 fill, 1 writeback, 2 write-through store, 3 atomic RMW,
  // 4 ECC scrub-on-read corrective full-line writeback.
  val kFill = 0.U(3.W)
  val kWriteback = 1.U(3.W)
  val kWriteThrough = 2.U(3.W)
  val kAtomic = 3.U(3.W)
  val kScrub = 4.U(3.W)

  class L2MemTxn extends Bundle {
    val kind = UInt(3.W)
    val addr = UInt(c.addrBits.W)
    val data = UInt(lineBits.W)
    val strb = UInt(lineBytes.W)
    val id = UInt(4.W)
    val mshr = UInt(mshrBits.W)
    val slot = UInt(slotBits.W)
    val sectorMask = UInt(sectors.W)
    val atomicOp = UInt(3.W)
    val atomicSize = UInt(2.W)
    val atomicData = UInt(64.W)
    val atomicCmp = UInt(64.W)
    val atomicSigned = Bool()
    // G4.2f: bypass fill (no-allocate policy) and injected scrub fault.
    val bypass = Bool()
    val scrubFail = Bool()
  }
  val txnT = new L2MemTxn
  val memQ = Module(new Queue(txnT, 8))
  val enqValid = WireDefault(false.B)
  val enqBits = WireDefault(0.U.asTypeOf(txnT))
  memQ.io.enq.valid := enqValid
  memQ.io.enq.bits := enqBits
  memQ.io.deq.ready := false.B
  /** Byte strobe selecting the sectors in `mask`. */
  def sectorStrobeBytes(mask: UInt): UInt =
    VecInit(Seq.tabulate(sectors)(sec => Fill(sectorBytes, mask(sec)))).asUInt
  /** Queue one bounded ECC scrub-on-read corrected writeback for a slot. The
    * mask keeps partial-line scrubs from overwriting unrequested sectors. */
  def enqueueScrub(slotIdx: UInt, data: UInt, mask: UInt): Unit = {
    enqValid := true.B
    enqBits.kind := kScrub
    enqBits.addr := lineBase(sl(slotIdx).addr)
    enqBits.data := data
    enqBits.strb := sectorStrobeBytes(mask)
    enqBits.id := sl(slotIdx).id
    enqBits.slot := slotIdx
    enqBits.sectorMask := 0.U
    enqBits.scrubFail := io.scrubFaultInject
    scrubSchedInc := true.B
  }

  // Shared response/issue view: for 64 B lines the external transaction is a
  // single beat and preserves the historical issue/response timing exactly;
  // for opt-in 128 B lines a serial two-beat engine assembles the full line
  // before presenting one line-level response to the slot/fill logic.
  val lineRespFire = WireDefault(false.B)
  val lineRespTxn = WireDefault(0.U.asTypeOf(txnT))
  val lineRespData = WireDefault(0.U(lineBits.W))
  val pendAnyW = WireDefault(false.B)
  val pendCountW = WireDefault(0.U(4.W))
  val pendPeakW = WireDefault(0.U(4.W))
  val issueFireW = WireDefault(false.B)
  val pendNextW = WireDefault(0.U(4.W))
  val conflictStallW = WireDefault(false.B)
  val depthStallW = WireDefault(false.B)
  val statRespFireW = WireDefault(false.B)
  val statRespLatencyW = WireDefault(0.U(32.W))
  val cycleCount = RegInit(0.U(32.W))
  cycleCount := cycleCount + 1.U
  val deq = memQ.io.deq
  val deqValid = deq.valid
  val memFire = io.mem.req.valid && io.mem.req.ready
  val pipeDepth = if (c.l2Pipe) c.l2PipeDepth else 1

  if (beats == 1) {
    // A3b external transaction table. With l2Pipe=false the table has one
    // entry and the valid/issue/response timing is identical to the old single
    // `memWait` register. With l2Pipe=true up to `pipeDepth` (2 or 4)
    // transactions may be in flight; requests carry their table slot index as
    // the 4-bit external memory id and responses are routed by that id.
    val pendIdxBits = math.max(log2Ceil(pipeDepth), 1)
    val tagIdBits = math.max(log2Ceil(pipeDepth), 1)
    class L2Pend extends Bundle {
      val txn = new L2MemTxn
      val issueCycle = UInt(32.W)
    }
    val pendT = new L2Pend
    val memPendValid = RegInit(VecInit(Seq.fill(pipeDepth)(false.B)))
    val memPend = RegInit(VecInit(Seq.fill(pipeDepth)(0.U.asTypeOf(pendT))))

    val freePendVec = VecInit((0 until pipeDepth).map(i => !memPendValid(i)))
    val freePendAny = freePendVec.asUInt.orR
    val allocPendIdx = PriorityEncoder(freePendVec).pad(pendIdxBits)
    val pendAny = memPendValid.asUInt.orR
    val deqLine = lineBase(deq.bits.addr)
    val sameLineConflict = VecInit((0 until pipeDepth).map(i =>
      memPendValid(i) && lineBase(memPend(i).txn.addr) === deqLine))
      .asUInt.orR
    val pendAtomic = VecInit((0 until pipeDepth).map(i =>
      memPendValid(i) && memPend(i).txn.kind === kAtomic)).asUInt.orR
    val atomicConflict = (deq.bits.kind === kAtomic && pendAny) ||
      (pendAtomic && deq.bits.kind =/= kAtomic)
    val conflictBlock = sameLineConflict || atomicConflict
    val issueAllowed = freePendAny && !conflictBlock

    io.mem.req.valid := deqValid && issueAllowed
    io.mem.req.bits.write := deq.bits.kind === kWriteback ||
      deq.bits.kind === kWriteThrough || deq.bits.kind === kScrub
    io.mem.req.bits.addr := Mux(deq.bits.kind === kFill,
      lineBase(deq.bits.addr), deq.bits.addr)
    io.mem.req.bits.data := deq.bits.data
    io.mem.req.bits.strb := Mux(deq.bits.kind === kFill,
      Fill(c.dataBits / 8, 1.U(1.W)), deq.bits.strb)
    // In the default serial mode preserve the historical pass-through id
    // (always zero from the integrated masters). In pipelined mode the id is
    // the pending-table slot tag used to route out-of-order responses.
    val reqId = if (c.l2Pipe)
      Cat(0.U((4 - tagIdBits).W), allocPendIdx)
    else deq.bits.id
    io.mem.req.bits.id := reqId
    io.mem.req.bits.atomic := deq.bits.kind === kAtomic
    io.mem.req.bits.atomicOp := Mux(deq.bits.kind === kAtomic,
      deq.bits.atomicOp, 0.U)
    io.mem.req.bits.atomicSize := Mux(deq.bits.kind === kAtomic,
      deq.bits.atomicSize, 0.U)
    io.mem.req.bits.atomicData := Mux(deq.bits.kind === kAtomic,
      deq.bits.atomicData, 0.U)
    io.mem.req.bits.atomicCmp := Mux(deq.bits.kind === kAtomic,
      deq.bits.atomicCmp, 0.U)
    io.mem.req.bits.atomicSigned := deq.bits.kind === kAtomic &&
      deq.bits.atomicSigned
    io.mem.req.bits.cachePolicy := 0.U
    io.mem.req.bits.sectorMask := Mux(deq.bits.kind === kFill,
      deq.bits.sectorMask, 0.U)

    val respMatchVec = VecInit((0 until pipeDepth).map(i =>
      memPendValid(i) && (if (pipeDepth == 1) true.B
        else io.mem.resp.bits.id(tagIdBits - 1, 0) === i.U)))
    val respMatchAny = respMatchVec.asUInt.orR
    val respSel = PriorityEncoder(respMatchVec).pad(pendIdxBits)
    io.mem.resp.ready := (if (pipeDepth == 1) memPendValid(0) else respMatchAny)
    val respFire = io.mem.resp.valid && io.mem.resp.ready
    val respTxn = memPend(respSel).txn
    val issueFire = io.mem.req.valid && io.mem.req.ready
    when(issueFire) {
      memQ.io.deq.ready := true.B
    }
    for (i <- 0 until pipeDepth) {
      when(issueFire && allocPendIdx === i.U) {
        memPendValid(i) := true.B
        memPend(i).txn := deq.bits
        memPend(i).issueCycle := cycleCount
      }
      when(respFire && respSel === i.U) {
        memPendValid(i) := false.B
      }
    }
    val pendCount = memPendValid.map(_.asUInt).foldLeft(0.U(4.W))(_ + _)
    val pendNext = pendCount +& Mux(issueFire, 1.U, 0.U) -
      Mux(respFire, 1.U, 0.U)
    val pendPeak = Mux(pendNext > pendCount, pendNext, pendCount)
    lineRespFire := respFire
    lineRespTxn := respTxn
    lineRespData := io.mem.resp.bits.data
    pendAnyW := pendAny
    pendCountW := pendCount
    pendPeakW := pendPeak
    issueFireW := issueFire
    pendNextW := pendNext
    conflictStallW := deqValid && conflictBlock
    depthStallW := deqValid && !conflictBlock && !freePendAny
    statRespFireW := respFire
    statRespLatencyW := cycleCount - memPend(respSel).issueCycle
  } else {
    // 128 B line mode: one serial pending transaction, split into two 64 B
    // external beats (or one beat for atomics/write-through/single-half
    // writebacks). The backing ABI remains 64 B per beat.
    val xPendValid = RegInit(false.B)
    val xPendTxn = RegInit(0.U.asTypeOf(txnT))
    val xBeat = RegInit(0.U(1.W))
    val xBeatMask = RegInit(0.U(2.W))
    val xBeatSent = RegInit(false.B)
    val xBeatLow = RegInit(0.U(c.dataBits.W))
    val xIssueCycle = RegInit(0.U(32.W))

    val xLoadFire = !xPendValid && deqValid
    memQ.io.deq.ready := xLoadFire
    val dStrb = deq.bits.strb
    val dHiStrobe = dStrb(lineBytes - 1, extLineBytes).orR
    val dLoStrobe = dStrb(extLineBytes - 1, 0).orR
    val dNeedBoth = dHiStrobe && dLoStrobe
    val dNeedMask = Mux(deq.bits.kind === kFill, 3.U(2.W),
      Mux(deq.bits.kind === kAtomic || deq.bits.kind === kWriteThrough,
        1.U(2.W), Mux(dNeedBoth, 3.U(2.W),
          Mux(dHiStrobe, 2.U(2.W), 1.U(2.W)))))
    val dStartBeat = Mux(dNeedMask === 2.U, 1.U(1.W), 0.U(1.W))
    when(xLoadFire) {
      xPendValid := true.B
      xPendTxn := deq.bits
      xBeatMask := dNeedMask
      xBeat := dStartBeat
      xBeatSent := false.B
      xIssueCycle := cycleCount
    }

    val xHasBeat = xBeatMask(xBeat)
    val xBase = lineBase(xPendTxn.addr)
    val xSplit = xPendTxn.kind === kFill || xPendTxn.kind === kWriteback ||
      xPendTxn.kind === kScrub
    io.mem.req.valid := xPendValid && !xBeatSent && xHasBeat
    io.mem.req.bits.write := xPendTxn.kind === kWriteback ||
      xPendTxn.kind === kWriteThrough || xPendTxn.kind === kScrub
    io.mem.req.bits.addr := Mux(xSplit,
      xBase + Mux(xBeat === 1.U, extLineBytes.U(c.addrBits.W),
        0.U(c.addrBits.W)), xPendTxn.addr)
    io.mem.req.bits.data := Mux(xSplit,
      Mux(xBeat === 0.U, xPendTxn.data(c.dataBits - 1, 0),
        xPendTxn.data(lineBits - 1, c.dataBits)),
      xPendTxn.data(c.dataBits - 1, 0))
    io.mem.req.bits.strb := Mux(xPendTxn.kind === kFill,
      Fill(c.dataBits / 8, 1.U(1.W)),
      Mux(xSplit,
        Mux(xBeat === 0.U, xPendTxn.strb(extLineBytes - 1, 0),
          xPendTxn.strb(lineBytes - 1, extLineBytes)),
        xPendTxn.strb(extLineBytes - 1, 0)))
    io.mem.req.bits.id := xPendTxn.id
    io.mem.req.bits.atomic := xPendTxn.kind === kAtomic
    io.mem.req.bits.atomicOp := Mux(xPendTxn.kind === kAtomic,
      xPendTxn.atomicOp, 0.U)
    io.mem.req.bits.atomicSize := Mux(xPendTxn.kind === kAtomic,
      xPendTxn.atomicSize, 0.U)
    io.mem.req.bits.atomicData := Mux(xPendTxn.kind === kAtomic,
      xPendTxn.atomicData, 0.U)
    io.mem.req.bits.atomicCmp := Mux(xPendTxn.kind === kAtomic,
      xPendTxn.atomicCmp, 0.U)
    io.mem.req.bits.atomicSigned := xPendTxn.kind === kAtomic &&
      xPendTxn.atomicSigned
    io.mem.req.bits.cachePolicy := 0.U
    io.mem.req.bits.sectorMask := Mux(xPendTxn.kind === kFill,
      xPendTxn.sectorMask, 0.U)

    io.mem.resp.ready := xPendValid && xBeatSent
    val xReqFire = io.mem.req.valid && io.mem.req.ready
    val xRespFire = io.mem.resp.valid && io.mem.resp.ready
    when(xReqFire) { xBeatSent := true.B }
    when(xRespFire) {
      val beatResp = io.mem.resp.bits.data
      val xMoreBeat = xBeat === 0.U && xBeatMask(1)
      val xLineData = Mux(xPendTxn.kind === kFill,
        Mux(xMoreBeat, xBeatLow.pad(lineBits), Cat(beatResp, xBeatLow)),
        Mux(xPendTxn.kind === kAtomic,
          Cat(0.U((lineBits - c.dataBits).W), beatResp),
          0.U(lineBits.W)))
      when(xPendTxn.kind === kFill && xMoreBeat) {
        xBeatLow := beatResp
      }
      xBeatSent := false.B
      when(xMoreBeat) {
        xBeat := 1.U
      }.otherwise {
        xPendValid := false.B
        lineRespFire := true.B
        lineRespTxn := xPendTxn
        lineRespData := xLineData
      }
    }
    pendAnyW := xPendValid
    pendCountW := xPendValid.asUInt
    pendPeakW := xPendValid.asUInt
    issueFireW := xReqFire
    pendNextW := xPendValid.asUInt
    conflictStallW := false.B
    depthStallW := false.B
    statRespFireW := lineRespFire
    statRespLatencyW := Mux(lineRespFire, cycleCount - xIssueCycle, 0.U)
  }
  val pendAny = pendAnyW
  val pendCount = pendCountW
  val pendPeak = pendPeakW
  val issueFire = issueFireW

  // ------------------------------------------------------- tag lookup wires
  val inSet = setOf(io.in.req.bits.addr)
  val inTag = tagOf(io.in.req.bits.addr)
  val inSector = sectorOf(io.in.req.bits.addr)
  val fullSectorMask = ((1 << sectors) - 1).U(sectors.W)
  val inReqMask = if (c.sectorFill) {
    val raw = io.in.req.bits.sectorMask
    Mux(raw.orR, raw, fullSectorMask)
  } else sectorMask(io.in.req.bits.addr)
  val inBank = bankOfSet(inSet)
  for (b <- 0 until numBanks) {
    stateBanks(b).io.r0_addr := bankSet(inSet)
  }
  val inSetWord = if (numBanks == 1) stateBanks(0).io.r0_data
    else VecInit(stateBanks.map(_.io.r0_data))(inBank)
  val inHitVec = VecInit(Seq.tabulate(ways)(w =>
    (if (c.sectorFill)
      ((wayValidVec(setWay(inSetWord, w)) & inReqMask) === inReqMask)
     else wayValidVec(setWay(inSetWord, w))(inSector)) &&
      wayTag(setWay(inSetWord, w)) === inTag))
  val inHit = inHitVec.asUInt.orR
  val inHitWay = PriorityEncoder(inHitVec).pad(wayBits)
  val inSameTagVec = VecInit(Seq.tabulate(ways)(w =>
    wayValidVec(setWay(inSetWord, w)).orR &&
      wayTag(setWay(inSetWord, w)) === inTag))
  val inSameTag = inSameTagVec.asUInt.orR
  val inSameTagWay = PriorityEncoder(inSameTagVec).pad(wayBits)
  val inPresentMask = if (c.sectorFill)
    Mux(inSameTag, wayValidVec(wayAt(inSetWord, inSameTagWay)), 0.U(sectors.W))
  else 0.U(sectors.W)

  val atomicVec = VecInit(sl.map(s => s.valid && s.atomic))
  val atomicAny = atomicVec.asUInt.orR
  val atomicIdx = PriorityEncoder(atomicVec).pad(slotBits)

  // ------------------------------------------------------------ flush FSM
  val fsIdle :: fsStart :: fsScan :: fsRead :: fsWrite :: fsDrain :: Nil = Enum(6)
  val fsm = RegInit(fsIdle)
  val flushPend = RegInit(false.B)
  val invPend = RegInit(false.B)
  val flushIdx = RegInit(0.U(log2Ceil(totalLines + 1).W))
  val flushRdata = RegInit(0.U(lineBits.W))
  val flushRdPend = RegInit(false.B)
  val flushDonePulse = WireDefault(false.B)
  val flushReq = io.flushStart || flushPend
  val invReq = io.invalidate || invPend
  val flushBusy = flushPend || fsm =/= fsIdle

  // Shared synchronous-read port: one tag-directed line read per cycle. The
  // compression value memory is read with the same address; a fully
  // compressed line suppresses the data-array read because the metadata is
  // the only copy (counted as an avoided read).
  val readAddr = WireDefault(0.U(idxBits.W))
  val dataReadEnable = WireDefault(true.B)
  val readBank = bankOfLineIndex(readAddr)
  val dataReadOuts = VecInit(Seq.tabulate(numBanks) { b =>
    val sel = if (numBanks == 1) true.B else readBank === b.U
    dataBanks(b).read(lineToBankAddr(readAddr),
      dataReadEnable && sel).asUInt
  })
  val compValOuts = VecInit(Seq.tabulate(numBanks) { b =>
    val sel = if (numBanks == 1) true.B else readBank === b.U
    compValBanks(b).read(lineToBankAddr(readAddr), sel)
  })
  def readDataAt(bank: UInt) =
    if (numBanks == 1) dataReadOuts(0) else dataReadOuts(bank)
  def readCompAt(bank: UInt) =
    if (numBanks == 1) compValOuts(0) else compValOuts(bank)
  val rdPend = RegInit(false.B)
  val rdSlot = RegInit(0.U(slotBits.W))
  val rdNext = RegInit(qIdle)
  val rdBank = RegInit(0.U(1.W))
  when(rdPend) {
    val rdataLine = readDataAt(rdBank)
    val compValLine = readCompAt(rdBank)
    val cvec = Mux(rdNext === qReadVictim, sl(rdSlot).victimCompVec,
      sl(rdSlot).compVec)
    val injectNow = rdNext === qReadHit && io.eccInject.valid &&
      lineBase(sl(rdSlot).addr) === lineBase(io.eccInject.addr)
    val raw = Mux(injectNow,
      injectLine(rdataLine, io.eccInject.bit, io.eccInject.double), rdataLine)
    val (fixed, corr, bad) = decodeLine(raw, cvec, compValLine)
    sl(rdSlot).rdata := fixed
    sl(rdSlot).compVals := compValLine
    sl(rdSlot).eccCorrected := corr
    sl(rdSlot).eccBad := bad
    sl(rdSlot).injected := injectNow
    sl(rdSlot).injectBit := io.eccInject.bit
    sl(rdSlot).state := rdNext
    rdPend := false.B
    when(rdNext === qReadHit && sl(rdSlot).allCompressed) {
      compAvoidedRdEvent := true.B
    }
  }
  when(flushRdPend) {
    val w = if (logWays > 0) flushIdx(logWays - 1, 0) else 0.U(wayBits.W)
    val fsetNow = if (logWays > 0)
      (flushIdx >> logWays)(setBits - 1, 0) else flushIdx(setBits - 1, 0)
    val fbankNow = bankOfSet(fsetNow)
    val fr1 = if (numBanks == 1) stateBanks(0).io.r1_data
      else VecInit(stateBanks.map(_.io.r1_data))(fbankNow)
    val fw = wayAt(fr1, w)
    val (fixed, _, _) = decodeLine(readDataAt(fbankNow),
      validCompVec(wayCompVec(fw), wayValidVec(fw)), readCompAt(fbankNow))
    flushRdata := fixed
    flushRdPend := false.B
  }

  // ------------------------------------------------- host-coherence FSM
  // This is the G4.3 coherent host aperture. A host write to device memory is
  // announced before it commits: the L2 waits until the device stream is
  // completely idle, writes back a dirty copy of the line, invalidates it, and
  // pulses `done`. While either `io.coh.valid` or the FSM is active, no new
  // device request is accepted, so a device line fill cannot install a stale
  // line between the host invalidate and the host store.
  val cIdle :: cLookup :: cRead :: cClean :: cWaitClean :: cInv :: cDone :: Nil =
    Enum(7)
  val cohState = RegInit(cIdle)
  val cohAddrReg = Reg(UInt(c.addrBits.W))
  val cohSet = Reg(UInt(setBits.W))
  val cohTag = Reg(UInt(tagBits.W))
  val cohWay = Reg(UInt(wayBits.W))
  val cohHitReg = RegInit(false.B)
  val cohDirtyReg = RegInit(false.B)
  val cohRdata = RegInit(0.U(lineBits.W))
  val cohRdPend = RegInit(false.B)
  val cohDone = RegInit(false.B)
  // Edge-triggered request latch: one coherence operation per rising edge of
  // `io.coh.valid`. This keeps back-to-back host stores independent even if a
  // new `valid` arrives before the previous `done` level has fallen.
  val cohPrevValid = RegInit(false.B)
  val cohReqPend = RegInit(false.B)
  when(cohRdPend) {
    val cbankNow = bankOfSet(cohSet)
    val cr1 = if (numBanks == 1) stateBanks(0).io.r1_data
      else VecInit(stateBanks.map(_.io.r1_data))(cbankNow)
    val cw = wayAt(cr1, cohWay)
    val (fixed, _, _) = decodeLine(readDataAt(cbankNow),
      validCompVec(wayCompVec(cw), wayValidVec(cw)), readCompAt(cbankNow))
    cohRdata := fixed
    cohRdPend := false.B
  }
  val cohBusy = cohState =/= cIdle
  val cohActive = io.coh.valid || cohBusy
  // `done` is a handshake level for the *current* request, not a stale latch:
  // while a request is still latched and waiting to start/execute, mask it so
  // the host cannot mistake the previous operation's completion for this one.
  io.coh.done := cohDone && !cohReqPend
  io.dbgCohState := cohState

  // ------------------------------------------------------------ accept path
  // Same-line and atomic ordering: a new request is accepted only when it
  // cannot reorder against an older in-flight request in a slot. Two reads to
  // one line may coexist (they merge in the MSHR); every other same-line pair
  // waits for the older slot to retire. Atomics are serialised with respect
  // to the whole request stream, matching the uncached RMW contract.
  val inLine = lineBase(io.in.req.bits.addr)
  val inAtomic = io.in.req.bits.atomic
  val inRead = !io.in.req.bits.write && !inAtomic
  // Per-request policy sideband decode. Encoding: 0 inherit global,
  // 1 default, 2 evict-first, 3 no-allocate; 4..7 reserved (rejected loudly:
  // sticky fault + counter, safe fallback to the global policy so the request
  // still completes). With sideband disabled the field is ignored (0).
  val sideRaw = if (c.l2PolicySideband) io.in.req.bits.cachePolicy else 0.U
  val sideReserved = if (c.l2PolicySideband) sideRaw >= 4.U else false.B
  val sideExplicit = if (c.l2PolicySideband)
    (sideRaw =/= 0.U) & !sideReserved else false.B
  val sideCode = Mux(sideRaw === 1.U, 0.U(2.W),
    Mux(sideRaw === 2.U, 1.U(2.W), 2.U(2.W)))
  val acceptedPolicy = if (c.l2PolicySideband)
    Mux(sideExplicit, sideCode, io.policy) else io.policy
  val inConflict = VecInit(Seq.tabulate(slots)(i => {
    val s = sl(i)
    val sameLine = lineBase(s.addr) === inLine
    val bothReads = !s.write && !s.atomic && inRead
    s.valid && (s.atomic || inAtomic || (sameLine && !bothReads))
  })).asUInt.orR
  val freeSlotVec = VecInit(sl.map(s => !s.valid))
  val freeSlotIdx = PriorityEncoder(freeSlotVec).pad(slotBits)
  val canAccept = fsm === fsIdle && !flushReq && !invReq && !atomicAny &&
    !cohActive && freeSlotVec.asUInt.orR && !inConflict
  io.in.req.ready := canAccept
  val acceptFire = canAccept && io.in.req.valid
  when(acceptFire) {
    sl(freeSlotIdx).valid := true.B
    sl(freeSlotIdx).id := io.in.req.bits.id
    sl(freeSlotIdx).addr := io.in.req.bits.addr
    sl(freeSlotIdx).write := io.in.req.bits.write
    sl(freeSlotIdx).atomic := io.in.req.bits.atomic
    sl(freeSlotIdx).sectorMask := inReqMask
    sl(freeSlotIdx).data := io.in.req.bits.data
    sl(freeSlotIdx).strb := io.in.req.bits.strb
    sl(freeSlotIdx).atomicOp := io.in.req.bits.atomicOp
    sl(freeSlotIdx).atomicSize := io.in.req.bits.atomicSize
    sl(freeSlotIdx).atomicData := io.in.req.bits.atomicData
    sl(freeSlotIdx).atomicCmp := io.in.req.bits.atomicCmp
    sl(freeSlotIdx).atomicSigned := io.in.req.bits.atomicSigned
    sl(freeSlotIdx).effPolicy := acceptedPolicy
    sl(freeSlotIdx).state := qLookup
    sl(freeSlotIdx).victimDirty := false.B
    sl(freeSlotIdx).injected := false.B
    sl(freeSlotIdx).injectBit := 0.U
    sl(freeSlotIdx).scrubToAtomic := false.B
    sl(freeSlotIdx).scrubMask := 0.U
    sl(freeSlotIdx).eccCorrected := 0.U
    sl(freeSlotIdx).eccBad := 0.U
    when(c.l2PolicySideband.B && sideRaw =/= 0.U) {
      sidebandReqInc := true.B
      when(sideReserved) {
        sidebandRejectInc := true.B
        sidebandFaultReg := true.B
      }
    }
  }

  // -------------------------------------------------------- response path
  val respVec = VecInit(sl.map(s => s.valid && s.state === qResp))
  val respIdx = PriorityEncoder(respVec).pad(slotBits)
  io.in.resp.valid := respVec.asUInt.orR
  io.in.resp.bits.data :=
    (if (beats == 1) sl(respIdx).respData
     else Mux(sl(respIdx).atomic, sl(respIdx).respData(c.dataBits - 1, 0),
       Mux(sl(respIdx).addr(offBits - 1),
         sl(respIdx).respData(lineBits - 1, c.dataBits),
         sl(respIdx).respData(c.dataBits - 1, 0))))
  io.in.resp.bits.id := sl(respIdx).id
  io.in.resp.bits.sectorMask :=
    (if (c.sectorFill) sl(respIdx).sectorMask else MemSector.full(c))
  when(io.in.resp.valid && io.in.resp.ready) {
    sl(respIdx).valid := false.B
    sl(respIdx).state := qIdle
  }

  // ------------------------------------------------------- slot engine
  // One slot action per cycle. The action list is mutually exclusive per slot
  // state; later assignments below (fill completion, response, invalidate)
  // take priority over this block.
  def actionable(s: UInt): Bool =
    s === qLookup || s === qNeedMshr || s === qNeedWay || s === qReadHit ||
      s === qReadVictim || s === qEmitFill || s === qAtomicIssue ||
      s === qScrubWait || s === qCleanWb || s === qCleanIssue
  val selVec = VecInit(Seq.tabulate(slots)(i =>
    sl(i).valid && actionable(sl(i).state) &&
      (!atomicAny || atomicIdx === i.U)))
  val selAny = selVec.asUInt.orR
  val sel = PriorityEncoder(selVec).pad(slotBits)
  val slotSet = setOf(sl(sel).addr)
  val slotBank = bankOfSet(slotSet)
  // Fill completion writes its bank's array/tags. Without banking it blocks
  // every slot action; with two banks a slot action on the other bank can run
  // concurrently with the fill install.
  val fillResp = lineRespFire && lineRespTxn.kind === kFill
  val fillSet = mshrSet(lineRespTxn.mshr)
  val fillBank = bankOfSet(fillSet)
  val flushSet = if (logWays > 0) (flushIdx >> logWays)(setBits - 1, 0)
    else flushIdx(setBits - 1, 0)
  val flushBank = bankOfSet(flushSet)
  val cohBank = bankOfSet(cohSet)
  val selValid = if (banked)
    selAny && fsm === fsIdle && !cohBusy &&
      (!fillResp || slotBank =/= fillBank)
  else selAny && !fillResp && fsm === fsIdle

  // Per-bank state-word read routing: the flush scanner, coherence sequencer,
  // fill completion and selected slot action use their owning bank's r1 port.
  // In banked mode a fill install and a slot action on different banks both
  // read/write their own bank in the same cycle; same-bank collisions are
  // blocked by selValid above.
  for (b <- 0 until numBanks) {
    val addr = WireDefault(0.U(setBits.W))
    when(selValid && (if (numBanks == 1) true.B else slotBank === b.U)) {
      addr := slotSet
    }
    when(cohBusy && (if (numBanks == 1) true.B else cohBank === b.U)) {
      addr := cohSet
    }
    when(fsm =/= fsIdle && (if (numBanks == 1) true.B else flushBank === b.U)) {
      addr := flushSet
    }
    when(fillResp && (if (numBanks == 1) true.B else fillBank === b.U)) {
      addr := fillSet
    }
    stateBanks(b).io.r1_addr := bankSet(addr)
  }
  def r1At(bank: UInt): UInt =
    if (numBanks == 1) stateBanks(0).io.r1_data
    else VecInit(stateBanks.map(_.io.r1_data))(bank)
  val slotSetWord = r1At(slotBank)
  val fillSetWord = r1At(fillBank)
  val cohSetWord = r1At(cohBank)
  val flushSetWord = r1At(flushBank)

  val mshrAllocInc = WireDefault(false.B)
  val mshrMergeInc = WireDefault(false.B)
  val mshrFullInc = WireDefault(false.B)
  val evictInc = WireDefault(false.B)

  when(selValid) {
    val set = setOf(sl(sel).addr)
    val tag = tagOf(sl(sel).addr)
    switch(sl(sel).state) {
      is(qLookup) {
        if (c.sectorFill) {
          val reqMask = Mux(sl(sel).sectorMask.orR, sl(sel).sectorMask,
            fullSectorMask)
          val hv = VecInit(Seq.tabulate(ways)(w =>
            ((wayValidVec(setWay(slotSetWord, w)) & reqMask) === reqMask) &&
              wayTag(setWay(slotSetWord, w)) === tag))
          val hit = hv.asUInt.orR
          val tagVec = VecInit(Seq.tabulate(ways)(w =>
            wayTag(setWay(slotSetWord, w)) === tag))
          val sameTag = tagVec.asUInt.orR
          val sameTagWay = PriorityEncoder(tagVec).pad(wayBits)
          val sameWord = wayAt(slotSetWord, sameTagWay)
          val presentMask = Mux(sameTag, wayValidVec(sameWord),
            0.U(sectors.W))
          when(hit) {
            val hw = PriorityEncoder(hv).pad(wayBits)
            when(!rdPend) {
              val hwWord = wayAt(slotSetWord, hw)
              val hwComp = wayCompVec(hwWord)
              val hwValid = wayValidVec(hwWord)
              val allComp = allSectorsCompressed(hwComp, hwValid)
              readAddr := lineIndex(set, hw)
              when(allComp) { dataReadEnable := false.B }
              rdPend := true.B
              rdSlot := sel
              rdNext := qReadHit
              rdBank := slotBank
              sl(sel).way := hw
              sl(sel).compVec := validCompVec(hwComp, hwValid)
              sl(sel).allCompressed := allComp
              sl(sel).state := qReadWait
            }
          }.otherwise {
            val mv = mshrMatches(set, tag)
            when(mv.asUInt.orR) {
              val mi = PriorityEncoder(mv).pad(mshrBits)
              val covered = presentMask | mshrMask(mi)
              val addMask = reqMask & ~covered
              when(addMask.orR) {
                mshrMask(mi) := mshrMask(mi) | addMask
                sectorMaskMergeInc := true.B
              }
              sl(sel).mshr := mi
              sl(sel).state := qWaitMshr
              mshrMergeInc := true.B
            }.elsewhen(sl(sel).atomic) {
              val dirtyMask = wayDirtyVec(sameWord)
              when(sameTag && dirtyMask.orR) {
                when(!rdPend) {
                  readAddr := lineIndex(set, sameTagWay)
                  sl(sel).way := sameTagWay
                  sl(sel).victimDirtyVec := dirtyMask
                  sl(sel).victimCompVec := validCompVec(
                    wayCompVec(sameWord), wayValidVec(sameWord))
                  sl(sel).victimDirty := true.B
                  sl(sel).mshr := 0.U
                  rdPend := true.B
                  rdSlot := sel
                  rdNext := qCleanWb
                  rdBank := slotBank
                  sl(sel).state := qReadWait
                }
              }.otherwise {
                when(memQ.io.enq.ready) {
                  enqValid := true.B
                  enqBits.kind := kAtomic
                  enqBits.addr := sl(sel).addr
                  enqBits.id := sl(sel).id
                  enqBits.slot := sel
                  enqBits.atomicOp := sl(sel).atomicOp
                  enqBits.atomicSize := sl(sel).atomicSize
                  enqBits.atomicData := sl(sel).atomicData
                  enqBits.atomicCmp := sl(sel).atomicCmp
                  enqBits.atomicSigned := sl(sel).atomicSigned
                  sl(sel).state := qWaitMem
                }
              }
            }.elsewhen(sl(sel).write) {
              val dirtyTouched =
                sameTag && (wayDirtyVec(sameWord) & reqMask).orR
              when(dirtyTouched) {
                when(!rdPend) {
                  readAddr := lineIndex(set, sameTagWay)
                  sl(sel).way := sameTagWay
                  sl(sel).victimDirtyVec := wayDirtyVec(sameWord)
                  sl(sel).victimCompVec := validCompVec(
                    wayCompVec(sameWord), wayValidVec(sameWord))
                  sl(sel).victimDirty := true.B
                  sl(sel).mshr := 0.U
                  rdPend := true.B
                  rdSlot := sel
                  rdNext := qCleanWb
                  rdBank := slotBank
                  sl(sel).state := qReadWait
                }
              }.otherwise {
                when(sameTag) {
                  val newValid = wayValidVec(sameWord) & ~reqMask
                  val newDirty = wayDirtyVec(sameWord) & ~reqMask
                  when(wayDirtyVec(sameWord).orR && !newDirty.orR) {
                    dirtyCount := dirtyCount - 1.U
                  }
                  stateWrite(slotBank, set,
                    updateWayVec(slotSetWord, sameTagWay, wayTag(sameWord),
                      newValid, newDirty, wayCompVec(sameWord)))
                }
                when(memQ.io.enq.ready) {
                  enqValid := true.B
                  enqBits.kind := kWriteThrough
                  enqBits.addr := sl(sel).addr
                  enqBits.data := sl(sel).data
                  enqBits.strb := sl(sel).strb
                  enqBits.id := sl(sel).id
                  enqBits.slot := sel
                  sl(sel).state := qWaitMem
                }
              }
            }.elsewhen(effNoAlloc(sl(sel).effPolicy) && ((presentMask & reqMask) === 0.U)) {
              // No requested sector is cached: bypass is authoritative for
              // the requested sectors only.
              when(memQ.io.enq.ready) {
                enqValid := true.B
                enqBits.kind := kFill
                enqBits.addr := lineBase(sl(sel).addr)
                enqBits.sectorMask := reqMask
                enqBits.id := sl(sel).id
                enqBits.slot := sel
                enqBits.bypass := true.B
                policyBypassInc := true.B
                sl(sel).state := qWaitMem
              }
            }.otherwise {
              val missMask = reqMask & ~presentMask
              val useExisting = sameTag && !wayReserved(set, sameTagWay)
              when(!mshrValid.asUInt.andR) {
                val mi =
                  PriorityEncoder(VecInit(mshrValid.map(!_))).pad(mshrBits)
                val (hasWay, victim) = pickVictim(set, slotSetWord)
                val victimWord = wayAt(slotSetWord, victim)
                val victimDirtyNow = wayValid(victimWord) &&
                  wayDirty(victimWord)
                val targetWay = Mux(useExisting, sameTagWay, victim)
                val haveTarget = useExisting || hasWay
                when(haveTarget) {
                  mshrValid(mi) := true.B
                  mshrSet(mi) := set
                  mshrTag(mi) := tag
                  mshrPolicy(mi) := sl(sel).effPolicy
                  mshrWay(mi) := targetWay
                  mshrMask(mi) := missMask
                  mshrAllocInc := true.B
                  when(!useExisting) {
                    sl(sel).victimDirty := victimDirtyNow
                    sl(sel).victimDirtyVec := wayDirtyVec(victimWord)
                    sl(sel).victimCompVec := validCompVec(
                      wayCompVec(victimWord), wayValidVec(victimWord))
                    when(wayValid(victimWord)) { evictInc := true.B }
                    when(victimDirtyNow) { dirtyCount := dirtyCount - 1.U }
                    stateWrite(slotBank, set,
                      updateWay(slotSetWord, victim, wayTag(victimWord),
                        false.B, false.B, 0.U))
                  }.otherwise {
                    sl(sel).victimDirty := false.B
                    sl(sel).victimDirtyVec := 0.U
                    sl(sel).victimCompVec := 0.U
                  }
                  sl(sel).mshr := mi
                  sl(sel).way := targetWay
                  when(!useExisting && victimDirtyNow) {
                    readAddr := lineIndex(set, victim)
                    rdPend := true.B
                    rdSlot := sel
                    rdNext := qReadVictim
                    rdBank := slotBank
                    sl(sel).state := qReadWait
                  }.otherwise {
                    sl(sel).state := qEmitFill
                  }
                }.otherwise {
                  sl(sel).state := qNeedWay
                }
              }.otherwise {
                sl(sel).state := qNeedMshr
                mshrFullInc := true.B
              }
            }
          }
        } else {

        val sec = sectorOf(sl(sel).addr)
        val hv = VecInit(Seq.tabulate(ways)(w =>
          wayValidVec(setWay(slotSetWord, w))(sec) &&
            wayTag(setWay(slotSetWord, w)) === tag))
        val hit = hv.asUInt.orR
        when(hit) {
          val hw = PriorityEncoder(hv).pad(wayBits)
          when(!rdPend) {
            val hwWord = wayAt(slotSetWord, hw)
            val hwComp = wayCompVec(hwWord)
            val allComp = allSectorsCompressed(hwComp, wayValidVec(hwWord))
            readAddr := lineIndex(set, hw)
            // Every sector is metadata: the data-array read can be skipped.
            when(allComp) { dataReadEnable := false.B }
            rdPend := true.B
            rdSlot := sel
            rdNext := qReadHit
            rdBank := slotBank
            sl(sel).way := hw
            sl(sel).compVec := hwComp
            sl(sel).allCompressed := allComp
            sl(sel).state := qReadWait
          }
        }.otherwise {
          val mv = mshrMatches(set, tag)
          when(mv.asUInt.orR) {
            sl(sel).mshr := PriorityEncoder(mv).pad(mshrBits)
            sl(sel).state := qWaitMshr
            mshrMergeInc := true.B
          }.elsewhen(sl(sel).atomic) {
            // Uncached RMW: forward straight to the backing store. Any
            // earlier fill/store to the same line is already earlier in the
            // in-order transaction queue.
            when(memQ.io.enq.ready) {
              enqValid := true.B
              enqBits.kind := kAtomic
              enqBits.addr := sl(sel).addr
              enqBits.id := sl(sel).id
              enqBits.slot := sel
              enqBits.atomicOp := sl(sel).atomicOp
              enqBits.atomicSize := sl(sel).atomicSize
              enqBits.atomicData := sl(sel).atomicData
              enqBits.atomicCmp := sl(sel).atomicCmp
              enqBits.atomicSigned := sl(sel).atomicSigned
              sl(sel).state := qWaitMem
            }
          }.otherwise {
            when(sl(sel).write) {
              // Store miss: write-through, no allocate.
              when(memQ.io.enq.ready) {
                enqValid := true.B
                enqBits.kind := kWriteThrough
                enqBits.addr := sl(sel).addr
                enqBits.data := sl(sel).data
                enqBits.strb := sl(sel).strb
                enqBits.id := sl(sel).id
                enqBits.slot := sel
                sl(sel).state := qWaitMem
              }
            }.elsewhen(effNoAlloc(sl(sel).effPolicy)) {
              // No-allocate policy: fetch the line directly from backing
              // memory and return it without installing tags/data or an MSHR.
              when(memQ.io.enq.ready) {
                enqValid := true.B
                enqBits.kind := kFill
                enqBits.addr := lineBase(sl(sel).addr)
                enqBits.id := sl(sel).id
                enqBits.slot := sel
                enqBits.bypass := true.B
                policyBypassInc := true.B
                sl(sel).state := qWaitMem
              }
            }.elsewhen(!mshrValid.asUInt.andR) {
              val mi = PriorityEncoder(VecInit(mshrValid.map(!_))).pad(mshrBits)
              val (hasWay, victim) = pickVictim(set, slotSetWord)
              when(hasWay) {
                mshrValid(mi) := true.B
                mshrSet(mi) := set
                mshrTag(mi) := tag
                mshrPolicy(mi) := sl(sel).effPolicy
                mshrWay(mi) := victim
                mshrAllocInc := true.B
                // Snapshot the victim state *before* clearing it: a register
                // read of `sl(sel).victimDirty` in this same cycle would see
                // the accepted request's reset value, not this assignment.
                val victimWord = wayAt(slotSetWord, victim)
                val victimDirtyNow = wayValid(victimWord) &&
                  wayDirty(victimWord)
                sl(sel).victimDirty := victimDirtyNow
                sl(sel).victimDirtyVec := wayDirtyVec(victimWord)
                sl(sel).victimCompVec := wayCompVec(victimWord)
                when(wayValid(victimWord)) { evictInc := true.B }
                when(victimDirtyNow) { dirtyCount := dirtyCount - 1.U }
                // Invalidate the victim now: the line data is still in the
                // array and is read below when it must be written back, but
                // no later request may hit the evicted tag.
                stateWrite(slotBank, set, updateWay(slotSetWord, victim,
                  wayTag(victimWord), false.B, false.B, 0.U))
                sl(sel).mshr := mi
                sl(sel).way := victim
                when(victimDirtyNow) {
                  readAddr := lineIndex(set, victim)
                  rdPend := true.B
                  rdSlot := sel
                  rdNext := qReadVictim
                  rdBank := slotBank
                  sl(sel).state := qReadWait
                }.otherwise {
                  sl(sel).state := qEmitFill
                }
              }.otherwise {
                sl(sel).state := qNeedWay
              }
            }.otherwise {
              sl(sel).state := qNeedMshr
              mshrFullInc := true.B
            }
          }
        }

        }
      }
      is(qNeedMshr) {
        // Retry once an entry frees; a fill may also have completed since the
        // last lookup, so just redo the full lookup.
        sl(sel).state := qLookup
      }
      is(qNeedWay) {
        sl(sel).state := qLookup
      }
      is(qReadVictim) {
        // The victim line data is in `sl(sel).rdata`.
        when(sl(sel).victimDirty) {
          when(memQ.io.enq.ready) {
            enqValid := true.B
            enqBits.kind := kWriteback
            enqBits.addr := lineOfTagSet(
              wayTag(wayAt(slotSetWord, sl(sel).way)), set)
            enqBits.data := sl(sel).rdata
            enqBits.strb := dirtyStrobe(sl(sel).victimDirtyVec)
            enqBits.mshr := sl(sel).mshr
            sectorWbInc := PopCount(sl(sel).victimDirtyVec)
            sl(sel).state := qEmitFill
          }
        }.otherwise {
          sl(sel).state := qEmitFill
        }
      }
      is(qEmitFill) {
        when(memQ.io.enq.ready) {
          enqValid := true.B
          enqBits.kind := kFill
          enqBits.addr := lineBase(sl(sel).addr)
          enqBits.id := sl(sel).id
          enqBits.mshr := sl(sel).mshr
          enqBits.slot := sel
          if (c.sectorFill) {
            enqBits.sectorMask := mshrMask(sl(sel).mshr)
          }
          sl(sel).state := qWaitMshr
        }
      }
      is(qCleanWb) {
        val w = sl(sel).way
        val cleanWord = wayAt(slotSetWord, w)
        val dirtyVec = sl(sel).victimDirtyVec
        when(dirtyVec.orR) {
          when(memQ.io.enq.ready) {
            enqValid := true.B
            enqBits.kind := kWriteback
            enqBits.addr := lineOfTagSet(wayTag(cleanWord), set)
            enqBits.data := sl(sel).rdata
            enqBits.strb := dirtyStrobe(dirtyVec)
            sectorWbInc := PopCount(dirtyVec)
            when(wayDirty(cleanWord)) { dirtyCount := dirtyCount - 1.U }
            stateWrite(slotBank, set,
              updateWay(slotSetWord, w, wayTag(cleanWord), false.B,
                false.B, 0.U))
            sl(sel).state := qCleanIssue
          }
        }.otherwise {
          when(wayDirty(cleanWord)) { dirtyCount := dirtyCount - 1.U }
          stateWrite(slotBank, set,
            updateWay(slotSetWord, w, wayTag(cleanWord), false.B,
              false.B, 0.U))
          sl(sel).state := qCleanIssue
        }
      }
      is(qCleanIssue) {
        when(memQ.io.enq.ready) {
          enqValid := true.B
          when(sl(sel).atomic) {
            enqBits.kind := kAtomic
            enqBits.addr := sl(sel).addr
            enqBits.id := sl(sel).id
            enqBits.slot := sel
            enqBits.atomicOp := sl(sel).atomicOp
            enqBits.atomicSize := sl(sel).atomicSize
            enqBits.atomicData := sl(sel).atomicData
            enqBits.atomicCmp := sl(sel).atomicCmp
            enqBits.atomicSigned := sl(sel).atomicSigned
          }.otherwise {
            enqBits.kind := kWriteThrough
            enqBits.addr := sl(sel).addr
            enqBits.data := sl(sel).data
            enqBits.strb := sl(sel).strb
            enqBits.id := sl(sel).id
            enqBits.slot := sel
          }
          sl(sel).state := qWaitMem
        }
      }
      is(qReadHit) {
        val hw = sl(sel).way
        val hitWord = wayAt(slotSetWord, hw)
        val hitTag = wayTag(hitWord)
        val hitDirty = wayDirty(hitWord)
        eccCorrInc := sl(sel).eccCorrected
        when(effEvictFirst(sl(sel).effPolicy)) { policyEvictFirstInc := true.B }
        val haveCorr = sl(sel).eccCorrected =/= 0.U
        val scrubReq = io.scrubEnable && haveCorr
        val persistReq = !io.scrubEnable && haveCorr && sl(sel).injected
        val hitComp = wayCompVec(hitWord)
        val hitValidNow = wayValidVec(hitWord)
        val rawWordMask = (0 until words).map(i =>
          (compTagOf(hitComp, i / wordsPerSector) === compRaw) &&
            (if (c.sectorFill) hitValidNow(i / wordsPerSector) else true.B))
        when(sl(sel).eccBad =/= 0.U) {
          // SECDED saw an uncorrectable error. The line cannot be trusted, so
          // drop it (no corrupt writeback), raise the sticky fault, and fail
          // the request closed with zero data. A later access refills it.
          stateWrite(slotBank, set,
            updateWayVec(slotSetWord, hw, hitTag, 0.U, 0.U, 0.U))
          when(hitDirty) { dirtyCount := dirtyCount - 1.U }
          eccUncInc := sl(sel).eccBad
          eccFaultReg := true.B
          sl(sel).respData := 0.U
          sl(sel).state := qResp
        }.elsewhen(sl(sel).atomic) {
          when(scrubReq) {
            // Corrected atomic line: repair is committed to the backing
            // store by the scrub full-line writeback, then the uncached RMW
            // follows in FIFO order; the cache copy is dropped as usual.
            stateWrite(slotBank, set, updateWay(slotSetWord, hw, hitTag,
              false.B, false.B, 0.U))
            when(hitDirty) { dirtyCount := dirtyCount - 1.U }
            sl(sel).scrubData := sl(sel).rdata
            sl(sel).scrubToAtomic := true.B
            val scrubMaskA = if (c.sectorFill) wayValidVec(hitWord)
              else Fill(sectors, 1.U(1.W))
            sl(sel).scrubMask := scrubMaskA
            when(memQ.io.enq.ready) {
              enqueueScrub(sel, sl(sel).rdata, scrubMaskA)
              sl(sel).state := qAtomicIssue
            }.otherwise {
              sl(sel).state := qScrubWait
            }
          }.otherwise {
            // The line is valid: clean it out before the RMW so the backing
            // store is the only copy. Serialised with other slot actions.
            when(hitDirty && memQ.io.enq.ready) {
              enqValid := true.B
              enqBits.kind := kWriteback
              enqBits.addr := lineOfTagSet(hitTag, set)
              enqBits.data := sl(sel).rdata
              enqBits.strb := dirtyStrobe(wayDirtyVec(hitWord))
              sectorWbInc := PopCount(wayDirtyVec(hitWord))
              stateWrite(slotBank, set, updateWay(slotSetWord, hw, hitTag,
                false.B, false.B, 0.U))
              dirtyCount := dirtyCount - 1.U
              sl(sel).state := qAtomicIssue
            }.elsewhen(memQ.io.enq.ready) {
              stateWrite(slotBank, set, updateWay(slotSetWord, hw, hitTag,
                false.B, false.B, 0.U))
              enqValid := true.B
              enqBits.kind := kAtomic
              enqBits.addr := sl(sel).addr
              enqBits.id := sl(sel).id
              enqBits.slot := sel
              enqBits.atomicOp := sl(sel).atomicOp
              enqBits.atomicSize := sl(sel).atomicSize
              enqBits.atomicData := sl(sel).atomicData
              enqBits.atomicCmp := sl(sel).atomicCmp
              enqBits.atomicSigned := sl(sel).atomicSigned
              sl(sel).state := qWaitMem
            }
          }
        }.elsewhen(sl(sel).write) {
          // Merge the request's byte strobes into the line. Two strobe
          // conventions arrive here (see docs/03-memory-model.md §3): a
          // full-line strobe at a line-aligned address, or a 4-bit word
          // strobe at a byte address.
          val byteOff = sl(sel).addr(offBits - 1, 0)
          val dataPad = if (lineBits > c.dataBits)
            Cat(0.U((lineBits - c.dataBits).W), sl(sel).data) else sl(sel).data
          val strbPad = if (lineBytes > extLineBytes)
            Cat(0.U((lineBytes - extLineBytes).W), sl(sel).strb) else sl(sel).strb
          val wdata = Mux(byteOff === 0.U, dataPad,
            (dataPad << Cat(byteOff, 0.U(3.W)))(lineBits - 1, 0))
          val wstrb = Mux(byteOff === 0.U, strbPad,
            (strbPad << byteOff)(lineBytes - 1, 0))
          val merged = VecInit(Seq.tabulate(words) { w =>
            Cat(Seq.tabulate(4) { b =>
              val i = w * 4 + b
              Mux(wstrb(i), wdata(8 * i + 7, 8 * i),
                sl(sel).rdata(8 * i + 7, 8 * i))
            }.reverse)
          })
          val wrSectors = strobeSectors(wstrb)
          // Decompress-on-write: merged is already the expanded sector data
          // (rdata was reconstructed), so a touched sector is re-classified.
          // An untouched sector keeps its representation and its data-array
          // words are not rewritten.
          val oldComp = wayCompVec(hitWord)
          val classed = (0 until sectors).map { s =>
            val (t, v) = compressSector(sectorOfLine(merged.asUInt, s))
            val oldTag = compTagOf(oldComp, s)
            (oldTag, Mux(wrSectors(s), t, oldTag),
              Mux(wrSectors(s), v, sl(sel).compVals(s)))
          }
          val newComp = VecInit(classed.map(_._2))
          val newVals = VecInit(classed.map(_._3))
          def sectorMaskWhere(f: Int => Bool): UInt =
            (0 until sectors).map(s =>
              Mux(f(s), 1.U(sectors.W) << s, 0.U(sectors.W)))
              .reduce(_ | _)
          val becameMask = sectorMaskWhere(s =>
            wrSectors(s) && classed(s)._1 === compRaw &&
              classed(s)._2 =/= compRaw)
          val decompMask = sectorMaskWhere(s =>
            wrSectors(s) && classed(s)._1 =/= compRaw &&
              classed(s)._2 === compRaw)
          val avoidWrMask = sectorMaskWhere(s => classed(s)._2 =/= compRaw)
          val newCompVec = newComp.asUInt
          // Compressed sectors keep no codewords (their words are metadata);
          // only raw sectors are written back into the data array.
          dataWrite(set, hw, VecInit(merged.map(eccEncode32)),
            (0 until words).map(i =>
              newComp(i / wordsPerSector) === compRaw))
          compWrite(set, hw, newVals)
          compNewSlotMask := becameMask
          compDecompMask := decompMask
          compAvoidedWrSlotMask := avoidWrMask
          when(wrSectors =/= Fill(sectors, 1.U(1.W))) {
            sectorPartialInc := true.B
          }
          sl(sel).respData := merged.asUInt
          when(scrubReq) {
            // Write-hit repair: the merged corrected full line is scheduled
            // as a scrub writeback; the line is clean once written.
            scrubArrayRepairInc := true.B
            when(hitDirty) { dirtyCount := dirtyCount - 1.U }
            stateWrite(slotBank, set,
              placeWayVec(slotSetWord, hw, hitTag,
                wayValidVec(hitWord) | wrSectors, 0.U, newCompVec,
                effEvictFirst(sl(sel).effPolicy)))
            sl(sel).scrubData := merged.asUInt
            sl(sel).scrubToAtomic := false.B
            val scrubMaskW = if (c.sectorFill) wayValidVec(hitWord) | wrSectors
              else Fill(sectors, 1.U(1.W))
            sl(sel).scrubMask := scrubMaskW
            when(memQ.io.enq.ready) {
              enqueueScrub(sel, merged.asUInt, scrubMaskW)
              sl(sel).state := qResp
            }.otherwise {
              sl(sel).state := qScrubWait
            }
          }.otherwise {
            when(!hitDirty && wrSectors.orR) { dirtyCount := dirtyCount + 1.U }
            stateWrite(slotBank, set,
              placeWayVec(slotSetWord, hw, hitTag,
                wayValidVec(hitWord) | wrSectors,
                wayDirtyVec(hitWord) | wrSectors, newCompVec,
                effEvictFirst(sl(sel).effPolicy)))
            sl(sel).state := qResp
          }
        }.otherwise {
          val sectorBits = if (c.sectorFill) sl(sel).sectorMask
            else sectorMask(sl(sel).addr)
          sl(sel).respData := sl(sel).rdata
          when(scrubReq) {
            // ECC scrub-on-read: repair the raw-sector codewords in place,
            // clear the dirty metadata because the full corrected line is
            // written back (or is now queued to be), and enqueue one bounded
            // scrub transaction. A subsequent read sees no error.
            dataWrite(set, hw, VecInit(Seq.tabulate(words)(i =>
              eccEncode32(sl(sel).rdata(32 * i + 31, 32 * i)))),
              rawWordMask)
            scrubArrayRepairInc := true.B
            when(hitDirty) { dirtyCount := dirtyCount - 1.U }
            stateWrite(slotBank, set,
              placeWayVec(slotSetWord, hw, hitTag,
                wayValidVec(hitWord) | sectorBits, 0.U, hitComp,
                effEvictFirst(sl(sel).effPolicy)))
            sl(sel).scrubData := sl(sel).rdata
            sl(sel).scrubToAtomic := false.B
            val scrubMaskR = if (c.sectorFill) wayValidVec(hitWord) | sectorBits
              else Fill(sectors, 1.U(1.W))
            sl(sel).scrubMask := scrubMaskR
            when(memQ.io.enq.ready) {
              enqueueScrub(sel, sl(sel).rdata, scrubMaskR)
              sl(sel).state := qResp
            }.otherwise {
              sl(sel).state := qScrubWait
            }
          }.otherwise {
            when(persistReq) {
              // With scrub disabled, an injected stored fault is persisted
              // into the raw codewords so a repeat read corrects it again;
              // enabling scrub then repairs the array and stops the repeat.
              val cenc = Seq.tabulate(words)(i =>
                eccEncode32(sl(sel).rdata(32 * i + 31, 32 * i)))
              val cbits = Cat(cenc.reverse)
              val bad = injectLine(cbits, sl(sel).injectBit, false.B)
              dataWrite(set, hw, VecInit(Seq.tabulate(words)(i =>
                bad((i + 1) * eccBits - 1, i * eccBits))), rawWordMask)
            }
            stateWrite(slotBank, set,
              placeWayVec(slotSetWord, hw, hitTag,
                wayValidVec(hitWord) | sectorBits,
                wayDirtyVec(hitWord), hitComp, effEvictFirst(sl(sel).effPolicy)))
            sl(sel).state := qResp
          }
        }
      }
      is(qAtomicIssue) {
        when(memQ.io.enq.ready) {
          enqValid := true.B
          enqBits.kind := kAtomic
          enqBits.addr := sl(sel).addr
          enqBits.id := sl(sel).id
          enqBits.slot := sel
          enqBits.atomicOp := sl(sel).atomicOp
          enqBits.atomicSize := sl(sel).atomicSize
          enqBits.atomicData := sl(sel).atomicData
          enqBits.atomicCmp := sl(sel).atomicCmp
          enqBits.atomicSigned := sl(sel).atomicSigned
          sl(sel).state := qWaitMem
        }
      }
      is(qScrubWait) {
        when(memQ.io.enq.ready) {
          enqueueScrub(sel, sl(sel).scrubData, sl(sel).scrubMask)
          sl(sel).state := Mux(sl(sel).scrubToAtomic,
            qAtomicIssue, qResp)
        }
      }
    }
  }

  // ------------------------------------------------- memory responses
  when(lineRespFire) {
    when(lineRespTxn.kind === kFill && lineRespTxn.bypass) {
      // No-allocate policy fill: return the backing line without touching
      // tags, data, compression or MSHR state.
      sl(lineRespTxn.slot).respData := lineRespData
      sl(lineRespTxn.slot).state := qResp
    }.elsewhen(lineRespTxn.kind === kFill) {
      val mi = lineRespTxn.mshr
      val fset = mshrSet(mi)
      val fway = mshrWay(mi)
      val fillData = lineRespData
      val fillWords = VecInit(Seq.tabulate(words)(i =>
        eccEncode32(fillData(32 * i + 31, 32 * i))))
      // Classify both sectors of the incoming line. A compressed sector is
      // represented by its tag/value only: its codewords are not written
      // (avoided data-array write), and decode skips them later.
      val classed = (0 until sectors).map { s =>
        compressSector(sectorOfLine(fillData, s))
      }
      val fillComp = VecInit(classed.map(_._1))
      val fillVals = VecInit(classed.map(_._2))
      if (c.sectorFill) {
        val instMask = mshrMask(mi)
        val oldWord = wayAt(fillSetWord, fway)
        val oldValid = wayValidVec(oldWord)
        val oldDirty = wayDirtyVec(oldWord)
        val oldComp = wayCompVec(oldWord)
        val newComp = VecInit(Seq.tabulate(sectors)(sec =>
          Mux(instMask(sec), fillComp(sec), compTagOf(oldComp, sec))))
        val fillCompMask = (0 until sectors).map(sec =>
          Mux(instMask(sec) && (fillComp(sec) =/= compRaw),
            1.U(sectors.W) << sec, 0.U(sectors.W))).reduce(_ | _)
        dataWrite(fset, fway, fillWords,
          (0 until words).map(i =>
            instMask(i / wordsPerSector) &&
              (newComp(i / wordsPerSector) === compRaw)))
        compWriteMask(fset, fway, fillVals,
          (0 until sectors).map(sec => instMask(sec)))
        compNewFillMask := fillCompMask
        compAvoidedWrFillMask := fillCompMask
        when(allSectorsCompressed(newComp.asUInt, oldValid | instMask)) {
          compLineEvent := true.B
        }
        stateWrite(fillBank, fset,
          placeWayVec(fillSetWord, fway, mshrTag(mi),
            oldValid | instMask, oldDirty & ~instMask, newComp.asUInt,
            effEvictFirst(mshrPolicy(mi))))
        when(effEvictFirst(mshrPolicy(mi))) { policyEvictFirstInc := true.B }
        sectorInstallCount := PopCount(instMask).pad(8)
        sectorPartialInstallInc := instMask =/= fullSectorMask
        when(oldValid.orR) { sectorUpgradeInc := true.B }
        mshrValid(mi) := false.B
        mshrMask(mi) := 0.U
      } else {
        val fillCompMask = (0 until sectors).map(s =>
          Mux(classed(s)._1 =/= compRaw, 1.U(sectors.W) << s, 0.U(sectors.W)))
          .reduce(_ | _)
        dataWrite(fset, fway, fillWords,
          (0 until words).map(i =>
            fillComp(i / wordsPerSector) === compRaw))
        compWrite(fset, fway, fillVals)
        compNewFillMask := fillCompMask
        compAvoidedWrFillMask := fillCompMask
        when(fillCompMask === Fill(sectors, 1.U(1.W))) {
          compLineEvent := true.B
        }
        stateWrite(fillBank, fset,
          placeWay(fillSetWord, fway, mshrTag(mi), true.B,
            false.B, fillComp.asUInt, effEvictFirst(mshrPolicy(mi))))
        when(effEvictFirst(mshrPolicy(mi))) { policyEvictFirstInc := true.B }
        mshrValid(mi) := false.B
      }
      for (i <- 0 until slots) {
        when(sl(i).valid && sl(i).state === qWaitMshr && sl(i).mshr === mi) {
          sl(i).state := qLookup
        }
      }
    }.elsewhen(lineRespTxn.kind === kWriteThrough) {
      sl(lineRespTxn.slot).respData := 0.U
      sl(lineRespTxn.slot).state := qResp
    }.elsewhen(lineRespTxn.kind === kAtomic) {
      // The backing store returns the old 32-bit word in the low lane.
      sl(lineRespTxn.slot).respData := lineRespData
      sl(lineRespTxn.slot).state := qResp
    }.elsewhen(lineRespTxn.kind === kScrub) {
      // Bounded scrub completion/fault evidence. The array was already
      // repaired and the corrected read returned; a fault leaves the sticky
      // fault bit and does not claim that the backing copy is scrubbed.
      when(lineRespTxn.scrubFail) {
        scrubFaultInc := true.B
        eccScrubFaultReg := true.B
      }.otherwise {
        scrubCompleteInc := true.B
      }
    }
  }

  // ------------------------------------------------------- flush/invalidate
  val idleNoWork = !rdPend && !memQ.io.deq.valid && !pendAny &&
    !mshrValid.asUInt.orR && !sl.map(_.valid).reduce(_ || _)
  // Latch the edge-triggered host pulses before the FSM so the FSM's
  // "serviced" clear (later assignment) wins in the same cycle.
  when(io.flushStart) { flushPend := true.B }
  when(io.invalidate) { invPend := true.B }
  io.flushBusy := flushBusy
  io.flushDone := flushDonePulse

  switch(fsm) {
    is(fsIdle) {
      when(invPend && idleNoWork && !cohBusy) {
        stateClear := true.B
        dirtyCount := 0.U
        invPend := false.B
        flushPend := false.B
      }.elsewhen(flushReq && idleNoWork && !cohBusy) {
        flushPend := true.B
        flushIdx := 0.U
        fsm := fsStart
      }
    }
    is(fsStart) {
      // One settle cycle, matching the old L2's flush handshake.
      fsm := fsScan
    }
    is(fsScan) {
      when(dirtyCount === 0.U || flushIdx === totalLines.U) {
        // Nothing dirty: skip the linear scan (the old L2 had the same
        // fast path; an empty flush is a few cycles, not 4096).
        fsm := fsDrain
      }.elsewhen(!flushRdPend) {
        val w = if (logWays > 0) flushIdx(logWays - 1, 0) else 0.U(wayBits.W)
        val s = if (logWays > 0) (flushIdx >> logWays)(setBits - 1, 0)
          else flushIdx(setBits - 1, 0)
        val fw = wayAt(flushSetWord, w)
        when(wayValid(fw) && wayDirty(fw)) {
          readAddr := lineIndex(s, w)
          flushRdPend := true.B
          fsm := fsRead
        }.otherwise {
          flushIdx := flushIdx + 1.U
        }
      }
    }
    is(fsRead) {
      // The capture in the shared read-wait block lands this cycle.
      fsm := fsWrite
    }
    is(fsWrite) {
      val w = if (logWays > 0) flushIdx(logWays - 1, 0) else 0.U(wayBits.W)
      val s = if (logWays > 0) (flushIdx >> logWays)(setBits - 1, 0)
        else flushIdx(setBits - 1, 0)
      when(memQ.io.enq.ready) {
        val fw = wayAt(flushSetWord, w)
        enqValid := true.B
        enqBits.kind := kWriteback
        enqBits.addr := lineOfTagSet(wayTag(fw), s)
        enqBits.data := flushRdata
        enqBits.strb := dirtyStrobe(wayDirtyVec(fw))
        sectorWbInc := PopCount(wayDirtyVec(fw))
        stateWrite(flushBank, s,
          updateWay(flushSetWord, w, wayTag(fw), wayValid(fw),
            false.B, wayCompVec(fw)))
        dirtyCount := dirtyCount - 1.U
        flushIdx := flushIdx + 1.U
        fsm := fsScan
      }
    }
    is(fsDrain) {
      when(!memQ.io.deq.valid && !pendAny) {
        flushPend := false.B
        flushDonePulse := true.B
        fsm := fsIdle
      }
    }
  }

  // ----------------------------------------------- host-coherence sequencer
  // A host write starts the sequence only when every other L2 state machine is
  // idle. Because `io.coh.valid` already gates the accept path, no request can
  // enter after the host asserts it, and `idleNoWork` guarantees that no fill,
  // writeback, atomic or slot action can still be in flight for the line.
  val cohHitVec = VecInit(Seq.tabulate(ways)(w =>
    wayValid(setWay(cohSetWord, w)) &&
      wayTag(setWay(cohSetWord, w)) === cohTag))
  val cohHitNow = cohHitVec.asUInt.orR
  val cohWayNow = PriorityEncoder(cohHitVec).pad(wayBits)
  val cohDirtyNow = cohHitNow && wayDirty(wayAt(cohSetWord, cohWayNow))
  val cohStart = cohReqPend && cohState === cIdle &&
    fsm === fsIdle && !flushReq && !invReq && idleNoWork

  cohPrevValid := io.coh.valid
  when(io.coh.valid && !cohPrevValid) {
    // Latch the address at the request edge; it is stable while `valid` is
    // held (the host commits only after `done`).
    cohAddrReg := io.coh.addr
    cohSet := setOf(io.coh.addr)
    cohTag := tagOf(io.coh.addr)
    cohReqPend := true.B
    // Kill any stale `done` level from the previous operation immediately, so
    // the host can never mistake it for this request's completion.
    cohDone := false.B
  }
  when(cohState === cIdle && !io.coh.valid) {
    cohDone := false.B
    cohReqPend := false.B
  }
  when(cohStart) {
    cohReqPend := false.B
    cohDone := false.B
    cohState := cLookup
  }
  switch(cohState) {
    is(cIdle) {}
    is(cLookup) {
      cohHitReg := cohHitNow
      cohWay := cohWayNow
      cohDirtyReg := cohDirtyNow
      when(cohHitNow && cohDirtyNow) {
        // Read the dirty line and write it back before the host store lands,
        // so the host write only replaces its own bytes.
        readAddr := lineIndex(cohSet, cohWayNow)
        cohRdPend := true.B
        cohState := cRead
      }.otherwise {
        cohState := Mux(cohHitNow, cInv, cDone)
      }
    }
    is(cRead) {
      when(!cohRdPend) { cohState := cClean }
    }
    is(cClean) {
      when(memQ.io.enq.ready) {
        enqValid := true.B
        enqBits.kind := kWriteback
        enqBits.addr := lineBase(cohAddrReg)
        enqBits.data := cohRdata
        enqBits.strb := dirtyStrobe(
          wayDirtyVec(wayAt(cohSetWord, cohWay)))
        sectorWbInc := PopCount(
          wayDirtyVec(wayAt(cohSetWord, cohWay)))
        cohState := cWaitClean
      }
    }
    is(cWaitClean) {
      // Nothing else is in the L2 at this point, so an empty queue with no
      // outstanding memory request means the clean writeback has completed.
      when(!memQ.io.deq.valid && !pendAny) { cohState := cInv }
    }
    is(cInv) {
      when(cohHitReg) {
        stateWrite(cohBank, cohSet,
          updateWay(cohSetWord, cohWay,
            wayTag(wayAt(cohSetWord, cohWay)), false.B, false.B, 0.U))
        when(cohDirtyReg) { dirtyCount := dirtyCount - 1.U }
      }
      cohState := cDone
    }
    is(cDone) {
      cohDone := true.B
      cohState := cIdle
    }
  }

  // -------------------------------------------------------------- counters
  val stRequests = RegInit(0.U(32.W))
  val stReads = RegInit(0.U(32.W))
  val stReadHits = RegInit(0.U(32.W))
  val stReadMisses = RegInit(0.U(32.W))
  val stWrites = RegInit(0.U(32.W))
  val stWriteHits = RegInit(0.U(32.W))
  val stWriteMisses = RegInit(0.U(32.W))
  val stAtomics = RegInit(0.U(32.W))
  val stWritebacks = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemReads = RegInit(0.U(32.W))
  val stMemWrites = RegInit(0.U(32.W))
  val stMemReadBytes = RegInit(0.U(32.W))
  val stMemWriteBytes = RegInit(0.U(32.W))
  val stFlushCycles = RegInit(0.U(32.W))
  val stEvictions = RegInit(0.U(32.W))
  val stMshrAllocs = RegInit(0.U(32.W))
  val stMshrMerges = RegInit(0.U(32.W))
  val stMshrFull = RegInit(0.U(32.W))
  val stHitUnderMiss = RegInit(0.U(32.W))
  val stCohWrites = RegInit(0.U(32.W))
  val stCohHits = RegInit(0.U(32.W))
  val stCohWritebacks = RegInit(0.U(32.W))
  val stCohInvalidations = RegInit(0.U(32.W))
  val stCohWaitCycles = RegInit(0.U(32.W))
  // G4.2b sectors and SECDED.
  val stSectorWritebacks = RegInit(0.U(32.W))
  val stSectorPartialWrites = RegInit(0.U(32.W))
  val stEccCorrected = RegInit(0.U(32.W))
  val stEccUncorrected = RegInit(0.U(32.W))
  val stSectorReads = RegInit(0.U(32.W))
  val stSectorHits = RegInit(0.U(32.W))
  val stSectorMisses = RegInit(0.U(32.W))
  val stSectorFillReqs = RegInit(0.U(32.W))
  val stSectorFillRequested = RegInit(0.U(32.W))
  val stSectorInstalls = RegInit(0.U(32.W))
  val stSectorPartialFills = RegInit(0.U(32.W))
  val stSectorPartialInstalls = RegInit(0.U(32.W))
  val stSectorUpgrades = RegInit(0.U(32.W))
  val stSectorMaskMerges = RegInit(0.U(32.W))
  // G4.2b zero/constant compression.
  val stCompSectors = RegInit(0.U(32.W))
  val stCompLines = RegInit(0.U(32.W))
  val stCompDecompressions = RegInit(0.U(32.W))
  val stCompAvoidedWrites = RegInit(0.U(32.W))
  val stCompAvoidedReads = RegInit(0.U(32.W))
  // G4.2f cache-policy and ECC scrub counters.
  val stPolicyEvictFirst = RegInit(0.U(32.W))
  val stPolicyBypass = RegInit(0.U(32.W))
  val stPolicySidebandReqs = RegInit(0.U(32.W))
  val stPolicySidebandRejects = RegInit(0.U(32.W))
  val stEccScrubsScheduled = RegInit(0.U(32.W))
  val stEccScrubsCompleted = RegInit(0.U(32.W))
  val stEccScrubArrayRepairs = RegInit(0.U(32.W))
  val stEccScrubFaults = RegInit(0.U(32.W))
  // A3b pipelined external-port instrumentation.
  val stMemMaxOutstanding = RegInit(0.U(32.W))
  val stMemBusyCycles = RegInit(0.U(32.W))
  val stMemRespCycles = RegInit(0.U(32.W))
  val stMemRespCount = RegInit(0.U(32.W))
  val stMemInflightCycles = RegInit(0.U(32.W))
  val stConflictStalls = RegInit(0.U(32.W))
  val stDepthStalls = RegInit(0.U(32.W))
  val stSliceBusyCycles = RegInit(0.U(32.W))
  val stBankParallelCycles = RegInit(0.U(32.W))
  val stBankConflictCycles = RegInit(0.U(32.W))
  val sliceBusyNow = rdPend || memQ.io.deq.valid || pendAny ||
    mshrValid.asUInt.orR || sl.map(_.valid).reduce(_ || _)
  val bankBothWork = if (banked)
    (fillResp && selValid) || (stateWe(0) && stateWe(1)) else false.B
  val bankConflictNow = if (banked)
    selAny && fillResp && (slotBank === fillBank) else false.B

  val incEvictions = evictInc.asUInt
  val incMshrAllocs = mshrAllocInc.asUInt
  val incMshrMerges = mshrMergeInc.asUInt
  val incMshrFull = mshrFullInc.asUInt
  val incHitUnderMiss = (acceptFire && inHit && mshrValid.asUInt.orR).asUInt

  val mt = memQ.io.deq.bits
  val memReqKindWrite = io.mem.req.bits.write
  val memReqKindAtomic = io.mem.req.bits.atomic
  val incMemReads = (memFire && !memReqKindWrite).asUInt
  val incMemWrites = (memFire && memReqKindWrite).asUInt
  val incMemReadBytes = Mux(memFire && !memReqKindWrite,
    Mux(memReqKindAtomic,
      Mux(io.mem.req.bits.atomicSize === 3.U, 8.U(32.W), 4.U(32.W)),
      extLineBytes.U(32.W)), 0.U(32.W))
  val incMemWriteBytes = Mux(memFire && memReqKindWrite,
    PopCount(io.mem.req.bits.strb).pad(32), 0.U(32.W))

  when(io.perfClear) {
    stRequests := 0.U
    stReads := 0.U
    stReadHits := 0.U
    stReadMisses := 0.U
    stWrites := 0.U
    stWriteHits := 0.U
    stWriteMisses := 0.U
    stAtomics := 0.U
    stWritebacks := 0.U
    stMemReqs := 0.U
    stMemReads := 0.U
    stMemWrites := 0.U
    stMemReadBytes := 0.U
    stMemWriteBytes := 0.U
    stFlushCycles := 0.U
    stEvictions := 0.U
    stMshrAllocs := 0.U
    stMshrMerges := 0.U
    stMshrFull := 0.U
    stHitUnderMiss := 0.U
    stCohWrites := 0.U
    stCohHits := 0.U
    stCohWritebacks := 0.U
    stCohInvalidations := 0.U
    stCohWaitCycles := 0.U
    stSectorWritebacks := 0.U
    stSectorPartialWrites := 0.U
    stEccCorrected := 0.U
    stEccUncorrected := 0.U
    stSectorReads := 0.U
    stSectorHits := 0.U
    stSectorMisses := 0.U
    stSectorFillReqs := 0.U
    stSectorFillRequested := 0.U
    stSectorInstalls := 0.U
    stSectorPartialFills := 0.U
    stSectorPartialInstalls := 0.U
    stSectorUpgrades := 0.U
    stSectorMaskMerges := 0.U
    stCompSectors := 0.U
    stCompLines := 0.U
    stCompDecompressions := 0.U
    stCompAvoidedWrites := 0.U
    stCompAvoidedReads := 0.U
    stPolicyEvictFirst := 0.U
    stPolicyBypass := 0.U
    stPolicySidebandReqs := 0.U
    stPolicySidebandRejects := 0.U
    stEccScrubsScheduled := 0.U
    stEccScrubsCompleted := 0.U
    stEccScrubArrayRepairs := 0.U
    stEccScrubFaults := 0.U
    eccScrubFaultReg := false.B
    stMemMaxOutstanding := 0.U
    stMemBusyCycles := 0.U
    stMemRespCycles := 0.U
    stMemRespCount := 0.U
    stMemInflightCycles := 0.U
    stConflictStalls := 0.U
    stDepthStalls := 0.U
    stSliceBusyCycles := 0.U
    stBankParallelCycles := 0.U
    stBankConflictCycles := 0.U
    eccFaultReg := false.B
  }.otherwise {
    stEccCorrected := stEccCorrected + eccCorrInc
    stEccUncorrected := stEccUncorrected + eccUncInc
    if (c.sectorFill) {
      stSectorReads := stSectorReads +
        Mux(acceptFire && inRead, PopCount(inReqMask).pad(32), 0.U(32.W))
      stSectorHits := stSectorHits +
        Mux(acceptFire && inRead,
          PopCount(inReqMask & inPresentMask).pad(32), 0.U(32.W))
      stSectorMisses := stSectorMisses +
        Mux(acceptFire && inRead,
          PopCount(inReqMask & ~inPresentMask).pad(32), 0.U(32.W))
      when(sectorMaskMergeInc) {
        stSectorMaskMerges := stSectorMaskMerges + 1.U
      }
      when(sectorUpgradeInc) { stSectorUpgrades := stSectorUpgrades + 1.U }
      when(sectorPartialInstallInc) {
        stSectorPartialInstalls := stSectorPartialInstalls + 1.U
      }
      stSectorInstalls := stSectorInstalls + sectorInstallCount.pad(32)
    }
    when(sectorPartialInc) { stSectorPartialWrites := stSectorPartialWrites + 1.U }
    when(sectorWbInc.orR) {
      stSectorWritebacks := stSectorWritebacks + sectorWbInc
    }
    when(compNewSlotMask.orR || compNewFillMask.orR) {
      stCompSectors := stCompSectors +
        PopCount(compNewSlotMask) + PopCount(compNewFillMask)
    }
    when(compLineEvent) { stCompLines := stCompLines + 1.U }
    when(compDecompMask.orR) {
      stCompDecompressions := stCompDecompressions + PopCount(compDecompMask)
    }
    when(compAvoidedWrSlotMask.orR || compAvoidedWrFillMask.orR) {
      stCompAvoidedWrites := stCompAvoidedWrites +
        PopCount(compAvoidedWrSlotMask) + PopCount(compAvoidedWrFillMask)
    }
    when(compAvoidedRdEvent) { stCompAvoidedReads := stCompAvoidedReads + 1.U }
    when(io.eccClearFault) { eccFaultReg := false.B }
    when(io.scrubClearFault) { eccScrubFaultReg := false.B }
    when(policyEvictFirstInc) { stPolicyEvictFirst := stPolicyEvictFirst + 1.U }
    when(policyBypassInc) { stPolicyBypass := stPolicyBypass + 1.U }
    when(sidebandReqInc) { stPolicySidebandReqs := stPolicySidebandReqs + 1.U }
    when(sidebandRejectInc) {
      stPolicySidebandRejects := stPolicySidebandRejects + 1.U
    }
    when(io.sidebandClear) { sidebandFaultReg := false.B }
    when(io.sidebandClearCounters) {
      stPolicySidebandReqs := 0.U
      stPolicySidebandRejects := 0.U
    }
    when(scrubSchedInc) { stEccScrubsScheduled := stEccScrubsScheduled + 1.U }
    when(scrubCompleteInc) { stEccScrubsCompleted := stEccScrubsCompleted + 1.U }
    when(scrubFaultInc) { stEccScrubFaults := stEccScrubFaults + 1.U }
    when(scrubArrayRepairInc) {
      stEccScrubArrayRepairs := stEccScrubArrayRepairs + 1.U
    }
    scrubPending := scrubPending + Mux(scrubSchedInc, 1.U, 0.U) -
      Mux(lineRespFire && lineRespTxn.kind === kScrub, 1.U, 0.U)
    when(acceptFire) {
      stRequests := stRequests + 1.U
      when(io.in.req.bits.atomic) {
        stAtomics := stAtomics + 1.U
      }.elsewhen(io.in.req.bits.write) {
        stWrites := stWrites + 1.U
        when(inHit) { stWriteHits := stWriteHits + 1.U }
          .otherwise { stWriteMisses := stWriteMisses + 1.U }
      }.otherwise {
        stReads := stReads + 1.U
        when(inHit) { stReadHits := stReadHits + 1.U }
          .otherwise { stReadMisses := stReadMisses + 1.U }
      }
    }
    val lineTxnFire = memQ.io.deq.ready && deq.valid
    when(memFire) {
      stMemReqs := stMemReqs + 1.U
    }
    when(lineTxnFire && deq.bits.kind === kWriteback) {
      stWritebacks := stWritebacks + 1.U
    }
    if (c.sectorFill) {
      when(lineTxnFire && deq.bits.kind === kFill) {
        val fillMask = Mux(deq.bits.bypass, deq.bits.sectorMask,
          mshrMask(deq.bits.mshr))
        stSectorFillReqs := stSectorFillReqs + 1.U
        stSectorFillRequested := stSectorFillRequested +
          PopCount(fillMask).pad(32)
        when(fillMask =/= fullSectorMask) {
          stSectorPartialFills := stSectorPartialFills + 1.U
        }
      }
    }
    stMemReads := stMemReads + incMemReads
    stMemWrites := stMemWrites + incMemWrites
    stMemReadBytes := stMemReadBytes + incMemReadBytes
    stMemWriteBytes := stMemWriteBytes + incMemWriteBytes
    when(flushBusy) { stFlushCycles := stFlushCycles + 1.U }
    stEvictions := stEvictions + incEvictions
    stMshrAllocs := stMshrAllocs + incMshrAllocs
    stMshrMerges := stMshrMerges + incMshrMerges
    stMshrFull := stMshrFull + incMshrFull
    stHitUnderMiss := stHitUnderMiss + incHitUnderMiss
    when(cohStart) { stCohWrites := stCohWrites + 1.U }
    when(cohState === cInv) {
      when(cohHitReg) { stCohHits := stCohHits + 1.U }
      when(cohDirtyReg) { stCohWritebacks := stCohWritebacks + 1.U }
      stCohInvalidations := stCohInvalidations +
        Mux(cohHitReg, 1.U, 0.U)
    }
    when(io.coh.valid && !cohDone) { stCohWaitCycles := stCohWaitCycles + 1.U }
    // A3b pipelined external port counters.
    when(pendPeak.pad(32) > stMemMaxOutstanding) {
      stMemMaxOutstanding := pendPeak.pad(32)
    }
    when(pendCount =/= 0.U || issueFire) {
      stMemBusyCycles := stMemBusyCycles + 1.U
    }
    when(statRespFireW) {
      stMemRespCycles := stMemRespCycles + statRespLatencyW
      stMemRespCount := stMemRespCount + 1.U
    }
    stMemInflightCycles := stMemInflightCycles + pendNextW.pad(32)
    when(conflictStallW) {
      stConflictStalls := stConflictStalls + 1.U
    }.elsewhen(depthStallW) {
      stDepthStalls := stDepthStalls + 1.U
    }
    when(sliceBusyNow) {
      stSliceBusyCycles := stSliceBusyCycles + 1.U
    }
    when(bankBothWork) {
      stBankParallelCycles := stBankParallelCycles + 1.U
    }
    when(bankConflictNow) {
      stBankConflictCycles := stBankConflictCycles + 1.U
    }
  }

  io.stats.requests := stRequests
  io.stats.reads := stReads
  io.stats.readHits := stReadHits
  io.stats.readMisses := stReadMisses
  io.stats.writes := stWrites
  io.stats.writeHits := stWriteHits
  io.stats.writeMisses := stWriteMisses
  io.stats.atomics := stAtomics
  io.stats.writebacks := stWritebacks
  io.stats.memReqs := stMemReqs
  io.stats.memReads := stMemReads
  io.stats.memWrites := stMemWrites
  io.stats.memReadBytes := stMemReadBytes
  io.stats.memWriteBytes := stMemWriteBytes
  io.stats.flushCycles := stFlushCycles
  io.stats.sets := sets.U(32.W)
  io.stats.ways := ways.U(32.W)
  io.stats.mshrEntries := mshrEntries.U(32.W)
  io.stats.evictions := stEvictions
  io.stats.mshrAllocs := stMshrAllocs
  io.stats.mshrMerges := stMshrMerges
  io.stats.mshrFull := stMshrFull
  io.stats.hitUnderMiss := stHitUnderMiss
  io.stats.eccCorrected := stEccCorrected
  io.stats.eccUncorrected := stEccUncorrected
  io.stats.sectorReads := stSectorReads
  io.stats.sectorHits := stSectorHits
  io.stats.sectorMisses := stSectorMisses
  io.stats.sectorFillReqs := stSectorFillReqs
  io.stats.sectorFillRequested := stSectorFillRequested
  io.stats.sectorInstalls := stSectorInstalls
  io.stats.sectorReplays := 0.U(32.W)
  io.stats.sectorPartialFills := stSectorPartialFills
  io.stats.sectorPartialInstalls := stSectorPartialInstalls
  io.stats.sectorUpgrades := stSectorUpgrades
  io.stats.sectorMaskMerges := stSectorMaskMerges
  io.stats.banks := (if (banked) 2 else 0).U(32.W)
  io.stats.sectorBytes := sectorBytes.U(32.W)
  io.stats.sectorWritebacks := stSectorWritebacks
  io.stats.sectorPartialWrites := stSectorPartialWrites
  io.stats.eccFault := Cat(0.U(31.W), eccFaultReg)
  io.stats.compSectors := stCompSectors
  io.stats.compLines := stCompLines
  io.stats.compDecompressions := stCompDecompressions
  io.stats.compAvoidedWrites := stCompAvoidedWrites
  io.stats.compAvoidedReads := stCompAvoidedReads
  io.stats.policyEvictFirst := stPolicyEvictFirst
  io.stats.policyBypass := stPolicyBypass
  io.stats.policySidebandReqs := stPolicySidebandReqs
  io.stats.policySidebandRejects := stPolicySidebandRejects
  io.stats.policySidebandFault := Cat(0.U(31.W), sidebandFaultReg)
  io.stats.lineBytes := lineBytes.U(32.W)
  io.stats.lineBeats := beats.U(32.W)
  io.stats.eccScrubsScheduled := stEccScrubsScheduled
  io.stats.eccScrubsCompleted := stEccScrubsCompleted
  io.stats.eccScrubArrayRepairs := stEccScrubArrayRepairs
  io.stats.eccScrubFaults := stEccScrubFaults
  io.stats.eccScrubPending := scrubPending.pad(32)
  io.stats.eccScrubFault := Cat(0.U(31.W), eccScrubFaultReg)
  io.stats.pipeEnabled := (if (c.l2Pipe) 1 else 0).U(32.W)
  io.stats.pipeDepth := pipeDepth.U(32.W)
  io.stats.maxOutstanding := stMemMaxOutstanding
  io.stats.busyCycles := stMemBusyCycles
  io.stats.respCycles := stMemRespCycles
  io.stats.respCount := stMemRespCount
  io.stats.inflightCycles := stMemInflightCycles
  io.stats.conflictStalls := stConflictStalls
  io.stats.depthStalls := stDepthStalls
  io.stats.cohWrites := stCohWrites
  io.stats.cohHits := stCohHits
  io.stats.cohWritebacks := stCohWritebacks
  io.stats.cohInvalidations := stCohInvalidations
  io.stats.cohWaitCycles := stCohWaitCycles
  // G4.2c: a single core reports itself as slice 0 (or its fixed slice index);
  // [[L2Sliced]] replaces these vectors with the per-core view.
  io.stats.slices := slices.U(32.W)
  for (i <- 0 until 16) {
    val mine = i == sliceIdx
    io.stats.sliceRequests(i) := Mux(mine.B, stRequests, 0.U(32.W))
    io.stats.sliceHits(i) := Mux(mine.B,
      (stReadHits +& stWriteHits)(31, 0), 0.U(32.W))
    io.stats.sliceMisses(i) := Mux(mine.B,
      (stReadMisses +& stWriteMisses)(31, 0), 0.U(32.W))
    io.stats.sliceFills(i) := Mux(mine.B, stMshrAllocs, 0.U(32.W))
    io.stats.sliceEvictions(i) := Mux(mine.B, stEvictions, 0.U(32.W))
    io.stats.sliceBusyCycles(i) := Mux(mine.B, stSliceBusyCycles, 0.U(32.W))
    io.stats.sliceMaxOutstanding(i) :=
      Mux(mine.B, stMemMaxOutstanding, 0.U(32.W))
    io.stats.sliceRespCycles(i) := Mux(mine.B, stMemRespCycles, 0.U(32.W))
  }
  io.stats.qosEnabled := 0.U(32.W)
  io.stats.qosGrants := 0.U(32.W)
  io.stats.qosRowHits := 0.U(32.W)
  io.stats.qosRowMisses := 0.U(32.W)
  io.stats.qosReadPicks := 0.U(32.W)
  io.stats.qosWritePicks := 0.U(32.W)
  io.stats.qosAtomicPicks := 0.U(32.W)
  io.stats.qosAgePicks := 0.U(32.W)
  io.stats.bankParallelCycles := stBankParallelCycles
  io.stats.bankConflictCycles := stBankConflictCycles
}
