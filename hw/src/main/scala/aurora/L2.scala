package aurora

import chisel3._
import chisel3.util._

/** Shared GPU L2 cache: one direct-mapped array of 64-byte lines, write-back
  * with write-allocate-on-read and write-through on a store miss.
  *
  * This is the G4 integration slice: `AuroraTop` places it between the merged
  * CU/CP/MCU/MMU/rasterizer/ROP master stream and the external memory port, so
  * every device master observes one point of coherence. The policy is:
  *
  *  - a read miss allocates the line, evicting a dirty victim with a full-line
  *    writeback first;
  *  - a write hit merges the request's byte strobes into the line, marks it
  *    dirty and completes without touching memory;
  *  - a write miss is write-through and does not allocate (the existing L1D is
  *    write-through/no-write-allocate, so this keeps store traffic simple);
  *  - an atomic is an uncached read-modify-write forwarded to the backing
  *    store; a matching line is invalidated first, and a dirty matching line
  *    is written back before the RMW so the backing store sees the latest copy;
  *  - `flush` walks the array and writes dirty lines back (used at kernel,
  *    raster, ROP and CP-fence boundaries so the host sees the data);
  *  - `invalidate` drops all lines (the Verilator host writes device memory
  *    out of band; `sim/main.cpp` flushes then invalidates around such a
  *    write).
  *
  * One request is outstanding at a time, matching the single-outstanding
  * `AuroraMemPort` masters and the [[MemArbiter]] in front of it. MSHRs,
  * banking/slicing, ECC and multi-way replacement are G4.2 follow-up work.
  */
class L2(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val in = Flipped(new AuroraMemPort(c))
    val mem = new AuroraMemPort(c)
    /** One-cycle perf-counter clear pulse (host `PERF_CTL`). */
    val perfClear = Input(Bool())
    /** Pulse: write dirty lines back, then assert `flushDone`. */
    val flushStart = Input(Bool())
    /** Pulse: drop every cached line (dirty data is discarded). */
    val invalidate = Input(Bool())
    val flushBusy = Output(Bool())
    val flushDone = Output(Bool())
    /** Cycle-accurate counters for the perf window (docs/perf.md). */
    val stats = Output(new Bundle {
      val requests = UInt(32.W)
      val reads = UInt(32.W)
      val readHits = UInt(32.W)
      val readMisses = UInt(32.W)
      val writes = UInt(32.W)
      val writeHits = UInt(32.W)
      val writeMisses = UInt(32.W)
      val atomics = UInt(32.W)
      val writebacks = UInt(32.W)
      val memReqs = UInt(32.W)
      val memReads = UInt(32.W)
      val memWrites = UInt(32.W)
      val memReadBytes = UInt(32.W)
      val memWriteBytes = UInt(32.W)
      val flushCycles = UInt(32.W)
    })
  })

  val lineBytes = c.dataBits / 8
  val words = lineBytes / 4
  val lines = c.l2Bytes / lineBytes
  require(c.l2Bytes >= lineBytes && c.l2Bytes % lineBytes == 0,
    "l2Bytes must be a positive multiple of the line size")
  require((lines & (lines - 1)) == 0,
    "l2Bytes / lineBytes must be a power of two")
  require(c.l2Bytes % lineBytes == 0)
  val idxBits = log2Ceil(lines)
  val offBits = log2Ceil(lineBytes)
  val tagBits = c.addrBits - offBits - idxBits
  require(tagBits > 0)

  val data = SyncReadMem(lines, Vec(words, UInt(32.W)))
  val tags = RegInit(VecInit(Seq.fill(lines)(0.U(tagBits.W))))
  val valid = RegInit(VecInit(Seq.fill(lines)(false.B)))
  val dirty = RegInit(VecInit(Seq.fill(lines)(false.B)))
  // Number of dirty lines, so an empty flush is two cycles instead of a
  // 4096-line scan. The scan itself is kept for the non-empty case; a dirty
  // bitmap/FIFO is G4.2 work.
  val dirtyCount = RegInit(0.U(log2Ceil(lines + 1).W))

  val sIdle :: sReadHit :: sFill :: sWriteMiss :: sWriteHitRead :: sWriteHitWrite :: sAtomicWbRead :: sAtomicWbWrite :: sAtomic :: sEvictRead :: sEvictWrite :: sResp :: sFlushScan :: sFlushRead :: sFlushWrite :: Nil = Enum(15)

  val state = RegInit(sIdle)
  val reqReg = Reg(new AuroraMemReq(c))
  val reqLineIdx = Reg(UInt(idxBits.W))
  val reqTag = Reg(UInt(tagBits.W))
  val respData = Reg(UInt(c.dataBits.W))

  val flushPend = RegInit(false.B)
  val invPend = RegInit(false.B)
  val flushIdx = RegInit(0.U(idxBits.W))
  val flushCount = RegInit(0.U(log2Ceil(lines + 1).W))
  val flushDonePulse = WireDefault(false.B)

  // Latch the edge-triggered requests even while a transaction is in flight;
  // the state machine services them from idle. This matters for the top-level
  // auto-flush, which pulses once and then waits for `flushDone`.
  when(io.flushStart) { flushPend := true.B }
  when(io.invalidate) { invPend := true.B }

  def lineOf(a: UInt): UInt = a(offBits + idxBits - 1, offBits)
  def tagOf(a: UInt): UInt = a(c.addrBits - 1, offBits + idxBits)
  def aligned(a: UInt): UInt = Cat(a(c.addrBits - 1, offBits), 0.U(offBits.W))

  val inLineIdx = lineOf(io.in.req.bits.addr)
  val inTag = tagOf(io.in.req.bits.addr)
  val inHit = valid(inLineIdx) && tags(inLineIdx) === inTag

  val isFlushState = state === sFlushScan || state === sFlushRead || state === sFlushWrite
  val readIdx = Mux(state === sIdle, inLineIdx,
    Mux(isFlushState, flushIdx, reqLineIdx))
  val rdata = data.read(readIdx)

  val flushReq = io.flushStart || flushPend
  val invReq = io.invalidate || invPend

  io.in.req.ready := state === sIdle && !flushReq && !invReq
  io.in.resp.valid := state === sResp
  io.in.resp.bits.data := respData
  io.in.resp.bits.id := reqReg.id
  io.flushBusy := flushPend || isFlushState
  io.flushDone := flushDonePulse

  val allOnesStrb = Fill(c.dataBits / 8, 1.U(1.W))

  io.mem.req.valid := state === sFill || state === sWriteMiss ||
    state === sEvictWrite || state === sAtomic || state === sFlushWrite ||
    state === sAtomicWbWrite
  io.mem.req.bits.write := state === sWriteMiss || state === sEvictWrite ||
    state === sFlushWrite || state === sAtomicWbWrite
  io.mem.req.bits.addr := Mux(state === sFill, aligned(reqReg.addr),
    Mux(state === sEvictWrite, Cat(tags(reqLineIdx), reqLineIdx, 0.U(offBits.W)),
    Mux(state === sAtomicWbWrite, aligned(reqReg.addr),
    Mux(state === sFlushWrite, Cat(tags(flushIdx), flushIdx, 0.U(offBits.W)),
      reqReg.addr))))
  io.mem.req.bits.data := Mux(
    state === sEvictWrite || state === sFlushWrite || state === sAtomicWbWrite,
    rdata.asUInt, reqReg.data)
  io.mem.req.bits.strb := Mux(state === sWriteMiss, reqReg.strb, allOnesStrb)
  io.mem.req.bits.id := Mux(
    state === sFill || state === sWriteMiss || state === sAtomic, reqReg.id, 0.U)
  io.mem.req.bits.atomic := state === sAtomic
  io.mem.req.bits.atomicOp := Mux(state === sAtomic, reqReg.atomicOp, 0.U)
  io.mem.req.bits.atomicSize := Mux(state === sAtomic, reqReg.atomicSize, 0.U)
  io.mem.req.bits.atomicData := Mux(state === sAtomic, reqReg.atomicData, 0.U)
  io.mem.req.bits.atomicCmp := Mux(state === sAtomic, reqReg.atomicCmp, 0.U)
  io.mem.req.bits.atomicSigned := state === sAtomic && reqReg.atomicSigned
  io.mem.resp.ready := state === sFill || state === sWriteMiss ||
    state === sEvictWrite || state === sAtomic || state === sFlushWrite ||
    state === sAtomicWbWrite

  val fillWords = VecInit(Seq.tabulate(words)(i =>
    io.mem.resp.bits.data(32 * i + 31, 32 * i)))

  // Merge a strobed store into a cached line (byte granularity).
  def mergeLine(old: Vec[UInt], wdata: UInt, strb: UInt): Vec[UInt] = {
    VecInit(Seq.tabulate(words) { w =>
      Cat(Seq.tabulate(4) { b =>
        val i = w * 4 + b
        Mux(strb(i), wdata(8 * i + 7, 8 * i), old(w)(8 * b + 7, 8 * b))
      }.reverse)
    })
  }

  switch(state) {
    is(sIdle) {
      when(invReq) {
        // Host/IOMMU-visible write: the backing store is authoritative.
        valid := VecInit(Seq.fill(lines)(false.B))
        dirty := VecInit(Seq.fill(lines)(false.B))
        dirtyCount := 0.U
        invPend := false.B
        flushPend := false.B
      }.elsewhen(flushReq) {
        flushPend := true.B
        flushIdx := 0.U
        // Nothing dirty: the done branch in sFlushScan still takes one cycle,
        // which lets the top latch its flush mask before it releases events.
        flushCount := Mux(dirtyCount === 0.U, lines.U, 0.U)
        state := sFlushScan
      }.elsewhen(io.in.req.valid) {
        reqReg := io.in.req.bits
        reqLineIdx := inLineIdx
        reqTag := inTag
        when(io.in.req.bits.atomic) {
          when(inHit) {
            when(dirty(inLineIdx)) {
              state := sAtomicWbRead
            }.otherwise {
              valid(inLineIdx) := false.B
              state := sAtomic
            }
          }.otherwise {
            state := sAtomic
          }
        }.elsewhen(io.in.req.bits.write) {
          when(inHit) { state := sWriteHitRead }.otherwise { state := sWriteMiss }
        }.otherwise {
          when(inHit) {
            state := sReadHit
          }.elsewhen(valid(inLineIdx) && dirty(inLineIdx)) {
            state := sEvictRead
          }.otherwise {
            state := sFill
          }
        }
      }
    }
    is(sReadHit) {
      respData := rdata.asUInt
      state := sResp
    }
    is(sFill) {
      when(io.mem.resp.valid) {
        data.write(reqLineIdx, fillWords)
        tags(reqLineIdx) := reqTag
        valid(reqLineIdx) := true.B
        dirty(reqLineIdx) := false.B
        respData := io.mem.resp.bits.data
        state := sResp
      }
    }
    is(sWriteMiss) {
      when(io.mem.resp.valid) { state := sResp }
    }
    is(sWriteHitRead) {
      state := sWriteHitWrite
    }
    is(sWriteHitWrite) {
      // Two strobe conventions arrive on this port: full-line writes (the
      // coalescer, rasterizer fragments, ROP/MCU/CP line accesses) carry a
      // 64-bit strobe positioned in the line and a line-aligned address; a
      // per-lane/word store (L1D word path, rasterizer count) carries a 4-bit
      // strobe at the start of `data` with the word offset in `addr[5:0]`.
      // Align the second form into the line before merging.
      val byteOff = reqReg.addr(offBits - 1, 0)
      val wdata = Mux(byteOff === 0.U, reqReg.data,
        (reqReg.data << Cat(byteOff, 0.U(3.W)))(c.dataBits - 1, 0))
      val wstrb = Mux(byteOff === 0.U, reqReg.strb,
        (reqReg.strb << byteOff)((c.dataBits / 8) - 1, 0))
      data.write(reqLineIdx, mergeLine(rdata, wdata, wstrb))
      when(!dirty(reqLineIdx)) { dirtyCount := dirtyCount + 1.U }
      dirty(reqLineIdx) := true.B
      valid(reqLineIdx) := true.B
      state := sResp
    }
    is(sAtomicWbRead) {
      state := sAtomicWbWrite
    }
    is(sAtomicWbWrite) {
      when(io.mem.resp.valid) {
        valid(reqLineIdx) := false.B
        dirtyCount := dirtyCount - 1.U
        dirty(reqLineIdx) := false.B
        state := sAtomic
      }
    }
    is(sAtomic) {
      when(io.mem.resp.valid) {
        // The backing store returns the old 32-bit word in the low lane.
        respData := io.mem.resp.bits.data
        state := sResp
      }
    }
    is(sEvictRead) {
      state := sEvictWrite
    }
    is(sEvictWrite) {
      when(io.mem.resp.valid) {
        valid(reqLineIdx) := false.B
        dirtyCount := dirtyCount - 1.U
        dirty(reqLineIdx) := false.B
        state := sFill
      }
    }
    is(sResp) {
      when(io.in.resp.ready) { state := sIdle }
    }
    is(sFlushScan) {
      when(flushCount === lines.U) {
        flushPend := false.B
        flushDonePulse := true.B
        state := sIdle
      }.elsewhen(valid(flushIdx) && dirty(flushIdx)) {
        state := sFlushRead
      }.otherwise {
        flushIdx := flushIdx + 1.U
        flushCount := flushCount + 1.U
      }
    }
    is(sFlushRead) {
      state := sFlushWrite
    }
    is(sFlushWrite) {
      when(io.mem.resp.valid) {
        dirtyCount := dirtyCount - 1.U
        dirty(flushIdx) := false.B
        flushIdx := flushIdx + 1.U
        flushCount := flushCount + 1.U
        state := sFlushScan
      }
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
  }.otherwise {
    when(io.in.req.fire) {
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
    when(io.mem.req.fire) {
      stMemReqs := stMemReqs + 1.U
      when(state === sFill) {
        stMemReads := stMemReads + 1.U
        stMemReadBytes := stMemReadBytes + lineBytes.U(32.W)
      }.elsewhen(state === sWriteMiss) {
        stMemWrites := stMemWrites + 1.U
        stMemWriteBytes := stMemWriteBytes + PopCount(reqReg.strb).pad(32)
      }.elsewhen(state === sEvictWrite || state === sFlushWrite ||
                 state === sAtomicWbWrite) {
        stMemWrites := stMemWrites + 1.U
        stMemWriteBytes := stMemWriteBytes + lineBytes.U(32.W)
        stWritebacks := stWritebacks + 1.U
      }.elsewhen(state === sAtomic) {
        // RMW: one external transaction that reads and writes 4 bytes.
        stMemReads := stMemReads + 1.U
        stMemReadBytes := stMemReadBytes + 4.U(32.W)
      }
    }
    when(io.flushBusy) { stFlushCycles := stFlushCycles + 1.U }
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
}
