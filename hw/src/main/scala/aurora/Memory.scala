package aurora

import chisel3._
import chisel3.util._

/** Round-robin arbiter for N single-outstanding memory masters. */
class MemArbiter(c: AuroraConfig, n: Int) extends Module {
  val io = IO(new Bundle {
    val in = Vec(n, Flipped(new AuroraMemPort(c)))
    val out = new AuroraMemPort(c)
    val dbgBusy = Output(Bool())
    val dbgOwner = Output(UInt(log2Ceil(n).W))
    val dbgRespValid = Output(UInt(n.W))
  })

  val busy = RegInit(false.B)
  val respValid = RegInit(false.B)
  val owner = RegInit(0.U(log2Ceil(n).W))
  val rr = RegInit(0.U(log2Ceil(n).W))
  val respReg = Reg(new AuroraMemResp(c))

  val reqs = VecInit(io.in.map(_.req.valid))
  val sel = Wire(UInt(log2Ceil(n).W))
  sel := rr
  for (i <- 0 until n) {
    // Widen the add before the modulo: with a 2-bit `rr` and n=3 the
    // fixed-width `rr + i` wraps before `% n`, which drops one requester from
    // the rotation (and deadlocks when `rr` lands on that slot).
    val idx = ((rr +& i.U) % n.U)(log2Ceil(n) - 1, 0)
    when(reqs(idx)) { sel := idx }
  }

  io.out.req.valid := !busy && !respValid && reqs(sel)
  io.out.req.bits := io.in(sel).req.bits
  for (i <- 0 until n) {
    io.in(i).req.ready := (!busy && !respValid && (sel === i.U)) && io.out.req.ready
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

/** Shared L2: direct-mapped, write-back on fill, write-through on stores. */
class L2(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val in = Flipped(new AuroraMemPort(c))
    val mem = new AuroraMemPort(c)
  })

  val lineBytes = c.dataBits / 8
  val words = lineBytes / 4
  val lines = c.l2Bytes / lineBytes
  val idxBits = log2Ceil(lines)
  val tagBits = c.addrBits - log2Ceil(lineBytes) - idxBits

  val data = SyncReadMem(lines, Vec(words, UInt(32.W)))
  val tags = RegInit(VecInit(Seq.fill(lines)(0.U(tagBits.W))))
  val valid = RegInit(VecInit(Seq.fill(lines)(false.B)))
  val sIdle :: sReadHit :: sFill :: sWrite :: sWriteResp :: sAtomic :: sResp :: Nil = Enum(7)
  val state = RegInit(sIdle)
  val reqReg = Reg(new AuroraMemReq(c))
  val readIdx = Mux(state === sIdle,
    io.in.req.bits.addr(log2Ceil(lineBytes) + idxBits - 1, log2Ceil(lineBytes)),
    reqReg.addr(log2Ceil(lineBytes) + idxBits - 1, log2Ceil(lineBytes)))
  val rdata = data.read(readIdx)
  val respData = Reg(UInt(c.dataBits.W))
  val hitReg = Reg(Bool())
  val wordIdx = reqReg.addr(log2Ceil(lineBytes) - 1, 2)
  val lineIdx = reqReg.addr(log2Ceil(lineBytes) + idxBits - 1, log2Ceil(lineBytes))
  val tag = reqReg.addr(c.addrBits - 1, log2Ceil(lineBytes) + idxBits)
  val aligned = Cat(reqReg.addr(c.addrBits - 1, log2Ceil(lineBytes)), 0.U(log2Ceil(lineBytes).W))

  io.in.req.ready := state === sIdle
  io.mem.req.valid := (state === sFill || state === sWrite || state === sAtomic)
  io.mem.req.bits.write := state === sWrite
  io.mem.req.bits.addr := Mux(state === sFill, aligned, reqReg.addr)
  io.mem.req.bits.data := reqReg.data
  io.mem.req.bits.strb := reqReg.strb
  io.mem.req.bits.id := reqReg.id
  // Atomics bypass the cache (the RMW happens in the backing memory) and must
  // not leave a stale line behind, so the hit line is invalidated below.
  io.mem.req.bits.atomic := state === sAtomic
  io.mem.req.bits.atomicOp := reqReg.atomicOp
  io.mem.req.bits.atomicSize := reqReg.atomicSize
  io.mem.req.bits.atomicData := reqReg.atomicData
  io.mem.req.bits.atomicCmp := reqReg.atomicCmp
  io.mem.req.bits.atomicSigned := reqReg.atomicSigned
  io.in.resp.valid := state === sResp
  io.in.resp.bits.data := respData
  io.in.resp.bits.id := reqReg.id
  io.mem.resp.ready := state === sFill || state === sWrite || state === sAtomic

  val fillWords = VecInit(Seq.tabulate(words)(i => io.mem.resp.bits.data(32 * i + 31, 32 * i)))

  switch(state) {
    is(sIdle) {
      when(io.in.req.valid) {
        reqReg := io.in.req.bits
        val idx = io.in.req.bits.addr(log2Ceil(lineBytes) + idxBits - 1, log2Ceil(lineBytes))
        val tg = io.in.req.bits.addr(c.addrBits - 1, log2Ceil(lineBytes) + idxBits)
        val isHit = valid(idx) && tags(idx) === tg
        hitReg := isHit
        when(io.in.req.bits.atomic) {
          when(isHit) { valid(idx) := false.B }
          state := sAtomic
        }.elsewhen(io.in.req.bits.write) {
          when(isHit) { valid(idx) := false.B }
          state := sWrite
        }.otherwise {
          when(isHit) {
            state := sReadHit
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
        data.write(lineIdx, fillWords)
        tags(lineIdx) := tag
        valid(lineIdx) := true.B
        respData := io.mem.resp.bits.data
        state := sResp
      }
    }
    is(sWrite) {
      when(io.mem.resp.valid) { state := sResp }
    }
    is(sAtomic) {
      // The backing memory returns the old 32-bit word in resp.data(31,0)
      // (the rest of the line is cleared); forward it unchanged.
      when(io.mem.resp.valid) {
        respData := io.mem.resp.bits.data
        state := sResp
      }
    }
    is(sResp) {
      when(io.in.resp.ready) { state := sIdle }
    }
  }

}

/** Per-CU L1 data cache: direct-mapped, 64-byte lines, write-through. */
class L1D(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new L1Req(c)))
    val resp = Decoupled(new L1Resp(c))
    val mem = new AuroraMemPort(c)
    val perfClear = Input(Bool())
    /** Cycle-accurate L1D traffic counters for the perf window (docs/perf.md).
      * `readHits` counts read requests that hit; a write hit is still
      * write-through and is counted as a memory request, not as a read hit. */
    val stats = Output(new Bundle {
      val readReqs = UInt(32.W)
      val readHits = UInt(32.W)
      val writeReqs = UInt(32.W)
      val atomicReqs = UInt(32.W)
      val memReqs = UInt(32.W)
      val memBytes = UInt(32.W)
    })
  })

  val lineBytes = c.dataBits / 8
  val words = lineBytes / 4
  val lines = c.l1Bytes / lineBytes
  val idxBits = log2Ceil(lines)
  val offBits = log2Ceil(lineBytes)
  val tagBits = c.addrBits - offBits - idxBits

  val data = SyncReadMem(lines, Vec(words, UInt(32.W)))
  val tags = RegInit(VecInit(Seq.fill(lines)(0.U(tagBits.W))))
  val valid = RegInit(VecInit(Seq.fill(lines)(false.B)))
  val sIdle :: sHitRead :: sMissFill :: sWriteMem :: sWriteHit :: sAtomic :: sResp :: Nil = Enum(7)
  val state = RegInit(sIdle)
  val reqReg = Reg(new L1Req(c))
  val readIdx = Mux(state === sIdle,
    io.req.bits.addr(offBits + idxBits - 1, offBits),
    reqReg.addr(offBits + idxBits - 1, offBits))
  val rdata = data.read(readIdx)
  val respData = Reg(UInt(32.W))
  // Full line returned by a coalescer line read (fill or hit).
  val lineRespData = Reg(UInt(c.dataBits.W))

  val wordIdx = reqReg.addr(offBits - 1, 2)
  val lineIdx = reqReg.addr(offBits + idxBits - 1, offBits)
  val tag = reqReg.addr(c.addrBits - 1, offBits + idxBits)

  io.req.ready := state === sIdle
  io.resp.valid := state === sResp
  io.resp.bits.data := respData
  io.resp.bits.line := reqReg.line
  io.resp.bits.lineData := lineRespData

  io.mem.req.valid := state === sMissFill || state === sWriteMem || state === sAtomic
  io.mem.req.bits.write := state === sWriteMem
  io.mem.req.bits.addr := Mux(state === sMissFill, Cat(reqReg.addr(c.addrBits - 1, offBits), 0.U(offBits.W)), reqReg.addr)
  // A coalescer line write forwards the full 512-bit data/strb word; the
  // original per-lane path keeps the 32-bit data / 4-bit strobe contract.
  io.mem.req.bits.data := Mux(reqReg.line, reqReg.lineData, reqReg.data.pad(c.dataBits))
  io.mem.req.bits.strb := Mux(reqReg.line, reqReg.lineStrb, reqReg.strb.pad(c.dataBits / 8))
  io.mem.req.bits.id := 0.U
  // Atomic requests are uncached read-modify-writes: forward them to the next
  // level and invalidate the line on a hit so no stale copy survives.
  io.mem.req.bits.atomic := state === sAtomic
  io.mem.req.bits.atomicOp := reqReg.atomicOp
  io.mem.req.bits.atomicSize := 2.U
  io.mem.req.bits.atomicData := reqReg.atomicData
  io.mem.req.bits.atomicCmp := reqReg.atomicCmp
  io.mem.req.bits.atomicSigned := reqReg.atomicSigned
  io.mem.resp.ready := state === sMissFill || state === sWriteMem || state === sAtomic

  val fillWords = VecInit(Seq.tabulate(words)(i => io.mem.resp.bits.data(32 * i + 31, 32 * i)))

  val idx = io.req.bits.addr(offBits + idxBits - 1, offBits)
  val tg = io.req.bits.addr(c.addrBits - 1, offBits + idxBits)
  val isHit = valid(idx) && tags(idx) === tg

  switch(state) {
    is(sIdle) {
      when(io.req.valid) {
        reqReg := io.req.bits
        when(io.req.bits.atomic) {
          when(isHit) { valid(idx) := false.B }
          state := sAtomic
        }.elsewhen(io.req.bits.write) {
          when(isHit) {
            when(valid(idx)) { valid(idx) := false.B }
            state := sWriteHit
          }.otherwise {
            state := sWriteMem
          }
        }.otherwise {
          when(isHit) {
            state := sHitRead
          }.otherwise {
            state := sMissFill
          }
        }
      }
    }
    is(sHitRead) {
      respData := rdata(wordIdx)
      lineRespData := rdata.asUInt
      state := sResp
    }
    is(sMissFill) {
      when(io.mem.resp.valid) {
        data.write(lineIdx, fillWords)
        tags(lineIdx) := tag
        valid(lineIdx) := true.B
        respData := fillWords(wordIdx)
        lineRespData := io.mem.resp.bits.data
        state := sResp
      }
    }
    is(sWriteHit) {
      // Invalidate rather than patch: write-through keeps memory authoritative.
      state := sWriteMem
    }
    is(sWriteMem) {
      when(io.mem.resp.valid) { state := sResp }
    }
    is(sAtomic) {
      when(io.mem.resp.valid) {
        // The backing store returns the old word in the low lane.
        respData := io.mem.resp.bits.data(31, 0)
        state := sResp
      }
    }
    is(sResp) {
      when(io.resp.ready) { state := sIdle }
    }
  }

  // Performance counters (docs/perf.md).
  val stReadReqs = RegInit(0.U(32.W))
  val stReadHits = RegInit(0.U(32.W))
  val stWriteReqs = RegInit(0.U(32.W))
  val stAtomicReqs = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemBytes = RegInit(0.U(32.W))
  when(io.perfClear) {
    stReadReqs := 0.U
    stReadHits := 0.U
    stWriteReqs := 0.U
    stAtomicReqs := 0.U
    stMemReqs := 0.U
    stMemBytes := 0.U
  }.otherwise {
    when(io.req.fire) {
      when(io.req.bits.atomic) { stAtomicReqs := stAtomicReqs + 1.U }
        .elsewhen(io.req.bits.write) { stWriteReqs := stWriteReqs + 1.U }
        .otherwise {
          stReadReqs := stReadReqs + 1.U
          when(isHit) { stReadHits := stReadHits + 1.U }
        }
    }
    when(io.mem.req.fire) {
      stMemReqs := stMemReqs + 1.U
      stMemBytes := stMemBytes + Mux(io.mem.req.bits.write,
        PopCount(io.mem.req.bits.strb).pad(32),
        Mux(io.mem.req.bits.atomic, 4.U(32.W), (lineBytes).U(32.W)))
    }
  }
  io.stats.readReqs := stReadReqs
  io.stats.readHits := stReadHits
  io.stats.writeReqs := stWriteReqs
  io.stats.atomicReqs := stAtomicReqs
  io.stats.memReqs := stMemReqs
  io.stats.memBytes := stMemBytes

}

/** Per-CU instruction cache, 8 KiB, 64-byte lines, two instructions per fetch. */
class L1I(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new ICacheReq(c)))
    val resp = Decoupled(new ICacheResp)
    val mem = new AuroraMemPort(c)
    val perfClear = Input(Bool())
    val stats = Output(new Bundle {
      val reqs = UInt(32.W)
      val hits = UInt(32.W)
      val memReqs = UInt(32.W)
      val memBytes = UInt(32.W)
    })
  })

  val lineBytes = 64
  val words = lineBytes / 4
  val lines = 128
  val idxBits = log2Ceil(lines)
  val offBits = 6
  val tagBits = c.addrBits - offBits - idxBits

  val data = SyncReadMem(lines, Vec(words, UInt(32.W)))
  val tags = RegInit(VecInit(Seq.fill(lines)(0.U(tagBits.W))))
  val valid = RegInit(VecInit(Seq.fill(lines)(false.B)))
  val sIdle :: sHit :: sMiss :: sResp :: Nil = Enum(4)
  val state = RegInit(sIdle)
  val reqReg = Reg(new ICacheReq(c))
  val readIdx = Mux(state === sIdle,
    io.req.bits.pc(offBits + idxBits - 1, offBits),
    reqReg.pc(offBits + idxBits - 1, offBits))
  val rdata = data.read(readIdx)
  val instReg = Reg(UInt(64.W))
  val lineIdx = reqReg.pc(offBits + idxBits - 1, offBits)
  val pairIdx = reqReg.pc(offBits - 1, 3)
  val tag = Cat(0.U((c.addrBits - 32).W), reqReg.pc(31, offBits + idxBits))

  io.req.ready := state === sIdle
  io.resp.valid := state === sResp
  io.resp.bits.inst := instReg
  io.resp.bits.fault := false.B

  io.mem.req.valid := state === sMiss
  io.mem.req.bits.write := false.B
  io.mem.req.bits.addr := Cat(0.U((c.addrBits - 32).W), reqReg.pc(31, offBits), 0.U(offBits.W))
  io.mem.req.bits.data := 0.U
  io.mem.req.bits.strb := 0.U
  io.mem.req.bits.id := 0.U
  io.mem.req.bits.atomic := false.B
  io.mem.req.bits.atomicOp := 0.U
  io.mem.req.bits.atomicSize := 0.U
  io.mem.req.bits.atomicData := 0.U
  io.mem.req.bits.atomicCmp := 0.U
  io.mem.req.bits.atomicSigned := false.B
  io.mem.resp.ready := state === sMiss

  val fillWords = VecInit(Seq.tabulate(words)(i => io.mem.resp.bits.data(32 * i + 31, 32 * i)))

  switch(state) {
    is(sIdle) {
      when(io.req.valid) {
        val reqLine = io.req.bits.pc(offBits + idxBits - 1, offBits)
        val reqTag = Cat(0.U((c.addrBits - 32).W), io.req.bits.pc(31, offBits + idxBits))
        reqReg := io.req.bits
        when(valid(reqLine) && tags(reqLine) === reqTag) {
          state := sHit
        }.otherwise {
          state := sMiss
        }
      }
    }
    is(sHit) {
      instReg := Cat(rdata((pairIdx << 1) | 1.U), rdata(pairIdx << 1))
      state := sResp
    }
    is(sMiss) {
      when(io.mem.resp.valid) {
        data.write(lineIdx, fillWords)
        tags(lineIdx) := tag
        valid(lineIdx) := true.B
        instReg := Cat(fillWords((pairIdx << 1) | 1.U), fillWords(pairIdx << 1))
        state := sResp
      }
    }
    is(sResp) {
      when(io.resp.ready) { state := sIdle }
    }
  }

  // Performance counters (docs/perf.md).
  val stReqs = RegInit(0.U(32.W))
  val stHits = RegInit(0.U(32.W))
  val stMemReqs = RegInit(0.U(32.W))
  val stMemBytes = RegInit(0.U(32.W))
  val reqLineIdx = io.req.bits.pc(offBits + idxBits - 1, offBits)
  val reqTagBits = Cat(0.U((c.addrBits - 32).W), io.req.bits.pc(31, offBits + idxBits))
  val reqIsHit = valid(reqLineIdx) && tags(reqLineIdx) === reqTagBits
  when(io.perfClear) {
    stReqs := 0.U
    stHits := 0.U
    stMemReqs := 0.U
    stMemBytes := 0.U
  }.otherwise {
    when(io.req.fire) {
      stReqs := stReqs + 1.U
      when(reqIsHit) { stHits := stHits + 1.U }
    }
    when(io.mem.req.fire) {
      stMemReqs := stMemReqs + 1.U
      stMemBytes := stMemBytes + lineBytes.U(32.W)
    }
  }
  io.stats.reqs := stReqs
  io.stats.hits := stHits
  io.stats.memReqs := stMemReqs
  io.stats.memBytes := stMemBytes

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
  val readIdx = Mux(pend, raddr, io.req.bits.addr >> 2)
  val readBank = readIdx(bankBits - 1, 0)
  val readRow = readIdx >> bankBits.U
  val rdataBank = VecInit(mem.map(_.read(readRow)))
  val rdata = rdataBank(readBank)

  // Atomic RMW state. The line/word is read first; the write-back happens one
  // cycle later when `rdata` holds the old word, and the old value is returned
  // on `resp` in the same cycle (the shared-memory port is single-outstanding,
  // so no other access can interleave).
  val pendAtomic = RegInit(false.B)
  val pendAtomicOp = RegInit(0.U(3.W))
  val pendAtomicData = RegInit(0.U(32.W))
  val pendAtomicCmp = RegInit(0.U(32.W))
  val pendAtomicSigned = RegInit(false.B)
  val atomicWrote = RegInit(false.B)

  io.req.ready := !pend
  io.resp.valid := pend
  io.resp.bits.data := rdata

  when(io.req.fire) {
    pend := true.B
    raddr := io.req.bits.addr >> 2
    pendAtomic := io.req.bits.atomic
    pendAtomicOp := io.req.bits.atomicOp
    pendAtomicData := io.req.bits.atomicData
    pendAtomicCmp := io.req.bits.atomicCmp
    pendAtomicSigned := io.req.bits.atomicSigned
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
  when(pend && pendAtomic && !atomicWrote) {
    val bank = raddr(bankBits - 1, 0)
    val row = raddr >> bankBits.U
    val newData = AtomicALU(pendAtomicOp, rdata, pendAtomicData, pendAtomicCmp,
      pendAtomicSigned)
    for (b <- 0 until banks) {
      when(bank === b.U) { mem(b).write(row, newData) }
    }
    atomicWrote := true.B
  }
  when(pend && io.resp.ready) { pend := false.B }
}
