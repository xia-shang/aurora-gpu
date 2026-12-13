package aurora

import chisel3._
import chisel3.util._

object SoCParams {
  // 4 MiB of 64-bit-wide on-chip SRAM. Large enough for the triangle demo's
  // 2 MiB framebuffer.
  val memBytes = 4 * 1024 * 1024
  val memWords = memBytes / 8 // 524288
  val wordBits = 19
  val byteBits = 22

  // G4.6: general-purpose system memory (UMA/DRAM) model. A 16 MiB aperture
  // above the SRAM, addressed by both the CPU (32-bit RV32I) and the GPU
  // (40-bit AXI device addresses). It is a separate flat array, so it is not
  // an alias of the SRAM. See docs/soc.md §2 for the memory map.
  val dramBase = 0x40000000L
  val dramBytes = 16 * 1024 * 1024L
  val dramWords = (dramBytes / 8).toInt // 2097152
  val dramWordBits = 21
  val dramByteBits = 24
  // Fixed timing model: a read visits one "open row" and returns after
  // `dramReadLatency` cycles; a write is accepted and acknowledged after
  // `dramWriteLatency`. No banks, row misses, refresh or QoS are modelled
  // (documented gap).
  val dramReadLatency = 8
  val dramWriteLatency = 4

  val gpuBase = 0x80000000L
  val gpuSize = 0x10000L
  val mmioBase = 0xf0000000L
  val mmioSize = 0x1000L
  val uartOffset = 0x0
  val exitOffset = 0x4
  val cyclesLoOffset = 0x8
  val cyclesHiOffset = 0xc

  def inDram(addr: UInt): Bool =
    addr >= dramBase.U && addr < (dramBase + dramBytes).U
}

/** One 64-bit SRAM transaction. `word` is a word index, not a byte address. */
class SramReq extends Bundle {
  val write = Bool()
  val word = UInt(SoCParams.wordBits.W)
  val wdata = UInt(64.W)
  val wstrb = UInt(8.W)
}

class SramResp extends Bundle {
  val rdata = UInt(64.W)
}

class SramPort extends Bundle {
  val req = Decoupled(new SramReq)
  val resp = Flipped(Decoupled(new SramResp))
}

/** One 64-bit DRAM/UMA transaction. `word` is an index within the aperture,
  * not a system byte address. */
class DramReq extends Bundle {
  val write = Bool()
  val word = UInt(SoCParams.dramWordBits.W)
  val wdata = UInt(64.W)
  val wstrb = UInt(8.W)
}

class DramResp extends Bundle {
  val rdata = UInt(64.W)
}

class DramPort extends Bundle {
  val req = Decoupled(new DramReq)
  val resp = Flipped(Decoupled(new DramResp))
}

/** Single-port 64-bit SRAM shared by the CPU, the two GPU AXI masters and the
  * testbench debug port.
  *
  * One transaction is issued and its response delivered before the next is
  * accepted. Round-robin arbitration prevents the CPU's instruction fetch from
  * starving GPU line transfers. A read/write takes three cycles end to end,
  * which is far below the gate-level target but adequate for a bring-up SoC.
  */
class SramArbiter extends Module {
  val io = IO(new Bundle {
    val reqs = Vec(4, Flipped(Decoupled(new SramReq)))
    val resps = Vec(4, Decoupled(new SramResp))
    val dbgBusy = Output(Bool())
    val dbgPending = Output(Bool())
    val dbgOwner = Output(UInt(2.W))
    val dbgSel = Output(UInt(2.W))
  })

  // Byte-lane representation so SyncReadMem's masked write can implement the
  // 8-bit WSTRB of an AXI beat directly.
  val mem = SyncReadMem(SoCParams.memWords, Vec(8, UInt(8.W)))

  val rr = RegInit(0.U(2.W))
  val busy = RegInit(false.B)
  val pending = RegInit(false.B)
  val owner = RegInit(0.U(2.W))
  val isRead = RegInit(false.B)
  val respData = RegInit(0.U(64.W))

  val order = VecInit(Seq.tabulate(4)(i => io.reqs((rr + i.U)(1, 0)).valid))
  val anyValid = VecInit(io.reqs.map(_.valid)).asUInt.orR
  val selOff = PriorityEncoder(order)
  val sel = (rr + selOff)(1, 0)
  val canAccept = !busy && !pending

  io.dbgBusy := busy
  io.dbgPending := pending
  io.dbgOwner := owner
  io.dbgSel := sel

  for (i <- 0 until 4) {
    io.reqs(i).ready := canAccept && anyValid && sel === i.U
    io.resps(i).valid := pending && owner === i.U
    io.resps(i).bits.rdata := respData
  }

  val fire = io.reqs(sel).fire
  val req = io.reqs(sel).bits
  // The read data is registered by SyncReadMem and appears in the next cycle,
  // which is exactly when `busy` is high.
  val rd = mem.read(req.word, fire && !req.write).asUInt

  when(fire) {
    owner := sel
    isRead := !req.write
    busy := true.B
    when(req.write) {
      val wvec = VecInit(Seq.tabulate(8)(i => req.wdata(8 * i + 7, 8 * i)))
      mem.write(req.word, wvec, req.wstrb.asBools)
    }
  }
  when(busy) {
    pending := true.B
    respData := Mux(isRead, rd, 0.U)
    busy := false.B
  }
  when(pending && io.resps(owner).ready) { pending := false.B }
  when(fire) { rr := (sel + 1.U)(1, 0) }
}

/** Single-port 64-bit DRAM/UMA model shared by the CPU, the two GPU AXI
  * masters and the testbench debug port.
  *
  * This is a bounded functional/timing stand-in for general-purpose system
  * memory, not a controller: one flat 16 MiB array with a fixed latency (8
  * cycles for a read, 4 for an acknowledged write) and byte strobes. There is
  * no bank/row state, refresh, ECC or QoS; those remain documented gaps. Like
  * the SRAM, one transaction is issued and its response delivered before the
  * next is accepted, and round-robin arbitration keeps CPU fetch from starving
  * GPU line traffic.
  */
class DramArbiter extends Module {
  val io = IO(new Bundle {
    val reqs = Vec(4, Flipped(Decoupled(new DramReq)))
    val resps = Vec(4, Decoupled(new DramResp))
    val dbgBusy = Output(Bool())
    val dbgPending = Output(Bool())
    val dbgOwner = Output(UInt(2.W))
    val dbgSel = Output(UInt(2.W))
    val dbgAccesses = Output(UInt(32.W))
    val dbgWrites = Output(UInt(32.W))
  })

  val maxLat = math.max(SoCParams.dramReadLatency, SoCParams.dramWriteLatency)
  val latBits = math.max(log2Ceil(maxLat + 1), 1)

  val mem = SyncReadMem(SoCParams.dramWords, Vec(8, UInt(8.W)))

  val rr = RegInit(0.U(2.W))
  val busy = RegInit(false.B)
  val pending = RegInit(false.B)
  val owner = RegInit(0.U(2.W))
  val isRead = RegInit(false.B)
  val respData = RegInit(0.U(64.W))
  val count = RegInit(0.U(latBits.W))
  val rdData = RegInit(0.U(64.W))
  val rdLatched = RegInit(false.B)
  val accesses = RegInit(0.U(32.W))
  val writes = RegInit(0.U(32.W))

  val order = VecInit(Seq.tabulate(4)(i => io.reqs((rr + i.U)(1, 0)).valid))
  val anyValid = VecInit(io.reqs.map(_.valid)).asUInt.orR
  val selOff = PriorityEncoder(order)
  val sel = (rr + selOff)(1, 0)
  val canAccept = !busy && !pending

  io.dbgBusy := busy
  io.dbgPending := pending
  io.dbgOwner := owner
  io.dbgSel := sel
  io.dbgAccesses := accesses
  io.dbgWrites := writes

  for (i <- 0 until 4) {
    io.reqs(i).ready := canAccept && anyValid && sel === i.U
    io.resps(i).valid := pending && owner === i.U
    io.resps(i).bits.rdata := respData
  }

  val fire = io.reqs(sel).fire
  val req = io.reqs(sel).bits
  val rd = mem.read(req.word, fire && !req.write).asUInt

  when(fire) {
    owner := sel
    isRead := !req.write
    busy := true.B
    count := Mux(req.write, SoCParams.dramWriteLatency.U,
      SoCParams.dramReadLatency.U)
    rdLatched := false.B
    accesses := accesses + 1.U
    when(req.write) {
      val wvec = VecInit(Seq.tabulate(8)(i => req.wdata(8 * i + 7, 8 * i)))
      mem.write(req.word, wvec, req.wstrb.asBools)
      writes := writes + 1.U
    }
  }
  when(busy) {
    // SyncReadMem registers the read data for the cycle after `fire`, which is
    // the first busy cycle.
    when(!rdLatched) {
      rdData := rd
      rdLatched := true.B
    }
    when(count === 1.U) {
      busy := false.B
      pending := true.B
      respData := Mux(isRead, rdData, 0.U)
    }.otherwise {
      count := count - 1.U
    }
  }
  when(pending && io.resps(owner).ready) { pending := false.B }
  when(fire) { rr := (sel + 1.U)(1, 0) }
}

/** AXI4-Lite master used by the CPU to reach the Aurora BAR0 CSR window.
  *
  * Sequential but fully handshaked: AW/W/B for writes and AR/R for reads. The
  * CPU-side request is held until the AXI transaction completes.
  */
class Axi4LiteMaster extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new CpuMemReq))
    val resp = Decoupled(new CpuMemResp)
    val axi = new Axi4LitePort
  })

  val sIdle :: sAw :: sW :: sB :: sAr :: sR :: sResp :: Nil = Enum(7)
  val state = RegInit(sIdle)
  val writeReg = Reg(Bool())
  val addrReg = Reg(UInt(16.W))
  val dataReg = Reg(UInt(32.W))
  val strbReg = Reg(UInt(4.W))
  val respData = Reg(UInt(32.W))

  io.req.ready := state === sIdle
  io.resp.valid := state === sResp
  io.resp.bits.rdata := respData

  when(io.req.fire) {
    writeReg := io.req.bits.write
    addrReg := io.req.bits.addr(15, 0)
    dataReg := io.req.bits.wdata
    strbReg := io.req.bits.wstrb
    state := Mux(io.req.bits.write, sAw, sAr)
  }

  io.axi.aw.valid := state === sAw
  io.axi.aw.bits.addr := addrReg
  when(io.axi.aw.fire) { state := sW }

  io.axi.w.valid := state === sW
  io.axi.w.bits.data := dataReg
  io.axi.w.bits.strb := strbReg
  when(io.axi.w.fire) { state := sB }

  io.axi.b.ready := state === sB
  when(io.axi.b.fire) { state := sResp }

  io.axi.ar.valid := state === sAr
  io.axi.ar.bits.addr := addrReg
  when(io.axi.ar.fire) { state := sR }

  io.axi.r.ready := state === sR
  when(io.axi.r.fire) {
    respData := io.axi.r.bits.data
    state := sResp
  }

  when(state === sResp) {
    when(io.resp.fire) { state := sIdle }
  }
}

/** AXI4 slave backed by the SoC SRAM and the DRAM/UMA aperture. Supports the
  * INCR bursts produced by [[Axi4Master]]: one 8-byte word per beat, 64-bit
  * data, byte strobes. The aperture is selected from the line base address at
  * transaction start; both apertures are 64-byte aligned and larger than a
  * line, so an AXI line burst never straddles them. Only one read or write
  * transaction is in flight at a time; the Aurora masters themselves have a
  * single outstanding line request.
  */
class Axi4Ram extends Module {
  val io = IO(new Bundle {
    val axi = Flipped(new Axi4MasterPort)
    val mem = new SramPort
    val dram = new DramPort
    val dbgState = Output(UInt(4.W))
    val dbgBeat = Output(UInt(8.W))
  })

  val sIdle :: sAr :: sRMem :: sRWait :: sRData :: sWBeat :: sWMem :: sWWait :: sB :: Nil =
    Enum(9)
  val state = RegInit(sIdle)

  val idReg = Reg(UInt(4.W))
  val addrReg = Reg(UInt(40.W))
  val lenReg = Reg(UInt(8.W))
  val beat = Reg(UInt(8.W))
  val beatData = Reg(UInt(64.W))
  val beatStrb = Reg(UInt(8.W))
  val beatLast = Reg(Bool())
  val beatLastReg = Reg(Bool())
  val rdataReg = Reg(UInt(64.W))
  // Aperture selected at transaction start. The whole 64-byte line is in one
  // aperture (both bases are line-aligned), so this stays valid for every beat.
  val dramReg = RegInit(false.B)

  io.dbgState := state
  io.dbgBeat := beat

  def sramWordOf(addr: UInt, beatIdx: UInt): UInt =
    (addr + (beatIdx << 3))(SoCParams.byteBits - 1, 3)

  def dramWordOf(addr: UInt, beatIdx: UInt): UInt =
    ((addr - SoCParams.dramBase.U) + (beatIdx << 3))(
      SoCParams.dramByteBits - 1, 3)

  io.axi.aw.ready := state === sIdle && io.axi.aw.valid
  io.axi.ar.ready := state === sIdle && !io.axi.aw.valid && io.axi.ar.valid
  io.axi.w.ready := state === sWBeat
  io.axi.b.valid := state === sB
  io.axi.b.bits.id := idReg
  io.axi.b.bits.resp := AxiResp.OKAY
  io.axi.r.valid := state === sRData
  io.axi.r.bits.id := idReg
  io.axi.r.bits.data := rdataReg
  io.axi.r.bits.resp := AxiResp.OKAY
  io.axi.r.bits.last := beat === lenReg

  io.mem.req.valid := false.B
  io.mem.req.bits.write := false.B
  io.mem.req.bits.word := 0.U
  io.mem.req.bits.wdata := 0.U
  io.mem.req.bits.wstrb := 0.U
  io.mem.resp.ready := false.B
  io.dram.req.valid := false.B
  io.dram.req.bits.write := false.B
  io.dram.req.bits.word := 0.U
  io.dram.req.bits.wdata := 0.U
  io.dram.req.bits.wstrb := 0.U
  io.dram.resp.ready := false.B

  when(io.axi.aw.fire) {
    idReg := io.axi.aw.bits.id
    addrReg := io.axi.aw.bits.addr
    lenReg := io.axi.aw.bits.len
    dramReg := SoCParams.inDram(io.axi.aw.bits.addr)
    beat := 0.U
    state := sWBeat
  }.elsewhen(io.axi.ar.fire) {
    idReg := io.axi.ar.bits.id
    addrReg := io.axi.ar.bits.addr
    lenReg := io.axi.ar.bits.len
    dramReg := SoCParams.inDram(io.axi.ar.bits.addr)
    beat := 0.U
    state := sRMem
  }

  switch(state) {
    is(sWBeat) {
      when(io.axi.w.fire) {
        beatData := io.axi.w.bits.data
        beatStrb := io.axi.w.bits.strb
        beatLastReg := io.axi.w.bits.last
        state := sWMem
      }
    }
    is(sWMem) {
      when(dramReg) {
        io.dram.req.valid := true.B
        io.dram.req.bits.write := true.B
        io.dram.req.bits.word := dramWordOf(addrReg, beat)
        io.dram.req.bits.wdata := beatData
        io.dram.req.bits.wstrb := beatStrb
        when(io.dram.req.fire) { state := sWWait }
      }.otherwise {
        io.mem.req.valid := true.B
        io.mem.req.bits.write := true.B
        io.mem.req.bits.word := sramWordOf(addrReg, beat)
        io.mem.req.bits.wdata := beatData
        io.mem.req.bits.wstrb := beatStrb
        when(io.mem.req.fire) { state := sWWait }
      }
    }
    is(sWWait) {
      when(dramReg) {
        io.dram.resp.ready := true.B
        when(io.dram.resp.valid) {
          when(beatLastReg) {
            state := sB
          }.otherwise {
            beat := beat + 1.U
            state := sWBeat
          }
        }
      }.otherwise {
        io.mem.resp.ready := true.B
        when(io.mem.resp.valid) {
          when(beatLastReg) {
            state := sB
          }.otherwise {
            beat := beat + 1.U
            state := sWBeat
          }
        }
      }
    }
    is(sB) {
      when(io.axi.b.fire) { state := sIdle }
    }
    is(sRMem) {
      when(dramReg) {
        io.dram.req.valid := true.B
        io.dram.req.bits.write := false.B
        io.dram.req.bits.word := dramWordOf(addrReg, beat)
        when(io.dram.req.fire) { state := sRWait }
      }.otherwise {
        io.mem.req.valid := true.B
        io.mem.req.bits.write := false.B
        io.mem.req.bits.word := sramWordOf(addrReg, beat)
        when(io.mem.req.fire) { state := sRWait }
      }
    }
    is(sRWait) {
      when(dramReg) {
        io.dram.resp.ready := true.B
        when(io.dram.resp.valid) {
          rdataReg := io.dram.resp.bits.rdata
          state := sRData
        }
      }.otherwise {
        io.mem.resp.ready := true.B
        when(io.mem.resp.valid) {
          rdataReg := io.mem.resp.bits.rdata
          state := sRData
        }
      }
    }
    is(sRData) {
      when(io.axi.r.fire) {
        when(beat === lenReg) {
          state := sIdle
        }.otherwise {
          beat := beat + 1.U
          state := sRMem
        }
      }
    }
  }
}

/** Memory-mapped UART transmit, simulation exit and a free-running cycle
  * counter. Writes to offset 0 emit a byte on `uart`; writes to offset 4 pulse
  * `exit` with the status word (the testbench stops and checks it). Reads of
  * offsets 8/12 return the low/high cycle counter halves. */
class SimpleMmio extends Module {
  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new CpuMemReq))
    val resp = Decoupled(new CpuMemResp)
    val uart = Output(Valid(UInt(8.W)))
    val exit = Output(Valid(UInt(32.W)))
    val cycles = Input(UInt(64.W))
  })

  val pending = RegInit(false.B)
  val rdata = RegInit(0.U(32.W))

  io.req.ready := !pending
  io.uart.valid := false.B
  io.uart.bits := 0.U
  io.exit.valid := false.B
  io.exit.bits := 0.U
  io.resp.valid := pending
  io.resp.bits.rdata := rdata

  when(io.req.fire) {
    val off = io.req.bits.addr(3, 0)
    when(io.req.bits.write) {
      when(off === 0.U) {
        io.uart.valid := true.B
        io.uart.bits := io.req.bits.wdata(7, 0)
      }.elsewhen(off === 4.U) {
        io.exit.valid := true.B
        io.exit.bits := io.req.bits.wdata
      }
    }.otherwise {
      rdata := MuxLookup(off, 0.U(32.W))(
        Seq(
          8.U -> io.cycles(31, 0),
          12.U -> io.cycles(63, 32)
        )
      )
    }
    pending := true.B
  }
  when(pending && io.resp.fire) { pending := false.B }
}

class DbgReq extends Bundle {
  val write = Bool()
  val addr = UInt(32.W)
  val wdata = UInt(64.W)
  val wstrb = UInt(8.W)
}

/** Testbench debug port: 64-bit aligned SRAM read/write. Used to load firmware
  * while reset is asserted and to inspect results/framebuffers afterwards. */
class DbgPort extends Bundle {
  val req = Flipped(Decoupled(new DbgReq))
  val resp = Decoupled(new SramResp)
}

/** Aurora SoC: RV32I host CPU + 4 MiB shared SRAM + 16 MiB DRAM/UMA model +
  * Aurora GPU.
  *
  * CPU memory map:
  *   0x0000_0000 - 0x003f_ffff  4 MiB SRAM (firmware, GPU code/data, framebuffer)
  *   0x4000_0000 - 0x40ff_ffff  16 MiB general-purpose system memory (UMA/DRAM)
  *   0x8000_0000 - 0x8000_ffff  Aurora BAR0 (16-bit CSR window, via AXI4-Lite)
  *   0xf000_0000 + 0x0          UART TX (write byte)
  *   0xf000_0000 + 0x4          simulation exit (write status)
  *   0xf000_0000 + 0x8/0xc      cycle counter low/high (read)
  * Unmapped CPU addresses complete with zero data (the bring-up bus has no
  * error channel).
  *
  * The GPU's two AuroraMemPort masters are converted to AXI4 and served by two
  * AXI4 RAM slaves. Each slave routes a 64-byte line burst to either the SRAM
  * or the DRAM aperture from the line base address. CPU and debug traffic is
  * routed the same way; the two apertures are separate arrays, so they cannot
  * alias each other.
  *
  * The SoC top elaborates `AuroraTop` monolithically. The block-elaboration
  * flow cannot serve this top yet: it needs the `useMmu = true` CU, while
  * `GenBlocks` emits the `useMmu = false` CU, and `GpuMcu`/`CU` would both
  * define the MMU module (docs/20-block-elaboration.md §7). `build_soc.sh`
  * therefore compiles one self-contained `AuroraSoC.sv`.
  */
class AuroraSoC(c: AuroraConfig = AuroraConfig.default,
                monolithic: Boolean = true) extends Module {
  val io = IO(new Bundle {
    val run = Input(Bool())
    val uart = Output(Valid(UInt(8.W)))
    val exit = Output(Valid(UInt(32.W)))
    val halted = Output(Bool())
    val haltCode = Output(UInt(8.W))
    val dbgPc = Output(UInt(32.W))
    val gpuIrq = Output(Bool())
    val dbg = new DbgPort
    val dbgArbBusy = Output(Bool())
    val dbgArbPending = Output(Bool())
    val dbgArbOwner = Output(UInt(2.W))
    val dbgArbSel = Output(UInt(2.W))
    val dbgMemBridgeState = Output(UInt(3.W))
    val dbgMemBridgeAwDone = Output(Bool())
    val dbgMemBridgeBeat = Output(UInt(3.W))
    val dbgMemRamState = Output(UInt(4.W))
    val dbgMemRamBeat = Output(UInt(8.W))
    // G4.6 DRAM/UMA model activity: accepted transactions and writes.
    val dbgDramBusy = Output(Bool())
    val dbgDramAccesses = Output(UInt(32.W))
    val dbgDramWrites = Output(UInt(32.W))
    // G4.3 coherent host-write aperture debug.
    val dbgCohPend = Output(Bool())
    val dbgCohDoneSeen = Output(Bool())
    val dbgCohStoreIssued = Output(Bool())
    val dbgCohDone = Output(Bool())
    val dbgCohState = Output(UInt(3.W))
  })

  val cpu = Module(new Rv32iCore)
  val arb = Module(new SramArbiter)
  val dram = Module(new DramArbiter)
  val gpu = Module(new AuroraTop(c, monolithic))
  val memBridge = Module(new Axi4Master(c))
  val mem2Bridge = Module(new Axi4Master(c))
  val memRam = Module(new Axi4Ram)
  val mem2Ram = Module(new Axi4Ram)
  val mmioMaster = Module(new Axi4LiteMaster)
  val mmioSlave = Module(new Axi4LiteSlave)
  val simple = Module(new SimpleMmio)

  io.dbgArbBusy := arb.io.dbgBusy
  io.dbgArbPending := arb.io.dbgPending
  io.dbgArbOwner := arb.io.dbgOwner
  io.dbgArbSel := arb.io.dbgSel
  io.dbgMemBridgeState := memBridge.io.dbgState
  io.dbgMemBridgeAwDone := memBridge.io.dbgAwDone
  io.dbgMemBridgeBeat := memBridge.io.dbgBeat
  io.dbgMemRamState := memRam.io.dbgState
  io.dbgMemRamBeat := memRam.io.dbgBeat
  io.dbgDramBusy := dram.io.dbgBusy
  io.dbgDramAccesses := dram.io.dbgAccesses
  io.dbgDramWrites := dram.io.dbgWrites

  val cycles = RegInit(0.U(64.W))
  cycles := cycles + 1.U
  simple.io.cycles := cycles

  // GPU memory side.
  gpu.io.mem <> memBridge.io.mem
  gpu.io.mem2 <> mem2Bridge.io.mem
  memBridge.io.axi <> memRam.io.axi
  mem2Bridge.io.axi <> mem2Ram.io.axi
  arb.io.reqs(1) <> memRam.io.mem.req
  memRam.io.mem.resp <> arb.io.resps(1)
  arb.io.reqs(2) <> mem2Ram.io.mem.req
  mem2Ram.io.mem.resp <> arb.io.resps(2)
  dram.io.reqs(1) <> memRam.io.dram.req
  memRam.io.dram.resp <> dram.io.resps(1)
  dram.io.reqs(2) <> mem2Ram.io.dram.req
  mem2Ram.io.dram.resp <> dram.io.resps(2)

  // GPU MMIO side: CPU -> AXI4-Lite master -> AXI4-Lite slave -> HostBus.
  mmioMaster.io.axi <> mmioSlave.io.axi
  mmioSlave.io.host <> gpu.io.host

  io.gpuIrq := gpu.io.irq

  // ------------------------------------------------------------- CPU router
  val cpuReq = Wire(Decoupled(new CpuMemReq))
  // The testbench holds `run` low while loading firmware through the debug
  // port, then raises it to start the CPU. Reset alone cannot be used for
  // this: the SRAM arbiter's response state is held in reset, so debug
  // transactions would never complete while reset is asserted.
  cpuReq.valid := cpu.io.mem.req.valid && io.run
  cpuReq.bits := cpu.io.mem.req.bits
  cpu.io.mem.req.ready := cpuReq.ready
  val cpuResp = cpu.io.mem.resp

  val addr = cpuReq.bits.addr
  val isSram = addr < SoCParams.memBytes.U
  val isDram = SoCParams.inDram(addr)
  val isGpu = addr >= SoCParams.gpuBase.U &&
    addr < (SoCParams.gpuBase + SoCParams.gpuSize).U
  val isSimple = addr >= SoCParams.mmioBase.U &&
    addr < (SoCParams.mmioBase + SoCParams.mmioSize).U
  val isShared = isSram || isDram
  val isBad = !isShared && !isGpu && !isSimple
  // 0 = SRAM, 1 = GPU BAR0, 2 = UART/exit/cycles, 3 = DRAM/UMA (or unmapped).
  val route = Mux(
    isSram,
    0.U(2.W),
    Mux(isGpu, 1.U(2.W), Mux(isSimple, 2.U(2.W), 3.U(2.W)))
  )

  val routeReg = RegInit(0.U(2.W))
  val badReg = RegInit(false.B)
  val halfReg = RegInit(false.B)
  val badPending = RegInit(false.B)
  when(cpuReq.fire) {
    routeReg := route
    badReg := isBad
    halfReg := addr(2)
    when(isBad) { badPending := true.B }
  }

  // ------------------------------------------------- G4.3/G4.6 host coherence
  // The CPU writes shared memory (SRAM or the DRAM/UMA aperture) directly
  // while every GPU master reads it through the L2. A CPU store can therefore
  // be hidden behind an already cached line (the command ring is the important
  // case). Announce each shared-memory store on the GPU's coherent host-write
  // aperture and hold the store until the L2 has cleaned and invalidated the
  // matching line; the store then commits to the backing aperture while the L2
  // is still quiesced, and the aperture is released only after the store's
  // response has returned. The next GPU line fetch therefore always misses and
  // observes the host data. This is the submission-boundary policy: the CPU
  // store is uncached from the GPU's point of view, there is no hidden CPU
  // cache and no hardware-coherent L1.
  val cpuSharedWrite = cpuReq.valid && isShared && cpuReq.bits.write
  val cohPend = RegInit(false.B)
  val cohAddrReg = RegInit(0.U(32.W))
  val cohDoneSeen = RegInit(false.B)
  val cohStoreIssued = RegInit(false.B)
  when(cpuSharedWrite && !cohPend) {
    cohPend := true.B
    cohAddrReg := cpuReq.bits.addr
    cohDoneSeen := false.B
    cohStoreIssued := false.B
  }
  when(cohPend && gpu.io.coh.done) { cohDoneSeen := true.B }
  when(cohPend && cpuReq.fire && isShared && cpuReq.bits.write) {
    cohStoreIssued := true.B
  }
  when(cohPend && cohStoreIssued && cpuResp.fire &&
       (routeReg === 0.U || (routeReg === 3.U && !badReg))) {
    cohPend := false.B
  }
  // The testbench parks the CPU after firmware exit; do not leave the GPU
  // aperture open in that state.
  when(!io.run) { cohPend := false.B }
  gpu.io.coh.valid := cohPend
  gpu.io.coh.addr := cohAddrReg.pad(c.addrBits)
  io.dbgCohPend := cohPend
  io.dbgCohDoneSeen := cohDoneSeen
  io.dbgCohStoreIssued := cohStoreIssued
  io.dbgCohDone := gpu.io.coh.done
  io.dbgCohState := gpu.io.dbgCohState

  // SRAM path.
  val sramReq = Wire(Decoupled(new SramReq))
  val hiHalf = addr(2)
  // A store may only be issued once *this* store's coherence operation has
  // completed. Requiring `cohPend` as well as `cohDoneSeen` closes the
  // first-cycle window in which the previous store's `cohDoneSeen` would still
  // be high: the store must capture its own request and see its own `done`.
  sramReq.valid := cpuReq.valid && isSram &&
    (!cpuReq.bits.write || (cohPend && cohDoneSeen))
  sramReq.bits.write := cpuReq.bits.write
  sramReq.bits.word := addr(SoCParams.byteBits - 1, 3)
  sramReq.bits.wdata := Mux(
    hiHalf,
    Cat(cpuReq.bits.wdata, 0.U(32.W)),
    Cat(0.U(32.W), cpuReq.bits.wdata)
  )
  sramReq.bits.wstrb := Mux(
    hiHalf,
    Cat(cpuReq.bits.wstrb, 0.U(4.W)),
    Cat(0.U(4.W), cpuReq.bits.wstrb)
  )
  arb.io.reqs(0) <> sramReq

  // DRAM/UMA path. `word` is local to the aperture, so the model does not need
  // the system base in its address.
  val dramReq = Wire(Decoupled(new DramReq))
  dramReq.valid := cpuReq.valid && isDram &&
    (!cpuReq.bits.write || (cohPend && cohDoneSeen))
  dramReq.bits.write := cpuReq.bits.write
  dramReq.bits.word := (addr - SoCParams.dramBase.U)(SoCParams.dramByteBits - 1, 3)
  dramReq.bits.wdata := Mux(
    hiHalf,
    Cat(cpuReq.bits.wdata, 0.U(32.W)),
    Cat(0.U(32.W), cpuReq.bits.wdata)
  )
  dramReq.bits.wstrb := Mux(
    hiHalf,
    Cat(cpuReq.bits.wstrb, 0.U(4.W)),
    Cat(0.U(4.W), cpuReq.bits.wstrb)
  )
  dram.io.reqs(0) <> dramReq

  // GPU MMIO path.
  val gpuReq = Wire(Decoupled(new CpuMemReq))
  gpuReq.valid := cpuReq.valid && isGpu
  gpuReq.bits := cpuReq.bits
  mmioMaster.io.req <> gpuReq

  // UART/exit/counter path.
  val simpleReq = Wire(Decoupled(new CpuMemReq))
  simpleReq.valid := cpuReq.valid && isSimple
  simpleReq.bits := cpuReq.bits
  simple.io.req <> simpleReq

  cpuReq.ready := Mux(
    route === 0.U,
    sramReq.ready,
    Mux(
      route === 1.U,
      gpuReq.ready,
      Mux(route === 2.U, simpleReq.ready,
        Mux(isBad, true.B, dramReq.ready))
    )
  )

  val sramWord = arb.io.resps(0).bits.rdata
  val dramWord = dram.io.resps(0).bits.rdata
  cpuResp.valid := Mux(
    routeReg === 0.U,
    arb.io.resps(0).valid,
    Mux(
      routeReg === 1.U,
      mmioMaster.io.resp.valid,
      Mux(
        routeReg === 2.U,
        simple.io.resp.valid,
        Mux(badReg, badPending, dram.io.resps(0).valid)
      )
    )
  )
  cpuResp.bits.rdata := Mux(
    routeReg === 0.U,
    Mux(halfReg, sramWord(63, 32), sramWord(31, 0)),
    Mux(
      routeReg === 1.U,
      mmioMaster.io.resp.bits.rdata,
      Mux(
        routeReg === 2.U,
        simple.io.resp.bits.rdata,
        Mux(badReg, 0.U, Mux(halfReg, dramWord(63, 32), dramWord(31, 0)))
      )
    )
  )
  arb.io.resps(0).ready := cpuResp.ready && routeReg === 0.U
  mmioMaster.io.resp.ready := cpuResp.ready && routeReg === 1.U
  simple.io.resp.ready := cpuResp.ready && routeReg === 2.U
  dram.io.resps(0).ready := cpuResp.ready && routeReg === 3.U && !badReg
  when(cpuResp.fire && routeReg === 3.U && badReg) { badPending := false.B }

  // ----------------------------------------------------------- debug port
  // The debug port reaches both apertures so the testbench can load firmware
  // into SRAM and inspect UMA buffers/results in DRAM without the CPU.
  val dbgIsDram = SoCParams.inDram(io.dbg.req.bits.addr)
  val dbgReq = Wire(Decoupled(new SramReq))
  dbgReq.valid := io.dbg.req.valid && !dbgIsDram
  dbgReq.bits.write := io.dbg.req.bits.write
  dbgReq.bits.word := io.dbg.req.bits.addr(SoCParams.byteBits - 1, 3)
  dbgReq.bits.wdata := io.dbg.req.bits.wdata
  dbgReq.bits.wstrb := io.dbg.req.bits.wstrb
  arb.io.reqs(3) <> dbgReq

  val dbgDramReq = Wire(Decoupled(new DramReq))
  dbgDramReq.valid := io.dbg.req.valid && dbgIsDram
  dbgDramReq.bits.write := io.dbg.req.bits.write
  dbgDramReq.bits.word :=
    (io.dbg.req.bits.addr - SoCParams.dramBase.U)(SoCParams.dramByteBits - 1, 3)
  dbgDramReq.bits.wdata := io.dbg.req.bits.wdata
  dbgDramReq.bits.wstrb := io.dbg.req.bits.wstrb
  dram.io.reqs(3) <> dbgDramReq

  io.dbg.req.ready := Mux(dbgIsDram, dbgDramReq.ready, dbgReq.ready)
  io.dbg.resp.valid := Mux(dbgIsDram, dram.io.resps(3).valid,
    arb.io.resps(3).valid)
  io.dbg.resp.bits.rdata := Mux(dbgIsDram, dram.io.resps(3).bits.rdata,
    arb.io.resps(3).bits.rdata)
  arb.io.resps(3).ready := io.dbg.resp.ready && !dbgIsDram
  dram.io.resps(3).ready := io.dbg.resp.ready && dbgIsDram

  io.uart := simple.io.uart
  io.exit := simple.io.exit
  io.halted := cpu.io.halted
  io.haltCode := cpu.io.haltCode
  io.dbgPc := cpu.io.dbgPc
}
