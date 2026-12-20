package aurora

import chisel3._
import chisel3.util._

/** AXI4-Lite channel bundles, written from the *master* point of view.
  *
  * A slave exposes `Flipped(new Axi4LitePort)`, a master `new Axi4LitePort`.
  * All channels are independent `Decoupled` interfaces.
  */
class Axi4LiteAw extends Bundle {
  val addr = UInt(16.W)
}

class Axi4LiteW extends Bundle {
  val data = UInt(32.W)
  val strb = UInt(4.W)
}

class Axi4LiteB extends Bundle {
  val resp = UInt(2.W)
}

class Axi4LiteAr extends Bundle {
  val addr = UInt(16.W)
}

class Axi4LiteR extends Bundle {
  val data = UInt(32.W)
  val resp = UInt(2.W)
}

class Axi4LitePort extends Bundle {
  val aw = Decoupled(new Axi4LiteAw)
  val w = Decoupled(new Axi4LiteW)
  val b = Flipped(Decoupled(new Axi4LiteB))
  val ar = Decoupled(new Axi4LiteAr)
  val r = Flipped(Decoupled(new Axi4LiteR))
}

/** Full AXI4 channel bundles, master point of view. 64-bit data, 40-bit
  * address, 4-bit IDs. This design only generates INCR bursts. */
class Axi4Aw extends Bundle {
  val id = UInt(4.W)
  val addr = UInt(40.W)
  val len = UInt(8.W)
  val size = UInt(3.W)
  val burst = UInt(2.W)
}

class Axi4W extends Bundle {
  val data = UInt(64.W)
  val strb = UInt(8.W)
  val last = Bool()
}

class Axi4B extends Bundle {
  val id = UInt(4.W)
  val resp = UInt(2.W)
}

class Axi4Ar extends Bundle {
  val id = UInt(4.W)
  val addr = UInt(40.W)
  val len = UInt(8.W)
  val size = UInt(3.W)
  val burst = UInt(2.W)
}

class Axi4R extends Bundle {
  val id = UInt(4.W)
  val data = UInt(64.W)
  val resp = UInt(2.W)
  val last = Bool()
}

class Axi4MasterPort extends Bundle {
  val aw = Decoupled(new Axi4Aw)
  val w = Decoupled(new Axi4W)
  val b = Flipped(Decoupled(new Axi4B))
  val ar = Decoupled(new Axi4Ar)
  val r = Flipped(Decoupled(new Axi4R))
}

object AxiResp {
  val OKAY = 0.U(2.W)
  val SLVERR = 2.U(2.W)
}

/** AXI4-Lite slave (32-bit, 16-bit BAR address) over [[HostBus]].
  *
  * - AW and W are captured independently and may arrive in either order.
  * - Writes with a partial WSTRB are performed as a HostBus read followed by a
  *   merged write, so byte enables are honoured even though HostBus is
  *   word-granular.
  * - One write and one read may be outstanding. The single HostBus is shared by
  *   a small arbiter that gives writes priority.
  * - B/RESP and R/RESP are always OKAY; HostBus has no error channel.
  *
  * This is the MMIO path used by the SoC CPU to reach the Aurora CSR file.
  */
class Axi4LiteSlave extends Module {
  val io = IO(new Bundle {
    val axi = Flipped(new Axi4LitePort)
    val host = new HostBus
  })

  val wIdle :: wRead :: wWrite :: wResp :: Nil = Enum(4)
  val rIdle :: rHost :: rRespond :: Nil = Enum(3)

  val wstate = RegInit(wIdle)
  val rstate = RegInit(rIdle)

  // Independent write-address / write-data holding registers.
  val awValid = RegInit(false.B)
  val awAddr = Reg(UInt(16.W))
  val wValid = RegInit(false.B)
  val wData = Reg(UInt(32.W))
  val wStrb = Reg(UInt(4.W))
  // Read-address holding register and response registers.
  val arValid = RegInit(false.B)
  val arAddr = Reg(UInt(16.W))
  val bValid = RegInit(false.B)
  val rValid = RegInit(false.B)
  val rData = Reg(UInt(32.W))
  val merged = Reg(UInt(32.W))

  io.axi.aw.ready := !awValid
  io.axi.w.ready := !wValid
  io.axi.ar.ready := !arValid

  when(io.axi.aw.fire) {
    awValid := true.B
    awAddr := io.axi.aw.bits.addr
  }
  when(io.axi.w.fire) {
    wValid := true.B
    wData := io.axi.w.bits.data
    wStrb := io.axi.w.bits.strb
  }
  when(io.axi.ar.fire) {
    arValid := true.B
    arAddr := io.axi.ar.bits.addr
  }

  val byteMask = Cat(
    Fill(8, wStrb(3)),
    Fill(8, wStrb(2)),
    Fill(8, wStrb(1)),
    Fill(8, wStrb(0))
  )
  val mergedData = (io.host.rdata & ~byteMask) | (wData & byteMask)

  // Write-only start condition. Both channels have to be held in their
  // registers; new AW/W are accepted while a previous response is pending.
  when(wstate === wIdle && awValid && wValid) {
    when(wStrb === "b1111".U) {
      // Full-word write: no read-modify-write, use the write data directly.
      merged := wData
      wstate := wWrite
    }.otherwise {
      wstate := wRead
    }
  }

  val wNeedsHost = wstate === wRead || wstate === wWrite
  val rNeedsHost = rstate === rHost
  // Writes win arbitration so a read-modify-write cannot be interleaved with
  // another read of the same register.
  val writeGrant = wNeedsHost
  val readGrant = !writeGrant && rNeedsHost

  io.host.valid := wNeedsHost || rNeedsHost
  io.host.write := wstate === wWrite
  io.host.addr := Mux(writeGrant, awAddr, arAddr)
  io.host.wdata := merged
  val hostFire = io.host.valid && io.host.ready

  when(wstate === wRead && hostFire) {
    merged := mergedData
    wstate := wWrite
  }
  when(wstate === wWrite && hostFire) {
    awValid := false.B
    wValid := false.B
    bValid := true.B
    wstate := wResp
  }

  // Read path. Capture the HostBus data in the cycle it is ready.
  when(rstate === rIdle && arValid) {
    rstate := rHost
  }
  when(rstate === rHost && readGrant && hostFire) {
    rData := io.host.rdata
    arValid := false.B
    rValid := true.B
    rstate := rRespond
  }

  io.axi.b.valid := bValid
  io.axi.b.bits.resp := AxiResp.OKAY
  when(io.axi.b.fire) {
    bValid := false.B
    wstate := wIdle
  }

  io.axi.r.valid := rValid
  io.axi.r.bits.data := rData
  io.axi.r.bits.resp := AxiResp.OKAY
  when(io.axi.r.fire) {
    rValid := false.B
    rstate := rIdle
  }
}

/** AXI4 master (64-bit data, 40-bit address, 4-bit ID) over [[AuroraMemPort]].
  *
  * Each Aurora request is a 512-bit/64-byte line operation, split into eight
  * 8-byte AXI beats with INCR bursts. One request is outstanding at a time, so
  * same-ID ordering is trivially preserved.
  *
  * Write strobes are honoured. A request whose address is not 64-byte aligned
  * is rotated into up to two line-aligned strobed bursts (the AuroraMemPort
  * convention is that `data`/`strb` byte 0 corresponds to `addr`). Reads must
  * be 64-byte aligned; the bridge reads the containing line (L1I/L1D fills and
  * the rasterizer always align their reads).
  *
  * The write response is returned to AuroraMemPort as a zero-data response,
  * matching the Verilator memory model, which acknowledges stores as well.
  */
class Axi4Master(c: AuroraConfig) extends Module {
  val io = IO(new Bundle {
    val mem = Flipped(new AuroraMemPort(c))
    val axi = new Axi4MasterPort
    val dbgState = Output(UInt(3.W))
    val dbgAwDone = Output(Bool())
    val dbgBeat = Output(UInt(3.W))
  })

  private val lineBytes = c.dataBits / 8
  private val beatBytes = 8
  private val beats = lineBytes / beatBytes
  private val offBits = log2Ceil(lineBytes)

  require(lineBytes == 64, "AXI4 master expects 512-bit Aurora lines")
  require(beats == 8)

  val sIdle :: sAr :: sR :: sWrite :: sB :: sResp :: Nil = Enum(6)
  val state = RegInit(sIdle)

  val idReg = Reg(UInt(4.W))
  val writeReg = Reg(Bool())
  val addrReg = Reg(UInt(c.addrBits.W))

  // Write path: one or two line bursts.
  val lineCount = Reg(UInt(2.W))
  val lineIdx = Reg(UInt(1.W))
  val lineBase = Reg(UInt(c.addrBits.W))
  val lineData = Reg(UInt(c.dataBits.W))
  val lineStrb = Reg(UInt((c.dataBits / 8).W))
  val line1Data = Reg(UInt(c.dataBits.W))
  val line1Strb = Reg(UInt((c.dataBits / 8).W))
  val awDone = RegInit(false.B)
  val beatIdx = RegInit(0.U(3.W))

  // Atomic RMW state: an atomic request performs a line read, patches one
  // 32-bit word (or an aligned 64-bit little-endian word pair), writes the
  // line back with a one- or two-word strobe and returns the old value in the
  // low bits of the response. This is atomic at this bridge only; a true
  // device-scope atomic needs AXI5 atomics or a memory-side RMW (phase 2, see
  // docs/soc.md).
  val atomicReg = RegInit(false.B)
  val atomicOp = Reg(UInt(3.W))
  val atomicSize = Reg(UInt(2.W))
  val atomicData = Reg(UInt(64.W))
  val atomicCmp = Reg(UInt(64.W))
  val atomicSigned = Reg(Bool())
  val atomicWord = Reg(UInt(log2Ceil(lineBytes / 4).W))

  // Read path: reassembled 512-bit line.
  val rBeats = Reg(Vec(beats, UInt(64.W)))
  val respData = Reg(UInt(c.dataBits.W))

  io.dbgState := state
  io.dbgAwDone := awDone
  io.dbgBeat := beatIdx

  io.mem.req.ready := state === sIdle

  // ---------------------------------------------------------------- request
  val req = io.mem.req.bits
  val k = req.addr(offBits - 1, 0)
  val l0Data = (req.data << (k << 3))(c.dataBits - 1, 0)
  val l0Strb = (req.strb << k)(lineBytes - 1, 0)
  val tailBytes = lineBytes.U - k
  val l1Data = (req.data >> (tailBytes << 3))(c.dataBits - 1, 0)
  val l1Strb = (req.strb >> tailBytes)(lineBytes - 1, 0)
  val hasL1 = (k =/= 0.U) && l1Strb.orR
  val lineBase0 = Cat(req.addr(c.addrBits - 1, offBits), 0.U(offBits.W))

  when(io.mem.req.fire) {
    idReg := req.id
    writeReg := req.write
    addrReg := lineBase0
    respData := 0.U
    atomicReg := req.atomic
    atomicOp := req.atomicOp
    atomicSize := req.atomicSize
    atomicData := req.atomicData
    atomicCmp := req.atomicCmp
    atomicSigned := req.atomicSigned
    atomicWord := req.addr(log2Ceil(lineBytes) - 1, 2)
    when(req.write) {
      lineCount := Mux(hasL1, 2.U, 1.U)
      lineIdx := 0.U
      lineBase := lineBase0
      lineData := l0Data
      lineStrb := l0Strb
      line1Data := l1Data
      line1Strb := l1Strb
      awDone := false.B
      beatIdx := 0.U
      state := sWrite
    }.elsewhen(req.atomic) {
      // Read the containing line first; the last-beat handler patches it and
      // enters the write path.
      beatIdx := 0.U
      state := sAr
    }.otherwise {
      state := sAr
    }
  }

  // -------------------------------------------------------------- read path
  io.axi.ar.valid := state === sAr
  io.axi.ar.bits.id := idReg
  io.axi.ar.bits.addr := addrReg
  io.axi.ar.bits.len := (beats - 1).U
  io.axi.ar.bits.size := 3.U
  io.axi.ar.bits.burst := 1.U // INCR
  when(io.axi.ar.fire) {
    beatIdx := 0.U
    state := sR
  }

  io.axi.r.ready := state === sR
  val rNxt = Wire(Vec(beats, UInt(64.W)))
  for (i <- 0 until beats) {
    rNxt(i) := Mux(beatIdx === i.U, io.axi.r.bits.data, rBeats(i))
  }
  when(io.axi.r.fire) {
    for (i <- 0 until beats) { rBeats(i) := rNxt(i) }
    when(io.axi.r.bits.last) {
      val line = Cat(rNxt.reverse)
      when(atomicReg) {
        val lineWords = VecInit(Seq.tabulate(beats * 2)(i =>
          line(32 * i + 31, 32 * i)))
        val oldWord = lineWords(atomicWord)
        val newWord = AtomicALU(atomicOp, oldWord, atomicData(31, 0),
          atomicCmp(31, 0), atomicSigned)
        val hiWordIdx = (atomicWord +& 1.U)(log2Ceil(lineBytes / 4) - 1, 0)
        val old64 = Cat(lineWords(hiWordIdx), oldWord)
        val new64 = AtomicALU64(atomicOp, old64, atomicData, atomicCmp,
          atomicSigned)
        val patched = VecInit(Seq.tabulate(beats * 2)(i =>
          Mux(atomicWord === i.U,
            Mux(atomicSize === 3.U, new64(31, 0), newWord),
            Mux((atomicSize === 3.U) && (hiWordIdx === i.U),
              new64(63, 32), lineWords(i))))).asUInt
        lineCount := 1.U
        lineIdx := 0.U
        lineBase := addrReg
        lineData := patched
        lineStrb := (Mux(atomicSize === 3.U, 0xff.U(64.W), 0xf.U(64.W)) <<
          (atomicWord << 2))(lineBytes - 1, 0)
        awDone := false.B
        beatIdx := 0.U
        respData := Mux(atomicSize === 3.U, old64, oldWord.pad(64))
        state := sWrite
      }.otherwise {
        respData := line
        state := sResp
      }
    }.otherwise {
      beatIdx := beatIdx + 1.U
    }
  }

  // ------------------------------------------------------------- write path
  io.axi.aw.valid := state === sWrite && !awDone
  io.axi.aw.bits.id := idReg
  io.axi.aw.bits.addr := lineBase
  io.axi.aw.bits.len := (beats - 1).U
  io.axi.aw.bits.size := 3.U
  io.axi.aw.bits.burst := 1.U // INCR
  when(io.axi.aw.fire) {
    awDone := true.B
  }

  val wDataBeats = VecInit(Seq.tabulate(beats)(i =>
    lineData(beatBytes * 8 * i + beatBytes * 8 - 1, beatBytes * 8 * i)))
  val wStrbBeats = VecInit(Seq.tabulate(beats)(i =>
    lineStrb(beatBytes * i + beatBytes - 1, beatBytes * i)))

  io.axi.w.valid := state === sWrite && awDone
  io.axi.w.bits.data := wDataBeats(beatIdx)
  io.axi.w.bits.strb := wStrbBeats(beatIdx)
  io.axi.w.bits.last := beatIdx === (beats - 1).U
  when(io.axi.w.fire) {
    when(beatIdx === (beats - 1).U) {
      awDone := false.B
      beatIdx := 0.U
      state := sB
    }.otherwise {
      beatIdx := beatIdx + 1.U
    }
  }

  io.axi.b.ready := state === sB
  when(io.axi.b.fire) {
    when(lineIdx + 1.U < lineCount) {
      lineIdx := lineIdx + 1.U
      lineBase := lineBase + lineBytes.U
      lineData := line1Data
      lineStrb := line1Strb
      state := sWrite
    }.otherwise {
      state := sResp
    }
  }

  // --------------------------------------------------------------- response
  io.mem.resp.valid := state === sResp
  io.mem.resp.bits.data := Mux(writeReg, 0.U, respData)
  io.mem.resp.bits.id := idReg
  io.mem.resp.bits.sectorMask := MemSector.full(c)
  when(io.mem.resp.fire) {
    state := sIdle
  }
}

/** Field-wise wiring helpers.
  *
  * `<>` cannot be used when both ends have the same bundle orientation (for
  * example a top-level slave port and the slave module's port, or a top-level
  * master port and the master module's port), so connect those explicitly.
  */
object AxiPortWiring {
  /** `top` and `slave` are both slave-facing (`Flipped(...)`). */
  def connectLiteSlave(slave: Axi4LitePort, top: Axi4LitePort): Unit = {
    slave.aw.valid := top.aw.valid
    slave.aw.bits := top.aw.bits
    top.aw.ready := slave.aw.ready
    slave.w.valid := top.w.valid
    slave.w.bits := top.w.bits
    top.w.ready := slave.w.ready
    top.b.valid := slave.b.valid
    top.b.bits := slave.b.bits
    slave.b.ready := top.b.ready
    slave.ar.valid := top.ar.valid
    slave.ar.bits := top.ar.bits
    top.ar.ready := slave.ar.ready
    top.r.valid := slave.r.valid
    top.r.bits := slave.r.bits
    slave.r.ready := top.r.ready
  }

  /** `src` and `top` are both master-facing (`new Axi4MasterPort`). */
  def connectMaster(src: Axi4MasterPort, top: Axi4MasterPort): Unit = {
    top.aw.valid := src.aw.valid
    top.aw.bits := src.aw.bits
    src.aw.ready := top.aw.ready
    top.w.valid := src.w.valid
    top.w.bits := src.w.bits
    src.w.ready := top.w.ready
    src.b.valid := top.b.valid
    src.b.bits := top.b.bits
    top.b.ready := src.b.ready
    top.ar.valid := src.ar.valid
    top.ar.bits := src.ar.bits
    src.ar.ready := top.ar.ready
    src.r.valid := top.r.valid
    src.r.bits := top.r.bits
    top.r.ready := src.r.ready
  }
}
