package aurora

import chisel3._
import chisel3.util._

/** A3.2 opt-in scalar/uniform datapath and bounded export-bus slice.
  *
  * This file owns the scalar datapath description: one 32-bit scalar ALU that
  * executes a uniform instruction once per warp (not once per lane), a small
  * per-CU export request bundle, and the top-level ordered export bus. The
  * architectural uniform register storage remains the per-warp 16-word
  * uniform file in [[SIMTCore]]; this unit is the single-lane consumer and
  * writer of it. The default profile does not elaborate any of this state.
  */

/** One scalar/uniform word exported by a CU. The export bus adds the CU id
  * and a monotonic sequence number to form a 2-word ring record. */
class ScalarExportReq extends Bundle {
  val value = UInt(32.W)
  val tag = UInt(16.W)
  val warp = UInt(4.W)
}

/** Per-CU scalar/uniform datapath evidence (zero in the default profile). */
class ScalarCuCounters extends Bundle {
  val insts = UInt(32.W)
  val reads = UInt(32.W)
  val exports = UInt(32.W)
  val exportStalls = UInt(32.W)
  val rejects = UInt(32.W)
  val lastInfo = UInt(32.W)
}

/** Top-level export-bus statistics/ring readback. */
class ScalarExportStats extends Bundle {
  val accepted = UInt(32.W)
  val popped = UInt(32.W)
  val stalls = UInt(32.W)
  val rejects = UInt(32.W)
  val occupancy = UInt(8.W)
  val head = UInt(4.W)
  val tail = UInt(4.W)
  val full = Bool()
  val empty = Bool()
  val selMeta = UInt(32.W)
  val selValue = UInt(32.W)
  val lastMeta = UInt(32.W)
  val lastValue = UInt(32.W)
}

/** Single scalar lane datapath.
  *
  * `op` is the class-4 MISC opcode 23..30: UADD/USUB/UAND/UOR/UXOR/USHL/
  * USHR/USAR. All operations are 32-bit; shifts use the low five bits of `b`.
  * Reserved opcodes produce zero and are rejected by the core before use.
  */
class ScalarUniformUnit extends Module {
  val io = IO(new Bundle {
    val op = Input(UInt(5.W))
    val a = Input(UInt(32.W))
    val b = Input(UInt(32.W))
    val y = Output(UInt(32.W))
  })
  val shift = io.b(4, 0)
  val y = WireDefault(0.U(32.W))
  switch(io.op) {
    is(23.U) { y := (io.a +& io.b)(31, 0) }
    is(24.U) { y := (io.a -& io.b)(31, 0) }
    is(25.U) { y := io.a & io.b }
    is(26.U) { y := io.a | io.b }
    is(27.U) { y := io.a ^ io.b }
    is(28.U) { y := io.a << shift }
    is(29.U) { y := io.a >> shift }
    is(30.U) { y := (io.a.asSInt >> shift).asUInt }
  }
  io.y := y
}


/** A3.4c uniform-operation request from one scheduler slice to the dedicated
  * scalar/uniform scheduler. `op` uses 0 = MOV/immediate, 23..30 = the
  * bounded uniform ALU ops, 31 = export (UEXP). `a`/`b` are the already-read
  * uniform source values (or the immediate for MOV); writes are committed by
  * the issuing slice when the response returns. */
class UniformOpReq extends Bundle {
  val op = UInt(5.W)
  val a = UInt(32.W)
  val b = UInt(32.W)
  val rd = UInt(7.W)
  val warp = UInt(4.W)
  val reads = UInt(2.W)
  val isExport = Bool()
  val tag = UInt(16.W)
}

/** Response from the dedicated scalar/uniform scheduler to one slice. */
class UniformOpResp extends Bundle {
  val result = UInt(32.W)
  val fault = Bool()
  val faultCode = UInt(8.W)
  val exported = Bool()
}

/** Per-requester and aggregate evidence for the dedicated uniform scheduler. */
class UniformSchedStats extends Bundle {
  val insts = UInt(32.W)
  val reads = UInt(32.W)
  val exports = UInt(32.W)
  val exportStalls = UInt(32.W)
  val rejects = UInt(32.W)
  val conflicts = UInt(32.W)
  val lastInfo = UInt(32.W)
  val eligible = Vec(4, UInt(32.W))
  val grants = Vec(4, UInt(32.W))
  val issues = Vec(4, UInt(32.W))
  val stalls = Vec(4, UInt(32.W))
}

/** Dedicated A3.4c scalar/uniform scheduler and export arbiter.
  *
  * One shared scalar ALU port serves up to four scheduler slices. Each slice
  * may have one uniform instruction outstanding; it presents the pre-read
  * uniform operands and receives a registered result/fault response. Requests
  * are picked round-robin or greedy-then-oldest (`c.gto`) across eligible
  * requesters. Export requests (`op=31`) use the existing ordered
  * [[ScalarExportBus]] handshake and hold the scheduler port until accepted;
  * a disabled bus returns fault code 8 and a malformed request faults code 1.
  * The scalar/uniform register storage remains per-warp in [[SIMTCore]] (up
  * to `c.uregs` = 64/128 entries) so every non-uniform read has a single-cycle
  * local view; this scheduler owns the dedicated issue port, conflict rules
  * and evidence. Default builds do not elaborate this module.
  */
class UniformScheduler(c: AuroraConfig) extends Module {
  val N = c.schedulers
  require(N >= 1 && N <= 4, "UniformScheduler supports 1..4 requester slices")
  require(c.uniformScheduler, "UniformScheduler requires uniformScheduler=true")
  val nBits = math.max(1, log2Ceil(N))
  val io = IO(new Bundle {
    val req = Vec(N, Flipped(Decoupled(new UniformOpReq)))
    val resp = Vec(N, Decoupled(new UniformOpResp))
    val exportReq = Decoupled(new ScalarExportReq)
    val exportEnable = Input(Bool())
    val clear = Input(Bool())
    val stats = Output(new UniformSchedStats)
  })

  val busy = RegInit(VecInit(Seq.fill(N)(false.B)))
  val pending = RegInit(false.B)
  val pendReq = RegInit(0.U(nBits.W))
  val pendBits = RegInit(0.U.asTypeOf(new UniformOpReq))
  val pendFault = RegInit(false.B)
  val pendFaultCode = RegInit(0.U(8.W))

  val eligibleVec = Wire(Vec(N, Bool()))
  for (i <- 0 until N) { eligibleVec(i) := io.req(i).valid && !busy(i) }
  val anyEligible = eligibleVec.asUInt.orR
  val rrp = RegInit(0.U(nBits.W))
  val ages = RegInit(VecInit(Seq.fill(N)(0.U(8.W))))
  val rrSel = if (N == 1) 0.U(nBits.W) else {
    val rot = VecInit((0 until N).map { off =>
      val idx = (rrp + off.U)(nBits - 1, 0)
      eligibleVec(idx)
    })
    (rrp + PriorityEncoder(rot).pad(nBits))(nBits - 1, 0)
  }
  val maxAge = eligibleVec.zipWithIndex.map { case (e, i) =>
    Mux(e, ages(i), 0.U(8.W))
  }.reduce((a, b) => Mux(a > b, a, b))
  val oldest = VecInit(eligibleVec.zipWithIndex.map { case (e, i) =>
    e && ages(i) === maxAge
  })
  val gtoSel = if (N == 1) 0.U(nBits.W) else PriorityEncoder(oldest).pad(nBits)
  val sel = Mux(c.gto.B, gtoSel, rrSel)
  val canAccept = !pending && anyEligible
  for (i <- 0 until N) {
    io.req(i).ready := canAccept && sel === i.U
  }
  val accept = canAccept && io.req(sel).valid

  val reqBad = pendBits.op =/= 0.U && pendBits.op =/= 22.U &&
    !(pendBits.op >= 23.U && pendBits.op <= 31.U) ||
    pendBits.rd >= c.uregs.U ||
    (pendBits.isExport && (pendBits.op =/= 31.U || pendBits.rd =/= 0.U)) ||
    (!pendBits.isExport && pendBits.op === 31.U)

  val su = Module(new ScalarUniformUnit)
  su.io.op := pendBits.op
  su.io.a := pendBits.a
  su.io.b := pendBits.b
  val result = Mux(pendBits.op === 0.U || pendBits.op === 22.U,
    pendBits.a, su.io.y)

  val exportFire = io.exportReq.fire
  val exportEnabled = io.exportEnable
  val isExportPend = pending && pendBits.isExport
  val normalPend = pending && !pendBits.isExport
  val pendRespReady = io.resp(pendReq).ready
  val exportValid = isExportPend && exportEnabled && !pendFault && !reqBad &&
    pendRespReady
  val exportReady = exportValid && exportFire
  val exportDisabled = isExportPend && !exportEnabled
  val respValid = normalPend ||
    (isExportPend && (exportReady || exportDisabled || pendFault || reqBad))
  val respFault = pendFault || reqBad || (isExportPend && !exportEnabled)
  val respFaultCode = Mux(pendFault, pendFaultCode,
    Mux(reqBad, 1.U(8.W), Mux(isExportPend && !exportEnabled, 8.U(8.W), 0.U)))
  for (i <- 0 until N) {
    io.resp(i).valid := respValid && pendReq === i.U
    io.resp(i).bits.result := Mux(respFault, 0.U, result)
    io.resp(i).bits.fault := respFault
    io.resp(i).bits.faultCode := respFaultCode
    io.resp(i).bits.exported := isExportPend && exportReady && !respFault
  }
  val respFire = respValid && io.resp(pendReq).ready

  io.exportReq.valid := exportValid
  io.exportReq.bits.value := pendBits.a
  io.exportReq.bits.tag := pendBits.tag
  io.exportReq.bits.warp := pendBits.warp

  when(accept) {
    pending := true.B
    pendReq := sel
    pendBits := io.req(sel).bits
    busy(sel) := true.B
    val badNow = io.req(sel).bits.op =/= 0.U &&
      io.req(sel).bits.op =/= 22.U &&
      !(io.req(sel).bits.op >= 23.U && io.req(sel).bits.op <= 31.U) ||
      io.req(sel).bits.rd >= c.uregs.U ||
      (io.req(sel).bits.isExport &&
        (io.req(sel).bits.op =/= 31.U || io.req(sel).bits.rd =/= 0.U)) ||
      (!io.req(sel).bits.isExport && io.req(sel).bits.op === 31.U)
    pendFault := badNow
    pendFaultCode := Mux(badNow, 1.U(8.W), 0.U)
  }.otherwise {
    when(respFire) {
      pending := false.B
      busy(pendReq) := false.B
    }
  }

  // Round-robin/GTO pointers and per-requester fairness ages.
  when(accept) {
    rrp := (if (N == 1) 0.U else Mux(sel === (N - 1).U, 0.U, sel + 1.U))
  }
  when(!pending) {
    for (i <- 0 until N) {
      when(eligibleVec(i)) {
        when(accept && sel === i.U) { ages(i) := 0.U }
          .elsewhen(ages(i) =/= 255.U) { ages(i) := ages(i) + 1.U }
      }
    }
  }

  // Evidence counters.
  val stInsts = RegInit(0.U(32.W))
  val stReads = RegInit(0.U(32.W))
  val stExports = RegInit(0.U(32.W))
  val stStalls = RegInit(0.U(32.W))
  val stRejects = RegInit(0.U(32.W))
  val stConflicts = RegInit(0.U(32.W))
  val stLast = RegInit(0.U(32.W))
  val stElig = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val stGrants = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val stIssues = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val stStall = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  when(io.clear) {
    stInsts := 0.U; stReads := 0.U; stExports := 0.U; stStalls := 0.U
    stRejects := 0.U; stConflicts := 0.U; stLast := 0.U
    for (i <- 0 until 4) {
      stElig(i) := 0.U; stGrants(i) := 0.U; stIssues(i) := 0.U
      stStall(i) := 0.U
    }
  }.otherwise {
    for (i <- 0 until N) {
      when(eligibleVec(i)) {
        stElig(i) := stElig(i) + 1.U
        when(accept && sel === i.U) { stGrants(i) := stGrants(i) + 1.U }
          .otherwise { stStall(i) := stStall(i) + 1.U }
      }
      when(io.req(i).valid && busy(i)) {
        stConflicts := stConflicts + 1.U
      }
    }
    when(respFire) {
      when(pendReq < N.U) {
        val pidx = pendReq.pad(2)
        stIssues(pidx) := stIssues(pidx) + 1.U
      }
      when(respFault) {
        stRejects := stRejects + 1.U
        stLast := Cat(1.U(1.W), pendBits.warp, 2.U(2.W), pendBits.op,
          pendBits.rd(3, 0), pendBits.tag)
      }.elsewhen(isExportPend) {
        stExports := stExports + 1.U
        stLast := Cat(1.U(1.W), pendBits.warp, 1.U(2.W), 31.U(5.W),
          pendBits.rd(3, 0), pendBits.tag)
      }.otherwise {
        stInsts := stInsts + 1.U
        stReads := stReads + pendBits.reads.pad(32)
        stLast := Cat(1.U(1.W), pendBits.warp, 0.U(2.W), pendBits.op,
          pendBits.rd(3, 0), result(15, 0))
      }
    }
    when(isExportPend && exportEnabled && !pendFault && !reqBad &&
      !io.exportReq.ready) {
      stStalls := stStalls + 1.U
    }
  }
  io.stats.insts := stInsts
  io.stats.reads := stReads
  io.stats.exports := stExports
  io.stats.exportStalls := stStalls
  io.stats.rejects := stRejects
  io.stats.conflicts := stConflicts
  io.stats.lastInfo := stLast
  for (i <- 0 until 4) {
    io.stats.eligible(i) := stElig(i)
    io.stats.grants(i) := stGrants(i)
    io.stats.issues(i) := stIssues(i)
    io.stats.stalls(i) := stStall(i)
  }
}

/** Bounded top-level ordered scalar export bus.
  *
  * Up to `c.numCU` CUs present one-word scalar export requests; the bus
  * round-robins accepted requests into a 16-entry two-word record ring
  * (metadata: `{seq[7:0], cu[3:0], warp[3:0], tag[15:0]}`, value: exported
  * word). Host-side selection/pop/clear come through the validated host window
  * in [[AuroraTop]]; an enabled bus only accepts mode 0 (scalar/uniform).
  * Unsupported mode/disabled requests are rejected (never silently accepted)
  * and the ring applies back-pressure to the owning CU until the host pops or
  * clears entries.
  */
class ScalarExportBus(c: AuroraConfig) extends Module {
  val Depth = 16
  val io = IO(new Bundle {
    val req = Vec(c.numCU, Flipped(Decoupled(new ScalarExportReq)))
    val enable = Input(Bool())
    val mode = Input(UInt(2.W))
    val clear = Input(Bool())
    val pop = Input(Bool())
    val sel = Input(UInt(4.W))
    val stats = Output(new ScalarExportStats)
  })

  val metaMem = RegInit(VecInit(Seq.fill(Depth)(0.U(32.W))))
  val valueMem = RegInit(VecInit(Seq.fill(Depth)(0.U(32.W))))
  val head = RegInit(0.U(4.W))
  val tail = RegInit(0.U(4.W))
  val count = RegInit(0.U(5.W))
  val seq = RegInit(0.U(8.W))
  val accepted = RegInit(0.U(32.W))
  val popped = RegInit(0.U(32.W))
  val stalls = RegInit(0.U(32.W))
  val rejects = RegInit(0.U(32.W))
  val lastMeta = RegInit(0.U(32.W))
  val lastValue = RegInit(0.U(32.W))

  val full = count === Depth.U
  val empty = count === 0.U
  val modeOk = io.enable && io.mode === 0.U
  val validVec = VecInit(io.req.map(_.valid))
  val anyValid = validVec.asUInt.orR
  val canAccept = modeOk && !full

  val idxBits = math.max(1, log2Ceil(c.numCU))
  val rr = RegInit(0.U(idxBits.W))
  val selIdx = WireDefault(0.U(idxBits.W))
  if (c.numCU == 1) {
    selIdx := 0.U
  } else {
    val n = c.numCU
    val bits = log2Ceil(n)
    val rotReq = VecInit(Seq.tabulate(n) { i =>
      val idx = ((rr +& i.U) % n.U)(bits - 1, 0)
      validVec(idx)
    })
    val off = PriorityEncoder(rotReq.asUInt)
    selIdx := ((rr +& off) % n.U)(bits - 1, 0)
  }

  for (i <- 0 until c.numCU) {
    io.req(i).ready := canAccept && (selIdx === i.U)
  }
  val selReq = if (c.numCU == 1) io.req(0) else io.req(selIdx)
  val selValid = selReq.valid
  val doPush = canAccept && selValid

  val doPop = io.pop && !empty
  val stallCount = (0 until c.numCU).map { i =>
    Mux(io.req(i).valid && !io.req(i).ready, 1.U(32.W), 0.U(32.W))
  }.reduce((a, b) => (a + b)(31, 0))
  val stallCycles = Mux(modeOk, stallCount, 0.U(32.W))
  val rejectCycle = anyValid && !modeOk

  when(io.clear) {
    head := 0.U
    tail := 0.U
    count := 0.U
    seq := 0.U
    accepted := 0.U
    popped := 0.U
    stalls := 0.U
    rejects := 0.U
    lastMeta := 0.U
    lastValue := 0.U
    for (i <- 0 until Depth) {
      metaMem(i) := 0.U
      valueMem(i) := 0.U
    }
  }.otherwise {
    stalls := stalls + stallCycles
    when(rejectCycle) { rejects := rejects + 1.U }
    when(doPush) {
      metaMem(tail) := Cat(seq, selIdx.pad(4), selReq.bits.warp,
        selReq.bits.tag)
      valueMem(tail) := selReq.bits.value
      lastMeta := Cat(seq, selIdx.pad(4), selReq.bits.warp, selReq.bits.tag)
      lastValue := selReq.bits.value
      tail := tail + 1.U
      seq := seq + 1.U
      accepted := accepted + 1.U
      if (c.numCU == 1) {
        rr := 0.U
      } else {
        rr := Mux(selIdx === (c.numCU - 1).U, 0.U, selIdx + 1.U)
      }
    }
    when(doPop) {
      head := head + 1.U
      popped := popped + 1.U
    }
    when(doPush && !doPop) { count := count + 1.U }
    .elsewhen(!doPush && doPop) { count := count - 1.U }
  }

  io.stats.accepted := accepted
  io.stats.popped := popped
  io.stats.stalls := stalls
  io.stats.rejects := rejects
  io.stats.occupancy := count.pad(8)
  io.stats.head := head
  io.stats.tail := tail
  io.stats.full := full
  io.stats.empty := empty
  io.stats.selMeta := metaMem(io.sel)
  io.stats.selValue := valueMem(io.sel)
  io.stats.lastMeta := lastMeta
  io.stats.lastValue := lastValue
}
