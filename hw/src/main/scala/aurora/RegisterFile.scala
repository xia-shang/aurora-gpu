package aurora

import chisel3._
import chisel3.util._

/** Combinational read-port arbiter for one operand-collection cycle (G3.2/G3.1b).
  *
  * Each vector role names one 5-bit GPR address. Roles marked `banked` (a
  * vector read of a non-R0 register, i.e. not a uniform-file read or constant
  * zero) map to `addr % banks`; a bank supplies one role per cycle. The
  * lowest-numbered pending role in each bank is granted, non-banked roles
  * complete immediately (the uniform file has its own read path and R0 is
  * constant zero), and any additional pending role on a bank is left for a
  * later collection cycle. `conflict` is true when at least one banked role
  * lost arbitration this cycle. This module is shared by [[SIMTCore]] and the
  * standalone `RfCollectorUnit` bench.
  */
class RfBankReadScheduler(val roles: Int, val banks: Int) extends Module {
  require(banks == 1 || banks == 2 || banks == 4 || banks == 8,
    "banks must be 1, 2, 4 or 8")
  require(roles >= 1)
  val bankBits = math.max(1, log2Ceil(banks))
  val io = IO(new Bundle {
    val pending = Input(Vec(roles, Bool()))
    val addr = Input(Vec(roles, UInt(5.W)))
    val banked = Input(Vec(roles, Bool()))
    val grant = Output(Vec(roles, Bool()))
    val conflict = Output(Bool())
    val anyPending = Output(Bool())
    val done = Output(Bool())
  })
  val grant = Wire(Vec(roles, Bool()))
  val remaining = Wire(Vec(roles, Bool()))
  for (r <- 0 until roles) {
    val blocked = if (r == 0) false.B else {
      (0 until r).map { q =>
        io.pending(q) && io.banked(q) &&
          io.addr(q)(bankBits - 1, 0) === io.addr(r)(bankBits - 1, 0)
      }.reduce(_ || _)
    }
    grant(r) := io.pending(r) && (!io.banked(r) || !blocked)
    remaining(r) := io.pending(r) && !grant(r)
  }
  io.grant := grant
  io.anyPending := io.pending.asUInt.orR
  io.done := !remaining.asUInt.orR
  io.conflict := (0 until roles).map(r =>
    io.pending(r) && io.banked(r) && !grant(r)).reduce(_ || _)
}

/** Collector-entry state held inside [[SIMTCore]] (opt-in paths only). */
object RfCollectorState {
  val Free = 0
  val Fetch = 1
  val Collect = 2
  val Ready = 3
  val Exec = 4
}

class RfCollectorEntry(val lanes: Int, val roles: Int, val warpBits: Int)
    extends Bundle {
  val state = UInt(3.W)
  val warp = UInt(warpBits.W)
  val pc = UInt(32.W)
  val inst = UInt(64.W)
  val needed = UInt(roles.W)
  val pending = UInt(roles.W)
  val addr = Vec(roles, UInt(5.W))
  val uni = Vec(roles, Bool())
  val cap = Vec(roles, Vec(lanes, UInt(32.W)))
  val cycles = UInt(8.W)
  val conflicts = UInt(8.W)
}

/** Standalone bounded register-file/operand-collector policy unit.
  *
  * This is the small subsystem bench model of the opt-in mechanism: a 32-word
  * vector file + 16-word uniform file, `entries` collector slots, and one
  * `RfBankReadScheduler` shared with [[SIMTCore]]. An accepted request names
  * up to `roles` source roles (address, uniform-file select and needed mask);
  * the collector grants one vector role per bank per cycle into captured
  * operands and presents a ready entry on `out` until consumed. It is used by
  * `tests/rf/rf_tb.cpp` for directed/random bank-conflict and back-pressure
  * checks; the full-RTL differential exercises the same policy integrated in
  * the SIMT core.
  */
class RfCollectorUnit(val banks: Int, val entries: Int, val roles: Int = 9)
    extends Module {
  require(entries == 1 || entries == 2 || entries == 4,
    "entries must be 1, 2 or 4")
  require(roles >= 1 && roles <= 16)
  val entryBits = log2Ceil(entries)
  val io = IO(new Bundle {
    val wrValid = Input(Bool())
    val wrData = Input(UInt(32.W))
    val wrAddr = Input(UInt(5.W))
    val wrUni = Input(Bool())
    val in = Flipped(Decoupled(new Bundle {
      val warp = UInt(4.W)
      val needed = UInt(roles.W)
      val addr = Vec(roles, UInt(5.W))
      val uni = Vec(roles, Bool())
    }))
    val out = Decoupled(new Bundle {
      val warp = UInt(4.W)
      val values = Vec(roles, UInt(32.W))
    })
    val stats = Output(new Bundle {
      val reads = UInt(32.W)
      val uniformReads = UInt(32.W)
      val conflicts = UInt(32.W)
      val conflictCycles = UInt(32.W)
      val collectCycles = UInt(32.W)
      val entered = UInt(32.W)
      val issued = UInt(32.W)
      val discards = UInt(32.W)
      val stalls = UInt(32.W)
      val lastInfo = UInt(32.W)
    })
  })

  val regs = RegInit(VecInit(Seq.fill(32)(0.U(32.W))))
  val uregs = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  when(io.wrValid) {
    when(io.wrUni) { uregs(io.wrAddr(3, 0)) := io.wrData }
      .otherwise { when(io.wrAddr =/= 0.U) { regs(io.wrAddr) := io.wrData } }
  }

  val valid = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val ready = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val warp = RegInit(VecInit(Seq.fill(entries)(0.U(4.W))))
  val pending = RegInit(VecInit(Seq.fill(entries)(0.U(roles.W))))
  val addr = RegInit(VecInit(Seq.fill(entries)(VecInit(Seq.fill(roles)(0.U(5.W))))))
  val uni = RegInit(VecInit(Seq.fill(entries)(VecInit(Seq.fill(roles)(false.B)))))
  val cap = RegInit(VecInit(Seq.fill(entries)(
    VecInit(Seq.fill(roles)(0.U(32.W))))))

  val freeVec = VecInit((0 until entries).map(e => !valid(e)))
  val freeAny = freeVec.asUInt.orR
  val freeIdx = PriorityEncoder(freeVec).pad(entryBits)
  io.in.ready := freeAny

  val readyVec = VecInit((0 until entries).map(e => valid(e) && ready(e)))
  val outAny = readyVec.asUInt.orR
  val outIdx = PriorityEncoder(readyVec).pad(entryBits)
  io.out.valid := outAny
  io.out.bits.warp := warp(outIdx)
  for (r <- 0 until roles) { io.out.bits.values(r) := cap(outIdx)(r) }

  // Input acceptance.
  when(io.in.fire) {
    valid(freeIdx) := true.B
    ready(freeIdx) := false.B
    warp(freeIdx) := io.in.bits.warp
    pending(freeIdx) := io.in.bits.needed
    addr(freeIdx) := io.in.bits.addr
    uni(freeIdx) := io.in.bits.uni
    for (r <- 0 until roles) { cap(freeIdx)(r) := 0.U }
  }

  // Service the lowest-index entry that still has uncollected roles.
  val serviceVec = VecInit((0 until entries).map(e =>
    valid(e) && !ready(e) && pending(e) =/= 0.U))
  val serviceAny = serviceVec.asUInt.orR
  val serviceIdx = PriorityEncoder(serviceVec).pad(entryBits)
  val sched = Module(new RfBankReadScheduler(roles, banks))
  val servicePending = Wire(Vec(roles, Bool()))
  val serviceAddr = Wire(Vec(roles, UInt(5.W)))
  val serviceUni = Wire(Vec(roles, Bool()))
  val serviceBanked = Wire(Vec(roles, Bool()))
  for (r <- 0 until roles) {
    servicePending(r) := serviceAny && pending(serviceIdx)(r)
    serviceAddr(r) := addr(serviceIdx)(r)
    serviceUni(r) := uni(serviceIdx)(r)
    serviceBanked(r) := servicePending(r) && !serviceUni(r) &&
      serviceAddr(r) =/= 0.U
  }
  sched.io.pending := servicePending
  sched.io.addr := serviceAddr
  sched.io.banked := serviceBanked

  val grantVec = sched.io.grant
  when(serviceAny) {
    for (r <- 0 until roles) {
      when(grantVec(r)) {
        val value = Mux(serviceUni(r), uregs(serviceAddr(r)(3, 0)),
          Mux(serviceAddr(r) === 0.U, 0.U(32.W), regs(serviceAddr(r))))
        for (e <- 0 until entries) {
          when(serviceIdx === e.U) { cap(e)(r) := value }
        }
      }
    }
    val nextPending = Wire(Vec(roles, Bool()))
    for (r <- 0 until roles) { nextPending(r) := servicePending(r) && !grantVec(r) }
    val nextAny = nextPending.asUInt.orR
    for (e <- 0 until entries) {
      when(serviceIdx === e.U) {
        pending(e) := nextPending.asUInt
        when(!nextAny) { ready(e) := true.B }
      }
    }
  }

  // Output consumption.
  when(io.out.fire) {
    valid(outIdx) := false.B
    ready(outIdx) := false.B
    pending(outIdx) := 0.U
  }

  val stReads = RegInit(0.U(32.W))
  val stUniform = RegInit(0.U(32.W))
  val stConflicts = RegInit(0.U(32.W))
  val stConflictCycles = RegInit(0.U(32.W))
  val stCollectCycles = RegInit(0.U(32.W))
  val stEntered = RegInit(0.U(32.W))
  val stIssued = RegInit(0.U(32.W))
  val stDiscards = RegInit(0.U(32.W))
  val stStalls = RegInit(0.U(32.W))
  val stLastInfo = RegInit(0.U(32.W))

  when(serviceAny) {
    stCollectCycles := stCollectCycles + 1.U
    val gBanked = PopCount(VecInit((0 until roles).map(r =>
      grantVec(r) && serviceBanked(r)))).pad(32)
    val gUniform = PopCount(VecInit((0 until roles).map(r =>
      grantVec(r) && servicePending(r) && !serviceBanked(r)))).pad(32)
    stReads := stReads + gBanked
    stUniform := stUniform + gUniform
    when(sched.io.conflict) {
      stConflictCycles := stConflictCycles + 1.U
      val lost = (0 until roles).map(r =>
        Mux(servicePending(r) && serviceBanked(r) && !grantVec(r), 1.U, 0.U))
        .reduce((a, b) => a +& b)
      stConflicts := stConflicts + lost
    }
  }
  when(io.in.fire) { stEntered := stEntered + 1.U }
  when(io.out.fire) {
    stIssued := stIssued + 1.U
    stLastInfo := Cat(0.U(7.W), io.out.bits.warp, 0.U(8.W), 0.U(4.W),
      0.U(4.W), 1.U)
  }
  when(io.in.valid && !io.in.ready) { stStalls := stStalls + 1.U }
  when(io.in.fire && freeAny && !io.in.ready) { stDiscards := stDiscards + 1.U }

  io.stats.reads := stReads
  io.stats.uniformReads := stUniform
  io.stats.conflicts := stConflicts
  io.stats.conflictCycles := stConflictCycles
  io.stats.collectCycles := stCollectCycles
  io.stats.entered := stEntered
  io.stats.issued := stIssued
  io.stats.discards := stDiscards
  io.stats.stalls := stStalls
  io.stats.lastInfo := stLastInfo
}
