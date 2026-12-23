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
class RfBankReadScheduler(val roles: Int, val banks: Int,
                          val addrBits: Int = 5) extends Module {
  require(banks == 1 || banks == 2 || banks == 4 || banks == 8,
    "banks must be 1, 2, 4 or 8")
  require(roles >= 1)
  require(addrBits >= 1)
  val bankBits = math.max(1, log2Ceil(banks))
  val io = IO(new Bundle {
    val pending = Input(Vec(roles, Bool()))
    val addr = Input(Vec(roles, UInt(addrBits.W)))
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

class RfCollectorEntry(val lanes: Int, val roles: Int, val warpBits: Int,
                       val addrBits: Int = 5) extends Bundle {
  val state = UInt(3.W)
  val warp = UInt(warpBits.W)
  val pc = UInt(32.W)
  val inst = UInt(64.W)
  /** High half of an A3.4b v2-L 128-bit instruction (zero for 64-bit ops). */
  val instHi = UInt(64.W)
  val needed = UInt(roles.W)
  val pending = UInt(roles.W)
  val addr = Vec(roles, UInt(addrBits.W))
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
class RfCollectorUnit(val banks: Int, val entries: Int, val roles: Int = 9,
                      val lanes: Int = 32, val gprs: Int = 32)
    extends Module {
  require(entries == 1 || entries == 2 || entries == 4,
    "entries must be 1, 2 or 4")
  require(roles >= 1 && roles <= 16)
  require(gprs == 32 || gprs == 64 || gprs == 128,
    "RfCollectorUnit gprs must be 32, 64 or 128")
  require(lanes == 32 || lanes == 64, "RfCollectorUnit lanes must be 32 or 64")
  require(gprs == 32 || banks > 1,
    "64/128-GPR RfCollectorUnit requires banked RF")
  val gprBits = math.max(1, log2Ceil(gprs))
  val entryBits = log2Ceil(entries)
  val io = IO(new Bundle {
    val wrValid = Input(Bool())
    val wrData = Input(UInt(32.W))
    val wrAddr = Input(UInt(gprBits.W))
    val wrUni = Input(Bool())
    val in = Flipped(Decoupled(new Bundle {
      val warp = UInt(4.W)
      val needed = UInt(roles.W)
      val addr = Vec(roles, UInt(gprBits.W))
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

  val regs = RegInit(VecInit(Seq.fill(gprs)(0.U(32.W))))
  val uregs = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  when(io.wrValid) {
    when(io.wrUni) { uregs(io.wrAddr(3, 0)) := io.wrData }
      .otherwise { when(io.wrAddr =/= 0.U) { regs(io.wrAddr) := io.wrData } }
  }

  val valid = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val ready = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val warp = RegInit(VecInit(Seq.fill(entries)(0.U(4.W))))
  val pending = RegInit(VecInit(Seq.fill(entries)(0.U(roles.W))))
  val addr = RegInit(VecInit(Seq.fill(entries)(
    VecInit(Seq.fill(roles)(0.U(gprBits.W))))))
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
  val sched = Module(new RfBankReadScheduler(roles, banks, gprBits))
  val servicePending = Wire(Vec(roles, Bool()))
  val serviceAddr = Wire(Vec(roles, UInt(gprBits.W)))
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


/** Decoded view of the bounded A3.4b AISA v2-L 128-bit instruction form.
  *
  * Only the marker/field layout is decoded here; the core validates the
  * supported scalar/vector subset and reserved fields. The two halves are
  * little-endian (`lo` at the instruction PC, `hi` at PC+8). Vector operands
  * use the base GPR index `4n` (V0..V15 alias R4n..R4n+3).
  */
class RfLongInst extends Bundle {
  val cls = UInt(4.W)
  val op = UInt(6.W)
  val rd = UInt(8.W)
  val ra = UInt(8.W)
  val rb = UInt(8.W)
  val rc = UInt(8.W)
  val typ = UInt(8.W)
  val imm32 = UInt(32.W)
  val predEn = Bool()
  val predInv = Bool()
  val pred = UInt(3.W)
  val scope = UInt(3.W)
  val round = UInt(3.W)
  val cacheop = UInt(3.W)
  val flags = UInt(2.W)
  val absneg = UInt(4.W)
  val aux = UInt(4.W)
  val reservedLo = UInt(4.W)
  val reservedHi = UInt(8.W)

  def decode(lo: UInt, hi: UInt): Unit = {
    cls := lo(53, 50)
    op := lo(49, 44)
    rd := lo(43, 36)
    ra := lo(35, 28)
    rb := lo(27, 20)
    rc := lo(19, 12)
    typ := lo(11, 4)
    reservedLo := lo(3, 0)
    imm32 := hi(63, 32)
    predEn := hi(31)
    predInv := hi(30)
    pred := hi(29, 27)
    scope := hi(26, 24)
    round := hi(23, 21)
    cacheop := hi(20, 18)
    flags := hi(17, 16)
    absneg := hi(15, 12)
    aux := hi(11, 8)
    reservedHi := hi(7, 0)
  }
}

object RfLongInst {
  val CLS_ALU = 0
  val CLS_MEM = 2
  val CLS_UNIFORM = 7
  val CLS_VECTOR = 9
  val ALU_ADD = 0
  val ALU_SUB = 1
  val ALU_MUL = 2
  val ALU_MOV_IMM = 3
  val VEC_MOV = 0
  val VEC_ADD = 1
  val VEC_SUB = 2
  val VEC_AND = 3
  val VEC_OR = 4
  val VEC_XOR = 5
  /** v2-L uniform-class opcodes (UR0..UR_{c.uregs-1}). */
  val UNI_MOV = 0
  val UNI_ADD = 1
  val UNI_SUB = 2
  val UNI_AND = 3
  val UNI_OR = 4
  val UNI_XOR = 5
  val UNI_SHL = 6
  val UNI_SHR = 7
  val UNI_SAR = 8
  val UNI_COPY = 9
  /** v2-L 128-bit memory ops and scoped order flags. */
  val MEM_VLD = 0
  val MEM_VST = 1
  val MEM_ORDER_RELAXED = 0
  val MEM_ORDER_ACQ = 1
  val MEM_ORDER_REL = 2
  /** True when a 64-bit fetch word carries the v2-L escape + 0x3f marker. */
  def isLongWord(word: UInt): Bool =
    word(63, 60) === 7.U && word(59, 54) === "h3f".U
}

/** Optional A3.4b per-CU evidence for the extended RF/wave64 profile. Only
  * elaborated when `AuroraConfig.rfExtended` is true; summed by the top
  * optional debug port and emitted in `aurora.perf.v1` without a new MMIO
  * window. */
class RfWaveCuCounters extends Bundle {
  val longInsts = UInt(32.W)
  val longAlu = UInt(32.W)
  val longVec = UInt(32.W)
  val highReads = UInt(32.W)
  val highWrites = UInt(32.W)
  val vecGroups = UInt(32.W)
  val vecWbCycles = UInt(32.W)
  val rejects = UInt(32.W)
}

/** Standalone bounded 64-GPR x 64-lane wave64 RF/collector policy unit
  * (A3.4b). It shares [[RfBankReadScheduler]] with [[SIMTCore]] and extends the
  * G3.2 policy bench with 64 physical registers per lane, 64 physical lanes,
  * 6-bit role indices addressed modulo `banks`, per-lane captured role values,
  * deterministic same-bank conflict/replay and high-register read/write
  * counters. Used by `tests/rf/rf_wave_tb.cpp` for independent reference
  * differential checks; the full-RTL differential exercises the integrated
  * core.
  */
class RfWaveCollectorUnit(val banks: Int, val entries: Int,
                          val roles: Int = 9, val gprs: Int = 64,
                          val lanes: Int = 64) extends Module {
  require(banks == 1 || banks == 2 || banks == 4 || banks == 8,
    "banks must be 1, 2, 4 or 8")
  require(entries == 1 || entries == 2 || entries == 4,
    "entries must be 1, 2 or 4")
  require(roles >= 1 && roles <= 16)
  require(gprs == 64 || gprs == 128,
    "RfWaveCollectorUnit models 64 or 128 GPRs/lane")
  require(lanes == 64, "RfWaveCollectorUnit models 64 lanes/wave")
  val gprBits = log2Ceil(gprs)
  val laneBits = log2Ceil(lanes)
  val entryBits = log2Ceil(entries)
  val io = IO(new Bundle {
    val wrValid = Input(Bool())
    val wrLane = Input(UInt(laneBits.W))
    val wrData = Input(UInt(32.W))
    val wrAddr = Input(UInt(gprBits.W))
    val wrUni = Input(Bool())
    val in = Flipped(Decoupled(new Bundle {
      val warp = UInt(4.W)
      val lane = UInt(laneBits.W)
      val needed = UInt(roles.W)
      val addr = Vec(roles, UInt(gprBits.W))
      val uni = Vec(roles, Bool())
    }))
    val out = Decoupled(new Bundle {
      val warp = UInt(4.W)
      val lane = UInt(laneBits.W)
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
      val stalls = UInt(32.W)
      val highReads = UInt(32.W)
      val highWrites = UInt(32.W)
      val lastInfo = UInt(32.W)
    })
  })

  val regs = RegInit(VecInit(Seq.fill(gprs)(
    VecInit(Seq.fill(lanes)(0.U(32.W))))))
  val uregs = RegInit(VecInit(Seq.fill(16)(0.U(32.W))))
  val stHighWrites = RegInit(0.U(32.W))
  when(io.wrValid) {
    when(io.wrUni) { uregs(io.wrAddr(3, 0)) := io.wrData }
      .otherwise {
        when(io.wrAddr =/= 0.U) {
          regs(io.wrAddr)(io.wrLane) := io.wrData
          when(io.wrAddr >= 32.U) { stHighWrites := stHighWrites + 1.U }
        }
      }
  }

  val valid = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val ready = RegInit(VecInit(Seq.fill(entries)(false.B)))
  val warp = RegInit(VecInit(Seq.fill(entries)(0.U(4.W))))
  val lane = RegInit(VecInit(Seq.fill(entries)(0.U(laneBits.W))))
  val pending = RegInit(VecInit(Seq.fill(entries)(0.U(roles.W))))
  val addr = RegInit(VecInit(Seq.fill(entries)(
    VecInit(Seq.fill(roles)(0.U(gprBits.W))))))
  val uni = RegInit(VecInit(Seq.fill(entries)(
    VecInit(Seq.fill(roles)(false.B)))))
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
  io.out.bits.lane := lane(outIdx)
  for (r <- 0 until roles) { io.out.bits.values(r) := cap(outIdx)(r) }

  when(io.in.fire) {
    valid(freeIdx) := true.B
    ready(freeIdx) := false.B
    warp(freeIdx) := io.in.bits.warp
    lane(freeIdx) := io.in.bits.lane
    pending(freeIdx) := io.in.bits.needed
    addr(freeIdx) := io.in.bits.addr
    uni(freeIdx) := io.in.bits.uni
    for (r <- 0 until roles) { cap(freeIdx)(r) := 0.U }
  }

  val serviceVec = VecInit((0 until entries).map(e =>
    valid(e) && !ready(e) && pending(e) =/= 0.U))
  val serviceAny = serviceVec.asUInt.orR
  val serviceIdx = PriorityEncoder(serviceVec).pad(entryBits)
  val sched = Module(new RfBankReadScheduler(roles, banks, gprBits))
  val servicePending = Wire(Vec(roles, Bool()))
  val serviceAddr = Wire(Vec(roles, UInt(gprBits.W)))
  val serviceUni = Wire(Vec(roles, Bool()))
  val serviceBanked = Wire(Vec(roles, Bool()))
  val svcLane = Wire(UInt(laneBits.W))
  svcLane := lane(serviceIdx)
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

  val stReads = RegInit(0.U(32.W))
  val stUniform = RegInit(0.U(32.W))
  val stConflicts = RegInit(0.U(32.W))
  val stConflictCycles = RegInit(0.U(32.W))
  val stCollectCycles = RegInit(0.U(32.W))
  val stEntered = RegInit(0.U(32.W))
  val stIssued = RegInit(0.U(32.W))
  val stStalls = RegInit(0.U(32.W))
  val stHighReads = RegInit(0.U(32.W))
  val stLastInfo = RegInit(0.U(32.W))

  when(serviceAny) {
    for (r <- 0 until roles) {
      when(grantVec(r)) {
        val value = Mux(serviceUni(r), uregs(serviceAddr(r)(3, 0)),
          Mux(serviceAddr(r) === 0.U, 0.U(32.W),
            regs(serviceAddr(r))(svcLane)))
        for (e <- 0 until entries) {
          when(serviceIdx === e.U) { cap(e)(r) := value }
        }
      }
    }
    val nextPending = Wire(Vec(roles, Bool()))
    for (r <- 0 until roles) {
      nextPending(r) := servicePending(r) && !grantVec(r)
    }
    val nextAny = nextPending.asUInt.orR
    for (e <- 0 until entries) {
      when(serviceIdx === e.U) {
        pending(e) := nextPending.asUInt
        when(!nextAny) { ready(e) := true.B }
      }
    }
  }

  when(io.out.fire) {
    valid(outIdx) := false.B
    ready(outIdx) := false.B
    pending(outIdx) := 0.U
  }

  when(serviceAny) {
    stCollectCycles := stCollectCycles + 1.U
    val gBanked = PopCount(VecInit((0 until roles).map(r =>
      grantVec(r) && serviceBanked(r)))).pad(32)
    val gUniform = PopCount(VecInit((0 until roles).map(r =>
      grantVec(r) && servicePending(r) && !serviceBanked(r)))).pad(32)
    val gHigh = PopCount(VecInit((0 until roles).map(r =>
      grantVec(r) && serviceBanked(r) && serviceAddr(r) >= 32.U))).pad(32)
    stReads := stReads + gBanked
    stUniform := stUniform + gUniform
    stHighReads := stHighReads + gHigh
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
    stLastInfo := Cat(1.U(1.W), warp(outIdx), lane(outIdx), 0.U(16.W),
      0.U(5.W))
  }
  when(io.in.valid && !io.in.ready) { stStalls := stStalls + 1.U }

  io.stats.reads := stReads
  io.stats.uniformReads := stUniform
  io.stats.conflicts := stConflicts
  io.stats.conflictCycles := stConflictCycles
  io.stats.collectCycles := stCollectCycles
  io.stats.entered := stEntered
  io.stats.issued := stIssued
  io.stats.stalls := stStalls
  io.stats.highReads := stHighReads
  io.stats.highWrites := stHighWrites
  io.stats.lastInfo := stLastInfo
}
