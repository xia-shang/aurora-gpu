package aurora

import chisel3._
import chisel3.util._

/** Simple CPU-side memory request. Addresses are byte addresses. */
class CpuMemReq extends Bundle {
  val write = Bool()
  val addr = UInt(32.W)
  val wdata = UInt(32.W)
  val wstrb = UInt(4.W)
}

class CpuMemResp extends Bundle {
  val rdata = UInt(32.W)
}

/** Compact multi-cycle RV32I core.
  *
  * Implemented: RV32I base integer instructions (LUI, AUIPC, JAL, JALR, all
  * branches, loads/stores of byte/half/word, all OP-IMM/OP ALU operations,
  * FENCE as a no-op). ECALL/EBREAK and illegal instructions halt the core so a
  * testbench cannot hang silently.
  *
  * Not implemented (deliberately): compressed instructions, M/A/F/D extensions,
  * CSRs, interrupts, traps, MMU/caches. The SoC firmware is built with
  * `-march=rv32i -mabi=ilp32 -mno-relax`.
  *
  * The core has a single in-order memory port shared by instruction fetch and
  * data accesses, one transaction outstanding at a time. Every request
  * (including stores) receives a response, which keeps the interface uniform
  * for SRAM, MMIO and AXI4-Lite paths.
  */
class Rv32iCore extends Module {
  val io = IO(new Bundle {
    val mem = new Bundle {
      val req = Decoupled(new CpuMemReq)
      val resp = Flipped(Decoupled(new CpuMemResp))
    }
    val halted = Output(Bool())
    val haltCode = Output(UInt(8.W))
    val dbgPc = Output(UInt(32.W))
  })

  val sFetchReq :: sFetchWait :: sExec :: sMemReq :: sMemWait :: sWrite :: sHalt :: Nil = Enum(7)
  val state = RegInit(sFetchReq)

  val pc = RegInit(0.U(32.W))
  val inst = RegInit(0.U(32.W))
  val nextPc = Reg(UInt(32.W))
  val rdReg = Reg(UInt(5.W))
  val wbData = Reg(UInt(32.W))
  val wbEn = RegInit(false.B)
  val isLoad = RegInit(false.B)
  val memAddr = Reg(UInt(32.W))
  val haltCodeReg = RegInit(0.U(8.W))
  val haltedReg = RegInit(false.B)

  val regs = RegInit(VecInit(Seq.fill(32)(0.U(32.W))))
  regs(0) := 0.U

  // ------------------------------------------------------------- decode
  val opcode = inst(6, 0)
  val rd = inst(11, 7)
  val funct3 = inst(14, 12)
  val rs1 = inst(19, 15)
  val rs2 = inst(24, 20)

  val immI = inst(31, 20).asSInt
  val immS = Cat(inst(31, 25), inst(11, 7)).asSInt
  val immB = Cat(inst(31), inst(7), inst(30, 25), inst(11, 8), 0.U(1.W)).asSInt
  val immU = Cat(inst(31, 12), 0.U(12.W))
  val immJ = Cat(inst(31), inst(19, 12), inst(20), inst(30, 21), 0.U(1.W)).asSInt

  val rs1Val = regs(rs1)
  val rs2Val = regs(rs2)

  val isOp = opcode === 0x33.U
  val isOpImm = opcode === 0x13.U
  val isLoadOp = opcode === 0x03.U
  val isStoreOp = opcode === 0x23.U
  val isBranch = opcode === 0x63.U
  val isJal = opcode === 0x6f.U
  val isJalr = opcode === 0x67.U
  val isLui = opcode === 0x37.U
  val isAuipc = opcode === 0x17.U
  val isFence = opcode === 0x0f.U
  val isSystem = opcode === 0x73.U

  val isSra = inst(30)
  val isSub = isOp && funct3 === 0.U && inst(30)
  val shamt = Mux(isOp, rs2Val(4, 0), inst(24, 20))
  // Sign-extend the I-immediate before using it in the 32-bit ALU.
  val immI32 = immI.pad(32).asUInt
  val opB = Mux(isOp, rs2Val, immI32)

  val alu = MuxLookup(funct3, 0.U(32.W))(
    Seq(
      0.U -> Mux(isSub, rs1Val - rs2Val, rs1Val + opB),
      1.U -> (rs1Val << shamt)(31, 0),
      2.U -> Mux(rs1Val.asSInt < opB.asSInt, 1.U(32.W), 0.U(32.W)),
      3.U -> Mux(rs1Val < opB, 1.U(32.W), 0.U(32.W)),
      4.U -> (rs1Val ^ opB),
      5.U -> Mux(
        isSra,
        (rs1Val.asSInt >> shamt).asUInt,
        (rs1Val >> shamt)
      ),
      6.U -> (rs1Val | opB),
      7.U -> (rs1Val & opB)
    )
  )

  val brTaken = MuxLookup(funct3, false.B)(
    Seq(
      0.U -> (rs1Val === rs2Val),
      1.U -> (rs1Val =/= rs2Val),
      4.U -> (rs1Val.asSInt < rs2Val.asSInt),
      5.U -> (rs1Val.asSInt >= rs2Val.asSInt),
      6.U -> (rs1Val < rs2Val),
      7.U -> (rs1Val >= rs2Val)
    )
  )
  val validBranch = funct3 === 0.U || funct3 === 1.U || funct3 === 4.U ||
    funct3 === 5.U || funct3 === 6.U || funct3 === 7.U
  val validLoad = funct3 === 0.U || funct3 === 1.U || funct3 === 2.U ||
    funct3 === 4.U || funct3 === 5.U
  val validStore = funct3 === 0.U || funct3 === 1.U || funct3 === 2.U
  val validSystem = inst === 0x00000073.U || inst === 0x00100073.U

  val functOk = MuxLookup(opcode, true.B)(
    Seq(
      0x33.U -> true.B,
      0x13.U -> true.B,
      0x03.U -> validLoad,
      0x23.U -> validStore,
      0x63.U -> validBranch,
      0x6f.U -> true.B,
      0x67.U -> (funct3 === 0.U),
      0x37.U -> true.B,
      0x17.U -> true.B,
      0x0f.U -> true.B,
      0x73.U -> validSystem
    )
  )
  val opcodeOk = isOp || isOpImm || isLoadOp || isStoreOp || isBranch ||
    isJal || isJalr || isLui || isAuipc || isFence || isSystem

  // Store byte enables. Data is positioned in its natural word lane and the
  // memory applies the strobe, matching the SoC byte-addressable SRAM.
  val storeOff = memAddr(1, 0)
  val halfStrobe = Mux(memAddr(1), "b1100".U(4.W), "b0011".U(4.W))
  val storeStrbComb = Mux(
    funct3 === 2.U,
    "b1111".U(4.W),
    Mux(
      funct3 === 1.U,
      halfStrobe,
      (1.U(4.W) << storeOff)(3, 0)
    )
  )
  val storeDataComb = Mux(
    funct3 === 2.U,
    rs2Val,
    Mux(
      funct3 === 1.U,
      Mux(memAddr(1), rs2Val << 16, rs2Val),
      (rs2Val << (storeOff << 3))(31, 0)
    )
  )

  // ------------------------------------------------------------- sequencing
  io.mem.req.valid := state === sFetchReq || state === sMemReq
  io.mem.req.bits.write := state === sMemReq && isStoreOp
  io.mem.req.bits.addr := Mux(state === sFetchReq, pc, memAddr)
  io.mem.req.bits.wdata := Mux(state === sMemReq, storeDataComb, 0.U)
  io.mem.req.bits.wstrb := Mux(state === sMemReq, storeStrbComb, 0.U)
  io.mem.resp.ready := state === sFetchWait || state === sMemWait

  io.halted := haltedReg
  io.haltCode := haltCodeReg
  io.dbgPc := pc

  switch(state) {
    is(sFetchReq) {
      when(io.mem.req.fire) { state := sFetchWait }
    }
    is(sFetchWait) {
      when(io.mem.resp.valid) {
        inst := io.mem.resp.bits.rdata
        state := sExec
      }
    }
    is(sExec) {
      val stateAfter = WireDefault(sWrite)
      when(!opcodeOk || !functOk) {
        haltCodeReg := 2.U
        haltedReg := true.B
        stateAfter := sHalt
      }.otherwise {
        rdReg := rd
        wbEn := false.B
        isLoad := false.B
        nextPc := pc + 4.U
        wbData := 0.U
        when(isLui) {
          wbEn := true.B
          wbData := immU
        }.elsewhen(isAuipc) {
          wbEn := true.B
          wbData := pc + immU
        }.elsewhen(isJal) {
          wbEn := true.B
          wbData := pc + 4.U
          nextPc := (pc.asSInt + immJ).asUInt
        }.elsewhen(isJalr) {
          wbEn := true.B
          wbData := pc + 4.U
          nextPc := ((rs1Val.asSInt + immI).asUInt) & "hfffffffe".U
        }.elsewhen(isBranch) {
          nextPc := Mux(brTaken, (pc.asSInt + immB).asUInt, pc + 4.U)
        }.elsewhen(isLoadOp) {
          wbEn := true.B
          isLoad := true.B
          memAddr := (rs1Val.asSInt + immI).asUInt
        }.elsewhen(isStoreOp) {
          memAddr := (rs1Val.asSInt + immS).asUInt
        }.elsewhen(isSystem) {
          haltCodeReg := 1.U // ECALL/EBREAK
          haltedReg := true.B
          stateAfter := sHalt
        }.otherwise {
          // OP, OP-IMM, FENCE
          when(!isFence) {
            wbEn := true.B
            wbData := alu
          }
        }
        when(isLoadOp || isStoreOp) { stateAfter := sMemReq }
      }
      state := stateAfter
    }
    is(sMemReq) {
      when(io.mem.req.fire) { state := sMemWait }
    }
    is(sMemWait) {
      when(io.mem.resp.valid) {
        val rdata = io.mem.resp.bits.rdata
        val byteOff = memAddr(1, 0)
        val halfOff = memAddr(1)
        val lb = (rdata >> (byteOff << 3))(7, 0).asSInt.pad(32).asUInt
        val lh = (rdata >> (halfOff << 4))(15, 0).asSInt.pad(32).asUInt
        val lbu = (rdata >> (byteOff << 3))(7, 0).pad(32)
        val lhu = (rdata >> (halfOff << 4))(15, 0).pad(32)
        when(isLoad) {
          wbData := MuxLookup(funct3, rdata)(
            Seq(
              0.U -> lb,
              1.U -> lh,
              2.U -> rdata,
              4.U -> lbu,
              5.U -> lhu
            )
          )
        }
        state := sWrite
      }
    }
    is(sWrite) {
      when(wbEn && rdReg =/= 0.U) {
        regs(rdReg) := wbData
      }
      pc := nextPc
      state := sFetchReq
    }
    is(sHalt) {
      haltedReg := true.B
    }
  }
}
