package aurora

import chisel3._
import chisel3.util._

/** Atomic read-modify-write opcodes.
  *
  * The three-bit selector lives in `imm18[2:0]` of `ATOM`/`ATOMS`/`RED`
  * (`docs/01-isa.md` §6) and is shared by the assembler, the reference
  * emulator (`sw/aurora_asm/isa.py`) and the RTL.
  */
object AtomOp {
  val ADD = 0
  val MIN = 1
  val MAX = 2
  val AND = 3
  val OR = 4
  val XOR = 5
  val EXCH = 6
  val CAS = 7
}

/** 32-bit atomic ALU shared by [[SharedMem]], [[L1D]], [[L2]] and the AXI
  * bridge. `old` is the value currently in memory, `operand` is `rb`
  * (`ATOM.*`) and `cmp` is `rc` (CAS only). `signed` selects signed MIN/MAX
  * (`typ=S32`); all other operations are bitwise.
  */
object AtomicALU {
  def apply(op: UInt, old: UInt, operand: UInt, cmp: UInt,
            signed: Bool): UInt = {
    val signedLt = old.asSInt < operand.asSInt
    val less = Mux(signed, signedLt, old < operand)
    val min = Mux(less, old, operand)
    val max = Mux(less, operand, old)
    MuxLookup(op, old)(
      Seq(
        AtomOp.ADD.U -> (old + operand),
        AtomOp.MIN.U -> min,
        AtomOp.MAX.U -> max,
        AtomOp.AND.U -> (old & operand),
        AtomOp.OR.U -> (old | operand),
        AtomOp.XOR.U -> (old ^ operand),
        AtomOp.EXCH.U -> operand,
        AtomOp.CAS.U -> Mux(old === cmp, operand, old)
      )
    )
  }
}

/** 64-bit integer atomic ALU for the bounded global/shared atomic subset
  * (`docs/01-isa.md` §6): ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS modulo 2^64.
  * Operands are aligned 64-bit register pairs, little-endian low word first.
  * MIN/MAX are signed for the `.S64` form (the memory `sat` bit) and
  * unsigned for `.U64` (`signed=false`), matching the 64-bit ALU contract.
  */
object AtomicALU64 {
  def apply(op: UInt, old: UInt, operand: UInt, cmp: UInt,
            signed: Bool = false.B): UInt = {
    val add = (old +& operand)(63, 0)
    val signedLt = old.asSInt < operand.asSInt
    val less = Mux(signed, signedLt, old < operand)
    val min = Mux(less, old, operand)
    val max = Mux(less, operand, old)
    MuxLookup(op, old)(
      Seq(
        AtomOp.ADD.U -> add,
        AtomOp.MIN.U -> min,
        AtomOp.MAX.U -> max,
        AtomOp.AND.U -> (old & operand),
        AtomOp.OR.U -> (old | operand),
        AtomOp.XOR.U -> (old ^ operand),
        AtomOp.EXCH.U -> operand,
        AtomOp.CAS.U -> Mux(old === cmp, operand, old)
      )
    )
  }
}
