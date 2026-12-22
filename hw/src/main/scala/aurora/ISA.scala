package aurora

import chisel3._
import chisel3.util._

/** AISA v1 opcode constants. Mirrors docs/01-isa.md; keep in sync with sw/aurora_asm/isa.py. */
object ISA {
  // instruction classes
  val CLS_ALU = 0
  val CLS_FP = 1
  val CLS_MEM = 2
  val CLS_CTRL = 3
  val CLS_MISC = 4
  val CLS_TEX = 5
  val CLS_MMA = 6
  val CLS_SYS = 7

  object Alu {
    val IADD = 0
    val ISUB = 1
    val IMUL = 2
    val IMAD = 3
    val AND = 4
    val OR = 5
    val XOR = 6
    val SHL = 7
    val SHR = 8
    val SAR = 9
    val SETP_EQ = 10
    val SETP_LT = 11
    val SETP_LE = 12
    val SETP_GT = 13
    val SETP_NE = 14
    val SETP_GE = 15
    val MIN = 16
    val MAX = 17
    val IABS = 18
    val POPC = 19
    val CLZ = 20
    val BREV = 21
    val SEXT = 22
    val SHF = 23
    val LOP3 = 24
    val IMAD_WIDE = 25
    val IADD64 = 26
    val ISUB64 = 27
    val SETP_EQ64 = 28
    val NOT = 29
    val BMSK = 30
    val NOP = 31
    val IMM = 32
  }

  object Fp {
    val FADD = 0
    val FSUB = 1
    val FMUL = 2
    val FFMA = 3
    val FMIN = 4
    val FMAX = 5
    val FDIV = 6
    val FSQRT = 7
    val F2I_S32 = 8
    val F2I_U32 = 9
    val I2F_S32 = 10
    val I2F_U32 = 11
    val F2F_F16 = 12
    val F2F_F32 = 13
    val FSETP_LT = 14
    val FSETP_LE = 15
    val FSETP_GT = 16
    val FSETP_EQ = 17
    val FSETP_NE = 18
    val FSETP_GE = 19
    val FRCP = 20
    val FRSQ = 21
    val FSEL = 22
    val FABS = 23
    val FNEG = 24
    val F2F_BF16 = 25
    val F2I64 = 26
    val I2F64 = 27
    val FCHK = 28
    val FLO = 29
    val FADD_F16 = 30
    val FMUL_F16 = 31
  }

  object Mem {
    val LDG = 0
    val STG = 1
    val LD = 2
    val ST = 3
    val LDS = 4
    val STS = 5
    val LDC = 6
    val LDGSTS = 7
    val PREFETCH = 8
    val CCTL = 9
    val RED = 10
    val ATOM = 11
    val ATOMS = 12
    val LDG128 = 13
    val LDSM = 14
    val STG128 = 15
    val LDL = 16
    val STL = 17
    val LDS64 = 18
    val STS64 = 19
  }

  object Ctrl {
    val BRA = 0
    val BRA_P = 1
    val JMP = 2
    val EXIT = 3
    val BAR_SYNC = 4
    val BAR_ARRIVE = 5
    val MEMBAR = 6
    val TRAP = 7
    val YIELD = 8
    val KILL = 9
    val BSSY = 10
    val BSYNC = 11
    val BREAK = 12
    val NOP = 13
    val JMP_IND = 14
    val CALL = 15
    val PBREAK = 16
  }

  object Misc {
    val MOV = 0
    val S2R = 1
    val S2UR = 2
    val VOTE_ALL = 3
    val VOTE_ANY = 4
    val VOTE_BALLOT = 5
    val SHFL_IDX = 6
    val SHFL_UP = 7
    val SHFL_DOWN = 8
    val SHFL_XOR = 9
    val PRMT = 10
    val R2P = 11
    val P2R = 12
    val CS2R = 13
    val MOV_U = 14
    val S2R64 = 15
    val BREAK = 16
    val FLO = 17
    val BALLOT_SYNC = 18
    val MATCH_ANY = 19
    val SWITCH = 20
    val I2IP = 21
    val REDUX = 22
    // REDUX selector values (imm18[2:0], docs/16-aisa-v2.md §4.5).
    val REDUX_ADD = 0
    val REDUX_MIN = 1
    val REDUX_MAX = 2
    val REDUX_AND = 3
    val REDUX_OR = 4
    val REDUX_XOR = 5
  }

  object Tex {
    val TEX = 0
    val TXL = 1
    val TXB = 2
    val TLD = 3
    val TXQ = 4
    val TEX1D = 5
    val TEX_GRAD = 6
    val SUQ = 7
    val TXG = 8
    val TEX_CUBE = 9
  }

  object Mma {
    val M16N8K16 = 0
    val M16N8K16_F16 = 1
    val M16N8K8_TF32 = 2
    val MMA_SYNC = 3
    val WMMA_LOAD = 4
    val WMMA_STORE = 5
  }

  /** AISA v2 class-7 (SYS) reference-slice opcodes (docs/16-aisa-v2.md).
    * The RTL implements LEA.64 and the 21..30 64-bit integer ALU slice; the
    * remaining class-7 opcodes stay illegal instructions in the RTL.
    */
  object Sys {
    val LEA64 = 4
    // G5.xd opt-in scoped-memory reference encodings (docs/16-aisa-v2.md §7.3).
    // The default RTL keeps these as illegal instructions; the weakMemory
    // profile decodes them with scope/order in absA/negA/absB/negB.
    val SCOPED_LDG = 16
    val SCOPED_STG = 17
    val SCOPED_ATOM = 18
    val SCOPED_RED = 19
    val SCOPED_ATOMS = 20
    val AND64 = 21
    val OR64 = 22
    val XOR64 = 23
    val SHL64 = 24
    val SHR64 = 25
    val SAR64 = 26
    val SETP64 = 27
    val SEL64 = 28
    val EXT64 = 29
    val MOV64 = 30
    /** Class-7 op 31: wide-binary group selected by rc[3:0]; rc[4] selects
      * the signed-18-bit immediate form (rb must be zero). */
    val WIDE64 = 31
    // SETP64 imm18[2:0] selector.
    val CMP_NE = 0
    val CMP_LT = 1
    val CMP_LE = 2
    val CMP_GT = 3
    val CMP_GE = 4
    // EXT64 imm18[2:0] selector.
    val EXT_SEXT = 0
    val EXT_ZEXT = 1
    val EXT_NEG = 2
    val EXT_NOT = 3
    // WIDE64 rc[3:0] sub-operation selector.
    val WIDE_MUL = 0
    val WIDE_DIV = 1
    val WIDE_REM = 2
    val WIDE_MIN = 3
    val WIDE_MAX = 4
    val WIDE_IMM_BIT = 0x10
  }

  object SR {
    val LANEID = 0
    val WARPGID = 1
    val TID_X = 2
    val TID_Y = 3
    val TID_Z = 4
    val CTAID_X = 5
    val CTAID_Y = 6
    val CTAID_Z = 7
    val NTID_X = 8
    val NTID_Y = 9
    val NTID_Z = 10
    val NCTAID_X = 11
    val NCTAID_Y = 12
    val NCTAID_Z = 13
    val CLOCK_LO = 14
    val CLOCK_HI = 15
    val GRIDID = 16
    val VERTEXID = 17
    val INSTANCEID = 18
    val PRIMID = 19
    val FRAG_X = 20
    val FRAG_Y = 21
    val FRONT_FACE = 22
    val EXITCODE = 23
    val LANEMASK = 24
    val VMCNT = 25
  }

  val TYP_U8 = 0
  val TYP_S8 = 1
  val TYP_U16 = 2
  val TYP_S16 = 3
  val TYP_U32 = 4
  val TYP_S32 = 5
  val TYP_U64 = 6
  val TYP_128 = 7
}

/** Decoded view of a 64-bit AISA instruction. */
class DecodedInst extends Bundle {
  val raw = UInt(64.W)
  val cls = UInt(4.W)
  val op = UInt(6.W)
  val opBase = UInt(5.W)
  val immForm = Bool()
  val predEn = Bool()
  val predInv = Bool()
  val pred = UInt(3.W)
  val rdUni = Bool()
  val rd = UInt(5.W)
  val raUni = Bool()
  val ra = UInt(5.W)
  val rbUni = Bool()
  val rb = UInt(5.W)
  val rc = UInt(5.W)
  val imm = SInt(18.W)
  val typ = UInt(3.W)
  val sat = Bool()
  val absA = Bool()
  val negA = Bool()
  val absB = Bool()
  val negB = Bool()

  def decode(raw: UInt): Unit = {
    this.raw := raw
    cls := raw(63, 60)
    op := raw(59, 54)
    opBase := raw(58, 54)
    immForm := raw(59)
    predEn := raw(53)
    predInv := raw(52)
    pred := raw(51, 49)
    rdUni := raw(48)
    rd := raw(47, 43)
    raUni := raw(42)
    ra := raw(41, 37)
    rbUni := raw(36)
    rb := raw(35, 31)
    rc := raw(30, 26)
    imm := raw(25, 8).asSInt
    typ := raw(7, 5)
    sat := raw(4)
    absA := raw(3)
    negA := raw(2)
    absB := raw(1)
    negB := raw(0)
  }
}

object InstFields {
  def apply(raw: UInt) = {
    val d = Wire(new DecodedInst)
    d.decode(raw)
    d
  }
}
