package aurora

import chisel3._
import chisel3.util._

/** Warp-level shared-memory bank probe (G3.6).
  *
  * The v1 scalar `SmemReq` port issues one word per cycle, so the array cannot
  * actually show a bank conflict yet. This probe observes the *warp's* address
  * pattern when a shared-memory instruction starts and reports how many cycles
  * a 32-bank (4 B) array would need:
  *
  *  - `words`      effective lane-word accesses,
  *  - `bankCycles` max per-bank demand (one word per bank per cycle),
  *  - `conflicts`  `bankCycles - 1`, i.e. extra cycles beyond the ideal one.
  *
  * Loads to the same word are deduplicated (the banked array broadcasts one
  * word to all requesting lanes); stores are not, because same-word stores
  * must serialise so the last lane wins. 8/16-byte-per-lane accesses touch
  * two/four consecutive word banks. The probe is purely observational and
  * never feeds the functional path.
  */
class SmemBankProbe(val lanes: Int, val banks: Int, val addrBits: Int) extends Module {
  val bankBits = log2Ceil(banks)
  val maxWords = 4 // 128-bit lanes
  val io = IO(new Bundle {
    val valid = Input(Bool())
    val write = Input(Bool())
    /** Access size in bytes (1, 2, 4, 8 or 16). */
    val sizeBytes = Input(UInt(5.W))
    val laneMask = Input(UInt(lanes.W))
    val laneAddr = Input(Vec(lanes, UInt(addrBits.W)))
    val words = Output(UInt(8.W))
    val bankCycles = Output(UInt(8.W))
    val conflicts = Output(UInt(8.W))
  })

  val wordsPerLane = MuxLookup(io.sizeBytes, 1.U(3.W))(
    Seq(8.U -> 2.U(3.W), 16.U -> 4.U(3.W)))

  val n = lanes * maxWords
  val en = Wire(Vec(n, Bool()))
  val addr = Wire(Vec(n, UInt(addrBits.W)))
  for (l <- 0 until lanes) {
    for (k <- 0 until maxWords) {
      val i = l * maxWords + k
      en(i) := io.valid && io.laneMask(l) && (k.U < wordsPerLane)
      addr(i) := io.laneAddr(l) + (4 * k).U
    }
  }

  // Broadcast a repeated load address once; stores stay serialised.
  val eff = Wire(Vec(n, Bool()))
  for (i <- 0 until n) {
    val dup = (0 until i).map { j =>
      en(j) && addr(j) === addr(i)
    }.reduceOption(_ || _).getOrElse(false.B)
    eff(i) := en(i) && (io.write || !dup)
  }

  val perBank = (0 until banks).map { b =>
    PopCount((0 until n).map { i =>
      eff(i) && addr(i)(bankBits + 1, 2) === b.U
    })
  }
  val bankCycles = perBank.reduce((a, b) => Mux(a > b, a, b))
  val anyWord = eff.asUInt.orR

  io.words := PopCount(eff).pad(8)
  io.bankCycles := Mux(anyWord, bankCycles, 0.U).pad(8)
  io.conflicts := Mux(anyWord, bankCycles - 1.U, 0.U).pad(8)
}
