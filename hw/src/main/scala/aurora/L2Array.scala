package aurora

import chisel3._
import chisel3.experimental.IntParam
import chisel3.util.log2Ceil

/** External set-state macro for the shared L2.
  *
  * The L2 replacement state is four ways of
  * `{tag, sector-valid, sector-dirty, age}` per set. Expressed as Chisel
  * `Reg(Vec(...))` it becomes tens of thousands of individual registers in the
  * generated SystemVerilog, and a single enormous `always` block that
  * dominates firtool's elaboration cost (see
  * `docs/20-block-elaboration.md` §4.3). This module keeps the exact same
  * state and access behaviour but hides the storage behind a narrow interface
  * that firtool can treat as an opaque macro:
  *
  *  - one wide state word per set
  *    (`ways * (tag + sectors * (valid + dirty) + age)` bits), so one read
  *    returns every way;
  *  - two combinational read ports (`r0_*`: accept path, `r1_*`: the single
  *    slot/flush/coherence engine) and one clocked write port (`we`/`waddr`/
  *    `wdata`) that updates a whole set word;
  *  - `clear` drops the per-sector valid/dirty bits of every line in one
  *    cycle (`L2.invalidate`), leaving tags and ages untouched, exactly like
  *    the former register-array reset;
  *  - `reset` clears the whole array, matching the old `RegInit(0)` arrays.
  *
  * The behavioural model is `hw/rtl/l2_state_array.sv`
  * and is part of the simulation file list (`scripts/build_sim.sh`,
  * `tests/l2/run.sh`). Synthesis mapping is documented in
  * `docs/20-block-elaboration.md` §4.3.
  */
class L2StateArray(sets: Int, ways: Int, sectors: Int, tagBits: Int,
                   ageBits: Int, compBits: Int = 2)
    extends BlackBox(Map(
      "SETS" -> IntParam(sets),
      "WAYS" -> IntParam(ways),
      "SECTORS" -> IntParam(sectors),
      "TAGW" -> IntParam(tagBits),
      "AGEW" -> IntParam(ageBits),
      "COMPW" -> IntParam(compBits),
      "SETW" -> IntParam(ways * (tagBits + ageBits + sectors * (2 + compBits))),
      "SETB" -> IntParam(log2Ceil(sets)))) {
  override def desiredName = "L2StateArray"

  private val setBits = log2Ceil(sets)
  private val setWordBits = ways * (tagBits + ageBits + sectors * (2 + compBits))

  val io = IO(new Bundle {
    val clock = Input(Clock())
    val reset = Input(Bool())
    /** Accept-path read port (first way is the low bits of `r0_data`). */
    val r0_addr = Input(UInt(setBits.W))
    val r0_data = Output(UInt(setWordBits.W))
    /** Slot/flush/coherence engine read port. */
    val r1_addr = Input(UInt(setBits.W))
    val r1_data = Output(UInt(setWordBits.W))
    /** One whole set word per cycle; a line update is a masked word update. */
    val we = Input(Bool())
    val waddr = Input(UInt(setBits.W))
    val wdata = Input(UInt(setWordBits.W))
    /** Drop valid/dirty for every line in one cycle (L2.invalidate). */
    val clear = Input(Bool())
  })
}
