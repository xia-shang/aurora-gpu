package aurora

import circt.stage.ChiselStage

/** Elaborate the shared L2 on its own for the G4.2 unit testbench.
  *
  * A small 16 KiB / 4-way / 4-MSHR configuration keeps the generated
  * SystemVerilog and the Verilator build light; the geometry policy is the
  * same code the integrated `AuroraTop` uses. Run from `tests/l2/run.sh`.
  */
object L2Gen extends App {
  val out = args.headOption.getOrElse("build/rtl-l2")
  val c = AuroraConfig.default.copy(
    numCU = 1,
    warpsPerCU = 2,
    l2Bytes = 16 * 1024,
    l2Ways = 4,
    l2MshrEntries = 4)
  println(s"[aurora] elaborating L2 -> $out (${c.l2Bytes} B, " +
    s"${c.l2Ways}-way, ${c.l2MshrEntries} MSHRs)")
  ChiselStage.emitSystemVerilogFile(new L2(c), Array("--target-dir", out))
}
