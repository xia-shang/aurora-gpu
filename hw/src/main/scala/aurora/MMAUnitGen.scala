package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the standalone MMA unit bench.
  *
  * Used by `sim/mma_main.cpp` (see docs/mma.md section 8):
  * {{{
  *   scripts/sbt.sh hw "runMain aurora.MMAUnitGen build/rtl-mma"
  * }}}
  */
object MMAUnitGen extends App {
  val out = args.headOption.getOrElse("build/rtl-mma")
  println(s"[aurora] elaborating MMAUnit -> $out")
  ChiselStage.emitSystemVerilogFile(new MMAUnit(32), Array("--target-dir", out))
}
