package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the RV32I + Aurora SoC.
  *
  * Usage from the `hw` directory (or through scripts/sbt.sh):
  * {{{
  *   runMain aurora.SoCGen build/rtl-soc
  * }}}
  */
object SoCGen extends App {
  val out = args.headOption.getOrElse("build/rtl-soc")
  println(s"[aurora] elaborating AuroraSoC -> $out")
  ChiselStage.emitSystemVerilogFile(new AuroraSoC(), Array("--target-dir", out))
}
