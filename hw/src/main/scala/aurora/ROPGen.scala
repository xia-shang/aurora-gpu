package aurora

import circt.stage.ChiselStage

/** Elaboration entry point for the standalone ROP.
  *
  * Usage from the `hw` directory (or through scripts/sbt.sh):
  * {{{
  *   runMain aurora.ROPGen build/rop/rtl
  * }}}
  */
object ROPGen extends App {
  val out = args.headOption.getOrElse("build/rop/rtl")
  println(s"[aurora] elaborating ROP -> $out")
  ChiselStage.emitSystemVerilogFile(new ROP(AuroraConfig.default), Array("--target-dir", out))
}
