package aurora

import chisel3._
import circt.stage.ChiselStage

/** Elaboration entry point for the standalone command processor.
  *
  * From the repository root:
  * {{{
  *   scripts/sbt.sh hw "runMain aurora.CommandProcessorGen build/rtl-cp"
  * }}}
  * emits `hw/build/rtl-cp/CommandProcessor.sv`, which is what the Verilator
  * unit testbench in `tests/cp/` consumes.
  */
object CommandProcessorGen extends App {
  val out = args.headOption.getOrElse("build/rtl-cp")
  println(s"[aurora] elaborating CommandProcessor -> $out")
  ChiselStage.emitSystemVerilogFile(new CommandProcessor(AuroraConfig.default),
                                    Array("--target-dir", out))
}
