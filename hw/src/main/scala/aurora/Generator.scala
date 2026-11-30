package aurora

import chisel3._
import circt.stage.ChiselStage

object Generator extends App {
  val out = args.headOption.getOrElse("build/rtl")
  println(s"[aurora] elaborating AuroraTop -> $out")
  ChiselStage.emitSystemVerilogFile(new AuroraTop(), Array("--target-dir", out))
}
