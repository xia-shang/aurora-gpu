package aurora

import chisel3._
import circt.stage.ChiselStage

object Generator extends App {
  val out = args.headOption.getOrElse("build/rtl")
  println(s"[aurora] elaborating AuroraTop -> $out")
  // One CU, two warps, no MMA: keeps the Verilator model/C++ build bounded.
  // The synthesizable default remains 2 CUs x 4 warps with MMA enabled.
  val simConfig = AuroraConfig.default.copy(numCU = 1, warpsPerCU = 2, useMMA = false)
  ChiselStage.emitSystemVerilogFile(new AuroraTop(simConfig), Array("--target-dir", out))
}
