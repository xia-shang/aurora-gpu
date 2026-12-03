package aurora

import chisel3._
import circt.stage.ChiselStage

object Generator extends App {
  val out = args.headOption.getOrElse("build/rtl")
  println(s"[aurora] elaborating AuroraTop -> $out")
  // One CU, two warps, MMA enabled: the Verilator model carries the INT8 and
  // FP16 MMAUnit so the system harness can run gemm_mma.s / gemm_mma_f16.s.
  // The synthesizable default is 2 CUs x 4 warps.
  val simConfig = AuroraConfig.default.copy(numCU = 1, warpsPerCU = 2, useMMA = false)
  ChiselStage.emitSystemVerilogFile(new AuroraTop(simConfig), Array("--target-dir", out))
}
