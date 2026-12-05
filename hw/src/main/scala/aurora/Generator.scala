package aurora

import chisel3._
import circt.stage.ChiselStage

object Generator extends App {
  val out = args.headOption.getOrElse("build/rtl")
  println(s"[aurora] elaborating AuroraTop -> $out")
  // One CU, two warps, MMA enabled: the Verilator model carries the INT8 and
  // FP16 MMAUnit so the system harness can run gemm_mma.s / gemm_mma_f16.s.
  // The synthesizable default is 2 CUs x 4 warps.
  //
  // `AURORA_WARPS` and `AURORA_GTO` exist only for directed G3 experiments
  // (e.g. a 4-warp elaboration or an age-based scheduler build); the default
  // stays the checked-in one-CU/two-warp configuration used by every test.
  val simWarps = sys.env.get("AURORA_WARPS").map(_.toInt).getOrElse(2)
  val simGto = sys.env.get("AURORA_GTO").exists(v => v == "1" || v == "true")
  val simConfig = AuroraConfig.default.copy(
    numCU = 1, warpsPerCU = simWarps, useMMA = false, gto = simGto)
  println(s"[aurora] config: numCU=${simConfig.numCU} warpsPerCU=${simConfig.warpsPerCU} " +
    s"gto=${simConfig.gto} backgroundMemory=${simConfig.backgroundMemory} " +
    s"smemBanks=${simConfig.smemBanks}")
  ChiselStage.emitSystemVerilogFile(new AuroraTop(simConfig), Array("--target-dir", out))
}
