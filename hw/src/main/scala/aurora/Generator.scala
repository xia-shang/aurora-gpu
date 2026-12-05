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
  // G4: build with the shared L2 instantiated (default) or with the pre-G4
  // bypass path, for area/behaviour comparison. The Verilator model also has a
  // runtime bypass (`--l2 0`), so this is only needed for an RTL A/B build.
  val simL2 = sys.env.get("AURORA_L2").forall(v => v == "1" || v == "true")
  val simConfig = AuroraConfig.default.copy(
    numCU = 1, warpsPerCU = simWarps, useMMA = false, gto = simGto, useL2 = simL2)
  println(s"[aurora] config: numCU=${simConfig.numCU} warpsPerCU=${simConfig.warpsPerCU} " +
    s"gto=${simConfig.gto} backgroundMemory=${simConfig.backgroundMemory} " +
    s"smemBanks=${simConfig.smemBanks} useL2=${simConfig.useL2}")
  ChiselStage.emitSystemVerilogFile(new AuroraTop(simConfig), Array("--target-dir", out))
}
